"""Paired session benchmarks on the user's own server: arms, alternating order, one record.

    boltbeam session-ab --server-argv 'SERVER ARGS' --session S.json --arm off= --arm on='VAR=1' --repeats 3 --out DIR

An arm is the server command with its own environment switches, extra flags (appended last) or binary (parse_arm). A
switch any arm sets is removed from the arms that do not set it, so "off" is off whatever the shell holds. Arms run
in blocks, each in the reverse order of the block before (A B | B A | A B; P Q C | C Q P | P Q C), so drift falls on
every arm alike. Each arm is a fresh server: the start gate (gate), one unmeasured warm-up request, then the session's
turns through the engine's chat adapter (collectors/replay.REPLAY_ENGINES: the timings arrive on its keys), each turn
timed from the last request byte sent; then the server is stopped by its process group and killed when it has not
exited within its own measured load time (the hang guard; a server hung at exit holds the GPU). An arm whose gate
failed, whose power limit moved or whose session did not finish is invalid and run again, never averaged. The record
(FILE) is rewritten after every arm, so --resume carries on after a crash. Every number is analysed in
workflow/session_ab.py; nothing here judges.

The session is the user's file and stays theirs: the record keeps its path and sha256, never its text.
"""
from __future__ import annotations

import importlib, subprocess
import collections
import datetime
import errno
import functools
import hashlib
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import statistics
import sys
import time
from typing import Any, Callable

from boltbeam.core.requirements import reject_if
from boltbeam.collectors import cache_state as cache_step
from boltbeam.collectors import host_functions as hf
from boltbeam.collectors.replay import token_request, flag_value
from boltbeam.collectors import wire
from boltbeam.core.canonical import sha256_file as _digest
from boltbeam.core.refused import Refused as CoreRefused
from boltbeam.core.shell import split_command
from boltbeam.policy import frontier, list_gate
from boltbeam.search import identity
from boltbeam.vocab import SCHEMA_SESSION_AB
from boltbeam.core.refused import owner_import, owner_rows   # owner tooling (exp only), refused by name where absent

FILE = "session_ab.json"
ENV_TOKEN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
HISTORY = ("own", "recorded")  # what goes back into the history after a turn: the server's reply, or the session's
WARMUP = ([{"role": "user", "content": "hi"}], 8)  # one short unmeasured request per server: its first use paid here
GATE_INTERVAL_S = 1.0  # the start gate's sampling interval
GATE_WINDOW = 10  # samples the cooling slope is fitted over (the decision is the slope's own 95% interval)
TELEMETRY_S = 0.5  # the arm's GPU sampler
LIMIT_STEP_W = 1e-3  # a power limit is read in mW: two limits differ by one step
TIMING = ("prompt_ms", "predicted_ms", "ttft_ms", "send_ms", "wall_ms", "span_ns")  # a turn row's clock readings: none kept by --count-only
HZ = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


class Refused(ValueError):
  """An input or a record the benchmark cannot run on, with the reason."""


class _NotLoaded(Exception):
  """An arm whose server did not load every entry its kernel list declares: stopped before its turns."""


def _words(key:str, **kw:Any) -> str:
  from boltbeam.report.plain import words
  return words()["session_ab"][key].format(**kw)


# --- inputs --------------------------------------------------------------------------------------------------------

def write_token_session(out:pathlib.Path, source:pathlib.Path, rows:str, reply_tokens:int, turn:int | None = None, *,
                        bias_count:int | None = None, prompt_output_rows:str | None = None) -> None:
  """Generate cold token fixtures. An output-row sweep keeps one prompt length."""
  reject_if(prompt_output_rows is not None and (type(prompt_output_rows) is not str or bias_count is not None or reply_tokens!=1), "prompt output rows require one reply and no prompt bias sweep")
  def ranges(specs,kind,limit):
    seen=set()
    for spec in specs.split(","):
      if not re.fullmatch(r"[1-9][0-9]*(?:-[1-9][0-9]*)?",spec): raise ValueError(f"invalid {kind} or inclusive range: {spec!r}")
      start, _, stop = spec.partition("-")
      if not int(start)<=int(stop or start)<=limit: raise ValueError(f"{kind} range {spec} must be in 1..{limit}")
      for n in range(int(start),int(stop or start)+1):
        if n in seen: raise ValueError(f"duplicate {kind} {n}")
        seen.add(n)
        yield n
  raw = source.read_bytes()
  if turn is None:
    ids = json.loads(raw)
  else:
    saved = [json.loads(line) for line in raw.splitlines()]
    reject_if(turn<1 or any(not isinstance(r,dict) or type(r.get("i")) is not int for r in saved), "expected session-ab saved reply rows and a positive turn")
    ids, = [r for r in saved if r["i"]==turn]
  if isinstance(ids, dict): ids = ids.get("tokens")
  if not isinstance(ids, list): raise ValueError("expected a token array or {tokens: [...]} as --prompt-token-ids")
  template = dict(cache_prompt=False, stream=False, temperature=0, top_k=1, ignore_eos=True, seed=0, max_tokens=reply_tokens)
  token_request(dict(template, prompt=ids))
  if bias_count is not None:
    # Use actual vocabulary IDs from this model. Server-added EOS bans would
    # change the count. The graph still has to confirm the selected sampler.
    tokens=list(dict.fromkeys(ids))
    reject_if(type(bias_count) is not int or not 0<=bias_count<=len(tokens), "bias count requires enough distinct model token IDs")
    template["ignore_eos"]=False
    if bias_count: template["logit_bias"]={str(i):-1.0 for i in tokens[:bias_count]}
  lengths=list(ranges(rows,"prompt length",len(ids)))
  if prompt_output_rows is None:
    bodies = (dict(template,prompt=ids[:n]) for n in lengths)
  else:
    reject_if(len(lengths)!=1, "prompt output rows require a single prompt length")
    width, = lengths
    heights=ranges(prompt_output_rows,"prompt output row count",width-1)
    # Row i predicts prompt token i+1. [1,H) selects H-1 earlier rows,
    # and the server always adds the final prompt row.
    bodies = (dict(template,prompt=ids[:width],backend_sampling=False,prompt_logprobs=1,
                   prompt_logprobs_from=1,prompt_logprobs_to=height) for height in heights)
  turns = [dict(user="",assistant="",reply_tokens=reply_tokens,request=dict(path="/v1/completions",body=body))
           for body in bodies]
  doc = dict(system="",turns=turns,prompt_token_ids_sha256=hashlib.sha256(raw).hexdigest())
  if turn is not None: doc["prompt_token_turn"] = turn
  with out.open("x",encoding="utf-8") as stream:
    json.dump(doc,stream,separators=(",",":"))
    stream.write("\n")


def write_history_session(out:pathlib.Path, source:str, turn:int, reply_tokens:int = 1, request_mode:str = "plain") -> dict[str, Any]:
  """A one-turn cold session that prefills a workload session's whole prompt on any chat engine (--history-prompt): the
  source's system, its recorded history before `turn` (users and assistants) and that turn's user message, as one recorded
  /v1/chat/completions request (max_tokens reply_tokens, request_mode's fields: replay.REQUEST_MODES), which play sends
  exactly through each engine's raw adapter. Its first timed turn is then the full prompt, cold, inside a --trace-windows
  window. Every engine gets the same messages, each through its own template and tokenizer (counts may differ:
  ninfer-measure-20261220 'Prompt identity resolved', +19 ids from NInfer's segment boundaries)."""
  from boltbeam.collectors.replay import REQUEST_MODES
  sess, ident = read_session(source, "recorded")
  turns = sess["turns"]
  reject_if(type(turn) is not int or not 1 <= turn <= len(turns) or any("request" in t for t in turns[:turn]) or sess.get("seed") is not None,
            f"--history-prompt needs a turn in 1..{len(turns)} of a chat session (user and assistant text, no recorded requests)")
  reject_if(type(reply_tokens) is not int or reply_tokens < 1, "--reply-tokens must be positive")
  msgs = [{"role": "system", "content": sess.get("system", "")}]
  for t in turns[:turn - 1]:
    msgs += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["assistant"]}]
  msgs.append({"role": "user", "content": turns[turn - 1]["user"]})
  body = {"messages": msgs, "max_tokens": reply_tokens, **REQUEST_MODES[request_modes(request_mode)]}
  doc = {"system": "", "turns": [{"user": "", "assistant": "", "reply_tokens": reply_tokens, "request": {"path": "/v1/chat/completions", "body": body}}],
         "history_prompt": {**ident, "turn": turn, "request_mode": request_mode, "messages": len(msgs)}}
  with out.open("x", encoding="utf-8") as stream:
    json.dump(doc, stream, separators=(",", ":"))
    stream.write("\n")
  return doc["history_prompt"]


def _warm_prefix(turns,n,body,cached,plan):
  previous=turns[n-2]
  if (n<2 or previous["reply_tokens"]!=1 or previous.get("request",{}).get("path")!="/v1/completions"
      or plan.get("schema")!="boltbeam.dispatch_targets.v1"):
    raise ValueError("warm boundary requires a preceding single-reply prefix")
  prior=previous["request"]["body"]
  reject_if(prior.get("max_tokens")!=1 or prior["prompt"]!=body["prompt"][:cached], "warm boundary needs the complete preceding prompt")


def read_session(path:str, history:str) -> tuple[dict[str, Any], dict[str, Any]]:
  """The session ({"system", "turns": [{"user", "assistant", "reply_tokens"}]}) and its identity (path, sha256)."""
  p = pathlib.Path(path).expanduser()
  s = json.loads(p.read_text())
  turns = s.get("turns") if isinstance(s, dict) else None
  if not isinstance(turns, list) or not turns or not isinstance(s.get("system", ""), str):
    raise Refused(_words("bad_session", path=p))
  if s.get("dispatch_targets"):
    SCOPE_KEY = owner_import("boltbeam.search.dispatch", "SCOPE_KEY")
    if s["dispatch_targets"].get("profile_key")!=SCOPE_KEY: raise Refused("dispatch targets require matching profile_key")
  for n, t in enumerate(turns, 1):
    if not isinstance(t.get("user"), str) or not isinstance(t.get("reply_tokens"), int) or (history == "recorded" and not isinstance(t.get("assistant"), str)):
      raise Refused(_words("bad_turn", n=n, history=history))
    request = t.get("request")
    if isinstance(request, dict) and request.get("path")=="/v1/completions":
      cached=t.get("expected_cache",0)
      _, wanted = token_request(request.get("body"), expected_cache=cached)
      if cached:
        _warm_prefix(turns,n,request["body"],cached,s.get("dispatch_targets") or {})
      reject_if(s.get("seed") or type(t["reply_tokens"]) is not int or wanted!=t["reply_tokens"], "direct token requests need matching reply_tokens and no conversation seed")
  if seed := s.get("seed"):  # a live recording keeps its seed by hash: each request's text is put back exactly as it was sent
    said = said_of(seed)
    for t in turns:
      rq = t["request"]
      rq["body"] = json.dumps(wire.seeded(rq["path"], json.loads(rq["body"]), said))
      if hashlib.sha256(rq["body"].encode()).hexdigest() != rq["sha256"]: raise Refused(_words("bad_session", path=p))
  return s, {"path": str(p.absolute()), "sha256": _digest(p), "turns": len(turns)}


def said_of(seed:dict[str, Any]) -> list[tuple[str, str]]:
  """A seed's history, (role, text) in order: the first `turns` whole turns of its session file, which must be the file
  it names by sha256; the file's own system text is left out (the client's instructions stand)."""
  p = pathlib.Path(seed["session"]).expanduser()
  turns = json.loads(p.read_text())["turns"][:seed["turns"]] if p.is_file() and _digest(p) == seed["sha256"] else []
  if not turns or len(turns) != seed["turns"]: raise Refused(_words("bad_seed", id=seed["id"], path=p))
  return [x for t in turns for x in (("user", t["user"]), ("assistant", t["assistant"]))]


def read_list(path:str | None, key:str, n:int) -> tuple[list[float] | None, dict[str, Any] | None]:
  """A per-turn list (reply lengths, gaps in seconds): a JSON list or an object holding it under key; one per turn."""
  if not path: return None, None
  p = pathlib.Path(path).expanduser()
  d = json.loads(p.read_text())
  got = d.get(key) if isinstance(d, dict) else d
  if not isinstance(got, list) or len(got) < n or any(not isinstance(x, (int, float)) or x < 0 for x in got[:n]):
    raise Refused(_words("bad_list", path=p, key=key, n=n))
  return list(got[:n]), {"path": str(p.absolute()), "sha256": _digest(p)}


def split_env(tokens:list[str]) -> tuple[dict[str, str], list[str]]:
  """Leading VAR=value tokens as an environment, and the rest."""
  env, i = {}, 0
  while i < len(tokens) and ENV_TOKEN.match(tokens[i]):
    k, v = tokens[i].split("=", 1)
    env[k], i = v, i + 1
  return env, tokens[i:]


def parse_arm(text:str) -> dict[str, Any]:
  """NAME=[VAR=value ...] [BINARY] [flags ...]: the arm's switches, a binary in place of the command's (a path to a file,
  first after the switches) and flags appended to the command."""
  name, _, spec = text.partition("=")
  if not NAME.match(name): raise Refused(_words("bad_arm", text=text))
  env, rest = split_env(split_command(spec))
  binary = None
  if rest and not rest[0].startswith("-") and pathlib.Path(rest[0]).expanduser().is_file():
    binary, rest = str(pathlib.Path(rest[0]).expanduser().absolute()), rest[1:]
  return {"name": name, "env": env, "binary": binary, "flags": rest}


def _adapter(name):
  from boltbeam.collectors.load_probe import ADAPTERS
  return owner_rows(ADAPTERS)["engines"].get(name) or {}


def build_of(engine:str, program:str | None) -> str | None:
  """The program a run starts for a build given as any of its programs, by the engine's one build resolver (data/
  engine_adapters.json build: the one tune and Measure MTP use); an engine with none, or a program it cannot place, as given."""
  mod, _, fn = (_adapter(engine).get("build") or "").partition(":")
  return getattr(importlib.import_module(mod), fn)(program) or program if mod and program else program


def missing_build(engine:str, build:str) -> str:
  """Why a build has no server program to start, from what is on disk: a folder BoltBeam began (its .boltbeam-build mark)
  that builds.json does not record yet is a build still running or one that stopped (absorb-20261204 T-G1 started 2 s
  into its build's compile); one it records lost its program; else nothing is built there yet. Never a pass."""
  from boltbeam.collectors import engine_builds as eb
  path = pathlib.Path(build).expanduser().absolute()
  root = next((d for d in [path, *path.parents][:4] if (d / eb.MARK).is_file()), None)
  if root is None:
    return (f"nothing is built at {path} ({'the folder holds no server program' if path.exists() else 'no such file or folder'}): "
            f"build it first (`boltbeam mods apply --name {path.parent.name if path.name in ('build', 'bin') else path.name}` makes "
            f"a modded build under the engines root), then dry-run this step again")
  rec = next((r for r in eb._records(eb.load(), engine) if r.get("folder") and os.path.realpath(r["folder"]) == os.path.realpath(root)), None)
  if rec is not None:
    return f"builds.json records {root} as {eb.name_of(rec)}, but its server program is gone: rebuild it (`boltbeam mods apply --rebuild`) or pick another build"
  log = root / "install.log"
  when = f", install.log last written {datetime.datetime.fromtimestamp(log.stat().st_mtime):%Y-%m-%d %H:%M:%S}" if log.is_file() else ""
  return (f"{root} was begun by BoltBeam ({eb.MARK}{when}) and builds.json records no build there yet: a build still running, "
          f"or one that stopped; WILL BE BUILT only if that build ends well: run this step after it and dry-run it again")


ORDER_SEARCH = 1 << 16  # block arrangements searched for the default order; past it, the reversal pattern (said in docs)


def _imbalance(seq:list[str], names:list[str]) -> tuple[int, int, int]:
  """A run order's confounds, smaller is better: how unevenly the arms run right after themselves (max - min of each arm's
  count), how unevenly they sit in time (max - min of each arm's summed positions: linear drift), and the self-follows."""
  self_ = {n: 0 for n in names}
  pos = {n: 0 for n in names}
  for k, n in enumerate(seq):
    pos[n] += k
    self_[n] += k > 0 and seq[k - 1] == n
  return (max(self_.values()) - min(self_.values()), max(pos.values()) - min(pos.values()), sum(self_.values()))


def order(names:list[str], repeats:int) -> list[list[Any]]:
  """[block, name] in run order, the default design: every arm once a block, each block the arms forward, reversed or
  rotated, chosen so that no arm runs right after itself more often than another (a server started right after its own
  build can run in another state: warm-state-20261125) and, then, so that the arms sit evenly in time (linear drift);
  ties keep the classic reversal (A B | B A | A B). With two arms: 2 blocks A B | A B (A B | B A would put B after itself
  and A never), 3 blocks A B | B A | A B, 4 blocks A B | B A | B A | A B."""
  import itertools
  n = len(names)
  shapes = [names[k:] + names[:k] for k in range(n)]
  shapes += [s[::-1] for s in shapes if s[::-1] not in shapes]
  legacy = [names if k % 2 == 0 else names[::-1] for k in range(repeats)]
  if repeats < 2 or n < 2 or len(shapes) ** (repeats - 1) > ORDER_SEARCH:
    return [[k, x] for k, b in enumerate(legacy) for x in b]
  best = min(([names, *rest] for rest in itertools.product(shapes, repeat=repeats - 1)),
             key=lambda bl: (*_imbalance([x for b in bl for x in b], names), sum(b != o for b, o in zip(bl, legacy))))
  return [[k, x] for k, b in enumerate(best) for x in b]


def parse_order(text:str, names:list[str]) -> list[list[Any]]:
  """--order "A A B | B A A": blocks separated by '|', arm names separated by blanks, an arm as often as wanted (back to
  back too: the order is a factor of the design, workflow/session_ab.order_effects). Every arm runs at least once."""
  blocks = [b.split() for b in text.split("|")]
  if not all(blocks) or any(x not in names for b in blocks for x in b) or set(names) - {x for b in blocks for x in b}:
    raise Refused(_words("bad_order", text=text, names=" ".join(names)))
  return [[k, x] for k, b in enumerate(blocks) for x in b]


def pairs_planned(plan:list[list[Any]]) -> int:
  """The pairs a comparison of the plan has: the fewest runs any arm makes (k-th run pairs with k-th run)."""
  got = collections.Counter(n for _, n in plan)
  return min(got.values()) if got else 0


def slots(plan:list[list[Any]]) -> list[tuple[int, str, int]]:
  """(block, name, pair) per planned run: pair = how many runs of that arm came before it in the plan. In the default
  order every arm runs once a block, so pair = block; the record keys a run by (name, pair)."""
  seen: collections.Counter = collections.Counter()
  out = []
  for b, n in plan:
    out.append((b, n, seen[n]))
    seen[n] += 1
  return out


ARMS_FILE_SEP = "|"


def arms_file_fields(path:str) -> list[tuple[int, list[str]]]:
  """(line number, [NAME, BUILD, ENV, flags]) of each arm line of an arms file, the missing fields empty; '#' lines and
  blank lines skipped, a line of another shape refused by name (read_arms_file, tune's --arms-base)."""
  out = []
  for k, line in enumerate(pathlib.Path(path).expanduser().read_text().splitlines(), 1):
    line = line.strip()
    if not line or line.startswith("#"): continue
    parts = line.split(ARMS_FILE_SEP)
    if len(parts) < 2 or len(parts) > 4 or not NAME.match(parts[0].strip()):
      raise Refused(_words("bad_arms_file", path=path, k=k, line=line[:120]))
    out.append((k, [*(x.strip() for x in parts), "", ""][:4]))
  return out


def read_arms_file(path:str, engine:str) -> list[str]:
  """An arms file as --arm specs. One arm a line; a line starting with '#' is a comment; blank lines are skipped:

      NAME|BUILD|VAR=value VAR=value ...|flags ...

  BUILD: the engine's build (a folder or any of its programs; empty: the --server-argv binary); the engine adapter turns
  it into the program and the environment it needs (data/engine_adapters.json build, build_env: for llama.cpp the
  build's bin/llama-server and LD_LIBRARY_PATH=that folder). The switches and the flags (the last field, optional) are
  as in --arm. The file's sha256 is in the record's inputs (arms_file)."""
  out = []
  for k, (name, build, env, flags) in arms_file_fields(path):
    program, lib = None, {}
    if build:
      program = build_of(engine, build)
      if not program or not pathlib.Path(program).is_file():
        raise Refused(_words("bad_arms_build", path=path, k=k, build=build) + ": " + missing_build(engine, build))
      lib = build_env(engine, program)
    out.append(f"{name}=" + " ".join(x for x in [*(shlex.quote(f"{a}={b}") for a, b in lib.items()), env, shlex.quote(program) if program else "", flags] if x))
  if not out: raise Refused(_words("bad_arms_file", path=path, k=0, line="no arm"))
  return out


def fusion_twins(specs:list[str], engine:str) -> list[str]:
  """--fusions-off: each arm's twin with the engine's stock fusions off (data/engine_adapters.json fusion_off: its switch
  put first, NAME + its suffix), for session-compare --fusions-off. Refused: an engine with no row, an arm that sets a
  switch of the row itself, a twin name already taken."""
  r = _adapter(engine).get("fusion_off")
  if not r:
    raise Refused(f"engine {engine!r} states no switch that turns its stock fusions off (data/engine_adapters.json fusion_off)")
  names = {s.partition("=")[0] for s in specs}
  if bad := [s.partition("=")[0] for s in specs if s.partition("=")[0] + r["suffix"] in names or any(f"{k}=" in s for k in r["env"])]:
    raise Refused(f"--fusions-off: {', '.join(bad)} already sets a fusion switch ({', '.join(r['env'])}) or has a twin's name: its twin would not be the one change")
  env = " ".join(f"{k}={v}" for k, v in r["env"].items())
  return [f"{n}{r['suffix']}={env} {rest}".rstrip() for n, _, rest in (s.partition("=") for s in specs)]


def pin_draft(engine:str, arms:list[dict[str, Any]], base_argv:list[str], base_env:dict[str, str]) -> list[dict[str, Any]]:
  """--pin-draft: every arm with the engine's draft-pin switch set (data/engine_adapters.json draft_pin: each request
  drafts from a fresh state, one schedule for every arm). Refused by name: an engine with no row, an arm or the base that
  sets the switch otherwise or runs more than one slot (the n-gram table is shared by the slots: another request's begin
  would clear it mid-reply), an arm whose build has not the switch (its name in neither the program nor a library the row
  names in the program's folder or the folders the engine's build_env gives that program: never an inherited
  LD_LIBRARY_PATH, which can name another build; a build without it ignores the variable and drafts on its learned
  schedule, so the run would not be pinned)."""
  import glob
  r = _adapter(engine).get("draft_pin")
  if not r:
    raise Refused(f"--pin-draft: engine {engine!r} states no switch that pins its draft schedule (data/engine_adapters.json draft_pin)")
  out, bad = [], []
  for a in arms:
    env = {**base_env, **a["env"]}
    if clash := [k for k, v in r["env"].items() if k in env and env[k] != v]:
      raise Refused(f"--pin-draft: arm {a['name']} sets {', '.join(f'{k}={env[k]}' for k in clash)} (the pin sets {', '.join(f'{k}={r['env'][k]}' for k in clash)})")
    if (np := server_slots([*base_argv, *a["flags"]], env)) != "1":
      raise Refused(f"--pin-draft: arm {a['name']} runs {np or 'the default (auto) number of'} slots: a pinned schedule needs -np 1 (one request drafts at a time)")
    prog = pathlib.Path(a["binary"] or base_argv[0]).expanduser()
    dirs = [prog.parent, *(pathlib.Path(d) for d in build_env(engine, str(prog)).get("LD_LIBRARY_PATH", "").split(":") if d)]
    files = [prog, *(pathlib.Path(f) for d in dirs for g in r["probe"]["files"] for f in sorted(glob.glob(str(d / g))))]
    if not any(f.is_file() and r["probe"]["bytes"].encode() in f.read_bytes() for f in files):
      bad.append(f"{a['name']} ({prog})")
    out.append({**a, "env": {**r["env"], **a["env"]}})
  if bad:
    raise Refused(f"--pin-draft: no {r['probe']['bytes']} in the build of {'; '.join(bad)} (program and {', '.join(r['probe']['files'])} in its build's library folders): "
                  "that build drafts on its learned schedule (data/engine_adapters.json draft_pin)")
  return out


def build_env(engine:str, program:str) -> dict[str, str]:
  """The environment a build's program needs to run its own libraries, by the engine's adapter (data/engine_adapters.json
  build_env); an engine with none: nothing."""
  mod, _, fn = (_adapter(engine).get("build_env") or "").partition(":")
  return getattr(importlib.import_module(mod), fn)(program) if mod else {}


def arm_command(base:dict[str, Any], arms:list[dict[str, Any]], arm:dict[str, Any], wrap:list[str],
                environ:dict[str, str] | None = None) -> tuple[list[str], dict[str, str]]:
  """The arm's server command and environment: the base's, its binary if it names one, its flags last, its switches
  set, and the switches only other arms set removed."""
  argv = [arm["binary"] or base["argv"][0], *base["argv"][1:], *arm["flags"]]
  env = dict(os.environ if environ is None else environ) | base["env"]
  for a in arms:
    for k in a["env"]:
      if k not in base["env"]:
        env.pop(k, None)
  env |= {k: v for k, v in arm["env"].items() if not k.startswith(ARM_KEY)}   # session-ab's own per-arm keys never reach the server
  if wrap:
    argv = [shutil.which(wrap[0]) or wrap[0], *wrap[1:], *argv]
  return argv, env


ARM_KEY = "SESSION_AB_"   # an arm's VAR=value with this prefix is session-ab's per-arm setting, not the server's (arm_keys)
PAGE_CACHE = ("keep", "drop", "warm")
WARM_PASSES = 2   # warm reads each range twice: a page read once sits on the inactive list, the first a server load's stream evicts; twice, it is active


def arm_keys(arm:dict[str, Any]) -> dict[str, str]:
  """The arm's own settings for session-ab (VAR=value with the ARM_KEY prefix, removed from the server's environment):
  SESSION_AB_PAGE_CACHE=keep|drop|warm (page_cache)."""
  got = {k[len(ARM_KEY):].lower(): v for k, v in arm["env"].items() if k.startswith(ARM_KEY)}
  if got.get("page_cache", "keep") not in PAGE_CACHE or set(got) - {"page_cache"}:
    raise Refused(_words("bad_arm_key", arm=arm["name"], keys=", ".join(f"{ARM_KEY}{k.upper()}={v}" for k, v in got.items())))
  if got.get("page_cache") == "drop" and not hasattr(os, "posix_fadvise"):   # macOS has no posix_fadvise: drop is Linux only
    raise Refused(_words("page_cache_no_drop", arm=arm["name"]))
  return got


def page_cache(mode:str, files:dict[str, Any] | None) -> dict[str, Any]:
  """Before an arm's start gate, the page cache of the files the last server of this run mapped (its memory.files) set
  to a state: drop = every cached page of those files dropped (posix_fadvise DONTNEED: no root, the whole box's copy);
  warm = the pages of them that server had present (memory.files resident) read into the cache by this client (so they are resident, and charged to the
  client's cgroup, when the server starts); keep = nothing done. What was done is the arm's page_cache."""
  t0, mib, done = time.monotonic(), 0.0, []
  for path, row in (files or {}).items():
    if mode == "keep" or not pathlib.Path(path).is_file(): continue
    with open(path, "rb") as stream:
      if mode == "drop":
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
      else:
        for _ in range(WARM_PASSES):
          for off, size in row.get("resident", row.get("ranges")) or []:
            pos, end = int(off * (1 << 20)), int((off + size) * (1 << 20))
            while pos < end and (got := os.pread(stream.fileno(), min(1 << 24, end - pos), pos)):
              pos += len(got)
        mib += sum(size for _, size in row.get("resident", row.get("ranges")) or [])
    done.append(path)
  return {"mode": mode, "files": done, "read_mib": round(mib, 1), "seconds": round(time.monotonic() - t0, 2)}


# --- conditions ----------------------------------------------------------------------------------------------------

def load1() -> float | None:
  try:
    return os.getloadavg()[0]
  except (OSError, AttributeError):
    return None


def host_temps(root:str = "/sys/class/hwmon") -> dict[str, float]:
  """Every host temperature sensor the kernel exposes, by chip and label, in C."""
  out = {}
  for t in sorted(pathlib.Path(root).glob("hwmon*/temp*_input")):
    try:
      chip = (t.parent / "name").read_text().strip()
      label = t.with_name(t.name.replace("_input", "_label"))
      out[f"{chip}/{label.read_text().strip() if label.is_file() else t.name}"] = int(t.read_text()) / 1000
    except (OSError, ValueError):
      continue
  return out


def _process_ticks(pgid:int | None, excuse:str | None = None, proc:str = "/proc", tasks=None) -> int:
  """CPU time (clock ticks: user + system, and that of their reaped children) of the server's process group and of this
  client (with the tools it ran): what foreign_cores takes out of the machine's busy time. excuse: the per-attempt
  environment identity inherited by the traced server and capture processes, including detached descendants."""
  out = sum(os.times()[:4]) * HZ  # this client and its reaped tools (the gate's probes)
  for d in os.listdir(proc) if pgid is not None or excuse or tasks is not None else ():
    if d.isdigit():
      try:
        st = pathlib.Path(proc, d, "stat").read_text()
        rest = st[st.rindex(")") + 2:].split()
        mine = pgid is not None and int(rest[2]) == pgid
        if not mine and excuse:
          # An inherited, per-attempt identity survives setsid and reparenting. Another
          # capture from the same installation is still foreign work.
          try: mine = excuse.encode() in pathlib.Path(proc, d, "environ").read_bytes().split(b"\0")
          except OSError: pass  # stat alone can still identify a busy kernel thread
      except (OSError, ValueError, IndexError):
        continue
      if mine:
        out += sum(int(x) for x in rest[11:15])
      elif tasks is not None and int(d)!=os.getpid() and len(rest)>19:
        try:
          name=st[st.index("(")+1:st.rindex(")")]
          tasks["kernel" if int(rest[6]) & PF_KTHREAD else "process",d,int(rest[19]),name]=int(rest[11])+int(rest[12])
        except ValueError: continue
  return int(out)


def _busy_ticks(stat:str = "/proc/stat") -> int:
  """The machine's busy CPU time (clock ticks: user, nice, system) since boot. Interrupt time is left out: the server's
  own GPU work causes it."""
  return sum(int(x) for x in pathlib.Path(stat).read_text().split("\n", 1)[0].split()[1:4])


CGROUP_ROOT = "/sys/fs/cgroup"
PF_KTHREAD = 0x00200000  # include/linux/sched.h: the task is a kernel thread


def _root_is_kernel(root:str = CGROUP_ROOT, proc:str = "/proc") -> bool:
  """Whether every process in the root cgroup (v2) is a kernel thread: then the cgroups under it hold every program and
  nothing else, and their CPU is the programs' (a container's own root can hold processes: then it is not)."""
  try:
    pids = pathlib.Path(root, "cgroup.procs").read_text().split()
  except OSError:
    return False
  for pid in pids:
    try:
      st = pathlib.Path(proc, pid, "stat").read_text()
    except OSError:
      continue  # exited
    if not int(st[st.rindex(")") + 2:].split()[6]) & PF_KTHREAD: return False
  return bool(pids)


_PROGRAMS_OK: dict[str, bool] = {}


def _program_ticks(root:str = CGROUP_ROOT, proc:str = "/proc") -> float | None:
  """Every program's CPU time since boot (clock ticks): the sum of the root cgroup's children's usage (cgroup v2
  cpu.stat usage_usec, which keeps the time of processes that exited). The machine's busy time less this is its kernel
  threads' (page reclaim, compaction, workqueues): the kernel's, not another program's. None where there is no such
  source (no cgroup v2, or a root cgroup that holds a program)."""
  if root not in _PROGRAMS_OK:   # checked once a process: a box's root cgroup does not change what it holds
    _PROGRAMS_OK[root] = _root_is_kernel(root, proc)
  if not _PROGRAMS_OK[root]: return None
  usec = 0
  try:
    for d in os.scandir(root):
      if d.is_dir(follow_symlinks=False):
        try:
          usec += int(pathlib.Path(d.path, "cpu.stat").read_text().split("\n", 1)[0].split()[1])
        except (OSError, ValueError, IndexError):
          continue
  except OSError:
    return None
  return usec * HZ / 1e6


def cpu_mark(pgid:int | None, excuse:str | None = None) -> tuple[float, int, int, float | None, dict] | None:
  """The clock, the machine's busy ticks, the server's and client's own (with a trace's capture tool, excuse), and every
  program's (_program_ticks; None without a source): foreign_cores and kernel_cores of two marks."""
  try:
    tasks={}
    return time.monotonic(), _busy_ticks(), _process_ticks(pgid, excuse,tasks=tasks), _program_ticks(),tasks
  except (OSError, ValueError, IndexError):
    return None


def cpu_leaders(a,b):
  """Peak observed process and kernel-thread deltas, sampled at both marks. Diagnostic only."""
  if not a or not b or min(len(a),len(b))<5: return {}
  leaders={}
  for key, ticks in b[4].items():
    kind,pid,born,name=key
    delta=ticks-a[4].get(key,ticks)
    if delta>leaders.get(kind,{}).get("ticks",0):
      name="".join(c if c.isalnum() or c in "_.:-/" else "_" for c in name)
      leaders[kind]=dict(pid=int(pid),start_ticks=born,name=name,ticks=delta)
  return leaders


def foreign_cores(a, b) -> float | None:
  """Cores' worth of CPU other programs used between two marks: every program's CPU less the server's and this
  client's. Programs' CPU is the cgroups' (_program_ticks): it keeps a program that starts and exits between the marks
  (a compile inside one turn; a process's own ticks would miss it, detect-256k-20261119) and leaves out the kernel's
  threads, which reclaim the server's own page cache (live-joint3-20261123 hypD: kswapd0 + kcompactd0 0.15-0.70 cores
  at load and turn 1); those are kernel_cores, recorded apart. Without that source, the machine's busy time (kernel
  threads in it)."""
  if not a or not b or b[0] <= a[0]: return None
  use = len(a) > 3 and len(b) > 3 and a[3] is not None and b[3] is not None
  total = (b[3] - a[3]) if use else (b[1] - a[1])
  return max(0.0, total - (b[2] - a[2])) / HZ / (b[0] - a[0])


def kernel_cores(a, b) -> float | None:
  """Cores' worth of the kernel's own threads between two marks (the machine's busy time less every program's):
  disclosed beside foreign_cores, never gated. None without the programs' source."""
  if not a or not b or b[0] <= a[0] or len(a) < 4 or len(b) < 4 or a[3] is None or b[3] is None: return None
  return max(0.0, (b[1] - a[1]) - (b[3] - a[3])) / HZ / (b[0] - a[0])


MEM_KEYS = ("anon", "file", "shmem", "file_mapped", "kernel", "file_thp", "shmem_thp", "anon_thp")  # memory.stat rows kept per sample (bytes; the huge-page rows where the kernel has them)


def _v2_path(text:str) -> str:
  """A /proc/PID/cgroup's unified (v2) path: its "0::" line (a hybrid host lists v1 hierarchies too)."""
  return next((x[3:] for x in text.splitlines() if x.startswith("0::")), "")


def server_cgroup(pgid:int | None, root:str = CGROUP_ROOT, proc:str = "/proc", excuse:str | None = None) -> dict[str, Any] | None:
  """The cgroup (v2) the server runs in: of the cgroups its process group's processes are in, the one that is not this
  client's (a wrap like memcap puts the server in its own; without one it shares the client's). alone: every process in
  it is in the server's group, so its memory is the server's."""
  if pgid is None: return None
  try:
    mine = _v2_path(pathlib.Path(proc, "self", "cgroup").read_text())
  except OSError:
    return None
  found, members = {}, set()
  for d in os.listdir(proc):
    if not d.isdigit(): continue
    try:
      st = pathlib.Path(proc, d, "stat").read_text()
      if int(st[st.rindex(")") + 2:].split()[2]) != pgid and not (excuse and excuse.encode() in pathlib.Path(proc, d, "environ").read_bytes().split(b"\0")):
        continue
      cg = _v2_path(pathlib.Path(proc, d, "cgroup").read_text())
    except (OSError, ValueError, IndexError):
      continue
    members.add(int(d))
    found[cg] = found.get(cg, 0) + 1
  other = [c for c in found if c != mine]
  path = other[0] if len(other) == 1 else mine if found else None
  if path is None: return None
  try:
    procs = {int(x) for x in pathlib.Path(root + path, "cgroup.procs").read_text().split()}
  except OSError:
    return None
  return {"path": path, "alone": procs <= members}


def memory_sample(cg:dict[str, Any] | None, root:str = CGROUP_ROOT, proc:str = "/proc") -> dict[str, int] | None:
  """The server cgroup's memory now (bytes): memory.stat's anon, file, shmem, file_mapped, kernel, workingset_refault_file
  (file pages read back after reclaim: a cap that does not hold the working set), memory.current, and rss_file: the
  regular-file pages its processes map (/proc status RssFile; memory.stat's file_mapped also holds mapped shmem)."""
  if not cg: return None
  base = pathlib.Path(root + cg["path"])
  try:
    st = dict(line.split() for line in (base / "memory.stat").read_text().splitlines())
    out = {k: int(st[k]) for k in (*MEM_KEYS, "workingset_refault_file", "pgsteal", "pgsteal_kswapd", "pgsteal_direct") if k in st}
    out["current"] = int((base / "memory.current").read_text())
    pids = (base / "cgroup.procs").read_text().split()
  except (OSError, ValueError):
    return None
  try:   # the machine's page allocations since boot (every zone): what alloc_share divides by
    out["vm_pgalloc"] = sum(int(v) for k, v in (x.split() for x in pathlib.Path(proc, "vmstat").read_text().splitlines()) if k.startswith("pgalloc_"))
  except (OSError, ValueError):
    pass
  out["rss_file"] = 0
  for pid in pids:
    try:
      out["rss_file"] += next(int(x.split()[1]) * 1024 for x in pathlib.Path(proc, pid, "status").read_text().splitlines() if x.startswith("RssFile:"))
    except (OSError, StopIteration, ValueError, IndexError):
      continue
  return out


MAP_MIN_MIB = 1.0  # a mapped file under this much resident is left out of the arm's file map


def file_maps(cg:dict[str, Any] | None, root:str = CGROUP_ROOT, proc:str = "/proc") -> dict[str, dict[str, float]] | None:
  """The regular files the server cgroup's processes map, read once after the timed turns (/proc/PID/smaps): per file the
  resident MiB (Rss) and the MiB of it mapped by huge pages (FilePmdMapped), files with at least MAP_MIN_MIB resident.
  What the cgroup's memory.stat cannot say: which file its mapped pages are, and in what page size; a page another cgroup
  read first is resident here but charged there."""
  if not cg: return None
  try:
    pids = pathlib.Path(root + cg["path"], "cgroup.procs").read_text().split()
  except OSError:
    return None
  got: dict[str, dict[str, float]] = {}
  spans: dict[str, list[tuple[int, int]]] = {}
  vmas: list[tuple[str, str, int, int, int]] = []
  for pid in pids:
    try:
      text = pathlib.Path(proc, pid, "smaps").read_text(errors="replace")
    except OSError:
      continue
    cur = None
    for line in text.splitlines():
      head = line.split(None, 5)
      if len(head) >= 5 and "-" in head[0] and ":" not in head[0]:   # a mapping's header: range perms offset dev inode [path]
        cur = head[5] if len(head) == 6 and head[5].startswith("/") and head[4] != "0" else None
        if cur:
          a, b = (int(x, 16) for x in head[0].split("-"))
          spans.setdefault(cur, []).append((int(head[2], 16), int(head[2], 16) + b - a))
          vmas.append((pid, cur, a, b, int(head[2], 16)))
      elif cur and head and head[0] in ("Rss:", "FilePmdMapped:"):
        row = got.setdefault(cur, {"rss_mib": 0.0, "file_pmd_mib": 0.0})
        row["rss_mib" if head[0] == "Rss:" else "file_pmd_mib"] += int(head[1]) / 1024
  out = {f: {k: round(v, 1) for k, v in r.items()} for f, r in sorted(got.items()) if r["rss_mib"] >= MAP_MIN_MIB}
  pages = present(vmas, out, proc)
  for f in out:   # the file ranges mapped, and of them the pages present in the process (MiB offset, MiB size), merged
    out[f]["resident"] = _ranges(pages.get(f) or [])
    out[f]["ranges"] = _ranges(spans[f])
  return out


def recorded_files(files:dict[str, Any] | None, arms:list[dict[str, Any]]) -> dict[str, Any] | None:
  """file_maps as an arm's record holds it: the ranges of resident pages only where an arm of the run warms them
  (page_cache), else their count. A table read by random rows leaves a million of them: 39 MB of record a run, and the
  client past a 3 GB cap after ten runs (prefill-1222/pxplant t3-timed)."""
  if any(arm_keys(a).get("page_cache") == "warm" for a in arms):
    return files
  return files and {f: {**{k: v for k, v in r.items() if k != "resident"}, "resident_ranges": len(r.get("resident") or [])} for f, r in files.items()}


def _ranges(spans:list[tuple[int, int]]) -> list[list[float]]:
  merged: list[list[int]] = []
  for a, b in sorted(spans):
    if merged and a <= merged[-1][1]:
      merged[-1][1] = max(merged[-1][1], b)
    else:
      merged.append([a, b])
  return [[round(a / (1 << 20), 3), round((b - a) / (1 << 20), 3)] for a, b in merged]


def present(vmas:list[tuple[str, str, int, int, int]], files:dict[str, Any], proc:str = "/proc") -> dict[str, list[tuple[int, int]]]:
  """Per file, the byte ranges of it whose pages are present in the server's page tables (/proc/PID/pagemap bit 63,
  readable by the process's owner without root; the frame numbers are not needed). What --page-cache warm reads back:
  the server's resident set of the file, not the whole mapping (a 27 GiB mapping of which 2.5 GiB is used)."""
  got: dict[str, list[tuple[int, int]]] = {}
  for pid, f, a, b, off in vmas:
    if f not in files: continue
    try:
      with open(pathlib.Path(proc, pid, "pagemap"), "rb") as pm:
        for lo in range(a, b, PAGE << 20):   # a million pages a read
          hi = min(b, lo + (PAGE << 20))
          pm.seek(lo // PAGE * 8)
          ent = memoryview(pm.read((hi - lo) // PAGE * 8)).cast("Q")
          run = None
          for k, e in enumerate(ent):
            if e >> 63 and run is None:
              run = k
            elif not e >> 63 and run is not None:
              got.setdefault(f, []).append((off + lo - a + run * PAGE, off + lo - a + k * PAGE)); run = None
          if run is not None:
            got.setdefault(f, []).append((off + lo - a + run * PAGE, off + lo - a + len(ent) * PAGE))
    except (OSError, ValueError):
      continue
  return got


def alloc_share(a:dict[str, int] | None, b:dict[str, int] | None) -> float | None:
  """The server's share of the machine's page allocations between two memory samples: its gross allocations over the
  machine's (vmstat pgalloc_*). Gross = the growth g of its anon and file pages, plus the pages reclaimed from it only up
  to g (pgsteal counts the server as reclaim's victim: another job's allocations evict the server's pages too, so the
  server is credited only with what its own growth can have displaced). The kernel's reclaim and compaction work
  serves allocations: this share of it is the server's own. None without both."""
  if not a or not b or "vm_pgalloc" not in a or "vm_pgalloc" not in b or "pgsteal" not in a or "pgsteal" not in b:
    return None
  machine = b["vm_pgalloc"] - a["vm_pgalloc"]
  if machine <= 0: return None
  g = max(0, (b.get("anon", 0) + b.get("file", 0)) - (a.get("anon", 0) + a.get("file", 0))) / PAGE
  own = g + min(max(0, b["pgsteal"] - a["pgsteal"]), g)
  return min(1.0, own / machine)


def memory_summary(cg:dict[str, Any] | None, samples:list[dict[str, int]], root:str = CGROUP_ROOT) -> dict[str, Any] | None:
  """The server's memory over the arm, for deriving its cap: per memory.stat row the most any sample saw (MiB), the
  cgroup's own lifetime peak (memory.peak, load included) and limit (memory.max), and the file pages read back after
  reclaim between the first and last sample (refaults_mib: > 0 while the turns ran means the cap did not hold the pages
  the server reads). need_mib: anon + shmem + kernel + rss_file at their most, the memory the server cannot give back
  without failing (no swap under memcap: shmem stays) or faulting (the file pages it maps); file pages it has not mapped
  are cache a cap reclaims. peak_mib is a cap proven by the run itself: the cgroup never held more, so nothing was
  reclaimed below it."""
  if not cg or not samples: return None
  mib = 1 << 20
  out: dict[str, Any] = {"cgroup": cg["path"], "alone": cg["alone"], "samples": len(samples),
                         "max_mib": {k: round(max(s.get(k, 0) for s in samples) / mib, 1) for k in (*MEM_KEYS, "rss_file", "current")}}
  out["refaults_mib"] = round((samples[-1].get("workingset_refault_file", 0) - samples[0].get("workingset_refault_file", 0)) * PAGE / mib, 1) \
    if len(samples) > 1 else None   # one sample (a player that does not sample per turn): not measured
  if len(samples) > 1 and "pgsteal_kswapd" in samples[0]:   # who took its pages while the turns ran: kswapd (the host short of free memory) or direct (a limit, or the host at its floor)
    out["reclaimed_mib"] = {k: round((samples[-1].get(f"pgsteal_{k}", 0) - samples[0].get(f"pgsteal_{k}", 0)) * PAGE / mib, 1) for k in ("kswapd", "direct")}
  out["need_mib"] = round(max(s.get("anon", 0) + s.get("shmem", 0) + s.get("kernel", 0) + s.get("rss_file", 0) for s in samples) / mib, 1)
  base = pathlib.Path(root + cg["path"])
  for key, f in (("peak_mib", "memory.peak"), ("max_limit_mib", "memory.max")):
    try:
      v = (base / f).read_text().strip()
      out[key] = None if v == "max" else round(int(v) / mib, 1)
    except (OSError, ValueError):
      out[key] = None
  return out


def now_words() -> dict[str, Any]:
  t = datetime.datetime.now().astimezone()
  return {"at": t.isoformat(timespec="seconds"), "epoch": t.timestamp(), "load1": load1()}


# --- the start gate ------------------------------------------------------------------------------------------------

def cooling(temps:list[tuple[float, float]]) -> bool | None:
  """Whether the GPU is still cooling: the least-squares slope of the last GATE_WINDOW samples is below zero beyond
  its own 95% interval. None until the window is full."""
  from boltbeam.math.stats import t_quantile
  if len(temps) < GATE_WINDOW: return None
  xs, ys = zip(*temps[-GATE_WINDOW:])
  mx, my = statistics.fmean(xs), statistics.fmean(ys)
  sxx = sum((x - mx) ** 2 for x in xs)
  if sxx <= 0: return None
  slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
  resid = sum((y - my - slope * (x - mx)) ** 2 for x, y in zip(xs, ys)) / (len(xs) - 2)
  return slope + t_quantile(0.975, len(xs) - 2) * (resid / sxx) ** 0.5 < 0


QUIET_SAY_S = 60.0  # how often a wait for a quiet box says why it still waits


def gate(source, backend:str | None, cap_w:float | None, bound_s:float | None, *, free:Callable[[str], dict] | None = None,
         clock:Callable[[], float] = time.monotonic, sleep:Callable[[float], None] = time.sleep,
         quiet:Callable[[list[float]], str | None] | None = None, quiet_wait_s:float = 0.0, say:Callable[[str], None] | None = None) -> dict[str, Any]:
  """Wait until no other program holds the GPU, its power limit is the cap, and it has stopped cooling. bound_s: how
  long to wait (the previous arm’s measured length with at least one sampling window; None before the first arm: settling always ends, and a GPU held or
  off its cap there is refused at once). Returns what was seen; passed False with the reason when the bound ran out.
  quiet(the last GATE_WINDOW idle samples): why the box is not quiet by gate 5's own criterion, or None
  (workflow/session_ab.quiet_reason); while it says why, a timing gate keeps waiting, saying so every QUIET_SAY_S, up to
  quiet_wait_s before the first arm (then refused: the reason) and up to the bound after it (then the arm is invalid and
  run again). A count-only gate (bound_s 0) never waits for it."""
  from boltbeam.collectors.providers import gpu_free
  free = free or gpu_free
  t0, temps, idle, kern, said = clock(), [], [], [], -QUIET_SAY_S
  mark = cpu_mark(None)
  samples=[]
  while True:
    held = free(backend) if backend else {"free": True, "reason": ""}
    s = source.sample() if source else {}
    limit = source.power_limit_w() if source else None
    if s.get("temp_c") is not None:
      temps.append((clock(), float(s["temp_c"])))
    m = cpu_mark(None)
    if clock() - t0 >= GATE_INTERVAL_S / 2:  # a sample spans a sleep: the first one spans only this loop's reads (ms)
      idle.append(foreign_cores(mark, m))
      kern.append(kernel_cores(mark, m))
      samples.append(cpu_leaders(mark,m))
    mark = m
    off_cap = cap_w is not None and limit is not None and abs(limit - cap_w) >= LIMIT_STEP_W
    still = cooling(temps) if source and temps else False
    waited = clock() - t0
    why = (held["reason"] if not held["free"] else _words("gate_cap", limit=limit, cap=cap_w) if off_cap
           else _words("gate_cooling") if still is not False else None)
    few = bound_s != 0.0 and len(idle) < GATE_WINDOW   # a timing gate samples the idle at least GATE_WINDOW seconds, a GPU sampler or not (gate 5's quiet level)
    loud = quiet(idle[-GATE_WINDOW:]) if quiet and bound_s != 0.0 and why is None and not few else None
    if loud:
      peaks=[max((s[k] for s in samples[-GATE_WINDOW:] if k in s),key=lambda p:p["ticks"],default=None) for k in ("kernel","process")]
      loud+="; peak observed "+(", ".join(f"{p['name']} pid {p['pid']}" for p in peaks if p) or "unknown")
      why = loud
      if say and waited >= said + QUIET_SAY_S:
        said = waited
        say(_words("gate_waiting_quiet", why=loud, s=waited, most=quiet_wait_s if bound_s is None else bound_s))
    if (why is None and not few) or (bound_s is None and (not held["free"] or off_cap)) or (bound_s is not None and waited >= bound_s and (not few or not held["free"] or off_cap)) \
       or (loud and bound_s is None and waited >= quiet_wait_s):
      return {"passed": why is None, "why": why, "waited_s": round(waited, 1), "power_limit_w": limit,
              "cpu_samples":samples,
              "temp_c": temps[-1][1] if temps else None, "foreign_cores": [round(x, 3) for x in idle if x is not None],
              **({"kernel_cores": [round(x, 3) for x in kern if x is not None]} if any(x is not None for x in kern) else {})}
    sleep(GATE_INTERVAL_S)


# --- one arm -------------------------------------------------------------------------------------------------------

def _group_alive(pgid:int) -> bool:
  try:
    os.killpg(pgid, 0)
    return True
  except (ProcessLookupError, PermissionError):
    return False


def stop(process, timeout_s:float, *, sleep:Callable[[float], None] = time.sleep) -> dict[str, Any]:
  """SIGTERM to the server's process group; SIGKILL to it when the group has not exited within timeout_s; survived
  when it still has not after as long again."""
  pgid, t0, killed = process.pid, time.monotonic(), False
  try:
    os.killpg(pgid, signal.SIGTERM)
  except ProcessLookupError:
    pass
  while process.poll() is None or _group_alive(pgid):
    waited = time.monotonic() - t0
    if waited >= timeout_s and not killed:
      killed = True
      try:
        os.killpg(pgid, signal.SIGKILL)
      except ProcessLookupError:
        break
    elif waited >= 2 * timeout_s:  # SIGKILL did not take it (a process stuck in the driver): said, never waited on forever
      return {"seconds": round(waited, 2), "timeout_s": round(timeout_s, 1), "killed": True, "survived": True}
    sleep(0.1)
  return {"seconds": round(time.monotonic() - t0, 2), "timeout_s": round(timeout_s, 1), "killed": killed}


def gpu_gap(servers:list[Any], say:Callable[[str], None], *, run:Callable[..., Any] | None = None) -> dict[str, Any] | None:
  """Between two arms, none of this run's servers up: the GPU lock's holder runs queued count-only jobs now (gpu_run
  hands its job GPU_RUN_GAP, the gap command; the box's own queue, engine-blind). None when GPU_RUN_GAP is unset. Never
  called while a server this run started is alive (a gap inside a replay would time the other job): said, not offered."""
  cmd = os.environ.get("GPU_RUN_GAP")
  if not cmd: return None
  t0, start = time.monotonic(), now_words()
  if up := [p.pid for p in servers if p.poll() is None or _group_alive(p.pid)]:
    return {"start": start, "seconds": 0.0, "rc": None, "granted": 0, "why": _words("gap_server_up", pids=up)}
  try:
    got = (run or subprocess.run)([cmd], capture_output=True, text=True, timeout=3600)  # gpu_gap: grants for 15 min, a job at most 30, 2 to idle
  except (OSError, subprocess.TimeoutExpired) as e:   # no gap command, or one that never returned: said, and the run stops
    got = subprocess.CompletedProcess([cmd], 1, "", f"{type(e).__name__}: {e}")
  try:
    out = json.loads((got.stdout.strip().splitlines() or ["{}"])[-1])
  except ValueError:
    out = {}
  gap = {"start": start, "seconds": round(time.monotonic() - t0, 1), "rc": got.returncode, **out}
  if got.returncode and not gap.get("why"):   # a gap command that failed without saying why: its own output's tail
    gap["why"] = (got.stdout + got.stderr)[-300:] or f"exit {got.returncode}"
  if gap.get("granted") or gap.get("why"):
    say(_words("gap", n=gap.get("granted", 0), s=gap["seconds"], why=gap.get("why") or "VRAM idle at open and close"))
  return gap


def repeat_share(text:str) -> float | None:
  """The longest span of the text that occurs in it twice (overlapping or not), as a share of its length: a reply that
  loops repeats most of itself, real text a few percent (rolling hash, binary search on the span's length)."""
  xs, mod, base = [ord(c) for c in text], (1 << 61) - 1, sys.maxunicode + 2  # a base above every code point: no two spans share a hash by digit carry
  def twice(m:int) -> bool:
    h, top, seen = 0, pow(base, m - 1, mod), set()
    for i, x in enumerate(xs):
      h = ((h - (xs[i - m] * top if i >= m else 0)) * base + x) % mod
      if i >= m - 1 and (h in seen or seen.add(h)): return True
    return False
  lo, hi = 0, len(xs) - 1
  while lo < hi:
    m = (lo + hi + 1) // 2
    lo, hi = (m, hi) if twice(m) else (lo, m - 1)
  return lo / len(xs) if xs else None


def drives(argv:list[str], sysfs:str = "/sys/dev/block") -> set[str]:
  """The whole drives holding the files a command names, by the name /proc/diskstats gives them (none off Linux)."""
  nodes = [pathlib.Path(sysfs, f"{os.major(d)}:{os.minor(d)}").resolve() for d in {os.stat(a).st_dev for a in argv if os.path.isfile(a)}]
  return {n.parent.name if (n / "partition").exists() else n.name for n in nodes if n.exists()}


SECTORS_MIB = 2048  # /proc/diskstats counts 512-byte sectors
MS_WRAP = 1 << 32   # and prints a drive's ms as an unsigned int, which wraps (a busy drive: in weeks)
READS, WRITES = (3, 5, 6), (7, 9, 10)   # its fields after major, minor and name: completed, (merged,) sectors, ms


def drive_sample(names:set[str], proc:str = "/proc/diskstats") -> dict[str, Any]:
  """Those drives' counters since boot, one row a drive: reads completed, sectors read, ms reading, then the writes' three."""
  if not names:
    raise LookupError("no file of the command is on a block device")
  rows = {f[2]: [int(f[k]) for k in (*READS, *WRITES)] for f in map(str.split, pathlib.Path(proc).read_text().splitlines()) if f[2] in names}
  if missing := names - set(rows):
    raise LookupError(f"{proc} has no row for {', '.join(sorted(missing))}")
  return {"drive": rows}


def drive_window(samples:list[dict[str, Any]], why:str | None = None) -> dict[str, Any]:
  """What the drives did over a window: reads and writes, MiB and ms each (queueing included), and each sampling step as
  [s into the window, MiB/s, reads/s, ms a read, MiB/s written]. Every program's count. {"why"}: not measured, and the reason."""
  got = [s for s in samples if s.get("drive")]
  if why or len(got) < 2:
    return {"why": why or "under two readings in the turn"}
  def step(a, b):
    d = [[y - x for x, y in zip(a["drive"][k], b["drive"][k])] for k in a["drive"]]
    n, sec, ms, wn, wsec, wms = (sum(col) for col in zip(*[(r, s, m % MS_WRAP, w, ws, wm % MS_WRAP) for r, s, m, w, ws, wm in d]))
    return n, sec / SECTORS_MIB, ms / n if n else None, wn, wsec / SECTORS_MIB, wms / wn if wn else None
  if any(y < x for a, b in zip(got, got[1:]) for k in a["drive"] for i, (x, y) in enumerate(zip(a["drive"][k], b["drive"][k])) if i % len(READS) < len(READS) - 1):
    return {"why": "the drive's counters went back"}
  n, mib, ms, wn, wmib, wms = step(got[0], got[-1])
  rows = [(a["t"] - got[0]["t"], b["t"] - a["t"], step(a, b)) for a, b in zip(got, got[1:]) if b["t"] > a["t"]]
  return {"reads": n, "read_mib": round(mib, 1), "ms_a_read": ms and round(ms, 3), "writes": wn, "write_mib": round(wmib, 1), "ms_a_write": wms and round(wms, 3),
          "temp_c": max((v for k, v in host_temps().items() if k.startswith(("nvme", "drivetemp"))), default=None),   # as the turn ends
          "steps": [[round(t, 1), round(q[1] / dt), round(q[0] / dt), q[2] and round(q[2], 3), round(q[4] / dt)] for t, dt, q in rows]}


def drive_words(d:dict[str, Any] | None) -> str:
  return f"not measured: {(d or {}).get('why', 'an older record')}" if not d or "why" in d else f"{d['read_mib']:.0f} MiB" + (f" at {d['ms_a_read']} ms a read" if d["reads"] else "") + (f", {d['write_mib']:.0f} MiB written" if d.get("write_mib") else "") + (f", {d['temp_c']:.0f} C" if d.get("temp_c") else "")


def decode_clocks(samples):
  from collections import Counter
  def state(p):return "P"+str(p) if type(p) is int and 0<=p<=15 else "unknown"
  counts=Counter(state(s.get("pstate"))+"@"+str(s.get("mem_mhz") or "unknown") for s in samples)
  return dict(samples=len(samples),state_at_mem_mhz=dict(counts))


def row(i:int, got:dict[str, Any], gap:float, want:int | None, foreign:float | None, load:float | None, tw:dict[str, Any],
        kernel:float | None = None) -> dict[str, Any]:
  """One turn's row from a request's answer (stream_chat / replay.forward), the client's clock and the GPU over it."""
  tm, us = got["timings"], got["usage"]
  return {"i": i, "gap_s": gap, "reply_wanted": want, "prompt_tokens": us.get("prompt_tokens"),
          "cache_n": tm.get("cache_n"), "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
          "predicted_n": tm.get("predicted_n") or us.get("completion_tokens"), "predicted_ms": tm.get("predicted_ms"),
          "draft_n": tm.get("draft_n"), "draft_accepted": tm.get("draft_n_accepted"),
          **{k: tm[k] for k in ("decode_steps", "decode_window_tokens", "spec_rounds", "spec_bypass", "spec_fallback", "timings_from") if tm.get(k) is not None},   # an engine's own step count (Basalt's windows) and where an adapter read the timings
          # the reply's characters by channel, where its stream separates them
          "reasoning_chars": (got.get("chars") or {}).get("reasoning"), "content_chars": (got.get("chars") or {}).get("content"),
          "ttft_ms": (got["t_first"] - got["t_sent"]) * 1e3, "send_ms": (got["t_sent"] - got["t_send"]) * 1e3,
          "wall_ms": (got["t_last"] - got["t_send"]) * 1e3, "sha256": hashlib.sha256(got["text"].encode()).hexdigest(),
          "foreign_cores": foreign, "kernel_cores": kernel, "load1": load, "sm_mhz": (tw.get("sm_mhz") or {}).get("mean"), "temp_c_max": tw.get("temp_c_max"),
          "span_ns": [int(got["t_send"] * 1e9), int(got["t_last"] * 1e9)]}


def play(eng:dict[str, Callable[..., Any]], url:str, session:dict[str, Any], lengths:list[float] | None,
         gaps:list[float] | None, history:str, pgid:int | None, tele, say:Callable[[str], None], span:list[int],
         sleep:Callable[[float], None] = time.sleep, fill:dict[str, Any] | None = None, trace:dict[str, Any] | None = None,
         texts:dict[int, str] | None = None, mem:Callable[[], Any] | None = None, excuse:str | None = None,
         capture:dict[str, Any] | None = None) -> list[dict[str, Any]]:
  """The session's turns span[0]..span[1], one row each: the server's timings, the client's clock from the last
  request byte, the reply's sha256, other programs' CPU while the turn ran, the GPU clock and temperature over it.
  A span that starts past turn 1 first fills the cache, untimed, with the history up to the user message before it
  (the recorded replies): the first timed turn then processes what it would in a full run with the recorded history.
  fill: where the fill's own timings go. trace (--trace-windows): its capture opens before a window's first turn and
  closes after its last; every row holds its request's span on the monotonic clock (span_ns) and its window (win).
  mem: called after each turn (the server's memory sampled, run_arm). capture (--capture-turns): around each listed turn
  the engine's capture is armed (its arm file holds turn-<i>), and disarmed after it."""
  msgs, rows, win = [{"role": "system", "content": session.get("system", "")}], [], None
  for t in session["turns"][:span[0] - 1]:
    msgs += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["assistant"]}]
  if span[0] > 1:
    got = eng["chat"](url, msgs[:-1], 1)
    if fill is not None:
      fill.update(turns=span[0] - 1, prompt_tokens=got["usage"].get("prompt_tokens"), prompt_ms=got["timings"].get("prompt_ms"),
                  wall_ms=(got["t_last"] - got["t_send"]) * 1e3)
  for i, t in enumerate(session["turns"][span[0] - 1:span[1]], span[0]):
    gap = float(gaps[i - 1]) if gaps else float(t.get("gap_s") or 0.0)  # a live recording carries its own (the agent's tool time)
    if gap:
      sleep(gap)
    msgs.append({"role": "user", "content": t["user"]})
    want = int(lengths[i - 1]) if lengths else t["reply_tokens"]
    direct = t.get("request",{}).get("path")=="/v1/completions"
    if direct and want!=t["reply_tokens"]: raise ValueError("cannot override direct token reply length")
    if trace and i in trace["starts"]:
      win = trace["starts"][i]
      trace["start"](win)
    if mem:
      mem(i, "a")   # the server's memory at the turn's own marks: its share of the turn's page allocations
    if capture and i in capture["turns"]:
      capture_arm(capture, f"turn-{i}")
    a, load = cpu_mark(pgid, (trace or {}).get("excuse") or excuse), load1()
    try:  # a live recording's turn is the agent's request, sent exactly as recorded (collectors/live_session)
      cache={"expected_cache":t["expected_cache"]} if direct and t.get("expected_cache") else {}
      got = eng["raw"](url, t["request"]["path"], t["request"]["body"], **cache) if "request" in t else eng["chat"](url, msgs, want)
    except Exception:
      if trace and win:
        trace["abort"]()  # close the open capture, so the tracer session does not outlive the turn
      raise
    finally:
      if capture:
        capture_arm(capture, None)
    b = cpu_mark(pgid, (trace or {}).get("excuse") or excuse)
    tm = got["timings"]
    tw = tele.summary(got["t_send"], got["t_last"]) if tele else {}
    rows.append({**row(i, got, gap, want, foreign_cores(a, b), load, tw, kernel_cores(a, b)), "win": win, "cpu_leaders":cpu_leaders(a,b),
                 **({"decode_clocks":decode_clocks(tele.window(got["t_first"],got["t_last"]))} if hasattr(tele,"window") and got.get("t_first") is not None else {}),
                 "drive": drive_window(tele.window(got["t_send"], got["t_last"]), tele.extra_why or tele.reason) if hasattr(tele, "extra_why") else {"why": "no sampler"},
                 **({"recorded_match": got["sha256"] == t.get("reply_sha256")} if "request" in t and not direct else {})})
    if texts is not None:
      texts[i] = got["text"]
    stop = mem(i, "b") if mem else None
    if trace and i in trace["stops"]:
      trace["stop"](win)
      win = None
    msgs.append({"role": "assistant", "content": got["text"] if history == "own" else t["assistant"]})
    say(f"  turn {i}: prompt {tm.get('prompt_ms') or 0:.0f} ms, TTFT {rows[-1]['ttft_ms']:.0f} ms" + f", drive {drive_words(rows[-1]['drive'])}")
    if stop:   # run_arm's read-back rule already holds: the turns so far are the arm's
      break
  return rows


# --- --capture-turns: the engine's tensor capture, armed around chosen turns -------------------------------------------
def capture_row(engine:str) -> dict[str, Any]:
  """The engine's capture row (data/engine_adapters.json kernel_list.capture): its switch, arm file, the switches it needs
  set and the file schema; refused by name for an engine with none."""
  row = list_gate.row(engine).get("capture")
  if not row: raise Refused(_words("capture_no_row", engine=engine))
  return row


def _profile_check_arm(engine, env, guarded):
  """A separate diagnostic mode. The normal graph and count-only paths never mix."""
  cap = capture_row(engine)
  if not (guarded and cap.get("profile_switch") and env.get(cap["profile_switch"]) == "1"
          and env.get(cap["armed_check_switch"]) == "1" and all(env.get(k) == v for k, v in cap["needs"].items())):
    raise ValueError("CHECK profiling requires a guarded armed list, native profiling and disabled graphs")


def scoped_check_capability(engine:str, program:str | pathlib.Path | None) -> dict[str, Any]:
  """Independent CHECK IDs require a reviewed actual server/library tuple, never merely an env marker."""
  row = (list_gate.row(engine).get("capture") or {}).get("scoped_check") or {}
  binary = pathlib.Path(program).resolve() if program else None
  if (row.get("filter") != "exact" or not row.get("entries_switch") or binary is None or
      not any(files and binary.name in files and all((binary.parent / name).is_file() and
          _digest(binary.parent / name) == sha for name, sha in files.items())
          for proof in row.get("builds") or [] for files in [proof.get("files") or {}])):
    raise ValueError("independent armed CHECK IDs require a registered scoped_check server/library tuple")
  return row


def armed_check_ids(engine:str, env:dict[str, str], ids:list[str], capture_enabled:bool,
                    program:str | pathlib.Path | None = None, *, arithmetic_receipt=False) -> list[str] | None:
  row = list_gate.row(engine).get("capture") or {}
  switch = row.get("armed_check_switch")
  separate = (row.get("scoped_check") or {}).get("entries_switch")
  independent = separate is not None and separate in env
  reject_if("LLAMA_ARCHIVE_TRIPWIRE_ARM" in env and "GGML_ARCHIVE_BINDING" not in env, "archive tripwire requires GGML_ARCHIVE_BINDING")
  # The archive runtime binds all entries. CAPTURE_ENTRIES can restrict writes to disk only.
  if "GGML_ARCHIVE_BINDING" in env:
    mode=env.get("GGML_ARCHIVE_MODE")
    if arithmetic_receipt:
      reject_if(mode!="historical-f16" or not env.get("GGML_ARCHIVE_F16_CONTROL") or env.get("GGML_ARCHIVE_ENTRY")!="all","invalid archived arithmetic fault receipt")
    elif env.get("GGML_ARCHIVE_ENTRY")!="all" or mode not in ("clean","preflight"):
      raise ValueError("combined archive CHECK requires entry all and clean or preflight mode")
    bad=[k for k in (switch,separate,"GGML_CUDA_EXT_KERNELS_CHECK_COVERAGE") if k and k in env]
    if "GGML_CUDA_EXT_KERNELS_CHECK_HOST_FALLBACK" in env and (mode!="clean" or env.get("GGML_ARCHIVE_BACKEND")=="host"):
      bad.append("GGML_CUDA_EXT_KERNELS_CHECK_HOST_FALLBACK")
    if bad: raise ValueError("combined archive CHECK forbids "+", ".join(bad))
  if switch not in env:
    if independent:raise ValueError(f"{separate} requires armed CHECK mode")
    return None
  selector = separate if independent else row["entries_switch"]
  selected = env.get(selector, "").split(",")
  if conflict := [k for k in row.get("armed_check_forbidden_env", []) if env.get(k)]:
    raise ValueError(f"{switch} refuses runtime library overrides: {', '.join(conflict)}")
  if not capture_enabled or env[switch] != "1" or any(env.get(k) != v for k, v in row["needs"].items()):
    raise ValueError(f"{switch}=1 needs --count-only --capture-turns and the engine's capture check switches")
  def exact(xs):
    return bool(xs) and len(xs) == len(set(xs)) and all(x not in (".", "..") and re.fullmatch(r"[A-Za-z0-9_.-]+", x) for x in xs)
  if not exact(selected) or not set(selected) <= set(ids):
    raise ValueError(f"{switch} needs unique exact {selector} IDs in the arm's declared list")
  if independent:
    scoped_check_capability(engine, program)
    reject_if(env.get("LD_LIBRARY_PATH") != str(pathlib.Path(program).resolve().parent), "independent armed CHECK requires the registered server's explicit runtime library path")
    physical = env.get(row["entries_switch"], "").split(",")
    reject_if(not exact(physical) or not set(physical) <= set(selected), "physical CAPTURE IDs must be a nonempty exact subset of armed CHECK IDs")
  return selected


def frontier_arm(engine:str, paths:list[str], program:str, env:dict[str, str], *, wrapped:bool = False,
                 count_only=False, verify_build:Callable[..., dict[str, Any]] | None = None) -> tuple[dict, dict]:
  from boltbeam.search.kernel_list import FRONTIER_CONTRACT, V4, V5, frontier_launches, validate_frontiers
  guarded = []
  for path in paths:
    try: doc = json.loads(pathlib.Path(path).expanduser().read_text())
    except FileNotFoundError: continue  # list preflight independently rejects missing files
    validate_frontiers(doc)
    if doc.get("schema")==V4 or doc.get("schema")==V5 and any(frontier_launches(e) for e in doc.get("entries") or []): guarded.append(doc)
  graph="GGML_ARCHIVE_GRAPH_PROOF" in env
  if graph and not (count_only and len(paths)==len(guarded)==1 and engine=="llama.cpp" and
                    "LLAMA_ARCHIVE_TRIPWIRE_ARM" not in env and "GGML_CUDA_DISABLE_GRAPHS" not in env):
    raise ValueError("graph proof requires a count-only guarded archive arm")
  if not guarded: return {}, {}
  if wrapped: raise ValueError("stream frontier requires the verified server directly, without --wrap")
  reject_if(list_gate.check_mode(env, engine) != (graph or "GGML_CUDA_DISABLE_GRAPHS" in env), "stream frontier requires uncaptured CHECK and CUDA graphs for timing")
  path = pathlib.Path(program).resolve()
  reject_if(any(env.get(k) for k in ("LD_PRELOAD","LD_AUDIT","GGML_BACKEND_PATH")) or env.get("LD_LIBRARY_PATH")!=str(path.parent), "stream frontier requires the selected server's explicit runtime library path and no backend overrides")
  if verify_build is None: raise ValueError("stream frontier requires a source-build verifier")
  proof = verify_build(engine, str(path), capability=FRONTIER_CONTRACT)
  if proof.get("policy")=="llama.cpp.profile-archive-source.v1" and list_gate.check_mode(env,engine):
    reject_if(not env.get("GGML_ARCHIVE_BINDING") or not env.get("GGML_ARCHIVE_BINDING_SHA256"), "archive CHECK requires explicit binding and hash")
  reject_if(any(doc.get("engine") != {"name": engine, "builds": [proof["commit"]]} for doc in guarded), "stream-frontier list must be keyed to the selected engine's full source commit")
  if graph:
    runtime_env, trial_pin = owner_import("boltbeam.workflow.archive_window", "runtime_env", "trial_pin")
    expected=runtime_env(trial_pin(path),pathlib.Path(paths[0]),pathlib.Path(env.get("GGML_ARCHIVE_BINDING","")),env.get("GGML_ARCHIVE_ROOT"),backend="graph")
    if not expected.items()<=env.items(): raise ValueError("unbound archive graph CHECK")
  return frontier.requirements(e for document in guarded for e in document["entries"]), proof


def capture_turns(text:str | None, span:list[int]) -> list[int]:
  """--capture-turns "1,31,42": turns inside the played span, each once, in order."""
  try:
    got = [int(x) for x in (text or "").split(",") if x.strip()]
  except ValueError:
    raise Refused(_words("capture_bad_turns", text=text, a=span[0], b=span[1])) from None
  if not got or sorted(set(got)) != got or not all(span[0] <= i <= span[1] for i in got):
    raise Refused(_words("capture_bad_turns", text=text, a=span[0], b=span[1]))
  return got


def capture_arm(capture:dict[str, Any], label:str | None) -> None:
  """Arm the engine's capture for one turn (its arm file holds the label), or disarm it (None: the file removed)."""
  f = pathlib.Path(capture["dir"]) / capture["row"]["arm_file"]
  if label is None:
    f.unlink(missing_ok=True)
  else:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(label + "\n")


def capture_env(capture:dict[str, Any], env:dict[str, str]) -> str | None:
  """The capture's switch set in the arm's environment (its folder), or why the arm cannot capture: a switch the capture
  needs (the engine's check mode, graphs off) not set as the row states."""
  row = capture["row"]
  if bad := [f"{k}={v}" for k, v in row["needs"].items() if env.get(k) != v]:
    return _words("capture_needs", needs=" ".join(bad))
  env[row["switch"]] = str(capture["dir"])
  return None


def tripwire_plan(turns,span):
  """Only direct token requests have known row counts before tokenization. The device receipt still decides."""
  INDEXED_PROMPT_ROWS = owner_import("boltbeam.search.dispatch", "INDEXED_PROMPT_ROWS")
  lo,hi=INDEXED_PROMPT_ROWS
  ids=[]
  for i in range(span[0],span[1]+1):
    t=turns[i-1]
    req=t.get("request") or {}
    if req.get("path")=="/v1/completions" and lo<=len(req["body"]["prompt"])-t.get("expected_cache",0)<=hi: ids.append(i)
  return dict(group="indexed_q8_depth",rows=[lo,hi],direct_witness_turns=ids,
              status="planned, verify at exit" if ids else "unknown: include an indexed prompt witness before capture")


def tripwire_gaps(text,arm):
  seen={}
  for tag,group,n,trips in re.findall(r"(?m)^LLAMA_ARCHIVE_TRIPWIRE_GROUP v1 (\S+) \S+ (\S+) (\d+) (\d+)$",text):
    if tag==arm: seen[group]=seen.get(group,0)+int(n)
  return sorted(k for k,v in seen.items() if not v)


def clean_tripwire(text, arm):
  """Require the armed engine's own final verdict, even if replies finished normally."""
  tag = "v1 " + arm
  return bool(arm) and re.findall(r"(?m)^LLAMA_ARCHIVE_TRIPWIRE_(ARM|END|HIT|REFUSED) (.*)$", text)==[("ARM",tag),("END",tag+" clean")]


def captured(capture:dict[str, Any], turns:list[int], log:str | None) -> dict[str, Any]:
  """What the run captured: per armed turn the capture files the engine wrote (the row's schema), the turns with none, and
  the engine's budget line if it stopped capturing."""
  d, row = pathlib.Path(capture["dir"]), capture["row"]
  got = {}
  for i in turns:
    files = sorted((d / f"turn-{i}").glob("*.json")) if (d / f"turn-{i}").is_dir() else []
    def schema(f:pathlib.Path) -> str | None:
      try:
        return json.loads(f.read_text()).get("schema")
      except (OSError, ValueError):   # a file cut short (the server stopped mid-write): not a capture
        return None
    got[str(i)] = [str(f.relative_to(d)) for f in files if schema(f) == row["schema"]]
  full = re.search(row["budget_line"], log or "")
  return {"dir": str(d), "turns": got, "missing": [i for i in turns if not got[str(i)]], **({"budget_reached": full.group(0)} if full else {})}


def log_of(out:str | os.PathLike, arm:dict[str, Any]) -> pathlib.Path:
  """An arm run's server log in the record's folder (its run index in the plan: pair, else block; its attempt)."""
  return pathlib.Path(out) / "logs" / f"{arm.get('pair', arm['block']) + 1}-{arm['name']}-{arm['attempt'] + 1}.log"


def named_files(switches:dict[str, str | None]) -> tuple[dict[str, str], dict[str, dict[str, str | None]]]:
  """The files the arm's switches name, hashed at its start ({absolute path: sha256}; a relative path is the server's,
  which runs in this process's folder, so it is resolved against it), and of those that are BoltBeam kernel lists, each
  entry's kernel file beside the list hashed ({list: {entry id: sha256, or None when the file is missing}}; a launches
  entry's: identity.sequence of its launches' files): the kernel an engine that loads the entry runs."""
  from boltbeam.search.identity import sequence
  files, lists = {}, {}
  for v in switches.values():
    p = pathlib.Path(v).expanduser() if v else None
    try: regular = p is not None and p.is_file()
    except OSError as e:
      if e.errno != errno.ENAMETOOLONG: raise
      continue   # arbitrary switch values need not be filesystem paths
    if not regular: continue
    p = pathlib.Path(os.path.abspath(p))
    files[str(p)] = _digest(p)
    if switches.get("BB_TEACHER_SPLIT_BYTES") and switches.get("BB_TEACHER_READ")==v:
      tail=pathlib.Path(os.environ["XDG_RUNTIME_DIR"])/(p.name+".tail")
      files[str(tail)]=_digest(tail)
    with p.open("rb") as probe:
      if b"\x00" in probe.read(4096): continue
    try:
      doc = json.loads(p.read_text())
    except (OSError, ValueError):
      continue
    if isinstance(doc, dict) and doc.get("schema") in list_gate.KERNEL_LISTS:
      lists[str(p)] = {}
      for e in doc.get("entries") or []:   # a launches entry (hook R5): every launch's file, the sequence of their sha256s
        ks = [q.get("kernel") or {} for q in e.get("launches") or [] if "kv_stream" not in q] if isinstance(e, dict) and "launches" in e else [(e.get("kernel") or {}) if isinstance(e, dict) else {}]
        if ks and all(isinstance(k.get("file"), str) for k in ks):
          got = [_digest(p.parent / k["file"]) if (p.parent / k["file"]).is_file() else None for k in ks]
          lists[str(p)][e["id"]] = None if None in got else sequence(got) if "launches" in e else got[0]
  return files, lists


def kernel_load(log:str | None, engine:str) -> dict[str, Any] | None:
  """What the engine said it did with a kernel list, from its own log lines (the engine's row in
  data/engine_adapters.json, kernel_list.log): {loaded: [entry ids], dropped: {id: why}, unused: [why], refused: {id: why}};
  None when the engine's row reads no such lines or there is no log."""
  row = (_adapter(engine).get("kernel_list") or {}).get("log")
  if not row or log is None:
    return None
  pat = {k: re.compile(v) for k, v in row.items()}
  failure = pat["failure"].search(log) if "failure" in pat else None
  return {**({"failure": failure.group()} if failure else {}), "loaded": [m.group(1) for m in pat["loaded"].finditer(log)], "dropped": {m.group(1): m.group(2).strip() for m in pat["dropped"].finditer(log)},
          "unused": [m.group(2).strip() for m in pat["unused"].finditer(log)],
          "refused": {m.group(1): m.group(2).strip() for m in pat["refused"].finditer(log)} if "refused" in pat else {},
          **({"matched": sorted({m.group(1) for m in pat["matched"].finditer(log)})} if "matched" in pat else {}),
          **({"checks": {m.group(1): [int(g) for g in m.groups()[1:]] for m in pat["checks"].finditer(log)}} if "checks" in pat else {})}


def server_slots(argv:list[Any], env:dict[str, Any]) -> str | None:
  """A server command's slot count as stated: -np / --parallel, else LLAMA_ARG_N_PARALLEL in its env or this shell's (the
  server inherits it); None when unstated (the engine's default). The one reader for slot_refusals and pin_draft."""
  return flag_value([str(a) for a in argv], ("-np", "--parallel")) or {**os.environ, **env}.get("LLAMA_ARG_N_PARALLEL")


def slot_refusals(engine:str, env:dict[str, Any], argv:list[str]) -> list[str]:
  """Why a server command cannot run a switch it sets: for each switch set on (env: not empty, not 0) whose mod's shape
  row needs a count of server slots (data/mod_shapes.json slots, the mods by switch from the shipped index), when the
  command's -np (or LLAMA_ARG_N_PARALLEL) is not that count: llama-server's default is auto (4 slots), at which those
  mods turn themselves off. Empty: nothing to say."""
  from boltbeam.report.plain import words
  data = pathlib.Path(__file__).resolve().parents[1] / "data"
  rows = json.loads((data / "mod_shapes.json").read_text())["engines"].get(engine) or {}
  np = server_slots(argv, env) or "auto (4)"
  out = {}
  for m in json.loads((data / "ie_mods_index.json").read_text())["mods"]:
    need, sw = (rows.get(m["name"]) or {}).get("slots") if m.get("engine") == engine else None, (m.get("switch") or {}).get("name")
    if need is not None and sw and str(env.get(sw) or "0") != "0" and str(np).lstrip("0") != str(need):
      out[sw] = words()["mods"]["slots_refused"].format(switch=sw, mod=m["name"], need=need, slots=np, why=rows[m["name"]]["slots_why"])
  return list(out.values())


def switch_ignored(log:str | None, engine:str, env:dict[str, Any], *, arm=None) -> dict[str, str]:
  """{switch: the engine's words} for each switch set on in the server's environment that the engine's log says it
  turned off at load (the engine's row in data/engine_adapters.json, switch_log): a mod that never ran."""
  rules = _adapter(engine).get("switch_log") or {}
  pat = rules.get("ignored")
  ignored = {m.group(1): m.group(2).strip() for m in re.finditer(pat, log or "") if str(env.get(m.group(1)) or "0") != "0"} if pat else {}
  for name,pattern in rules.get("required_effect",{}).items():
    value=str(env.get(name) or "")
    by_mode=isinstance(pattern,dict)
    if not value or (by_mode and value in ("0","off")): continue
    regex=pattern.get(value) if by_mode else pattern.replace("{value}",re.escape(value))
    evidence=regex and re.search(regex,log or "")
    if not evidence: ignored.setdefault(name,"missing program submission for "+value if by_mode else "missing matching activation evidence")
    elif arm is not None: arm.setdefault("program_submissions",{})[name]=evidence[0]
    if name=="GGML_CUDA_DIRECT_CONV" and evidence and "BB_CONV_PROGRAM" in env:
      try:
        sites=json.loads(pathlib.Path(env["BB_CONV_PROGRAM"]).read_text())["direct_conv"]["sites"]
        expected={(s["node"],s["rows"]*s["channels"]) for s in sites}
        if not expected or len({i for i,_ in expected})!=len(sites): raise ValueError
      except (KeyError,TypeError,ValueError,OSError):
        ignored[name]="invalid direct convolution program"
        continue
      seen={(int(i),int(n)) for i,n in re.findall(regex,log)}
      if arm is not None: arm["conv_sites"]=sorted(seen)
      if seen!=expected: ignored[name]=f"missing node/words {sorted(expected-seen)}, unexpected {sorted(seen-expected)}"
  spec=rules.get("width_coverage",{})
  if spec and spec["request"] in env:
    name=spec["switch"]
    request=str(env[spec["request"]])
    mode=spec["modes"].get(str(env.get(name)))
    if mode is None or not re.fullmatch(r"[1-9][0-9]*(?::(?:matrix|few|packed))?(,[1-9][0-9]*(?::(?:matrix|few|packed))?)*",request):
      ignored[name]="invalid width coverage request or mode"
    else:
      required={int(item.partition(":")[0]):item.partition(":")[2] for item in request.split(",")}
      if len(required)!=len(request.split(",")): ignored[name]="duplicate width in coverage request"
      rows=[]
      for match in re.findall(spec["receipt"].replace("{mode}",str(mode)),log or ""):
        total,side_total,vectors,w,side,few,side_few,packed=(int(v or 0) for v in match)
        if w in required:
          count={"packed":packed,"matrix":total-vectors-few,"few":side_few,"":side}[required[w]]
          side_matrix=side_total-side-side_few
          valid=side<=vectors and side_few<=few and 0<=side_matrix<=total-vectors-few
          rows.append((w,count if valid else 0))
      missing=sorted(required.keys()-{w for w,n in rows if n})
      empty=sorted({w for w,n in rows if not n})
      if missing or empty: ignored[name]=f"missing widths {missing}, empty submissions {empty}"
      if arm is not None: arm["width_coverage"]=dict(required=sorted(required),matrix=sorted(w for w in required if required[w]=="matrix"),few=sorted(w for w in required if required[w]=="few"),packed=sorted(w for w in required if required[w]=="packed"),receipts=rows,missing=missing,empty=empty)
      if str(env.get(spec.get("target_check")))=="1":
        submitted=sorted({int(w) for w in re.findall(spec["target_receipt"],log or "")})
        absent=sorted(required.keys()-set(submitted))
        if absent: ignored[spec["target_check"]]="missing submitted target widths "+str(absent)
        if arm is not None: arm["width_coverage"].update(submitted=submitted,absent=absent)
  if arm is not None and rules.get("backend_windows"):
    fields=("windows","direct","captured","replayed","graphless")
    arm["graph_backend"]=[dict(graph=g,**dict(zip(fields,map(int,counts),strict=True)))
                          for g,*counts in re.findall(rules["backend_windows"],log or "")]
  chain=rules.get("draft_chain")
  if chain and chain["switch"] in env:
    fields=("injections","drafts","enabled","paired","flushed","refused")
    rows=[dict(zip(fields,map(int,m),strict=True)) for m in re.findall(chain["summary"],log or "")]
    if arm is not None: arm["draft_chain"]=rows
    if not rows or any(str(r["enabled"])!=str(env[chain["switch"]]) or r["refused"] or not r["drafts"] or
        not r["injections"] or bool(r["paired"])!=bool(r["enabled"]) or r["paired"]>r["drafts"] or
        r["paired"]+r["flushed"]!=r["injections"]*r["enabled"] for r in rows):
      ignored[chain["switch"]]="missing or inconsistent injection and draft launch counts"
  capture=rules.get("precapture")
  if capture and (str(env.get(capture["switch"]))=="1" or re.search(capture["summary"],log or "")):
    matches=re.findall(capture["summary"],log or "")
    rows=[dict(graph=g,shapes=int(s),built=int(b),captured=int(c),missed=int(m),capped=int(k)) for g,s,b,c,m,k,_ in matches]
    if arm is not None: arm["graph_setup"]=[dict(graph=g,host_ms=float(ms) if ms else None) for g,*_,ms in matches]
    if arm is not None: arm["graph_precapture"]=rows
    expected=sorted(re.findall(capture["created"],log or ""))
    if str(env.get(capture["switch"]))=="1" and (not rows or sorted(r["graph"] for r in rows)!=expected or
        any(not r["captured"] or r["missed"] or r["capped"] for r in rows)):
      ignored[capture["switch"]]="missing or incomplete graph precapture"

  profile=rules.get("input_profile")
  if profile and str(env.get(profile["switch"]))=="1":
    from boltbeam.workflow.session_map import fixed_input_profile
    try:
      rows=fixed_input_profile(log or "")
      seen={r["phase"] for r in rows if r["width"]}
      if arm is not None: arm["fixed_input_profile"]=rows
      missing=set(profile["phases"])-seen
      if missing: ignored[profile["switch"]]="missing width profile for "+", ".join(sorted(missing))
    except ValueError as exc:
      ignored[profile["switch"]]=str(exc)
  if pieces := rules.get("pieces"):   # A1: a piece an arm switched on that did not engage, refused, or printed nothing
    on = lambda sw: str(env.get(sw) or "0").lower() not in ("0", "off", "false", "no", "")
    got: dict[str, dict[str, Any]] = {}
    for m in re.finditer(pieces["line"], log or ""):   # process totals: the highest report= of a piece is its count
      g = got.setdefault(m["piece"], {"engaged": 0, "refused": 0, "prints": 0, "reason": None, "report": -1})
      g["prints"] += 1
      if (r := int(m.groupdict().get("report") or g["prints"])) >= g["report"]:
        g.update(report=r, engaged=int(m["engaged"]), refused=int(m["refused"]), reason=m["reason"].strip() if m["reason"].strip() not in ("", "-") else None)
    if arm is not None and got: arm["engagement_pieces"] = got
    lax = {p for p, sw in (pieces.get("switches_engaged_only") or {}).items() if on(sw)}
    wanted = {p: sw for p, sw in {**(pieces.get("switches_engaged_only") or {}), **pieces["switches"]}.items() if on(sw)}
    for p, sw in wanted.items():
      g, why = got.get(p), None
      if g is None: why = f"piece {p}: no engagement line in the log (switched on by {sw})"
      elif not g["engaged"] or (g["refused"] and p not in lax): why = f"piece {p}: engaged={g['engaged']} refused={g['refused']} reason={g['reason'] or '-'}"
      if why: ignored[sw] = f"{ignored[sw]}; {why}" if sw in ignored else why
  return ignored


def draft_sources(log:str | None, engine:str, turns:list[dict[str, Any]]) -> bool:
  """Tag each turn with draft_sources {type: {calls, drafts, tokens, accepted}}: the engine's cumulative per-source lines
  (spec_stats_log, data/engine_adapters.json), each print less the one before; the turns take consecutive prints, at the
  one offset whose tokens sum to each turn's draft_n (a warm-up's, a fill's, a hook's around them). False, nothing tagged,
  with no such lines or no offset, or more than one, that fits."""
  pat, prints, prev = (_adapter(engine).get("spec_stats_log") or {}).get("line"), [], {}
  for m in re.finditer(pat, log or "") if pat else ():
    if not prints or m["type"] in prints[-1]:  # a source again: the next request's print
      prints.append({})
    prints[-1][m["type"]] = {q: int(m[q]) for q in ("calls", "drafts", "tokens", "accepted")}
  for i, p in enumerate(prints):
    prints[i], prev = {x: {q: v - (prev.get(x) or {}).get(q, 0) for q, v in c.items()} for x, c in p.items()}, p
  want = [int(t.get("draft_n") or 0) for t in turns]
  fit = [j for j in range(len(prints) - len(turns) + 1) if [sum(c["tokens"] for c in p.values()) for p in prints[j:j + len(turns)]] == want]
  return len(fit) == 1 and bool([t.update(draft_sources=d) for t, d in zip(turns, prints[fit[0]:])])


def spec_types(command:list[str] | None, engine:str, env:dict[str, Any] | None = None) -> tuple[list[str], dict[str, str]]:
  """The draft sources a server command asks, every --spec-type given (the engine adds each, common/arg.cpp:4351) and its
  environment's (type_env), and the engine's pass rows by source (the draft row, data/engine_knobs.json)."""
  row = (owner_rows(pathlib.Path(__file__).resolve().parents[1] / "data" / "engine_knobs.json")["engines"].get(engine) or {}).get("draft") or {}
  argv, sep = [str(a) for a in command or []], row.get("type_sep", ",")
  vals = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == row.get("type_flag")] + [a.split("=", 1)[1] for a in argv if a.startswith(f"{row.get('type_flag')}=")]
  vals = vals or [str((env or {}).get(row.get("type_env") or "") or "")]
  return list(dict.fromkeys(x for v in vals for x in v.split(sep) if x)), row.get("source_passes") or {}


def model_drafted(turns:list[dict[str, Any]], command:list[str] | None, engine:str, env:dict[str, Any] | None = None) -> dict[int, int]:
  """Each turn's tokens drafted by sources that run a model pass {i: tokens}, by the command's --spec-type sources (the draft
  row's type_flag, type_sep, source_passes, data/engine_knobs.json): one source, all (none for a no-pass source); several,
  the model sources' tokens in draft_sources. A missing fact (no row, no per-source counts, a wrong sum) raises ValueError."""
  types, passes = spec_types(command, engine, env)
  if len(types) < 2:
    return {t["i"]: 0 if types and passes.get(types[0]) == "none" else int(t.get("draft_n") or 0) for t in turns}
  if bad := [x for x in types if x not in passes]:
    raise ValueError(f"--spec-type {','.join(types)}: no pass row for {', '.join(bad)} (data/engine_knobs.json draft.source_passes): whether its drafts run a model pass is not known")
  out = {}
  for t in turns:
    src, n = t.get("draft_sources"), int(t.get("draft_n") or 0)
    if (src is None and n) or sum(c["tokens"] for c in (src or {}).values()) != n:
      raise ValueError(f"turn {t['i']}: --spec-type {','.join(types)} drafts from {len(types)} sources and the record has " + ("no per-source draft counts for it (draft_sources: "
                       "the server's speculative statistics lines, printed at --log-verbosity 4)" if src is None else f"per-source tokens summing to "
                       f"{sum(c['tokens'] for c in src.values())}, not its draft_n {n}") + ": the draft head's passes cannot be told from its drafted tokens")
    out[t["i"]] = sum(c["tokens"] for x, c in (src or {}).items() if passes.get(x) == "model")
  return out


def run_model_drafted(run:dict[str, Any], folder:pathlib.Path, engine:str) -> dict[int, int]:
  """model_drafted of a recorded run, a mix's per-source counts read from its own server log (log_of) when its turns have none."""
  try:
    return model_drafted(run.get("turns") or [], run.get("command"), engine, run.get("switches"))
  except ValueError:
    if not ({"block", "attempt"} <= set(run) and (p := log_of(folder, run)).is_file() and draft_sources(p.read_text(errors="replace"), engine, run["turns"])):
      raise
  return model_drafted(run["turns"], run.get("command"), engine, run.get("switches"))


def expected_need(ctx:dict[str, Any], arm:dict[str, Any]) -> tuple[float | None, str]:
  """The memory an arm's server cannot give back (MiB) and where it comes from: --expect-need, else the most a valid run of
  this arm (else of any arm) in this record needed with nothing read back (memory.need_mib: anon + shmem + kernel + the
  file pages it maps; not memory.peak, which holds the load's cache the server fills to whatever room it finds)."""
  if ctx.get("expect_need_gib"):
    return ctx["expect_need_gib"] * 1024, "--expect-need"
  runs = [a for a in (ctx.get("record") or {}).get("arms") or [] if a.get("valid") and (a.get("memory") or {}).get("need_mib") and not a["memory"].get("refaults_mib")]
  for who, rows in ((arm["name"], [a for a in runs if a["name"] == arm["name"]]), ("another arm", runs)):
    if rows:
      return max(a["memory"]["need_mib"] for a in rows), f"this record's {who}"
  return None, "unknown (no earlier valid run, no --expect-need)"


def cache_prepare(ctx:dict[str, Any], arm:dict[str, Any], rec:dict[str, Any]) -> str | None:
  """Prepare cache state and reject insufficient capacity before starting a timing arm."""
  wrap, own = ctx["inputs"]["wrap"], "page_cache" in arm_keys(arm)
  if ctx.get("cache_state") in ("cold", "cold-release", "cold-prime") and not own:
    argv, env = arm_command(ctx["base"], ctx["arms"], arm, [])
    row = _adapter(ctx["inputs"]["engine"]).get("split_files")
    named = [*ctx["base"]["env"], *(k for a in ctx["arms"] for k in a["env"])]   # the run's own switches, never the client's environment (SHELL=/bin/bash)
    # from the command only, never the earlier servers' mapped files: the run's first arm has none, so every arm gets the same step
    files=cache_step.command_files(argv, env, named, row)
    for path in ctx["inputs"].get("cold_models",[]):
      if not pathlib.Path(path).is_file(): raise Refused(f"missing cold model: {path}")
      if path not in files: files.append(path)
    step = cache_step.set_cold(files, wrap)
  else:
    cg = cache_step.probe_cgroup(wrap)
    step = {"mode": "own" if own else "as-left", "probe_cgroup": cg, "limits": [r for r in cache_step.limits(cg) if r["path"] != cg] if cg else []}
  need, src = expected_need(ctx, arm)
  step["expected_need_mib"], step["expected_from"] = (round(need, 1) if need else None), src
  rec["cache_step"] = step
  room = cache_step.headroom(step, need)
  ctx["say"](f"session-ab: arm {arm['name']}: page cache {step['mode']}" + ("" if step.get("probe_cgroup") else " (the wrap's cgroup not found: nothing reclaimed, no room check)") + (f", {sum(1 for _ in step.get('files') or {})} files dropped" if step.get("files") else "")
             + "".join(f"; {r['path'].rsplit('/', 1)[-1]} room {((r['limit_mib'] or 0) - r['current_mib']) / 1024:.1f} GiB" for r in step.get("limits") or [] if r.get("limit_mib")))
  return _words("no_room", where=room, src=src) if room and not ctx.get("count_only") and not ctx.get("trace") else None


READY_S = 600.0   # the longest a model's load is waited on after /health answers (serve_argv's own start bound)


def readiness(eng:dict[str, Any], engine:str) -> str:
  """How a server of this engine is known ready, by its adapter's row (collectors/replay.REPLAY_ENGINES): `ready`, a loaded
  check polled after /health answers (a server that answers /health while its model loads), or `health_ready`, the
  engine's cited rule that /health answers only once the model is loaded. Neither: refused by name, before any server
  starts (a start time read off a probe that may answer before the load is not the server's start time)."""
  if "ready" in eng:   # as ready() polls it
    return "/health, then the adapter's loaded check"
  if eng.get("health_ready"):
    return "/health"
  raise Refused(_words("no_readiness", engine=engine))


def logged_load(log:str | None, eng:dict[str, Any]) -> dict[str, Any]:
  """The model's load time as the engine's own log states it, by the adapter's optional load_log row ({line: a pattern
  whose named groups min, s, ms, us (a timestamp) or sec (seconds) sum to the time; means: what that time spans, cited}):
  {seconds, means}; seconds None with `why` when the adapter has no row or the log has no such line. The first match."""
  row = eng.get("load_log")
  if not row:
    return {"seconds": None, "why": "the engine's adapter reads no load line"}
  m = re.search(row["line"], log or "")
  if m is None:
    return {"seconds": None, "why": "no load line in the server's log", "means": row["means"]}
  g = {k: float(v) for k, v in m.groupdict().items() if v is not None}
  return {"seconds": round(g.get("min", 0.0) * 60 + g.get("s", 0.0) + g.get("ms", 0.0) / 1e3 + g.get("us", 0.0) / 1e6 + g.get("sec", 0.0), 3),
          "means": row["means"]}


def reasoning_request(adapter:dict[str, Any], url:str) -> tuple[dict[str, Any], dict[str, Any]]:
  """Resolve how this server accepts the replay's reasoning request once per server."""
  facts = adapter["reasoning"](url) if "reasoning" in adapter else {"asked": "off", "effort_sent": None, "caps": None}
  bound = {**adapter, "chat": functools.partial(adapter["chat"], **facts["request"])} if facts.get("request") else adapter
  return bound, facts


def request_modes(mode:str) -> str:
  """--request's mode, or refused by name (replay.REQUEST_MODES)."""
  from boltbeam.collectors.replay import REQUEST_MODES
  if mode not in REQUEST_MODES:
    raise Refused(f"--request {mode!r}: one of {', '.join(REQUEST_MODES)}")
  return mode


def request_mode_of(record:dict[str, Any]) -> str:
  """The request mode a record's turns were sent in: its inputs' request_mode, ignore_eos when absent (every record before it)."""
  return (record.get("inputs") or {}).get("request_mode", "ignore_eos")


def mode_request(adapter:dict[str, Any], mode:str) -> tuple[dict[str, Any], dict[str, Any]]:
  """A non-default --request mode bound into the adapter's chat (its warm-up, fill and turns), and what it asks of the
  model's thinking: nothing (the template's default), as the 12-20 cross-engine requests asked."""
  from boltbeam.collectors.replay import REQUEST_MODE_WORDS
  return ({**adapter, "chat": functools.partial(adapter["chat"], request_mode=mode)},
          {"asked": f"the template's default (--request {mode})", "effort_sent": None, "caps": None, "words": REQUEST_MODE_WORDS[mode]})


def request_clock(got:dict[str, Any]) -> dict[str, Any]:
  """One unmeasured request's own readings (the warm-up, its repeat): TTFT from the last request byte and wall from the
  send, as row() reads a turn, and the prompt tokens the engine processed (timings prompt_n, None when not reported)."""
  return {"ttft_ms": round((got["t_first"] - got["t_sent"]) * 1e3, 3), "wall_ms": round((got["t_last"] - got["t_send"]) * 1e3, 3),
          "prompt_n": (got.get("timings") or {}).get("prompt_n")}


def ready(eng:dict[str, Any], url:str, process, *, clock:Callable[[], float] = time.monotonic,
          sleep:Callable[[float], None] = time.sleep) -> float:
  """Seconds waited, after /health answered, until the engine's adapter says the model is loaded (its `ready`: a server
  that answers /health while it loads); 0 for an engine without one. A server that exits or never loads fails the arm."""
  t0 = clock()
  while "ready" in eng and not eng["ready"](url):
    if process.poll() is not None:
      raise RuntimeError(f"the server exited (status {process.returncode}) before its model loaded")
    if clock() - t0 > READY_S:
      raise RuntimeError(f"the model was not loaded {READY_S:.0f} s after /health answered")
    sleep(0.2)
  return clock() - t0 if "ready" in eng else 0.0


def run_arm(ctx:dict[str, Any], arm:dict[str, Any], block:int, attempt:int, bound_s:float | None, pair:int | None = None) -> dict[str, Any]:
  """One fresh server for one arm through the gate, the session and the hang guard: its record. pair: the arm's run
  index in the plan (slots; = block in the default order), which names its log and replies."""
  k = block if pair is None else pair
  from boltbeam.adapters.llama_server_control import serve_argv
  from boltbeam.collectors import gpu_telemetry
  from boltbeam.collectors.replay import _version
  inp, say = ctx["inputs"], ctx["say"]
  if os.environ.get("GPU_RUN_SHORT") and not ctx.get("count_only") and not ctx.get("trace") and not ctx.get("timer"):   # every arm, session-live's live arm too: a short job is never a timing (a traced or timed arm is attribution)
    raise Refused(_words("short_needs_count_only"))
  probe = readiness(ctx["engine"], inp["engine"])   # refused before this arm's server starts (session-live calls run_arm without run)
  if (tr := ctx.get("trace")) is not None:  # a fresh tracer session per server start: a retry never reuses a closed one
    tr["name"] = f"bb-{os.getpid()}-{k + 1}-{attempt + 1}"
    tr["gates"] = {}
  argv, env = arm_command(ctx["base"], ctx["arms"], arm, (tr["cap"]["launch"](tr["cap"]["tool"], tr["name"], *tr["attach"]) if tr else []) + inp["wrap"])
  env["BOLTBEAM_SERVER_RUN"] = os.urandom(16).hex()   # inherited: an engine in its own process group (Basalt setpgid) is the server (gate 5)
  excuse = f"BOLTBEAM_SERVER_RUN={env['BOLTBEAM_SERVER_RUN']}"
  if tr:
    env["BOLTBEAM_TRACE_RUN"] = os.urandom(16).hex()
    tr["excuse"] = f"BOLTBEAM_TRACE_RUN={env['BOLTBEAM_TRACE_RUN']}"
  binary = pathlib.Path(arm["binary"] or ctx["base"]["argv"][0]).expanduser()
  cap = None
  if ctx.get("capture"):   # --capture-turns: this run's own folder (a retry never mixes with an earlier attempt's files)
    cap = {**ctx["capture"], "dir": ctx["out"] / "captures" / f"{k + 1}-{arm['name']}-{attempt + 1}"}
    if why := capture_env(cap, env):
      return {"name": arm["name"], "block": block, **({"pair": pair} if pair is not None else {}), "attempt": attempt, "valid": False, "why": why}
    shutil.rmtree(cap["dir"], ignore_errors=True)
  if tm := ctx.get("timer"):   # --host-functions: the timer first in the server's preload, its records under OUT/hf (named as the log is)
    prefix = ctx["out"] / "hf" / f"{k + 1}-{arm['name']}-{attempt + 1}"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for old in prefix.parent.glob(f"{prefix.name}.*.tsv"):   # a run of this name before a --resume: never read as this one's
      old.unlink()
    env = tm.launch_env(inp["host_functions"]["builds"][arm["binary"] or ctx["base"]["argv"][0]]["library"], prefix, env)
  rec: dict[str, Any] = {"name": arm["name"], "block": block, **({"pair": pair} if pair is not None else {}), "attempt": attempt, "valid": False, "why": None,
                         "binary": {"path": str(binary), "sha256": _digest(binary) if binary.is_file() else None,
                                    "version": _version(binary) if binary.is_file() else None},
                         "switches": {k: env.get(k) for a in ctx["arms"] for k in a["env"]}, **({"host_functions": {"prefix": str(prefix.relative_to(ctx["out"])), "program": arm["binary"] or ctx["base"]["argv"][0]}} if tm else {})}
  rec["files"], rec["kernels"] = named_files(rec["switches"])  # what binds an arm to the kernel it ran
  try:   # the entries the arm's list declares: each must load
    named = list_gate.named(inp["engine"], env)
    rec["declared"] = ids = list_gate.declared(named)
    guarded, frontier_build = frontier_arm(inp["engine"], named, str(binary), env, count_only=inp.get("count_only") is True, wrapped=bool(inp["wrap"] or tm), verify_build=ctx.get("verify_build"))
    if inp.get("profile_check"):
      _profile_check_arm(inp["engine"], env, guarded)
    if guarded and tr:
      frontier_trace = owner_import("boltbeam.collectors.frontier_trace")
      tool = frontier_trace.tool_path(tr["cap"]["tool"])
      reject_if(ctx["backend"] != "CUDA" or (list_gate.check_mode(env, inp["engine"]) and not inp.get("profile_check")), "guarded attribution requires native CUDA graph timing mode")
      argv[0] = tr["cap"]["tool"] = tool
    check_ids = armed_check_ids(inp["engine"], env, ids, cap is not None, binary)
    if check_ids is not None:
      rec["armed_check_ids"] = check_ids
  except (ValueError, OSError, CoreRefused) as e:   # a list that cannot be read now: unknown, never unchecked
    rec["not_loaded"] = [str(e)]
    rec["why"] = _words("not_loaded", what=str(e))
    return rec
  if err := cache_prepare(ctx, arm, rec):   # the declared page-cache state and the wrap's room, before the gate
    rec["why"] = err
    return rec
  if (mode := arm_keys(arm).get("page_cache")) and mode != "keep":   # the page cache of the files this arm's last server mapped (else the run's last), set before the gate
    mapped = [a for a in reversed(ctx.get("record", {}).get("arms") or []) if (a.get("memory") or {}).get("files")]
    last = next((a["memory"]["files"] for a in mapped if a["name"] == arm["name"]), None) or next((a["memory"]["files"] for a in mapped), None)
    rec["page_cache"] = page_cache(mode, last)
    if not rec["page_cache"]["files"]:   # nothing mapped yet to act on (the run's first server, or no memory cgroup): not that state, fail closed
      rec["why"] = _words("page_cache_none", mode=mode)
      return rec
  if ctx.get("before"):   # --before: the user's command before the start gate, nothing of this arm up (a cache state as a factor), untimed
    rec["before"] = arm_hook(ctx["before"], "", rec, ctx["out"], inp["session"]["path"], inp["turns"], timeout_s=BEFORE_TIMEOUT_S)
    if rec["before"]["rc"] != 0:   # a state command that failed did not set the state the arm is labelled with
      rec["why"] = _words("before_failed", rc=rec["before"]["rc"], tail=rec["before"]["tail"][-200:])
      return rec
  say(f"session-ab: block {block + 1}, arm {arm['name']} (attempt {attempt + 1}): start gate")
  count = ctx.get("count_only")   # --count-only: the timing gates (GPU held, cap, cooling, cap moved, CPU) are notes, never voids
  rec["gate"] = g = ctx["gate"](ctx["source"], ctx["backend"], ctx["cap_w"], 0.0 if count else bound_s, **ctx.get("gate_kw", {}))
  rec["start"], rec["host_temps_start"] = now_words(), host_temps()
  if not g["passed"] and count:
    rec.setdefault("notes", []).append(_words("gate_failed", why=g["why"]))
  elif not g["passed"]:
    rec["why"] = _words("gate_failed", why=g["why"])
    return rec
  from boltbeam.collectors.load_probe import free_mib
  rec["free_before_mib"] = free_mib(ctx["source"])  # nothing of this run started yet: the machine's own use of the GPU
  proc: list[Any] = []
  log = log_of(ctx["out"], rec)
  frontier_spans: dict[int, dict] = {}
  startup_trace = tr and tr["starts"].get(0)
  with gpu_telemetry.opened(ctx["source"] or gpu_telemetry.Unsampled(_words("no_gpu")), 0, TELEMETRY_S) as tele:
    try:
      # Model initialization can dispatch kernels before the first request.
      warm = inp.get("warmup_label")
      warmup = (WARMUP[0], inp.get("proof_warmup_tokens", WARMUP[1]))
      if warm:
        capture_arm(cap, warm)
      if startup_trace: tr["start"](startup_trace)
      with serve_argv(argv, log_path=log, environ=env, started=lambda p: proc.append(p) or ctx.setdefault("servers", []).append(p)) as (url, command, load_s):
        health_s = load_s   # to /health answering: the hang guard's bound, as before an adapter's readiness wait
        load_s += (wait := ready(ctx["engine"], url, proc[0]))
        rec["command"], rec["load_s"] = command, round(load_s, 2)
        if guarded and tr:
          trace_library = frontier_build["capability"]["library"]
          rec["frontier_trace_server"] = frontier_trace.server(str(binary), trace_library, excuse)
        rec["startup"] = {"probe": probe, "ready_s": round(load_s, 3), "health_s": round(health_s, 3), "ready_wait_s": round(wait, 3),   # from the process start (the wrap's own wait in it)
                          **({"under": "trace" if tr else "host_functions"} if tr or tm else {})}   # an attribution run's start: under its tracer or timer

        if count and ctx.get("cache_state") == "cold-release":
          rec["cache_step"]["before_warmup"] = page_cache("drop", rec["cache_step"]["files"])
        rec["binary"]["served_version"] = ctx["engine"]["version"](url) if "version" in ctx["engine"] else None   # the build the running server names
        rec["unknown"] = dict(ctx["engine"].get("unknown") or {})   # what the engine's adapter states it does not report, by field
        rec["request_mode"] = mode = request_mode_of({"inputs": inp})
        eng, rec["reasoning"] = reasoning_request(ctx["engine"], url) if mode == "ignore_eos" else mode_request(ctx["engine"], mode)
        if inp.get("validation"):
          rec["validation"] = {"env": {k: env.get(k) for k in inp["validation"]["env"]}, **ctx["validation_read"](url)}
          reject_if(rec["validation"]["allocation"] != inp["validation"]["allocation"], "runtime allocation differs from the candidate plan")
        try:
          if tr and not startup_trace and ctx.get("cache_state") == "cold-prime":
            # Prime lazy profiler pages during the existing warmup, before sampling. @ is outside NAME.
            startup_trace = "@prime"
            tr["start"](startup_trace)
          rec["startup"]["first"] = request_clock(eng["chat"](url, *warmup))
          if startup_trace:
            tr["stop"](startup_trace)
            if startup_trace == "@prime": rec["startup"]["profiler_prime_gate"] = tr["gates"].pop(startup_trace)
            startup_trace = None
        finally:
          if warm:
            capture_arm(cap, None)
        loaded = kernel_load(log.read_text(errors="replace"), inp["engine"])
        if warm:
          start = loaded or {}
          rec["startup"]["check"] = {"label": warm, "matched": start.get("matched", []), "checks": start.get("checks", {})}
          if check_ids is not None:
            bad = list_gate.checked(start, start.get("matched", []), env, inp["engine"], False)
            if bad or start.get("failure") or not start.get("checks"):
              raise _NotLoaded(f"warmup CHECK failed: {bad or start.get('failure') or 'no native checks'}")
        if bad := list_gate.loaded(loaded, ids):   # gate 3, checked before a single number
          raise _NotLoaded(_words("not_loaded", what="; ".join(bad)))
        if ctx.get("cache_state") in ("cold-release", "cold-prime"):
          rec["cache_step"].update(mode=ctx["cache_state"], after_load=page_cache("drop", rec["cache_step"]["files"]))
        rec["fill"] = {}
        texts: dict[int, str] = {}
        cg, mems, after = server_cgroup(proc[0].pid, excuse=tr["excuse"] if tr else excuse), [], {}   # tracer outside the server's memory wrap
        if ctx.get("cache_state") == "cold-prime":
          libs = {p: {"ranges":v["ranges"]} for p,v in (file_maps(cg) or {}).items() if ".so" in pathlib.Path(p).suffixes or os.access(p,os.X_OK)}
          rec["cache_step"]["prime"] = page_cache("warm", libs)
        def sample(i:int = 0, when:str = "load"):
          if guarded and when == "a":
            frontier_spans[i] = {"start_us": time.monotonic_ns() // 1000, "start_byte": log.stat().st_size}
          if guarded and when == "b":
            frontier_spans[i].update(end_us=time.monotonic_ns() // 1000, end_byte=log.stat().st_size)
          m = memory_sample(cg) if cg else None
          after[(i, when)] = m   # turn i's samples at its own marks ("a" before, "b" after); (0, "load") after the load
          if m:
            mems.append(m)
          if when == "b" and not count and not tr and ((memory_summary(cg, mems) or {}).get("refaults_mib") or 0) > 0:   # the end-of-arm read-back rule, read at each turn's end
            rec["stopped_at"] = i
            return True   # play stops: the arm is already INVALID, its remaining turns are not run
        sample()
        tele.extra = functools.partial(drive_sample, drives(rec["command"]))
        lim0 = cache_step.limits(cg["path"]) if cg else []   # the limited cgroups at the load: who hits a limit while the turns run
        replay = functools.partial(ctx.get("player") or play, eng, url, ctx["session"], ctx["lengths"], ctx["gaps"], inp["history"],
                                  proc[0].pid, tele, (lambda m: None if m.startswith("  turn ") else say(m)) if count else say, inp["turns"], excuse=excuse)
        rec["turns"] = replay(fill=rec["fill"], trace=tr, texts=texts, **({"mem": sample} if cg or guarded else {}), **({"capture": cap} if cap else {}))
        for t in rec["turns"]:   # the server's share of the turn's page allocations, between the turn's own marks: its part of the kernel's reclaim work
          if (sh := alloc_share(after.get((t["i"], "a")), after.get((t["i"], "b")))) is not None:
            t["kernel_server_share"] = round(sh, 4)
        if mem_got := memory_summary(cg, mems):
          rec["memory"] = mem_got
          if mem_got.get("refaults_mib"):
            mem_got["refault_pages"] = [[i,mark,m.get("workingset_refault_file")] for (i,mark),m in after.items() if m]
          rec["memory"]["files"] = recorded_files(file_maps(cg), ctx["arms"])   # which files its mapped pages are, and in what page size
          rec["memory"]["limits"] = cache_step.limits_over(lim0, cache_step.limits(cg["path"]), cg["path"])
        for t in rec["turns"]:  # after the timed turns: how much each reply repeats itself, beside the session's own recorded reply cut to its length
          real = (ctx["session"]["turns"][t["i"] - 1] if t["i"] <= len(ctx["session"]["turns"]) else {}).get("assistant")
          t["repeat"], t["repeat_ref"] = repeat_share(texts[t["i"]]), repeat_share(real[:len(texts[t["i"]])]) if isinstance(real, str) else None
        if ctx.get("save_replies"):  # --save-replies: the replies' text and token ids beside the record, after the timed turns
          (ctx["out"] / "replies").mkdir(exist_ok=True)
          (ctx["out"] / "replies" / f"{k + 1}-{arm['name']}-{attempt + 1}.jsonl").write_text(
            "".join(json.dumps({"i": i, "text": x, "tokens": eng["tokenize"](url, x) if "tokenize" in eng else None}) + "\n" for i, x in texts.items()))
        # the warm-up's request once more, after the timed turns (none of them moved): the same request on a warm server, the
        # first request's extra cost beside it (workflow/session_ab); its prompt diverges from the session's at the system turn
        try:   # an untimed reading: its failure is said, never the arm's
          rec["startup"]["again"] = request_clock(eng["chat"](url, *warmup))
        except Exception as exc:  # noqa: BLE001
          rec["startup"]["again"] = {"ttft_ms": None, "why": str(exc)[-200:]}
        # Mode 2 captures on first use. Repeat after the divergent warmup to submit one-use shapes.
        if "GGML_ARCHIVE_GRAPH_PROOF" in env:
          rec["graph_repeat"] = [t["sha256"] for t in replay()]
          reject_if(rec["graph_repeat"] != [t["sha256"] for t in rec["turns"]], "graph replay replies differ")
        if ctx.get("hook"):  # after the timed turns, the server still up: the user's own check (a quality gate), untimed
          rec["hook"] = arm_hook(ctx["hook"], url, rec, ctx["out"], inp["session"]["path"], inp["turns"])
        if guarded and tr:
          frontier_trace.server(str(binary), trace_library, excuse, previous=rec["frontier_trace_server"])
        if tr: rec["trace_gates"] = tr["gates"]
        rec["exit"] = stop(proc[0], health_s)  # tearing down never needs longer than bringing the server up took (its model's load apart)
        if rec["exit"]["killed"]:
          say(_words("exit_hang", pid=proc[0].pid, s=rec["exit"]["timeout_s"]))
    except _NotLoaded as exc:
      rec["why"] = str(exc)
    except Exception as exc:  # noqa: BLE001  a server that fails is this arm's reason; the run goes on
      rec["why"] = _words("server_failed", why=str(exc)[-300:])
    finally:
      if startup_trace and startup_trace in tr["gates"]: tr["abort"]()
    if proc and "GGML_ARCHIVE_MODE" in env: rec["diagnostic_exit"] = proc[0].poll()
    rec["telemetry"] = tele.summary()
  rec["kernel_load"] = kernel_load(log.read_text(errors="replace") if log.is_file() else None, inp["engine"])
  if cap:
    capture_arm(cap, None)
  if cap and rec.get("command"):
    rec["captures"] = captured(cap, inp["capture_turns"], log.read_text(errors="replace") if log.is_file() else None)
    if rec["captures"]["missing"]:
      rec.setdefault("notes", []).append(_words("capture_missing", turns=", ".join(map(str, rec["captures"]["missing"]))))
  if "startup" in rec:   # the model's load as the engine's own log states it (its adapter's optional row)
    rec["startup"]["model_load"] = logged_load(log.read_text(errors="replace") if log.is_file() else None, ctx["engine"])
  rec["not_loaded"] = list_gate.loaded(rec["kernel_load"], ids) + list_gate.checked(
    rec["kernel_load"], ids if check_ids is None else check_ids, env, inp["engine"], count and check_ids is None) if rec.get("command") else []
  if "GGML_ARCHIVE_GRAPH_PROOF" in env and rec.get("command"):
    graph_session = owner_import("boltbeam.workflow.archive_window", "graph_session")
    try:
      reject_if(rec.get("diagnostic_exit") != 0, "graph checker did not exit cleanly")
      rec["graph_proof"] = graph_session(log.read_text(), set(rec["kernel_load"]["matched"]), inp["engine"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
      rec["not_loaded"].append(f"graph proof refused: {exc}")
  if cap and (arm_tag := env.get(ctx["engine"].get("tripwire_arm"))) and (rec.get("diagnostic_exit")!=0 or
      not log.is_file() or not clean_tripwire(log.read_text(errors="replace"), arm_tag)):
    rec["not_loaded"].append("capture missing clean launch tripwire or normal diagnostic exit")
    if log.is_file() and (gaps:=tripwire_gaps(log.read_text(errors="replace"),arm_tag)):
      rec["not_loaded"].append("no dispatch observations: "+", ".join(gaps))
  if guarded and rec.get("command"):
    checking = list_gate.check_mode(env, inp["engine"])
    selected = set(check_ids if check_ids is not None else (rec["kernel_load"] or {}).get("matched") or [])
    required = {key: value for key, value in guarded.items() if not checking or key[0] in selected}
    mode = "direct_same_stream" if checking and "GGML_ARCHIVE_GRAPH_PROOF" not in env else "actual_capture_edges"
    spans = {i: span for i, span in frontier_spans.items() if "end_us" in span}
    rec["stream_frontier"], missing = frontier.inspect(log, spans, required, mode)
    rec["not_loaded"].extend(missing)
  if count and check_ids is None and rec.get("command") and (rest := list_gate.unexercised(rec["kernel_load"], ids, env, inp["engine"])):   # a count-only check run: entries the session never matched are unproven, said, not voiding
    rec["not_exercised"] = rest
    rec.setdefault("notes", []).append(_words("not_exercised", ids=", ".join(rest)))
  rec["switch_ignored"] = switch_ignored(log.read_text(errors="replace") if log.is_file() else None, inp["engine"], env, arm=rec)
  if rec.get("turns") and len(spec_types(rec.get("command"), inp["engine"], env)[0]) > 1 and not draft_sources(log.read_text(errors="replace") if log.is_file() else None, inp["engine"], rec["turns"]):
    try:  # a mix of draft sources with no per-source counts: said now, refused by session-map and time-budget --session
      model_drafted(rec["turns"], rec.get("command"), inp["engine"], env)
    except ValueError as exc:
      rec.setdefault("notes", []).append(str(exc))
  rec["end"], rec["host_temps_end"] = now_words(), host_temps()
  rec["power_limit_end_w"] = ctx["source"].power_limit_w() if ctx["source"] else None
  want = inp["turns"][1] - inp["turns"][0] + 1
  if rec["why"] is None:
    moved = g["power_limit_w"] is not None and rec["power_limit_end_w"] is not None and abs(g["power_limit_w"] - rec["power_limit_end_w"]) >= LIMIT_STEP_W
    short = "stopped_at" not in rec and len(rec.get("turns") or []) < (1 if ctx.get("player") else want)  # a live agent's turns are its own
    rec["why"] = _words("not_loaded", what="; ".join(rec["not_loaded"])) if rec["not_loaded"] else \
                 _words("switch_ignored", what="; ".join(f"{k}: {v}" for k, v in rec["switch_ignored"].items())) if rec["switch_ignored"] else \
                 _words("survived") if (rec.get("exit") or {}).get("survived") else \
                 _words("cap_moved", a=g["power_limit_w"], b=rec["power_limit_end_w"]) if moved and not count and not tr else \
                 _words("short", n=len(rec.get("turns") or []), want=want) if short else None
    if moved and (count or tr):   # a count-only run keeps no timing, a traced one's is void anyway (heatwatch's step must not void a trace)
      rec.setdefault("notes", []).append(_words("cap_moved", a=g["power_limit_w"], b=rec["power_limit_end_w"]))
  if rec["why"] is None and not count and (rec.get("memory") or {}).get("refaults_mib"):   # a cap that reclaimed what the server reads slows it silently
    key, kw = cache_step.refault_cause(rec["memory"])   # which limit reclaimed it: its own cap, a parent's (room others held), or the host
    rec["why"] = _words(key, **kw) + (_words("read_back_stopped", turn=rec["stopped_at"], fix=f"load the model unmapped ({fix}) or " if (fix := _adapter(inp["engine"]).get("load_fix")) else "") if "stopped_at" in rec else "")
  rec["valid"] = rec["why"] is None
  if count:   # counts only: no clock reading of the server leaves the arm (the turns', the cache fill's and the load's)
    rec.pop("load_s", None)
    if "startup" in rec:   # the probe it was read by, no reading
      rec["startup"] = {k:v for k,v in rec["startup"].items() if k in ("probe", "check")}
    for t in [*(rec.get("turns") or []), rec.get("fill") or {}]:
      for k in TIMING:
        t.pop(k, None)
    if isinstance(rec.get("exit"), dict):
      rec["exit"] = {k: v for k, v in rec["exit"].items() if k not in ("seconds", "timeout_s")}
  return rec


def parse_span(text:str | None, n:int) -> list[int]:
  """"A-B" (or "N", the first N) as [first, last] turn numbers within the session; all turns by default."""
  if not text:
    return [1, n]
  a, _, b = str(text).partition("-")
  try:
    span = [int(a), int(b)] if b else [1, int(a)]
  except ValueError:
    raise Refused(_words("bad_span", turns=text)) from None
  if not 1 <= span[0] <= span[1] <= n:
    raise Refused(_words("bad_span", turns=text))
  return span


def parse_windows(text:str | None, span:list[int]) -> dict[str, list[int]]:
  """--trace-windows "P:44-46,Q:106-108" as {name: [first, last]}: inside the timed span, in order, not overlapping."""
  if text == "startup": return {"startup": [0, 0]}
  out: dict[str, list[int]] = {}
  for part in filter(None, (text or "").split(",")):
    name, _, r = part.partition(":")
    try:
      w = parse_span(r, span[1])
    except Refused:
      raise Refused(_words("bad_windows", text=text)) from None
    if not NAME.match(name) or name in out or not span[0] <= w[0] or (out and w[0] <= max(b for _, b in out.values())) or "-" not in r:
      raise Refused(_words("bad_windows", text=text))
    out[name] = w
  return out


def traced(ctx:dict[str, Any], windows:dict[str, list[int]], out:pathlib.Path) -> dict[str, Any]:
  """Each capture gates independently. A retry always opens a fresh tracer session."""
  from boltbeam.collectors import vendor_capture as vc
  cap, tr = vc.session_windows(ctx["backend"]), {"gates": {}, "excuse": None, "attach": ["--session"] if [0, 0] in windows.values() else []}
  def run(argv:list[str]) -> None:
    got = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    ctx["say"](f"session-ab: {' '.join(argv[:3])} -> {got.returncode}")
    if got.returncode:
      raise RuntimeError(f"{' '.join(argv[:3])} exited {got.returncode}: {(got.stdout + got.stderr)[-300:]}")
  def start(w:str) -> None:
    tr["gates"][w] = g = ctx["gate"](ctx["source"], ctx["backend"], ctx["cap_w"], None, free=lambda _b: {"free": True, "reason": ""})
    if not g["passed"]:
      raise RuntimeError(_words("gate_failed", why=g["why"]))
    run(cap["start"](cap["tool"], tr["name"], out / f"cap-{w}", *(["--session-new"] if tr["attach"] else [])))
  tr.update({"starts": {a: w for w, (a, _) in windows.items()}, "stops": {b: w for w, (_, b) in windows.items()}, "cap": cap, "start": start,
               "stop": lambda w: run(cap["stop"](cap["tool"], tr["name"])), "abort": lambda: subprocess.run(cap["stop"](cap["tool"], tr["name"]), capture_output=True, timeout=600)})
  return tr


def export_traces(trace:dict[str, Any], windows:dict[str, list[int]], out:pathlib.Path, say:Callable[[str], None]) -> dict[str, Any]:
  """Each window's report as the sqlite the session map reads: {window: {path, rc}}."""
  got = {}
  for w in windows:
    rep = out / f"cap-{w}"
    try:
      r = subprocess.run(trace["cap"]["export"](trace["cap"]["tool"], rep), capture_output=True, text=True, timeout=3600).returncode \
        if pathlib.Path(trace["cap"]["report"](rep)).is_file() else None
    except subprocess.TimeoutExpired:
      r = "timeout"
    got[w] = {"path": trace["cap"]["exported"](rep), "rc": r}
    say(f"session-ab: window {w}: export rc {got[w]['rc']}")
  return got


def host_timer(engine:str, release:str, programs:list[str], argvs:dict[str, list[str]], envs:dict[str, dict[str, str]] | None = None) -> tuple[dict[str, Any], Any]:
  """--host-functions: per program, the timer library for what its build can time of the release's rows (data/host_functions.json)
  and the functions it cannot; per arm, its context (the engine's context flag in its command: the audit's depth buckets).
  The launch side is tools/host_functions (dev apparatus): a tree without it refuses by name. Returns (inputs, the module)."""
  try:
    tb = importlib.import_module("tools.host_functions.build")
  except ImportError:
    raise Refused(_words("timer_absent")) from None
  if not (flags := tuple(((_adapter(engine).get("vram_map") or {}).get("identity") or {}).get("context") or ())):
    raise Refused(_words("timer_no_context_row", engine=engine))
  envs = envs or {}   # per program, the environment its arm runs it in (ldd reads the build's LD_LIBRARY_PATH)
  if lack := sorted(a for a, v in argvs.items() if not (flag_value(v, flags) or "").isdigit() or int(flag_value(v, flags)) <= 0):
    raise Refused(_words("timer_no_context", arms=", ".join(lack), flags=" or ".join(flags)))
  row, builds = hf.row(engine, release), {}
  for prog in dict.fromkeys(programs):
    try:
      got = tb.resolve(row, tb.libraries(prog, envs.get(prog)))
    except subprocess.CalledProcessError as e:   # ldd, nm or readelf on a file that is no dynamic program
      raise Refused(_words("timer_unreadable", program=prog, why=(e.stderr or str(e)).strip()[-200:])) from None
    builds[prog] = {"library": str(tb.build(got["wrap"])), "timed": len(got["wrap"]), "missing": got["missing"]}
  from boltbeam.workflow.offload import knob_default   # the engine's own ubatch default, from its knob row
  ub = lambda v: int(flag_value(v, UBATCH_FLAGS) or knob_default(engine, UBATCH_FLAGS[0]))  # noqa: E731
  return {"release": release, "builds": builds, "context": {a: int(flag_value(v, flags)) for a, v in argvs.items()},
          "ubatch": {a: ub(v) for a, v in argvs.items()}}, tb


UBATCH_FLAGS = ("-ub", "--ubatch-size")   # the prompt's ubatch: the audit's prompt rows are per ubatch


def host_timer_candidates(engine:str, release:str, programs:list[str], pattern:str) -> dict[str, Any]:
  """`boltbeam host-timer --candidates`: per program, its build's own functions whose readable name matches pattern
  (tools/host_functions candidates), each marked with the label the release's rows give its symbol (None: not in the rows)."""
  try:
    tb = importlib.import_module("tools.host_functions.build")
  except ImportError:
    raise Refused(_words("timer_absent")) from None
  have = {f["symbol"]: f["label"] for f in hf.row(engine, release)["functions"]}
  return {prog: [{**c, "label": have.get(c["symbol"])} for c in tb.candidates(tb.libraries(prog), pattern)] for prog in dict.fromkeys(programs)}


def timer_records(prefix:pathlib.Path, row:dict[str, Any]) -> str:
  """The engine's file among an arm run's timer files (<prefix>.<pid>.tsv: one per process the preload reached; a wrapper's
  holds only its end line): the one that holds the row's scope calls, read whole (a cut-short file refused, hf.read). None
  or more than one: refused by name. Returns its name (beside the run's audit record)."""
  scope = f"\t{row['scope']['label']}\t"
  hits = [p for p in sorted(prefix.parent.glob(f"{prefix.name}.*.tsv")) if any(scope in ln for ln in p.open(errors="replace"))]   # streamed: a deep run's file is large
  if len(hits) != 1:
    raise Refused(_words("timer_files", n=len(hits), prefix=prefix, scope=scope.strip()))
  with open(hits[0]) as f:
    hf.read(f, str(hits[0]))
  return hits[0].name


BEFORE_TIMEOUT_S = 3600.0   # --before bound: a cache-state command (dd/fadvise over a model) takes seconds to minutes; this only ends a hang


def arm_hook(cmd:str, url:str, rec:dict[str, Any], out:pathlib.Path, session:str = "", turns:list[int] | None = None,
             timeout_s:float | None = None) -> dict[str, Any]:
  """The user's command (a shell line) once per arm, the server still up, its URL and the arm in the environment:
  SESSION_AB_URL, SESSION_AB_ARM, SESSION_AB_BLOCK, SESSION_AB_OUT, SESSION_AB_SESSION (path), SESSION_AB_TURNS ([A, B])
  and SESSION_AB_COMMAND (the arm's server argv, JSON). Its exit code and output's tail are recorded;
  the server hook never makes an arm invalid; --before (no server up, timeout_s) does when it fails. Never timed."""
  t0 = time.monotonic()
  env = {**os.environ, "SESSION_AB_URL": url, "SESSION_AB_ARM": rec["name"], "SESSION_AB_BLOCK": str(rec["block"] + 1),
         "SESSION_AB_OUT": str(out), "SESSION_AB_SESSION": session, "SESSION_AB_TURNS": json.dumps(turns),
         "SESSION_AB_COMMAND": json.dumps(rec.get("command") or [])}
  try:
    got = subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True, timeout=timeout_s)
  except subprocess.TimeoutExpired as e:   # --before only (the server hook has no bound): a hang is a failed command
    return {"rc": -9, "seconds": round(time.monotonic() - t0, 1), "tail": f"timed out after {timeout_s:.0f} s: " + str(e.stdout or "")[-300:]}
  return {"rc": got.returncode, "seconds": round(time.monotonic() - t0, 1), "tail": (got.stdout + got.stderr)[-500:]}


# --- the run -------------------------------------------------------------------------------------------------------

def _write(path:pathlib.Path, record:dict[str, Any]) -> dict[str, Any]:
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(record, indent=1) + "\n")
  tmp.replace(path)
  return record


def _machine() -> tuple[Any, str | None]:
  """The telemetry source and the backend of this machine's first GPU (none: no gate on it, said in the record)."""
  from boltbeam.collectors.gpu_telemetry import source_for
  from boltbeam.target.gpu import first_gpu
  from boltbeam.target.hardware import hardware_profile
  from boltbeam.target.vendors import vendor
  device = first_gpu(hardware_profile())
  if not device:
    return None, None
  source = source_for(device)
  return (None if source is None or source.__class__.__name__ == "Unsampled" else source), vendor(device.get("vendor")).backend


def after_of(prev:dict[str, Any] | None, rec:dict[str, Any]) -> dict[str, Any]:
  """What ran right before this arm's server: the previous server of this invocation (its arm, block, pair, attempt,
  whether it was valid, and the idle seconds from its end to this arm's start), or none (the first of an invocation, a
  --resume, or a short job ran in a gap between)."""
  if prev is None:
    return {"name": None}
  idle = (rec.get("start") or {}).get("epoch"), (prev.get("end") or {}).get("epoch")
  return {"name": prev["name"], "block": prev["block"], "pair": prev.get("pair", prev["block"]), "attempt": prev["attempt"],
          "valid": prev["valid"], "idle_s": round(idle[0] - idle[1], 1) if None not in idle else None}


def run(*, out:str, server_argv:str, arms:list[str], session:str, repeats:int, engine:str, history:str = "own",
        lengths:str | None = None, gaps:str | None = None, wrap:str = "", power_cap_w:float | None = None,
        retries:int = 2, turns:str | None = None, resume:bool = False, hook:str = "", save_replies:bool = False, say:Callable[[str], None] = print, trace_windows:str | None = None,
        lossy:list[str] | tuple[str, ...] = (), single:bool = False, count_only:bool = False, resident_pack:str | None = None,
        arms_file:str | None = None, order_text:str | None = None, before:str = "", cache_state:str | None = None, cold_models=(), expect_need_gib:float | None = None,
        quiet:Callable[[list[float], dict[str, Any]], str | None] | None = None, quiet_wait_s:float = 3600.0,
        validation:dict[str, Any] | None = None, validation_read:Callable[[str], dict[str, Any]] | None = None, host_functions:str | None = None,
        dry_run:bool = False, pin:bool = False, machine:Callable[[], tuple[Any, str | None]] = _machine, gate_fn=gate, capture:str | None = None, capture_warmup:bool = False,
        profile_check:bool = False, proof_warmup_tokens:int | None = None, files_read:Callable[[str, list[list[str]]], dict[str, Any]] | None = None,
        contended:Callable[[list[dict[str, Any]], int, dict[str, Any]], dict[int, str]] | None = None,
        verify_build:Callable[..., dict[str, Any]] | None = None,
        hand_census:Callable[[dict[str, Any], pathlib.Path], dict[str, Any]] | None = None, request_mode:str = "ignore_eos") -> dict[str, Any]:
  """Every arm of the plan, valid ones kept, invalid ones run again (at most `retries` times each); the record.
  request_mode (--request): the turns' request fields (replay.REQUEST_MODES), in the inputs when not the default.
  files_read(engine, argvs): the facts the caller's spend rows read from the files the arms name (workflow/spend.files_read).
  verify_build proves a registered source build for guarded lists. hand_census adds the workflow census after trace export.
  lossy: NAME=FILE, an arm declared lossy (search/identity.read_file: its evidence read and hashed now); an arm whose
  replies are not the base's is refused as a speed claim unless declared so (workflow/session_ab.analyze).
  single: one arm is enough (session-live replaying its recording on the live arm's own server: the exactness check).
  count_only: replies, identity, gate 3 and the turns' counters only (an identity check; what gpu_run --short jobs run): the
  timing gates are notes on the arm, the turns, the cache fill and the load keep no clock reading of the server, one arm is
  enough (checked on its own: every block valid and identical), and no timing is compared. Kept: the arm's start and end
  times, the gate's wait and any gap's length (the run's own bookkeeping, not the server's speed).
  contended(valid arms, planned pairs, {machine, engine}): {index: why} of arms run beside other programs' CPU that could move their times
  more than the comparison absorbs (workflow/session_ab.contended, which the caller passes: workflow imports collectors,
  never the reverse); such an arm is invalid and run again.
  arms_file: arms from a file (read_arms_file), before any --arm; with order_text, only the file's arms it names run. order_text: the run order, stated (parse_order: an arm
  may run several times, back to back; one arm is then enough); default the balanced design (order). Every run records
  what ran right before it (after: the previous server of this invocation, or none). quiet(idle samples, {machine,
  engine}): gate 5's quiet test at each timing gate (workflow/session_ab.quiet_reason), waited on up to quiet_wait_s
  before the first arm (0: not waited on). host_functions: a release of data/host_functions.json: every arm's server runs
  under the host-function timer (host_timer), each run an attribution run (never a timing row: the timer's overhead is
  unknown: hf.overhead's rule) whose records file is checked whole after it (timer_records). dry_run: every check above
  the first server (the arms file, the order, each arm's build, the slot rule, gate 3's file preflight) and then
  {"dry_run": {...}} with what each arm would start (command, kernel lists) and the run's limits as given; no record is
  written, nothing touches the GPU (workflow/session_ab.dry_run judges the kernel lists' builds). pin: every arm with the
  engine's draft-pin switch (pin_draft), refused by name on a build without it. capture (--capture-turns "1,31,42"): a
  count-only run whose engine captures each matched kernel-list entry's real inputs and outputs around those turns (the
  engine's capture row, data/engine_adapters.json kernel_list.capture), under OUT/captures/<run>/turn-<i>/."""
  from boltbeam.collectors.replay import engine as engine_of
  if validation and not validation_read:
    raise Refused("candidate validation requires an actual runtime allocation reader")
  if history not in HISTORY:
    raise Refused(_words("bad_history", history=history, ok=", ".join(HISTORY)))
  readiness(engine_of(engine), engine)   # before any server: how its start is known ended, or refused by name
  request_modes(request_mode)
  extra = list(arms)   # the --arm ones, always run
  arms = [*(read_arms_file(arms_file, engine) if arms_file else []), *arms]
  parsed = [{**a, "binary": build_of(engine, a["binary"])} for a in map(parse_arm, arms)]  # an arm's build, as tune resolves it
  names = [a["name"] for a in parsed]
  if order_text and arms_file:   # an arms file is a library: --order runs the arms it names, the others are left out
    named = set(order_text.replace("|", " ").split())
    parsed = [a for a in parsed if a["name"] in named or a["name"] not in {sp.partition("=")[0] for sp in arms[:len(arms) - len(extra)]}]
    names = [a["name"] for a in parsed]
  plan = parse_order(order_text, names) if order_text else order(names, repeats)
  if order_text:
    repeats = 1 + max(b for b, _ in plan)
  if os.environ.get("GPU_RUN_SHORT") and not count_only and not trace_windows and not host_functions:   # gpu_run --short runs no timing job (it may run in a long job's gap): count-only, or a trace (an attribution run)
    raise Refused(_words("short_needs_count_only"))
  if count_only and trace_windows:
    raise Refused(_words("count_only_trace"))
  if host_functions and (count_only or trace_windows):   # count-only keeps no span_ns (the timer's turn windows); under a capture the timer must follow its preload
    raise Refused(_words("timer_count_only" if count_only else "timer_trace"))
  if len(set(names)) != len(names) or len(names) < (1 if trace_windows or single or count_only or order_text or host_functions else 2) or repeats < 1 or (trace_windows and len(plan) > 1):
    raise Refused(_words("bad_trace_plan" if trace_windows else "bad_plan"))
  for spec in lossy:
    name, _, path = spec.partition("=")
    if name not in names or not path:
      raise Refused(_words("bad_lossy", text=spec))
    try:
      parsed[names.index(name)]["lossy"] = identity.read_file(path)
    except (OSError, ValueError) as e:   # identity.NotIdentical among them: a declaration with no evidence is no declaration
      raise Refused(_words("lossy_refused", arm=name, why=e)) from e
  sess, sess_id = read_session(session, history)
  n = len(sess["turns"])
  span = parse_span(turns, n)
  windows = parse_windows(trace_windows, span)
  if capture and not count_only:   # check mode runs every entry twice and reads its bytes back: never a timing
    raise Refused(_words("capture_count_only"))
  if capture_warmup and not capture:
    raise Refused("--capture-warmup requires --capture-turns")
  cap_turns = capture_turns(capture, span) if capture else []
  if proof_warmup_tokens is not None and not (count_only and type(proof_warmup_tokens) is int and 0<proof_warmup_tokens<WARMUP[1]):
    raise Refused("--proof-warmup-tokens needs --count-only and a positive length below the normal warmup")
  cap_row = capture_row(engine) if capture else None
  if profile_check:
    if not (count_only and len(cap_turns) == len(parsed) == len(plan) == 1 and not (resume or capture_warmup or wrap or host_functions or trace_windows)):
      raise Refused("CHECK profiling needs one count-only arm, one capture turn, no warmup capture, wrapper, resume or other trace")
    windows = {"check": cap_turns * 2}
  if span[0] > 1 and any(not isinstance(t.get("assistant"), str) or "request" in t for t in sess["turns"][:span[0] - 1]):
    raise Refused(_words("bad_span", turns=turns))
  lens, lens_id = read_list(lengths, "lengths", n)
  gap, gap_id = read_list(gaps, "gaps_s", n)
  base_env, base_argv = split_env(split_command(server_argv))
  if not base_argv:
    raise Refused(_words("bad_server"))
  base_argv = [build_of(engine, base_argv[0]), *base_argv[1:]]  # the server's build, by the resolver tune and Measure MTP use
  if {"checkpoint_tail","checkpoint_cached_prefix","trace_reply_tokens","indexed_checkpoint"} & (sess.get("dispatch_targets") or {}).keys():
    for arm in parsed:
      argv,env=arm_command({"argv":base_argv,"env":base_env},parsed,arm,[])
      checkpoint_contract(sess,argv,env,span=span,trace=bool(trace_windows))
  if pin:
    parsed = pin_draft(engine, parsed, base_argv, base_env)
  if refused := sorted({w for a in parsed for w in slot_refusals(engine, {**base_env, **a["env"]}, [*base_argv, *a["flags"]])}):
    raise Refused("; ".join(refused))  # a mod that turns itself off at this slot count would pass a check it never ran
  try:   # gate 3 before any GPU work: every file each arm's kernel list names, there and hashing as its entry says
    paths, frontier_arms = {}, []
    for a in parsed:
      env = arm_command({"argv": base_argv, "env": base_env}, parsed, a, [])[1]
      named = list_gate.named(engine, env)
      capture_cap = list_gate.row(engine).get("capture") or {}
      if capture_cap.get("armed_check_switch") in env or (capture_cap.get("scoped_check") or {}).get("entries_switch") in env:
        armed_check_ids(engine, env, list_gate.declared(named), bool(capture and count_only), a["binary"] or base_argv[0])
      paths.update(dict.fromkeys(named))
      frontier_arms.append((named, a["binary"] or base_argv[0], env))
    list_gate.refuse(paths, "session-ab")
    targets=sess.get("dispatch_targets") or {}
    reject_if("indexed_checkpoint" in targets and not any(_digest(path)==targets["manifest_sha256"] for path in paths), "combined checkpoint session requires the manifest bound by its dispatch report in at least one arm")
    for named, program, env in frontier_arms:
      guarded, _ = frontier_arm(engine, named, program, env, count_only=count_only, wrapped=bool(wrap or host_functions), verify_build=verify_build)
      if profile_check: _profile_check_arm(engine, env, guarded)
      reject_if(guarded and trace_windows and list_gate.check_mode(env, engine), "guarded attribution requires native CUDA graph timing mode")
  except (ValueError, OSError, CoreRefused) as e:
    raise Refused(str(e)) from e
  old = pathlib.Path(out).expanduser() / FILE   # a record begun before the step resumes as it began (as-left), unless stated
  begun = resume and old.exists() and "cache_state" not in (json.loads(old.read_text()).get("inputs") or {})
  cstate = cache_state or ("as-left" if count_only or trace_windows or host_functions or begun else "cold")   # a timing arm starts from a declared page-cache state
  if cstate in ("cold-release","cold-prime") and (not hasattr(os,"posix_fadvise") or any("page_cache" in arm_keys(a) for a in parsed)):
    raise Refused("cold-release or cold-prime requires fadvise and no per-arm cache override")
  if cstate not in cache_step.MODES:
    raise Refused(_words("bad_cache_state", mode=cstate, ok=", ".join(cache_step.MODES)))
  # The native ARM protocol accepts only positive turn numbers. Reserve one beyond the entire recording.
  inputs = {**({"warmup_label": f"turn-{n+1}"} if capture_warmup else {}), "server_argv": base_argv, "server_env": base_env, "arms": parsed, "session": sess_id, "lengths": lens_id,
            "gaps": gap_id, "history": history, "repeats": repeats, "order": plan, "engine": engine,
            "wrap": shlex.split(wrap), "power_cap_w": power_cap_w, "turns": span,
            **({"request_mode": request_mode} if request_mode != "ignore_eos" else {}),
            **({"profile_check": True} if profile_check else {}),
            **({"proof_warmup_tokens": proof_warmup_tokens} if proof_warmup_tokens is not None else {}),
            **({"hook": hook} if hook else {}), **({"trace_windows": windows} if windows else {}), **({"count_only": True} if count_only else {}), **({"pin_draft": True} if pin else {}),
            **({"order_given": True} if order_text else {}), **({"before": before} if before else {}),
            **({"cache_state": cstate} if cstate != "as-left" else {}),
            **({"arms_file": {"path": str(pathlib.Path(arms_file).expanduser().absolute()), "sha256": _digest(pathlib.Path(arms_file).expanduser())}} if arms_file else {}),
            **({"validation": validation} if validation else {}), **({"capture_turns": cap_turns} if capture else {})}   # + host_functions below, after the dry run (it builds the timer)
  if cold_models:
    if cstate=="as-left" or any("page_cache" in arm_keys(a) for a in parsed):raise Refused("cold models require a cold start without per-arm overrides")
    inputs["cold_models"]=[str(pathlib.Path(p).resolve(strict=True)) for p in cold_models]
  if resident_pack:
    residency_plan = owner_import("boltbeam.search.read_probe", "residency_plan")
    if not count_only or capture or resume or wrap or len(parsed)!=1 or len(plan)!=1:raise Refused("resident pack needs one count-only run without capture or resume")
    inputs["resident_pack"]=residency_plan(resident_pack,*arm_command({"argv":base_argv,"env":base_env},parsed,parsed[0],[]))
  outdir = pathlib.Path(out).expanduser()
  path = outdir / FILE
  if resume and path.exists() and not order_text:   # a record begun under the reversal default (before the balanced one) carries on in its own order
    old = (json.loads(path.read_text()).get("inputs") or {}).get("order")
    if old == [[k, x] for k in range(repeats) for x in (names if k % 2 == 0 else names[::-1])]:
      inputs["order"] = plan = old
  def out_refusal(have:dict[str, Any]) -> str | None:   # the --out record's rules, said the same by the run and its dry run
    if path.exists() and not resume:
      return _words("exists", path=path)
    if path.exists() and {k: v for k, v in (json.loads(path.read_text()).get("inputs") or {}).items() if k in have or k != "host_functions"} != have:
      return _words("resume_differs", path=path)
    return None
  if dry_run:   # CPU only: what would run, as parsed; the caller judges each kernel list's builds against its arm's build
    cmds = {a["name"]: arm_command({"argv": base_argv, "env": base_env}, parsed, a, shlex.split(wrap)) for a in parsed}   # this shell's environment in, as the run's
    if why := cache_step.require_room(inputs["wrap"], say, 0):   # said, not refused: the box may be free when the run starts
      say(f"session-ab: memory room now: {why}")
    return {"dry_run": {"engine": engine, "order": plan, "repeats": repeats, "turns": span, "count_only": count_only,
                        **({"tripwire_plan":tripwire_plan(sess["turns"],span)} if capture and any(engine_of(engine).get("tripwire_arm") in c[1] for c in cmds.values()) else {}),
                        "out": str(pathlib.Path(out).expanduser()), "resume": resume, "out_refused": out_refusal(inputs),
                        "limits": {"wrap": shlex.split(wrap), "power_cap_w": power_cap_w, "retries": retries, "expect_need_gib": expect_need_gib,
                                   "gpu_run_short": bool(os.environ.get("GPU_RUN_SHORT")), "cache_state": cache_state},
                        "arms": [{"name": a["name"], "build": a["binary"] or base_argv[0], "first_flag": (a["flags"] or [None])[0], "argv": cmds[a["name"]][0],
                                  "env": {k: v for k, v in {**base_env, **a["env"]}.items() if not k.startswith(ARM_KEY)}, "kernel_lists": list_gate.named(engine, cmds[a["name"]][1])} for a in parsed]}}
  timer, tm = host_timer(engine, host_functions, [a["binary"] or base_argv[0] for a in parsed],
                         {a["name"]: arm_command({"argv": base_argv, "env": base_env}, parsed, a, [], {})[0] for a in parsed},
                         {a["binary"] or base_argv[0]: arm_command({"argv": base_argv, "env": base_env}, parsed, a, [])[1] for a in parsed}) if host_functions else (None, None)
  if timer:
    inputs["host_functions"] = timer
  if why := out_refusal(inputs):
    raise Refused(why)
  record = json.loads(path.read_text()) if path.exists() else {"schema": SCHEMA_SESSION_AB, "inputs": inputs, "arms": []}
  outdir.mkdir(parents=True, exist_ok=True)
  source, backend = machine()
  from boltbeam.collectors.load_probe import free_mib
  # the GPU's free memory with nothing running (the first reading is kept on a resume): a reader on another machine
  # moves this record's lowest free by the difference from its own (workflow/spend.machine_shift)
  free0 = (record.get("machine") or {}).get("free_mib")
  from boltbeam.collectors.load_probe import machine_id
  record["machine"] = {"gpu_sampled": source is not None, "backend": backend, "free_mib": free0 if free0 is not None else free_mib(source),
                       "id": (record.get("machine") or {}).get("id") or machine_id()}
  if "file_facts" not in record and files_read:  # what the spend rows read from the files the arms name, so the record reads anywhere
    try:
      record["file_facts"] = files_read(engine, [arm_command({"argv": base_argv, "env": base_env}, parsed, a, [], {})[0] for a in parsed])
    except Exception:  # noqa: BLE001  a file fact is a reader's convenience, never a reason to stop a benchmark
      record["file_facts"] = {}
  cap = power_cap_w if power_cap_w is not None else next((a["gate"]["power_limit_w"] for a in record["arms"] if a.get("gate")), None)
  if cap is None and source is not None:
    cap = source.power_limit_w()
  record["power_cap_w"] = cap
  ctx = {"inputs": inputs, "base": {"argv": base_argv, "env": base_env}, "arms": parsed, "session": sess, "lengths": lens, "validation_read": validation_read,
         "gaps": gap, "engine": engine_of(engine), "source": source, "backend": backend, "cap_w": cap, "out": outdir,
         "say": say, "gate": gate_fn, "hook": hook, "save_replies": save_replies, "servers": [], "count_only": count_only, "before": before,
         "cache_state": cstate, "expect_need_gib": expect_need_gib, "timer": tm, "verify_build": verify_build}
  where = {"machine": record["machine"]["id"], "engine": engine}
  ctx["record"] = record
  for a in parsed:
    arm_keys(a)   # a misspelt per-arm key refuses before any GPU work
  if quiet and quiet_wait_s > 0 and not count_only:   # gate 5's quiet test at the start gate: wait for a quiet box rather than run an arm it would refuse
    ctx["gate_kw"] = {"quiet": lambda xs: quiet(xs, where), "quiet_wait_s": quiet_wait_s, "say": say}
  planned = pairs_planned(plan)
  if windows:
    ctx["trace"] = traced(ctx, windows, outdir)
  if capture:
    ctx["capture"] = {"row": cap_row, "turns": set(cap_turns)}
  by = {a["name"]: a for a in parsed}
  prev: dict[str, Any] | None = None   # the last server this invocation started (a resume starts after idle)
  for block, name, pair in slots(plan):
    tried = [a for a in record["arms"] if a.get("pair", a["block"]) == pair and a["name"] == name]
    if any(a["valid"] or a.get("attribution") for a in tried):
      continue
    now = 0  # attempts in this invocation: a --resume after a stop gets its retries again
    while now <= retries:
      now += 1
      if ctx["servers"] and (gap := gpu_gap(ctx["servers"], say)) and (gap.get("granted") or gap.get("why")):  # between two arms only
        record.setdefault("gpu_gaps", []).append({**gap, "before": {"block": block, "name": name, "attempt": len(tried)}})
        _write(path, record)
        if gap.get("granted"):   # another job used the GPU in between: this arm does not run right after the last one
          prev = None
        if gap["rc"]:   # the GPU not idle after a granted job: the next arm would share it
          record["stopped"] = _words("gap_not_idle", why=gap.get("why"))
          return _write(path, record)
      if why := cache_step.require_room(inputs["wrap"], say):   # the wrap's memcap would only queue this server while the job holds the GPU
        record["stopped"] = f"no server started: {why}"
        say(f"session-ab: {record['stopped']}")
        return _write(path, record)
      lengths_s = [sum(t.get("wall_ms") or 0 for t in a.get("turns") or []) / 1e3 for a in record["arms"] if a["valid"]]
      from contextlib import nullcontext
      with owner_import("boltbeam.search.read_probe", "resident_weights")(inputs["resident_pack"]) if resident_pack else nullcontext() as held:
        rec = run_arm(ctx, by[name], block, len(tried), lengths_s[-1] if lengths_s else None, pair)
      if held:rec["resident_pack"]=held
      rec["after"] = after_of(prev, rec)
      if rec.get("command"):   # a server ran (valid or not): the next arm runs after it
        prev = rec
      if rec["valid"] and timer:   # the engine's records whole, or the run is invalid (run again)
        try:
          rec["host_functions"]["records"] = timer_records(outdir / rec["host_functions"]["prefix"], hf.row(engine, host_functions))
        except (Refused, CoreRefused, OSError) as e:   # hf.read's refusal is the core one
          rec.update(valid=False, why=str(e), **({"timer_unseen": True} if " 0 files " in str(e) else {}))
      if rec["valid"] and (windows or timer):   # a traced or timed run: valid for attribution (session-map, coverage-scan, context-audit), never a timing row
        valid = [a for a in record["arms"] if a["valid"]] + [rec]
        why = contended(valid, planned, where).get(len(valid) - 1) if contended else None   # only this attempt's processes are excused; other programs still judged
        rec.update(valid=False, attribution=why is None, why=why or (_words("traced_attribution") if windows else _words(   # the overhead rule: unknown, no timing row
          "timer_attribution", test=hf.overhead(None, [], source="", reference="the run without the timer")["test"])))
      elif rec["valid"] and contended and not count_only:   # gate 5: other programs' CPU that could move this arm's times more than the comparison absorbs: run it again
        valid = [a for a in record["arms"] if a["valid"]] + [rec]
        if why := contended(valid, planned, where).get(len(valid) - 1):
          rec.update(valid=False, why=why)
      record["arms"].append(rec)
      tried.append(rec)
      _write(path, record)
      say(f"session-ab: {name} block {block + 1}: " + ("valid" if rec["valid"] else _words("attribution_said") if rec.get("attribution") else f"INVALID: {rec['why']}"))
      if rec["valid"] or rec.get("attribution"):
        break
      if rec.get("switch_ignored") or rec.get("not_loaded") or rec.get("timer_unseen"):   # no records at all: the preload never reached the engine, a retry says it again  # the engine said a mod or an entry never ran: a failed check, and a retry would say it again
        record["stopped"] = rec["why"]
        return _write(path, record)
    else:
      record["stopped"] = _words("retries", name=name, block=block + 1, n=retries + 1)
      return _write(path, record)
  record.pop("stopped", None)
  if windows:
    record["traces"] = export_traces(ctx["trace"], windows, outdir, say)
    if any(a.get("frontier_trace_server") for a in record["arms"] if a.get("attribution")):
      frontier_trace = owner_import("boltbeam.collectors.frontier_trace")
      traced_arms = [a for a in record["arms"] if a.get("attribution")]
      try:
        reject_if(len(traced_arms) != 1, "guarded CUDA attribution needs a single exported server arm")
        trace_server = traced_arms[0]["frontier_trace_server"]
        for name, export in record["traces"].items():
          if export["rc"] != 0:
            raise ValueError(f"guarded CUDA attribution could not export window {name}")
          frontier_trace.exported_process(pathlib.Path(export["path"]), trace_server)
          if profile_check:
            record["check_activity"] = frontier_trace.check_activity(pathlib.Path(export["path"]), trace_server, log_of(outdir, traced_arms[0]))
      except (ValueError, OSError) as exc:
        record["stopped"] = str(exc)
        for arm in traced_arms:
          arm.update(attribution=False, why=str(exc))
        return _write(path, record)
    if profile_check:
      if not record.get("check_activity"):
        record["stopped"] = "missing verified CHECK activity"
      # CHECK runs both paths deliberately. Counting those as production fallback would be false.
      record["hand_kernels"] = {"status": "inapplicable", "why": "native CHECK deliberately dispatches both paths"}
      _write(outdir / "fallbacks.json", record["hand_kernels"])
    elif hand_census is not None:
      try:
        record["hand_kernels"] = hand_census(record, outdir)
        say(f"session-ab: hand kernels observed in {len(windows)} trace windows: {record['hand_kernels']['decode_family_count']} decode families")
      except (ValueError, OSError, KeyError, TypeError) as exc:
        record["hand_kernels"] = {"status": "unavailable", "why": str(exc)}
        say(f"session-ab: hand kernel census unavailable: {exc}")
      _write(outdir / "fallbacks.json", record["hand_kernels"])
  return _write(path, record)

def _checkpoint_settings(spec,argv,env,require,*,check_slot):
  from boltbeam.collectors.replay import llama_settings
  for key,val in spec["env"].items(): require(env.get(key)==val,key+"="+val)
  settings=llama_settings(argv,"")
  require(server_slots(argv,env)==str(spec["parallel"]),"one explicit slot")
  for key in ("n_batch","n_ubatch"): require(settings[key]==spec[key],key+"="+str(spec[key]))
  for key in ("ctx_checkpoints","n_ctx"):
    require((settings[key] or 0)>=spec[key+"_min"],key+" >= "+str(spec[key+"_min"]))
  settings["slot_limit"]=settings["n_ctx"]
  if check_slot:
    cap=flag_value(argv,("--kv-unified-per-slot",))
    cap=int(env.get("LLAMA_ARG_KV_UNIFIED_PER_SLOT","0") if cap is None else cap)
    if cap>0: settings["slot_limit"]=min(settings["n_ctx"],cap)
  return settings


def _indexed_checkpoint_contract(session,argv,env,span):
  CHECKPOINT_LAUNCH, CHECKPOINT_FULL_LIMIT, ordinary_checkpoint_body, prompt_parts, CHECKPOINTS, FAST_TAIL, PAD, INDEXED_WIDTHS = owner_import("boltbeam.collectors.dispatch_boundaries", "CHECKPOINT_LAUNCH", "CHECKPOINT_FULL_LIMIT", "ordinary_checkpoint_body", "prompt_parts", "CHECKPOINTS", "FAST_TAIL", "PAD", "INDEXED_WIDTHS")
  kv_tiers, CHECKPOINT = owner_import("boltbeam.search.dispatch", "kv_tiers", "CHECKPOINT")
  plan=session["dispatch_targets"]
  recorded=plan["indexed_checkpoint"]
  spec=recorded["required_launch"]
  def require(ok,what):
    if not ok: raise Refused("combined checkpoint replay requires "+what)
  require(plan.get("schema")=="boltbeam.dispatch_targets.v1" and
          all(re.fullmatch("[0-9a-f]{64}",plan.get(key,"")) for key in ("manifest_sha256","report_sha256")),
          "current source report and manifest pins")
  require(spec==dict(CHECKPOINT_LAUNCH,ctx_checkpoints_min=CHECKPOINTS,n_ctx_min=spec.get("n_ctx_min")) and
          type(spec["n_ctx_min"]) is int and PAD<=spec["n_ctx_min"]<=CHECKPOINT_FULL_LIMIT,"the pinned ordinary profile")
  settings=_checkpoint_settings(spec,argv,env,require,check_slot=True)
  require(settings["ctx_checkpoints"]==CHECKPOINTS,f"ctx_checkpoints={CHECKPOINTS}")
  require((env.get(CHECKPOINT["pad"]) or str(CHECKPOINT["default_pad"]))==str(PAD),f"{PAD}-cell KV padding")
  turns=session["turns"]
  require(span is None or tuple(span)==(1,len(turns)),"the complete session from turn 1")
  rows=recorded["turns"]
  result={row["turn"]:row for row in rows}
  ids=list(result)
  require(ids and len(result)==len(rows) and ids==list(range(ids[0],len(turns)+1)) and ids[0]>=1,
          "one split for each appended turn")
  probes={p["turn"]:p for p in plan["probes"] if "full_kv_target" in p}
  allowed=set(kv_tiers(False))
  swa=max(kv_tiers(True))
  for i,row in result.items():
    cache=row["cache"]
    turn=turns[i-1]
    body=turn["request"]["body"]
    require(turn["request"]["path"]=="/v1/completions" and cache==turn.get("expected_cache",0) and
            ordinary_checkpoint_body(body),"ordinary completions with declared cache use")
    length,reply=token_request(body,expected_cache=cache)
    require(reply==turn["reply_tokens"]==1 and length<settings["slot_limit"] and row["parts"]==prompt_parts(length-cache),
            "an exact planned split and space for the one-token reply")
    if cache: _warm_prefix(turns,i,body,cache,plan)
    if p:=probes.pop(i,None):
      width,pre,depth=(p[key] for key in ("rows","prefix","full_kv_target"))
      batch=CHECKPOINT_LAUNCH["n_batch"]
      if p.get("conditional") is True:
        require(pre in (2*batch,CHECKPOINT_FULL_LIMIT//2) and cache in (0,pre) and
                width in (1,INDEXED_WIDTHS[0]-1,INDEXED_WIDTHS[1]+1,batch) and
                len(p["targets"])==1 and p["targets"][0][1]==("conditional-warm" if cache else "conditional-cold"),
                "conditional attention width and prefix")
      else:
        lo=1 if p.get("plain") is True else INDEXED_WIDTHS[0]
        hi=INDEXED_WIDTHS[0]-1 if p.get("plain") is True else INDEXED_WIDTHS[1]
        require(lo<=width<=hi and (pre==cache if cache else pre in (0,batch)),
                "a targeted width following its declared prefix")
      padded=max(PAD,1<<(pre+width-1).bit_length())
      require(depth in allowed and depth==padded and p["swa_kv_target"]==min(depth,swa) and
              p["output_rows"]==0 and p["final_output_rows"]==1 and len(row["parts"])>=2 and
              width==row["parts"][-2] and length==pre+width+FAST_TAIL and length<=depth,
              "the targeted padded KV tier and no-output middle batch")
    else:
      require(not cache,"a cold seed or a linked indexed target")
  require(not probes,"all indexed targets bound to recorded turns")
  return result


def checkpoint_contract(session,argv,env,*,span=None,trace=False):
  """Only the targeted split plan needs this contract. Also applies to native census."""
  plan=session.get("dispatch_targets") or {}
  if "indexed_checkpoint" in plan:
    if {"checkpoint_tail","checkpoint_cached_prefix","trace_reply_tokens"} & plan.keys():
      raise Refused("combined checkpoint replay cannot also declare a standalone checkpoint contract")
    return _indexed_checkpoint_contract(session,argv,env,span)
  cached="checkpoint_cached_prefix" in plan
  reply=plan.get("trace_reply_tokens",1)
  if "trace_reply_tokens" in plan and (not trace or "checkpoint_tail" not in plan or type(reply)!=int or reply<2):
    raise Refused("checkpoint calibration requires a trace and a multi-token reply")
  if "checkpoint_tail" not in plan:
    if cached: raise Refused("checkpoint cached prefix requires checkpoint_tail=4")
    return None
  (CHECKPOINT_LAUNCH,FAST_TAIL,INDEXED_WIDTHS,checkpoint_launch,checkpoint_pair_span,checkpoint_probe,checkpoint_turn,ordinary_checkpoint_body) = owner_import(
    "boltbeam.collectors.dispatch_boundaries", "CHECKPOINT_LAUNCH", "FAST_TAIL", "INDEXED_WIDTHS", "checkpoint_launch", "checkpoint_pair_span",
    "checkpoint_probe", "checkpoint_turn", "ordinary_checkpoint_body")
  def require(ok,what):
    if not ok: raise Refused("checkpoint split requires "+what)
  batch=CHECKPOINT_LAUNCH["n_batch"]
  if cached:
    require("checkpoint_prefix" not in plan,"a single checkpoint prefix mode")
  prefix=plan["checkpoint_cached_prefix"] if cached else plan.get("checkpoint_prefix",batch)
  tail=plan["checkpoint_tail"]
  spec=checkpoint_launch(prefix,cached=cached)
  require(plan.get("schema")=="boltbeam.dispatch_targets.v1" and type(tail) is int and tail==FAST_TAIL and
          plan.get("required_launch")==spec,"the recorded fast checkpoint profile")
  settings=_checkpoint_settings(spec,argv,env,require,check_slot=prefix!=batch)
  widths=len(plan.get("probes",[])) if cached else INDEXED_WIDTHS[0]
  require(widths in INDEXED_WIDTHS,"all decode widths plus control or the complete indexed range")
  if prefix!=batch:
    full_kv=2*prefix if cached else spec["n_ctx_min"]
    require(plan.get("probes")==[checkpoint_probe(prefix,i,full_kv,cached=cached) for i in range(1,widths+1)],
            "probes bound to the checkpoint prefix")
    require(settings["slot_limit"]>prefix+widths+tail,"room for the full prompt and reply in one slot")
  turns=session["turns"]
  require(len(turns)==widths*(2 if cached else 1),"all planned checkpoint turns including the control")
  if cached and span is not None:
    require(checkpoint_pair_span(*span) and span[1]<=len(turns),"complete cold seed and cached extension pairs")
  for i,turn in enumerate(turns,1):
    request=turn["request"]
    body=request["body"]
    require(ordinary_checkpoint_body(body),"ordinary completion")
    length,expected_cache=checkpoint_turn(prefix,tail,i,cached=cached)
    if cached:
      require(turn.get("expected_cache",0)==expected_cache,"exact planned cache use for each pair")
      if expected_cache: _warm_prefix(turns,i,body,expected_cache,plan)
    require(request["path"]=="/v1/completions" and token_request(body,expected_cache=expected_cache)==(length,1 if cached and i%2 else reply),
            "one completion of the planned length")
    if reply>1: require(length+reply<=settings["n_ctx"],"context room for calibration")
  return (batch,tail) if prefix==batch else (batch,tail,prefix)


# --- --cross: one session on several engines' servers --------------------------------------------------------------------
CROSS_RUNS = "cross_runs.json"


def parse_cross(spec:str) -> dict[str, Any]:
  """NAME=ENGINE=SERVER_ARGV (leading VAR=value tokens its environment): one engine's server for --cross."""
  from boltbeam.collectors.replay import REPLAY_ENGINES
  name, _, rest = spec.partition("=")
  eng, _, argv = rest.partition("=")
  if not NAME.match(name) or eng not in REPLAY_ENGINES or not split_env(split_command(argv))[1]:
    raise Refused(f"--cross {spec[:80]!r}: give NAME=ENGINE=SERVER_ARGV, ENGINE one of {', '.join(REPLAY_ENGINES)}")
  return {"name": name, "engine": eng, "server_argv": argv}


def cross_run(*, out:str, specs:list[str], repeats:int, run_fn:Callable[..., dict[str, Any]], say:Callable[[str], None] = print, arms_file:str | None = None) -> dict[str, Any]:
  """--cross: the same session, turns, history and request mode on each engine's own server (two or more specs), as one
  session-ab record per engine and block, OUT/NAME/BLOCK/session_ab.json (a one-arm run, NAME, through that engine's
  adapter: collectors/replay.REPLAY_ENGINES), the blocks in the balanced order over the names (order). run_fn(out,
  server_argv, arms, engine, order_text, repeats, resume) is session-ab's run with every other input bound. A record already
  there resumes. Writes OUT/cross_runs.json (specs, plan, record paths) for workflow/session_compare.cross_engine. arms_file: a spec whose NAME is an arm of it runs that arm (its build and switches) on the spec's command."""
  got = [parse_cross(s) for s in specs]
  names = [g["name"] for g in got]
  if len(got) < 2 or len(set(names)) != len(names):
    raise Refused("--cross needs two or more engines' servers with distinct names")
  by, root, plan = {g["name"]: g for g in got}, pathlib.Path(out).expanduser(), order(names, repeats)
  doc = {"schema": "boltbeam.session_cross_runs.v1", "specs": got, "plan": plan, "records": []}; root.mkdir(parents=True, exist_ok=True)
  for block, name in plan:
    g, folder = by[name], root / name / str(block + 1)
    say(f"session-ab --cross: block {block + 1}, {name} ({g['engine']})")
    rec = run_fn(out=str(folder), server_argv=g["server_argv"], arms=[] if (filed := arms_file is not None and name in {f[0] for _, f in arms_file_fields(arms_file)}) else [f"{name}="], engine=g["engine"], order_text=name, repeats=1,
                 resume=(folder / FILE).exists(), **({"arms_file": arms_file} if filed else {}))
    doc["records"].append({"name": name, "engine": g["engine"], "block": block, "path": str(folder / FILE), "stopped": rec.get("stopped")})
    _write(root / CROSS_RUNS, doc)
    if rec.get("stopped"):
      break
  return doc

