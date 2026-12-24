"""Does this build compute right on this GPU: the engine's own operator test (data/compilers.json checks) run on the
binaries a build made, for the quantized formats the model uses, so a compiler no list knows is judged too.

    formats  the model's quantized weight formats (its GGUF header, read through formats.py), else every format the
             registry names a ggml_type_name for (the ones test-backend-ops covers): a build made before a model is chosen
    run      the engine row's command with the vendor's backend name; per format: ok / fail / skip case counts
    state    fail: a failing case, or the test itself failed; pass: it exited 0 with an ok case for every format the
             backend supports, and at least one; not checked: no row for the engine or backend, no test binary, a format
             the test does not cover, or it did not run (no GPU, a timeout): said why, never a pass
"""
from __future__ import annotations

import pathlib, re, subprocess
from typing import Any, Callable

from boltbeam import formats
from boltbeam.target import compilers

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def model_formats(model:str | pathlib.Path) -> list[str]:
  """The quantized weight formats a GGUF model's tensors use (formats.py names, e.g. IQ2_S); float tensors are left out."""
  from boltbeam.profile import gguf
  _, tensors, _ = gguf.read_gguf_split(model)
  rows = [formats.require(("ggml", t), str(model)) for t in {t for _, _, t, _ in tensors}]
  return sorted(r["name"] for r in rows if r["family"] != "float")


def all_formats() -> list[str]:
  return sorted(r["name"] for r in formats.rows() if r.get("ggml_type_name") and "same_as" not in r)


def command(engine:str, folder:pathlib.Path, backend:str | None, names:list[str]) -> tuple[list[str] | None, str | None]:
  """(argv, None) or (None, why it is not checked)."""
  r = compilers.table()["checks"].get(engine)
  if r is None:
    return None, f"BoltBeam has no build check for {engine} (data/compilers.json checks)"
  if backend not in r["backend"]:
    return None, f"no build check for {engine} on the {backend} backend (data/compilers.json checks.{engine}.backend)"
  if not names:
    return None, "the model has no quantized format to check"
  if lack := [n for n in names if not formats.require(n, "build check").get("ggml_type_name")]:
    return None, f"{r['target']} covers no {', '.join(lack)} (data/formats.json ggml_type_name)"
  binary = folder / r["path"]
  if not binary.is_file():
    return None, f"{binary} is not built: the build's {r['target']} target makes it"
  fill = {"backend": r["backend"][backend], "ops": ",".join(r["ops"]), "types": "|".join(formats.require(n, "build check")["ggml_type_name"] for n in names)}
  return [str(binary), *(a.format(**fill) for a in r["argv"])], None


def parse(engine:str, text:str, names:list[str]) -> dict[str, dict[str, int]]:
  """{format: {ok, fail, skip}} from the test's case lines; a format with no line has all zeros."""
  r = compilers.table()["checks"][engine]
  by = {formats.require(n, "build check")["ggml_type_name"]: n for n in names}
  out = {n: {"ok": 0, "fail": 0, "skip": 0} for n in names}
  for m in re.finditer(r["case"], ANSI.sub("", text), re.M):
    if (n := by.get(m.group("type"))) is not None:
      out[n][r["results"][m.group("result")]] += 1
  return out


def judge(rc:int, counts:dict[str, dict[str, int]], tail:str = "") -> tuple[str, str]:
  """(state, why) from the exit code and the per-format counts; nothing compared is never a pass."""
  if failed := [f"{n} ({c['fail']} failing)" for n, c in counts.items() if c["fail"]]:
    return "fail", "wrong results for " + ", ".join(failed)
  if not any(c["ok"] for c in counts.values()):
    return "not checked", f"no case compared (exit {rc}){': ' + tail[-200:] if tail else ''}"
  if rc != 0:
    return "fail", f"the test exited {rc} with no failing case named"
  if quiet := [n for n, c in counts.items() if not c["ok"] and not c["skip"]]:
    return "not checked", f"no case ran for {', '.join(quiet)}"
  skipped = [n for n, c in counts.items() if not c["ok"]]
  return "pass", "every case matched the CPU backend" + (f"; not supported on this backend: {', '.join(skipped)}" if skipped else "")


def run(engine:str, folder:str | pathlib.Path, backend:str | None, names:list[str] | None = None, *,
        exe:Callable[..., Any] | None = None, confirm:bool = True) -> dict[str, Any]:
  """The check on a build folder: {state, why, formats: {name: counts}, failing: the failing case lines, unstable, command,
  output_tail}. The test draws new random inputs each run, so a format that fails is run once more (confirm): a miscompile
  fails again (cicc 13.2.78: every run, most cases); one that passes the rerun is called unstable, said, not refused
  (measured: 1 MXFP4 case of 165 failed once on a 13.5 build that passed whole before)."""
  names = all_formats() if names is None else names
  argv, why = command(engine, pathlib.Path(folder), backend, names)
  if argv is None:
    return {"state": "not checked", "why": why, "formats": {}, "command": None}
  try:
    p = (exe or subprocess.run)(argv, capture_output=True, text=True, timeout=compilers.table()["checks"][engine]["timeout_s"])
  except (OSError, subprocess.SubprocessError) as exc:
    return {"state": "not checked", "why": f"{pathlib.Path(argv[0]).name} did not run: {type(exc).__name__}: {exc}", "formats": {}, "command": argv}
  text = ANSI.sub("", (p.stdout or "") + (p.stderr or "")).strip()
  counts = parse(engine, text, names)
  out = {"failing": [x for x in text.splitlines() if x.rstrip().endswith("FAIL") and "(" in x][:20], "unstable": {}}
  if confirm and (bad := [n for n, c in counts.items() if c["fail"]]):
    again = run(engine, folder, backend, bad, exe=exe, confirm=False)
    for n in bad:
      if again["formats"].get(n, {}).get("fail") == 0 and again["formats"].get(n, {}).get("ok"):
        out["unstable"][n] = counts[n]["fail"]
        counts[n] = again["formats"][n]  # the rerun's counts stand
  rc = p.returncode if any(c["fail"] for c in counts.values()) or not out["unstable"] else 0  # its only failures passed the rerun
  state, why = judge(rc, counts, text)
  if out["unstable"]:
    why += "; unstable (failed once, passed a rerun on new random inputs): " + ", ".join(f"{n} ({k} case{'s' * (k > 1)})" for n, k in out["unstable"].items())
  return {"state": state, "why": why, "formats": counts, **out, "command": argv, "output_tail": text[-400:]}


def words(res:dict[str, Any]) -> str:
  per = "; ".join(f"{n} {'FAIL' if c['fail'] else 'ok' if c['ok'] else 'not supported' if c['skip'] else 'no case'} "
                  f"({c['ok']} ok, {c['fail']} failing)" for n, c in res.get("formats", {}).items())
  return f"{res['state']}: {res['why']}" + (f" [{per}]" if per else "")


def stock(build:dict[str, Any], name:str) -> bool:
  """The engine's own variable, not one of our switches: the name is in the build's base source (its clone's base
  commit, else a copied tree's first commit), which no mod has touched. False when that source cannot be read."""
  w, base = str(build.get("folder") or ""), str(build.get("base_commit") or "")
  git = lambda *a: subprocess.run(["git", "-C", w, *a], capture_output=True, text=True)  # noqa: E731
  if not w or git("rev-parse", "--git-dir").returncode:
    return False
  at = base if base and not git("cat-file", "-e", f"{base}^{{commit}}").returncode else (git("rev-list", "--max-parents=0", "HEAD").stdout.split() or [""])[-1]
  return bool(at) and not git("grep", "-q", "-F", name, at, "--").returncode


def arms(engine:str, on:dict[str, str], build:dict[str, Any]) -> dict[str, Any]:
  """Which of the ON arm's switches OFF drops: each (switch, value) classed by the mods index row whose switch and `on`
  match (a row whose `on` is not one plain value, a count or a path, matches any value), in the build's mods versions.
  Only identical switches are varied; any other class is held in both arms with every switch its row's depends_on.run
  needs and the switch its spend row must run with (tune's `with`), so OFF runs the same gated set (a dependency
  missing: the engine ignores the switch). A name with no row that the build's base source has (stock) is the
  engine's own: held, said. {held: {switch: why}, varied, refused: why no class, or None}."""
  from boltbeam.workflow import mods, tune
  rows = mods.mods(engine)
  by = {m["id"]: m for m in rows}
  if vers := {by[b["id"]]["version"] for b in build.get("mods") or [] if b.get("id") in by}:
    rows = [m for m in rows if m["version"] in vers]
  def match(name:str, value:str) -> list[dict[str, Any]]:
    named = [m for m in rows if mods.switch(m) == name and (m.get("switch") or {}).get("kind") == "env"]
    return [m for m in named if mods.run_on(m) == value] or [m for m in named if mods.run_on(m) is None]
  got = {k: match(k, v) for k, v in on.items()}
  held = {k: "not one of our switches: the engine's own (in its base source), kept in both arms" for k, g in got.items() if not g and stock(build, k)}
  if lack := [f"{k}={on[k]}" for k, g in got.items() if not g and k not in held] + [f"{k}={on[k]} (rows {', '.join(m['id'] for m in g)} differ)"
                                                                                  for k, g in got.items() if len({m['output'] for m in g}) > 1]:
    return {"held": {}, "varied": [], "refused": f"no class for {', '.join(lack)} at mods {mods.commit()[:9]}: the index there has no "
            "one row for that switch and value (set $BOLTBEAM_IE_MODS and $BOLTBEAM_IE_MODS_PIN to an index that has)"}
  held |= {k: g[0]["output"] for k, g in got.items() if g and g[0]["output"] != "identical"}
  spend = ((tune.table()["engines"].get(engine) or {}).get("spend") or {}).get("rows") or []
  todo, seen = [m for k in held for m in got[k]], set()
  while todo:
    if (m := todo.pop())["id"] in seen:
      continue
    seen.add(m["id"])
    mine = {f"{m['engine']}/{m['name']}", m["id"]}
    withs = [r["with"] for r in spend if r.get("mod") in mine and r.get("with")]  # tune runs it only with that mod's switch set
    for dep in [d for d in rows if d["version"] == m["version"] and (d["name"] in (m.get("depends_on") or {}).get("run", [])
                                                                      or any(w.get("mod") in (f"{d['engine']}/{d['name']}", d["id"]) for w in withs))]:
      todo.append(dep)
    for s, why in [(mods.switch(d), f"run dependency of {m['name']}") for d in rows if d["version"] == m["version"] and d["name"] in (m.get("depends_on") or {}).get("run", [])] + \
                  [(s, f"{m['name']} runs with it (tune's spend row)") for w in withs for s in (w.get("switch") or {})]:
      if s in on and s not in held:
        held[s] = why
  return {"held": held, "varied": sorted(k for k in on if k not in held), "refused": None}


def schedule(arm:dict[str, Any]) -> dict[int, tuple[Any, Any]]:  # a run's drafts per turn: (drafted, accepted), the server's own counts
  return {t["i"]: (t.get("draft_n"), t.get("draft_accepted")) for t in arm.get("turns") or []}


def exact(engine:str, build:dict[str, Any], server_argv:str, out:pathlib.Path, *, run:Callable[..., Any] | None = None,
          say:Callable[[str], None] = print, environ:dict[str, str] | None = None) -> dict[str, Any]:
  """(b) of the owner's rule: our switches and kernel list on give the replies of the same build with them off. ON: the line
  as given, the build's run_env (workflow/mods) only for a switch the line does not set (a differing value is said); OFF: the line with every identical switch removed (arms: the class
  of each (switch, value) from the mods index resolve reads, $BOLTBEAM_IE_MODS_PIN too); a gated switch, its run
  dependencies and the server's own settings (keep, every argument: the draft model too) stay in both arms. A switch
  with no class there is not checked, named. out: a new folder per run. Pass only on session-ab's own verdict (both
  arms valid, the ON comparison not refused: identity, gate 3) and the same drafts per turn (drafted, accepted): equal
  text from other drafts is its own state, never a pass. {state, why, identity, held, varied}."""
  import datetime, json, os
  from boltbeam.collectors import session_ab
  from boltbeam.core.shell import command_line, split_command
  from boltbeam.workflow import mods
  r = (compilers.table()["checks"].get(engine) or {}).get("exact")
  binary = pathlib.Path(build.get("folder") or "") / (r or {}).get("server", "")
  if r is None or not binary.is_file():
    return {"state": "not checked", "why": f"no exactness check for {engine}, or no server in {build.get('folder')}"}
  ours = lambda w: re.match(r["switches"] + r"[A-Z0-9_]*=", w) and not re.match(r["keep"], w)  # noqa: E731
  if leak := sorted(k for k in (os.environ if environ is None else environ) if ours(k + "=")):
    return {"state": "not checked", "why": f"this shell exports {', '.join(leak)}: unset them first, so OFF is the build's stock path"}
  toks = split_command(server_argv)
  try:
    with mods.reading(mods.resolve(say)):  # the build's switches and every class from the one commit read
      line, env = dict(w.split("=", 1) for w in toks if ours(w)), mods.run_env(build)
      on = {**env, **line}  # the line's own value wins: ON is the user's configuration, the build's run env only fills in
      split = arms(engine, on, build)
  except mods.Refused as exc:
    return {"state": "not checked", "why": f"the mods index: {exc}"}
  if split["refused"] or not split["varied"]:
    return {"state": "not checked", "why": split["refused"] or "nothing of ours to vary: every switch on the line is held in both arms"}
  held, kept = split["held"], {k: on[k] for k in split["held"]}
  vary = [f"{k}={on[k]}" + (f" (the line's; the build's run env sets {env[k]})" if k in line and env.get(k, line[k]) != line[k] else "") for k in split["varied"]]
  said = (f"held in both arms: {', '.join(f'{k} ({w})' for k, w in held.items())}; " if held else "") + "varied: " + ", ".join(vary)
  say(f"doctor --exact: {said}")
  out = out / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
  out.mkdir(parents=True, exist_ok=True)
  prompts = json.loads((pathlib.Path(compilers.PATH).parent / "mtp_prompts.json").read_text())["prompts"]
  (out / "prompts.json").write_text(json.dumps({"system": "", "turns": [{"user": p["text"], "reply_tokens": r["reply_tokens"]} for p in prompts]}))
  lib = {"LD_LIBRARY_PATH": ":".join(x for x in [str(binary.parent), (os.environ if environ is None else environ).get("LD_LIBRARY_PATH")] if x)}
  try:
    rec = (run or session_ab.run)(out=str(out), server_argv=command_line({}, [w for w in toks if not ours(w)]), session=str(out / "prompts.json"),
                                  repeats=1, engine=engine, arms=[f"OFF={command_line({**kept, **lib}, [binary])}", f"ON={command_line({**on, **lib}, [binary])}"],
                                  count_only=True, say=say)
    from boltbeam.workflow.session_ab import analyze
    rec["analysis"] = analyze(rec)  # session-ab's own reading of a record, as its command does
    (out / session_ab.FILE).write_text(json.dumps(rec, indent=1, default=str))
  except (session_ab.Refused, OSError, ValueError, RuntimeError) as exc:
    return {"state": "not checked", "why": f"session-ab: {exc}", "held": held, "varied": vary}
  a, sides = rec["analysis"], {"held": held, "varied": vary}
  got = (a.get("identity") or {}).get("ON") or []
  cmp = {c["arm"]: c for c in a.get("comparisons") or []}
  if not (a.get("valid") or {}).get("OFF") or not (a.get("valid") or {}).get("ON") or "ON" not in cmp or cmp.get("OFF", {}).get("refused"):
    return {"state": "not checked", "why": f"an arm did not run valid (session-ab record in {out}); {said}", "identity": got, **sides}
  if cmp["ON"]["refused"]:
    return {"state": "fail", "why": f"ON differs from OFF ({'; '.join(cmp['ON']['refused'])}): our code is not exact on this build; {said}; record in {out}", "identity": got, **sides}
  first = {n: next(r for r in rec["arms"] if r["name"] == n and r["valid"]) for n in ("OFF", "ON")}
  d_off, d_on = schedule(first["OFF"]), schedule(first["ON"])
  if moved := [i for i in sorted(set(d_off) | set(d_on)) if d_off.get(i) != d_on.get(i)]:
    i = moved[0]
    return {"state": "schedule differs", "why": f"text equal, draft schedule differs on {len(moved)} turns (turn {i}: drafted/accepted OFF "
            f"{'/'.join(map(str, d_off.get(i) or ()))} vs ON {'/'.join(map(str, d_on.get(i) or ()))}): a varied switch changes the drafts, so equal "
            f"text here is not identity; {said}; record in {out}", "identity": got, **sides}
  return {"state": "pass", "why": f"ON vs OFF replies and drafts equal on {', '.join(got)} turns, every kernel entry loaded; {said} (session-ab, {out})", "identity": got, **sides}
