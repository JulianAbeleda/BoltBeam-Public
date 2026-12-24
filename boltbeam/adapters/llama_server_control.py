"""Exact-token llama.cpp correctness canary using the completion server.

This adapter is not a second benchmark authority. It starts the pinned llama.cpp
runtime, supplies the exact token ids emitted by tinygrad's authority, and
normalizes one fixed-depth decode result for the matched-control runner. Its
request time is diagnostic only; llama-bench remains timing authority.
"""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import signal
import socket

from boltbeam.core.canonical import sha256_hex
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from boltbeam.vocab import SCHEMA_RUNTIME_OUTPUT_IDENTITY

JsonPost = Callable[[str, Mapping[str, Any], float], dict[str, Any]]
LIVE_REFERENCE_MAX_POSITIONS = 64  # native diagnostic v1 request bound, not a quality sample size
LIVE_REFERENCE_MAX_ATTEMPTS = 256  # native diagnostic v1 attempt/receipt bound


def live_reference_rows(raw:Mapping[str, Any], reference:Sequence[int], prefix:int) -> dict[str, Any]:
  """Validate native diagnostic receipts; never a divergence or quality judgment."""
  import math
  from boltbeam.quantization.speed_up import table
  n_probs = table()["threshold"]["lossy"]["min_n_probs"]
  diag = raw.get("live_reference") or {}
  ref, emitted, previous, rejected, restored, widths, phases = list(reference), [], None, 0, 0, set(), set()
  if diag.get("schema") != "llama.live_reference.diagnostic.v1" or diag.get("quality_pass") is not False or raw.get("tokens") != ref or raw.get("tokens_evaluated") != prefix:
    raise ValueError("live reference: wrong diagnostic mode, prompt or emitted reference")
  attempts = diag.get("attempts") or []
  if not 1 <= len(attempts) <= LIVE_REFERENCE_MAX_ATTEMPTS:
    raise ValueError("live reference: bounded native attempt receipts unavailable")
  for number, a in enumerate(attempts):
    start, draft, rows, obs, phase = a["start"], a["draft"], a["rows"], a["observations"], a["phase"]
    if a["attempt"] != number or start != len(emitted) or len(rows) != len(draft) + 1 or len(set(rows)) != len(rows) or phase not in ("prefill", "decode", "verify", "replay"):
      raise ValueError("live reference: inconsistent native attempt/row/cursor")
    if previous is not None and (phase != "replay" or draft != previous):
      raise ValueError("live reference: checkpoint restore did not replay its accepted prefix")
    if previous is None and phase == "replay":
      raise ValueError("live reference: replay without a preceding abandoned attempt")
    if (phase in ("prefill", "decode") and draft) or (phase == "prefill" and (start or number)):
      raise ValueError("live reference: inconsistent initial/decode phase")
    want = min(len(rows), len(ref) - start)
    for i, proposed in enumerate(draft[:want]):
      if proposed != ref[start + i]:
        want = i + 1
        break
    if not obs or len(obs) != want:
      raise ValueError("live reference: missing rows or observations beyond a rejected prefix")
    widths.add(len(rows)); phases.add(phase)
    for i, o in enumerate(obs):
      pos, top = start + i, o["top"]
      vocab = o["vocab"]
      if (o["pos"] != pos or o["row"] != rows[i] or o["ref"] != ref[pos] or o["context_pos"] != prefix + pos or
          o["source"] != "raw_pre_sampler" or o["logits_count"] != vocab or
          (o["sampled_ids"] is not None and o["sampled_ids"] != "identity") or
          o.get("sampled_candidates_count") not in (0, vocab) or
          o.get("candidate_mapping") != ("implicit_identity" if o["sampled_ids"] is None else "explicit_full_identity") or
          not isinstance(vocab, int) or vocab < n_probs or len(top) != n_probs or len({v[0] for v in top}) != n_probs or
          any(not isinstance(t, int) or not 0 <= t < vocab or not math.isfinite(p) or p > 0 for t, p in top) or
          any(top[j][1] < top[j + 1][1] for j in range(len(top) - 1)) or
          not math.isfinite(o["ref_logprob"]) or o["ref_logprob"] > 0 or not math.isfinite(o["log_normalizer"])):
        raise ValueError("live reference: wrong history/row or unavailable raw full-vocabulary probabilities")
    accepted = [o["ref"] for o in obs]
    rollback = len(rows) - len(obs)
    if draft and (a.get("accepted") != accepted or a.get("rollback") != rollback):
      raise ValueError("live reference: acceptance/rollback receipts disagree with native observations")
    rejected += bool(draft and rollback)
    if a["state"] == "abandoned":
      if not rollback or not a.get("target_restored") or not a.get("draft_restored") or any(o["emitted"] is not None for o in obs):
        raise ValueError("live reference: abandoned attempt lacks complete native restore receipts")
      previous = accepted
      restored += 1
    elif a["state"] == "committed":
      if draft and (not a.get("tail_removed") or a.get("native_accept") != len(obs) - 1):
        raise ValueError("live reference: native acceptance/tail-removal receipt unavailable")
      if any(o["emitted"] != start + i for i, o in enumerate(obs)):
        raise ValueError("live reference: missing/duplicate emission links")
      emitted.extend(accepted)
      previous = None
    else:
      raise ValueError("live reference: incomplete native attempt")
  if previous is not None or emitted != ref or diag.get("committed") != len(ref):
    raise ValueError("live reference: reference incomplete or checkpoint not replayed")
  return {"positions": len(emitted), "attempts": len(attempts), "rejected": rejected, "checkpoint_restores": restored,
          "widths": sorted(widths), "phases": sorted(phases), "quality_pass": False,
          "coverage": "native verify/rejection receipts present" if rejected and "verify" in phases else "insufficient native rejection coverage",
          "state_restoration_proof": "not established by call receipts; matched numerical control still required"}


def live_reference(text:str, out:str | pathlib.Path, *, prefixes:Sequence[int], positions:int,
                   base_url:str, post:JsonPost = None, timeout_s:float = 600.0) -> dict[str, Any]:
  """At most 128 reference outputs per server; actual proposals/rollback, no speed or quality claim."""
  from boltbeam.artifacts.run_io import write_json
  from boltbeam.quantization.speed_up import table
  n_probs = table()["threshold"]["lossy"]["min_n_probs"]
  post = post or _json_post
  depths = list(prefixes)
  if not 1 <= positions <= LIVE_REFERENCE_MAX_POSITIONS or not 1 <= len(depths) <= 2 or len(set(depths)) != len(depths) or min(depths) < 1:
    raise ValueError("live reference: one or two distinct positive prefixes, 1..64 positions")
  root = pathlib.Path(out).expanduser()
  root.mkdir(parents=True, exist_ok=True)
  with urllib.request.urlopen(base_url + "/props", timeout=30) as response:
    props = json.load(response)
  if props.get("live_reference_diagnostic") != "llama.live_reference.diagnostic.v1":
    raise ValueError("live reference: this server lacks the enabled native diagnostic capability")
  capacity, slots = (props.get("default_generation_settings") or {}).get("n_ctx"), props.get("total_slots")
  if slots != 1 or not isinstance(capacity, int) or max(depths) + positions >= capacity:
    raise ValueError("live reference: actual single-slot capacity unavailable or insufficient")
  tokens = post(base_url + "/tokenize", {"content": text, "add_special": True}, timeout_s)["tokens"]
  if len(tokens) < max(depths) + positions:
    raise ValueError("live reference: public corpus is too short for the requested depths")
  record = {"schema": "boltbeam.live_reference.diagnostic.v1", "build_info": props.get("build_info"),
            "allocation": {"per_slot": capacity, "slots": slots}, "text_sha256": sha256_hex(text.encode()),
            "tokens_sha256": token_evidence(tokens)["sha256"], "quality_pass": False, "depths": {}}
  for depth in depths:
    ref = tokens[depth:depth + positions]
    body = {"prompt": tokens[:depth], "live_reference": ref, "n_predict": positions, "temperature": 0,
            "cache_prompt": False, "return_tokens": True, "stream": False, "n_probs": n_probs, "post_sampling_probs": False,
            "ignore_eos": True}
    try:
      raw = post(base_url + "/completion", body, timeout_s)
    except urllib.error.HTTPError as error:
      detail = error.read().decode(errors="replace")
      write_json(root / f"depth-{depth}-error.json", {"status": error.code, "detail": detail})
      raise ValueError(f"live reference: HTTP {error.code}: {detail[:2000]}") from error
    write_json(root / f"depth-{depth}-raw.json", raw)
    result = live_reference_rows(raw, ref, depth)
    record["depths"][str(depth)] = {**result, "reference": token_evidence(ref), "prefix_sha256": token_evidence(tokens[:depth])["sha256"]}
    write_json(root / "diagnostic.json", record)
  return record


def token_evidence(tokens:Sequence[int]) -> dict[str, Any]:
  values = [int(token) for token in tokens]
  encoded = ",".join(map(str, values)).encode()
  return {
    "count": len(values),
    "sha256": sha256_hex(encoded),
    "first_token_ids": values[:16],
    "token_ids": values,
  }


def _send(url:str, body:bytes, timeout:float) -> Any:
  with urllib.request.urlopen(urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST"), timeout=timeout) as r:
    return json.loads(r.read().decode())


def _json_post(url:str, payload:Mapping[str, Any], timeout_s:float) -> dict[str, Any]:
  value = _send(url, json.dumps(payload).encode(), timeout_s)
  if not isinstance(value, dict): raise ValueError("llama server returned a non-object response")
  return value


def _completion(post:JsonPost, base_url:str, prompt_tokens:Sequence[int], *, seed:int,
                cache_prompt:bool, timeout_s:float) -> tuple[int, dict[str, Any]]:
  payload = {
    "prompt": [int(token) for token in prompt_tokens],
    "n_predict": 1,
    "temperature": 0.0,
    "seed": int(seed),
    "cache_prompt": bool(cache_prompt),
    "return_tokens": True,
    "n_probs": 1,
  }
  response = post(base_url.rstrip("/") + "/completion", payload, timeout_s)
  tokens = response.get("tokens")
  if not isinstance(tokens, list) or len(tokens) != 1 or not isinstance(tokens[0], int):
    raise ValueError("llama completion did not return exactly one token id")
  if int(response.get("tokens_predicted", 1)) != 1:
    raise ValueError("llama completion did not predict exactly one token")
  return int(tokens[0]), response


def measure_fixed_depth_output(prompt_tokens:Sequence[int], *, warmups:int, seed:int = 20260617,
                               base_url:str = "http://127.0.0.1:8080", post:JsonPost = _json_post,
                               clock_ns:Callable[[], int] = time.perf_counter_ns,
                               timeout_s:float = 120.0) -> dict[str, Any]:
  """Measure the same post-prefill token lifecycle used by tinygrad's W row.

  tinygrad consumes one sampled token immediately after prompt prefill, advances
  the same cache for every warmup token, then starts a clean measured cycle. The
  llama control mirrors that lifecycle with exact prompt-token prefixes.
  """
  prompt = [int(token) for token in prompt_tokens]
  if not prompt: raise ValueError("matched llama control requires prompt token ids")
  if warmups < 0: raise ValueError("warmups must be non-negative")

  if warmups:
    warmup_token, _ = _completion(post, base_url, prompt, seed=seed,
                                  cache_prompt=False, timeout_s=timeout_s)
    warmup_prompt = [*prompt, warmup_token]
    for _ in range(warmups):
      warmup_token, _ = _completion(post, base_url, warmup_prompt, seed=seed,
                                    cache_prompt=True, timeout_s=timeout_s)
      warmup_prompt.append(warmup_token)

  prelude, prelude_response = _completion(post, base_url, prompt, seed=seed,
                                           cache_prompt=False, timeout_s=timeout_s)
  if prelude_response.get("tokens_evaluated") != len(prompt):
    raise ValueError("llama correctness canary did not evaluate the exact prompt-token count")
  started = clock_ns()
  generated, measured_response = _completion(post, base_url, [*prompt, prelude], seed=seed,
                                              cache_prompt=True, timeout_s=timeout_s)
  elapsed_ns = clock_ns() - started
  timings = measured_response.get("timings") if isinstance(measured_response.get("timings"), dict) else {}
  return {
    "schema": SCHEMA_RUNTIME_OUTPUT_IDENTITY,
    "provider_id": "llama.cpp/server",
    "claim_scope": "correctness_only",
    "prompt": token_evidence(prompt),
    "prelude": token_evidence([prelude]),
    "generated": token_evidence([generated]),
    "warmups": warmups,
    "decode_tokens": 1,
    "diagnostic_request_wall_ns": elapsed_ns,
    "runtime_predicted_ms": timings.get("predicted_ms"),
    "tokens_evaluated": measured_response.get("tokens_evaluated"),
    "cache_prompt": True,
    "sampling": {"temperature": 0.0, "seed": seed},
    "response_identity": {
      "prelude_generation_settings": prelude_response.get("generation_settings"),
      "measured_generation_settings": measured_response.get("generation_settings"),
    },
  }


def _free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return int(sock.getsockname()[1])


class ServerExited(RuntimeError):
  """The server exited before /health answered: its exit status (a signal's negative number), as the OS returned it."""

  def __init__(self, returncode:int):
    super().__init__(f"llama server exited with status {returncode}")
    self.returncode = returncode


def _wait_healthy(base_url:str, process:subprocess.Popen, timeout_s:float) -> None:
  deadline = time.monotonic() + timeout_s
  while time.monotonic() < deadline:
    if process.poll() is not None: raise ServerExited(process.returncode)
    try:
      with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=1) as response:
        if response.status == 200: return
    except (OSError, urllib.error.URLError):
      time.sleep(0.1)
  raise TimeoutError(f"llama server did not become healthy within {timeout_s:g}s")


@contextlib.contextmanager
def _running(command:list[str], base_url:str, log_path:str | pathlib.Path, startup_timeout_s:float,
             environ:Mapping[str, str] | None, stop_timeout_s:float = 5.0, started=None):
  """The command started in its own session with its output in the log, waited on until /health answers; stopped
  (its whole process group) when the block ends: SIGTERM, then SIGKILL after stop_timeout_s (a traced server writes
  its trace as it exits, which takes far longer than an untraced one's shutdown). started: called with the process
  once it is up, for a caller that accounts for its CPU or stops it itself."""
  log = pathlib.Path(log_path)
  log.parent.mkdir(parents=True, exist_ok=True)
  with log.open("w", encoding="utf-8") as stream:
    process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                               env=dict(os.environ if environ is None else environ), start_new_session=True)
    try:
      _wait_healthy(base_url, process, startup_timeout_s)
      if started: started(process)
      yield
    finally:
      if process.poll() is not None:  # the leader is gone (exited before /health): a child (vLLM's engine) may still hold the GPU
        try: os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError: pass
      else:
        try: os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        deadline = time.monotonic() + stop_timeout_s
        try: process.wait(timeout=stop_timeout_s)
        except subprocess.TimeoutExpired:
          try: os.killpg(process.pid, signal.SIGKILL)
          except ProcessLookupError: pass
          process.wait(timeout=5)
        while time.monotonic() < deadline:  # the group outlives its leader while a child (vLLM's engine) still exits
          try: os.killpg(process.pid, 0)
          except (ProcessLookupError, PermissionError): break  # EPERM: a group of zombies only (macOS), gone
          time.sleep(0.2)


@contextlib.contextmanager
def serve(*, executable:str | pathlib.Path, model:str | pathlib.Path, context_size:int, log_path:str | pathlib.Path,
          startup_timeout_s:float = 180.0, environ:Mapping[str, str] | None = None, extra:Sequence[str] = ()):
  """One clean llama server on a free local port for the block: yields (base url, its command), then stops it."""
  server = pathlib.Path(executable).expanduser().absolute()
  model_path = pathlib.Path(model).expanduser().absolute()
  if not server.is_file(): raise FileNotFoundError(f"llama server not found: {server}")
  if not model_path.is_file(): raise FileNotFoundError(f"model not found: {model_path}")
  port = _free_port()
  base_url = f"http://127.0.0.1:{port}"
  command = [str(server), "--model", str(model_path), "--host", "127.0.0.1", "--port", str(port),
             "--ctx-size", str(context_size), "--n-gpu-layers", "99", "--no-warmup", *extra]
  with _running(command, base_url, log_path, startup_timeout_s, environ):
    yield base_url, command


OWN_FLAGS = ("--host", "--port")  # the only flags serve_argv replaces in a user's command


def own_argv(argv:Sequence[str], port:int) -> list[str]:
  """The user's server command with only --host and --port replaced (a loopback host and this port); nothing added."""
  out, skip = [], False
  for a in argv:
    if skip:
      skip = False
      continue
    if a in OWN_FLAGS:
      skip = True
      continue
    if a.split("=", 1)[0] in OWN_FLAGS:
      continue
    out.append(a)
  return [*out, "--host", "127.0.0.1", "--port", str(port)]


@contextlib.contextmanager
def serve_argv(argv:Sequence[str], *, log_path:str | pathlib.Path, startup_timeout_s:float = 600.0,
               environ:Mapping[str, str] | None = None, stop_timeout_s:float = 5.0, started=None):
  """The user's own server command on a free local port: yields (base url, the command run, seconds from start to
  /health answering), then stops it. started: _running's."""
  if not argv or not pathlib.Path(argv[0]).expanduser().is_file():
    raise FileNotFoundError(f"llama server not found: {argv[0] if argv else '(empty command)'}")
  port = _free_port()
  base_url = f"http://127.0.0.1:{port}"
  command = own_argv([str(pathlib.Path(argv[0]).expanduser()), *argv[1:]], port)
  began = time.monotonic()
  with _running(command, base_url, log_path, startup_timeout_s, environ, stop_timeout_s, started):
    yield base_url, command, time.monotonic() - began


def run_llama_server_control(*, executable:str | pathlib.Path, model:str | pathlib.Path,
                             prompt_tokens:Sequence[int], warmups:int, seed:int = 20260617,
                             context_size:int, log_path:str | pathlib.Path,
                             startup_timeout_s:float = 180.0, request_timeout_s:float = 120.0,
                             environ:Mapping[str, str] | None = None) -> dict[str, Any]:
  """Start one clean llama server, collect one matched row, and tear it down."""
  with serve(executable=executable, model=model, context_size=context_size, log_path=log_path,
             startup_timeout_s=startup_timeout_s, environ=environ) as (base_url, command):
    result = measure_fixed_depth_output(prompt_tokens, warmups=warmups, seed=seed, base_url=base_url,
                                        timeout_s=request_timeout_s)
  result["runtime_command"] = command
  result["runtime_log"] = str(pathlib.Path(log_path))
  return result


def teacher_forced(tokens:Sequence[int], out:str | pathlib.Path, *, start:int, positions:int, stride:int, n_probs:int,
                   base_url:str = "http://127.0.0.1:8080", post:Callable[[str, bytes, float], dict[str, Any]] | None = None,
                   timeout_s:float = 3600.0, say:Callable[[str], None] = lambda _m: None, rows:str = "last") -> dict[str, Any]:
  """Next-token distributions teacher-forced on tokens (the lossy gate's divergence rows, math/noninferior.blocks): one
  completion of tokens[:start] fills the cache, then each request appends exactly stride tokens (the server's ubatches of
  them: a decode kernel's own shape at that depth, e.g. 4 for an MTP verify batch, or prompt batches, eval/lossy_gate.shape_of) with n_predict 1 and the top n_probs
  pre-sampling probabilities (a full-vocabulary softmax of the logits; llama-server turns backend sampling off for such a
  request). With n_predict 1 the sampled token is never cached, so the next request is a pure append; a reply whose
  timings.prompt_n is not stride is a cache miss and is kept, marked, for the reader to drop. Writes one JSON line per
  position to out: pos, ref (tokens[pos], the reference), top [[id, logprob]], prompt_n, ms. rows "verify": all W rows of each
  append, W-1 by prompt-logprobs on the cached prefix (port LLAMA_PROMPT_LOGPROBS_CACHED=1, _ROWS >= W), each with its row."""
  toks = [int(t) for t in tokens]
  if start < 1 or stride < 1 or start + stride * positions >= len(toks):
    raise ValueError(f"teacher forcing needs start >= 1 and start + stride x positions < {len(toks)} tokens")
  post, url = post or _send, base_url.rstrip("/") + "/completion"
  head, tail = ",".join(map(str, toks[:start])), json.dumps({"n_predict": 1, "temperature": 0.0, "cache_prompt": True, "n_probs": n_probs,
                                                               "post_sampling_probs": False})[1:]
  t0 = time.perf_counter()
  first = post(url, ('{"prompt":[' + head + '],' + tail).encode(), timeout_s)
  rec = {"start": start, "stride": stride, "positions": positions, "n_probs": n_probs, "tokens": token_evidence(toks)["sha256"],
         "prefix_s": time.perf_counter() - t0, "prefix_prompt_n": (first.get("timings") or {}).get("prompt_n"), "misses": 0}
  say(f"prefix of {start} tokens in {rec['prefix_s']:.1f} s")
  with open(out, "w") as f:
    for j in range(positions):
      end = start + stride * (j + 1)
      head += "," + ",".join(map(str, toks[end - stride:end]))
      t1 = time.perf_counter()
      more = f',"prompt_logprobs":{n_probs},"prompt_logprobs_from":{end - stride + 1},"prompt_logprobs_to":{end}' if rows == "verify" and stride > 1 else ""
      r = post(url, ('{"prompt":[' + head + ']' + more + ',' + tail).encode(), timeout_s)
      n, cp = (r.get("timings") or {}).get("prompt_n"), r.get("completion_probabilities")
      if not cp and not more:   # llama-server keeps no list for a sampled token that ends inside a UTF-8 character (process_token): the row is
        f.write(json.dumps({"pos": end, "ref": toks[end], "top": [], "no_list": True, "prompt_n": n}) + "\n")   # kept, marked, and read by no arm
        rec["no_list"] = rec.get("no_list", 0) + 1; continue
      top = [[int(x["id"]), float(x["logprob"])] for x in cp[0]["top_logprobs"]]
      rec["misses"] += n != stride
      ms, got = (time.perf_counter() - t1) * 1e3, r.get("prompt_logprobs") if more else []
      if more and (not isinstance(got, list) or [e.get("id") for e in got] != toks[end - stride + 1:end]):
        raise ValueError(f"append at {end}: the server returned no 'prompt_logprobs' of the {stride - 1} rows asked for: it needs the host mod prompt-logprobs")
      for k, (p, e) in enumerate(zip(range(end - stride + 1, end), got)):
        f.write(json.dumps({"pos": p, "ref": toks[p], "top": [[int(i), float(lp)] for i, lp in e["top"]], **({"ref_logprob": float(e["logprob"])} if "logprob" in e else {}), "prompt_n": n, "row": k, "ms": ms}) + "\n")
      f.write(json.dumps({"pos": end, "ref": toks[end], "top": top, "prompt_n": n, **({"row": stride - 1} if more else {}), "ms": ms}) + "\n")
      if not (j + 1) & j:   # progress at each power of two
        f.flush(); say(f"{j + 1}/{positions} positions, {rec['misses']} cache misses")
  return rec


def prompt_rows(tokens:Sequence[int], out:str | pathlib.Path, *, start:int, positions:int, n_probs:int, field:str = "prompt_logprobs",
                base_url:str = "http://127.0.0.1:8080", post:Callable[[str, bytes, float], dict[str, Any]] | None = None,
                timeout_s:float = 3600.0, say:Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
  """Every prompt row's next-token distribution (lossy-gate forced --shape prefill --rows all): the prompt
  tokens[:start + positions + 1] processed from its start in the server's prompt batches, with `field` = n_probs and
  `field`_from / _to the tokens start + 1 .. start + positions (the host mod prompt-logprobs: only the rows predicting
  them are read; the response lists those tokens in order as {id, logprob, top: [[id, logprob], ...]}). Writes them as
  teacher_forced's rows (pos, ref, top, prompt_n None, all_rows); refused by name when the server returns no such list."""
  toks = [int(t) for t in tokens]
  if start < 1 or start + positions >= len(toks):
    raise ValueError(f"every-row reads need start >= 1 and start + positions < {len(toks)} tokens")
  post, end = post or _send, start + positions + 1
  t0 = time.perf_counter()
  r = post(base_url.rstrip("/") + "/completion", json.dumps({"prompt": toks[:end], "n_predict": 1, "temperature": 0.0, "cache_prompt": False,
                                                             field: n_probs, f"{field}_from": start + 1, f"{field}_to": end}).encode(), timeout_s)
  got = r.get(field)
  if not isinstance(got, list) or len(got) != positions:
    raise ValueError(f"the server returned no '{field}' of {positions} entries (got {type(got).__name__}{f' of {len(got)}' if isinstance(got, list) else ''}): "
                     "it needs the host mod prompt-logprobs (arkey_ie_mods) and a request without backend sampling (-bs)")
  with open(out, "w") as f:
    for p, e in zip(range(start + 1, end), got):
      if e.get("id") != toks[p]:
        raise ValueError(f"'{field}' entry for token {p} names id {e.get('id')}, not the prompt's {toks[p]}: the range is not the one asked for")
      f.write(json.dumps({"pos": p, "ref": toks[p], "top": [[int(i), float(lp)] for i, lp in e["top"]], **({"ref_logprob": float(e["logprob"])} if "logprob" in e else {}), "prompt_n": None, "all_rows": True}) + "\n")
  say(f"{positions} prompt rows read in {time.perf_counter() - t0:.1f} s")
  return {"start": start, "stride": 1, "positions": positions, "n_probs": n_probs, "tokens": token_evidence(toks)["sha256"], "prefix_s": time.perf_counter() - t0,
          "prefix_prompt_n": (r.get("timings") or {}).get("prompt_n"), "misses": 0}


__all__ = ["measure_fixed_depth_output", "prompt_rows", "own_argv", "run_llama_server_control", "serve", "serve_argv", "teacher_forced", "token_evidence"]
