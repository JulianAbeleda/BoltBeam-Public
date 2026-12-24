"""Whole-step decode timing with llama-bench, on any GPU llama.cpp runs on (collector `llama-bench-decode`).

    pipeline MODEL --run RUN --target nvidia_sm120 --measure auto

It answers trace_request.json with a boltbeam.timing_trace.v1 holding one whole_step row per requested depth:
the median of three fresh llama-bench long/short pairs (`-p 0 -n N -d CTX`), estimating tokens 3..N after two setup tokens from elapsed differences. The Metal
collector (metal_native.py) takes the same rows from here.

It writes no probe evidence and no kernel rows. BoltBeam's building-block probe kernels are Metal (MSL) only, and
no fork path writes boltbeam.probe_evidence.v1, so on other GPUs the probe request stays open and says why.

llama-bench is the --llama-bench path given, else the selected build's (collectors/engine_builds.selected).

Batch. llama-bench decodes one stream. A batch of B streams is timed with llama-batched-bench from the same
llama.cpp build (the selected build's): `-npp C -ntg N -npl B`, each of B
streams with its own C-token prompt, then N decode steps of B tokens. Its t_tg over N is one step.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import shutil
import subprocess
import statistics
import tempfile
from typing import Any, Callable

from boltbeam.core.canonical import pretty_json
from boltbeam.target.targets import get_target
from boltbeam.vocab import SCHEMA_TIMING_TRACE
from boltbeam.artifacts.run_io import load_manifest, read_json
from boltbeam.artifacts import progress
from boltbeam.target.gpu import LIMITED, engine_args, run_gpu

COLLECTOR_ID = "llama-bench-decode"
PROVIDER_ID = "llama.cpp/llama-bench-decode"
PROVIDER = "llama.cpp"  # the provider adapter's name (collectors/providers.py)
UNFUSED_ATTENTION = "soft_max"  # without flash attention (a head size its kernels lack) attention is KQ, soft_max, KQV
TRACE = "llama_timing_trace.json"  # per-role time of llama.cpp's own kernels, from a vendor capture
RAW = "kernel_compare/llama_capture"
GEN_TOKENS, SETUP_TOKENS, BENCH_REPS = 33, 2, 3
ROLE_TOKENS = 64  # legacy default for batched role captures
ENV = "BOLTBEAM_LLAMA_BENCH"
DEFAULT = "llama-bench"
BATCHED_ENV = "BOLTBEAM_LLAMA_BATCHED_BENCH"
BATCHED = "llama-batched-bench"
KV_ELEMENT = (2, "llama-bench's default KV cache type, f16")
STATE_ELEMENT = ((4, 4), "llama.cpp keeps the conv and recurrent state in f32 (llama-model.cpp recurrent_type_r/s)")
PROBE_ABSENT = ("no building-block probe in this run: this provider's path does not run BoltBeam's probe kernels, "
                "and no fork path writes probe evidence")


class CannotMeasure(RuntimeError):
  """Measuring is not possible here. `reason` says why; `command` is what to run instead."""

  def __init__(self, reason:str, command:str) -> None:
    super().__init__(reason)
    self.reason, self.command = reason, command


def find(llama_bench:str = DEFAULT, env:dict[str, str] | None = None, *, build:str | None = None) -> str | None:
  """The llama-bench to run: the one beside `build` (a program of the build a run measured with, as a replay's server:
  its captures time that build), an explicit path, else the selected build's (engine_builds.selected: --build, the env
  vars, current, then PATH or the scan only when nothing names a build). None when that build has none: another
  build's is never used in its place."""
  from boltbeam.collectors import engine_builds
  if build and (beside := pathlib.Path(build).expanduser().resolve().parent / DEFAULT).is_file():
    return str(beside)
  if llama_bench != DEFAULT:
    return llama_bench if pathlib.Path(llama_bench).expanduser().is_file() else shutil.which(llama_bench)
  return engine_builds.program(PROVIDER, ENV, env=env)


def find_batched(env:dict[str, str] | None = None) -> str | None:
  """llama-batched-bench of the selected build (as find), or None."""
  from boltbeam.collectors import engine_builds
  return engine_builds.program(PROVIDER, BATCHED_ENV, env=env)


def launch_env(program:str) -> dict[str, str]:
  """The library path a program of the selected build starts with (its own folder first), refused when an engine
  variable or the inherited library path names another build (engine_builds.selected)."""
  from boltbeam.collectors import engine_builds
  if not pathlib.Path(program).expanduser().is_file():  # a bare name is no build's program: nothing to pin
    return {}
  return engine_builds.launch_env(engine_builds.selected(PROVIDER, given=program))


def batched_argv(binary:str, model:pathlib.Path | str, context:int, tokens:int, batches:list[int],
                 extra:list[str] | None = None) -> list[str]:
  """B streams, each with its own context-token prompt, then `tokens` decode steps; the KV cache holds them all."""
  n_kv = max(batches) * (context + tokens) + 16
  return [binary, "-m", str(pathlib.Path(model).absolute()), "-c", str(n_kv), "-npp", str(context),
          "-ntg", str(tokens), "-npl", ",".join(map(str, batches)), "-ngl", "99", "--output-format", "jsonl",
          *(extra or [])]


def batched_points(text:str, tokens:int) -> list[dict[str, Any]]:
  """llama-batched-bench's JSONL rows as points: step ms = t_tg / tg; tokens/s total = its speed_tg."""
  out = []
  for line in text.splitlines():
    line = line.strip()
    if not line.startswith("{"):
      continue
    try:
      r = json.loads(line)
    except json.JSONDecodeError:
      continue
    if "t_tg" not in r or not r.get("tg"):
      continue
    step_ms = float(r["t_tg"]) * 1000.0 / int(r["tg"])
    b = int(r["pl"])
    out.append({"context": int(r["pp"]), "batch": b, "step_ms": step_ms, "tok_s_stream": 1000.0 / step_ms,
                "tok_s_total": b * 1000.0 / step_ms, "tokens": int(r["tg"]), "source": "llama-batched-bench",
                "speed_tg": float(r.get("speed_tg") or 0.0)})
  return out


def bench_batched(binary:str, model:pathlib.Path, context:int, batches:list[int], layout_args:list[str] | None = None,
                  env:dict[str, str] | None = None, tokens:int = 32, cwd:pathlib.Path | None = None) -> list[dict[str, Any]]:
  cmd = batched_argv(binary, model, context, tokens, batches, layout_args)
  proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env={**os.environ, **launch_env(binary), **(env or {})}, cwd=cwd)
  if proc.returncode != 0:
    raise RuntimeError(f"llama-batched-bench exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
  got = batched_points(proc.stdout, tokens)
  if not got:
    raise RuntimeError(f"llama-batched-bench printed no JSONL rows: {proc.stdout.strip()[-300:]}")
  return got


def available(env:dict[str, str] | None = None) -> str | None:
  """Why llama.cpp cannot measure here, or None when it can."""
  from boltbeam.collectors import llama_server_decode as server
  from boltbeam.collectors import engine_builds
  try:
    sel = engine_builds.selected(PROVIDER, None, env)
    absent = find(DEFAULT, env) is None and server.find(None, env) is None
  except ValueError as exc:  # engine_builds.NotSelected: the selectors disagree, said
    return str(exc)
  if absent and not sel.get("root"):
    return f"llama-bench was not found in ${ENV} or on PATH"
  return f"{sel['name']} ({sel['bin']}) has neither llama-bench nor llama-server" if absent else None


def decode_argv(llama_bench:str, model:pathlib.Path | str, depth:int, tokens:int, extra:list[str] | None = None) -> list[str]:
  """One decode of `tokens` tokens after a `depth`-token context: no warmup, one repetition, so a capture of
  this command holds exactly that work. The model path is made absolute: a capture runs the program in its own
  capture folder (vendor_capture.capture)."""
  from boltbeam.collectors.capture_settings import all_layers
  return [llama_bench, "-m", str(pathlib.Path(model).absolute()), "-p", "0", "-n", str(tokens), "-d", str(depth), *all_layers(extra), "-r", "1",
          "--no-warmup", "-o", "json", *(extra or [])]


def role_time(run:pathlib.Path, *, target, model:str, model_id:str, context:int, tokens:int | None = None,
              llama_bench:str = DEFAULT, layout:str = "one", gpus:int = 1, batch:int = 1,
              flags:list[str] | None = None, raw:pathlib.Path | None = None, out:str = TRACE) -> dict[str, Any]:
  """llama.cpp's kernels per role, captured from outside by the GPU vendor's tool (collectors/vendor_capture.py)
  and attributed by bytes and count (collectors/attribution.py). Each fresh pair has captures at the same depth, one with
  `tokens` decode tokens and one with SETUP_TOKENS, are subtracted per kernel: the remaining
  steady tokens exclude context fill and initial graph construction; later graph rebuilds remain included. The host
  median selects one of three pairs and its exact GPU window. flags: llama-bench flags a caller matches to
  another configuration (a replay's cache types); raw and out: the capture folder and trace file, when a run holds
  more than one decode capture."""
  tokens = tokens if tokens is not None else (GEN_TOKENS if batch == 1 else ROLE_TOKENS)
  from boltbeam.collectors import attribution, vendor_capture
  from boltbeam.collectors.capture_settings import observed
  recorded = observed(run, context).get("timing_window") or {}
  short_tokens = recorded.get("short_tokens", SETUP_TOKENS) if batch == 1 else 1
  if batch == 1:
    window_scope = decode_window(context, tokens, short_tokens)
    if recorded and (recorded != window_scope or recorded.get("independent_pairs") != BENCH_REPS):
      raise ValueError("fresh native timing is required for symmetric decode pair sampling")
  if layout == "row":
    # not split by role, as vLLM's split by rows says it (pipeline._run_stages): the run stands whole and its report is
    # written; a plain refusal ended a measured 2 x RTX 3090 tensor split "failed" with no report (2026-11-09)
    raise attribution.NotSplitByRole("split by rows runs every weight kernel on every GPU at once; per-role "
                                     f"attribution across devices is not built, so this run has the whole step only ({LIMITED})",
                                     key="row_split")
  bench = find(llama_bench)
  if bench is None and llama_bench != DEFAULT or available() is not None:
    raise CannotMeasure(available() or f"llama-bench is missing: {llama_bench}", f"export {ENV}=/path/to/llama-bench")
  from boltbeam.collectors import llama_server_decode as server
  if bench is None or server.needs_server(run, bench):  # no bench in the build, or settings only its llama-server runs
    if batch != 1 or gpus > 1 or flags:
      raise CannotMeasure("the requested settings run only in llama-server, whose capture times one stream on one GPU",
                          "measure one stream on one GPU")
    return server.role_time(run, target=target, model=model, model_id=model_id, context=context, bench=bench)
  extra, env = engine_args(layout, PROVIDER, bench) if gpus > 1 else ([], {})
  env = {**launch_env(bench), **env}
  from boltbeam.collectors.capture_settings import llama_flags
  extra = [*extra, *llama_flags(run, context, capture=True, binary=bench), *(flags or [])]
  raw = raw or run / RAW
  if batch > 1:  # B streams: llama-batched-bench, the step time from its own t_tg
    batched = find_batched()
    if batched is None:
      raise CannotMeasure("llama-batched-bench was not found, so a batch cannot be timed",
                          f"export {BATCHED_ENV}=/path/to/llama-batched-bench")
    argv_for = lambda n: batched_argv(batched, model, context, n, [batch], extra)  # noqa: E731
  else:
    argv_for = lambda n: decode_argv(bench, model, context, n, extra)  # noqa: E731
  (run / out).unlink(missing_ok=True)
  captured, pairs = [], []
  for index in range(BENCH_REPS if batch == 1 else 1):
    folder = raw / f"pair-{index + 1}" if batch == 1 else raw
    long = vendor_capture.capture(target.backend, argv_for(tokens), folder / "long", env=env, device=run_gpu(run))
    short = vendor_capture.capture(target.backend, argv_for(short_tokens), folder / "short", env=env, device=run_gpu(run))
    window, overlap = attribution.shared_window(long, short)
    printed = vendor_capture.program_output(folder / "long")
    if batch == 1:
      pairs.append(decode_pair(bench_row(printed), bench_row(vendor_capture.program_output(folder / "short")), context, tokens, short_tokens))
    captured.append((window, overlap, len(long)))
  engine = None
  if batch > 1:
    pts = batched_points(printed, tokens)
    token_ms, selected = pts[-1]["step_ms"] if pts else None, 0
  else:
    selected = median_pair(pairs)
    pair = pairs[selected]
    token_ms = pair["step_ms"]
    engine = {**pair["engine"], "timing_window": window_scope}
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "pair_selection.json").write_text(pretty_json({"index_base": 0, "selected_pair_index": selected, "pairs": pairs}))
  attributed = lambda i, out, **kw: attribution.provider_trace(  # noqa: E731
    run, captured[i][0], provider=PROVIDER, method=vendor_capture.plan(target.backend)["method"], model_id=model_id, target=target,
    context=context, tokens=tokens - short_tokens, out=out, long_kernels=captured[i][2], overlap=captured[i][1], batch=batch,
    engine=engine, unfused_attention=UNFUSED_ATTENTION, **kw)
  replicas = attribution.fresh_replicas(attributed, [raw / f"pair-{i + 1}" for i in range(len(captured) if batch == 1 else 0)],
                                        [p["step_ms"] for p in pairs])
  return attributed(selected, out, token_ms=token_ms, replicas=replicas)


def bench_row(text:str) -> dict[str, Any]:
  """The engine's decode result, allowing diagnostic text before or after the JSON."""
  start = text.find("[")
  while start >= 0:
    try:
      rows = json.JSONDecoder().raw_decode(text[start:])[0]
      row = next((r for r in rows if isinstance(r, dict) and int(r.get("n_gen", 0)) > 0), None)
      if row:
        return row
    except (ValueError, TypeError):
      pass
    start = text.find("[", start + 1)
  raise ValueError("llama-bench printed no decode JSON row")


def decode_window(depth:int, tokens:int, short_tokens:int = SETUP_TOKENS, independent_pairs:int | None = BENCH_REPS) -> dict[str, Any]:
  """A differential wall estimate and the exact token range used for kernel attribution."""
  if type(tokens) is not int or type(short_tokens) is not int or short_tokens not in (1, SETUP_TOKENS) or tokens <= short_tokens or type(depth) is not int or depth < 0:
    raise ValueError("decode difference needs more tokens than setup at a nonnegative depth")
  window = {"method": "long_minus_short", "long_tokens": tokens, "short_tokens": short_tokens,
          "context_start": depth + short_tokens + 1, "context_end": depth + tokens,
          "repetitions": 1, "warmup": False, "process": "fresh_per_sample"}
  if short_tokens == SETUP_TOKENS:
    window.update(estimand="steady_decode_after_initial_setup", discarded_setup_tokens=SETUP_TOKENS)
    if independent_pairs is not None:
      if type(independent_pairs) is not int or independent_pairs != BENCH_REPS:
        raise ValueError("symmetric decode requires three independent pairs")
      window.update(independent_pairs=BENCH_REPS, selection="median_step_ms_then_index")
  return window


def decode_pair(long:dict, short:dict, depth:int, tokens:int, short_tokens:int = SETUP_TOKENS) -> dict[str, Any]:
  """Subtract synchronized engine elapsed samples, never rates or kernel busy time.
  The setup prefix is in a separate process; its full elapsed time is removed, retaining subtraction noise."""
  decode_window(depth, tokens, short_tokens)
  fields = ("build_commit", "build_number", "model_filename", "n_batch", "n_ubatch", "type_k", "type_v", "flash_attn")
  if any(long.get(k) != short.get(k) for k in fields):
    raise ValueError("decode long/short engine settings differ")
  times = []
  for row, count in ((long, tokens), (short, short_tokens)):
    if any(type(row.get(k)) is not int for k in ("n_gen", "n_depth", "n_prompt")) \
        or row.get("n_gen") != count or row.get("n_depth") != depth or row.get("n_prompt") != 0:
      raise ValueError("decode long/short token window differs from the requested work")
    samples = row.get("samples_ns")
    if not isinstance(samples, list) or len(samples) != 1 or type(samples[0]) not in (int, float) \
        or not math.isfinite(samples[0]) or samples[0] <= 0:
      raise ValueError("decode difference needs one positive elapsed sample per fresh process")
    times.append(samples[0])
  if times[0] <= times[1]:
    raise ValueError("decode long-minus-short elapsed time is not positive")
  return {"long_ns": times[0], "short_ns": times[1], "step_ms": (times[0] - times[1]) / (tokens - short_tokens) / 1e6,
          "engine": {k: long[k] for k in fields if k in long}}


def median_pair(pairs:list[dict]) -> int:
  if len(pairs) != BENCH_REPS or any(p["engine"] != pairs[0]["engine"] for p in pairs):
    raise ValueError("decode requires three pairs with identical engine settings")
  return sorted(range(BENCH_REPS), key=lambda i: (pairs[i]["step_ms"], i))[1]


def bench_tok_s(text:str) -> float | None:
  """The decode tokens per second llama-bench printed in its JSON (`avg_ts` of the n_gen row), or None."""
  try:
    return float(bench_row(text)["avg_ts"])
  except (ValueError, TypeError, KeyError):
    return None


def bench_decode(llama_bench:str, model:pathlib.Path, depth:int, layout_args:list[str] | None = None,
                 env:dict[str, str] | None = None, cwd:pathlib.Path | None = None) -> dict[str, Any]:
  """Independent fresh long/short pairs with the same lifecycle as the vendor capture.
  Each pair estimates steady tokens 3..N; the median pair supplies throughput. All raw commands, stdout and stderr
  survive even a refused pair in `cwd`."""
  raw = pathlib.Path(tempfile.mkdtemp(prefix=f"decode-{depth}-", dir=cwd))
  pairs = []
  for repeat in range(BENCH_REPS):
    rows = []
    for label, count in (("long", GEN_TOKENS), ("short", SETUP_TOKENS)):
      cmd = decode_argv(llama_bench, model, depth, count, layout_args)
      stem = raw / f"{repeat + 1}-{label}"
      stem.with_suffix(".command.json").write_text(pretty_json(cmd))
      proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env={**os.environ, **launch_env(llama_bench), **(env or {})}, cwd=cwd)
      stem.with_suffix(".stdout").write_text(proc.stdout)
      stem.with_suffix(".stderr").write_text(proc.stderr)
      if proc.returncode != 0:
        raise RuntimeError(f"llama-bench exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
      rows.append(bench_row(proc.stdout))
    pairs.append(decode_pair(*rows, depth, GEN_TOKENS))
  selected = median_pair(pairs)
  (raw / "pair_selection.json").write_text(pretty_json({"index_base": 0, "selected_pair_index": selected, "pairs": pairs}))
  row = rows[0]
  times = [p["step_ms"] for p in pairs]
  return {"tok_s": 1000.0 / times[selected], "stddev_tok_s": statistics.stdev([1000.0 / t for t in times]) if len(times) > 1 else 0.0,
          "command": decode_argv(llama_bench, model, depth, GEN_TOKENS, layout_args), "raw": str(raw), "samples": pairs, "selected_pair_index": selected,
          "build": row.get("build_commit"), "build_number": row.get("build_number"), "build_installed": _installed(llama_bench),
          **fork_fact(llama_bench, env), "backends": row.get("backends"), "gpu": row.get("gpu_info"),
          "decode_tokens": GEN_TOKENS - SETUP_TOKENS, "measurement_scope": "differential_decode_elapsed",
          "engine": {**pairs[0]["engine"], "timing_window": decode_window(depth, GEN_TOKENS)}}


def fork_of(llama_bench:str, env:dict[str, str] | None = None, home:pathlib.Path | None = None) -> dict[str, str] | None:
  """{engine_family, fork, label} when this llama-bench is the build of a llama.cpp fork the families table finds here
  (engine_families.find: its env var, then its paths); None for upstream. The commit is the build's own. A program in the
  same folder counts as the same build (llama-server sits beside llama-bench), as engine_families.build_of reads it."""
  from boltbeam.collectors import engine_families
  here = pathlib.Path(llama_bench).expanduser().resolve()
  for fam in engine_families.families():
    for f in fam["forks"] if fam["family"] == PROVIDER else ():
      where = None if f.get("provider") else engine_families.find(f, {**os.environ, **(env or {})}, home)
      if where and pathlib.Path(where).expanduser().resolve().parent == here.parent:
        return {"engine_family": fam["family"], "fork": f["fork"], "label": f["label"]}
  return None


def fork_fact(llama_bench:str, env:dict[str, str] | None = None) -> dict[str, Any]:
  """The engine fact every llama-bench row carries for a fork build ({"fork": ...}); {} for upstream."""
  return {"fork": got} if (got := fork_of(llama_bench, env)) else {}


def _installed(llama_bench:str) -> str | None:
  """The day the llama-bench binary was put on this machine (its file's date): when this build arrived here."""
  import datetime
  try:
    return datetime.date.fromtimestamp(pathlib.Path(llama_bench).resolve().stat().st_mtime).isoformat()
  except OSError:
    return None


def _here() -> str | None:
  from boltbeam.target.hardware import this_machine_target
  return this_machine_target()


def model_file(model:str | pathlib.Path) -> pathlib.Path:
  """The GGUF file llama-bench and the building-block probe read, or CannotMeasure saying why not: a model folder
  (safetensors, for another engine) is not one, and is said so, not called gone."""
  path = pathlib.Path(model).expanduser()
  if path.is_dir():
    raise CannotMeasure(f"{path} is a model folder; this step reads one GGUF file", "measure with the model's GGUF file")
  if not path.is_file():
    raise CannotMeasure(f"the model file is gone: {path}", "measure again with the model file in place")
  return path


def preflight(target_id:str, model:str | pathlib.Path, *, run:str | pathlib.Path = "RUN", llama_bench:str = DEFAULT,
              here:Callable[[], str | None] | None = None, env:dict[str, str] | None = None) -> dict[str, Any]:
  """What the measurement will use, or CannotMeasure with the reason and the command to run instead."""
  target = get_target(target_id)
  mine = (here or _here)()
  if mine != target_id:
    raise CannotMeasure(f"this machine is {mine or 'no registered GPU'}, not {target_id}",
                        f"on the machine with {target_id}: pipeline MODEL --run {run} --target {target_id} --measure auto")
  path = model_file(model)
  bench = find(llama_bench, env)
  if bench is None and (llama_bench != DEFAULT or available(env) is not None):  # a build with a server only measures through it
    raise CannotMeasure(f"{available(env) or 'llama-bench was not found: ' + llama_bench}, so there is no whole-step decode time",
                        f"export {ENV}=/path/to/llama.cpp/build/bin/llama-bench, then measure again")
  return {"target": target, "model": path, "llama_bench": bench}


# what bench_decode measured about the engine build, carried onto every whole-step row (providers.pin_check reads it)
BUILD_FIELDS = ("build", "build_number", "build_installed", "fork")


def build_facts(b:dict[str, Any]) -> dict[str, Any]:
  return {k: b[k] for k in BUILD_FIELDS if b.get(k) is not None}


def build_timing_trace(manifest:dict[str, Any], bench:dict[int, dict[str, Any]], peak_gbs:float | None) -> dict[str, Any]:
  """The trace from the measured decodes. Pure: the tests feed it numbers."""
  rows = [{"scope": "whole_step", "context": ctx, "wall_us": 1e6 / b["tok_s"], "tok_s": b["tok_s"],
           "stddev_tok_s": b["stddev_tok_s"], "source": "llama-bench", "engine": b.get("engine", {}), "decode_tokens": b.get("decode_tokens"),
           **({"measurement_scope": b["measurement_scope"]} if b.get("measurement_scope") else {}),
           **build_facts(b)}
          for ctx, b in sorted(bench.items())]
  trace = {
    "schema": SCHEMA_TIMING_TRACE, "model_id": manifest["model_id"], "target_id": manifest["target_id"],
    "workload": manifest["workload"], "provider_id": PROVIDER_ID, "collector_id": COLLECTOR_ID,
    "timing_source": "llama-bench whole step", "contexts": sorted(bench), "rows": rows,
    "measured": ["whole_step.tok_s (llama-bench long-minus-short elapsed estimate at each depth)"],
    "absent": ["kernel rows: llama.cpp's per-kernel time needs the vendor profiler (collect-hw-trace)",
               "candidate rows: " + PROBE_ABSENT],
    "notes": ["The median of three fresh long/short pairs estimates tokens 3..N after two setup tokens at each requested depth; the separate setup-prefix process retains subtraction noise. Initial graph setup is excluded; later graph rebuilds remain included."],
  }
  if peak_gbs:
    trace["peak_gbs"] = peak_gbs
  return trace


def batch_points(bench:dict[int, dict[str, Any]], model:pathlib.Path, batches, *, say:Callable[[str], None] = lambda _: None,
                 layout_args:list[str] | None = None, env:dict[str, str] | None = None,
                 cwd:pathlib.Path | None = None) -> list[dict[str, Any]]:
  """Every timed point: batch 1 from the llama-bench decodes, then each batch > 1 per depth from
  llama-batched-bench. Reports progress as the second half of the stage (the first half is the decodes)."""
  points = [{"context": ctx, "batch": 1, "step_ms": 1000.0 / b["tok_s"], "tok_s_stream": b["tok_s"],
             "tok_s_total": b["tok_s"], "tokens": b.get("decode_tokens", GEN_TOKENS), "source": "llama-bench"} for ctx, b in sorted(bench.items())]
  wide = sorted({int(b) for b in batches if int(b) > 1})
  if not wide:
    return points
  batched = find_batched()
  if batched is None:
    raise CannotMeasure("llama-batched-bench was not found, so a batch cannot be timed",
                        f"export {BATCHED_ENV}=/path/to/llama-batched-bench")
  for i, ctx in enumerate(sorted(bench)):
    say(f"decode at depth {ctx}, batches {wide}: llama-batched-bench")
    points += bench_batched(batched, model, ctx, wide, layout_args, env, cwd=cwd)
    progress.report(len(bench) + i + 1, 2 * len(bench))
  return points


def measure(run:pathlib.Path, *, timing_out:pathlib.Path | None = None, llama_bench:str = DEFAULT,
            say:Callable[[str], None] = lambda _: None,
            layout:str = "one", gpus:int = 1, batches:list[int] | tuple[int, ...] = (1,)) -> pathlib.Path:
  manifest = load_manifest(run)
  facts = preflight(manifest.get("target_id"), manifest.get("model_path") or "", run=run, llama_bench=llama_bench)
  layout_args, layout_env = engine_args(layout, PROVIDER, find(llama_bench)) if gpus > 1 else ([], {})
  request = read_json(run / "trace_request.json")
  if request.get("workload") != "decode":
    raise CannotMeasure("llama-bench-decode times decode only; this run is prefill", "plan the run with workload decode")
  from boltbeam.collectors import llama_server_decode as server
  if facts["llama_bench"] is None or server.needs_server(run, facts["llama_bench"]):  # no bench in the build, or its server's settings
    if gpus > 1 or any(int(b) > 1 for b in batches):
      raise CannotMeasure("the requested settings run only in llama-server, which BoltBeam times for one stream on one GPU",
                          "measure batch 1 on one GPU")
    return server.measure(run, bench=facts["llama_bench"], model=facts["model"], target=facts["target"], timing_out=timing_out, say=say)
  bench = {}
  from boltbeam.collectors.capture_settings import contexts as requested_contexts, llama_flags
  contexts = requested_contexts(run)
  parts = len(contexts) * (2 if any(int(b) > 1 for b in batches) else 1)
  progress.report(0, parts)
  for ctx in contexts:
    say(f"decode at depth {ctx}: llama-bench")
    bench[int(ctx)] = bench_decode(facts["llama_bench"], facts["model"], int(ctx), [*layout_args, *llama_flags(run, int(ctx), binary=facts["llama_bench"])], layout_env, cwd=run)
    progress.report(len(bench), parts)
  from boltbeam.collectors import engine_args
  engine_args.record(run, decode_argv(facts["llama_bench"], facts["model"], max(contexts), GEN_TOKENS, [*layout_args, *llama_flags(run, max(contexts), binary=facts["llama_bench"])])[1:],
                     engine=PROVIDER, env=layout_env)  # what llama-bench was told: -ngl 99 and no offload flag is all on the GPU, said
  from boltbeam.roofline.limit import run_bandwidth
  trace = build_timing_trace(manifest, bench, run_bandwidth(run, facts["target"])[0])
  trace["aux_sources"] = {"llama_bench": {str(k): v for k, v in bench.items()}}
  trace["provider"] = PROVIDER
  trace["batches"] = batch_points(bench, facts["model"], batches, say=say, layout_args=[*layout_args, *llama_flags(run, max(contexts), binary=facts["llama_bench"])], env=layout_env, cwd=run)
  out = timing_out or run / "timing_trace.json"
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(pretty_json(trace))
  return out
