"""The runtimes BoltBeam measures a model in, and the one check before any measurement: is the GPU free.

A provider (an engine on screen) is a runtime that decodes the model. Each adapter knows only how to find its
runtime, which weight files it reads, how to run N decode tokens at a context and batch, and how its per-role time
is taken. Everything after that is shared: the vendor capture (vendor_capture.py), the attribution by bytes and
count (attribution.py), and the floor rule (arkey_role_time.loss).

    provider      weights       whole step (step 4)                    per role (step 5)
    llama.cpp     GGUF          llama-bench decode; batch > 1 with     the vendor's capture of llama-bench
                                llama-batched-bench; llama-server      (of llama-server for those settings,
                                for settings llama-bench lacks         llama_server_decode.py)
    arkey         GGUF          the fork's decode, no profiling        the vendor's capture where it sees tinygrad
                                                                       (Metal), else tinygrad's own profile events
    vllm          safetensors   offline LLM API, N minus 1 tokens      nsys of the same driver, CUDA graphs on
    ollama        GGUF          its API's eval_count / eval_duration   nsys of `ollama serve` and its runner
    tensorrt-llm  safetensors   its LLM API, N minus 1 tokens          nsys of the same driver

ENGINES is the one table of them. A run is labelled with its engine and its weight format (weight_format).
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import time
from boltbeam import formats
from boltbeam.collectors.capture_scope import for_decode
from typing import Any, Callable

from boltbeam.collectors import (engine_families, llama_bench_decode, ollama_decode, arkey_role_time, trtllm_decode, vendor_capture,
                                 vllm_decode, work_evidence)
from boltbeam.roofline import limit
from boltbeam.target import vendors
from boltbeam.artifacts.run_io import MEASURE_STATUS, load_manifest, optional, read_json, write_json, write_manifest

# name -> adapter module; the order is the order Setup lists them
ENGINES = {m.PROVIDER: m for m in (llama_bench_decode, arkey_role_time, vllm_decode, ollama_decode, trtllm_decode)}
NAMES = tuple(ENGINES)
DEFAULT = llama_bench_decode.PROVIDER  # a run measured before providers existed was measured with llama-bench
# the per-role trace each provider writes into the run folder
TRACES = {name: m.TRACE for name, m in ENGINES.items()}
# the engines that run as their own program through a driver (engine_common.py)
DRIVEN = (vllm_decode.PROVIDER, ollama_decode.PROVIDER, trtllm_decode.PROVIDER)
# the run's step-4 collector per provider and backend; "*" is any backend
COLLECTORS = {(llama_bench_decode.PROVIDER, "Metal"): "metal-native", (llama_bench_decode.PROVIDER, "*"): "llama-bench-decode",
              (arkey_role_time.PROVIDER, "*"): "tinygrad-decode",
              **{(name, "*"): f"{name}-decode" for name in DRIVEN}}
ARKEY_TOKENS = 16
FORMATS = {llama_bench_decode.PROVIDER: ("gguf",), arkey_role_time.PROVIDER: ("gguf",),
           **{name: ENGINES[name].FORMATS for name in DRIVEN}}


def collector(provider:str, backend:str) -> str:
  return COLLECTORS.get((provider, backend)) or COLLECTORS[(provider, "*")]


def check(provider:str) -> str:
  if (provider := engine_families.provider_name(provider)) not in NAMES:
    raise ValueError(f"unknown provider {provider!r}; one of {', '.join(NAMES)}")
  return provider


def kv_element(provider:str, run:pathlib.Path | None = None) -> tuple[float, str]:
  """KV cache bytes per element in this engine as it runs by default, and where that fact comes from (each
  adapter's KV_ELEMENT)."""
  if run is not None:
    for name in (TRACES.get(provider), 'timing_trace.json'):
      if not name or not (run / name).is_file():
        continue
      for row in json.loads((run / name).read_text()).get('rows', []):
        engine = row.get('engine') or {}
        dtype = engine.get('kv_cache_dtype') or engine.get('type_k')
        if dtype:
          from boltbeam.roofline.prefill_work import elem_bytes
          normalized = formats.canonical(dtype) or dtype.upper()
          return elem_bytes(normalized), f'{name}: resolved engine KV cache dtype {dtype}'
  m = ENGINES.get(provider)
  return getattr(m, "KV_ELEMENT", None) or (2, "f16 assumed")


def state_element(provider:str, run:pathlib.Path | None = None, profile:dict[str, Any] | None = None) -> tuple[tuple[float, float] | None, str]:
  """A recurrent state's bytes per element in this engine, (conv, state), and where that comes from: the adapter's
  STATE_ELEMENT, or its state_element(run, profile) when the engine takes it from the model; (None, why) otherwise."""
  m = ENGINES.get(provider)
  if hasattr(m, "state_element"):
    return m.state_element(run, profile)
  return getattr(m, "STATE_ELEMENT", None) or (None, f"{provider}'s recurrent state dtype is not known to BoltBeam")


def weight_format(profile:dict[str, Any]) -> str:
  """The weights as a label: the file family and the quant types by share of the weight bytes, largest first:
  "GGUF Q4_K+Q6_K", "GGUF F16", "safetensors BF16"."""
  family = str((profile.get("metadata") or {}).get("format_family") or "unknown")
  share: dict[str, float] = {}
  for r in profile.get("roles") or []:
    q = str(r.get("quant") or "?")
    share[q] = share.get(q, 0.0) + float(r.get("rows") or 0) * float(r.get("cols") or 0) * float(r.get("count") or 1)
  quants = [q for q, _ in sorted(share.items(), key=lambda kv: -kv[1])]
  return f"{'GGUF' if family == 'gguf' else family} {'+'.join(quants[:2]) if quants else '?'}"


def model_format(model:str | pathlib.Path) -> str | None:
  """The model's file family (profile/loaders.detect_model_format), or None when it is not one BoltBeam reads."""
  from boltbeam.profile.loaders import detect_model_format
  try:
    return detect_model_format(model)
  except (ValueError, OSError):
    return None


def reads(provider:str, model:str | pathlib.Path) -> str | None:
  """Why this engine cannot read this model file, or None when it can. A path that is not there is left to the
  engine's own preflight, which says the file is gone."""
  fmt = model_format(model)
  want = FORMATS.get(provider, ())
  if fmt in want or (fmt is None and not pathlib.Path(model).expanduser().exists()):
    return None
  return (f"{provider} reads {' or '.join(f.upper() if f == 'gguf' else f for f in want)} weights; "
          f"{pathlib.Path(model).name} is {fmt or 'not a model BoltBeam reads'}")


# The Setup choice of how roles are timed. Python decides which can run here and the default.
MEASUREMENTS = ("in_model", "generic")
MEASUREMENT_LABEL = {"in_model": "in-model", "generic": "generic (kernel timer)"}
MEASUREMENT_ABOUT = {
  # {capture}: the backend's outside capture (target/vendors.py)
  "in_model": "the real token, split by role when the engine labels its kernels (arkey, {capture}); llama.cpp on a Mac: whole step only",
  "generic": "each kernel alone, cold, any engine, any chip; compares kernels, the token split is an estimate"}
GENERIC_NEEDS = "generic needs the engine's kernel source"


def measurement_options(provider:str, backend:str) -> dict[str, Any]:
  """The two ways to time roles for this engine on this chip, whether each can run here (reason when not), and
  the default: in-model when it can run, else generic. fallback says why in-model was not the default."""
  from boltbeam.collectors import engine_kernels
  p = vendor_capture.plan(backend)
  row = vendors.BY_BACKEND.get(backend)
  about = {**MEASUREMENT_ABOUT, "in_model": MEASUREMENT_ABOUT["in_model"].format(
    capture=row.capture.tool_word if row else "a vendor capture")}
  if provider == arkey_role_time.PROVIDER:  # arkey's own events are in-model; it ships no kernel source
    in_model, generic = None, f"{GENERIC_NEEDS}: arkey generates its kernels at run time"
  else:
    in_model = None if p["tool"] else (row.capture.in_model_needs if row else f"in-model needs a capture tool: {p['reason']}")
    why = _isolated(provider, backend)
    generic = None if why is None else f"{GENERIC_NEEDS}: {why}"
  reasons = {"in_model": in_model, "generic": generic}
  default = "in_model" if in_model is None else "generic" if generic is None else None
  return {"default": default, "fallback": in_model if default != "in_model" else None,
          "options": [{"id": m, "label": MEASUREMENT_LABEL[m], "about": about[m], "available": reasons[m] is None,
                       "reason": reasons[m]} for m in MEASUREMENTS]}


def resolve_measurement(provider:str, backend:str, choice:str = "auto") -> dict[str, Any]:
  """The measurement a run uses: the choice ("in_model", "generic"; "auto" is the default), with the fallback
  reason when auto fell back to generic, and the reason when the choice cannot run here."""
  opts = measurement_options(provider, backend)
  chosen = opts["default"] if choice in (None, "auto") else choice.replace("-", "_")
  row = next((o for o in opts["options"] if o["id"] == chosen), None)
  return {"choice": choice or "auto", "chosen": chosen, "label": MEASUREMENT_LABEL.get(chosen or "", None),
          "fallback": opts["fallback"] if choice in (None, "auto") else None,
          "reason": None if row and row["available"] else (row or {}).get("reason") or "no way to time roles here"}


def capture_method(provider:str, backend:str, measurement:str = "auto") -> dict[str, Any]:
  """How step 5 times roles for this provider here: {"method", "reason", "cross_check"}. method None: whole step
  only, and reason says why. On Metal with no vendor tool (a Mac without Xcode), the engine's own kernels are
  timed alone by BoltBeam (collectors/engine_kernels.py); with the tool, that isolated timing is the cross_check
  shown beside the in-model capture."""
  from boltbeam.collectors import engine_kernels
  p = vendor_capture.plan(backend)
  if measurement not in (None, "auto"):  # the Setup choice: that kind only, or no per-role time with its reason
    got = resolve_measurement(provider, backend, measurement)
    if got["reason"]:
      return {"method": None, "reason": got["reason"], "cross_check": None}
    if got["chosen"] == "generic":
      return {"method": engine_kernels.METHOD, "reason": None, "cross_check": None}
    return capture_method(provider, backend)
  if provider == arkey_role_time.PROVIDER:
    if backend in arkey_role_time.CAPTURED_BACKENDS and p["tool"]:
      return {"method": p["method"], "reason": None, "cross_check": None}
    return {"method": arkey_role_time.OWN_TIMING, "reason": arkey_role_time.own_timing_reason(backend), "cross_check": None}
  isolated = _isolated(provider, backend)
  if p["tool"] is None:
    if isolated is None:
      return {"method": engine_kernels.METHOD, "reason": None, "cross_check": None}
    return {"method": None, "reason": f"{isolated}; and {p['reason']}", "cross_check": None}
  return {"method": p["method"], "reason": None, "cross_check": engine_kernels.METHOD if isolated is None else None}


def _isolated(provider:str, backend:str) -> str | None:
  """Why the engine's kernels cannot be timed alone here (engine_kernels.available): llama.cpp's on the selected build;
  a refused selection (engine_builds.NotSelected) is the reason, said, not raised."""
  try:
    bench = llama_bench_decode.find(llama_bench_decode.DEFAULT) if provider == llama_bench_decode.PROVIDER else None
  except ValueError as exc:
    return str(exc)
  from boltbeam.collectors import engine_kernels
  return engine_kernels.available(provider, backend, bench)


def _why(name:str, target, tinygrad_root:pathlib.Path | None, *, cached:bool = False) -> str | None:
  if name == llama_bench_decode.PROVIDER:
    return llama_bench_decode.available()
  if name == arkey_role_time.PROVIDER:
    return arkey_role_time.available(target, tinygrad_root)
  if cached and name == trtllm_decode.PROVIDER:
    return trtllm_decode.available(target, cached=True)
  return ENGINES[name].available(target)


def state(name:str, target, why:str | None) -> str:
  """One word a screen shows for an engine here: available, not_compatible (it never runs on this GPU type) or
  not_here (it could, but it is not installed or not set up). The sentence stays in `reason`."""
  if why is None:
    return "available"
  if name == arkey_role_time.PROVIDER:
    return "not_here" if arkey_role_time.device_for(target) else "not_compatible"
  backends = getattr(ENGINES[name], "BACKENDS", None)
  return "not_compatible" if backends is not None and target.backend not in backends else "not_here"


def available(target, *, tinygrad_root:pathlib.Path | None = None, cached:bool = False) -> list[dict[str, Any]]:
  """Every provider, whether it can measure this target on this machine, the weights it reads, and how step 5
  would time its roles."""
  out = []
  for name in NAMES:
    why = _why(name, target, tinygrad_root, cached=cached)
    out.append({"provider": name, "available": why is None, "state": state(name, target, why), "reason": why, "formats": list(FORMATS[name]),
                "capture": capture_method(name, target.backend),
                "measurement": measurement_options(name, target.backend),
                "batch_over_one": name != arkey_role_time.PROVIDER})  # arkey's decode runs one stream
  return out


# --- is the GPU free ---------------------------------------------------------------------------------------

SAMPLES = 3  # Apple GPU utilization reads; the lowest at or above the policy gpu_busy_pct means another program


def _run(argv:list[str]) -> str:
  proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
  if proc.returncode != 0:
    raise RuntimeError(f"{argv[0]} exited {proc.returncode}")
  return proc.stdout


def own_pids(ps:str, me:int) -> set[int]:
  """me and every process below it, from `ps -axo pid=,ppid=`: our own measurement processes."""
  kids:dict[int, list[int]] = {}
  for line in ps.strip().splitlines():
    parts = line.split()
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
      kids.setdefault(int(parts[1]), []).append(int(parts[0]))
  out, todo = set(), [me]
  while todo:
    pid = todo.pop()
    if pid not in out:
      out.add(pid)
      todo.extend(kids.get(pid, []))
  return out


def nvidia_holders(text:str, uuids:set[str] | None = None, own:set[int] = frozenset()) -> list[dict[str, Any]]:
  """The driver's list of compute processes, from `nvidia-smi --query-compute-apps=pid,process_name,used_memory,
  gpu_uuid --format=csv,noheader,nounits`: {pid, name, memory_mib}. With uuids, only those GPUs. own is skipped."""
  out = []
  for line in text.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    if uuids is not None and len(parts) >= 4 and parts[3] not in uuids:
      continue
    if len(parts) >= 3 and parts[0].isdigit() and int(parts[0]) not in own:
      mem = parts[2]
      out.append({"pid": int(parts[0]), "name": pathlib.Path(parts[1]).name,
                  "memory_mib": int(mem) if mem.isdigit() else None})
  return out


def amd_holders(text:str, own:set[int] = frozenset()) -> list[dict[str, Any]]:
  """The driver's list of processes with the GPU open, from `rocm-smi --showpids --json`. It gives no memory."""
  try:
    data = json.loads(text)
  except json.JSONDecodeError:
    return []
  out = []
  for key, val in (data.get("system") or {}).items():
    if key.startswith("PID") and key[3:].isdigit() and isinstance(val, str) and int(key[3:]) not in own:
      out.append({"pid": int(key[3:]), "name": val.split(",")[0].strip(), "memory_mib": None})
  return out


def holder_sentence(h:dict[str, Any]) -> str:
  mem = f"holds {h['memory_mib']} MiB" if h.get("memory_mib") is not None else "has the GPU open"
  return f"{h['name']} (pid {h['pid']}) {mem}"


def apple_busy(ioreg:str) -> int | None:
  """GPU utilization percent from `ioreg -r -d 1 -c IOAccelerator`, or None when it is not reported."""
  m = re.search(r'"Device Utilization %"=(\d+)', ioreg)
  return int(m.group(1)) if m else None


def gpu_free(backend:str, *, run=_run, uuids:set[str] | None = None, me:int | None = None) -> dict[str, Any]:
  """{"free": bool, "reason": sentence, "holders": [{pid, name, memory_mib}]}. A GPU another program holds gives
  slower numbers that look real. The driver says who holds the device; this process and its children do not
  count. uuids: only the GPUs the layout uses (every GPU when None). Apple's driver names no holders: utilization
  is the only check there."""
  try:
    if backend in ("CUDA", "AMD"):
      own = own_pids(run(["ps", "-axo", "pid=,ppid="]), os.getpid() if me is None else me)
      if backend == "CUDA":
        holders = nvidia_holders(run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
                                      "--format=csv,noheader,nounits"]), uuids, own)
      else:
        holders = amd_holders(run(["rocm-smi", "--showpids", "--json"]), own)
    elif backend == "Metal" and sys.platform == "darwin":
      reads = []
      for i in range(SAMPLES):
        if i:
          time.sleep(0.5)
        reads.append(apple_busy(run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"])))
      pct = min((r for r in reads if r is not None), default=None)
      from boltbeam.core.policy import value
      if pct is None or pct < value("gpu_busy_pct"):
        return {"free": True, "holders": [],
                "reason": f"the GPU is {pct if pct is not None else 'not reported as'}% busy"}
      return {"free": False, "holders": [], "reason": f"the GPU is {pct}% busy; the driver does not say which "
                                                      "program holds it, so quit the program using it"}
    else:
      return {"free": True, "holders": [], "reason": f"no GPU check for {backend} on {sys.platform}"}
  except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
    return {"free": False, "holders": [], "reason": f"the GPU could not be read: {exc}"}
  if holders:
    return {"free": False, "holders": holders,
            "reason": "the GPU is in use: " + "; ".join(holder_sentence(h) for h in holders)}
  return {"free": True, "holders": [], "reason": "no other program holds the GPU"}


def gpu_free_here(*, probes:list[dict[str, Any]] | None = None, free=None) -> dict[str, Any]:
  """gpu_free over every vendor with a GPU on this machine (hardware.detected_vendors): the first held one, else free.
  For a check with no run target (a host probe, a writer before its run exists): any GPU in use counts. free: this
  module's gpu_free, looked up at the call (a test that replaces it replaces it here too)."""
  from boltbeam.target import hardware, vendors
  free = free or gpu_free
  for name in hardware.detected_vendors(probes):
    if vendors.VENDORS[name].profile is not None and not (got := free(vendors.VENDORS[name].backend))["free"]:
      return got
  return {"free": True, "holders": [], "reason": "no other program holds a GPU here"}


# --- step 4: whole step in arkey -----------------------------------------------------------------------------

def measure_arkey(run:pathlib.Path, *, root:pathlib.Path | None = None) -> pathlib.Path:
  """trace_request.json answered with arkey decodes: one whole_step row per requested context."""
  from boltbeam.core.canonical import pretty_json
  from boltbeam.search import tinygrad_fork
  from boltbeam.target.targets import get_target
  from boltbeam.vocab import SCHEMA_TIMING_TRACE
  root = pathlib.Path(root) if root else tinygrad_fork.default_fork_root()
  manifest = load_manifest(run)
  target = get_target(manifest.get("target_id"))
  if why := arkey_role_time.available(target, root):
    raise RuntimeError(why)
  request = read_json(run / "trace_request.json")
  rows = []
  from boltbeam.collectors.capture_settings import contexts, require_supported
  require_supported(run)
  for ctx in contexts(run):
    got = arkey_role_time.whole_step(root=root, python=tinygrad_fork.fork_python(root), model=str(manifest["model_path"]),
                                        target=target, context=int(ctx), tokens=ARKEY_TOKENS)
    rows.append({"scope": "whole_step", "context": int(ctx), "wall_us": 1e6 / got["tok_s"], "tok_s": got["tok_s"],
                 "decode_tokens": got["tokens"], "source": f"arkey decode on {got['device']}, JIT with {got['jit']}, no profiling",
                 # the engine's own account of its graph state: a reader shows it, never infers it (TH: hidden failure)
                 "jit": got["jit"], "graph_error": got.get("graph_error"), "engine": got.get("engine", {})})
  peak_gbs, peak_source = limit.run_bandwidth(run, target)
  trace = {"schema": SCHEMA_TIMING_TRACE, "model_id": manifest["model_id"], "target_id": manifest["target_id"],
           "workload": manifest["workload"], "provider_id": arkey_role_time.PROVIDER, "collector_id": "tinygrad-decode",
           "timing_source": "arkey whole step", "contexts": [r["context"] for r in rows], "rows": rows,
           "measured": ["whole_step.tok_s (arkey decode, wall clock over the decode tokens)"],
           "absent": ["kernel rows: per role is step 5"], "peak_source": peak_source}
  if peak_gbs:
    trace["peak_gbs"] = peak_gbs
  out = run / "timing_trace.json"
  out.write_text(pretty_json(trace))
  return out


# --- step 4: whole step in an engine that runs as its own program (vLLM, Ollama, TensorRT-LLM) -------------

ENGINE_TOKENS = 64


def engine_trace(manifest:dict[str, Any], *, provider:str, provider_id:str, collector_id:str,
                 points:list[dict[str, Any]], weights:str, peak_gbs:float | None) -> dict[str, Any]:
  """A boltbeam.timing_trace.v1 from measured points. The batch-1 points are the whole_step rows every reader
  takes; every point, batch 1 included, is kept under "batches" with tokens/s per stream and in total."""
  from boltbeam.vocab import SCHEMA_TIMING_TRACE
  ones = sorted((p for p in points if p["batch"] == 1), key=lambda p: p["context"])
  rows = [{"scope": "whole_step", "context": p["context"], "wall_us": p["step_ms"] * 1000.0, "tok_s": p["tok_s_stream"],
           "decode_tokens": p.get("tokens"), "batch": 1, "source": p.get("source"), "engine": p.get("engine", {}),
           **{k:p[k] for k in ('step_samples_ms','repeat_band_ms') if p.get(k) is not None}} for p in ones]
  trace = {"schema": SCHEMA_TIMING_TRACE, "model_id": manifest["model_id"], "target_id": manifest["target_id"],
           "workload": manifest["workload"], "provider": provider, "provider_id": provider_id,
           "collector_id": collector_id, "weight_format": weights, "timing_source": f"{provider} whole step",
           "contexts": [r["context"] for r in rows], "rows": rows,
           "batches": sorted(points, key=lambda p: (p["context"], p["batch"])),
           "measured": [f"whole_step.tok_s ({provider} decode at each context, batch 1)",
                        "batches: one decode step of B streams, tokens/s per stream and in total"],
           "absent": ["kernel rows: per role is step 5"]}
  if peak_gbs:
    trace["peak_gbs"] = peak_gbs
  return trace


def measure_engine(run:pathlib.Path, provider:str, *, batches:list[int] | tuple[int, ...] = (1,),
                   tokens:int = ENGINE_TOKENS) -> pathlib.Path:
  """trace_request.json answered by a driven engine: one point per requested context and batch."""
  from boltbeam.core.canonical import pretty_json
  from boltbeam.target.targets import get_target
  m = ENGINES[check(provider)]
  manifest = load_manifest(run)
  target = get_target(manifest.get("target_id"))
  model = str(manifest["model_path"])
  if why := m.available(target) or reads(provider, model):
    raise RuntimeError(why)
  request = read_json(run / "trace_request.json")
  from boltbeam.collectors.capture_settings import VLLM_SETTINGS, contexts as requested_contexts, require_supported
  require_supported(run, VLLM_SETTINGS if provider == "vllm" else ())
  contexts = requested_contexts(run)
  options = {}
  if provider == "vllm":
    from boltbeam.collectors.capture_settings import vllm_flags
    options["settings"] = vllm_flags(run, contexts[0])
    options["graphs"] = vendors.for_backend(target.backend).term("graphs")
  if provider == trtllm_decode.PROVIDER:
    options.update(run=run, target=target)  # an unreadable config is adapted in the run; a refusal names the GPU's memory
  points = m.whole_step(model, contexts, sorted({1, *batches}), tokens=tokens,
                        log=run / "kernel_compare" / f"{provider}_whole_step.log", **options)
  profile = read_json(run / "model_profile.json") if (run / "model_profile.json").exists() else {}
  trace = engine_trace(manifest, provider=provider, provider_id=m.PROVIDER_ID, collector_id=collector(provider, target.backend),
                       points=points, weights=weight_format(profile), peak_gbs=limit.run_bandwidth(run, target)[0])
  out = run / "timing_trace.json"
  out.write_text(pretty_json(trace))
  return out


# --- step 5: per role, any provider ----------------------------------------------------------------------------

def _layout(run:pathlib.Path) -> tuple[str, int]:
  status = run / "measure_status.json"
  m = json.loads(status.read_text()) if status.exists() else {}
  return m.get("layout") or "one", int(m.get("gpus") or 1)


CROSS_CHECK = "isolated_timing_trace.json"  # the engine's kernels timed alone, beside an in-model capture


def _captured(run:pathlib.Path, provider:str, *, target, root, model:str, model_id:str, context:int, batch:int,
              tokens:int) -> dict[str, Any]:
  """The per-role trace from a vendor capture of the engine's own run (or arkey's)."""
  from boltbeam.search import tinygrad_fork
  if provider in DRIVEN:
    if why := ENGINES[provider].available(target) or reads(provider, model):
      raise RuntimeError(why)
    return ENGINES[provider].role_time(run, target=target, model=model, model_id=model_id, context=context, batch=batch, tokens=tokens)
  if provider == arkey_role_time.PROVIDER:
    root = pathlib.Path(root) if root else tinygrad_fork.default_fork_root()
    if why := arkey_role_time.available(target, root):
      raise RuntimeError(why)
    return arkey_role_time.role_time_captured(run, root=root, python=tinygrad_fork.fork_python(root), model=model,
                                                 model_id=model_id, target=target, context=context, tokens=tokens)
  layout, gpus = _layout(run)
  return llama_bench_decode.role_time(run, target=target, model=model, model_id=model_id, layout=layout, gpus=gpus,
                                      context=context, batch=batch, tokens=tokens)


def run_provider(run:pathlib.Path) -> str:
  """Resolve the measured engine, including imported whole-step traces.

  Only legacy runs without either declaration default to llama-bench. Conflicting
  declarations are evidence of a mixed run, not a reason to pick one silently.
  """
  status = optional(run, MEASURE_STATUS).get("provider")
  trace = optional(run, "timing_trace.json").get("provider")
  if status and trace and engine_families.provider_name(status) != engine_families.provider_name(trace):  # an old record's name too
    raise ValueError(f"measurement provider {status!r} differs from timing trace {trace!r}")
  return check(trace or status or DEFAULT)


def _fell_back(run:pathlib.Path, why:str) -> None:
  """measure_status.json says the roles were timed generically after the in-model capture could not split them."""
  from boltbeam.collectors import engine_kernels
  status = run / MEASURE_STATUS
  m = json.loads(status.read_text()) if status.exists() else {}
  cap = m.setdefault("capture", {})
  cap.update(method=engine_kernels.METHOD, reason=None, cross_check=None,
             measurement={**(cap.get("measurement") or {}), "chosen": "generic", "label": MEASUREMENT_LABEL["generic"],
                          "fallback": why, "reason": None})
  write_json(status, m)


def role_time(run:pathlib.Path, provider:str, *, root:pathlib.Path | None = None, batch:int = 1,
              context:int | None = None, say:Callable[[str], None] = lambda _: None,
              step:Callable[[int, int], None] | None = None, measurement:str = "auto") -> dict[str, Any]:
  """Per-role time for one provider, refused under the same floor rule for every provider. batch > 1 captures
  one decode step of that many streams (driven engines and llama.cpp's batched bench). say and step report
  progress for the stages that have parts (the isolated kernel timer, one role at a time)."""
  from boltbeam.search import role_numbers
  from boltbeam.target.targets import get_target
  check(provider)
  from boltbeam.collectors.capture_settings import VLLM_SETTINGS, selected_context, require_supported, decode_tokens
  context = selected_context(run, context)
  tokens = decode_tokens(run, context)
  if provider != llama_bench_decode.PROVIDER:
    require_supported(run, VLLM_SETTINGS if provider == "vllm" else ())
  manifest = load_manifest(run)
  target = get_target(manifest.get("target_id"))
  gpu = gpu_free(target.backend)
  if not gpu["free"]:
    raise RuntimeError(f"not measured: {gpu['reason']}")
  how = capture_method(provider, target.backend, measurement)
  if provider == arkey_role_time.PROVIDER and how["method"] == arkey_role_time.OWN_TIMING:
    return role_numbers.time_roles(run, root=root)
  if how["method"] is None:
    raise RuntimeError(f"{provider} per role is not possible here: {how['reason']}")
  model, model_id = str(manifest.get("model_path")), str(manifest.get("model_id"))
  from boltbeam.collectors import attribution, engine_kernels
  if how["method"] == engine_kernels.METHOD:  # no vendor tool here: the engine's own kernels, timed alone
    trace = engine_kernels.collect(run, provider, say=say, step=step)
  else:
    try:
      trace = _captured(run, provider, target=target, root=root, model=model, model_id=model_id, context=context,
                        batch=batch, tokens=tokens)
    except attribution.UnnamedCapture as exc:
      # the capture holds the token but names no kernel: the engine's kernels timed alone split it instead, when this
      # engine ships them here; the run then says it fell back, and why, from what the capture saw
      if _isolated(provider, target.backend) is not None:
        raise
      trace = engine_kernels.collect(run, provider, say=say, step=step)
      if exc.token:  # the capture's whole token still stands: the tie-out qualifies it against the untraced step
        trace["captured_token"] = exc.token
        (run / TRACES[provider]).write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n")
      _fell_back(run, str(exc))
      how = {**how, "cross_check": None}
  if how.get("cross_check") == engine_kernels.METHOD:  # the in-model capture stands; the isolated numbers sit beside it
    try:
      engine_kernels.collect(run, provider, say=say, step=step, out=CROSS_CHECK)
    except Exception as exc:  # the cross-check is extra evidence: its failure is recorded, never the run's
      (run / CROSS_CHECK).write_text(json.dumps({"capture": {"method": engine_kernels.METHOD, "reason": f"failed: {exc}"}, "rows": []}))
  if trace.get('schema')=='boltbeam.decode_capture.v1':
    # This ledger already carries per-operation work and verified provenance.
    # The legacy weight-only loss calculator cannot represent recurrent stages.
    for capture in trace['contexts'].values():
      work_evidence.verify(run,capture)
    return trace
  ceil = limit.measured_vs_ceiling(manifest, optional(run, "model_profile.json"))
  table = arkey_role_time.loss(ceil.get("_roles") or [], trace, ceil.get("floor_ms"), for_decode(run, trace))
  if table and table["status"] != "measured":
    raise RuntimeError(table["reason"])
  return trace


# --- engine pins: the version each engine is measured at (data/engine_pins.json, the one table) -------------------

PINS = pathlib.Path(__file__).resolve().parent.parent / "data" / "engine_pins.json"


def engine_pin(provider:str) -> dict[str, Any] | None:
  """The pinned version of an engine: llama.cpp's build tag and sha, vLLM's version; None when it has no pin."""
  import json
  return (json.loads(PINS.read_text()).get("engines") or {}).get(provider)


def pin_label(pin:dict[str, Any] | None) -> str:
  if not pin:
    return "no pin"
  return (f"{pin['tag']} ({pin['sha'][:9]})" if pin.get("tag") else
          f"commit {pin['sha']}" if pin.get("sha") else f"version {pin.get('version')}")


def run_build(run:pathlib.Path) -> str | None:
  """The engine build a run measured: llama.cpp's build_commit or vLLM's version, from its untraced rows."""
  import json
  p = run / "timing_trace.json"
  for r in (json.loads(p.read_text()).get("rows") or []) if p.exists() else []:
    e = r.get("engine") or {}
    got = r.get("build") or e.get("build") or e.get("vllm") or r.get("vllm")
    if got:
      return str(got)
  return _replay_build(run).get("build")


def _replay_build(run:pathlib.Path) -> dict[str, Any]:
  """Read engine identity from retained replay evidence, including older traces."""
  import json
  from boltbeam.collectors.replay import build_metadata, SERVER_LOG
  p = run / "timing_trace.json"
  trace = json.loads(p.read_text()) if p.exists() else {}
  server = next((r for r in trace.get("rows") or [] if r.get("scope") == "server"), {})
  log = run / SERVER_LOG
  return build_metadata(trace.get("provider"), server.get("version"), log.read_text(errors="replace") if log.exists() else "")


def _trace_field(run:pathlib.Path, key:str) -> Any:
  import json
  p = run / "timing_trace.json"
  for r in (json.loads(p.read_text()).get("rows") or []) if p.exists() else []:
    got = r[key] if r.get(key) is not None else (r.get("engine") or {}).get(key)  # prefill and session rows keep it in engine
    if got is not None:
      return got
  return None


def run_build_number(run:pathlib.Path) -> int | None:
  """llama.cpp's build number (11429) a run measured, from its untraced rows; None for older runs and other engines."""
  got = _trace_field(run, "build_number")
  if got is None:
    got = _replay_build(run).get("build_number")
  return int(got) if got is not None else None


def run_build_installed(run:pathlib.Path) -> str | None:
  """The day the measured llama-bench arrived on the machine (its file's date); None for older runs."""
  return _trace_field(run, "build_installed")


def run_fork(run:pathlib.Path) -> dict[str, Any] | None:
  """The fork a run's engine build was ({family, fork}, llama_bench_decode.fork_of); None for upstream and older runs."""
  return _trace_field(run, "fork")


def _pin_number(pin:dict[str, Any] | None) -> int | None:
  tag = str((pin or {}).get("tag") or "")
  return int(tag[1:]) if tag[:1] == "b" and tag[1:].isdigit() else None


def _pin_date(pin:dict[str, Any] | None) -> str | None:
  """When the pin was set: the earliest history entry with its tag (or version)."""
  same = [h.get("date") for h in (pin or {}).get("history") or []
          if h.get("date") and (h.get("tag"), h.get("version")) == (pin.get("tag"), pin.get("version") if not pin.get("tag") else None)]
  return min(same) if same else None


def pin_check(provider:str, build:str | None, number:int | None = None, installed:str | None = None,
              fork:dict[str, Any] | None = None) -> dict[str, Any]:
  """A build beside its engine's pin. A llama.cpp build_commit matches when the pinned sha starts with it; a vLLM
  version when equal. The words state both as facts, the build that ran (with its build number and the day it was
  installed, when known) and the pin with the day it was set, so a reader sees the two versions side by side."""
  pin = engine_pin(provider)
  if build is None or build == "unknown":
    return {"pin": pin, "build": None, "matches": None, "words": f"{provider}: the run recorded no engine build"}
  if fork:  # a fork's build numbers count its own commits and upstream's pin is not its line: no pin beside it
    return {"pin": None, "build": build, "build_number": number, "installed": installed, "builds_from_pin": None,
            "matches": None, **fork, "commit": build,
            "words": f"{fork['label']} ({fork['engine_family']} fork) commit {build}, not upstream {provider} · no pin"}
  ok = None if not pin or pin.get("version") == "unknown" else (str(pin.get("sha", "")).startswith(build) if pin.get("sha") else str(pin.get("version")) == build)
  pinned = _pin_number(pin)
  gap = number - pinned if number is not None and pinned is not None else None
  ran = f"{provider} build {number} ({build})" if number is not None else f"{provider} build {build}"
  ran += f", installed {installed}" if installed else ""
  set_on = f", set {d}" if (d := _pin_date(pin)) else ""
  words = (f"{ran} · no pin" if ok is None else f"{ran} · the pin {pin_label(pin)}{set_on}" if ok
           else f"{ran} · pin {pin_label(pin)}{set_on}")
  return {"pin": pin, "build": build, "build_number": number, "installed": installed, "builds_from_pin": gap,
          "matches": ok, "words": words}


def record_build(run:pathlib.Path, provider:str) -> dict[str, Any]:
  """The run's engine build and its pin check, written into the run's manifest (engine)."""
  from boltbeam.collectors import engine_builds
  got = {"provider": provider, **pin_check(provider, run_build(run), run_build_number(run), run_build_installed(run), run_fork(run))}
  got["latest"] = None if got.get("fork") else engine_builds.currency(provider, engine_builds.run_version(provider, run))  # newest upstream then?
  manifest = load_manifest(run)
  manifest["engine"] = got
  write_manifest(run, manifest)
  return got


UPSTREAM_TIMEOUT_S = 3.0


def upstream(url:str, *, timeout:float = UPSTREAM_TIMEOUT_S) -> Any:
  """One upstream read: JSON when the answer is JSON, else its text. Raises one of UPSTREAM_ERRORS; a caller says
  "could not check", never "up to date" (collectors/engine_builds.py, latest_llama)."""
  import urllib.request
  with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "boltbeam"}), timeout=timeout) as response:
    text = response.read().decode("utf-8", "replace")
  return json.loads(text) if text.lstrip()[:1] in "[{" else text


def upstream_errors() -> tuple[type[BaseException], ...]:
  import http.client
  return (OSError, ValueError, KeyError, TypeError, http.client.HTTPException)  # a cut-off read is IncompleteRead


def latest_llama(build:str | None, read:Callable[[str], Any] = upstream, fork:dict[str, Any] | None = None) -> dict[str, Any]:
  """Snapshot upstream at report creation; a mismatch suggests a rerun, never changes the pin."""
  import datetime
  out = {"build": build, "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "source": "https://api.github.com/repos/ggml-org/llama.cpp/commits/master"}
  if not build or not re.fullmatch(r"[0-9a-f]{7,40}", build):
    return out | {"words": "llama.cpp latest-version check unavailable: the run has no comparable commit."}
  if fork:  # upstream master is not the fork's line: no check, no reminder
    return out | {**fork, "source": None, "words": f"No latest-version check: the run used {fork['label']}, a "
                  f"{fork['engine_family']} fork, at commit {build}, not upstream llama.cpp."}
  try:
    sha = read(out["source"])["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
      raise ValueError("invalid upstream commit")
    matches = sha.startswith(build)
    words = (f"llama.cpp {build} matches upstream master" if matches else
             f"llama.cpp reminder: this run used {build}; latest upstream master is {sha[:9]}. "
             "Keep the pinned result for reproducibility; rerun with the latest version before drawing conclusions about bugs or performance")
    return out | {"latest": sha, "matches": matches, "words": f"{words} (checked {out['checked_at']})."}
  except upstream_errors() as exc:
    return out | {"words": f"Could not verify the latest llama.cpp version (checked {out['checked_at']}).", "error": str(exc)}
