"""Recommended setup: the engine settings for this model on these GPUs, derived from the checkpoint, the profile and
this machine's measured facts, before any run (docs/recommended-setup.md).

One row per layout the engine can run (one GPU, one replica per GPU, split by rows, split by layer). Every figure
is {value, formula, inputs, kind}: kind is "derived" (arithmetic on the inputs), "measured" (a number read from an
engine start or run on this machine) or "upper bound" (derived without the engine's measured overhead). Nothing
here runs the engine: `overhead_from_log` reads one start's own lines (the Check) and `facts_with_overhead` caches
the result in the machine facts, where the next call finds it.

  weights per GPU   checkpoint tensor bytes (safetensors headers: dtype and shape, not names), less the vision tower
                    when the engine drops it; a row split halves all but the one-dimensional tensors (norms)
  max context       (usable - weights - engine overhead - state x seqs) / KV bytes per token, capped at the model's
                    own context; usable = utilization x the smallest used GPU's memory
  max sequences     the largest B with weights + overhead + B x (state + KV at the stated context) in usable
  batch-1 limit     (weight bytes per token + KV at the stated context) / measured read bandwidth (layout.limit)
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import pathlib
import re
import shlex
import statistics
import signal
import struct
import subprocess
import tempfile
import time
import urllib.request
from typing import Any, NamedTuple

from boltbeam import formats
from boltbeam.collectors import engine_common as ec, mtp as mtp_core
from boltbeam.core import draft_count as dc
from boltbeam.core.refused import Refused
from boltbeam.profile import loaders
from boltbeam.roofline import prefill_work as pw
from boltbeam.target import gpu as tgpu, vendors
from boltbeam.workflow import chips, layout as lay, offload as off
from boltbeam.core.refused import owner_present   # the host table (offload --table-source) is owner tooling: read where present

TIE = 0.05  # limits within this share of the best are one prediction (docs/multi-gpu-recommendation-checks.md)
UTILIZATION = 0.90  # vLLM --gpu-memory-utilization, Arkey's value
CONTEXT = 4096  # the context the sequence count and the speed are stated at
# flags the user's engine host owns: a copied setup must not set them (arkey_v3 internal/runtime/vllm.go)
RESERVED = ("--model", "--host", "--port", "--served-model-name", "--max-model-len", "-m")


def measured_figure(name:str, profile:dict[str, Any] | None = None, **key) -> tuple[float, str] | None:
  """A figure measured for this engine, chip (and layout) on a model of this shape (data/machine_figures.json, by
  workflow/figures): (value, its evidence), or None when no row has this key: another shape or chip is unmeasured."""
  from boltbeam.workflow import figures
  shape = {"hidden": (profile or {}).get("hidden_size"), "layers": (profile or {}).get("layer_count"), "ffn": (profile or {}).get("ffn_size")} if profile is not None else {}
  r = figures.resolve(name, {**key, **shape})
  return (r["value"], r["row"]["evidence"]) if r["status"] == "measured" else None


# measured on a model of this shape (hidden, layers, ffn) on the 5090 with vLLM: the 27B AWQ
MEASURED = {("vllm", "nvidia_sm120", 5120, 64, 17408): {
  "throughput": (1863, "tok/s at batch 32 on one 5090, the 27B sweep, ~/vllm-bench/layout27b/sweep.json"),
  "mtp": ("1.6x at k=3 on text, accept length 2.75", "~/vllm-bench/layout27b/README.md")}}
MTP_NOTE = "1.6x at k=3 on text (accept length 2.75), measured on the 27B on the 5090 only"
# MTP, measured: mean accept length per draft count k on text (greedy), per model shape (hidden, layers, ffn)
MTP_ACCEPT = {(5120, 64, 17408): ({1: 1.86, 2: 2.47, 3: 2.88}, "the 27B AWQ, 4 text prompts x 256 tokens, greedy, vLLM 0.31, "
                                  "2 x R9700, 2026-10-27 (k=3 read 2.75 on the 5090)")}
# MTP measured, where the formula is not enough: tok/s per k, per (engine, chip, hidden, layers, ffn, layout, lm_head GB),
# short context; the head's size tells a 4-bit-head variant of the same model apart
MTP_MEASURED = {("vllm", "amd_radeon_ai_pro_r9700_32g", 5120, 64, 17408, "row", 2.5): (
  {1: 77.9, 2: 88.9, 3: 80.8}, "TP=2, TRITON_ATTN, GPU_MAX_HW_QUEUES=1, 4 text prompts x 256 tokens, 2026-10-27; k=3 runs 15% under the "
  "formula (~4 ms more per step, also with a split-KV verify: 86.0 against 92.3 at k=2)"),
  ("vllm", "amd_radeon_ai_pro_r9700_32g", 5120, 64, 17408, "row", 0.7): (
  {2: 115.5, 3: 105.5}, "the 4-bit-head variant, same run setup with a split-KV verify, 2026-10-27; k=3 17% under the formula")}
RUN_ENV = {"VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_HOME": "/usr/local/cuda"}  # collectors/vllm_decode.RUN_ENV, the 5090 box's CUDA
OVERHEAD = "engine_overhead"  # in the machine facts: {engine: {checkpoint path: {cache state: {bytes, source, ...}}}}


def fig(value:Any, formula:str, inputs:list[str], kind:str = "derived") -> dict[str, Any]:
  return {"value": value, "formula": formula, "inputs": inputs, "kind": kind}


# --- the checkpoint ----------------------------------------------------------------------------------------------

def tensor_bytes(source:str | pathlib.Path) -> dict[str, Any]:
  """The checkpoint's bytes by what they are, from the safetensors headers (data_offsets, shape): total, the
  vision tower's, the draft head's, and the one-dimensional tensors' (a row split keeps these whole on every GPU).
  A GGUF reads its tensor table (gguf_tensor_bytes); one it cannot read counts its file bytes."""
  path = pathlib.Path(source).expanduser()
  out = {"total": 0, "vision": 0, "mtp": 0, "mtp_layers": 0, "head": 0, "one_dim": 0, "host": 0, "files": 0, "source": "safetensors headers"}
  for f in (f for f in loaders._safetensors_files(path) if f.suffix == ".safetensors"):
    out["files"] += 1
    for name, t in loaders._read_safetensors_header(f).items():
      if name == "__metadata__":
        continue
      n = t["data_offsets"][1] - t["data_offsets"][0]
      out["total"] += n
      out["vision"] += n if any(k in name for k in loaders._NOT_IN_TEXT_PREFILL[1:]) else 0
      out["mtp"] += n if "mtp" in name else 0
      out["head"] += n if "lm_head" in name else 0
      out["one_dim"] += n if len(t.get("shape") or []) == 1 else 0
  out["mtp_layers"] = 1 if out["mtp"] else 0  # a safetensors draft head is one layer
  if not out["files"]:
    files = _gguf_files(path)
    split = len(files) > 1 or bool(re.search(r"-\d+-of-\d+\.gguf$", path.name))
    try:
      kv = None
      for f in files:
        kv = gguf_tensor_bytes(f, out, kv)
      out.update(files=len(files), source="GGUF tensor tables")
    except (ValueError, EOFError, OSError, struct.error) as exc:
      if split:  # a split model with a shard unread is a fit that silently misses that shard's bytes
        raise Refused(f"{path.name} is a split GGUF and a shard could not be read ({exc}); the fit needs every shard") from exc
      out = {**out, "total": 0}
    if not out["total"]:
      out.update(total=sum(f.stat().st_size for f in files), vision=0, mtp=0, mtp_layers=0, head=0, one_dim=0, host=0, files=len(files), source="file sizes")
  return out


SHARD = re.compile(r"(.+)-(\d+)-of-(\d+)\.gguf")
HOST_ONLY = ("token_embd", "per_layer_token_embd")  # tensor roles llama.cpp keeps in host RAM and reads one row of per token, in whichever shard they sit


def _gguf_files(path:pathlib.Path) -> list[pathlib.Path]:
  """The model's GGUF files, a split model's every shard (<stem>-00001-of-0000N.gguf ...) after its first. Refused: a shard
  that is missing, or a later shard named alone (the first holds the metadata the others lack)."""
  out: list[pathlib.Path] = []
  for f in [path] if path.is_file() else sorted(path.glob("*.gguf")):
    m = SHARD.fullmatch(f.name)
    if m and int(m.group(2)) > 1:
      if path.is_file():
        raise Refused(f"{f.name} is shard {int(m.group(2))} of a split GGUF; name its first shard, {m.group(1)}-{1:0{len(m.group(2))}d}-of-{m.group(3)}.gguf")
      continue  # reached through its first shard
    shards = [f.with_name(f"{m.group(1)}-{i:0{len(m.group(2))}d}-of-{m.group(3)}.gguf") for i in range(1, int(m.group(3)) + 1)] if m else [f]
    if gone := [s.name for s in shards if not s.is_file()]:
      raise Refused(f"{f.name} is split in {len(shards)} files and {', '.join(gone)} is missing; the fit needs every shard")
    out += shards
  return out


def gguf_tensor_bytes(f:pathlib.Path, out:dict[str, Any], first_kv:dict[str, Any] | None = None) -> dict[str, Any]:
  """Adds one GGUF's tensor bytes to out, each the gap to the next tensor's offset (the last runs to the file end), and
  returns its metadata. llama.cpp keeps the input embeddings (HOST_ONLY roles: token_embd, per_layer_token_embd) on the host
  and does not load the draft blocks (the last nextn_predict_layers): on the 27B Q4_K_M the GPU holds 14,674 MiB of the
  15,691 (682 embedding, 335 draft); a projector file (mmproj) is the vision tower. first_kv: a split model's first shard
  metadata, which the later shards (tensors only) lack."""
  from boltbeam.profile import gguf
  kv, ts, start = gguf.read_gguf_layout(f)
  meta = first_kv or kv
  arch = meta.get("general.architecture")
  draft = int(meta.get(f"{arch}.nextn_predict_layers") or 0)
  first_draft = int(meta.get(f"{arch}.block_count") or 0) - draft if draft else None
  vision = kv.get("general.type") == "mmproj"
  offs = sorted((o, name, dims) for name, dims, _, o in ts)
  for (o, name, dims), nxt in zip(offs, [o for o, *_ in offs[1:]] + [f.stat().st_size - start]):
    n = nxt - o
    out["total"] += n
    out["vision"] += n if vision else 0
    out["host"] += n if name.split(".")[0] in HOST_ONLY else 0
    out["head"] += n if name == "output.weight" else 0
    is_draft = first_draft is not None and name.startswith("blk.") and int(name.split(".")[1]) >= first_draft
    out["mtp"] += n if is_draft else 0
    out["one_dim"] += n if len(dims) == 1 else 0
  out["mtp_layers"] = draft
  return meta


def weights_resident(tb:dict[str, Any], *, text_only:bool, mtp:bool = False) -> int:
  """What the engine holds on the GPU: all tensors, less the vision tower when it is dropped, less the draft head
  unless it is used, less what it keeps on the host (a GGUF's input embedding, tensor_bytes)."""
  return tb["total"] - (tb["vision"] if text_only else 0) - (0 if mtp else tb["mtp"]) - tb.get("host", 0)


# --- the engine's overhead: measured, not derived ----------------------------------------------------------------

def parse_vllm(log:str) -> dict[str, Any]:
  """What one vLLM start says: 'Available KV cache memory: X GiB', 'GPU KV cache size: N tokens' and the served
  context (the auto-fit max_model_len, else 'Using max model len'), 'torch.compile took X s' (compile_s) and 'X GiB for
  peak activation' (activation_gib). The compile time says the cache state: a cold torch.compile cache makes vLLM
  profile a larger peak activation, so a first start serves less context than the starts after it."""
  kv = re.search(r"Available KV cache memory:\s*([\d.]+)\s*GiB", log)
  tokens = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", log)
  served = re.search(r"Auto-fit max_model_len: reduced from \d+ to (\d+)", log) or re.search(r"Using max model len (\d+)", log)
  if not (kv and tokens):
    raise ValueError("the engine log has no 'Available KV cache memory' and 'GPU KV cache size' lines")
  comp = re.search(r"torch\.compile took\s*([\d.]+)\s*s", log)
  act = re.search(r"([\d.]+)\s*GiB for peak activation", log)
  cut = measured_figure("cold_compile_s", engine="vllm", chip=chips.this_chip()) if comp else None  # no row for this chip: the cache state is not told apart
  return {"available_kv_bytes": float(kv.group(1)) * 2**30, "cache_tokens": int(tokens.group(1).replace(",", "")),
          "served_context": int(served.group(1)) if served else None,
          "compile_s": float(comp.group(1)) if comp else None, "activation_gib": float(act.group(1)) if act else None,
          "state": None if not (comp and cut) else ("cold" if float(comp.group(1)) >= cut[0] else "warm")}


def parse_llama(log:str) -> dict[str, Any]:
  """llama.cpp's server/cli log: 'llama_context: n_ctx = N' (the context it fitted) and 'llama_kv_cache: size = X MiB
  (N cells ...)' (the KV it allocated), printed only at -lv 4 (b11571: the default prints neither). The memory
  breakdown it prints on exit, after READY_MARK (start_engine's line where /health answered, never the server's own
  ready words, which change between builds) ('| - CUDA0 (...) | total = free + (self = model + context + compute) + unaccounted |', MiB),
  says what it left free and its context buffers (KV and recurrent state): llama.cpp holds only the context asked
  for, so the free memory is room the overhead must not absorb."""
  ctx = re.search(r"n_ctx\s*=\s*(\d+)", log)
  kv = re.search(r"KV (?:buffer|cache)[^\n]*?size\s*=\s*([\d.]+)\s*MiB(?:[^\n]*?\(\s*(\d+)\s*cells)?", log) or \
    re.search(r"llama_kv_cache[^\n]*?size\s*=\s*([\d.]+)\s*MiB(?:[^\n]*?\(\s*(\d+)\s*cells)?", log)
  if not (ctx and kv):
    raise ValueError("the engine log has no 'n_ctx' and KV cache 'size = ... MiB' lines")
  rows = re.findall(r"\|\s*-\s*(?!Host)[^|\n]+\|\s*\d+\s*=\s*(\d+)\s*\+\s*\(\s*\d+\s*=\s*\d+\s*\+\s*(\d+)\s*\+",
                    log[log.rfind(READY_MARK):] if READY_MARK in log else "")
  return {"available_kv_bytes": float(kv.group(1)) * 2**20, "cache_tokens": int(kv.group(2) or ctx.group(1)),
          "served_context": int(ctx.group(1)),
          **({"free_bytes": float(rows[-1][0]) * 2**20, "context_bytes": float(rows[-1][1]) * 2**20} if rows else {})}


def overhead_from_log(log:str, *, memory_bytes:float, utilization:float, weights:float, parse=parse_vllm,
                      scratch:float = 0.0) -> dict[str, Any]:
  """The engine's own figures (parse) and the overhead they imply: the memory the engine took besides the
  checkpoint's tensor bytes and the KV cache, usable (utilization x memory) - tensor bytes - the KV the engine
  holds. It absorbs repacked weights, activations and graphs, so it is a property of this engine on this machine
  and checkpoint, read, not derived. An engine that says what it left free (llama.cpp's exit breakdown) has that and
  its context buffers taken off instead, else the overhead would hold the free memory. scratch: the engine's
  per-token buffer besides the KV (Engine.scratch), taken off at the cells it holds, so the overhead is the fixed part."""
  got = parse(log)
  held = got["context_bytes"] + got["free_bytes"] if "free_bytes" in got else got["available_kv_bytes"]
  return {**got, "bytes": utilization * memory_bytes - weights - held - scratch * got["cache_tokens"], "utilization": utilization,
          "weights": weights}


def _by_path(entry:dict[str, Any] | None) -> dict[str, dict[str, Any]]:
  """An engine's cached overheads as {checkpoint path: {state: entry}}; a flat entry (an older cache) is one path, one state."""
  if not entry:
    return {}
  return {"*": {"any": entry}} if "bytes" in entry else dict(entry)


def facts_with_overhead(facts:dict[str, Any], engine:str, got:dict[str, Any], source:str, path:str | None = None) -> dict[str, Any]:
  """The machine facts with this engine's measured overhead cached (the Check's result), per checkpoint path and per
  cache state (cold or warm where the engine says; else 'any'): a start never overwrites another state's figure."""
  cur, key = _by_path((facts.get(OVERHEAD) or {}).get(engine)), str(path or "*")
  cur[key] = {**cur.get(key, {}), got.get("state") or "any": {**got, "source": source}}
  return {**facts, OVERHEAD: {**(facts.get(OVERHEAD) or {}), engine: cur}}


MTP_CACHE = "engine_mtp"  # in the machine facts: {engine: {checkpoint path: a collectors/mtp summary}}


def facts_with_mtp(facts:dict[str, Any], engine:str, path:str, record:dict[str, Any]) -> dict[str, Any]:
  """The machine facts with an in-repo MTP measurement (collectors/mtp, any engine) cached for this checkpoint, as
  facts_with_overhead caches a Check: the per-k summary and where it came from, not its rows. Depths are keyed by
  their context. One measured before on the same prompt set, tokens, engine build and GPU is merged per (context, k), the
  later measured_at kept, with which session each came from (from), so a narrower re-measure (--ks 5,6,7) keeps k=4; the
  same long-depth corpus and record schema too (one before collectors/mtp.SCHEMA is never merged, and mtp_of reads only its short depth).
  Both sessions ran k=0: their paired k=0 ratio is the drift between them, recorded (drift), and the merge is refused
  when it exceeds the smallest gain between neighbouring ks it would join across sessions. Each row's speedup stays
  against its own session's k=0."""
  adapter = mtp_core.engine(engine)
  setup = adapter.cache_setup(record) if hasattr(adapter, "cache_setup") else record.get("served_setup")
  setup = setup if setup and setup.get("files") else None  # partial flags/env are not a complete serving-file identity
  key = lambda e: (e["prompts"]["sha256"], e["tokens"], e.get(engine), e.get("gpu"), (e.get("long_text") or {}).get("sha256"), e.get("schema"), e.get("allocation"), e.get("served_setup"))  # noqa: E731
  at, ctx = record["measured_at"], lambda per_k: f"{next(iter(per_k.values()))['context']:.0f}"  # noqa: E731
  entry = {"prompts": record["prompts"], "tokens": record["tokens"], "gpu": ((facts.get("gpus") or [{}])[0]).get("name"), "long_text": record.get("long_text"), "schema": record.get("schema"), "size_check": record.get("size_check"),
           "engine": engine, engine: sorted({e.get(engine) for e in record.get("engines", []) if e.get(engine)}), "allocation": record.get("allocation"), "served_setup": setup, "depths": {}, "from": {}, "drift": {}}
  prior = mtp_of(facts, engine, path)
  if setup is not None and prior and key(prior) == key(entry) and prior.get("from"):
    entry.update(depths={c: dict(v) for c, v in prior["depths"].items()}, **{f: {c: dict(v) for c, v in prior[f].items()} for f in ("from", "drift")})
  for per_k in (v for v in record["depths"].values() if v):
    c = ctx(per_k)
    old, src = entry["depths"].setdefault(c, {}), entry["from"].setdefault(c, {})
    if "0" in old:
      entry["drift"][c] = _ratio(per_k["0"], old["0"]) - 1
    for k, v in per_k.items():
      if src.get(k, "") <= at:
        old[k], src[k] = v, at
    _merge_guard(c, old, src, entry["drift"].get(c))
  entry["measured_at"] = max((t for v in entry["from"].values() for t in v.values()), default=at)
  return {**facts, MTP_CACHE: {**(facts.get(MTP_CACHE) or {}), engine: {**((facts.get(MTP_CACHE) or {}).get(engine) or {}), str(path): entry}}}


def _ratio(new:dict[str, Any], old:dict[str, Any]) -> float:
  """The median per-prompt ratio of two summary rows on the same prompts."""
  return statistics.median(new["per_prompt"][p] / old["per_prompt"][p] for p in new["per_prompt"])


def _merge_guard(c:str, per_k:dict[str, Any], src:dict[str, str], drift:float | None) -> None:
  """Refuse a merge whose k=0 drift is larger than the smallest gain between neighbouring ks from different sessions."""
  ks = sorted(per_k, key=int)
  gains = [abs(_ratio(per_k[b], per_k[a]) - 1) for a, b in zip(ks, ks[1:]) if src[a] != src[b]]
  moved = abs(drift or 0)
  if gains and moved > min(gains):
    raise Refused(f"not merged with the earlier MTP measurement: k=0 moved {moved:.1%} between the two sessions at {c} "
                  f"tokens, more than the {min(gains):.1%} between draft counts it would compare across them; measure those ks together")


def mtp_of(facts:dict[str, Any] | None, engine:str, path:str | None) -> dict[str, Any] | None:
  """This checkpoint's cached MTP measurement, or None: another checkpoint's acceptance is not this one's. One cached
  before collectors/mtp.SCHEMA (v1: the long depth was the model's own looping continuation; v2: real text, its replies
  under a weaker guard) keeps only its short depth, the smallest context, and says so (retired)."""
  m = (((facts or {}).get(MTP_CACHE) or {}).get(engine) or {}).get(str(path)) if path else None
  if not m or m.get("schema") == mtp_core.SCHEMA or len(m["depths"]) < 2:
    return m
  short = min(m["depths"], key=float)
  return {**m, "depths": {short: m["depths"][short]}, "retired": _mtp_words()["retired"]}


def _mtp_engine(m:dict[str, Any]) -> str:
  """The engine and builds a cached measurement ran on, in words (vLLM 0.31.0); one cached before the engine was kept is vLLM's."""
  from boltbeam.collectors import engine_families
  e = m.get("engine", "vllm")
  return f"{next((f['label'] for f in engine_families.families() if f['family'] == e), e)} {', '.join(m.get(e) or []) or 'unknown'}"


def _mtp_words() -> dict[str, Any]:
  from boltbeam.report.plain import words
  return words()["mtp_pick"]


def mtp_limit(provider:str, row, py:str | None) -> tuple[int, str] | None:
  """The context past which this engine's MTP verify is not recommended on this vendor (vllm_mtp_context), or None."""
  lim = getattr(row, "vllm_mtp_context", None) if provider == "vllm" else None
  return lim if lim and not split_kv_verify(py) else None


def mtp_choice(m:dict[str, Any] | None, context:int | None, *, seqs:int = 1, limit:tuple[int, str] | None = None,
               figs:dict[int, dict[str, Any]] | None = None, base:float | None = None) -> dict[str, Any] | None:
  """The draft count for this context, the one rule (core/draft_count.choose) tune and the recommended setup read:
  from this checkpoint's measurement (m: every measured depth, k=0 measured, paired by prompt) or else from formula
  figures at one context against one-token decode (figs, base). A measured depth is the asked context's own when its
  decode ends at or before the context, by no more than the prompt set's room."""
  if m:
    room = m["prompts"].get("room", m["tokens"])
    ch = dc.choose(mtp_core.by_context(m["depths"]), context, lambda c, x: 0 <= x - c - m["tokens"] <= room, seqs=seqs, limit=limit and limit[0])
    return {**ch, "held": ch["held"] or "validation"} if ch else None
  depths = {float(context or CONTEXT): {0: (None, base), **{k: (f.get("per_prompt"), f["value"]) for k, f in (figs or {}).items()}}}
  ch = dc.choose(depths, context, lambda c, x: True, seqs=seqs, limit=limit and limit[0]) if base and figs else None
  return {**ch, "held": ch["held"] or "validation"} if ch else None


def mtp_tune(machine:dict[str, Any] | None, engine:str, model:str, context:int | None, backend:str | None, build:str | None, *,
             seqs:int) -> dict[str, Any]:
  """tune's draft count for this context by the recommended setup's own rule and gates (mtp_choice: batch 1, one GPU,
  this vendor's MTP context limit, a beat over k=0 by more than its own paired bounds), read from this checkpoint's
  measurement in the machine facts: {k (None when none is used), why (why not, in words), says (the pick in words),
  gains (mtp_gains, when one is used)}.
  seqs: the sequences the setup serves at once (tune.SERVED)."""
  from boltbeam.target import vendors
  m = mtp_of(machine, engine, model)
  try:
    lim = mtp_limit(engine, vendors.for_backend(backend), build)
  except vendors.NoVendorRow:
    lim = None
  ch = mtp_choice(m, context, seqs=seqs, limit=lim)
  if not ch:
    return {"k": None, "why": _mtp_words()["none"], "says": None}
  if ch["held"]:
    return {"k": None, "says": None, "why": mtp_held(ch, _measured_mtp(m, ch["at"])[ch["k"]]["value"], context, lim)}
  return {"k": ch["k"], "why": None, "says": mtp_says(m, ch, context), "gains": mtp_gains(m, ch["at"])}


def mtp_gains(m:dict[str, Any], at:float) -> dict[int, tuple[float, float]]:
  """Each measured k's median speed over k=0's: {k: (speedup, the context it was measured at)}, at the depth `at` (the
  pick's), or for a k not measured there at the measured depth nearest it."""
  depths, out = mtp_core.by_context(m["depths"]), {}
  for c in sorted(depths, key=lambda c: abs(c - at)):
    base = (depths[c].get(0) or (None, None))[1]
    out |= {k: (v[1] / base, c) for k, v in depths[c].items() if k > 0 and k not in out and base and v[1]}
  return out


def mtp_says(m:dict[str, Any], ch:dict[str, Any], context:int | None) -> str:
  """A measured pick in words: where, its speed and spread, the asked context when it was not measured, the best k per
  measured context, the rule, a larger k with a higher median it did not take, and whether a larger k could still win."""
  w, f = _mtp_words(), _measured_mtp(m, ch["at"])[ch["k"]]
  out = w["at"].format(k=ch["k"], tok_s=f["value"], n=len(f["per_prompt"]), lo=f["range"][0], hi=f["range"][1], speedup=f["speedup"],
                       ctx=f["context"], engine=_mtp_engine(m), date=m["measured_at"][:10])
  picks = ", ".join(f"k={k} at {c:,.0f}" for c, k in sorted(ch["picks"].items()))
  if ch["asked"] not in ("measured", None):
    out += w["asked"].format(asked=context, picks=picks)
  elif len(set(ch["picks"].values())) > 1:
    out += w["picks"].format(picks=picks)
  out += w["rule"] + (w["forgone"].format(**ch["forgone"]) if ch["forgone"] else "")
  return out + (w["open"].format(top=max(int(k) for k in _measured_mtp(m, ch["at"]))) if ch["open"] else "") + (m.get("retired") or "")


def mtp_held(ch:dict[str, Any], tok_s:float, context:int | None, limit:tuple[int, str] | None) -> str:
  """Why the picked draft count is not used, in words."""
  w = _mtp_words()["held"][ch["held"]]
  return w.format(ctx=ch["at"], k=ch["k"], tok_s=tok_s, context=context, limit=limit and limit[0], why=limit and limit[1])


def layout_key(path:str | None, layout:str, gpus:int) -> str:
  """The cache key of a start's overhead: the checkpoint path on one GPU; a split's carries the layout and GPU count,
  since its overhead is per GPU and smaller (activations split too: cold, 3.82 GiB on one R9700, 2.54 per GPU at TP=2)."""
  return str(path or "*") if layout == "one" else f"{path or '*'}#{layout}x{gpus}"


def cached(states:dict[str, dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
  """The guaranteed overhead (guaranteed) and the warm one when that is a second figure."""
  measured = guaranteed(states)[0]
  return measured, states.get("warm") if measured is not states.get("warm") else None


def overhead_of(facts:dict[str, Any] | None, engine:str, path:str | None = None) -> dict[str, dict[str, Any]]:
  """The cached overheads {state: entry} for this checkpoint path; with none for it, the other checkpoint with the
  most states (flagged other_checkpoint: overhead is mostly the engine's, but it is not this checkpoint's own)."""
  by = _by_path(((facts or {}).get(OVERHEAD) or {}).get(engine))
  if path is not None and by.get(str(path)):
    return by[str(path)]
  other = max(by.values(), key=len, default={})
  return {k: {**v, "other_checkpoint": True} for k, v in other.items()}


def guaranteed(states:dict[str, dict[str, Any]]) -> tuple[dict[str, Any] | None, str | None]:
  """The overhead the context is promised at: the cold-cache one (a first start), else the only state cached, and
  what to tell the user about the states that are missing."""
  if "cold" in states:
    return states["cold"], None if "warm" in states else "Contexts are for a first start (cold compile cache), the only one measured; later starts serve more."
  if "warm" in states:
    return states["warm"], "Contexts are for a warm compile cache, the only one measured: a first start serves less; run Check with the cache cleared for that figure."
  one = states.get("any")
  return one, "The overhead is another checkpoint's: run Check on this one." if one and one.get("other_checkpoint") else None


# --- one layout ----------------------------------------------------------------------------------------------------

def _split(layout:str, g:int, tb:dict[str, Any], resident:int) -> tuple[float, float, str]:
  """Weights per GPU, the share of KV and state each GPU keeps, and the formula."""
  if layout == "row":
    return (resident - tb["one_dim"]) / g + tb["one_dim"], 1.0 / g, "(weights - one-dimensional tensors) / GPUs + one-dimensional tensors; KV heads and state split"
  if layout == "layer":
    return resident / g, 1.0 / g, "weights / GPUs; each GPU holds its layers' KV and state"
  return float(resident), 1.0, "all weights, all KV"


def context_figures(profile:dict[str, Any], *, weights:float, share:float, usable:float, overhead:float | None,
                    seqs:int, kvs:dict[str, float], extra:dict[str, float] | None = None) -> dict[str, Any]:
  """Max context per KV dtype on one GPU of a layout. With no measured overhead the number is an upper bound."""
  cap = ((profile.get("metadata") or {}).get("context") or {}).get("length")
  state = (pw.recurrent_state_bytes(profile) or 0.0) * share
  out = {}
  for label, elem in kvs.items():
    per = pw.kv_bytes_per_token(profile, element_bytes=elem)
    room = usable - weights - (overhead or 0.0) - state * seqs
    if not per:  # no full-attention layers: the model's own maximum is the only limit
      out[label] = fig(cap, "the model's context length; it has no per-token KV", [f"context {cap}"], "derived")
      continue
    per = per * share + (extra or {}).get(label, 0.0)  # the engine's per-token scratch besides the KV (Engine.scratch)
    tokens = int(room // per) if room > 0 else 0
    capped = min(tokens, cap) if cap else tokens
    out[label] = fig(capped, "(usable - weights - overhead - state x seqs) / KV bytes per token, capped at the model's context",
                     [f"usable {usable / 2**30:.2f} GiB", f"weights {weights / 2**30:.2f} GiB",
                      f"overhead {overhead / 2**30:.2f} GiB (measured)" if overhead is not None else "overhead not measured here",
                      f"state {state / 2**20:.0f} MiB x {seqs} seqs", f"{per:,.0f} bytes {label} KV per token" +
                      (f" (with {extra[label]:,.0f} of the engine's scratch)" if (extra or {}).get(label) else ""),
                      f"model cap {cap}"], "derived" if overhead is not None else "upper bound")
    out[label]["uncapped"] = tokens
  return out


def max_seqs(profile:dict[str, Any], *, weights:float, share:float, usable:float, overhead:float | None,
             context:int, elem:int, extra:float = 0.0) -> dict[str, Any]:
  """The largest B where weights + overhead + B x (state + KV at the context) fits one GPU of the layout."""
  per = ((pw.kv_bytes_per_token(profile, element_bytes=elem) or 0.0) * share + extra) * context + (pw.recurrent_state_bytes(profile) or 0.0) * share
  room = usable - weights - (overhead or 0.0)
  return fig(int(room // per) if per and room > 0 else 0, "(usable - weights - overhead) / (state + KV at the context)",
             [f"context {context}", f"{per / 2**20:.1f} MiB per sequence"], "derived" if overhead is not None else "upper bound")


def llama_load(source:str | None) -> dict[str, Any] | None:
  """What llama.cpp's fit reads from the model file besides its profile: the header (indexer keys) and the expert shapes
  (tune_llama_cpp.expert_layers); None when the file cannot be read (the derived upper bound stands)."""
  from boltbeam.workflow import tune_llama_cpp as lc
  try:
    return {"header": lc.header_of(source), "ex": lc.expert_layers(source)} if source else None
  except Refused:
    return None


def llama_after_load(profile:dict[str, Any], load:dict[str, Any], *, kv:str, cells:int, weights:float, share:float, free:float,
                     seqs:int, target, chunk:int | None = None) -> float | None:
  """GPU memory free once llama-server has loaded the model with this command, on one GPU of a layout: the engine's
  after_load formula (data/engine_knobs.json) over tune_llama_cpp.load_facts, the one estimate tune's memory fit reads.
  free: the GPU's free memory before the start; weights: the weights it holds; share: its share of the KV and state."""
  from boltbeam.workflow import tune_llama_cpp as lc
  f = lc.load_facts(profile, load["header"], load["ex"], kv_type=kv, context=cells, chunk=chunk or off.knob_default("llama.cpp", "-ub"),
                    backend=vendors.for_backend(target.backend).ggml_backend, slots=seqs, chip=target.target_id)
  f[f"{lc.NS}.kv_cache_bytes"] *= share
  return lc.after_load({**f, "gpu_free_bytes": free, "gpu_free_min_bytes": free, "gpu_count": 1, f"{lc.NS}.on_card_bytes": weights})


def llama_fit(profile:dict[str, Any], load:dict[str, Any], *, weights:float, share:float, free:float, seqs:int, kvs:dict[str, float],
              target, margin:float, chunk:int | None = None) -> dict[str, Any] | None:
  """The most cells llama-server holds per KV type with the after-load estimate still at least the margin (affine in the
  cells, so solved from two points), capped at the model's context; None when the estimate is unknown."""
  cap = ((profile.get("metadata") or {}).get("context") or {}).get("length")
  out = {}
  for label in kvs:
    at = lambda c: llama_after_load(profile, load, kv=label, cells=c, weights=weights, share=share, free=free, seqs=seqs, target=target, chunk=chunk)  # noqa: E731
    a0, a1 = at(0), at(1 << 16)
    if a0 is None or a1 is None:
      return None
    per = (a0 - a1) / (1 << 16)
    tokens = int((a0 - margin) // per) if per > 0 and a0 > margin else (0 if a0 <= margin else cap or 0)
    capped = llama_cells(min(tokens, cap) if cap else tokens)
    out[label] = fig(capped, "the most cells (a multiple of 256) at which llama.cpp's after-load estimate leaves the margin free, capped at the model's context",
                     [f"free {free / 2**30:.2f} GiB before the start", f"weights {weights / 2**30:.2f} GiB", f"{per:,.0f} bytes per {label} cell (KV, indexer keys, dequant copy, masks)",
                      f"{(free - weights - a0) / 2**30:.2f} GiB fixed (state, compute buffer, llama-server's runtime)", f"{margin / 2**30:.2f} GiB margin", f"model cap {cap}"])
    out[label]["uncapped"] = tokens
  return out


def llama_placement(profile:dict[str, Any], load:dict[str, Any], *, kv:str, cells:int, weights:float, free:float, seqs:int,
                    target, margin:float) -> int | None:
  """--n-cpu-moe N: the fewest model layers whose experts go to host RAM (layers 0..N-1, as llama.cpp's own -fit fills
  from the front) for the after-load estimate at these cells to keep the margin; None when even every expert in RAM does not."""
  from boltbeam.workflow import tune_llama_cpp as lc
  ids, per = load["ex"].get("ids") or [], load["ex"].get("per_layer") or []
  moved = 0.0
  for i, b in [(None, 0)] + list(zip(ids, per)):
    moved += b
    got = llama_after_load(profile, load, kv=kv, cells=cells, weights=weights - moved, share=1.0, free=free, seqs=seqs, target=target)
    if got is not None and got >= margin:
      return 0 if i is None else lc.cpu_moe_layers(ids, ids.index(i) + 1)
  return None


def llama_chunk(profile:dict[str, Any], load:dict[str, Any], *, kv:str, cells:int, weights:float, free:float, seqs:int,
                target, margin:float) -> int | None:
  """-ub: the chunk the rest of the after-load room buys, by the same rule as tune's memory fit (the -ub row): the plan's
  chunks (tune_llama_cpp.chunk_fit) by predicted prompt speed, the fastest whose after-load estimate at these cells keeps
  the margin; None (llama-server's default) when no larger one fits. The plan is read only when the next chunk up fits."""
  from boltbeam.workflow import tune, tune_llama_cpp as lc
  low = int(off.knob_default("llama.cpp", "-ub"))
  left = lambda u: llama_after_load(profile, load, kv=kv, cells=cells, weights=weights, share=1.0, free=free, seqs=seqs, target=target, chunk=u)  # noqa: E731
  if (left(2 * low) or -1) < margin:
    return None
  from boltbeam.workflow import chips
  if chips.detect().get("target_id") != target.target_id:  # the plan reads this machine's GPU: another chip's chunk is not derived here
    return None
  cf = lc.chunk_fit(lc.offload_plan(profile["source"], tune.prompt_at(cells), context=cells))
  gains = cf[f"{lc.NS}.plan_ubatch_gains"] or {}
  best = next((int(u) for u in sorted(gains, key=lambda u: -gains[u]) if (left(int(u)) or -1) >= margin), low)  # stable: ties keep the larger
  return best if best > low else None


# --- the settings ----------------------------------------------------------------------------------------------------

def vllm_settings(profile:dict[str, Any], tb:dict[str, Any], *, kv:str, seqs:int, layout:str, gpus:int, text_only:bool,
             full_context:int | None, attention:str | None = None, mtp:tuple[int, dict[str, Any]] | None = None, mtp_held=None, **_) -> list[dict[str, Any]]:
  """Each setting with what it changes and whether to use it here (docs/recommended-setup.md). A flag is None for a
  setting that is advice only."""
  cap = ((profile.get("metadata") or {}).get("context") or {}).get("length")
  state = pw.recurrent_state_bytes(profile)
  short = bool(full_context is not None and cap and full_context < cap)
  head = next((r for r in profile.get("roles") or [] if r.get("role") == "lm_head"), None)
  rows = [
    ("--kv-cache-dtype fp8", kv == "fp8", "KV bytes per token / 2: about 2x context, faster decode at long context; quality not measured",
     f"full-precision KV context {full_context} is short of the model's {cap}" if short else "full-precision KV reaches the model's context"),
    ("--language-model-only", text_only and tb["vision"] > 0, f"drops the vision weights ({tb['vision'] / 1e9:.2f} GB)", "text-only use"),
    ("--mamba-ssm-cache-dtype bfloat16", bool(state) and seqs > 1, f"linear-attention state / 2 ({(state or 0) / 1e6:.0f} to {(state or 0) / 2e6:.0f} MB per sequence)", "batch > 1"),
    (f"--max-num-seqs {seqs}", True, "the sequences the engine batches; capacity is in the layout row", "serving several users" if seqs > 1 else "one user"),
    ("--no-enable-prefix-caching", False, "'align' mode costs cache tokens on a hybrid model", "no shared prompts (not known here)"),
    (mtp_flag(mtp[0]) if mtp else "--speculative-config mtp", bool(mtp), f"MTP k={mtp[0]}: {mtp[1]['value']:.0f} tok/s, {mtp[1]['formula']}" if mtp else
     mtp_held[0] if mtp_held else f"MTP: {MTP_NOTE}", "batch 1, the largest k faster than the next smaller one " + ("on the measured prompts with 95% confidence (paired)" if mtp[1].get("per_prompt") else
     f"by more than {dc.FORMULA_TIE:.0%}, a stated default for formula figures (no per-prompt data)") + ", at the stated context's measured depth (between two, the smaller of their ks); and beats one-token decode the same way" + (f". {mtp[1]['envelope']}" if mtp[1].get("envelope") else "") if mtp else
     mtp_held[1] if mtp_held else "batch 1 and the checkpoint has an MTP head; accept lengths or the fixed cost are not measured for this model and chip"),
    (None, False, "4-bit lm_head checkpoint: -1.9 GB read per token and per MTP draft on the 27B; +1.8 GiB for KV. 2 x R9700 TP=2: "
     "56 to 61 tok/s, MTP k=2 92 to 116 (with a split-KV verify), 98.0% top-1 agreement, perplexity 1.228 to 1.242; vLLM 0.31's "
     "Quark loader keeps lm_head bf16 (ParallelLMHead is not a LinearBase), so it needs that loader change",
     f"the head is {head['quant']}" if head and "INT4" not in str(head.get("quant")) and "Q4" not in str(head.get("quant")) else "the head is already 4-bit"),
  ]
  if attention:
    rows.append((f"--attention-backend {attention}", True, "vLLM's own pick decodes slower here, slower as the context grows", "this GPU's vendor row"))
  if layout == "row":
    rows.append((f"--tensor-parallel-size {gpus}", True, "each weight split across the GPUs, read on all at once", "chosen layout"))
  return [{"flag": f, "recommended": bool(r), "changes": c, "when": w} for f, r, c, w in rows]


def vllm_flags(profile:dict[str, Any], *, kv:str, seqs:int, layout:str, gpus:int, text_only:bool, tb:dict[str, Any],
               attention:str | None = None, mtp:tuple[int, dict[str, Any]] | None = None, **_) -> list[str]:
  """The engine command line's options (vLLM) for the setting: the fixed ones, then each recommended setting."""
  out = ["--max-model-len", "auto", "--max-num-seqs", str(seqs), "--max-num-batched-tokens", "2048",
         "--gpu-memory-utilization", f"{UTILIZATION:.2f}", "--dtype", "bfloat16"]
  if text_only and tb["vision"] > 0:
    out.append("--language-model-only")
  if attention:
    out += ["--attention-backend", attention]
  if kv == "fp8":
    out += ["--kv-cache-dtype", "fp8"]
  if pw.recurrent_state_bytes(profile) and seqs > 1:
    out += ["--mamba-ssm-cache-dtype", "bfloat16"]
  if mtp:
    out += mtp_flag(mtp[0]).split(" ", 1)
  if layout == "row":
    out += ["--tensor-parallel-size", str(gpus)]
  return out


def mtp_flag(k:int) -> str:
  return "--speculative-config " + json.dumps({"method": "mtp", "num_speculative_tokens": k}, separators=(",", ":"))


def arkey_args(argv:list[str]) -> list[str]:
  """argv as Arkey's vllm_args: the host owns the reserved options (each with its value), so they are left out."""
  out, skip = [], False
  for a in argv:
    if skip:
      skip = False
    elif a.split("=", 1)[0] in RESERVED:
      skip = "=" not in a
    else:
      out.append(a)
  return out


def llama_settings(profile:dict[str, Any], tb:dict[str, Any], *, kv:str, seqs:int, layout:str, gpus:int, full_context:int | None,
                   machine_gpus:int = 1, **_) -> list[dict[str, Any]]:
  """llama.cpp's settings: the KV format, flash attention (needed for a quantized V), full offload, the split."""
  rows = [("-ctk q8_0 -ctv q8_0", kv == "q8_0", "KV bytes per token / 1.88 (8-bit blocks of 32 + a scale): longer context; quality not measured",
           f"f16 KV context {full_context} is short of the model's" if kv == "q8_0" else "f16 KV reaches the model's context"),
          ("-fa on", True, "flash attention: required for a quantized V cache, less attention memory", "always"),
          ("-ngl 99", True, "every layer on the GPU", "the model fits"), (f"-np {seqs}", True, "parallel sequences (the context is shared)", "serving")]
  if layout in ("row", "layer"):
    rows.append((" ".join(tgpu.engine_args(layout, "llama.cpp", _llama_bench())[0]), True, "how the GPUs share the weights", "chosen layout"))
  elif machine_gpus > 1:
    rows.append((" ".join(tgpu.engine_args("one", "llama.cpp")[0]), True, "one GPU: llama.cpp splits by layer over every GPU unless told", "chosen layout"))
  return [{"flag": f, "recommended": bool(r), "changes": c, "when": w} for f, r, c, w in rows]


def llama_flags(profile:dict[str, Any], *, kv:str, seqs:int, layout:str, gpus:int, context:int, machine_gpus:int = 1,
                placement:dict[str, Any] | None = None, **_) -> list[str]:
  """llama.cpp's options: -c is the context to hold (b11571's -fit fits one only when -c is not given), then the
  recommended settings. placement: where the layers and experts sit and the expert cache, as engine settings
  (n_gpu_layers, n_cpu_moe, override_tensor, cpu_moe, moe_cache_mib, moe_cache_cpu_share, chunk_size), checked and
  turned into flags by the one table captures use (collectors/capture_settings.render_llama); all layers on the GPU
  unless it places them."""
  from boltbeam.collectors.capture_settings import all_layers, check_llama, render_llama
  placed = render_llama(placement) if placement else []
  if placement:
    check_llama(placement)
  out = ["-c", str(llama_cells(context)), "-np", str(seqs), *all_layers(placed), "-fa", "on"]
  if kv == "q8_0":
    out += ["-ctk", "q8_0", "-ctv", "q8_0"]
  return out + (tgpu.engine_args(layout, "llama.cpp", _llama_bench())[0] if layout in ("row", "layer") else
                tgpu.engine_args("one", "llama.cpp")[0] if machine_gpus > 1 else []) + placed


def llama_cells(context:int) -> int:
  """The -c the command passes: llama-server rounds -c up to 256 cells, so the context is rounded down to stay in the fit."""
  return context // 256 * 256


def _llama_bench() -> str | None:
  from boltbeam.collectors.llama_bench_decode import find
  return find()


def llama_scratch(profile:dict[str, Any], kv:str, target) -> float:
  """Where ggml's flash attention on a quantized KV dequantizes one attention layer's K and V to f16 across the whole
  context (the vendor row's ggml_kv_dequant), that buffer is per token, not overhead: CUDA, 1,007 MiB more compute
  buffer at 257,792 q8_0 cells than f16 (b11571, the 27B on the 5090, equal fixed overhead within 17 MiB); Metal reads
  the quantized KV in place (the 8B on the M4: q8_0 and f16 fixed overhead both 300 MiB). The rule is tune_llama_cpp.kv_shape's."""
  from boltbeam.workflow import tune_llama_cpp as lc
  return lc.kv_shape(profile, {"meta": {}, "tensors": []})["dequant"] * 2 if vendors.for_backend(target.backend).ggml_kv_dequant and kv != "f16" else 0.0


class Engine(NamedTuple):
  """What differs per engine: its KV formats (label: bytes per element, full precision first), the memory share it
  may use, its flags and settings, how to start it once (binary, the path that answers 200 once it is ready) and how to read its fit figures.
  start is None where the engine prints none (Check says so)."""
  kv: dict[str, float]
  utilization: float
  flags: Any
  settings: Any
  command: Any
  binary: Any
  argv: Any
  ready: str | None
  parse: Any
  note: str = ""
  scratch: Any = None  # (profile, KV label, target) -> bytes one token adds besides its KV, else none
  reserve: float = 0.0  # memory the engine keeps free by its own rule, off the usable memory
  cells: Any = None  # context -> the context its command passes (llama.cpp's -c, rounded to 256 cells); None: its command passes none (vLLM: auto)
  fit: Any = None  # the engine's own after-load estimate (llama_fit): max context per KV type, the one tune's memory fit reads; None: the upper bound
  chunk: Any = None  # the chunk the after-load room left at the command's context buys (llama_chunk), tune's -ub rule; None: the engine's default


def _llama_binary() -> str | None:
  from boltbeam.collectors import llama_server_decode as lsd
  return lsd.server()  # the one build resolver


def _vllm_python() -> str | None:
  from boltbeam.collectors import vllm_decode
  return vllm_decode.python()


def split_kv_verify(py:str | None) -> bool:  # the arkey_ie_mods split-kv-verify mod in this python's vLLM: no MTP context limit
  from boltbeam.workflow import mods
  return bool(py) and any(m["marker"] in f.read_text(errors="ignore") for m in mods.named("vllm", "split-kv-verify")
                          for f in pathlib.Path(py).parent.parent.glob(f"lib/python3*/site-packages/{m['files'][0]}"))


ENGINES = {
  "vllm": Engine(formats.kv_offer("vllm"), UTILIZATION, vllm_flags, vllm_settings, lambda m, a: " ".join(["vllm", "serve", m, *a]),
                 _vllm_python, lambda b, m, a, port: [b, "-m", "vllm.entrypoints.openai.api_server", "--model", m, "--host", "127.0.0.1",
                                                      "--port", str(port), "--served-model-name", "recommend-check", *a],
                 "/health", parse_vllm),
  "llama.cpp": Engine(formats.kv_offer("llama.cpp"), 1.0, llama_flags, llama_settings, lambda m, a: " ".join(["llama-server", "-m", m, *a]),
                      _llama_binary, lambda b, m, a, port: [b, "-m", m, "--host", "127.0.0.1", "--port", str(port), "-lv", "4", *a],
                      "/health", parse_llama, "Check hook: llama-server's n_ctx and KV size lines", llama_scratch,
                      1024 * 2**20, llama_cells, llama_fit, llama_chunk),  # llama.cpp's own -fit target: 1024 MiB free (common_params_fit, -fitt)
  "arkey": Engine({"f16": 2}, 1.0, None, None, None, lambda: None, None, None, None,
                  "one GPU only; arkey prints no KV fit figure, so Check has nothing to read"),
}


# --- the recommendation among layouts ----------------------------------------------------------------------------

def pick(rows:list[dict[str, Any]], *, seqs:int, fits_one:bool) -> dict[str, Any]:
  """Which layout to use, by the rules in docs/recommended-setup.md and docs/multi-gpu-recommendation-checks.md:
  several users and the model fits one GPU -> one replica per GPU; the model does not fit one GPU -> split by rows,
  else by layer; batch-1 latency -> the highest limit, but only when every offered layout is scored; limits within
  TIE are one prediction and go to the layout using fewer GPUs (a layer split never wins a tie on speed); an unscored
  layout its weight reads cap at or below the best scored limit is set aside; a tie at one GPU count, or any other
  unscored layout, gives no recommendation and says why."""
  avail = {r["id"]: r for r in rows if r["available"]}
  if not fits_one:
    for k in ("row", "layer"):
      if k in avail:
        return {"id": k, "why": "the model does not fit one GPU"}
    return {"id": None, "why": "the model does not fit one GPU and no offered layout splits it"}
  if "replica" in avail and seqs > 1:
    return {"id": "replica", "why": "the model fits one GPU and several users are served"}
  scored = [r for k, r in avail.items() if k != "replica"]
  top = max((r["tok_s"] for r in scored if r.get("tok_s")), default=None)
  beaten = [r for r in scored if not r.get("tok_s") and top and (r.get("tok_s_at_most") or top + 1) <= top]
  scored = [r for r in scored if r not in beaten]
  aside = "".join(f"; {r['label']} reads its weights at {r['tok_s_at_most']:.0f} tok/s at most" for r in beaten)
  if len(scored) < 2:
    return {"id": "one", "why": f"one GPU{aside}"}
  missing = [r for r in scored if not r.get("tok_s")]
  if missing:
    r = missing[0]
    return {"id": None, "why": f"{r['label']}: {r.get('limit_reason') or 'no limit'}; remeasure this machine's facts to compare"}
  best = max(r["tok_s"] for r in scored)
  tied = [r for r in scored if r["tok_s"] >= best * (1 - TIE)]
  if len(tied) == 1:
    return {"id": tied[0]["id"], "why": f"highest limit, {tied[0]['tok_s']:.0f} tok/s"}
  fewest = min(r["gpus"] for r in tied)
  winners = [r for r in tied if r["gpus"] == fewest]
  if len(winners) == 1:
    return {"id": winners[0]["id"], "why": "tie, uses fewer GPUs"}
  return {"id": None, "why": "within 5%: measure both"}


# --- the page ---------------------------------------------------------------------------------------------------------

def setup(profile:dict[str, Any], facts:dict[str, Any] | None, provider:str, gpus:list[dict[str, Any]], *, target,
          seqs:int = 1, context:int = CONTEXT, text_only:bool = True, host:dict[str, Any] | None = None,
          moe_estimate:dict[str, Any] | None = None, offload:bool = False, draft:str | None = None, probe_h2d:bool = False, routing:bool = True,
          turn:int | None = None, build_features=None, free_bytes:float | None = None, typed:bool = False) -> dict[str, Any]:
  """The recommended setup for this model on these GPUs with this engine: one row per layout, the settings, the
  recommended layout and the command lines. facts: machine facts (read bandwidth, join, cached engine overhead).
  When no layout holds the weights (or offload=True), `offload` is the experts-in-RAM setup with its limit band, or the
  reason there is none (workflow/offload.py); host: the host's RAM and PCIe (target/host.py) and moe_estimate (experts,
  bits_per_weight) stand in for a probe or a header. draft: a draft model's file (an MTP head kept apart): its bytes and its KV
  at the stated context count against the fit, as an MTP head the plan turns on does (draft_cost). probe_h2d: the offload
  page may measure the copy rate to the GPU (an idle GPU, a child process with a timeout); everything else reads the saved
  figure only. free_bytes: the GPU's free memory now (the engine's fit reads it, as tune's does; None: the usable
  share of its memory). typed: the context was given (Setup's Context): the command holds it, placing experts in RAM if
  it must, rather than the most that fits."""
  from boltbeam.quantization import speed_up
  from boltbeam.workflow.tune import session_margin
  from boltbeam.roofline import limit
  warn = speed_up.usable(profile["source"])  # a failed Speed up copy refused; one waiting on its task eval said
  tb = tensor_bytes(profile["source"])
  resident = weights_resident(tb, text_only=text_only)
  ws = [g.get("working_set_bytes") for g in gpus]  # Metal's measured per-process limit replaces the vendor's assumed share
  mem = min(ws) if ws and all(ws) else min((g.get("memory_bytes") or 0 for g in gpus), default=0)
  eng = ENGINES.get(provider) or Engine({"f16": 2}, 1.0, None, None, None, lambda: None, None, None, None)
  row = vendors.for_backend(target.backend)
  share_of_mem = eng.utilization * (1.0 if ws and all(ws) else row.usable_memory)
  usable = share_of_mem * mem - eng.reserve
  extra = {k: eng.scratch(profile, k, target) for k in eng.kv} if eng.scratch else {}
  load = llama_load(profile.get("source")) if eng.fit else None
  margin, free = session_margin(None)["value"], free_bytes if free_bytes is not None else share_of_mem * mem
  full, reduced = next(iter(eng.kv)), list(eng.kv)[-1]
  states = overhead_of(facts, provider, profile.get("source"))
  measured, missing = guaranteed(states)
  overhead, warm = measured["bytes"] if measured else None, cached(states)[1]
  by_key = _by_path(((facts or {}).get(OVERHEAD) or {}).get(provider))
  try:
    base = limit.ceiling(profile, target, read=limit.read_bandwidth(facts))["decode"]["bytes_moved"]
  except (Refused, SystemExit):
    base = None
  n = len(gpus)
  rows = lay.layouts(n, provider, target.backend)
  if n > 1 and "one" in {r["id"] for r in rows if r["available"]}:
    rows.insert(1, {"id": "replica", "label": "one replica per GPU", "available": True, "reason": None, "gpus": n,
                    "speed": "one GPU's speed per user, one copy per GPU"})
  cap = ((profile.get("metadata") or {}).get("context") or {}).get("length")
  full_ctx, fitted = None, set()  # fitted: the layouts whose context is the engine's own after-load estimate (llama_fit)
  for r in rows:
    layout = "one" if r["id"] == "replica" else r["id"]
    g = 1 if layout == "one" else r["gpus"]
    w, share, how = _split(layout, g, tb, resident)
    r["weights_per_gpu"] = fig(w, how, [f"{resident / 2**30:.2f} GiB resident", f"{tb['one_dim'] / 2**20:.1f} MiB one-dimensional"] if layout == "row" else [f"{resident / 2**30:.2f} GiB resident"])
    own = by_key.get(layout_key(profile.get("source"), layout, g)) if layout != "one" else None  # else one GPU's: more per GPU
    ro, rwarm = cached(own) if own else (measured, warm)
    lf = eng.fit(profile, load, weights=w, share=share, free=free, seqs=seqs, kvs=eng.kv, target=target, margin=margin) if load and not ro else None
    r["fits"] = fig(w <= usable, "resident weights per GPU <= usable VRAM", [f"usable {usable / 2**30:.2f} GiB = {share_of_mem:g} x {mem / 2**30:.2f} GiB" + (" (the vendor's usable share of memory, assumed)" if share_of_mem != eng.utilization else
   " (Metal's recommendedMaxWorkingSetSize, measured)" if ws and all(ws) else "") +
   (f", less the engine's {eng.reserve / 2**20:.0f} MiB reserve" if eng.reserve else "")]) if lf is None else \
      fig(lf[full]["uncapped"] >= 256 or lf[reduced]["uncapped"] >= 256, "the engine's after-load estimate keeps the margin with the weights and one block of cells",
          lf[reduced]["inputs"][:2] + lf[reduced]["inputs"][3:5])
    if not r["available"] or not r["fits"]["value"]:
      continue
    fitted |= {r["id"]} if lf else set()
    r["max_context"] = lf or context_figures(profile, weights=w, share=share, usable=usable, overhead=ro and ro["bytes"], seqs=seqs, kvs=eng.kv, extra=extra)
    if rwarm:
      r["max_context_warm"] = context_figures(profile, weights=w, share=share, usable=usable, overhead=rwarm["bytes"], seqs=seqs, kvs=eng.kv, extra=extra)
    r["_w"], r["_share"], r["_o"] = w, share, ro and ro["bytes"]
    if r["id"] == "one":
      full_ctx = r["max_context"][full]["value"]
  kv = reduced if (full_ctx is not None and cap and full_ctx < cap) else full
  for r in rows:
    if "_w" in r:
      r["max_seqs"] = max_seqs(profile, weights=r.pop("_w"), share=r.pop("_share"), usable=usable, overhead=r.pop("_o"),
                               context=context, elem=eng.kv[kv], extra=extra.get(kv, 0.0))
      if r["id"] == "replica":
        r["total_seqs"] = fig(r["max_seqs"]["value"] * n, "max sequences x GPUs", [f"{n} GPUs"], r["max_seqs"]["kind"])
  if base:
    kvb = (pw.kv_bytes_per_token(profile, element_bytes=eng.kv[kv]) or 0.0) * context
    scored = lay.predict([r for r in rows if r["id"] != "replica"], provider, bytes_per_token=base + kvb, facts=facts,
                         hidden_size=profile.get("hidden_size"), layers=profile.get("layer_count"))
    by = {r["id"]: r for r in scored}
    rows = [{**r, **{k: by[r["id"]][k] for k in ("tok_s", "speed", "limit_reason", "tok_s_at_most")}} if r["id"] in by else
            {**r, "tok_s": by["one"].get("tok_s"), "speed": by["one"]["speed"]} for r in rows]
    for r in rows:
      if r.get("tok_s"):
        r["batch1_limit"] = fig(r["tok_s"], "(weight bytes + KV at the context) / measured read bandwidth", [f"{(base + kvb) / 1e9:.2f} GB per token", f"context {context}"])
        chip = (facts or {}).get("gpus", [{}])[0].get("target_id")
        eff = measured_figure("engine_efficiency", profile, engine=provider, chip=chip, layout="one" if r["id"] in ("one", "replica") else r["id"])
        r["batch1_expected"] = fig(r["tok_s"] * eff[0], f"limit x {eff[0]:.0%} engine efficiency", [eff[1]], "measured") if eff else \
          fig(None, "efficiency not measured for this engine, chip, layout and model shape (data/machine_figures.json engine_efficiency names the command)", [])
        if eff and tb["mtp"]:
          r["mtp"] = mtp_speed(profile, tb, provider, chip, r, eff[0], (facts or {}).get("gpus", [{}])[0].get("read_gbs"),
                               measured=mtp_of(facts, provider, profile.get("source")), context=context)
  fits_one = bool(rows and rows[0]["fits"]["value"])
  chosen = pick(rows, seqs=seqs, fits_one=fits_one)
  layout = chosen["id"] if chosen["id"] in ("row", "layer") else "one"
  gcount = next((r["gpus"] for r in rows if r["id"] == layout), 1)
  one = next((r for r in rows if r["id"] == "one" and "max_context" in r), None)
  fit = int(one["max_context"][kv]["value"] or 0) if one else 0
  started = next((r for r in rows if r["id"] == layout), {})
  speeds = {k: f for k, f in (started.get("mtp") or {}).items() if f["value"]}
  own = mtp_of(facts, provider, profile.get("source")) if started.get("id") == "one" else None
  lim = mtp_limit(provider, row, _vllm_python())
  ch = mtp_choice(own, context, seqs=seqs, limit=lim, figs=speeds, base=(started.get("batch1_expected") or {}).get("value")) if speeds else None
  best = ch and ch["k"]
  mtp = (best, speeds[best]) if ch and not ch["held"] else None
  if mtp and own:
    speeds[best]["envelope"] = mtp_says(own, ch, context)
  if started.get("mtp") and lim and context > lim[0]:
    started["mtp_note"] = mtp_held({**ch, "held": "context_limit"}, 0, context, lim) if ch else None
  held = None if mtp or not best else (f"MTP k={best}: {speeds[best]['value']:.0f} tok/s at {ch['at']:,.0f} tokens of context, {speeds[best]['formula']}",  # measured, held back
    mtp_held(ch, speeds[best]["value"], context, lim))
  dr = draft_cost(profile, tb, eng.kv[kv], context, mtp=bool(mtp), draft=draft)
  if dr:  # the draft is loaded beside the model and holds KV of its own: the model alone fitting is not the plan fitting
    per_gpu = started["weights_per_gpu"]["value"] + (dr["bytes"] + dr["kv_bytes"]) / max(started.get("gpus") or 1, 1)
    started["draft"] = dr
    over = per_gpu > usable
    if started.get("id") in fitted:  # the engine's own estimate at the context with the draft on the card, against its margin
      left = llama_after_load(profile, load, kv=kv, cells=eng.cells(context if typed else fit or context), weights=per_gpu, share=1.0 / max(started.get("gpus") or 1, 1),
                              free=free, seqs=seqs, target=target)
      over = over if left is None else left < margin
    if started["fits"]["value"] and over:
      started["fits"] = fig(False, "resident weights + the draft's weights and KV per GPU <= usable VRAM",
                            [f"{started['weights_per_gpu']['value'] / 2**30:.2f} GiB weights", f"{dr['bytes'] / 2**30:.2f} GiB draft weights ({dr['what']})",
                             f"{dr['kv_bytes'] / 2**30:.2f} GiB draft KV at {context} tokens", f"usable {usable / 2**30:.2f} GiB"])
  opts = dict(machine_gpus=n, attention=row.vllm_attention, mtp=mtp, mtp_held=held)
  # the context the command holds: the one given (past the fit only where the engine's own estimate places experts for it), else the fit, else the stated one
  launch = context if typed and ("one" in fitted or not fit) else min(context, fit) if typed else fit or context
  placed, short = None, False  # a given context past the fit: the fewest expert layers in RAM that make it fit (the engine's own estimate)
  if typed and "one" in fitted and one and layout == "one" and eng.cells(context) > fit:
    n = llama_placement(profile, load, kv=kv, cells=eng.cells(context), weights=one["weights_per_gpu"]["value"] + (dr["bytes"] + dr["kv_bytes"] if dr else 0), free=free, seqs=seqs, target=target, margin=margin)
    placed, short = ({"n_cpu_moe": n} if n else None), n is None
    if short:  # the fit judges the command shown: its -c does not fit on the GPU, wherever the experts sit
      left = llama_after_load(profile, load, kv=kv, cells=eng.cells(context), weights=one["weights_per_gpu"]["value"], share=1.0, free=free, seqs=seqs, target=target)
      one["fits"] = fig(False, "the engine's after-load estimate at the context given keeps the margin" + (", even with every expert in host RAM" if (load["ex"].get("ids")) else ""),
                        [f"context given {eng.cells(context)} cells, past the {fit} that fit", f"{(left or 0) / 2**30:.2f} GiB left after load with every weight on the GPU",
                         f"{margin / 2**30:.2f} GiB margin", "it does not fit on this GPU: give a smaller Context"])
  if eng.chunk and "one" in fitted and one and layout == "one" and not placed and not short and not offload and not dr:  # the room left buys a chunk
    if u := eng.chunk(profile, load, kv=kv, cells=eng.cells(launch), weights=one["weights_per_gpu"]["value"], free=free, seqs=seqs, target=target, margin=margin):
      placed = {"chunk_size": u}
  argv = eng.flags(profile, kv=kv, seqs=seqs, layout=layout, gpus=gcount, text_only=text_only, tb=tb, context=launch, placement=placed, **opts) if eng.flags else None
  moe = None
  if offload or short or not any(r["fits"]["value"] for r in rows):  # nothing holds the weights: say what offloading the experts gives
    kvb = ((pw.kv_bytes_per_token(profile, element_bytes=eng.kv[kv]) or 0.0) + extra.get(kv, 0.0)) * context
    split = next((r for r in rows if r["id"] == "layer" and r["available"]), None) if layout == "one" and not any(r["fits"]["value"] for r in rows) else None
    olay, ogpus = (split["id"], split["gpus"]) if split else (layout, gcount)  # the offload spans the layout's GPUs: usable x GPUs
    moe = off.for_setup(profile, provider, usable=usable * ogpus - (dr["bytes"] if dr else 0), kv_bytes=kvb + (dr["kv_bytes"] if dr else 0), vram_gbs=(limit.read_bandwidth(facts) or {}).get("gbs") or target.memory_bandwidth_gbs,
                        pci_bus_id=(gpus[0].get("pci_bus_id") if gpus else None), context=context, target=target, kv=kv, host=host, estimate=moe_estimate,
                        host_tables=tb.get("host", 0), fits=any(r["fits"]["value"] for r in rows), probe=probe_h2d, routing=routing,
                        device_bytes=mem * ogpus, draft=draft, turn=turn, features=build_features)
    if moe["status"] == "recommended" and argv is not None:  # each placement's flags, then the rows that hang on it (offload: placed)
      launch = context
      argv = eng.flags(profile, kv=kv, seqs=seqs, layout=olay, gpus=ogpus, text_only=text_only, tb=tb, context=launch, placement=moe["settings"], **opts) \
             + [x for r in moe.get("placed") or [] for x in r["flags"]]
      if (pre := moe.get("prefill") or {}).get("status") == "recommended":  # the setup for prompts: its own command
        pre_argv = eng.flags(profile, kv=kv, seqs=seqs, layout=olay, gpus=ogpus, text_only=text_only, tb=tb, context=context, placement=pre["settings"], **opts) \
                   + [x for r in pre.get("placed") or [] for x in r["flags"]]
        pre["command"] = eng.command(shlex.quote(profile["source"]), [shlex.quote(a) for a in pre_argv])
  cram = cache_ram_row(moe) if provider == "llama.cpp" else None
  if cram and cram["recommended"] and argv is not None:
    argv = [*argv, *CACHE_RAM_OFF]
    if (pre := (moe or {}).get("prefill") or {}).get("command"):
      pre["command"] += " " + " ".join(CACHE_RAM_OFF)
  env = dict(row.vllm_env) if provider == "vllm" else {}
  if provider == "llama.cpp" and argv is not None and (host_table := owner_present("boltbeam.workflow.host_table")) and (table := host_table.settings(profile.get("source"))):   # a qualified host table's own record
    argv, env, cram = [*(argv[:-2] if cram and cram["recommended"] else argv), *table["flags"]], {**env, **table["env"]}, None
  key = (provider, (facts or {}).get("gpus", [{}])[0].get("target_id"), profile.get("hidden_size"), profile.get("layer_count"), profile.get("ffn_size"))
  return {"schema": "boltbeam.recommended_setup.v1", "model": profile.get("source"), "model_warning": warn, "provider": provider, "gpu_count": n,
          "weights": {"resident": resident, "total": tb["total"], "vision": tb["vision"], "mtp": tb["mtp"], "source": tb["source"]},
          "overhead": measured, "overhead_states": states, "overhead_note": missing, "context_is_upper_bound": measured is None and "one" not in fitted, "stated_context": context, "seqs": seqs,
          "layouts": rows, "recommended_layout": chosen, "flags_layout": {"id": layout, "gpus": gcount}, "kv_dtype": kv, "kv_formats": list(eng.kv), "engine_note": eng.note,
          "offload": moe, "draft": dr,
          "settings": (eng.settings(profile, tb, kv=kv, seqs=seqs, layout=layout, gpus=gcount, text_only=text_only, full_context=full_ctx, **opts) if eng.settings else [])
                      + ([{"flag": f"--n-cpu-moe {placed['n_cpu_moe']}", "recommended": True, "when": f"the context given, {eng.cells(context)}, is past the {fit} that fit with every expert on the GPU",
                           "changes": f"the experts of layers 0-{placed['n_cpu_moe'] - 1} in host RAM, the fewest that leave the margin free at that context (slower replies)"}] if placed and placed.get("n_cpu_moe") and not (moe and moe["status"] == "recommended") else [])
                      + ([{"flag": f"-ub {placed['chunk_size']}", "recommended": True, "when": "the GPU memory left after load at this context holds a larger chunk",
                           "changes": "reads prompts in larger chunks: the fastest of the offload plan's chunks (predicted) that still leaves the margin free, as Tuned picks it"}] if placed and placed.get("chunk_size") else [])
                      + (off.settings(moe) if moe and moe["status"] == "recommended" else []) + ([cram] if cram else []),
          # the command's context, KV type and experts in RAM: the one source Tuned for this machine is stated at (the context only when Setup's Context is unset)
          "launch": {"context": eng.cells(launch) if eng.cells else None, "kv": kv, "n_cpu_moe": (placed or {}).get("n_cpu_moe") or (0 if "one" in fitted and load and load["ex"].get("ids") and not moe else None)} if argv else None,
          "flags": argv, "env": env, "command": " ".join([*(f"{k}={v}" for k, v in env.items()), eng.command(shlex.quote(profile["source"]), [shlex.quote(a) for a in argv])]) if argv else None,
          "arkey_vllm_args": arkey_args(argv) if argv and provider == "vllm" else None, "usable_bytes": usable, "reserve_bytes": eng.reserve, "scratch_per_token": extra,
          "measured_only": MEASURED.get(key) or "not measured here (MTP, throughput, prefill share)",
          # Measure MTP: what it runs here (collectors/mtp.offer, the engine's row), and this checkpoint's measurement kept in the facts
          "mtp_measure": mtp_core.offer(provider, profile.get("source"), tb["mtp"], facts=bool(facts)), "mtp_measured": mtp_of(facts, provider, profile.get("source"))}


CACHE_RAM_OFF = ["--cache-ram", "0"]
CACHE_RAM_DEFAULT = 8 * 2**30  # llama-server's prompt cache in host RAM by default (common/arg.cpp --cache-ram, 8192 MiB)


def cache_ram_row(moe:dict[str, Any] | None) -> dict[str, Any]:
  """The llama-server setting row for its prompt cache in host RAM: recommended off when RAM is tight (the experts the
  card's cache does not hold and the default 8 GiB cache past the usable RAM the offload plan read; the mapped input
  embeddings count as the page says them, resident only where read, so not whole), else stated for one-shot prompts.
  Never silent: the row says what it costs."""
  from boltbeam.report.plain import words
  w = words()["cache_ram"]
  ram = (moe or {}).get("ram") or {}
  tight = None
  if (moe or {}).get("status") == "recommended" and ram.get("usable_bytes") is not None:
    need = moe["shapes"]["expert_total"] - moe["cache_mib"] * 2**20 + CACHE_RAM_DEFAULT
    tight = need > ram["usable_bytes"]
  return {"flag": " ".join(CACHE_RAM_OFF), "recommended": bool(tight), "changes": w["changes"],
          "when": w["tight"].format(usable=f"{ram['usable_bytes'] / 1e9:.1f}") if tight else w["one_shot"]}


def draft_cost(profile:dict[str, Any], tb:dict[str, Any], element_bytes:float, context:int, *, mtp:bool, draft:str | None) -> dict[str, Any] | None:
  """What a draft costs the card: its weights and its KV at `context`. The MTP head the plan turns on (tb['mtp'], in the
  checkpoint, so not in the resident weights) or a draft file (`draft`, counted whole). The KV is the draft file's own attention
  (its header) else one attended layer of this model's per MTP layer: an MTP layer attends, so it holds KV like any layer.
  None: no draft. Refused: a draft whose KV cannot be sized (an unknown draft is not a free one)."""
  if not (mtp and tb["mtp"]) and not draft:
    return None
  per_layer = (pw.kv_bytes_per_token(profile, element_bytes=element_bytes) or 0.0) / max(pw.kv_slot_count(profile) or 1, 1)
  if not draft:
    return {"bytes": tb["mtp"], "kv_bytes": per_layer * max(tb["mtp_layers"], 1) * context, "what": "the MTP head, in the checkpoint",
            "kv_source": "one attended layer of this model per MTP layer"}
  db = tensor_bytes(draft)
  if db["source"] == "file sizes":
    raise Refused(f"the draft {draft} cannot be read as a model (no tensor table), so its bytes are the file's and its KV cannot be sized")
  try:
    from boltbeam.profile.loaders import profile_from_model
    own = pw.kv_bytes_per_token(profile_from_model(draft).to_json(), element_bytes=element_bytes)
  except (ValueError, OSError, KeyError, Refused):
    own = None
  per = own or per_layer * max(db["mtp_layers"], 1)
  if not per:
    raise Refused(f"the draft {draft} has no attention shape and neither has the model, so its KV cannot be sized")
  return {"bytes": db["total"] - db["host"], "kv_bytes": per * context, "what": f"the draft {pathlib.Path(draft).name}",
          "kv_source": "the draft's own header" if own else "one attended layer of this model per draft layer"}


def mtp_speed(profile:dict[str, Any], tb:dict[str, Any], provider:str, chip:str | None, r:dict[str, Any], eff:float,
              read_gbs:float | None, measured:dict[str, Any] | None = None,
              context:int | None = None) -> dict[int, dict[str, Any]] | None:
  """Batch-1 decode with MTP at each measured draft count k: accept length / (one-token step + fixed + k x draft read).
  A draft step reads the MTP layer and the whole lm_head (on the 5090 a 4-bit head gave +30% with MTP against +11%
  without, inferred from step times), split over the GPUs of a row split, at the layout's engine efficiency. The
  accept lengths and the fixed cost are measured (MTP_ACCEPT; mtp_fixed_ms, a keyed figure); None where either is not. `measured`, this
  checkpoint's in-repo measurement on this machine (mtp_of), stands in on one GPU, which is what it ran on."""
  acc = MTP_ACCEPT.get((profile.get("hidden_size"), profile.get("layer_count"), profile.get("ffn_size")))
  fixed = measured_figure("mtp_fixed_ms", profile, engine=provider, chip=chip)
  ch = mtp_choice(measured, context) if measured and r["id"] == "one" else None
  own = _measured_mtp(measured, ch["at"]) if ch else {}
  if not (acc and fixed and read_gbs and r["batch1_expected"]["value"]):
    return own or None
  g = r["gpus"] if r["id"] == "row" else 1
  seen = MTP_MEASURED.get((provider, chip, profile.get("hidden_size"), profile.get("layer_count"), profile.get("ffn_size"), r["id"],
                           round(tb["head"] / 1e9, 1)))
  draft = (tb["mtp"] + tb["head"]) / g / (read_gbs * 1e9) / eff * 1e3
  step = 1000.0 / r["batch1_expected"]["value"]
  inputs = [f"one-token step {step:.2f} ms (batch-1 expected)", f"draft read {(tb['mtp'] + tb['head']) / 1e9:.2f} GB "
            f"(MTP layer + lm_head){f' / {g} GPUs' if g > 1 else ''} = {draft:.2f} ms", f"fixed {fixed[0]} ms: {fixed[1]}", acc[1]]
  out = {k: fig(a / (step + fixed[0] + k * draft) * 1e3, f"accept length {a} / (step + fixed + {k} x draft read)", inputs)
         for k, a in acc[0].items()}
  for k, v in (seen[0] if seen else {}).items():  # a measured figure stands in for the derived one, which it keeps
    out[k] = {**fig(v, "measured", [seen[1]], "measured"), "derived": out.get(k, {}).get("value")}
  if own:  # this checkpoint, this machine, in the repo: it stands in over both, so the pick is mtp_choice's
    return {k: {**v, "derived": out.get(k, {}).get("derived", out.get(k, {}).get("value"))} for k, v in own.items()}
  return out


def _measured_mtp(m:dict[str, Any], at:float) -> dict[int, dict[str, Any]]:
  """An in-repo measurement's figures per k > 0 at the measured context `at` (mtp_choice's): the median over the
  prompts, each prompt's speed, their spread and the acceptance."""
  per_k = next(ks for ks in m["depths"].values() if ks and next(iter(ks.values()))["context"] == at)
  where = (f"{len(m['prompts']['ids'])} natural prompts (set v{m['prompts']['version']}, sha256 {m['prompts']['sha256'][:12]}), "
           f"{m['tokens']} tokens each at a {at:.0f}-token context, {_mtp_engine(m)}, {m['measured_at'][:10]}")
  few = [mtp_core.underpowered(len(next(iter(per_k.values()))["per_prompt"])),  # a version 1 record (8 prompts) is said underpowered
         (m.get("size_check") or {}).get("said")]  # steps wider than the count assumed: re-derive
  few = [x for x in few if x]
  return {int(k): {**fig(v["median_tok_s"], "measured: median over the prompts", [where, *few], "measured"),
                   "per_prompt": v["per_prompt"], "spread": v["spread"], "range": [v["min_tok_s"], v["max_tok_s"]],
                   "accept_length": v.get("accept_length"), "speedup": v["speedup"], "context": at}
          for k, v in per_k.items() if int(k) > 0}


def predicted_context(rec:dict[str, Any], state:str | None = None, layout:str = "one") -> dict[str, Any]:
  """The max context per GPU of this layout at the recommended KV dtype, what Check compares with the engine's own
  figure: the guaranteed (first-start) one, or the warm-cache one when state is 'warm' and it is cached."""
  one = next(r for r in rec["layouts"] if r["id"] == layout)
  return (one.get("max_context_warm") if state == "warm" and "max_context_warm" in one else one["max_context"])[rec["kv_dtype"]]


def compare(rec:dict[str, Any], got:dict[str, Any], layout:str = "one") -> dict[str, Any]:
  """Predicted against the engine's served context (else its cache tokens), as a signed share of the measured."""
  p = predicted_context(rec, got.get("state"), layout)
  m = got.get("served_context") or got["cache_tokens"]
  return {"predicted": p["value"], "predicted_kind": p["kind"], "measured": m, "state": got.get("state"), "cache_tokens": got["cache_tokens"],
          "error": (p["value"] - m) / m, "available_kv_gib": got["available_kv_bytes"] / 2**30}


# --- Check: one real engine start with the recommended flags -------------------------------------------------------------

def stop_group(proc:subprocess.Popen, grace_s:float = 30.0) -> None:
  """Stops the server's whole process group. vLLM's per-GPU workers can outlive the server and ignore SIGTERM, holding
  their memory (2x R9700 TP=2, 2026-11-07), so whatever is left of the group after the grace gets SIGKILL."""
  for sig in (signal.SIGTERM, signal.SIGKILL):
    try:
      os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):  # EPERM: a group of zombies only (macOS), gone
      return
    end = time.monotonic() + grace_s
    while time.monotonic() < end:
      try:
        proc.wait(0.5)
        os.killpg(proc.pid, 0)  # the server is gone; is anything of its group left?
      except subprocess.TimeoutExpired:
        continue
      except (ProcessLookupError, PermissionError):
        return
      time.sleep(0.5)


READY_MARK = "[boltbeam] /health answered 200"  # start_engine's line in the log where the server was ready


def start_engine(cmd:list[str], ready:str, *, env:dict[str, str] | None = None, timeout_s:float = 900.0) -> str:
  """Starts the engine's server with this command and returns its log once `ready` (its health URL) answers 200, or it
  exits, or timeout_s passes; the server is then stopped. Readiness is the server's own endpoint, never its log's
  words; READY_MARK goes into the returned log where it answered, so what the server printed as it exited is told
  from its load lines. Nothing is served: the fit lines come before any request."""
  with tempfile.TemporaryFile("w+b") as log:
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **RUN_ENV, **(env or {})},
                            start_new_session=True)
    end, at = time.monotonic() + timeout_s, None
    try:
      while at is None and time.monotonic() < end and proc.poll() is None:
        try:
          with urllib.request.urlopen(ready, timeout=2) as r:
            at = os.fstat(log.fileno()).st_size if r.status == 200 else None  # the size, not a seek: the server shares the offset
        except OSError:
          time.sleep(1.0)
    finally:
      stop_group(proc)
    log.seek(0)
    raw = log.read()
    return (raw[:at].decode(errors="replace") + f"\n{READY_MARK}\n" + raw[at:].decode(errors="replace")) if at is not None else raw.decode(errors="replace")


def check(rec:dict[str, Any], model:str, *, facts_file:pathlib.Path | None, facts:dict[str, Any] | None,
          run=start_engine, port:int | None = None) -> dict[str, Any]:
  """One real start with the recommended flags: the engine's own figures against the page's prediction (made before
  the start, from the overhead cached until now, else an upper bound), the overhead measured and cached in
  facts_file, and the prediction again with that overhead. The weights are one GPU's in the layout the flags start."""
  eng = ENGINES.get(rec["provider"])
  if eng is None or eng.parse is None or not rec.get("flags"):
    raise ValueError(f"{rec['provider']}: " + (eng.note if eng else "no Check for this engine"))
  binary = eng.binary()
  if not binary:
    raise ValueError(f"{rec['provider']} was not found: set its environment variable (BOLTBEAM_VLLM_PYTHON, BOLTBEAM_LLAMA_SERVER)")
  env = {**ec.venv_env(binary), **(rec.get("env") or {})} if rec["provider"] == "vllm" else None
  if port is None:  # a free one: a server already on a fixed port would answer /health for this one
    from boltbeam.adapters.llama_server_control import _free_port
    port = _free_port()
  log = run(eng.argv(binary, model, rec["flags"], port), f"http://127.0.0.1:{port}{eng.ready}", env=env)
  started = rec.get("flags_layout") or {"id": "one", "gpus": 1}
  row = next(r for r in rec["layouts"] if r["id"] == started["id"])
  try:
    got = overhead_from_log(log, memory_bytes=rec["usable_bytes"] + rec["reserve_bytes"], utilization=1.0, weights=row["weights_per_gpu"]["value"],
                            parse=eng.parse, scratch=rec["scratch_per_token"].get(rec["kv_dtype"], 0.0))
  except ValueError as exc:
    raise ValueError(f"{exc}; the engine said: {' | '.join(log.strip().splitlines()[-4:])[-600:]}") from exc
  source = f"{rec['provider']} start with {' '.join(rec['flags'])}, {_dt.date.today().isoformat()}, checkpoint {pathlib.Path(model).name}"
  key = layout_key(model, started["id"], started["gpus"])
  new = facts_with_overhead(facts or {}, rec["provider"], got, source, path=key)
  if facts_file is not None:
    facts_file.write_text(json.dumps(new, indent=2, sort_keys=True))
  return {"before": compare(rec, got, started["id"]), "overhead": new[OVERHEAD][rec["provider"]][key][got.get("state") or "any"],
          "layout": started["id"], "key": key, "cached_in": str(facts_file) if facts_file else None,
          "engine_said": [l.split("] ", 1)[-1][:400] for l in log.splitlines() if re.search(
            r"Actual usage|Desired GPU memory|Model loading took|Available KV|Auto-fit|n_ctx|KV cache", l)][:8]}
