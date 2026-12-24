"""The llama.cpp routing adapter: llama.cpp's own MoE cache trace (LLAMA_MOE_CACHE_TRACE, src/llama-moe-cache.cpp:390-391,
:494-499, master 7592b61d3) read as a routing profile. No patch: the trace holds the selected experts of every slot lookup
(:798-804, the [n_expert_used, n_tokens] ids the graph selected), in the format :642-645 states ("MCT1", u32 n_layer,
n_expert_used, n_group; per group u32 device, n_expert, n_layers, the layers, f64 split, split_sum, u64 group host bytes,
device host bytes, alignment, u32 n_tensors, u64 per tensor; then per lookup i32 layer, experts per token, n_ids, the ids).

What it takes: a lookup happens only with the MoE cache on (--moe-cache-mib, experts in host RAM: --cpu-moe), only for
a batch of at most 32 tokens (get_slot_map, :693-695, max_batch :368) and only when the cache has a slot for every expert
the batch picks (:698): so the capture runs the real-text prefill driver (runtime/llama_server_decode_drive.py --prefill,
the corpus data/gate_corpus.json) at the largest such batch the GPUs' free memory holds (ubatch) with the cache sized to
it (cache_mib), and one pass (--reps 0). Router choices do not depend on the chunk; only the speed does."""
from __future__ import annotations

import pathlib
import struct
import sys
from typing import Any

MAGIC = b"MCT1"
UBATCH = 32  # llama-moe-cache.cpp:368 max_batch: a larger batch is not looked up, so not traced
HEADROOM_BYTES = 4 << 30  # the compute buffers and the KV of a short prefill beside the dense parts
SLOT_MARGIN = 1.5  # over the least cache that keeps lookups on (a GPU's share below n_expert_used slots turns it off,
# llama-moe-cache.cpp:509-514): GPUs take shares by their layer split, not exactly. The cache size does not change routing.


def cache_mib(model:str, ubatch:int = 1) -> int:
  """The trace's --moe-cache-mib: a slot for every expert a batch of `ubatch` tokens picks (a lookup is skipped when the
  batch's ubatch x n_expert_used slots exceed a group's slots, llama-moe-cache.cpp:698) and 2 more (the end slot,
  rounding), of one expert across every layer, with SLOT_MARGIN; derived from the model, not a card's free memory."""
  from boltbeam.roofline.offload_shapes import moe_split
  sh = moe_split(model)
  return int((ubatch * sh["top_k"] + 2) * sh["expert_total"] / sh["experts"] * SLOT_MARGIN / 2**20) + 1


def ubatch(model:str, free_bytes:float | None) -> int:
  """The largest batch up to UBATCH whose cache (cache_mib) fits the GPUs' free memory beside the dense parts and
  HEADROOM_BYTES: a larger batch's lookups are skipped, so nothing of it is traced. 1 when the free memory is unknown."""
  from boltbeam.roofline.offload_shapes import moe_split
  sh = moe_split(model)
  if not free_bytes:
    return 1
  slots = (free_bytes - sh["dense_bytes"] - HEADROOM_BYTES) / (sh["expert_total"] / sh["experts"]) / SLOT_MARGIN - 2
  return max(1, min(UBATCH, int(slots // sh["top_k"])))


def read_trace(path:str | pathlib.Path) -> dict[str, Any]:
  """{n_expert, top_k, tokens: {layer: [ids of each token]}} from an MCT1 trace. ValueError on another format."""
  b = pathlib.Path(path).read_bytes()
  if b[:4] != MAGIC:
    raise ValueError(f"{path}: not an MoE cache trace (no {MAGIC.decode()} header)")
  n_layer, k, n_group = struct.unpack_from("<3I", b, 4)
  off, n_expert = 16, 0
  for _ in range(n_group):
    _dev, ne, nl = struct.unpack_from("<3I", b, off)
    n_expert = max(n_expert, ne)
    off += 12 + 4 * nl + 16 + 24
    (nt,) = struct.unpack_from("<I", b, off)
    off += 4 + 8 * nt
  tokens: dict[int, list[list[int]]] = {}
  while off + 12 <= len(b):
    il, used, n = struct.unpack_from("<3i", b, off)
    off += 12
    if used <= 0 or n % used or off + 4 * n > len(b):
      raise ValueError(f"{path}: a truncated or malformed trace record at byte {off - 12}")
    ids = struct.unpack_from(f"<{n}i", b, off)
    off += 4 * n
    tokens.setdefault(il, []).extend(list(ids[i:i + used]) for i in range(0, n, used))
  if off != len(b) or not tokens:
    raise ValueError(f"{path}: a truncated or empty trace ({len(tokens)} layers)")
  return {"n_expert": n_expert, "top_k": k, "n_layer": n_layer, "tokens": tokens}


NUMBERINGS = {  # data/routing_adapters.json llama.cpp.loops[arch].numbering (its source there): slot s -> (block, visit; None: not looped)
  "blocks_then_passes": lambda lp, s, n=0: (s, 0 if lp["start"] <= s < lp["end"] else None) if s < (n := lp["blocks"]) else
                        (lp["start"] + (s - n) % (lp["end"] - lp["start"]), 1 + (s - n) // (lp["end"] - lp["start"]))}


def visits(loop:dict[str, Any], n_layer:int) -> Any:
  """A trace layer (a cache slot) -> (block, visit) by the numbering the header's architecture's row names. Refused for a
  numbering this adapter does not have or a trace whose slots are not the loop's, blocks + (count - 1) x (end - start)."""
  from boltbeam.core.refused import Refused
  if (how := NUMBERINGS.get(loop.get("numbering"))) is None:
    raise Refused(f"the llama.cpp adapter has no slot numbering {loop.get('numbering')!r} (it has: {', '.join(NUMBERINGS)})")
  if n_layer != (want := loop["blocks"] + (loop["end"] - loop["start"]) * (loop["count"] - 1)):
    raise Refused(f"the trace has {n_layer} layer slots and the header's loop (blocks {loop['start']}-{loop['end'] - 1} of {loop['blocks']}, {loop['count']} passes) makes {want}: a trace of another model or loop")
  return lambda s: how(loop, s)


def profile(path:str | pathlib.Path, model:dict[str, Any], *, corpus:str, tokens:int | None = None, n_expert:int | None = None,
            loop:dict[str, int] | None = None) -> dict[str, Any]:
  """The trace as a profile: each layer's first `tokens` tokens (the whole trace without it), in the text's order (a
  lookup is a batch of consecutive tokens). n_expert: the trace states its own. loop: the header's (workflow/routing), a record a visit."""
  from boltbeam.roofline import routing_profile as rp
  t = read_trace(path)
  sel = {il: rows[:tokens] if tokens else rows for il, rows in t["tokens"].items()}
  return rp.record(rp.layers_from(sel, visits(loop, t["n_layer"]) if loop else None, ordered=True), model=model, n_expert=t["n_expert"],
                   source={"engine": "llama.cpp", "how": "LLAMA_MOE_CACHE_TRACE (src/llama-moe-cache.cpp), the real-text prefill driver at -ub 32",
                           "phase": "prefill", "corpus": corpus, "file": str(path), **({"loop": loop} if loop else {})})


def capture(model:str, out:pathlib.Path, *, tokens:int, ident:dict[str, Any], corpus:pathlib.Path, build:str | None = None,
            port:int = 0, loop:dict[str, int] | None = None) -> dict[str, Any]:
  """Run the real-text prefill driver once with the trace on and read it. build: any program of the build, taken as its llama-server (default: as screen finds it)."""
  from boltbeam.collectors import engine_common as ec, llama_server_decode as lsd
  server = lsd.server(build)  # the build tune uses: the one resolver
  if not server:
    raise FileNotFoundError(f"no llama-server found ({lsd.WHERE}); pass --build")
  out.mkdir(parents=True, exist_ok=True)
  trace = out / "moe-cache-trace.bin"
  trace.unlink(missing_ok=True)
  from boltbeam.workflow.tune_vllm import gpu_memory
  ub = ubatch(model, gpu_memory(every=True).get("free"))  # the cache is split over every GPU like the layers
  flags = ["-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cache_mib(model, ub)), "-b", str(ub), "-ub", str(ub), "--no-warmup"]
  import json
  argv = [sys.executable, str(lsd.DRIVER), "--server", server, "--model", str(pathlib.Path(model).absolute()), "--port", str(port),
          "--ctx-size", str(tokens + lsd.HEADROOM), "--contexts", str(tokens), "--reps", "0", "--flags", json.dumps(flags),
          "--log", str(out / "server.log"), "--prefill", "--corpus", str(corpus)]
  ec.run_driver(argv, env={"LLAMA_MOE_CACHE_TRACE": str(trace)}, log=out / "driver.log")
  return profile(trace, ident, corpus=corpus.name, tokens=tokens, loop=loop)
