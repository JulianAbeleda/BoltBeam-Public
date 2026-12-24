"""Read-only GPU memory speed of one NVIDIA or AMD GPU, with a small native kernel through BoltBeam's CUDA or HIP
bridge. The read kernels are plain CUDA C, which hipcc compiles unchanged; the bridge decides the toolchain, and the
result names the API it ran on (cuda_read_bandwidth or hip_read_bandwidth), never one for the other.

    python -m boltbeam.collectors.read_bandwidth --backend CUDA|AMD [--device N] [--gib 1] [--reps 10]

Decode reads the weights once per token, so the speed limit needs the READ rate. tinygrad's sum reaches only about
22% of a 5090's bandwidth (382 GB/s against about 1,700), so it is no measure of bandwidth. This kernel reads a
buffer of at least 1 GiB with 16-byte vector loads in a grid-stride loop and writes one value per block. The kernel
is compiled at run time by the bridge (nvcc or hipcc, cached) and each launch is
timed between the runtime's events there; the launches run through the one loop (collectors/kernel_timer.py samples) and
this probe keeps the best of N per launch shape, the rule metal_bandwidth.py and the targets registry use for every
measured bandwidth.

The bridge is the caller's, opened on the card the scan found (workflow/chips._probes); each vendor's matrix probe
is its own (the vendor row's compute module). The driver's device facts come from the bridge's facts().
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from typing import Any

from boltbeam.collectors.kernel_timer import bridge_for, samples
from boltbeam.core.refused import owner_import   # owner tooling (exp only), refused by name where absent

CUDA_SRC = r"""
extern "C" __global__ void readsum(const int4* __restrict__ a, unsigned long long n4, float* out) {
  int acc = 0;
  for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n4;
       i += (unsigned long long)gridDim.x * blockDim.x) {
    int4 v = a[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  __shared__ int s[1024];
  s[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    int r = 0;
    for (int k = 0; k < blockDim.x; k++) r ^= s[k];
    out[blockIdx.x] = (float)r;  // one write per block, so nothing is optimised away
  }
}
// one block per contiguous chunk and a grid that covers the buffer once, no grid-stride loop: the shape of a
// matrix-vector kernel that gives each block its own rows. W is the load width (int: 4 bytes, int4: 16 bytes).
#define CHUNK(NAME, W, FOLD) extern "C" __global__ void NAME(const W* __restrict__ a, unsigned long long n, \
    unsigned int per_block, float* out) { \
  int acc = 0; \
  unsigned long long i0 = (unsigned long long)blockIdx.x * per_block; \
  for (unsigned int j = threadIdx.x; j < per_block && i0 + j < n; j += blockDim.x) { W v = a[i0 + j]; acc ^= FOLD; } \
  if (acc == 0x7fffffff) out[blockIdx.x] = (float)acc;  /* a write the compiler cannot rule out, so every load stays */ \
}
CHUNK(readchunk4, int, v)
CHUNK(readchunk16, int4, v.x ^ v.y ^ v.z ^ v.w)
// the working-set sweep: the first n4 16-byte words read `passes` times in one launch, so a set that fits a cache is
// read from it (one launch's fixed cost spread over many reads); and the same reads from shared memory (LDS)
// a power-of-two set of n4 words: every thread of the whole grid reads in every pass (a set smaller than the grid is read
// by all of it, wrapped by the mask), at an index rotated by the pass, so no load repeats across passes or can be hoisted
extern "C" __global__ void readpasses(const int4* __restrict__ a, unsigned long long n4, unsigned int passes, float* out) {
  int acc = 0;
  const unsigned long long step = (unsigned long long)gridDim.x * blockDim.x, span = n4 > step ? n4 : step, mask = n4 - 1;
  for (unsigned int p = 0; p < passes; p++)
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < span; i += step) {
      int4 v = a[(i + p * 131ull) & mask]; acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  if (acc == 0x7fffffff) out[blockIdx.x] = (float)acc;
}
extern "C" __global__ void ldsread(const int4* __restrict__ a, unsigned int passes, float* out) {
  __shared__ int4 s[1024];
  for (int k = threadIdx.x; k < 1024; k += blockDim.x) s[k] = a[k];   // values the compiler cannot see
  __syncthreads();
  int acc = 0;
  for (unsigned int p = 0; p < passes; p++) { int4 v = s[(threadIdx.x + p * 33u) & 1023u]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x7fffffff) out[blockIdx.x] = (float)acc;
}
"""
READ_SHAPES = ((256, 4), (256, 8), (256, 16), (512, 4), (512, 8), (1024, 2), (1024, 4))  # threads, blocks per SM
# threads, bytes per block, load bytes: one block per chunk, the grid covers the buffer (a launch shape, not a model rule)
CHUNK_SHAPES = ((128, 1024, 16), (128, 4096, 4), (128, 4096, 16), (256, 4096, 4), (256, 16384, 16), (512, 65536, 16))
# the working-set sweep (a launch shape and a ladder, not a chip fact): power-of-two sets from 1 MiB to 1 GiB, each read in
# one launch until about SWEEP_LAUNCH_BYTES have been read; the LDS read LDS_LAUNCH_BYTES a launch. The grid's words (threads
# x blocks x 16 bytes) stay at or under the smallest set, so every thread reads words of its own: a set no unit shares is read
# from the shared caches (L2, a last level), never from a unit's own first-level caches, which no roofline tier is
SWEEP_BYTES = tuple(1 << k for k in range(20, 31))
SWEEP_LAUNCH_BYTES = 1 << 31
LDS_LAUNCH_BYTES = 1 << 34
SWEEP_SHAPE = (256, 4)  # threads, blocks per unit
SWEEP_METHOD = ("BoltBeam read_bandwidth ws_sweep: native {api} reads of the first N bytes of one buffer, passes in one launch until "
                "about {launch} MiB were read, N a power of two from 1 MiB to 1 GiB (every thread its own words), best of {reps} a size, the launch's fixed cost (an empty "
                "launch) removed; LDS: each block reading its shared memory the same way")
METHOD = ("BoltBeam read_bandwidth: native {api} read-only kernels over {gib} GiB, a grid-stride loop of 16-byte loads and one "
          "block per contiguous chunk, best of {reps} per launch shape, the launch's fixed cost (the best "
          "shape over half the buffer) removed")
SUSTAIN_S = 5.0  # about the length of a decode capture
FACT_KEYS = ("sm_count", "shared_mem_per_sm_bytes", "l2_cache_bytes", "clock_khz", "memory_clock_khz", "memory_bus_bits",
             "total_global_mem_bytes")


def plausibility(cold:float, shapes:list[float], sustained:float | None) -> dict[str, Any]:
  """The chip's read ceiling from one probe run. The ceiling is roofline_ceiling.resolve_achieved_ceiling's pick between
  the cold burst and the sustained series (sustained when the clocks ramp or throttle, the larger when flat).
  shape_spread is how much the launch shape matters and drift the cold to sustained difference: data to read, not the
  figure's uncertainty, which only repeated runs measure (repeated)."""
  from boltbeam.roofline.roofline_ceiling import resolve_achieved_ceiling
  res = resolve_achieved_ceiling(cold_samples=[cold], sustained_samples=[sustained] if sustained else None)
  drift = abs(sustained - cold) / sustained if sustained else 0.0
  return {"read_gbs": res.achieved_gbs, "regime": res.regime, "cold_gbs": cold, "sustained_gbs": sustained,
          "shape_spread": spread(shapes), "drift": round(drift, 4)}


def spread(xs:list[float]) -> float | None:
  """(max - min) / max, or None for no values."""
  return round((max(xs) - min(xs)) / max(xs), 4) if xs else None


def repeated(runs:list[dict[str, Any]], value:str, shape_value:str) -> dict[str, Any]:
  """Whole probe runs as one figure: the best run. Its uncertainty is the spread of the runs' figures, each taken at
  its run's best launch shape, (max - min) / max with no floor; one run has none. shape_spread, the spread over every
  run's launch shapes, is how much the shape matters: data only, no guard reads it. A failed path stays as it is."""
  if not all(r.get(value) for r in runs):
    return runs[0]
  xs = [r[value] for r in runs]
  return {**max(runs, key=lambda r: r[value]), "runs": len(runs), "run_values": xs,
          "shape_spread": spread([s[shape_value] for r in runs for s in r.get("shapes", [])]),
          **({"uncertainty": spread(xs)} if len(xs) > 1 else {})}


def repeated_paths(runs:list[dict[str, Any]]) -> dict[str, Any]:
  """Whole matrix-probe runs as one result: each path's best run, its uncertainty the runs' spread (repeated)."""
  if not runs[0].get("paths"):
    return runs[0]
  return {**runs[0], "runs": len(runs), "paths": [repeated([r["paths"][i] for r in runs], "tops", "tops")
                                                  for i in range(len(runs[0]["paths"]))]}


def parallel_units(facts:dict[str, Any]) -> int:
  """How many units a grid is spread over, as the bridge's driver counts them: CUDA's SMs, HIP's multiprocessors
  (work-group processors on RDNA). It sizes launch grids only; it is not a compute-unit count."""
  return facts.get("sm_count") or facts.get("multiprocessor_count") or 1


def measure_read_gbs(device:int, *, bridge, gib:int = 1, reps:int = 10, sustain_s:float = SUSTAIN_S) -> dict[str, Any]:
  """Read bandwidth of one GPU through its bridge: best of `reps` per launch shape, then the best shape back to back
  for sustain_s."""
  lib = bridge.library(CUDA_SRC)
  pso = {k: bridge.pipeline(lib, k)["pso"] for k in ("readsum", "readchunk4", "readchunk16")}
  sms = parallel_units(bridge.facts())
  nbytes = (gib << 30) // 16 * 16
  a, out = bridge.buffer(length=nbytes), bridge.buffer(length=max(1024 * 64 * sms, nbytes // min(c for _, c, _ in CHUNK_SHAPES)) * 4)
  sized = lambda size: ([({"threads": t, "blocks": per_sm * sms}, "readsum", [a, struct.pack("<Q", size // 16), out])  # noqa: E731
                         for t, per_sm in READ_SHAPES] +  # every launch shape over the buffer's first `size` bytes
                        [({"threads": t, "blocks": -(-size // c), "chunk_bytes": c, "load_bytes": w}, f"readchunk{w}",
                          [a, struct.pack("<Q", size // w), struct.pack("<I", c // w), out]) for t, c, w in CHUNK_SHAPES])
  shapes = sized(nbytes)
  def go(shape):
    meta, name, args = shape
    return bridge.dispatch(pso[name], args, (meta["blocks"], 1, 1), (meta["threads"], 1, 1))
  rows = []
  for shape in shapes:
    best = min(samples(lambda: go(shape), warmups=1, count=reps))  # the one loop; a bandwidth keeps its best launch
    rows.append({**shape[0], "best_ms": best / 1000.0, "gbs": nbytes / (best * 1e-6) / 1e9})
  i = max(range(len(rows)), key=lambda k: rows[k]["gbs"])
  best = rows[i]
  # a launch timed between events carries a fixed cost no read pays (about 16 us on an R9700, 1% of a 1 GiB read):
  # the best shape over half the buffer gives it, 2 * half - whole, the least of three so its noise can only lower
  # the rate; a cost that is not under half the whole launch is no fixed cost (a read's time grows with its bytes)
  timed, half = (lambda s: min(samples(lambda: go(s), warmups=1, count=reps))), sized(nbytes // 2)[i]  # noqa: E731
  whole = timed(shapes[i])
  fixed_us = min(2 * timed(half) - whole for _ in range(3))
  fixed_us = fixed_us if 0 < fixed_us < whole / 2 else 0.0
  for r in rows:
    r["gbs"] = nbytes / ((r["best_ms"] * 1000.0 - fixed_us) * 1e-6) / 1e9
  # sustained: the best shape back to back for sustain_s seconds, as a decode reads (the clocks settle under load)
  series, done = [], 0.0
  while not series or done < sustain_s * 1e6:  # at least one launch, then until the seconds are up
    us = go(shapes[i])
    series.append(nbytes / ((us - fixed_us) * 1e-6) / 1e9)
    done += us
  result = {"device": device, "name": bridge.name, "bytes": nbytes, "reps": reps, "shapes": rows,
            "launch_fixed_us": round(fixed_us, 2), "best_shape": shapes[i][0],
            "sustained": {"seconds": done / 1e6, "launches": len(series), "best_gbs": round(max(series), 1),
                          "mean_gbs": round(sum(series) / len(series), 1), "min_gbs": round(min(series), 1)}}
  result.update(plausibility(round(best["gbs"], 1), [r["gbs"] for r in rows], result["sustained"]["best_gbs"]))
  api = bridge.API
  result.update(schema=f"boltbeam.{api.lower()}_read_bandwidth.v1", method=METHOD.format(api=api, gib=gib, reps=reps) +
                f"; then the best shape back to back for {sustain_s:.0f} s (sustained)")
  return result


def measure_ws_sweep(device:int, *, bridge, reps:int = 5) -> dict[str, Any]:
  """The read rate at each working-set size (boltbeam.ws_sweep_samples.v1, what memory/mem_hierarchy.classify_ws_sweep
  reads): a set a cache holds is read from it, so the curve's plateaus are the hierarchy's tiers; and the LDS rate."""
  lib = bridge.library(CUDA_SRC)
  pso = {k: bridge.pipeline(lib, k)["pso"] for k in ("readpasses", "ldsread")}
  units, (threads, per_unit) = parallel_units(bridge.facts()), SWEEP_SHAPE
  grid, block = (per_unit * units, 1, 1), (threads, 1, 1)
  a, out = bridge.buffer(length=max(SWEEP_BYTES)), bridge.buffer(length=per_unit * units * 4)
  run = lambda name, args: list(samples(lambda: bridge.dispatch(pso[name], args, grid, block), warmups=1, count=reps))  # noqa: E731
  fixed_us = min(run("readpasses", [a, struct.pack("<Q", 0), struct.pack("<I", 1), out]))   # an empty launch: its fixed cost
  points = []
  if grid[0] * threads * 16 > min(SWEEP_BYTES):   # units shared words: the smallest set would be read from their own caches
    raise RuntimeError(f"{units} units of {per_unit} x {threads} threads read more than the smallest set ({min(SWEEP_BYTES)} bytes) a pass")
  for size in SWEEP_BYTES:
    read = size
    passes = max(1, SWEEP_LAUNCH_BYTES // read)
    got = run("readpasses", [a, struct.pack("<Q", size // 16), struct.pack("<I", passes), out])
    points.append({"bytes": size, "mode": "bandwidth", "traffic": "read", "passes": passes,
                   "sustained_gbs": [round(read * passes / max(us - fixed_us, 1e-3) / 1e3, 1) for us in got]})
  lds_passes = LDS_LAUNCH_BYTES // (grid[0] * threads * 16)
  lds = [round(grid[0] * threads * 16 * lds_passes / max(us - fixed_us, 1e-3) / 1e3, 1) for us in run("ldsread", [a, struct.pack("<I", lds_passes), out])]
  return {"schema": "boltbeam.ws_sweep_samples.v1", "device": device, "name": bridge.name, "points": points,
          "lds_probe": {"sustained_gbs": lds, "passes": lds_passes}, "launch_fixed_us": round(fixed_us, 2),
          "method": SWEEP_METHOD.format(api=bridge.API, launch=SWEEP_LAUNCH_BYTES >> 20, reps=reps)}


def measure_dispatch(device:int, *, bridge, reps:int, runs:int) -> dict:
  """Marginal device cost of one empty graph node. Fit a separate intercept for graph entry and event overhead."""
  import math, statistics
  if bridge.API!="CUDA" or min(reps,runs)<3:
    raise ValueError("graph dispatch needs CUDA and at least three runs and repeats")
  facts=bridge.facts()
  if facts.get("compute_capability_major",0)<9: raise ValueError("graph dispatch PDL requires compute capability >= 9")
  module=bridge.library(r"""
extern "C" __global__ void serial() {}
extern "C" __global__ void dependent() { asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;"); }
extern "C" __global__ void independent() { asm volatile("griddepcontrol.launch_dependents; griddepcontrol.wait;"); }
""")
  counts=(64,256,1024,2048)
  result={}
  for mode in ("serial","dependent","independent"):
    launch=("kernel",bridge.pipeline(module,mode)["pso"],[],(1,1,1),(1,1,1),0,mode!="serial")
    fits=[]
    for turn in range(runs):
      readings={}
      for n in (counts if turn%2==0 else counts[::-1]):
        graph=bridge.graph([launch]*n)
        try: readings[n]=samples(lambda:bridge.replay(graph),warmups=3,count=reps)
        finally: bridge.release_graph(graph)
      if any(not math.isfinite(x) or x<=0 for xs in readings.values() for x in xs): raise ValueError("bad graph event duration")
      medians=[statistics.median(readings[n]) for n in counts]
      slope,offset=statistics.linear_regression(counts,medians)
      if slope<=0: raise ValueError("nonpositive graph dispatch slope")
      fits.append(dict(samples_us=readings,slope_us=slope,intercept_us=offset,
                       residuals_us=[m-offset-slope*n for n,m in zip(counts,medians)]))
    slopes=[fit["slope_us"] for fit in fits]
    result[mode]=dict(value_us=statistics.median(slopes),uncertainty=spread(slopes),fits=fits)
  return dict(schema="boltbeam.cuda_graph_dispatch.v1",device=device,facts=facts,counts=counts,modes=result,
              method="One thread, one block. Median slope of per-run OLS fits on median CUDA event durations vs nodes. "
                     "Serial, PDL wait then trigger, PDL trigger then wait. Uncertainty = relative run spread, not a CI. "
                     "Device service estimate only, not additive exposed time or a bound on concurrent branches.")


def measure_l2(device:int, *, bridge, reps:int, chains=()) -> dict:
  """CUDA effective read rates and paired graph costs. No hit rate is inferred from time."""
  import statistics
  if bridge.API != "CUDA" or reps < 3: raise ValueError("L2 needs CUDA and at least three samples")
  facts = bridge.facts()
  cap = facts.get("l2_cache_bytes")
  if not cap: raise ValueError("missing driver L2 capacity")
  lib = bridge.library(L2_SRC)
  read, hint = [bridge.pipeline(lib, name)["pso"] for name in ("readcg","hint")]
  block = (256,1,1)
  step = block[0]*16
  grid = (parallel_units(facts)*4,1,1)
  a,b,out = (bridge.buffer(length=n) for n in (cap*4,cap*4,grid[0]*4))
  def launch(ptr,n,fn=read):
    return ("kernel",fn,[ptr,struct.pack("<Q",n//16),out],grid,block,0,False)
  def run(*seq, before=None):
    graph = bridge.graph(list(seq))
    try: return samples(lambda:bridge.replay(graph),warmups=2,count=reps,before=before)
    finally: bridge.release_graph(graph)
  def size(k): return max(1,cap*k//16//step)*step
  def stats(us):
    if min(us)<=0: raise RuntimeError("invalid event duration")
    return {"median_us":statistics.median(us),"samples_us":us}
  def read_us(ptr,length):
    _,fn,args,groups,threads,shared,_=launch(ptr,length)
    return bridge.dispatch(fn,args,groups,threads,shared)
  def flush(): read_us(b,size(64))
  if chains:
    return dict(device=device,facts=facts,chains=chain_reuse(chains,cap,bridge,a,flush,launch,run))
  sweep=[]
  for n in sorted({size(k) for k in (2,4,8,12,14,15,16,17,18,20,24,32,64)}):
    times=run(*([launch(a,n)]*8))
    rates=[n*8/t/1000 for t in times]
    sweep.append({"bytes":n,"reads":8,**stats(times),"peak_gbs":max(rates),"median_gbs":statistics.median(rates)})
  n=size(8)
  pressure=launch(b,size(64))
  prime=launch(a,n)
  reuse=[]
  for intervening in (0,size(4),size(8),size(16),size(32)):
    prefix=[prime]+([launch(b,intervening)] if intervening else [])
    before,after=run(*prefix,before=flush),run(*prefix,prime,before=flush)
    reuse.append({"intervening_bytes":intervening,"prefix":stats(before),"with_read":stats(after),
                  "increment_us":statistics.median(after)-statistics.median(before)})
  prefetch={name:stats(run(pressure,*seq)) for name,seq in
            (("flush",[]),("read",[prime]),("hint",[launch(a,n,hint)]),("hint_read",[launch(a,n,hint),prime]))}
  policy = {}
  def prime_evict():
    read_us(a,n)
    read_us(b,size(32))
  with bridge.l2_policy(a,n) as (limits,set_window):
    policy.update(limits)
    policy["samples"]=[]
    for window in sorted({0,limits["valid_bytes"]//2,limits["valid_bytes"]}):
      set_window(window)
      prime_evict()
      policy["samples"].append({"window_bytes":window,**stats(samples(lambda:read_us(a,n),warmups=0,count=reps,before=prime_evict))})
  return {"schema":"boltbeam.cuda_l2.v1","device":device,"facts":facts,"grid":grid,"block":block,"sweep":sweep,
          "reuse_bytes":n,"graph_reuse":reuse,"prefetch":prefetch,"policy":policy,
          "method":"CUDA event time including graph overhead. Warm repeated 16-byte L1-bypass reads. Reuse is a difference of medians after a disjoint 4x capacity read before each timed graph. Prefetch includes a disjoint 4x capacity read."}


L2_SRC = r"""
extern "C" __global__ void readcg(const int4* a, unsigned long long n, unsigned* out) {
  unsigned v=0;
  for(unsigned long long i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
    int4 x=__ldcg(a+i); v^=x.x^x.y^x.z^x.w;
  }
  if(v==0xdeadbeefu) out[blockIdx.x]=v;
}
extern "C" __global__ void hint(const int4* a, unsigned long long n, unsigned* out) {
  for(unsigned long long i=(blockIdx.x*blockDim.x+threadIdx.x)*8ull;i<n;i+=blockDim.x*gridDim.x*8ull)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(a+i));
}
"""


# --latency: a dependent-load chase (each load's address is the value the load before it returned), so one load is in
# flight and the time a step is the load's latency. Lines of LATENCY_LINE bytes; the chain visits every line of a
# LATENCY_PAGE-byte page in a full-period LCG order (a power-of-two count, multiplier 1 mod 4, odd increment: Hull-Dobell)
# before it moves to the next page, so a step misses the caches without a TLB miss each step (a DRAM load as a streaming
# kernel sees it). Loads are ld.global.cg (L2, never L1). Timed in the kernel by %globaltimer (ns).
LATENCY_LINE, LATENCY_PAGE, LATENCY_STEPS = 128, 2 << 20, 1 << 16
LCG_A, LCG_C = 1664525, 1013904223
LATENCY_SRC = r"""
extern "C" __global__ void chase_init(unsigned* next, unsigned long long lines, unsigned page_lines) {
  for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < lines;
       i += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long page = i / page_lines, pages = lines / page_lines;
    unsigned j = (unsigned)(i % page_lines), f = (unsigned)((1664525ull * j + 1013904223ull) & (page_lines - 1));
    next[i * 32] = f == 0 ? (unsigned)(((page + 1) % pages) * page_lines) : (unsigned)(page * page_lines + f);
  }
}
// block 0 thread 0 chases; every other block streams `buf` with 16-byte L2 reads until the chase is done (flag[1]), so the
// chase runs under the load they put on DRAM (a cooperative launch: every block resident). One block: idle.
// the readers' buffer: distinct words (no zero pages, nothing a compressor could shrink)
extern "C" __global__ void fill(int4* buf, unsigned long long n4) {
  for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n4; i += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned h = (unsigned)(i * 2654435761ull) ^ (unsigned)(i >> 13);
    buf[i] = make_int4((int)h, (int)(h * 747796405u), (int)(h ^ 0x9e3779b9u), (int)(h + 2891336453u));
  }
}
// the chase starts at line `start` (where the run before it ended, out[1]), so consecutive runs walk new lines
extern "C" __global__ void chase(const unsigned* __restrict__ next, unsigned steps, unsigned start, unsigned long long* out,
                                 const int4* __restrict__ buf, unsigned long long n4, unsigned* flag) {
  volatile unsigned* vf = flag;
  if (blockIdx.x == 0) {
    if (threadIdx.x != 0) return;
    while (atomicAdd(flag, 0u) < gridDim.x - 1) {}
    unsigned j = start;
    for (unsigned s = 0; s < 64; s++) j = __ldcg(next + (unsigned long long)j * 32);   // the page's TLB entry
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
    for (unsigned s = 0; s < steps; s++) j = __ldcg(next + (unsigned long long)j * 32);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
    out[0] = t1 - t0; out[1] = j;
    __threadfence(); vf[1] = 1u;
    return;
  }
  unsigned long long r0, r1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r0) :: "memory");
  if (threadIdx.x == 0) atomicAdd(flag, 1u);
  const unsigned long long step = (unsigned long long)(gridDim.x - 1) * blockDim.x;
  unsigned long long i = (blockIdx.x - 1ull) * blockDim.x + threadIdx.x, n = 0;
  int acc = 0;
  while (vf[1] == 0u) {
    for (int r = 0; r < 16; r++) { int4 v = __ldcg(buf + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; i += step; if (i >= n4) i -= n4; }
    n += 16;
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r1) :: "memory");
  atomicAdd(out + 2, n * 16ull);
  if (threadIdx.x == 0) { atomicMin(out + 4, r0); atomicMax(out + 5, r1); }   // the readers' own window
  if (acc == 0x7fffffff) out[3] = (unsigned long long)acc;
}
"""
LATENCY_METHOD = ("BoltBeam read_bandwidth --latency: one thread chases dependent ld.global.cg loads through {lines} lines of "
                  "{line} B ({mib} MiB set), each {page_mib} MiB page's lines in a full-period LCG order before the next page "
                  "(no TLB miss a step), each run starting where the one before it ended (DRAM: no line read twice), {steps} steps timed by %globaltimer inside the kernel; ns a step. idle: the chase alone; "
                  "loaded: a cooperative launch whose other {readers} blocks x {threads} threads stream a separate {rmib} MiB "
                  "buffer with 16-byte L2 reads until the chase ends (their rate recorded: bytes over the readers' own %globaltimer window). The DRAM set is the smallest power of "
                  "two at least twice the driver's L2; the L2 set a quarter of the L2, rounded down to a power of two")


def chase_successor(i:int, lines:int, page_lines:int = LATENCY_PAGE // LATENCY_LINE) -> int:
  """The line chase_init points line i at (the kernel's formula, for tests and readers)."""
  page, j = divmod(i, page_lines)
  f = (LCG_A * j + LCG_C) & (page_lines - 1)
  return ((page + 1) % (lines // page_lines)) * page_lines if f == 0 else page * page_lines + f


def latency_sets(l2_bytes:int) -> dict[str, int]:
  """The chase's set sizes from the driver's L2 capacity: a DRAM set (>= 2 x L2) and an L2-resident set (<= L2 / 4)."""
  if not l2_bytes or l2_bytes < 4 * LATENCY_PAGE: raise ValueError(f"L2 capacity {l2_bytes!r}: a chase set cannot be sized")
  dram = 1 << (2 * l2_bytes - 1).bit_length()
  return {"l2": 1 << ((l2_bytes // 4).bit_length() - 1), "dram": dram}


def measure_latency(device:int, *, bridge, reps:int = 5, steps:int = LATENCY_STEPS, reader_blocks_per_sm:int = 4,
                    threads:int = 256) -> dict[str, Any]:
  """Load-to-use latency of one load (ns) on an L2-resident set and on a DRAM set, idle and (DRAM) under a full-chip
  streaming read. Points are boltbeam.ws_sweep_samples.v1 pointer_chase points (mem_hierarchy reads latency_ns); the
  loaded point's traffic is read_under_load, so a hierarchy curve (traffic read) never mixes it in. dram_latency_ns is
  the fact the targets registry records (its idle and loaded medians)."""
  import statistics
  if bridge.API != "CUDA" or reps < 3: raise ValueError("--latency needs CUDA and at least three samples")
  facts = bridge.facts()
  sets, units = latency_sets(facts.get("l2_cache_bytes")), parallel_units(facts)
  lib = bridge.library(LATENCY_SRC)
  init, fill, chase = (bridge.pipeline(lib, k)["pso"] for k in ("chase_init", "fill", "chase"))
  rbytes = 1 << 30
  nxt, buf, out, flag = (bridge.buffer(length=n) for n in (max(sets.values()), rbytes, 48, 8))
  bridge.dispatch(fill, [buf, struct.pack("<Q", rbytes // 16)], (units * 4, 1, 1), (256, 1, 1))
  at = [0]   # the line the next run starts from
  blocks_per_sm, _ = bridge.cooperative_limit(chase, threads, 0)
  readers = units * min(blocks_per_sm, reader_blocks_per_sm) - 1   # + the chase's block: the cooperative grid's limit
  if readers < units: raise ValueError(f"{blocks_per_sm} co-resident chase blocks an SM: no full-chip load")
  def run(set_bytes:int, grid:int) -> tuple[float, float]:
    bridge.write(out, bytes(32) + struct.pack("<QQ", (1 << 64) - 1, 0)); bridge.write(flag, bytes(8))
    args = [struct.pack("<Q", nxt), struct.pack("<I", steps), struct.pack("<I", at[0]), struct.pack("<Q", out), struct.pack("<Q", buf),
            struct.pack("<Q", rbytes // 16), struct.pack("<Q", flag)]
    us = bridge.cooperative_timed(chase, grid, threads, 0, args)
    ns, at[0], moved, _, r0, r1 = struct.unpack("<6Q", bridge.read(out, 48))
    if not ns or us <= 0: raise RuntimeError("chase: no time recorded")
    # both clocks kept: %globaltimer (the chase's ns) against the launch's CUDA event time, which bounds it from above
    return ns / steps, (moved / (r1 - r0) if grid > 1 else 0.0), ns / (us * 1e3)
  points, summary = [], {}
  for name, size in sorted(sets.items(), key=lambda kv: kv[1]):
    lines = size // LATENCY_LINE
    bridge.dispatch(init, [nxt, struct.pack("<Q", lines), struct.pack("<I", LATENCY_PAGE // LATENCY_LINE)], (units * 4, 1, 1), (256, 1, 1))
    at[0] = 0
    # discarded first: the clocks' ramp, and on the L2 set enough runs to walk the whole set once (it is then resident)
    warm = 1 if name == "dram" else 1 + -(-lines // steps)
    if name == "dram" and lines // steps < 2 * (reps + warm): raise ValueError(f"{lines} lines: {2 * (reps + warm)} runs of {steps} steps would revisit lines")
    for load, grid in (("idle", 1), ("loaded", 1 + readers)) if name == "dram" else (("idle", 1),):
      got = [run(size, grid) for _ in range(reps + warm)][warm:]
      lat = [round(x, 2) for x, _, _ in got]
      point = {"bytes": size, "kind": "pointer_chase", "mode": "pointer_chase", "set": name,
               "traffic": "read" if load == "idle" else "read_under_load", "latency_ns": lat,
               "timer_over_event": [round(c, 4) for _, _, c in got]}   # the chase's globaltimer span / the launch's event span (<= 1)
      if load == "loaded": point["reader_gbs"] = [round(g, 1) for _, g, _ in got]
      points.append(point)
      summary[f"{name}_{load}"] = statistics.median(lat)
  loaded = next(p for p in points if p["traffic"] == "read_under_load")
  return {"schema": "boltbeam.ws_sweep_samples.v1", "device": device, "name": bridge.name, "facts": facts, "points": points,
          "dram_latency_ns": {"idle": round(summary["dram_idle"], 1), "loaded": round(summary["dram_loaded"], 1),
                              "loaded_reader_gbs": round(statistics.median(loaded["reader_gbs"]), 1),
                              "idle_spread": spread(next(p for p in points if p["set"] == "dram" and p["traffic"] == "read")["latency_ns"]),
                              "loaded_spread": spread(loaded["latency_ns"])},
          "l2_latency_ns": round(summary["l2_idle"], 1),
          "method": LATENCY_METHOD.format(lines=sets["dram"] // LATENCY_LINE, line=LATENCY_LINE, mib=sets["dram"] >> 20,
                                          page_mib=LATENCY_PAGE >> 20, steps=steps, readers=readers, threads=threads, rmib=rbytes >> 20)}


def main(argv:list[str] | None = None) -> int:
  p = argparse.ArgumentParser(prog="python -m boltbeam.collectors.read_bandwidth")
  p.add_argument("--backend", required=True, help="the target backend whose bridge reads (CUDA, AMD)")
  p.add_argument("--device", type=int, default=0)
  p.add_argument("--gib", type=int, default=1)
  p.add_argument("--reps", type=int, default=10)
  p.add_argument("--runs", type=int, default=1, help="whole probe runs; the uncertainty is their spread at the best shape")
  group=p.add_mutually_exclusive_group()
  group.add_argument("--l2", action="store_true", help="CUDA cache capacity, graph reuse, prefetch and persisting-window sweep")
  p.add_argument("--cache-chain",action="append",help="With --l2: trace-diff handoff report with reuse_shapes (repeatable)")
  group.add_argument("--barrier",action="append",metavar="THREADS:SHARED[:BLOCKS]",help="Cooperative grid and atomic sync, default grid at common probe residency")
  group.add_argument("--graph-dispatch", action="store_true", help="Measure empty CUDA graph dispatch slopes, including PDL (requires --runs >= 3)")
  group.add_argument("--latency", action="store_true", help="CUDA load latency (ns): a dependent-load chase on an L2 set and a DRAM set, idle and under a full-chip read (the dram_latency_ns fact)")
  a = p.parse_args(argv)
  if a.cache_chain and (not a.l2 or a.runs!=1):p.error("cache chains need --l2 and one paired sweep")
  bridge = bridge_for(a.backend, device=a.device)
  try:
    if a.barrier:
      measure = owner_import("boltbeam.collectors.barriers", "measure")
      got=measure(bridge,a.barrier,a.reps,a.runs)
    elif a.graph_dispatch:
      got = measure_dispatch(a.device,bridge=bridge,reps=a.reps,runs=a.runs)
    elif a.latency:
      got = measure_latency(a.device, bridge=bridge, reps=a.reps)
    elif a.l2:
      got = {"runs":[measure_l2(a.device, bridge=bridge, reps=a.reps,chains=a.cache_chain) for _ in range(a.runs)]}
    else: got = repeated([measure_read_gbs(a.device, bridge=bridge, gib=a.gib, reps=a.reps) for _ in range(a.runs)], "read_gbs", "gbs")
  finally:
    bridge.close()
  sys.stdout.write(json.dumps(got, indent=1, sort_keys=True) + "\n")
  return 0


def chain_reuse(paths,cap,bridge,a,flushed,launch,run):
  """Matched cold control uses a different prime address, identical graph sizes."""
  import statistics, math
  from pathlib import Path
  from boltbeam.core.canonical import sha256_file
  scratch=bridge.buffer(length=cap*4)
  other=bridge.buffer(length=cap*4)
  pairs,results={},[]
  def pair(matrix,stage,pressure):
    key=(matrix,stage,pressure)
    if key not in pairs:
      if not 0<stage<=matrix<=cap*4 or sum(pressure)>cap*4:raise ValueError("cache span exceeds allocated buffers")
      ops=[]
      ptr=scratch
      for size in pressure:
        ops.append(launch(ptr,size))
        ptr+=size
      batches=[]
      for dst,control in ((a,other),(other,a)):
        batches.append([run(launch(src,stage),*ops,launch(dst,matrix),before=flushed) for src in (control,dst,dst,control)])
      if not all(us and all(0<t<math.inf for t in us) for group in batches for us in group):raise ValueError("invalid graph duration")
      def delta(i,j):return statistics.mean(statistics.median(batch[i])-statistics.median(batch[j]) for batch in batches)
      pairs[key]=dict(cold_first_us=delta(0,1),hot_first_us=delta(3,2),samples_us=batches)
    return pairs[key]
  for path in paths:
    digest=sha256_file(Path(path))
    data=json.loads(Path(path).read_bytes())
    if sha256_file(Path(path))!=digest:raise ValueError("changed handoff report")
    for band,window in data["windows"].items():
      chain=window["cache_chain"]
      shapes=chain["reuse_shapes"]
      if not math.isclose(sum(s["staged_bytes"] for s in shapes),chain["total"]["staged_bytes"]) or not shapes or sum(s["calls"] for s in shapes)!=chain["total"]["count"] or chain["steps"]<=0:raise ValueError("incomplete cache-chain shapes")
      rows=[]
      for s in shapes:
        matrix,n=s["matrix_bytes"],s["calls"]
        traffic=tuple(16*math.ceil(v/16) for v in s["traffic_bytes"])
        if (type(n)!=int or n<=0 or not 0<=s["staged_bytes"]<=matrix*n or matrix%16 or not traffic or min(traffic)<=0
            or len(traffic)+1!=len(chain["patterns"])):raise ValueError("invalid cache-chain geometry")
        stage=16*int(s["staged_bytes"]/n/16)
        if not stage:continue
        for label,pressure in (("immediate",()),("late",traffic[1:]),("early",traffic)):
          rows.append(dict(label=label,calls=n,matrix_bytes=int(matrix),stage_bytes=stage,pressure=pressure,**pair(int(matrix),stage,pressure)))
      totals={label:{order.removesuffix("_us"):sum(r[order]*r["calls"] for r in rows if r["label"]==label)/chain["steps"]/1000
                     for order in ("cold_first_us","hot_first_us")} for label in ("immediate","late","early")}
      results.append(dict(report=str(path),sha256=digest,band=band,steps=chain["steps"],rows=rows,weighted_ms=totals,
                          scope="Synthetic cg reads. Mean staged prefix per shape, cold minus warm averaged over swapped destination buffers. Early includes source traffic, late excludes it. No issue cost or session gain."))
  return results


if __name__ == "__main__":
  raise SystemExit(main())
