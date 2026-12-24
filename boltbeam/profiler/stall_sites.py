"""Where a kernel's stalls sit, by code site, and the most a fix of one site can save: read before ranking a site fix.

    rule       an estimate for fixing a code site may not exceed that site's measured share of the kernel's warp-stall
               samples x the kernel's time (site_ceiling), and the site must hold samples at all. 2026-11-23 (gen8): a fix
               of 24 local-memory round trips after ark_down_c2r4u5's main loop was estimated at 0.4-0.6 us a call; the
               site held 1.7% of the samples (0.15 us of 8.9), the loop 85.5% (long scoreboard on its weight loads); the
               built fix was 4% slower. The ceiling is an upper bound, not a prediction: a change can also move the time
               of the site that owns it (there: the compiler issued fewer loads ahead in the loop), so a fix that touches
               code outside its site is checked for a schedule change in the loop as well.
    samples    one launch is a list of (pc, samples, {stall reason: samples}): pc an offset from the kernel's first
               instruction, samples the warp-stall samples at it (issued or not). A vendor adapter makes them
               (profiler/importers/ncu_source.py: Nsight Compute's source page).
    sites      named PC ranges [lo, hi): from the code's own loops (loops(): a branch back to an earlier pc closes a
               loop; overlapping loops are one; a branch back from past the code's exit is not a loop but an out-of-line
               block, and is refused rather than guessed) cut into prologue, loop (loop_N), between_N, epilogue; and any
               range a fix names (0xcc0-0xfc0), inside the code and under a name of its own. Never guessed from a name.
    share      a site's samples / the launch's samples, per launch; the record keeps mean, min and max over launches.
    ceiling    per launch share x that launch's duration; ceiling_us is the largest over the launches (the bound holds
               for every launch measured). The record's durations are the profiler's (often at a locked clock: then
               longer than the engine's); site_ceiling(kernel_us=) puts the live per-call time in (the kernel ledger's)
               at the largest share. A step's ceiling is that x the calls a step, and no more than the kernel's
               critical-path ceiling a step when given (collectors/critical_path: a kernel off the device's critical path
               saves nothing however its sites change).
    cap        cap(estimate_ms_step, ceiling): the estimate when within the ceiling, else the ceiling, labelled "capped"
               with both figures. Never silent: the record says which.
Engine-blind: no kernel, engine or vendor is named here; samples and ranges come in as numbers."""
from __future__ import annotations

import collections, math, statistics
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "boltbeam.stall_sites.v1"
CAPPED = "capped"


def _pos(x:Any, what:str) -> float:
  if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
    raise ValueError(f"{what} is a number above 0, not {x!r}")
  return float(x)


def parse_range(word:str) -> tuple[int, int]:
  """'0xcc0-0xfc0' (or decimal) -> (lo, hi), hi exclusive and above lo."""
  try:
    lo, hi = (int(x, 0) for x in str(word).strip().split("-"))
  except ValueError:
    raise ValueError(f"a site range is LO-HI (0xcc0-0xfc0), not {word!r}") from None
  if not 0 <= lo < hi:
    raise ValueError(f"site range {word}: its end is not above its start")
  return lo, hi


def loops(branches:Iterable[tuple[int, int]], size:int, exit_pc:int | None = None) -> list[tuple[int, int]]:
  """The code's loops as [lo, hi) from its branches (pc, target): a branch back to an earlier pc closes a loop from the
  target to just past the branch (size: one instruction's bytes). A branch to itself is a trap, not a loop. Overlapping
  or nested loops are one range. A branch back from past exit_pc (the first unconditional exit) is refused."""
  spans = []
  for pc, t in branches:
    if 0 <= t < pc:
      if exit_pc is not None and pc > exit_pc:
        raise ValueError(f"a branch back from {pc:#x}, past the exit at {exit_pc:#x}: an out-of-line block, not a loop; name the sites with ranges")
      spans.append((t, pc + size))
  out: list[list[int]] = []
  for lo, hi in sorted(spans):
    if out and lo < out[-1][1]:
      out[-1][1] = max(out[-1][1], hi)
    else:
      out.append([lo, hi])
  return [(a, b) for a, b in out]


def code_sites(loop_ranges:Sequence[tuple[int, int]], end:int) -> dict[str, tuple[int, int]]:
  """Name the ranges the loops cut the code [0, end) into: prologue, loop (loop_1.. with more than one), between_N,
  epilogue; with no loop the whole code is `body`. Empty ranges are left out."""
  if not loop_ranges:
    return {"body": (0, end)}
  many, out, at = len(loop_ranges) > 1, {}, 0
  for i, (lo, hi) in enumerate(loop_ranges, 1):
    if lo > at:
      out["prologue" if i == 1 else f"between_{i - 1}"] = (at, lo)
    out[f"loop_{i}" if many else "loop"], at = (lo, hi), hi
  if end > at:
    out["epilogue"] = (at, end)
  return out


def shares(launches:Sequence[Sequence[tuple]], durations_us:Sequence[float], sites:Mapping[str, tuple[int, int]],
           *, kernel:str, source:str = "") -> dict[str, Any]:
  """The record: per site its share of the stall samples (mean, min, max over launches), its samples, its top reasons,
  and its ceiling (per launch share x duration, the largest). One duration per launch, in the same order."""
  if not launches or len(launches) != len(durations_us):
    raise ValueError(f"{len(launches)} launches of samples and {len(durations_us)} durations: one duration a launch")
  for i, d in enumerate(durations_us):
    _pos(d, f"launch {i}'s duration, us,")
  totals = [sum(s[1] for s in l) for l in launches]
  if 0 in totals:
    raise ValueError(f"launch {totals.index(0)} has no stall samples: nothing says where its time is")
  rec = {}
  for name, (lo, hi) in sites.items():
    inside = [[s for s in l if lo <= s[0] < hi] for l in launches]
    sh = [sum(s[1] for s in x) / t for x, t in zip(inside, totals)]
    reasons = collections.Counter()
    for s in (s for x in inside for s in x):
      reasons.update(s[2])
    rsum = sum(reasons.values()) or 1
    rec[name] = {"range": [lo, hi], "samples": sum(s[1] for x in inside for s in x), "share": statistics.fmean(sh), "share_min": min(sh), "share_max": max(sh),
                 "top_reasons": [[k, round(v / rsum, 4)] for k, v in reasons.most_common(3) if v > 0],
                 "ceiling_us": max(x * d for x, d in zip(sh, durations_us))}
  return {"schema": SCHEMA, "kernel": kernel, "source": source, "launches": len(launches), "samples": totals, "duration_us": list(durations_us), "sites": rec}


def site_ceiling(record:Mapping[str, Any], site:str, calls_per_step:float | None = None, critical_path_ms_step:float | None = None,
                 kernel_us:float | None = None) -> dict[str, Any]:
  """The most fixing `site` can save: us a call (the record's, or kernel_us x the site's largest share), and with
  calls_per_step ms a step (no more than the kernel's critical-path ceiling a step when given)."""
  if record.get("schema") != SCHEMA:
    raise ValueError(f"not a stall-sites record ({SCHEMA})")
  if site not in record["sites"]:
    raise ValueError(f"{record['kernel']} has no site {site!r} in this record (sites: {', '.join(record['sites'])}): measure the site the fix touches")
  s = record["sites"][site]
  per_call = s["share_max"] * _pos(kernel_us, "the kernel's time a call, us,") if kernel_us is not None else s["ceiling_us"]
  out = {"kernel": record["kernel"], "site": site, "range": s["range"], "samples": s["samples"], "share": s["share"], "share_max": s["share_max"],
         "ceiling_us_call": per_call, "time": "live" if kernel_us is not None else "profiler"}
  if calls_per_step is not None:
    step = per_call * _pos(calls_per_step, "calls a step") / 1e3
    if critical_path_ms_step is not None:
      step = min(step, _pos(critical_path_ms_step, "the critical-path ceiling a step") if critical_path_ms_step else 0.0)
      out["critical_path_ms_step"] = critical_path_ms_step
    out |= {"calls_per_step": calls_per_step, "ceiling_ms_step": step}
  return out


def cap(estimate_ms_step:float, ceiling:Mapping[str, Any]) -> dict[str, Any]:
  """An estimate a step held to its site's ceiling a step (site_ceiling() with calls_per_step): the estimate when
  within it, else the ceiling, labelled capped."""
  if "ceiling_ms_step" not in ceiling:
    raise ValueError("a ms-a-step estimate is held to a ceiling a step: give the calls a step")
  c = ceiling["ceiling_ms_step"]
  over = estimate_ms_step > c
  return {"estimate": estimate_ms_step, "ceiling": c, "used": c if over else estimate_ms_step, "capped": over,
          "label": (f"{CAPPED}: {estimate_ms_step:g} > {c:g} ms a step = {ceiling['site']}'s largest share of {ceiling['kernel']}'s stall samples "
                    f"({ceiling['share_max']:.1%}) x its {ceiling['time']} time x calls" if over else f"within the {ceiling['site']} ceiling {c:g} ms a step")}


def lines(record:Mapping[str, Any]) -> list[str]:
  """The record as a table: site, range, share (min-max), ceiling us a call, top reasons."""
  out = [f"{record['kernel']}: {record['launches']} launches, duration {min(record['duration_us']):.2f}-{max(record['duration_us']):.2f} us, "
         f"samples {', '.join(str(int(s)) for s in record['samples'])}"]
  for n, s in record["sites"].items():
    out.append(f"  {n:12s} {s['range'][0]:#06x}-{s['range'][1]:#06x}  share {s['share']:6.1%} ({s['share_min']:.1%}-{s['share_max']:.1%})  "
               f"ceiling {s['ceiling_us']:.3f} us/call  " + ", ".join(f"{k} {v:.0%}" for k, v in s["top_reasons"]))
  return out
