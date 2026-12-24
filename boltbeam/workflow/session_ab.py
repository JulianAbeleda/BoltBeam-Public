"""A session benchmark's analysis: identity, conditions, contamination, per-turn and per-band paired deltas, a table.

Everything is read from the record collectors/session_ab.py wrote; nothing here measures.

  identity        each arm's replies against the base arm's first valid run, turn by turn (sha256): "59/59". A
                  comparison is a speed claim only for the same work: a run of either arm whose replies are not N/N
                  the base's is refused, unless that arm is declared lossy (session-ab --lossy NAME=FILE: search/identity,
                  its evidence read, hashed and judged at the start; every run of the arm must have run the kernel
                  the evidence names: ran()), and then the declaration and its evidence stand next to the deltas. An
                  arm whose switches set GGML_ACTIVATION_POLICY below exact (data/formats.json activation_policy) is
                  never judged by reply identity: its level's criterion row (divergence against the self-noise pair,
                  then lossy-gate) stands next to the deltas instead; an exact arm keeps every gate here
  conditions      the arms' start conditions (GPU temperature, load, other programs' CPU, the clock time) compared
                  arm against base with Welch's test (95%, Bonferroni over conditions and arms) beyond each sensor's
                  step, and the power limit exactly; a
                  comparison whose conditions differ is refused, never averaged
  contamination   a turn is contaminated when other programs' CPU during it lies beyond the run's own outlier bound
                  (median + MAD sigma at a 5% family-wise level over every turn of the run); the clean deltas drop a
                  turn contaminated in either arm of a pair
  loops           a reply loops when it repeats itself (collectors/session_ab.repeat_share) more than any of the session's
                  own recorded replies at least as long does (loop_bound; a short reply repeats more of itself by its length alone): a loop is easy to draft, so its decode speed is not real
                  text's. The "no loop" band drops a warm turn that looped in any run of the two arms compared
  bands           the warm turns (turn 1 is cold, reported apart) cut into quartiles of their prompt depth
  deltas          arm less base, per pair (pair k = block k's run of each), mean and 95% t interval over the pairs
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import re
import statistics
from collections.abc import Mapping
from typing import Any

from boltbeam import formats
from boltbeam.collectors import session_ab as sab
from boltbeam.math.stats import MAD_SIGMA, bias_shift, mean_ci, median_ci, outlier_bound, welch_differs, wilson
from boltbeam.policy import list_gate
from boltbeam.search import identity as idn
from boltbeam.core.refused import owner_present, owner_rows   # owner tooling (exp only), refused by name where absent

METRICS = (("prefill_ms", "prefill ms"), ("ttft_ms", "TTFT ms"), ("pre_server_ms", "pre-server ms"),
           ("decode_tok_s", "decode tok/s"))
BANDS = 4  # depth quartiles of the warm turns
# (condition, step): the sensor's resolution (a GPU temperature is read in whole C, load1 in hundredths); start_s is
# the arm's start in seconds since the epoch (the clock time, safe across midnight)
CONDITIONS = (("temp_start_c", 1.0), ("load1_start", 0.01), ("start_s", 0.0))  # other programs' CPU: gate 5 by its effect (pair_contention)



def _k(a:dict[str, Any]) -> int:
  """A run's pair index: its arm's k-th planned run (the record's pair; a record from before explicit orders: its block)."""
  return a.get("pair", a["block"])


_words = sab._words


def per_turn(t:dict[str, Any]) -> dict[str, float | None]:
  pm, tt = t.get("prompt_ms"), t.get("ttft_ms")
  return {"prefill_ms": pm, "ttft_ms": tt, "pre_server_ms": tt - pm if pm is not None and tt is not None else None,
          "wall_ms": t.get("wall_ms")}


def band_value(turns:list[dict[str, Any]], keep:set[int], metric:str) -> float | None:
  """A metric over the kept turns: the mean of a time, decode as all tokens over all decode time."""
  ts = [t for t in turns if t["i"] in keep]
  if metric == "decode_tok_s":
    ts = [t for t in ts if t.get("predicted_ms") and t.get("predicted_n")]
    ms = sum(t["predicted_ms"] for t in ts)
    return sum(t["predicted_n"] for t in ts) / ms * 1e3 if ms else None
  xs = [v for t in ts if (v := per_turn(t)[metric]) is not None]
  return statistics.fmean(xs) if xs else None


def paired_metric(got:list[tuple[float, float]]) -> dict[str, Any]:
  """Arm means and the interval on paired arm minus base differences."""
  return {"base": statistics.fmean(x for x, _ in got) if got else None,
          "arm": statistics.fmean(y for _, y in got) if got else None, "delta": mean_ci([y - x for x, y in got])}


def bands(turns:list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Turn 1 apart, the warm turns in BANDS quartiles of prompt depth, and all warm turns."""
  warm = sorted((t for t in turns if t["i"] > 1), key=lambda t: (t.get("prompt_tokens") or 0, t["i"]))
  out = [{"label": "turn 1", "turns": {1}}] if any(t["i"] == 1 for t in turns) else []
  for k in range(BANDS):
    part = warm[k * len(warm) // BANDS:(k + 1) * len(warm) // BANDS]
    if part:
      out.append({"label": f"<={(part[-1].get('prompt_tokens') or 0) / 1e3:.0f}k", "turns": {t["i"] for t in part}})
  out.append({"label": "warm", "turns": {t["i"] for t in warm}})
  return out


def arm_conditions(a:dict[str, Any]) -> dict[str, float | None]:
  fc = [t["foreign_cores"] for t in a.get("turns") or [] if t.get("foreign_cores") is not None]
  return {"temp_start_c": (a.get("gate") or {}).get("temp_c"), "load1_start": (a.get("start") or {}).get("load1"),
          "foreign_cores": statistics.fmean(fc) if fc else None, "start_s": (a.get("start") or {}).get("epoch"),
          "power_limit_w": (a.get("gate") or {}).get("power_limit_w")}


def condition_mismatches(base:list[dict[str, Any]], arm:list[dict[str, Any]], tests:int = 1) -> list[str]:
  """tests: how many comparisons the record makes in all; each condition is tested at 5% over all of them
  (Bonferroni), so matching arms are not refused by chance as conditions and arms are added."""
  out, level = [], 1 - 0.05 / (tests * len(CONDITIONS))
  ca, cb = [arm_conditions(a) for a in base], [arm_conditions(a) for a in arm]
  limits = {c["power_limit_w"] for c in ca + cb if c["power_limit_w"] is not None}
  if len(limits) > 1:
    out.append(_words("cond_cap", limits=", ".join(f"{x:.0f} W" for x in sorted(limits))))
  for key, step in CONDITIONS:
    xa, xb = [c[key] for c in ca if c[key] is not None], [c[key] for c in cb if c[key] is not None]
    if welch_differs(xa, xb, step, level):
      out.append(_words("cond_differs", what=key, a=statistics.fmean(xa), b=statistics.fmean(xb)))
  return out


# Gate 5, other programs' CPU, judged by its effect on the measured times (docs/session-ab.md "Gate 5"). The effect per
# foreign core, the run-to-run noise, the quiet idle's ceiling and the range measured are a machine's figures:
# data/machine_figures.json session_contention, keyed by machine and engine, derived by `boltbeam session-contention-fit`.
ALPHA, ALPHA_CONTENDED = 0.05, 0.06  # a comparison's two-sided 95% test; contamination may raise its false positives to 6%
RULE = "gate5-effect-v3"  # the rule a verdict was judged by, in the analysis and the table
METRICS_HIT = ("decode", "prefill")  # the times a unit's CPU is judged against: each its own effect and noise


def contention_figure(machine:str | None, engine:str | None) -> dict[str, Any]:
  """The session_contention row of this machine (load_probe.machine_id, the record's machine.id) and engine; without
  one, the nearest row (the same engine first, then the newest), said as borrowed: the gate keeps judging, on another
  machine's measurement, and the table names it with the command that measures this one."""
  from boltbeam.workflow.figures import table
  rows = table()["figures"]["session_contention"]["rows"]
  hit = next((r for r in rows if r["key"] == {"machine": machine, "engine": engine}), None)
  r = hit or max(rows, key=lambda r: (r["key"]["engine"] == engine, r["date"]))
  return {"effect": r["value"], "run_sd": r["run_sd"], "ceiling": r["idle_ceiling"], "range_cores": r["range_cores"],
          "kernel_effect": r.get("kernel_effect") or r["value"], "kernel_quiet": r.get("kernel_quiet", 0.0),   # a row without them: the foreign effect over 0 (strict)
          "kernel_range": r.get("kernel_range", r["range_cores"]),
          "measured": hit is not None, "from": r["machine"], "engine": r["key"]["engine"], "id": f"{r['key']['machine']}/{r['key']['engine']}/{r['date']}"}


def absorbed(kind:str, pairs:int, fig:dict[str, Any], metric:str = "decode") -> float:
  """The largest bias (a share of a time) a comparison of `pairs` pairs absorbs in a unit of this kind (turn, band,
  warm) of this metric: c x the delta's SE (sqrt 2 x the figure's run_sd over sqrt pairs), c the shift at which the
  two-sided ALPHA test rejects a true null ALPHA_CONTENDED of the time (stats.bias_shift; normal: a t test over few pairs
  absorbs more, so this is the stricter)."""
  return bias_shift(ALPHA, ALPHA_CONTENDED) * math.sqrt(2) * fig["run_sd"][metric][kind] / math.sqrt(max(pairs, 1))


def units(turns:list[dict[str, Any]]) -> list[dict[str, Any]]:
  """The analysis' rows over these turns (bands: turn 1, the depth quartiles, warm) with the noise kind of each."""
  return [{**b, "kind": "warm" if b["label"] == "warm" else "turn" if len(b["turns"]) == 1 else "band"} for b in bands(turns)]


def cpu_over(turns:list[dict[str, Any]], keep:set[int], key:str = "foreign_cores") -> float | None:
  """Cores over the kept turns (foreign_cores, kernel_cores, or kernel_other: the kernel's not caused by the server),
  weighted by each turn's wall time: what a time summed over them saw."""
  val = kernel_other if key == "kernel_other" else lambda t: t.get(key)
  d = [(t["wall_ms"], v) for t in turns if t["i"] in keep and (v := val(t)) is not None and t.get("wall_ms")]
  w = sum(x for x, _ in d)
  return sum(x * y for x, y in d) / w if w else None


TICK_COUNTERS = 12  # clock-tick counters a turn subtracts (collectors/session_ab._process_ticks): utime, stime, cutime, cstime of the server and its wrap, and the client's four


def cpu_resolution(turns:list[dict[str, Any]], keep:set[int]) -> float:
  """The most a turn's foreign cores can be off by its counters' steps (each of TICK_COUNTERS read in whole ticks at
  both marks: under one tick each), over the kept turns' wall time: the hard refusal's margin, so it refuses only when
  certain. The bias itself takes the point estimate (no margin), so the rounding never favours accepting."""
  from boltbeam.collectors.session_ab import HZ
  d = [t["wall_ms"] for t in turns if t["i"] in keep and t.get("foreign_cores") is not None and t.get("wall_ms")]
  return TICK_COUNTERS * len(d) / HZ / (sum(d) / 1e3) if d else 0.0


def idle_ref(arms:list[dict[str, Any]], fig:dict[str, Any] | None = None) -> dict[str, Any]:
  """The machine's quiet level of other programs' CPU: the start gates' samples (one a second, nothing of ours running)
  pooled over these arms, their median and its distribution-free 95% interval (stats.median_ci: idle CPU is bursty), and
  the kernel threads' median likewise. The level judged from is the median, never above the figure's quiet ceiling: a
  program running through the samples and the turns raises the median with it, so the ceiling anchors it; and when even
  the median's lower bound is over the ceiling the box was not quiet (not_quiet). Under 3 samples: the ceiling itself,
  said (no samples never turns the gate off)."""
  fig = fig or contention_figure(None, None)
  idle = [x for a in arms for x in (a.get("gate") or {}).get("foreign_cores") or [] if x is not None]
  kern = [x for a in arms for x in (a.get("gate") or {}).get("kernel_cores") or [] if x is not None]
  if len(idle) < 3:
    return {"cores": fig["ceiling"], "median": None, "lo": None, "hi": None, "samples": len(idle), "source": "ceiling",
            "kernel": fig["kernel_quiet"], "not_quiet": False}
  m, k = median_ci(idle), median_ci(kern) if len(kern) >= 3 else None
  return {"cores": min(m["median"], fig["ceiling"]), "median": m["median"], "lo": m["lo"], "hi": m["hi"], "samples": m["n"],
          "source": "idle", "kernel": fig["kernel_quiet"], "kernel_gate": k["median"] if k else None, "not_quiet": m["lo"] > fig["ceiling"]}


def kernel_other(t:dict[str, Any]) -> float | None:
  """A turn's kernel-thread cores not caused by the server: its kernel_cores less the server's share of the machine's
  page allocations over the turn (kernel_server_share, collectors/session_ab.alloc_share; reclaim and compaction work
  for the pages the server allocated is the server's own). Without the share, all of it."""
  k = t.get("kernel_cores")
  return None if k is None else k * (1.0 - (t.get("kernel_server_share") or 0.0))


def _bias(cores:float | None, kernel:float | None, ref:dict[str, Any], kind:str, pairs:int, fig:dict[str, Any], label:str) -> dict[str, Any]:
  """A unit's CPU over the quiet level times each metric's effect per core: other programs' over the quiet level at the
  figure's effect; the kernel's threads' (not the server's own: kernel_other) over what a quiet run shows (the figure's
  kernel_quiet) at their own measured effect, except in turn 1 (the server's reclaim after load); against what the unit
  absorbs; the binding metric's figures."""
  k_over = max(0.0, (kernel or 0.0) - ref["kernel"]) if label != "turn 1" else 0.0
  got = [(m, fig["effect"][m] * max(0.0, (cores or 0.0) - ref["cores"]) + fig["kernel_effect"][m] * k_over, absorbed(kind, pairs, fig, m)) for m in METRICS_HIT]
  m, b, ok = max(got, key=lambda g: g[1] / g[2])
  return {"unit": label, "kind": kind, "cores": cores, "kernel": kernel, "metric": m, "bias": b, "absorbed": ok}


def arm_contention(a:dict[str, Any], ref:dict[str, Any], pairs:int, fig:dict[str, Any]) -> dict[str, Any]:
  """One arm's gate 5: per unit (units), its CPU over the quiet level (_bias), against what a comparison of `pairs` pairs
  absorbs; the turns beyond the cores the effect was measured to (range_cores, less the counters' steps); a box that was
  not quiet at the gate. why: the first reason, or None."""
  turns = a.get("turns") or []
  hard = [t["i"] for t in turns if (t.get("foreign_cores") or 0) - cpu_resolution([t], {t["i"]}) > fig["range_cores"]
          or t["i"] > 1 and (kernel_other(t) or 0) - cpu_resolution([t], {t["i"]}) > fig["kernel_range"]]   # kernel cores beyond the range their effect was fitted in
  rows = [_bias(c, cpu_over(turns, u["turns"], "kernel_other"), ref, u["kind"], pairs, fig, u["label"])
          for u in units(turns) if (c := cpu_over(turns, u["turns"])) is not None]
  over = [r for r in rows if r["bias"] > r["absorbed"]]
  worst = max(over, key=lambda r: r["bias"] / r["absorbed"]) if over else None
  wide = not any(t.get("kernel_cores") is not None for t in turns)   # a record from before the cgroup attribution
  h = next((t for t in turns if hard and t["i"] == hard[0]), {})
  fx = (h.get("foreign_cores") or 0) - cpu_resolution([h], {h["i"]}) > fig["range_cores"] if h else False
  why = (_words("contended_hard", i=hard[0], who=_words("who_programs" if fx else "who_kernel"), x=h["foreign_cores"] if fx else kernel_other(h),
                hard=fig["range_cores"] if fx else fig["kernel_range"]) if hard else
         _words("not_quiet", lo=ref["lo"], ceiling=fig["ceiling"]) if ref["not_quiet"] else
         _words("contended", unit=worst["unit"], c=worst["cores"], ref=ref["cores"], k=worst["kernel"] or 0.0, kref=ref["kernel"], bias=worst["bias"] * 100, what=worst["metric"],
                ok=worst["absorbed"] * 100, pairs=pairs) + (_words("counted_wide") if wide else "") if worst else None)
  if why:
    gate=not hard and ref["not_quiet"]
    if gate:
      samples=dict(enumerate((a.get("gate") or {}).get("cpu_samples",[])))
    else:
      affected={hard[0]} if hard else next(u["turns"] for u in units(turns) if u["label"]==worst["unit"])
      samples={t["i"]:t["cpu_leaders"] for t in turns if t["i"] in affected and "cpu_leaders" in t}
    if samples and not any(samples.values()): why+="; peak observed unknown"
    for kind in ("kernel","process"):
      peak=max(((p["ticks"],i,p["pid"],p["name"]) for i,s in samples.items() if (p:=s.get(kind))),default=None)
      if peak:
        ticks,i,pid,name=peak
        where="gate sample" if gate else "turn"
        why+=f"; peak observed {kind} {name} pid {pid} on {where} {i} ({ticks} ticks, attribution unproven)"
  return {"ref": ref, "units": rows, "hard": hard, "why": why}


def contended(arms:list[dict[str, Any]], pairs:int = 1, where:dict[str, Any] | None = None) -> dict[int, str]:
  """{arm index: why} for each arm run beside other programs' CPU that could move its times by more than a comparison of
  `pairs` pairs absorbs (arm_contention), beside more than the measured range in a turn, or on a box not quiet at its
  gate: contention, not the kernel; the arm is invalid and run again. Arm k is judged against the idle pooled over arms
  0..k (in the record's order), so its verdict is the same when the run judged it and when the analysis reads it again.
  where: {machine, engine}, the figure's key."""
  fig, out = contention_figure((where or {}).get("machine"), (where or {}).get("engine")), {}
  for k, a in enumerate(arms):
    if why := arm_contention(a, idle_ref(arms[:k + 1], fig), pairs, fig)["why"]:
      out[k] = why
  return out


def contamination(arms:list[dict[str, Any]], pairs:int = 1, fig:dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[int, set[int]]]:
  """The turns the "clean" rows drop (disclosed, never the verdict): a turn whose other-program cores over the quiet
  level (idle_ref over every arm) could move that turn's decode by more than a comparison of `pairs` pairs absorbs in
  one turn. With it, per arm, the kernel's threads' cores (gated in bands and warm by arm_contention)."""
  fig = fig or contention_figure(None, None)
  ref = idle_ref(arms, fig)
  got = {"source": ref["source"], "baseline_cores": ref["cores"], "median": ref["median"], "lo": ref["lo"], "hi": ref["hi"],
         "samples": ref["samples"], "ceiling": fig["ceiling"], "kernel_ref": ref["kernel"],
         "bound_cores": ref["cores"] + absorbed("turn", pairs, fig) / fig["effect"]["decode"],
         "kernel_cores": {f"{a['name']}#{_k(a) + 1}": {"mean": statistics.fmean(k), "max": max(k)} for a in arms
                          if (k := [t["kernel_cores"] for t in a.get("turns") or [] if t.get("kernel_cores") is not None])}}
  bound = got["bound_cores"]
  flagged = {k: {t["i"] for t in a.get("turns") or [] if (t.get("foreign_cores") or 0) > bound} for k, a in enumerate(arms)}
  return got, flagged


def pair_contention(pairs:list[tuple[dict[str, Any], dict[str, Any]]], cuts:list[dict[str, Any]], fig:dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
  """Per unit, the arms' CPU apart (other programs', and outside turn 1 the kernel's threads'), the mean over pairs of
  (arm less base), and per metric the most that could move the unit's delta (its effect x that) against what these
  pairs absorb (other programs' at their effect, the kernel's not caused by the server at its own). Rows (disclosed with
  the deltas), and the reasons to refuse."""
  rows, why = [], []
  def cores(a, u):
    c, k = cpu_over(a["turns"], u["turns"]), cpu_over(a["turns"], u["turns"], "kernel_other")
    return None if c is None else (c, k or 0.0 if u["label"] != "turn 1" else 0.0)
  for u in cuts:
    if u.get("loops"):
      continue
    kind = "warm" if u["label"] == "warm" else "turn" if len(u["turns"]) == 1 else "band"
    d = [(cb[0] - ca[0], cb[1] - ca[1]) for a, b in pairs if (ca := cores(a, u)) is not None and (cb := cores(b, u)) is not None]
    if not d:
      continue
    diff, kdiff = statistics.fmean(x for x, _ in d), statistics.fmean(y for _, y in d)
    m, b, ok = max(((m, abs(fig["effect"][m] * diff + fig["kernel_effect"][m] * kdiff), absorbed(kind, len(pairs), fig, m)) for m in METRICS_HIT), key=lambda g: g[1] / g[2])
    rows.append({"unit": u["label"], "cores_apart": diff, "metric": m, "bias": b, "absorbed": ok})
    if b > ok:
      why.append(_words("cond_contention", unit=u["label"], d=diff, bias=b * 100, what=m, ok=ok * 100, pairs=len(pairs)))
  return rows, why


REPEATS = {"slow": ("decode", "predicted_ms", "predicted_n"), "prompt_slow": ("prefill", "prompt_ms", "prompt_n")}   # flag -> the figure's metric, a turn's time and its tokens
LEAST_READINGS = 3   # an outlier bound's least (stats.outlier_bound)


def gpu_flags(arms:list[dict[str, Any]], fig:dict[str, Any]) -> dict[str, dict[str, Any]]:
  """What gate 5 cannot see, flagged from the run's own readings (disclosed, never a verdict): per arm the turns whose SM
  clock is below the arm's own outlier bound (median - z MAD sigma at a 5% family-wise level), and the turns whose decode
  or prompt ms per token is over its repeats' (the same arm's other runs, the same turn) by more than the bound of all
  such differences, sigma never under the machine's stored run-to-run SD of one turn (fig run_sd): another program's GPU
  work slows a turn at little CPU (xsession-20261122: 2-3x), a stalled drive slows a prompt by seconds (land-1222). A
  flagged prompt carries its drive's reading (drive). Known limit: two stalls in four runs widen the spread and hide each
  other. {"why"}: an arm with too few readings to say which is off."""
  out: dict[str, dict[str, Any]] = {}
  by = collections.defaultdict(list)
  for a in arms:
    by[a["name"]].append(a)
  for name, runs in by.items():
    over, few = {}, []
    for key, (metric, ms, n) in REPEATS.items():
      per = collections.defaultdict(list)
      for a in runs:
        for t in a.get("turns") or []:
          if t.get(ms) and t.get(n):
            per[t["i"]].append((_k(a), math.log(t[ms] / t[n])))
      dev = {(blk, i): y - statistics.median(v for _, v in xs) for i, xs in per.items() if len(xs) >= LEAST_READINGS for blk, y in xs}
      bound = outlier_bound(list(dev.values()), resolution=fig["run_sd"][metric]["turn"])
      over[key] = [at for at, d in sorted(dev.items()) if bound is not None and d > bound]
      if bound is None:
        few.append({"slow": "decode", "prompt_slow": "prompt"}[key])
    if few:
      out[name] = {"why": f"{' and '.join(few)} against its repeats: under {LEAST_READINGS} readings of a turn"}
    for a in runs:
      sm = [t["sm_mhz"] for t in a.get("turns") or [] if t.get("sm_mhz")]
      low = outlier_bound([-x for x in sm])
      got = {"sm_low": [t["i"] for t in a.get("turns") or [] if low is not None and t.get("sm_mhz") and -t["sm_mhz"] > low],
             **{key: [i for blk, i in ats if blk == _k(a)] for key, ats in over.items()}}
      if any(got.values()):
        out[f"{name}#{_k(a) + 1}"] = {**got, "drive": {t["i"]: t.get("drive") for t in a["turns"] if t["i"] in got["prompt_slow"]}}
  return out


def drive_flags(arms:list[dict[str, Any]]) -> dict[str, list[int]]:
  """The turns whose drive was slower a read than in the run's other arms at the same turn (disclosed): over the outlier
  bound of them all, sigma never under the spread of their half-second steps. It sees what repeats cannot when an arm has two
  runs: prefill-1222/share t1-timed S0, 8.1 ms a read among 2.9, a 20 s stall. Under LEAST_READINGS runs that read: none."""
  out:dict[str, list[int]] = collections.defaultdict(list)
  per = collections.defaultdict(list)
  for a in arms:
    for t in a.get("turns") or []:
      if (d := t.get("drive") or {}).get("ms_a_read"):
        per[t["i"]].append((f"{a['name']}#{_k(a) + 1}", math.log(d["ms_a_read"]), [math.log(s[3]) for s in d["steps"] if s[3]]))
  for i, rows in per.items():
    steps = [x for _, _, xs in rows for x in xs]
    mid = statistics.median(steps) if steps else 0.0
    bound = outlier_bound([x for _, x, _ in rows], resolution=MAD_SIGMA * statistics.median(abs(x - mid) for x in steps) if steps else 0.0)
    for name, x, _ in rows:
      if bound is not None and x > bound:
        out[name].append(i)
  return dict(out)


def flag_words(flags:dict[str, dict[str, Any]]) -> str:
  """gpu_flags as the report's line: per run its flagged turns, a flagged prompt with its drive's reading; per arm why not."""
  return "; ".join(f"{k}: not measured: {v['why']}" if "why" in v else
                   f"{k}: SM clock low {v['sm_low'] or 'none'}, decode slow against its repeats {v['slow'] or 'none'}, prompt slow against its repeats {v['prompt_slow'] or 'none'}"
                   + "".join(f" (turn {i}: drive {sab.drive_words(d)})" for i, d in v["drive"].items()) for k, v in flags.items()) or "none"


def quiet_reason(samples:list[float | None], where:dict[str, Any] | None = None) -> str | None:
  """Gate 5's quiet test at a start gate (collectors/session_ab.gate quiet): why the box is not quiet, or None. Not quiet
  when the median of other programs' cores over the samples is over the figure's quiet ceiling: an arm's units are judged
  against min(gate median, ceiling) (idle_ref), so a box that idles above the ceiling makes every unit's CPU a bias the
  arm is refused for after it ran."""
  xs = [x for x in samples if x is not None]
  if len(xs) < 3:
    return None
  fig = contention_figure((where or {}).get("machine"), (where or {}).get("engine"))
  med = statistics.median(xs)
  return _words("gate_not_quiet", median=med, n=len(xs), ceiling=fig["ceiling"]) if med > fig["ceiling"] else None


ORDER_ALPHA = 0.05  # the order-effect test's family-wise level (Bonferroni over the arms and states tested)
STATES = ("self", "other", "first")  # what ran right before a run: the same arm (its build, switches and flags), another arm, nothing of this run


def _config(arm:dict[str, Any]) -> str:
  """An arm's server setup (session-ab's own per-arm keys left out: two names of one server are one setup)."""
  return json.dumps([arm.get("binary"), sorted((k, v) for k, v in (arm.get("env") or {}).items() if not k.startswith(sab.ARM_KEY)), arm.get("flags") or []])


def _run_label(name:str, pair:int, attempt:int, valid:bool) -> str:
  return f"{name}#{pair + 1}" + (f" attempt {attempt + 1}" if attempt or not valid else "") + ("" if valid else " (invalid)")


def states(record:dict[str, Any]) -> dict[int, dict[str, Any]]:
  """Per run (index into record["arms"]) what ran right before its server: {"state": self | other | first, "after":
  the label of that run or None}. self = an arm with the same build, switches and flags (two names of one setup count as
  one), whether that run was valid or not (a server ran either way). The record's own `after` (collectors/session_ab
  after_of); a record from before it: the previous run that started a server, and first after a gap that ran a job."""
  cfg = {a["name"]: _config(a) for a in record["inputs"]["arms"]}
  gapped = {(g["before"]["block"], g["before"]["name"], g["before"]["attempt"]) for g in record.get("gpu_gaps") or [] if g.get("granted")}
  out, prev = {}, None
  for i, a in enumerate(record["arms"]):
    if "after" in a:
      who = a["after"].get("name")
      label = None if who is None else _run_label(who, a["after"].get("pair", a["after"].get("block", 0)), a["after"].get("attempt", 0), a["after"].get("valid", True))
    else:
      if (a["block"], a["name"], a.get("attempt", 0)) in gapped:
        prev = None
      who = prev["name"] if prev else None
      label = None if prev is None else _run_label(prev["name"], _k(prev), prev.get("attempt", 0), prev.get("valid", True))
    out[i] = {"state": "first" if who is None else "self" if cfg.get(who) == cfg.get(a["name"]) else "other", "after": label}
    if a.get("command"):
      prev = a
  return out


def order_effects(record:dict[str, Any], fig:dict[str, Any] | None = None) -> dict[str, Any]:
  """Per arm, its valid runs grouped by what ran right before them (states), each run's warm decode tok/s and its whole
  decode tok/s and ms/step (step_identity), each group's mean and spread; and per state against the arm's runs after
  another arm (or, with none, after nothing) the difference in log warm decode, flagged an ORDER EFFECT when it is over
  z x SD x sqrt(1/n1 + 1/n2): SD the run-to-run noise gate 5's figure stores (run_sd decode warm), z the two-sided normal
  quantile at ORDER_ALPHA over every test made (Bonferroni). Disclosed beside it: this record's own pooled within-group SD
  and its degrees of freedom (none under two runs a group)."""
  from boltbeam.workflow import step_identity as si
  fig = fig or contention_figure((record.get("machine") or {}).get("id"), record["inputs"].get("engine"))
  sd = fig["run_sd"]["decode"]["warm"]
  st = states(record)
  arms: dict[str, Any] = {}
  for i, a in enumerate(record["arms"]):
    if not a.get("valid") or not a.get("turns"):
      continue
    warm = band_value(a["turns"], {t["i"] for t in a["turns"] if t["i"] > 1}, "decode_tok_s")
    if not warm:
      continue
    ident = si.of_turns(a["turns"], record["inputs"].get("engine")) or {}
    cuts = [b for b in bands(a["turns"]) if b["label"] not in ("turn 1", "warm")]
    arms.setdefault(a["name"], {"runs": []})["runs"].append({"run": f"{a['name']}#{_k(a) + 1}", **st[i], "warm_tok_s": warm,
                                                             "bands": {b["label"]: band_value(a["turns"], b["turns"], "decode_tok_s") for b in cuts},
                                                             "prefill_ms": band_value(a["turns"], {t["i"] for t in a["turns"] if t["i"] > 1}, "prefill_ms"),
                                                             "page_cache": (a.get("page_cache") or {}).get("mode"), "startup": startup(a),
                                                             "mapped_charged_mib": _charged(a),
                                                             "tok_s": ident.get("tok_s"), "ms_per_step": ident.get("ms_per_step"),
                                                             "peak_mib": (a.get("memory") or {}).get("peak_mib"), "unknown": a.get("unknown") or {}, "reasoning": a.get("reasoning"),
                                                             "reasoning_share": _reasoning_share(a["turns"]),
                                                             **({"band_tokens": {b["label"]: sum(t.get("predicted_n") or 0 for t in a["turns"] if t["i"] in b["turns"]) for b in cuts}}
                                                                if "ignore_eos" in (a.get("unknown") or {}) else {})})   # its replies end where the model ends them
  tests = []
  for name, got in arms.items():
    by = {s: [r for r in got["runs"] if r["state"] == s] for s in STATES}
    got["states"] = {s: {"n": len(rs), "mean": statistics.fmean(r["warm_tok_s"] for r in rs), "min": min(r["warm_tok_s"] for r in rs),
                         "max": max(r["warm_tok_s"] for r in rs)} for s, rs in by.items() if rs}
    ref = "other" if by["other"] else "first"
    got["tests"] = [{"state": s, "ref": ref, "n": len(by[s]), "n_ref": len(by[ref]),
                     "delta": statistics.fmean(math.log(r["warm_tok_s"]) for r in by[s]) - statistics.fmean(math.log(r["warm_tok_s"]) for r in by[ref])}
                    for s in STATES if s != ref and by[s] and by[ref]]
    tests += got["tests"]
  z = statistics.NormalDist().inv_cdf(1 - ORDER_ALPHA / (2 * max(len(tests), 1)))
  for got in arms.values():
    for t in got["tests"]:
      t["threshold"] = z * sd * math.sqrt(1 / t["n"] + 1 / t["n_ref"])
      t["flag"] = abs(t["delta"]) > t["threshold"]
    got["flag"] = any(t["flag"] for t in got["tests"])
  groups = [[math.log(r["warm_tok_s"]) for r in got["runs"] if r["state"] == s] for got in arms.values() for s in STATES]
  df = sum(len(g) - 1 for g in groups if len(g) > 1)
  own = math.sqrt(sum((x - statistics.fmean(g)) ** 2 for g in groups if len(g) > 1 for x in g) / df) if df else None
  return {"sd": sd, "figure": fig["id"], "z": z, "tests": len(tests), "sd_own": own, "df_own": df, "arms": arms}


def startup(a:dict[str, Any]) -> dict[str, Any] | None:
  """A run's server start (collectors/session_ab.run_arm startup): ready from the process start by its engine's probe, the
  load the engine's log states, the first request's TTFT against the same request sent again after the turns (their
  difference: the first request's extra cost) and the warm turns' (turn 2 on) median TTFT beside them. None for a record
  from before it, or a count-only one (no reading)."""
  s = a.get("startup")
  if not s or "ready_s" not in s:
    return None
  f, g = s.get("first") or {}, s.get("again") or {}
  warm = [t["ttft_ms"] for t in a.get("turns") or [] if t["i"] > 1 and t.get("ttft_ms") is not None]
  return {**s, "first_extra_ms": round(f["ttft_ms"] - g["ttft_ms"], 3) if f.get("ttft_ms") is not None and g.get("ttft_ms") is not None else None,
          "warm_ttft_ms": round(statistics.median(warm), 3) if warm else None}


def startup_line(run:str, s:dict[str, Any]) -> str:
  """The 'startup:' line of a run (startup), every unknown named."""
  def req(d:dict[str, Any] | None) -> str:
    return "unknown" if not d or d.get("ttft_ms") is None else f"{d['ttft_ms']:.0f} ms" + (f" ({d['prompt_n']} prompt tokens)" if d.get("prompt_n") is not None else "")
  ml = s.get("model_load") or {}
  return "    " + _words("startup", run=run, ready=f"{s['ready_s']:.1f} s", probe=s["probe"], under=f"; under the {s['under']}" if s.get("under") else "",
                         load=f"{ml['seconds']:.1f} s (engine log)" if ml.get("seconds") is not None else f"unknown ({ml.get('why', 'not read')})",
                         first=req(s.get("first")), again=req(s.get("again")),
                         extra="unknown" if s["first_extra_ms"] is None else f"{s['first_extra_ms']:+.0f} ms",
                         warm="unknown" if s["warm_ttft_ms"] is None else f"{s['warm_ttft_ms']:.0f} ms")


def _charged(a:dict[str, Any]) -> float | None:
  """The regular-file pages the server mapped that were charged to its own cgroup (memcg file_mapped less shmem, MiB):
  ~0 when they were already in the page cache when it started (read by an earlier cgroup)."""
  m = (a.get("memory") or {}).get("max_mib") or {}
  return round(m["file_mapped"] - m["shmem"], 1) if m.get("file_mapped") is not None and m.get("shmem") is not None else None


def cache_state(a:dict[str, Any], skip:str | None = None) -> dict[str, Any]:
  """A run's page-cache state at its server's start: the mode session-ab set (keep when none) and the share of the
  regular-file pages its server mapped (rss_file) that were charged to its own cgroup (read by itself) rather than found
  cached by an earlier one. warm-state-20261125: the two states sit at ~0 and ~1 of that share (3 vs ~2,470 of 2,736 MiB)
  and ran 1.25% apart in warm decode, against a 0.74% run noise; cut at the midpoint of the two. None when not recorded.
  skip: a file left out of both counts (pair_cache_state)."""
  m = (a.get("memory") or {}).get("max_mib") or {}
  off = (((a.get("memory") or {}).get("files") or {}).get(skip) or {}).get("rss_mib") or 0.0
  ch, rss = _charged(a), m.get("rss_file")
  ch, rss = None if ch is None else round(max(ch - off, 0.0), 1), None if rss is None else rss - off
  step=(a.get("cache_step") or {}).get("mode")
  mode = (a.get("page_cache") or {}).get("mode") or (step if step in ("cold", "cold-release", "cold-prime") else "keep")
  return {"mode": mode, "charged_mib": ch,
          "state": None if ch is None or not rss else ("cached" if ch / rss < 0.5 else "read")}


def pair_cache_state(b:dict[str, Any], x:dict[str, Any], engine:str | None) -> tuple[list[dict[str, Any]], str | None]:
  """A pair's two states, and why they cannot be compared. A run whose engine said it read its host table into RAM maps no page
  of it, which reads as "found cached": the table files are then left out of both counts, and the pair must instead show that
  every file of both commands was dropped and that the other files are the same."""
  host_table = owner_present("boltbeam.workflow.host_table")   # owner tooling: absent, no run was told to hold a table in RAM
  ram = [host_table.in_ram(a, engine) if host_table else None for a in (b, x)]
  if False in ram or True not in ram:
    return [cache_state(b), cache_state(x)], "a run was told to hold its table in RAM and its log does not show that it did" if False in ram else None
  tables = [host_table.table_of(a, engine) for a in (b, x)]
  dropped = [{f: v.get("after_mib") for f, v in ((a.get("cache_step") or {}).get("files") or {}).items()} for a in (b, x)]
  states = [cache_state(a, t) for a, t in zip((b, x), tables)]
  if None in tables:
    return states, "a table is in RAM on one side, and the other run names no table file of its own: a table inside the model file cannot be left out of its count"
  if not all(d and all(v is not None and v < 1 for v in d.values()) and t in d for d, t in zip(dropped, tables)):
    return states, "a table is in RAM on one side, and the record does not confirm that every file of both runs was dropped from the page cache first"
  if set(dropped[0]) - {tables[0]} != set(dropped[1]) - {tables[1]}:
    return states, "a table is in RAM on one side, and the two runs' other files differ"
  return states, None


def order_note(effects:dict[str, Any], pairs:list[tuple[dict[str, Any], dict[str, Any]]], record:dict[str, Any], who:list[str]) -> dict[str, Any] | None:
  """For a comparison: when either arm shows an order effect, each arm's states over the runs its pairs use."""
  if not any((effects["arms"].get(n) or {}).get("flag") for n in who):
    return None
  st = states(record)
  idx = {id(a): i for i, a in enumerate(record["arms"])}
  return {n: dict(collections.Counter(st[idx[id(p[k])]]["state"] for p in pairs)) for k, n in enumerate(who)}


def untraced_runs(record:dict[str, Any], arm:str) -> list[dict[str, Any]]:
  """A traced or count-only record can supply attribution, never a decode clock."""
  if any((record.get(k) or {}).get("count_only") for k in ("inputs","analysis")):
    raise ValueError(f"--untraced {arm}: count-only record")
  runs=attribution_runs(record,arm)
  if not runs or any(not a.get("valid") or a.get("attribution") for a in runs):
    raise ValueError(f"--untraced {arm}: need valid timing runs without attribution")
  return runs


def attribution_runs(record:dict[str, Any], arm:str) -> list[dict[str, Any]]:
  """The runs of an arm a map or a scan may read: its valid runs and its attribution runs (traced: never a timing row,
  so no comparison, verdict or tok/s table reads them; they carry the build identity)."""
  return [a for a in record.get("arms") or [] if a.get("name") == arm and (a.get("valid") or a.get("attribution"))]


def host_audits(record:dict[str, Any], out:pathlib.Path) -> list[pathlib.Path]:
  """--host-functions: per attribution run, the record context-audit reads (docs/context-audit.md), written beside its
  timer records (OUT/hf/RUN-ARM-ATTEMPT.audit.json): its turns as the audit's rows (prefix: the prompt's tokens;
  draft_n_accepted: the engine's accepted drafts; span_ns), the arm's context (a turn without the engine's cache_n and
  prompt_n, replay's prefix rule, refused by name), the release and what its build could not time."""
  h, keep, paths = record["inputs"]["host_functions"], ("i", "predicted_n", "predicted_ms", "prompt_ms", "prompt_n", "draft_n", "span_ns"), []
  for a in (a for a in record["arms"] if a.get("attribution") and (a.get("host_functions") or {}).get("records")):
    t = a["host_functions"]
    if bad := [x.get("i") for x in a["turns"] if not isinstance(x.get("cache_n"), int) or not isinstance(x.get("prompt_n"), int)]:
      raise ValueError(f"{a['name']}: turn(s) {bad} carry no cache_n and prompt_n from the engine, so their depth (the audit's prefix) is not known")
    rec = {"context": h["context"][a["name"]], "configuration": f"{a['name']} ({t['program']})", "source": f"{sab.FILE}: {a['name']}, {pathlib.Path(t['prefix']).name}",
           "turns": [{**{k: x.get(k) for k in keep}, "prefix": x["cache_n"] + x["prompt_n"], "draft_n_accepted": x.get("draft_accepted")} for x in a["turns"]],
           "host_functions": {"records": t["records"], "release": h["release"], "missing": h["builds"][t["program"]]["missing"]},
           **({"ubatch": h["ubatch"][a["name"]]} if a["name"] in (h.get("ubatch") or {}) else {})}
    paths.append(out / f"{t['prefix']}.audit.json")
    sab._write(paths[-1], rec)
  return paths


def loop_bound(ref:list[dict[str, Any]], t:dict[str, Any]) -> float:
  """The most a recorded reply at least as long as this one repeats itself (ref: the base's first run, whose repeat_ref is
  the recorded reply cut to its own reply's length, predicted_n tokens). A short text repeats a larger share of itself by
  its length alone, so a short recorded reply never sets the bound of a longer one; with none as long, the longest ones."""
  real = [(x.get("predicted_n") or 0, x["repeat_ref"]) for x in ref if x.get("repeat_ref") is not None]
  long_ = [r for n, r in real if n >= (t.get("predicted_n") or 0)] or [r for n, r in real if n == max(n for n, _ in real)]
  return max(long_)


def ran(run:dict[str, Any]) -> set[str]:
  """What an arm's run ran, by sha256: its build, the files its switches name, the kernels of the lists among them
  (collectors/session_ab.named_files). A lossy arm's evidence must name one of them that the other arm did not run (a
  shared build or model file ties nothing: search/identity)."""
  return {x for x in [(run.get("binary") or {}).get("sha256"), *(run.get("files") or {}).values(),
                      *(v for lst in (run.get("kernels") or {}).values() for v in lst.values())] if isinstance(x, str)}


def window_mismatch(t):
  n, w = t.get("predicted_n"), t.get("decode_window_tokens")
  if w is not None and n != w:
    return f"turn {t['i']}: {n} returned vs {w} decode-window tokens; check inserted text and multi-pass draft counts"


def analyze(record:dict[str, Any]) -> dict[str, Any]:
  """The record's comparisons: every arm against the first (the base), on the valid runs."""
  names = [a["name"] for a in record["inputs"]["arms"]]
  valid = [a for a in record["arms"] if a["valid"]]
  count = bool(record["inputs"].get("count_only"))   # --count-only: identity and gate 3 only; no timing, no timing gate
  by = {n: sorted((a for a in valid if a["name"] == n), key=_k) for n in names}
  planned = sab.pairs_planned(record["inputs"]["order"]) or int(record["inputs"].get("repeats") or 1)   # the pairs each comparison is planned on: what its deltas' SE is over
  fig = contention_figure((record.get("machine") or {}).get("id"), record["inputs"].get("engine"))   # gate 5's measured figures for this machine
  got, flags = ({}, {k: set() for k in range(len(valid))}) if count else contamination(valid, planned, fig)
  judged = [] if count else [arm_contention(a, idle_ref(valid[:k + 1], fig), planned, fig) for k, a in enumerate(valid)]   # as contended() judged them in the run
  busy = {id(a): j["why"] for a, j in zip(valid, judged) if j["why"]}
  flag = {id(a): flags[k] for k, a in enumerate(valid)}
  base = names[0]
  ref = by[base][0]["turns"] if by[base] else []
  real = [t["repeat_ref"] for t in ref if t.get("repeat_ref") is not None]
  loop = {id(a): {t["i"] for t in a["turns"] if real and t["i"] > 1 and (t.get("repeat") or 0) > loop_bound(ref, t)} for a in valid}
  ref_sha = {t["i"]: t["sha256"] for t in ref}
  identity = {n: [f"{sum(ref_sha.get(t['i']) == t['sha256'] for t in a['turns'])}/{len(ref)}" for a in by[n]] for n in names}
  out = {"base": base, "identity": identity, "contamination": {**got,
         "turns": {f"{a['name']}#{_k(a) + 1}": sorted(flag[id(a)]) for a in valid if flag[id(a)]}, "figure": None if count else fig, "rule": RULE,
         "gpu": {} if count else gpu_flags(valid, fig), "drive": {} if count else drive_flags(valid),
         "old_rule": [f"{a['name']}#{_k(a) + 1}" for a in record["arms"] if not a["valid"] and "measured idle bound" in (a.get("why") or "")],
         "arms": {f"{a['name']}#{_k(a) + 1}": {"ref_cores": j["ref"]["cores"], "hard": j["hard"],
                      "worst": max(j["units"], key=lambda r: r["bias"] / r["absorbed"], default=None)} for a, j in zip(valid, judged)}},
         "loops": {"bound": max(real) if real else None, "of": sum(t["i"] > 1 for t in ref), "turns": {f"{a['name']}#{_k(a) + 1}": sorted(loop[id(a)]) for a in valid if loop[id(a)]}},
         "valid": {n: len(by[n]) for n in names}, "invalid": sum(not a["valid"] for a in record["arms"]),
         "exit_hangs": [f"{a['name']}#{_k(a) + 1}" for a in record["arms"] if (a.get("exit") or {}).get("killed")],
         "comparisons": []}
  warnings = []
  mismatches = {}
  for run in valid:
    for t in run["turns"]:
      issue = window_mismatch(t)
      if issue:
        mismatches.setdefault(run["name"], []).append("{}#{} {}".format(run["name"], _k(run)+1, issue))
      if t.get("reasoning_chars") and t.get("content_chars") == 0:
        issue = (issue + "; " if issue else f"turn {t['i']}: ") + "reasoning only, no visible content"
      if issue:
        ms = t.get("predicted_ms")
        raw = f" (raw {1000 * t['predicted_n'] / ms:.2f} tok/s, {ms:.2f} ms)" if not count and ms and t.get("predicted_n") else ""
        warnings.append("{}#{} {}{}".format(run["name"], _k(run)+1, issue, raw))
  if warnings:
    out["accounting_warnings"] = warnings
  if not count:
    out["order"] = order_effects(record, fig)
  cuts = bands(ref) if ref else []
  if real and cuts:  # the warm turns less the looping ones (before "warm", which stays the last row)
    cuts.insert(-1, {"label": "no loop", "turns": cuts[-1]["turns"], "loops": True})
  missing = {n: [k + 1 for _, m, k in sab.slots(record["inputs"]["order"]) if m == n and not any(_k(a) == k for a in by[n])] for n in names}
  if count:   # the base checked on its own too (a one-arm identity run has no comparison): every block valid, identical to its first, gate 3
    off = [f"#{_k(a) + 1}" for a in by[base] if len(a["turns"]) != len(ref) or any(ref_sha.get(t["i"]) != t["sha256"] for t in a["turns"])]
    lost = [f"#{_k(a) + 1}" for a in by[base] if list_gate.loaded(a.get("kernel_load"), a["declared"] if "declared" in a else [i for lst in (a.get("kernels") or {}).values() for i in lst])]
    why = ([_words("count_only_missing", arm=base, blocks=missing[base])] if missing[base] or not by[base] else []) + \
          ([_words("not_identical", arm=base, runs=", ".join(off), base=base)] if off else []) + ([_words("not_loaded", what=", ".join(lost))] if lost else [])
    out["comparisons"].append({"arm": base, "pairs": len(by[base]), "refused": why or None, "count_only": True, "self": True})
  for n in names[1:]:
    blocks = sorted({_k(a) for a in by[n]} & {_k(a) for a in by[base]})   # pair k = the k-th run of each (= block k in the default order)
    pairs = [(next(a for a in by[base] if _k(a) == k), next(a for a in by[n] if _k(a) == k)) for k in blocks]
    cmp: dict[str, Any] = {"arm": n, "pairs": len(pairs), "refused": None if count else condition_mismatches(by[base], by[n], len(names) - 1) or None}
    if not count:
      for who in (base, n):
        if who in mismatches:
          cmp["refused"] = (cmp["refused"] or []) + mismatches[who]
    if not count and pairs and (note := order_note(out["order"], pairs, record, [base, n])):
      cmp["order"] = note   # an order effect: the verdict says which state each arm's runs were in
      if note[base] != note[n]:   # and the two arms' runs were in different mixes of those states: the delta carries the effect
        cmp["refused"] = (cmp["refused"] or []) + [_words("order_apart")]
    if not count and pairs:   # the page-cache state of each pair's two runs, always shown; a pair in two states is refused
      judged = [pair_cache_state(*p, record["inputs"].get("engine")) for p in pairs]
      cmp["page_cache"] = [s for s, _ in judged]
      if why := [f"pair {k + 1}: {w}" for k, (_, w) in enumerate(judged) if w]:
        cmp["refused"] = (cmp["refused"] or []) + why
      if apart := [f"pair {k + 1}: {b['mode']}/{b['state'] or 'unknown'} vs {x['mode']}/{x['state'] or 'unknown'}" for k, (b, x) in enumerate(cmp["page_cache"])
                   if b["mode"] != x["mode"] or (b["state"] and x["state"] and b["state"] != x["state"])]:
        cmp["refused"] = (cmp["refused"] or []) + [_words("page_cache_apart", where="; ".join(apart))]
    if not count:
      cmp["conditions"] = {"base": [arm_conditions(a) for a in by[base]], "arm": [arm_conditions(a) for a in by[n]]}
    if not pairs:
      cmp["refused"] = (cmp["refused"] or []) + [_words("no_pairs")]
    if count and missing[n]:
      cmp["refused"] = (cmp["refused"] or []) + [_words("count_only_missing", arm=n, blocks=missing[n])]
    if dropped := [f"{a['name']}#{_k(a) + 1}: {'; '.join(w)}" for a in by[base] + by[n]
                   if (w := list_gate.loaded(a.get("kernel_load"), a["declared"] if "declared" in a else [i for lst in (a.get("kernels") or {}).values() for i in lst]))]:
      cmp["refused"] = (cmp["refused"] or []) + [_words("not_loaded", what=" | ".join(dropped))]   # gate 3: a run that dropped an entry is not that arm
    if loud := [f"{a['name']}#{_k(a) + 1}: {busy[id(a)]}" for a in by[base] + by[n] if id(a) in busy]:
      cmp["refused"] = (cmp["refused"] or []) + loud   # gate 5: an arm run beside other programs' CPU is not that arm's speed
    if pairs and not count:   # gate 5 on the pair: the arms' other-program CPU apart by more than the deltas absorb
      cmp["contention"], apart = pair_contention(pairs, cuts, fig)
      if apart:
        cmp["refused"] = (cmp["refused"] or []) + apart
    decl = {a["name"]: a.get("lossy") for a in record["inputs"]["arms"]}
    pol = {}   # a lowered arm: judged by its policy's criterion (its arm-scope lossy evidence), never reply identity
    for a in record["inputs"]["arms"]:
      try:
        if (lv := formats.run_policy({**(record["inputs"].get("server_env") or {}), **(a.get("env") or {})})) != "exact": pol[a["name"]] = formats.criterion(lv)
      except formats.PolicyRefused as e:
        cmp["refused"] = (cmp["refused"] or []) + [str(e)]
    for who in dict.fromkeys((base, n)):   # the identity gate: replies not the base's are another workload, not a speed delta
      off = [f"#{_k(a) + 1} {sum(ref_sha.get(t['i']) == t['sha256'] for t in a['turns'])}/{len(ref)}" for a in by[who]
             if len(a["turns"]) != len(ref) or any(ref_sha.get(t["i"]) != t["sha256"] for t in a["turns"])]
      if off and not decl.get(who):
        cmp["refused"] = (cmp["refused"] or []) + [f"{who} lowers the activation policy ({pol[who]['level']}): its replies differ, so it needs its criterion's evidence "
                                                   f"(lossy-gate declare --scope arm, then --lossy {who}=FILE)" if who in pol else _words("not_identical", arm=who, runs=", ".join(off), base=base)]
      other = set().union(*(ran(a) for a in by[base])) if who != base else set().union(*(ran(a) for a in by[n]))   # what the other arm ran too
      if decl.get(who) and (loose := [f"#{_k(a) + 1}" for a in by[who] if decl[who].get("kernel_sha256") not in ran(a) - other]):   # its evidence ran this arm's own kernel
        cmp["refused"] = (cmp["refused"] or []) + [_words("lossy_not_tied", arm=who, runs=", ".join(loose), kernel=str(decl[who].get("kernel_sha256"))[:12])]
    if lossy := {who: idn.label(decl[who]) + f" (declared in {decl[who]['file']})" for who in (base, n) if decl.get(who)}:
      cmp["lossy"] = lossy
    if lowered := {who: f"activation policy {pol[who]['level']}: judged by {pol[who]['gate']} against the {pol[who]['noise']} noise pair, then {pol[who]['then']}, "
                        f"never by reply identity (identity {', '.join(identity[who])})" for who in (base, n) if who in pol}:
      cmp["activation_policy"] = lowered
    if cmp["refused"] or count:   # count-only: the verdict is identity and gate 3; no row of timing is ever made
      out["comparisons"].append({**cmp, "count_only": True} if count else cmp)
      continue
    rows = []
    for cut in cuts:
      drop = set().union(*(loop[id(a)] for p in pairs for a in p)) if cut.get("loops") else set()
      row = {"band": cut["label"], "turns": len(cut["turns"] - drop)}
      for clean in (False, True):
        for m, _ in METRICS:
          got = []
          for a, b in pairs:
            keep = cut["turns"] - drop - (flag[id(a)] | flag[id(b)] if clean else set())
            va, vb = band_value(a["turns"], keep, m), band_value(b["turns"], keep, m)
            if va is not None and vb is not None:
              got.append((va, vb))
          key = m + ("_clean" if clean else "")
          row[key] = paired_metric(got)
      rows.append(row)
    walls = [(sum(t["wall_ms"] for t in a["turns"]) / 1e3, sum(t["wall_ms"] for t in b["turns"]) / 1e3) for a, b in pairs]
    cmp["bands"] = rows
    cmp["session_wall_s"] = {"base": statistics.fmean(x for x, _ in walls), "arm": statistics.fmean(y for _, y in walls),
                             "delta": mean_ci([y - x for x, y in walls])}
    # the same sum over the turns no pair flagged (CPU contamination), every pair on the same turns
    clean = set.intersection(*({t["i"] for t in a["turns"]} - flag[id(a)] for p in pairs for a in p))
    cw = [(sum(t["wall_ms"] for t in a["turns"] if t["i"] in clean) / 1e3, sum(t["wall_ms"] for t in b["turns"] if t["i"] in clean) / 1e3) for a, b in pairs]
    cmp["session_wall_clean_s"] = {"base": statistics.fmean(x for x, _ in cw), "arm": statistics.fmean(y for _, y in cw), "delta": mean_ci([y - x for x, y in cw]),
                                   "turns": len(clean), "of": len(ref)}
    common = sorted(set.intersection(*({t["i"] for t in a["turns"]} for p in pairs for a in p)))
    cmp["turns"] = [{"i": i, **{m: mean_ci([per_turn(_turn(b, i))[m] - per_turn(_turn(a, i))[m] for a, b in pairs
                                             if per_turn(_turn(b, i))[m] is not None and per_turn(_turn(a, i))[m] is not None])
                                for m in ("prefill_ms", "ttft_ms", "pre_server_ms", "wall_ms")}} for i in common]
    out["comparisons"].append(cmp)
  if count:
    out["count_only"] = True
  return out


def _reasoning_share(turns:list[dict[str, Any]]) -> float | None:
  """The share of the replies' characters the stream sent as reasoning, a turn with no reasoning delta counted as none of
  it; None when no turn's stream carried a reasoning channel (zero reasoning and no such channel look alike)."""
  if not any(t.get("reasoning_chars") is not None for t in turns):
    return None
  n = sum((t.get("reasoning_chars") or 0) + (t.get("content_chars") or 0) for t in turns)
  return sum(t.get("reasoning_chars") or 0 for t in turns) / n if n else None


def reasoning_setting(arm:Mapping[str, Any]) -> str:
  """What a run asked of the model's thinking and sent beside it, in words: runs whose words differ are not comparable on decode."""
  g = arm.get("reasoning")
  if g is None:
    return "reasoning setting not recorded"
  return (f"asked {g.get('asked')}, reasoning_effort " + (f"{g['effort_sent']!r} sent" if g.get("effort_sent") else "not sent")
          + ("; /props did not answer (caps unknown)" if g.get("props") == "not read" else ""))


def reasoning_mismatch(runs:list[tuple[str, Mapping[str, Any]]]) -> str | None:
  """One line when the runs (label, arm) differ in reasoning_setting; None when they agree."""
  got = {label: reasoning_setting(a) for label, a in runs}
  return None if len(set(got.values())) < 2 else "NOT comparable on decode: reasoning settings differ: " + "; ".join(f"{k}: {v}" for k, v in got.items())


def _reasoning_line(r:dict[str, Any]) -> str:
  """One line a run: thinking asked, the effort sent beside it and the caps the server stated, the reasoning share."""
  g = r.get("reasoning") or {}
  return (f"    {r['run']}: thinking asked {g.get('asked', 'off')}; top-level reasoning_effort {repr(g['effort_sent']) + ' sent' if g.get('effort_sent') else 'not sent'}; server caps {g.get('caps')}"
          + (f"; the server maps it: {g['server_maps']}" if g.get("server_maps") else "")
          + (f"; reasoning {r['reasoning_share'] * 100:.1f}% of reply characters" if r.get("reasoning_share") is not None
             else "; reasoning share unknown: the stream did not separate reasoning from content"))


STATE_WORDS = {"self": "after itself", "other": "after another arm", "first": "after nothing of this run"}


def order_lines(o:dict[str, Any] | None) -> list[str]:
  """The order section: per arm each run with what ran before it, the groups, and the tests."""
  if not o or not o["arms"]:
    return []
  out = [_words("order_head", sd=o["sd"] * 100, figure=o["figure"], tests=o["tests"], z=o["z"],
                own="n/a" if o["sd_own"] is None else f"{o['sd_own'] * 100:.2f}%", df=o["df_own"])]
  for name, got in o["arms"].items():
    runs = ", ".join(f"{r['run']} {r['warm_tok_s']:.1f}" + (f" ({r['ms_per_step']:.3f} ms/step)" if r.get("ms_per_step") else "") +
                     f" {STATE_WORDS[r['state']]}" + (f" {r['after']}" if r["after"] and r["state"] != "first" else "") +
                     (f", peak {r['peak_mib'] / 1024:.1f} GiB" if r.get("peak_mib") else "") for r in got["runs"])
    out.append(f"  {name}: {runs}")
    for r in got["runs"]:   # each run's decode by depth and warm prefill, its startup line under it
      out += [f"    {r['run']}: decode by depth " + " / ".join(f"{k} {v:.1f}" for k, v in r["bands"].items() if v) + (f"; warm prefill {r['prefill_ms']:.0f} ms" if r.get("prefill_ms") else "") +
              (f"; mapped file pages charged to the server {r['mapped_charged_mib']:.0f} MiB" if r.get("mapped_charged_mib") is not None else "") +
              (f"; page cache {r['page_cache']}" if r.get("page_cache") else "")] + ([startup_line(r["run"], r["startup"])] if r.get("startup") else [])
    for r in got["runs"]:   # what the engine's adapter states it does not report, and the bands' own token counts when replies end at the model's end of turn
      out += ([_words("ends_own", run=r["run"], tokens=" / ".join(f"{k} {v}" for k, v in r["band_tokens"].items()))] if "band_tokens" in r else []) + \
             [f"    {r['run']}: not reported by the engine: {k}: {v}" for k, v in r["unknown"].items()] + [_reasoning_line(r)]
    for s, g in got["states"].items():
      out.append(f"    {STATE_WORDS[s]}: {g['n']} run(s), warm decode {g['mean']:.1f} tok/s (spread {g['min']:.1f}-{g['max']:.1f})")
    for t in got["tests"]:
      out.append("    " + _words("order_flag" if t["flag"] else "order_ok", state=STATE_WORDS[t["state"]], ref=STATE_WORDS[t["ref"]],
                                   d=(math.exp(t["delta"]) - 1) * 100, thr=t["threshold"] * 100, n=t["n"], m=t["n_ref"]))
  return out


def _turn(a:dict[str, Any], i:int) -> dict[str, Any]:
  return next(t for t in a["turns"] if t["i"] == i)


def _ci(d:dict[str, Any], p:int) -> str:
  if d.get("mean") is None:
    return "-"
  return f"{d['mean']:+.{p}f}" + (f" [{d['lo']:+.{p}f}, {d['hi']:+.{p}f}]" if d.get("lo") is not None else "")


def lines(record:dict[str, Any], an:dict[str, Any]) -> list[str]:
  """The short table: identity, conditions, and per band each metric base -> arm with the paired delta."""
  inp = record["inputs"]
  out = [_words("head", arms=len(inp["arms"]), repeats=inp["repeats"], turns="{}-{}".format(*inp.get("turns") or (1, inp["session"]["turns"])),
                order=" | ".join(" ".join(n for k, n in inp["order"] if k == b) for b in range(inp["repeats"])),
                gaps="gaps from a file" if inp.get("gaps") else "back to back", history=inp["history"])]
  out += engagement_lines(an.get("engagement") or {})   # what was there and stayed off, before any timing
  out.append(_words("identity", base=an["base"]) + "; ".join(f"{n} {' '.join(v)}" for n, v in an["identity"].items()))
  out += an.get("accounting_warnings", [])
  from boltbeam.workflow import step_identity as si  # tok/s = tok/step / ms/step per run, from the engine's own counts
  if not an.get("count_only"):  # ms/step is a timing: a count-only record keeps none
    ids = [(f"{x['name']}#{_k(x) + 1}", si.of_turns(x.get("turns") or [], inp.get("engine"))) for x in record["arms"] if x.get("valid") and not any(map(window_mismatch, x.get("turns", [])))]
    out += ["  decode identity " + si.line(n, i) for n, i in ids if i]
  if an.get("count_only"):
    notes = [f"{a['name']}#{_k(a) + 1}: {w}" for a in record["arms"] for w in a.get("notes") or []]
    out.append(_words("count_only", notes="; ".join(notes) or "none"))
  c = an["contamination"]
  if not an.get("count_only"):
    out.append(_words("contention_rule", rule=c["rule"], figure=c["figure"]["id"]) + ("" if c["figure"]["measured"] else _words("contention_borrowed", where=c["figure"]["from"], engine=c["figure"]["engine"])))
    out.append(_words("contamination", bound=c["bound_cores"], n=sum(len(v) for v in c["turns"].values()),
                      how=_words("contamination_idle", base=c["median"], lo=c["lo"], hi=c["hi"], k=c["samples"], ceiling=c["ceiling"]) if c.get("source") == "idle"
                      else _words("contamination_ceiling", ceiling=c["ceiling"]),
                      where=", ".join(f"{k}: {v}" for k, v in c["turns"].items()) or "none"))
    if c.get("kernel_cores"):   # per arm: the kernel's threads (gated in bands and warm, not in turn 1)
      out.append(_words("kernel_cores", ref=c["kernel_ref"], arms="; ".join(f"{k} {v['mean']:.3f} mean, {v['max']:.2f} max" for k, v in c["kernel_cores"].items())))
    if c.get("old_rule"):
      out.append(_words("old_rule", arms=", ".join(c["old_rule"])))
    slow = "".join(f"; {k}: drive slower a read than the run's other arms in turns {v}" for k, v in (c.get("drive") or {}).items())
    out.append(_words("gpu_blind", flags=flag_words(c.get("gpu") or {}) + slow))
  for a in record["arms"]:   # per arm, a count-only run's too: what its cap is derived from
    if a.get("valid") and (m := a.get("memory")):
      out.append(_words("memory", arm=f"{a['name']}#{_k(a) + 1}", cap=(m.get("max_limit_mib") or 0) / 1024, peak=(m.get("peak_mib") or 0) / 1024,
                        refault="not measured" if m["refaults_mib"] is None else f"{m['refaults_mib']:g} MiB", need=m["need_mib"] / 1024,
                        anon=m["max_mib"]["anon"] / 1024, shmem=m["max_mib"]["shmem"] / 1024, mapped=m["max_mib"].get("rss_file", 0) / 1024,
                        alone="" if m["alone"] else _words("memory_shared")))
  if (lp := an.get("loops") or {}).get("bound") is None and any(t.get("repeat") is not None for a in record["arms"] for t in a.get("turns") or []):
    out.append(_words("loops_no_ref", base=an["base"]))
  elif lp.get("bound") is not None:
    out.append(_words("loops", bound=lp["bound"], n=len(set().union(*lp["turns"].values())), m=lp["of"],
                      where=", ".join(f"{k}: {v}" for k, v in lp["turns"].items()) or "none"))
  if gg := record.get("gpu_gaps"):
    out.append(_words("gaps", n=sum(g.get("granted") or 0 for g in gg), k=len(gg), s=sum(g["seconds"] for g in gg)))
  if an["invalid"] or an["exit_hangs"] or record.get("stopped"):
    out.append(_words("invalid", n=an["invalid"], hangs=", ".join(an["exit_hangs"]) or "none") +
               (f" {record['stopped']}" if record.get("stopped") else ""))
  if why := reasoning_mismatch([(f"{a['name']}#{_k(a) + 1}", a) for a in record["arms"] if a.get("valid")]):
    out.append(why)
  out += order_lines(an.get("order"))
  shown = {r["run"] for got in ((an.get("order") or {}).get("arms") or {}).values() for r in got["runs"]}
  out += [startup_line(f"{a['name']}#{_k(a) + 1}", s) for a in record["arms"]   # a valid run the order section left out (no warm turn)
          if a.get("valid") and f"{a['name']}#{_k(a) + 1}" not in shown and (s := startup(a))]
  for cmp in an["comparisons"]:
    note = [] if not cmp.get("order") else ["  " + _words("order_cmp", states="; ".join(
      f"{who} " + ", ".join(f"{STATE_WORDS[s]} {k}x" for s, k in sorted(c.items())) for who, c in cmp["order"].items()))]
    if cmp["refused"]:
      out.append(_words("refused", arm=cmp["arm"], base=an["base"], why="; ".join(cmp["refused"])))
      out += note
      continue
    if cmp.get("count_only"):
      out.append(_words("count_only_self" if cmp.get("self") else "count_only_cmp", arm=cmp["arm"], base=an["base"], pairs=cmp["pairs"]))
      continue
    out.append(_words("cmp_head", arm=cmp["arm"], base=an["base"], pairs=cmp["pairs"]))
    out += note
    if pc := cmp.get("page_cache"):   # each pair's page-cache state (mode / found cached or read by itself, charged MiB)
      out.append("  " + _words("cmp_page_cache", pairs="; ".join(" vs ".join(f"{r['mode']}/{r['state'] or 'unknown'}" + (f" {r['charged_mib']:.0f} MiB" if r["charged_mib"] is not None else "")
                                                                         for r in pair) for pair in pc)))
    if w := next((r for r in cmp.get("contention") or [] if r["unit"] == "warm"), None):   # gate 5 on the pair, disclosed beside its deltas
      worst = max(cmp["contention"], key=lambda r: r["bias"] / r["absorbed"])
      out.append("  " + _words("cmp_contention", d=w["cores_apart"], bias=w["bias"] * 100, ok=w["absorbed"] * 100,
                               unit=worst["unit"], wbias=worst["bias"] * 100, wok=worst["absorbed"] * 100))
    out += [f"  {who}: {said}" for who, said in {**(cmp.get("lossy") or {}), **(cmp.get("activation_policy") or {})}.items()]   # a declared-lossy arm's deltas are not the same work's: said beside them
    out.append(f"  {'band':<10}" + "".join(f"{lab:>34}" for _, lab in METRICS))
    for clean in (False, True):
      if clean:
        out.append("  " + _words("clean"))
      for r in cmp["bands"]:
        cells = []
        for m, _ in METRICS:
          x = r[m + ("_clean" if clean else "")]
          p = 1 if m == "decode_tok_s" else 0
          cells.append("-" if x["base"] is None else f"{x['base']:.{p}f}->{x['arm']:.{p}f} {_ci(x['delta'], p)}")
        band = f"{r['band']} ({r['turns']})"  # one quote level: Python 3.11 (the floor) rejects reused quotes
        out.append(f"  {band:<10}" + "".join(f"{c:>34}" for c in cells))
    w = cmp["session_wall_s"]
    out.append("  " + _words("wall", a=w["base"], b=w["arm"], d=_ci(w["delta"], 1)))
    if (c := cmp.get("session_wall_clean_s")) and c["turns"] < c["of"]:
      out.append("  " + _words("wall_clean", a=c["base"], b=c["arm"], d=_ci(c["delta"], 1), n=c["turns"], m=c["of"]))
  return out


def build_commit(engine:str, program:str) -> tuple[str | None, str]:
  """The commit a build says it is (the engine's adapter row kernel_list.build_commit: the file its build folder holds
  and the pattern of the commit the kernel hook compares with a list's engine.builds). The build folder is the nearest
  folder above the program holding the row's root_marker; the file is read there only (a sibling build's never);
  (None, why) naming what is missing."""
  import shutil
  h = list_gate.row(engine).get("build_commit")
  if not h or not h.get("root_marker"):
    return None, f"the engine's adapter row says not how it reports its build commit (data/engine_adapters.json {engine} kernel_list.build_commit: root_marker, path, pattern)"
  prog = pathlib.Path(shutil.which(program) or program).expanduser().resolve()   # a bare name: the program on PATH
  root = next((d for d in prog.parents if (d / h["root_marker"]).is_file()), None)
  if root is None:
    return None, f"no build folder above {program} (no {h['root_marker']} in any folder above it)"
  f = root / h["path"]
  if not f.is_file():
    return None, f"the build folder {root} has no {h['path']}"
  try:
    m = re.search(h["pattern"], f.read_text(errors="replace"))
  except OSError as e:
    return None, f"{f} not readable: {e}"
  return (m.group(1), str(f)) if m else (None, f"{f} states no commit")


def dry_run(plan:dict[str, Any]) -> dict[str, Any]:
  """A session-ab dry run's verdict (collectors/session_ab.run dry_run=True): per arm, each kernel list's engine.builds
  against the commit the arm's build says (the hook's own rule, mods.same_commit), and the problems; ok when none."""
  from boltbeam.workflow import mods
  import shutil
  d, problems = plan["dry_run"], []
  if d.get("out_refused"):   # the run's own --out refusal (collectors/session_ab.run out_refusal), before a GPU slot
    problems.append(d["out_refused"])
  for a in d["arms"]:
    if not (pathlib.Path(a["build"]).expanduser().is_file() or ("/" not in a["build"] and shutil.which(a["build"]))):
      problems.append(f"arm {a['name']}: no server program {a['build']}: {sab.missing_build(d['engine'], a['build'])}")
      continue
    if (f := a.get("first_flag")) and "/" in f and not f.startswith("-") and not pathlib.Path(f).expanduser().exists():   # parse_arm takes a binary only when it is a file
      problems.append(f"arm {a['name']}: {f} looks like the arm's program but is no file, so it would be passed to {a['build']} as a flag: "
                      f"{sab.missing_build(d['engine'], f)}")
    commit, where = build_commit(d["engine"], a["build"])
    a["build_commit"] = {"commit": commit, "from": where}
    a["lists"] = []
    for path in a["kernel_lists"]:
      try:
        builds = [str(b) for b in ((json.loads(pathlib.Path(path).expanduser().read_text()).get("engine") or {}).get("builds") or [])]
      except (OSError, ValueError, AttributeError) as e:
        problems.append(f"arm {a['name']}: kernel list {path} not readable: {e}")
        continue
      try:
        ok = commit is not None and any(mods.same_commit(d["engine"], commit, b) for b in builds)
      except KeyError as e:   # an engine with a commit header but no install_paths commit_match row: said, not a crash
        problems.append(f"arm {a['name']}: kernel list {path}: data/engine_patches.json has no install_paths {e} row to compare builds by")
        continue
      a["lists"].append({"path": path, "builds": builds, "loads": ok})
      if not ok:
        problems.append(f"arm {a['name']}: kernel list {path} was checked on {', '.join(builds) or 'no build'}, the arm's build is "
                        f"{commit or 'unknown (' + where + ')'}: the hook would not load it")
  return {**d, "problems": problems, "ok": not problems}


# --- a queued step's dry run (--dry-run-cmd FILE) ---------------------------------------------------------------------
# absorb-20261204 9 PM: a .cmd line parsed by hand to append --dry-run was mangled, and session-ab ran for real outside
# gpu_run beside another GPU job. A .cmd file is read here exactly as written: one line of commands joined by `;` or `&&`,
# each an optional `cd DIR`, the gpu_run / memcap / nice / env / timeout wrappers, BoltBeam's command and trailing redirections, a
# whole quoted "$(cat FILE)" read as that file; anything else is refused by name. Only each command's own --dry-run runs
# (after its BoltBeam, the .cmd's PYTHONPATH, shows it has one), never a command; a command with no dry run outside gpu_run
# (an analysis after the GPU step) is listed, not run; one inside gpu_run fails the file.
DRY_RUN_CMDS = {("session-ab",): "session-ab", ("ncu-collect",): "ncu-collect", ("mods", "apply"): "mods apply", ("lossy-gate", "run"): "lossy-gate run"}
_PY_FLAGS = {"-P", "-s", "-I", "-u", "-B", "-E"}
_REDIRECT = re.compile(r"(?:\s+\d?(?:>>|>&|>)\s*[^\s<>&|;\"']+)+\s*$")
_CAT = re.compile(r'"\$\(cat ([^\s"$`()]+)\)"')


def _segments(line:str, path:str) -> list[str]:
  """The line cut at `;` and `&&` outside quotes; a command substitution other than a whole quoted "$(cat FILE)" (read
  as the file, trailing newlines dropped, as the shell does) and every other expansion of the shell are refused."""
  line = _CAT.sub(lambda m: "'" + pathlib.Path(m[1]).expanduser().read_text().rstrip("\n").replace("'", "'\\''") + "'", line)
  out, cur, q, k = [], "", None, 0
  while k < len(line):
    ch = line[k]
    if q is None and ch in "'\"":
      q = ch
    elif ch == q:
      q = None
    elif ch == "\\" and q != "'":
      cur, k = cur + line[k:k + 2], k + 2
      continue
    elif q != "'" and (ch == "`" or (ch == "$" and line[k + 1:k + 2] and (line[k + 1].isalpha() or line[k + 1] in "_{("))):
      raise sab.Refused(f"{path}: a shell expansion this reader does not make ({line[k:k + 20]}...): only a whole quoted \"$(cat FILE)\" is read")
    elif q is None and (ch == ";" or line[k:k + 2] == "&&"):
      out.append(cur)
      cur, k = "", k + (1 if ch == ";" else 2)
      continue
    cur += ch
    k += 1
  if q:
    raise sab.Refused(f"{path}: an unclosed {q} quote")
  return [x.strip() for x in [*out, cur] if x.strip()]


def _one(text:str, path:str, cwd:str | None) -> dict[str, Any]:
  import os
  import shlex
  m = _REDIRECT.search(text)
  head, tail = (text[:m.start()], text[m.start():]) if m else (text, "")
  lex = shlex.shlex(head, posix=True, punctuation_chars=True)
  lex.whitespace_split = True
  try:
    words = list(lex)
  except ValueError as e:
    raise sab.Refused(f"{path}: not a shell command this reader can take: {e}") from None
  if bad := [w for w in words if (w and all(c in "();<>|&" for c in w)) or w.startswith("~")]:
    raise sab.Refused(f"{path}: a shell construct this reader does not run ({' '.join(dict.fromkeys(bad))}): commands joined by ; or &&, "
                      "each an optional cd DIR, wrappers, BoltBeam's command, redirections at its end")
  if words[:1] == ["cd"]:
    if len(words) != 2:
      raise sab.Refused(f"{path}: `{text}`: cd takes one folder and stands alone before &&")
    return {"cd": words[1]}
  env, wrappers, short, gpu, k = {}, [], False, False, 0
  while k < len(words):
    base = os.path.basename(words[k])
    if base in ("gpu_run", "memcap"):
      if "--" not in words[k:]:
        raise sab.Refused(f"{path}: {base} without `--` before its command")
      end = words.index("--", k)
      gpu, short = gpu or base == "gpu_run", short or (base == "gpu_run" and "--short" in words[k:end])
      wrappers.append(" ".join(words[k:end]))
      k = end + 1
    elif base == "nice":
      k += 3 if words[k + 1:k + 2] == ["-n"] else 1
    elif base == "timeout":   # timeout [-k D | -s SIG | --foreground | --preserve-status]... DURATION: a wrapper, left out of the dry run
      j = k + 1
      while j < len(words) and words[j].startswith("-"):
        j += 2 if words[j] in ("-k", "-s") else 1
      if j >= len(words) or not re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", words[j]):
        raise sab.Refused(f"{path}: timeout without a duration this reader takes ({' '.join(words[k:j + 1])})")
      wrappers.append(" ".join(words[k:j + 1]))
      k = j + 1
    elif base == "env":
      k += 1
      while k < len(words) and "=" in words[k] and not words[k].startswith("-"):
        name, _, val = words[k].partition("=")
        env[name] = val
        k += 1
      if k < len(words) and words[k].startswith("-"):
        raise sab.Refused(f"{path}: env option {words[k]} this reader does not take")
    else:
      break
  rest = words[k:]
  if rest and os.path.basename(rest[0]) == "boltbeam":
    pre, sub = rest[:1], rest[1:]
  elif rest and os.path.basename(rest[0]).startswith("python"):
    j = 1
    while j < len(rest) and rest[j] in _PY_FLAGS:
      j += 1
    if rest[j:j + 2] != ["-m", "boltbeam.cli"]:
      raise sab.Refused(f"{path}: {' '.join(rest[:j + 2])}: not `python -m boltbeam.cli` (the only Python this reader runs)")
    pre, sub = rest[:j + 2], rest[j + 2:]
  else:
    raise sab.Refused(f"{path}: the command inside the wrappers is {rest[0] if rest else 'nothing'}, not BoltBeam's")
  name = next((n for key, n in DRY_RUN_CMDS.items() if tuple(sub[:len(key)]) == key), None)
  if name is None:
    if gpu:   # the GPU step itself must be checkable
      raise sab.Refused(f"{path}: `{' '.join(sub[:2])}` runs under gpu_run and has no dry run this reader runs (one of: {', '.join(DRY_RUN_CMDS.values())})")
    return {"skip": f"{' '.join(sub[:1])} (no dry run; not under gpu_run): not run"}
  n = len(name.split())
  argv = [*pre, *sub[:n], "--dry-run", *sub[n:]]   # always right after the command: a --dry-run later on the line may be a target's (ncu-collect -- session-ab --dry-run)
  return {"cwd": cwd, "env": env, "argv": argv, "command": name, "wrappers": wrappers, "short": short, "gpu": gpu,
          "redirect": tail.strip() or None, "help": [*pre, *sub[:n], "--help"]}


def cmd_file(path:str) -> list[dict[str, Any]]:
  """A .cmd file's commands in order: each {cwd, env, argv (with --dry-run in it), command, wrappers, short, gpu,
  redirect} or {skip: why}; refused (sab.Refused) when the file is not that shape or names no command to dry-run."""
  lines = [ln for ln in pathlib.Path(path).expanduser().read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
  if len(lines) != 1:
    raise sab.Refused(f"{path}: {len(lines)} command lines; a .cmd file holds one (comments start with #)")
  out, cwd = [], None
  for seg in _segments(lines[0].strip(), path):
    got = _one(seg, path, cwd)
    if "cd" in got:
      cwd = got["cd"] if got["cd"].startswith("/") or cwd is None else str(pathlib.Path(cwd) / got["cd"])
    else:
      out.append(got)
  if not any("argv" in c for c in out):
    raise sab.Refused(f"{path}: no command in it has a dry run this reader runs (one of: {', '.join(DRY_RUN_CMDS.values())})")
  return out


def dry_run_cmd(path:str, run=None) -> tuple[str | None, str]:
  """Each command's own dry run in a .cmd file (cmd_file), never a command: each refused unless its BoltBeam's --help
  names --dry-run (an older tree would read the flag as something else). (why it failed or None, the output)."""
  import os
  import subprocess
  run = run or subprocess.run
  said, why = [], []
  for c in cmd_file(path):
    if "skip" in c:
      said.append(f"cmd: {c['skip']}")
      continue
    env = {**os.environ, **c["env"], **({"GPU_RUN_SHORT": "1"} if c["short"] else {})}   # a --short job runs count-only (session-ab's own rule)
    env.pop("GPU_RUN_GAP", None)
    said += [f"cmd: {c['command']} dry run, wrappers left out: {'; '.join(c['wrappers']) or 'none'}" + (f"; redirect left out: {c['redirect']}" if c["redirect"] else ""),
             f"cwd: {c['cwd'] or '.'}; env: {' '.join(f'{k}={v}' for k, v in c['env'].items()) or 'as this shell'}",
             "argv: " + " ".join(map(str, c["argv"]))]
    h = run(c["help"], capture_output=True, text=True, env=env, cwd=c["cwd"], timeout=120)
    if "--dry-run" not in (h.stdout or ""):
      why.append(f"the BoltBeam {c['command']} runs ({c['env'].get('PYTHONPATH') or 'installed'}) has no `{c['command']} --dry-run`")
      continue
    if c["argv"][len(c["help"]) - 1] != "--dry-run":   # never reached: _one puts it right after the command; a command itself must never run from here
      raise AssertionError("dry run lost")
    got = run(c["argv"], capture_output=True, text=True, env=env, cwd=c["cwd"], timeout=900)
    said += [x for x in ((got.stdout or "").rstrip(), (got.stderr or "").rstrip()) if x]
    verdict = next((ln for ln in reversed(((got.stdout or "") + "\n" + (got.stderr or "")).splitlines()) if ln.startswith("RESULT:")), None)   # --json says it on stderr
    if got.returncode or verdict != "RESULT: OK":
      why.append(f"{c['command']}: {verdict or 'no RESULT line'} (exit {got.returncode})")
  return (f"{path}: " + "; ".join(why)) if why else None, "\n".join(said)


# --- draft health (--draft-health): the drafter's stated chances against what the target accepted ---------------------
# A policy that sizes its verify window from the drafter's chances (each verified draft's stated chance that the target
# accepts it, given the drafts before it were accepted) is only as good as them: a top-k-only chance overstated every
# draft (basalt-xlate-20261130 R11: the full-vocabulary chance took acceptance 0.62 -> 0.69). The windows come off each
# run's server log by its engine's row (data/engine_adapters.json draft_health); draft j of a window is judged while
# j <= accepted (accepted when j < accepted), the drafts past the first rejection never were. Bins of stated chance, all
# depths and per depth band (quartiles of the windows' depths, as the turns' bands), each with the realized rate and its
# Wilson interval at a family level over the bins (Bonferroni).
DRAFT_BINS, DRAFT_BANDS, DRAFT_LEVEL = 10, 4, 0.95


def draft_windows(text:str, engine:str, where:str) -> list[dict[str, Any]]:
  """The verify windows a server log states (the engine's draft_health row); refused by name when it states none."""
  import re
  from boltbeam.collectors.load_probe import ADAPTERS
  r = (owner_rows(ADAPTERS)["engines"].get(engine) or {}).get("draft_health")
  if not r:
    raise sab.Refused(f"engine {engine!r} states no per-window draft confidence line (data/engine_adapters.json draft_health)")
  pat, got = re.compile(r["line"]), []
  for ln in text.splitlines():
    if r["head"] in ln:
      try:
        m = pat.search(ln)
        got.append({"depth": int(m["depth"]), "accepted": int(m["accepted"]), "conf": [float(x) for x in m["conf"].split(",")]})
      except (TypeError, ValueError):
        raise sab.Refused(f"{where}: a '{r['head']}' line not in the row's form ('{r['print']}'): {ln.strip()[:160]}") from None
  if not got:
    raise sab.Refused(f"{where} has no draft confidence line ({engine}: '{r['print']}', data/engine_adapters.json draft_health; {r['where'][:200]})")
  if bad := next((w for w in got if w["accepted"] > len(w["conf"]) or any(not 0.0 <= c <= 1.0 for c in w["conf"])), None):   # nan fails the range too
    raise sab.Refused(f"{where}: a window accepts more drafts than it verified, or states a chance outside 0..1: {bad}")
  if len(got) > 1 and all(w["depth"] == len(w["conf"]) for w in got):   # arkey_ie_mods 8b54c2a's print: n_draft in the depth field
    raise sab.Refused(f"{where}: every window's depth equals its draft count, so the line states the drafts, not the prompt depth "
                      f"(the row's contract: depth = the slot's position in the prompt); its depth bands would be draft-count bands")
  return got


def _draft_table(drafts:list[tuple[int, float, bool]]) -> dict[str, Any]:
  by: dict[int, list[tuple[float, bool]]] = {}
  for _, c, a in drafts:
    by.setdefault(min(int(c * DRAFT_BINS), DRAFT_BINS - 1), []).append((c, a))   # a chance of 1.0 in the top bin
  cells = []
  for b, got in sorted(by.items()):
    n, k = len(got), sum(a for _, a in got)
    stated, (lo, hi) = sum(c for c, _ in got) / n, wilson(k, n, 1 - (1 - DRAFT_LEVEL) / DRAFT_BINS)
    cells.append({"bin": [b / DRAFT_BINS, (b + 1) / DRAFT_BINS], "n": n, "stated": stated, "realized": k / n, "interval": [lo, hi],
                  "call": "over" if stated > hi else "under" if stated < lo else "ok"})
  n = len(drafts)
  return {"drafts": n, "stated": sum(c for _, c, _ in drafts) / n, "realized": sum(a for *_, a in drafts) / n,
          "ece": sum(abs(x["stated"] - x["realized"]) * x["n"] for x in cells) / n,   # expected calibration error: |stated - realized| weighted by drafts
          "over": sum(x["call"] == "over" for x in cells), "under": sum(x["call"] == "under" for x in cells), "cells": cells}


def draft_health(ws:list[dict[str, Any]]) -> dict[str, Any]:
  """The calibration table over all windows and per depth band (a band edge is the depth at that quantile)."""
  drafts = [(w["depth"], c, j < w["accepted"]) for w in ws for j, c in enumerate(w["conf"]) if j <= w["accepted"]]
  if not drafts:
    raise sab.Refused("--draft-health: no draft was verified in these windows")
  depths = sorted(w["depth"] for w in ws)
  edges = sorted({depths[min(len(depths) - 1, len(depths) * q // DRAFT_BANDS)] for q in range(1, DRAFT_BANDS)})
  bands = [(lo, hi) for lo, hi in zip([depths[0], *edges], [*edges, depths[-1] + 1])]
  return {"windows": len(ws), "level": DRAFT_LEVEL, "all": _draft_table(drafts),
          "bands": [{"depth": [lo, hi - 1], **_draft_table(d)} for lo, hi in bands if (d := [x for x in drafts if lo <= x[0] < hi])]}


def draft_health_runs(record:dict[str, Any], out:pathlib.Path) -> dict[str, Any]:
  """Each valid run's draft health from its server log in the record's folder (logs/PAIR-NAME-ATTEMPT.log)."""
  got = {}
  for a in record["arms"]:
    if a.get("valid"):
      k = f"{a['name']}#{a.get('pair', a['block']) + 1}"
      log = out / "logs" / f"{a.get('pair', a['block']) + 1}-{a['name']}-{a.get('attempt', 0) + 1}.log"
      got[k] = draft_health(draft_windows(log.read_text(errors="replace") if log.is_file() else "", record["inputs"]["engine"], str(log)))
  return got


def draft_health_lines(got:Mapping[str, Any]) -> list[str]:
  def one(s:Mapping[str, Any]) -> str:
    return (f"{s['drafts']:,} drafts judged: stated {s['stated']:.3f}, realized {s['realized']:.3f} ({s['stated'] - s['realized']:+.3f}), "
            f"ECE {s['ece']:.3f}; bins over {s['over']}, under {s['under']}")
  out = []
  for run, h in got.items():
    out += [f"draft health {run}: {h['windows']:,} windows; all depths: {one(h['all'])}"]
    out += [f"  stated {c['bin'][0]:.1f}-{c['bin'][1]:.1f}: n {c['n']:,}, stated {c['stated']:.3f}, realized {c['realized']:.3f} "
            f"[{c['interval'][0]:.3f}, {c['interval'][1]:.3f}] {c['call'].upper()}" for c in h["all"]["cells"]]
    out += [f"  depth {b['depth'][0]:,}-{b['depth'][1]:,}: {one(b)}" for b in h["bands"]]
  return out


ENGAGEMENT = {"available_off": "available, not engaged", "engaged": "engaged", "not_present": "no evidence in this log"}   # in the order listed


def engagement(text:str, engine:str, env:Mapping[str, Any]) -> dict[str, Any]:
  """What one run's server log says each of the engine's mechanisms did, by the engine's rows (data/engine_adapters.json
  engines.E.engagement, which states the row format; no mechanism is named here). Each print of a row's line is engaged
  when its count passes the row's rule, else available_off: the build prints the counter and it did not move. A row
  whose line is not in the log has no prints and a `why` by name (not_present): this log cannot tell a build without
  the mechanism from one that prints only when it is on, so it is never called engaged or off. facts: the rows' other
  lines in words. A row missing a field or naming a group its line has not is refused by name."""
  rows = sab._adapter(engine).get("engagement")
  if not rows:
    return {"missing": f"no engagement rows for {engine} (data/engine_adapters.json engines.{engine}.engagement)"}
  def read(r):
    got = [{k: v or "0" for k, v in m.groupdict().items()} for m in re.finditer(r["line"], text)]   # an optional part the engine left out: none of it
    return got[-1:] if r["prints"] == "last" else got
  out: dict[str, Any] = {"mechanisms": [], "facts": []}
  for kind, r in [(k, r) for k in ("facts", "mechanisms") for r in rows[k]]:
    try:
      if kind == "facts":
        out[kind] += [{"name": r["name"], "prints": [r["says"].format(**g) for g in got]}] if (got := read(r)) else []
        continue
      prints = []
      for g in read(r):
        n, rule = sum(int(g[k]) for k in r["count"]), r["engaged"]
        of = sum(int(g[k]) for k in r["of"]) if "share" in rule else None
        on = n > rule["above"] if of is None else of > 0 and n / of >= rule["share"]
        prints.append({"state": "engaged" if on else "available_off", "count": n, **({} if of is None else {"of": of}), "says": r["says"].format(**g)})
      why = (f"a '{r['head']}' line the row's pattern does not read (the row is out of date)" if r["head"] in text else
             f"no '{r['head']}' line" + (f" ({r['printed']})" if r.get("printed") else ""))
      out[kind].append({"name": r["name"], "switch": {s: env.get(s) for s in r["switch"]}, "saves": r["saves"], "prints": prints, **({} if prints else {"why": why})})
    except (KeyError, TypeError, ValueError) as e:
      raise sab.Refused(f"engagement row {r.get('name')!r} of {engine} (data/engine_adapters.json): {type(e).__name__} {e}") from e
  runtime={}
  sab.switch_ignored(text,engine,env,arm=runtime)
  for field in ("graph_precapture","graph_backend","graph_setup","program_submissions","width_coverage","engagement_pieces"):
    data=runtime.get(field)
    if data:
      out[field]=data
      if field=="width_coverage": lines=[f"{k}={v}" for k,v in data.items()]
      elif field=="engagement_pieces": lines=[f"{k} engaged={v['engaged']} refused={v['refused']} reason={v['reason'] or '-'}" for k,v in data.items()]
      else: lines=list(data.values()) if isinstance(data,dict) else [" ".join(f"{k}={v}" for k,v in d.items()) for d in data]
      out["facts"].append({"name":field,"prints":lines})
  return out


def engagement_runs(record:dict[str, Any], out:pathlib.Path) -> dict[str, Any]:
  """Each valid run's engagement audit from its server log in the record's folder, under the switches it ran with."""
  got = {}
  for a in record["arms"]:
    if a.get("valid"):
      log, env = sab.log_of(out, a), {**(record["inputs"].get("server_env") or {}), **(a.get("switches") or {})}
      got[f"{a['name']}#{_k(a) + 1}"] = {"log": f"logs/{log.name}", **(engagement(log.read_text(errors="replace"), record["inputs"]["engine"], env)
                                                                     if log.is_file() else {"missing": "the run's server log is not in the record's folder"})}
  # Compare only corresponding planned runs. Different counts can also
  # reflect different replies, so this is an attribution warning.
  for pair in {key.rsplit("#",1)[1] for key in got}:
    runs=[v for k,v in got.items() if k.endswith("#"+pair)]
    if len(runs)<2: continue
    for field in ("graph_precapture","graph_backend"):
      values=[sorted(json.dumps(r,sort_keys=True) for r in v.get(field,[])) for v in runs]
      if not all(values): status="unknown: incomplete counters"
      elif any(v!=values[0] for v in values): status="runtime differs: no kernel-only attribution"
      else: status="matched counters"
      for v in runs: v.setdefault("runtime_comparison",{})[field]=status
  return got


def engagement_lines(got:Mapping[str, Any]) -> list[str]:
  """The audit's block, a run at a time: off first, then engaged, then the rows this log has no line of, then the facts.
  [k/n]: the k-th of the n prints of a line (an engine context or device each, in log order). A run that reads as an
  earlier run of its arm is one line."""
  out, seen = [], {}
  for run, e in got.items():
    body = {k: v for k, v in e.items() if k not in ("log","runtime_comparison")}
    same = next((r for r, b in seen.items() if b == body and r.split("#")[0] == run.split("#")[0]), None)
    seen[run] = body
    if same or "missing" in e:
      out.append(f"engagement audit {run} ({e['log']}): " + (f"as {same}" if same else e["missing"]))
      if "missing" not in e: out.extend(f"  {key}: {value}" for key,value in e.get("runtime_comparison",{}).items())
      continue
    out.append(f"engagement audit {run} ({e['log']}; the engine's own counters; [k/n] = print k of the n an engine context or device each made, in log order):")
    for key,value in e.get("runtime_comparison",{}).items():
      out.append(f"  {key}: {value}")
    for state, word in ENGAGEMENT.items():
      for m in e["mechanisms"]:
        says: dict[str, list[str]] = {}
        for i, p in enumerate(m["prints"]):
          if p["state"] == state:
            says.setdefault(p["says"], []).append(str(i + 1))
        if says or (state == "not_present" and not m["prints"]):
          n = len(m["prints"])
          out.append(f"  {word}: {m['name']} (" + ", ".join(f"{s} unset" if v is None else f"{s}={v}" for s, v in m["switch"].items()) + "): " +
                     ("; ".join(s + (f" [{', '.join(ks)}/{n}]" if n > 1 else "") for s, ks in says.items()) or m["why"]) +
                     (f". Saves {m['saves']}" if state == "available_off" else ""))
    out += [f"  fact: {f['name']}: " + "; ".join(s + (f" [{i + 1}/{len(f['prints'])}]" if len(f["prints"]) > 1 else "") for i, s in enumerate(f["prints"])) for f in e["facts"]]
  return out
