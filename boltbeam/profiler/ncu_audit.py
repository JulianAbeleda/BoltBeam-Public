"""Side-by-side NCU audit (ours vs a reference, per projection shape) with a research queue.

Per (role, M) measured on both sides: the GEMM kernel and the auxiliary kernels (split-K reductions, hi/lo sums),
their launch facts and counters, the logical op's roofline, and the gap decomposed into KNOWN limiters --
  * ``aux_kernels``: auxiliary kernel time (ours - reference);
  * ``rows``: our GEMM runs ``gemm_rows_per_token`` rows per token (hi/lo); the model floor ratio of the derived
    space at M vs at the rows we run prices the extra rows;
  * ``wave_tail``: SM quantization of each GEMM's measured grid (idle SM share of its time), ours - reference;
  * ``stall_excess:<reason>``: for each named stall reason, the excess share of ours over the reference applied to
    our remaining busy GEMM time;
-- and the remainder is reported as ``unexplained`` with its size, never folded into another bucket (negative means
the known buckets over-attribute).  Buckets plus ``unexplained`` sum exactly to the gap.  Shapes are ranked into a
research queue by unexplained share of our time.

Technique detection: each kernel's SASS opcode census (ncu ``sass__inst_executed_per_opcode`` instances, or a
``cuobjdump -sass`` listing) is mapped through ``data/sass_technique_taxonomy.json``.  An opcode the reference executes
that the taxonomy does not map is an UNKNOWN TECHNIQUE (with counts and kernel name); a mapped technique the reference
uses and ours does not is a technique gap, annotated with the lowering fact that says whether we could emit it.
"""
from __future__ import annotations

import json, math, pathlib, re
from collections import Counter
from typing import Any, Iterable, Mapping

from boltbeam.profiler.ncu_counters import _CENSUS, load_counters
from boltbeam.core.refused import owner_import   # owner tooling (exp only), refused by name where absent

SCHEMA = "boltbeam.ncu_audit.v1"
TAXONOMY_PATH = pathlib.Path(__file__).resolve().parents[1] / "data" / "sass_technique_taxonomy.json"
NAMED_STALLS = ("mio_throttle", "barrier", "long_scoreboard", "short_scoreboard", "lg_throttle", "math_pipe_throttle",
                "wait", "not_selected", "dispatch_stall", "no_instruction", "tex_throttle", "drain", "membar", "branch_resolving")


# ---- opcode census and techniques ---------------------------------------------------------------------------------

_SASS_LINE = re.compile(r"^\s+/\*[0-9a-f]+\*/\s+(?:@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_]*)")


def census_from_ncu(value:str) -> dict[str, int]:
  """``sass__inst_executed_per_opcode`` exported with instance values: ``TOTAL (HMMA: 1718528; LDSM: 647736; ...)``."""
  return {op: int(n) for op, n in _CENSUS.findall(value or "")}


def census_from_sass(text:str) -> dict[str, int]:
  """Static census from ``cuobjdump -sass`` text: one count per instruction in the listing."""
  return dict(Counter(m.group(1) for line in text.splitlines() if (m := _SASS_LINE.match(line))))


def load_taxonomy(path:str | pathlib.Path=TAXONOMY_PATH) -> dict[str, Any]:
  data = json.loads(pathlib.Path(path).read_text())
  if data.get("schema") != "boltbeam.sass_technique_taxonomy.v1": raise ValueError("not a SASS technique taxonomy")
  opcode_to = {}
  for technique, spec in data["techniques"].items():
    for op in spec["opcodes"]:
      if op in opcode_to: raise ValueError(f"opcode {op} mapped twice")
      opcode_to[op] = technique
  return {"techniques": data["techniques"], "opcode_to_technique": opcode_to}


def technique_diff(reference:Mapping[str, int], ours:Mapping[str, int] | None, taxonomy:Mapping[str, Any], *,
                   lowering:Mapping[str, Any] | None=None, reference_kernel:str | None=None) -> dict[str, Any]:
  to_tech = taxonomy["opcode_to_technique"]
  unknown = [{"opcode": op, "count": n, "kernel": reference_kernel} for op, n in sorted(reference.items()) if op not in to_tech and n > 0]
  gaps = []
  if ours is not None:
    per = lambda census: Counter({t: 0 for t in taxonomy["techniques"]}) + Counter(
      {to_tech[op]: n for op, n in census.items() if op in to_tech})
    ref_t, ours_t = per(reference), per(ours)
    for technique, n in sorted(ref_t.items()):
      fact = taxonomy["techniques"][technique]["lowering_fact"]
      if fact is not None and n > 0 and ours_t.get(technique, 0) == 0:   # only strategy choices, not epilogue noise
        gaps.append({"technique": technique, "reference_count": n, "lowering_fact": fact,
                     "lowering_can_emit": None if fact is None or lowering is None else bool(lowering.get(fact))})
  return {"unknown_techniques": unknown, "technique_gaps": gaps}


# ---- per-shape side by side ---------------------------------------------------------------------------------------

def _ctas(grid:str | None) -> int | None:
  nums = [int(x) for x in re.findall(r"\d+", grid or "")]
  return math.prod(nums) if nums else None


def _sm_efficiency(ctas:int | None, sm_count:int) -> float | None:
  if not ctas: return None
  return ctas / (math.ceil(ctas / sm_count) * sm_count)


def _stall_shares(row:Mapping[str, Any]) -> dict[str, float]:
  return {s["reason"]: float(s["pct"]) for s in row.get("top_stall_reasons", ())}


def _side(rows:list[dict[str, Any]]) -> dict[str, Any]:
  gemms = [r for r in rows if not r.get("aux")]
  gemm = max(gemms, key=lambda r: r["duration_us"])   # the representative launch for counters/grid
  total, gemm_us = sum(r["duration_us"] for r in rows), sum(r["duration_us"] for r in gemms)
  return {"gemm": gemm, "total_us": total, "gemm_us": gemm_us, "aux_us": total - gemm_us,
          "kernels": len(rows), "gemm_launches": len(gemms)}


def audit(counters:Iterable[Mapping[str, Any]], dims:Mapping[str, tuple[int, int]], *, machine=None, lowering=None,
          gemm_rows_per_token:int=2, census:Mapping[str, Mapping[str, int]] | None=None, taxonomy:Mapping[str, Any] | None=None) -> dict[str, Any]:
  """``counters``: counters documents (either side, either schema); ``dims``: role -> (N, K) of the logical op;
  ``census``: kernel name (or prefix) -> opcode census for kernels whose counters carry none."""
  from boltbeam.search.gemm_strategy import Shape, derive_space, estimate, prune, roofline_us
  taxonomy = taxonomy or load_taxonomy()
  groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
  for doc in counters:
    for r in load_counters(doc)["rows"]:
      if r.get("role") is None: continue
      groups.setdefault((r["side"], r["role"], r["m"]), []).append(r)
  sm_count = machine.sm_count if machine is not None else None
  lowering_facts = None if lowering is None else {f: getattr(lowering, f) for f in lowering.__dataclass_fields__}

  def floor_us(m, n, k):
    shape = Shape(m, n, k)
    kept = prune(machine, lowering, shape, derive_space(machine, lowering, shape))
    return estimate(machine, lowering, shape, kept[0]).model_us if kept else None

  def census_of(row):
    if row.get("opcode_census"): return row["opcode_census"]
    for key, value in (census or {}).items():
      if (row["kernel"] or "").startswith(key) or key in (row["kernel"] or ""): return value
    return None

  out = []
  for (side, role, m), rows in sorted(groups.items()):
    if side != "ours" or ("reference", role, m) not in groups or role not in dims: continue
    ours, ref = _side(rows), _side(groups[("reference", role, m)])
    n, k = dims[role]
    row: dict[str, Any] = {"role": role, "m": m, "n": n, "k": k, "gemm_rows": m * gemm_rows_per_token}
    for label, s in (("ours", ours), ("reference", ref)):
      g = s["gemm"]
      row[label] = {"total_us": round(s["total_us"], 3), "gemm_us": round(s["gemm_us"], 3), "aux_us": round(s["aux_us"], 3),
                    "kernels": s["kernels"], "gemm_kernel": g["kernel"], "grid": g["grid"], "block": g["block"],
                    "registers_per_thread": g["registers_per_thread"],
                    "shared_bytes": None if g.get("static_shared_bytes") is None else g["static_shared_bytes"] + g["dynamic_shared_bytes"],
                    "achieved_occupancy_pct": g["achieved_occupancy_pct"], "tensor_pipe_util_pct": g["tensor_pipe_util_pct"],
                    "dram_tbps": None if g["dram_throughput_bytes_per_sec"] is None else round(g["dram_throughput_bytes_per_sec"] / 1e12, 3), "top_stall_reasons": g["top_stall_reasons"]}
    gap = ours["total_us"] - ref["total_us"]
    buckets: dict[str, float] = {"aux_kernels": ours["aux_us"] - ref["aux_us"]}
    rows_share = 0.0
    if machine is not None and lowering is not None:
      row["roofline_us"] = round(roofline_us(machine, lowering, Shape(m, n, k)), 3)
      if row["gemm_rows"] != m:
        f_m, f_rows = floor_us(m, n, k), floor_us(row["gemm_rows"], n, k)
        if f_m and f_rows: rows_share = max(0.0, 1.0 - f_m / f_rows)
    buckets["rows"] = ours["gemm_us"] * rows_share
    eff_o = _sm_efficiency(_ctas(ours["gemm"]["grid"]), sm_count) if sm_count else None
    eff_r = _sm_efficiency(_ctas(ref["gemm"]["grid"]), sm_count) if sm_count else None
    tail_o = ours["gemm_us"] * (1 - eff_o) if eff_o is not None else 0.0
    tail_r = ref["gemm_us"] * (1 - eff_r) if eff_r is not None else 0.0
    buckets["wave_tail"] = tail_o - tail_r
    busy = max(0.0, ours["gemm_us"] - buckets["rows"] - tail_o)
    so, sr = _stall_shares(ours["gemm"]), _stall_shares(ref["gemm"])
    for reason in NAMED_STALLS:
      excess = so.get(reason, 0.0) - sr.get(reason, 0.0)
      if excess > 0: buckets[f"stall_excess:{reason}"] = busy * excess / 100.0
    unexplained = gap - sum(buckets.values())
    row["gap_vs_reference"] = {"total_us": round(gap, 3), "known": {k2: round(v, 3) for k2, v in buckets.items()},
                               "unexplained_us": round(unexplained, 3),
                               "unexplained_share_of_ours": round(unexplained / ours["total_us"], 4) if ours["total_us"] else None}
    if "roofline_us" in row:
      gap_r = ours["total_us"] - row["roofline_us"]
      known_r = {"aux_kernels": ours["aux_us"], "rows": buckets["rows"], "wave_tail": tail_o}
      row["gap_vs_roofline"] = {"total_us": round(gap_r, 3), "known": {k2: round(v, 3) for k2, v in known_r.items()},
                                "unexplained_us": round(gap_r - sum(known_r.values()), 3)}
    ref_census, ours_census = census_of(ref["gemm"]), census_of(ours["gemm"])
    if ref_census:
      row["techniques"] = technique_diff(ref_census, ours_census, taxonomy, lowering=lowering_facts, reference_kernel=ref["gemm"]["kernel"])
    out.append(row)
  queue = sorted((r for r in out), key=lambda r: -abs(r["gap_vs_reference"]["unexplained_share_of_ours"] or 0.0))
  unknown = [dict(u, role=r["role"], m=r["m"]) for r in out for u in r.get("techniques", {}).get("unknown_techniques", ())]
  return {"schema": SCHEMA, "gemm_rows_per_token": gemm_rows_per_token, "named_stalls": list(NAMED_STALLS), "rows": out,
          "research_queue": {"unexplained": [{"role": r["role"], "m": r["m"], **{k2: r["gap_vs_reference"][k2] for k2 in
                                               ("unexplained_us", "unexplained_share_of_ours", "total_us")}} for r in queue],
                             "unknown_techniques": unknown,
                             "technique_gaps": [dict(g, role=r["role"], m=r["m"]) for r in out for g in r.get("techniques", {}).get("technique_gaps", ())]}}


def pair(counters:Iterable[Mapping[str, Any]], reference:str, ours:str, taxonomy:Mapping[str, Any] | None=None, per_side:bool = False) -> dict[str, Any]:
  """Any two kernels side by side (no GEMM shape): each a part of a kernel name (ncu prints the signature) over every row
  of the counters documents. A side is one instance at one launch shape (kernel, grid, block): its median launch's time
  and facts, executed instructions per opcode (the launches' mean) and by technique; then ours - reference per opcode,
  largest first, as a share of the instructions ours adds. Times are ncu's (caches flushed, one kernel at a time), not
  wall times. Refused by name: an empty or shared part, no launch, mixed instances, no census, no time. per_side: the two
  documents are the two sides' own collections (--pair --collect: reference, then ours), each side read from its own, so
  one kernel may face itself (an A/B of the same kernel under two settings)."""
  to_tech = (taxonomy or load_taxonomy())["opcode_to_technique"]
  docs = list(counters)
  if per_side and len(docs) != 2: raise ValueError("per side: two counters documents, reference then ours")
  own = [load_counters(d)["rows"] for d in docs]
  rows = [r for o in own for r in o]
  if not reference or not ours: raise ValueError("an empty kernel name part")
  def side(part, other, at=None):
    mine = [r for r in (at if at is not None else rows) if part in (r.get("kernel") or "")]
    mine = [r for r in mine if r.get("kernel") == part] or mine   # a part that is one kernel's whole name names that kernel (a generated planes_x beside its planes_x_q)
    if not mine: raise ValueError(f"no launch of a kernel whose name holds {part!r}: the documents hold {sorted({(r.get('kernel') or '')[:60] for r in (at if at is not None else rows)})}")
    if at is None and any(other in r["kernel"] for r in mine): raise ValueError(f"{part!r} and {other!r} name the same launches: parts that tell the two kernels apart")
    if len(groups := sorted({(r["kernel"][:60], r.get("grid"), r.get("block")) for r in mine})) > 1: raise ValueError(f"{part!r} holds {len(groups)} instances or launch shapes, name one (or collect one): {groups}")
    if any(not r.get("duration_us") for r in mine): raise ValueError(f"{part!r}: a launch with no time (gpu__time_duration.sum)")
    if any(bool(r.get("opcode_census")) != bool(mine[0].get("opcode_census")) for r in mine): raise ValueError(f"{part!r}: some launches carry an opcode census and some not: one collection a side")
    mid, ops, tech = sorted(mine, key=lambda r: r["duration_us"])[len(mine) // 2], Counter(), Counter()
    for r in mine: ops.update(r.get("opcode_census") or {})
    ops = {op: n / len(mine) for op, n in ops.items()}
    for op, n in ops.items(): tech[to_tech.get(op, "unmapped")] += n
    return {"kernel": mid["kernel"], "launches": len(mine), "duration_us": mid["duration_us"], "instructions": sum(ops.values()),
            "opcodes": ops, "techniques": dict(tech), "unmapped_opcodes": sorted(op for op in ops if op not in to_tech),
            "census": bool(mine[0].get("opcode_census")), "metric_launches": [{"metrics": r["metrics"], "units": r.get("metric_units") or {}} for r in mine if r.get("metrics")],
            **{k: mid.get(k) for k in ("grid", "block", "registers_per_thread", "static_shared_bytes", "achieved_occupancy_pct", "top_stall_reasons")}}
  ref, our = side(reference, ours, own[0] if per_side else None), side(ours, reference, own[1] if per_side else None)
  gap = sorted(({"opcode": op, "technique": to_tech.get(op, "unmapped"), "reference": ref["opcodes"].get(op, 0.0), "ours": our["opcodes"].get(op, 0.0),
                 "extra": our["opcodes"].get(op, 0.0) - ref["opcodes"].get(op, 0.0)} for op in set(ref["opcodes"]) | set(our["opcodes"])), key=lambda g: -abs(g["extra"]))
  added = sum(g["extra"] for g in gap if g["extra"] > 0)
  for g in gap: g["share_of_added"] = g["extra"] / added if added else None
  if not (ref["census"] and our["census"]): gap, added = [], 0.0   # a --metrics record: no opcode census to rank
  return {"schema": "boltbeam.ncu_kernel_pair.v1", "times": "ncu's: caches flushed before each launch, one kernel at a time (not wall times)", "reference": ref, "ours": our,
          "time_ratio": our["duration_us"] / ref["duration_us"], "instruction_ratio": our["instructions"] / ref["instructions"] if ref["instructions"] and our["census"] else None,
          "instructions_added": added, "opcode_gap": gap, **({} if ref["census"] and our["census"] else {"opcode_gap_note": "no opcode census on a side (a --metrics record): the opcodes are not ranked"})}


def pair_lines(doc:Mapping[str, Any], top:int=25) -> list[str]:
  r, o = doc["reference"], doc["ours"]
  out = [*kernel_diff_lines(doc), f"ours {o['kernel'][:60]} against reference {r['kernel'][:60]}, under ncu (caches flushed, one kernel at a time; not wall times): "
         f"{o['duration_us']:.1f} / {r['duration_us']:.1f} us ({doc['time_ratio']:.2f}x)" + (f", instructions {o['instructions']:.4g} / {r['instructions']:.4g} ({doc['instruction_ratio']:.2f}x)" if doc["instruction_ratio"] else "")]
  for name, s in (("reference", r), ("ours", o)):
    stalls = ", ".join(f"{x['reason']} {x['pct']:.0f}%" for x in s["top_stall_reasons"] or ())
    out.append(f"  {name}: {s['launches']} launches, grid {s['grid']} block {s['block']}, {s['registers_per_thread']} registers, occupancy {s['achieved_occupancy_pct']}; stalls {stalls or 'not collected'}"
               + (f"; unmapped opcodes {s['unmapped_opcodes']}" if s["unmapped_opcodes"] else ""))
  out.append("  opcode (technique): reference -> ours, extra (share of the instructions ours adds)" if doc["opcode_gap"] else f"  {doc.get('opcode_gap_note', 'no opcode differs')}")
  out += [f"  {g['opcode']} ({g['technique']}): {g['reference']:.4g} -> {g['ours']:.4g}, {g['extra']:+.4g}" + ("" if g["share_of_added"] is None else f" ({g['share_of_added'] * 100:+.1f}%)")
          for g in doc["opcode_gap"][:top]]
  if lines := doc.get("stall_lines"):   # ncu-audit --pair --source: per SASS line, each side
    from boltbeam.profiler.importers.ncu_source import stall_line_text
    for name in ("reference", "ours"):
      out += [f"stall lines, {name} ({lines[name]['source']}):", *stall_line_text(lines[name])]
  return out


def markdown(doc:Mapping[str, Any]) -> str:
  lines = ["| role | M | ours us (GEMM+aux) | vLLM us | roofline us | ours grid/regs/occ/TP/DRAM | ref grid/regs/occ/TP/DRAM | ours top stalls | gap us | known buckets | UNEXPLAINED us |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
  pct = lambda v: "-" if v is None else f"{v:.0f}%"
  side = lambda s: f"{s['grid']} / {s['registers_per_thread']} / {pct(s['achieved_occupancy_pct'])} / {pct(s['tensor_pipe_util_pct'])} / {s['dram_tbps']}"
  for r in doc["rows"]:
    g = r["gap_vs_reference"]
    known = ", ".join(f"{k}={v}" for k, v in g["known"].items() if abs(v) >= 0.05)
    stalls = ", ".join(f"{s['reason']} {s['pct']:.0f}%" for s in r["ours"]["top_stall_reasons"])
    lines.append(f"| {r['role']} | {r['m']} | {r['ours']['total_us']} ({r['ours']['gemm_us']}+{r['ours']['aux_us']}) | {r['reference']['total_us']} | "
                 f"{r.get('roofline_us', '-')} | {side(r['ours'])} | {side(r['reference'])} | {stalls} | {g['total_us']} | {known} | {g['unexplained_us']} |")
  q = doc["research_queue"]
  lines += ["", "## Research queue", "", "Unexplained residual, largest share of our time first:", ""]
  lines += [f"- {u['role']} M={u['m']}: {u['unexplained_us']} us unexplained of a {u['total_us']} us gap "
            f"({(u['unexplained_share_of_ours'] or 0) * 100:.1f}% of ours)" for u in q["unexplained"][:15]]
  lines += ["", "Unknown techniques (reference opcodes the taxonomy does not map):", ""]
  lines += [f"- {u['opcode']} x{u['count']} in {u['kernel']} ({u['role']} M={u['m']})" for u in q["unknown_techniques"]] or ["- none"]
  lines += ["", "Technique gaps (reference uses, ours does not):", ""]
  lines += [f"- {g['technique']} ({g['role']} M={g['m']}): reference {g['reference_count']}; lowering fact {g['lowering_fact']} = "
            f"{g['lowering_can_emit']}" for g in q["technique_gaps"]] or ["- none"]
  return "\n".join(lines) + "\n"


# ---- kernel-diff: two kernels' absolute memory counters on the same inputs, read as causes ----------------------------
# absorb-20261204 KD (12-07): in both known speed gaps the cause was the top memory-volume delta per launch with the
# output fixed, and a raw opcode ranking put codegen noise (MOV/IMAD) above it. So: rank the counters of
# data/counter_registry.json kernel_diff by tier (DRAM bytes, L2, L1, shared, instructions; stall shares and launch facts
# are context), then by ratio; read each side's extra loop-body global loads off the source page (importers/ncu_source
# memory_lines, line_diff); normalise DRAM bytes to the window's KV and the mask's live part (a capture); and say each
# cause the rows name, with its generator term. A cause, not a gain: what a cause costs is a timed question.

REGISTRY_PATH = pathlib.Path(__file__).resolve().parents[1] / "data" / "counter_registry.json"
_BYTES = {"byte": 1.0, "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9, "tbyte": 1e12}   # ncu's byte prefixes are decimal


def kernel_diff_rows(target:str, path:str | pathlib.Path = REGISTRY_PATH) -> dict[str, Any]:
  """The kernel_diff block and the chip's counter rows; a chip with no rows refused by name."""
  data = json.loads(pathlib.Path(path).read_text())["kernel_diff"]
  if target not in data["metric_sets"]:
    raise ValueError(f"no kernel_diff metric set for {target!r} in {path} (rows for {', '.join(sorted(data['metric_sets']))}): add the chip's ncu metric names there")
  return {**data, "metrics": data["metric_sets"][target], "target": target}


_NS = {"nsecond": 1.0, "ns": 1.0, "usecond": 1e3, "us": 1e3, "msecond": 1e6, "ms": 1e6, "second": 1e9, "s": 1e9}


def _arm(side:Mapping[str, Any], rows:Mapping[str, Any]) -> dict[str, dict[str, float]]:
  """Per counter row the side's launches: mean and spread (max - min) in the row's unit (bytes scaled from ncu's unit row)."""
  out = {}
  for d in rows["metrics"]:
    vals = []
    for launch in side.get("metric_launches") or ():
      if (v := launch["metrics"].get(d["metric"])) is None: break
      if d["unit"] == "bytes":
        if not (u := (launch["units"].get(d["metric"]) or "").strip().lower()): raise ValueError(f"{d['metric']}: the record keeps no unit for it (collected before metric_units): collect it again")
        if u not in _BYTES: raise ValueError(f"{d['metric']}: byte unit {u!r} unknown (ncu's unit row)")
        v *= _BYTES[u]
      elif d["unit"] == "ns":   # a duration row: ncu prints it in the unit that fits each launch (nsecond .. msecond)
        u = ((launch.get("units") or {}).get(d["metric"]) or "nsecond").strip().lower()
        if u not in _NS: raise ValueError(f"{d['metric']}: time unit {u!r} unknown (ncu's unit row)")
        v *= _NS[u]
      vals.append(v)
    else:
      if vals: out[d["name"]] = {"mean": sum(vals) / len(vals), "spread": max(vals) - min(vals), "launches": len(vals)}
  return out


def _signed_arm(record,signed,digest):
  arm,=record["arms"]
  version=arm["binary"].get("version") or ""
  revision=re.search(r"commit ([a-fA-F0-9]{9,40})\b",version)
  if not revision or not any(b.startswith(revision[1]) for b in signed["engine"]["builds"]) or record["inputs"]["engine"]!=signed["engine"]["name"]:
    raise ValueError("session signed build differs")
  if digest not in arm["files"].values() or arm["kernel_load"]["dropped"] or arm["kernel_load"]["refused"] or arm["kernel_load"].get("failure"):
    raise ValueError("signed manifest missing, dropped or refused")
  if set(arm["kernel_load"]["loaded"])!={e["id"] for e in signed["entries"]}: raise ValueError("loaded entries differ from signed manifest")
  if record.get("stopped") or not arm.get("turns") or arm.get("why") or not arm.get("valid") or arm.get("not_loaded"):
    raise ValueError(f"session did not pass: {arm.get('why')}")
  return arm


def sample_families(manifest,session,output,target,math_manifest=None):
  """Plan from historical first dispatches. Only independent cold requests may be moved before earlier history."""
  import hashlib
  from boltbeam.collectors.session_ab import log_of, _adapter
  raw=pathlib.Path(manifest).read_bytes()
  signed,digest=json.loads(raw),hashlib.sha256(raw).hexdigest()
  record=json.loads(pathlib.Path(session).read_text())
  arm=_signed_arm(record,signed,digest)
  inp=record["inputs"]
  source=pathlib.Path(inp["session"]["path"]).read_bytes()
  if hashlib.sha256(source).hexdigest()!=inp["session"]["sha256"] or inp["turns"][0]!=1 or inp["history"]!="recorded":
    raise ValueError("need unchanged recorded history from turn 1")
  fixture=json.loads(source)
  engine=_adapter(inp["engine"])
  hit,end=re.compile(engine["kernel_list"]["log"]["matched"]),re.compile(engine["request_log"]["eval_time"])
  turns=0
  seen={}
  with log_of(pathlib.Path(session).parent,arm).open(errors="replace") as log:
    for line in log:
      if (m:=hit.search(line)): seen.setdefault(m[1],turns)
      if (m:=end.search(line)) and not m["prompt"]: turns+=1
  if turns!=len(arm["turns"])+2 or set(seen)!=set(arm["kernel_load"]["matched"]):
    raise ValueError(f"session log must align with both warmups and every request and match: {turns} completions, {len(seen)} first matches")
  groups={}
  order={e:i for i,e in enumerate(seen)}
  def footprint(e,l):
    # Selection heuristic only. Never substitute allocation size for required traffic.
    ops=e.get("match",{}).get("ops",[])
    shapes=[ops[a["node"]]["src_ne"][a["src"]] for a in l.get("args",[]) if
            isinstance(a.get("node"),int) and a.get("src",-1)>=0 and "src_ne" in ops[a["node"]]]
    size=lambda ne:math.prod(ne) if ne and all(n>0 for n in ne) else 0
    return max([size(ne) for ne in shapes]+[0]),max([size(o.get("ne")) for o in ops]+[0])
  for e in signed["entries"]:
    if e["target"]!=target: raise ValueError(f"{e['id']}: wrong target")
    group=groups.setdefault(e["evidence"]["family"],[])
    if e["id"] in seen and seen[e["id"]]<=len(arm["turns"]):
      for i,l in enumerate(e.get("launches") or [e]):
        group.append((seen[e["id"]],order[e["id"]],i,e["id"],l["kernel"]["symbol"],footprint(e,l)))
  selected={f:min(g)[0] for f,g in groups.items() if g}
  cold={i for i,t in enumerate(fixture["turns"],1) if (t.get("request") or {}).get("body",{}).get("cache_prompt") is False}
  prefix=max(set(selected.values())-cold|{1})
  indices=sorted(set(range(1,prefix+1))|set(selected.values())-{0})
  # A CHECK receipt is only valid with the complete witness session, including boundary tripwires.
  direct=None
  if arm.get("switches",{}).get("GGML_ARCHIVE_BINDING"):
    indices=list(range(1,len(arm["turns"])+1))
  choices={f:max((x for x in g if x[0] in indices or not x[0]),key=lambda x:(x[-1],-x[1],-x[2])) for f,g in groups.items() if g}
  if arm.get("switches",{}).get("GGML_ARCHIVE_BINDING"):
    direct=_archived_spans(session,[dict(kernel=x[4]) for x in choices.values()],capture=bool(arm.get("captures")))
  preview={}
  if math_manifest:
    if direct is None: raise ValueError("math preflight requires archived CHECK")
    annotations,_=_annotations(signed,math_manifest)
    entries={e["id"]:e for e in signed["entries"]}
    for family,(_,_,_,key,symbol,_) in choices.items():
      if key not in direct or family not in ("region_mmf.route","prompt_short_conv"): continue
      p=dict(entry=key,family=family,symbol=symbol,first_spans=direct[key])
      preview[family]=_captured_math(entries[key],manifest,annotations,p,None,None)
    if not preview: raise ValueError("no supported archived reads")
  fixture["turns"]=[fixture["turns"][i-1] for i in indices]
  data=json.dumps(fixture).encode()
  with pathlib.Path(output).open("xb") as dst: dst.write(data)
  return dict(sample_from=str(session),manifest=str(manifest),manifest_sha256=digest,binary_sha256=arm["binary"]["sha256"],target=target,
              fixture_sha256=hashlib.sha256(data).hexdigest(),fixture=str(output),indices=indices,missing_families=sorted(groups.keys()-choices.keys()),
              choices={f:dict(turn=i,entry=e,symbol=s) for f,(i,_,_,e,s,_) in choices.items()},check_preflight=preview,
              archive_binding=arm.get("switches",{}).get("GGML_ARCHIVE_BINDING_SHA256"))


def sample_filter(plan,cmd):
  import hashlib
  if plan["missing_families"] or not plan["choices"]: raise ValueError("incomplete family plan")
  for key in ("manifest","fixture"):
    if hashlib.sha256(pathlib.Path(plan[key]).read_bytes()).hexdigest()!=plan[key+"_sha256"]: raise ValueError(f"{key} changed")
  if not all(x in cmd for x in ("session-ab","--count-only","--out","--session","--arm")) or "{pass}" not in cmd[cmd.index("--out")+1]:
    raise ValueError("sample requires count-only session-ab and distinct --out per {pass}")
  if cmd[cmd.index("--session")+1]!=plan["fixture"] or cmd.count("--arm")!=1 or plan["manifest"] not in cmd[cmd.index("--arm")+1]:
    raise ValueError("expected one arm with plan's signed list and session")
  if plan.get("archive_binding") and "GGML_ARCHIVE_BINDING_SHA256="+plan["archive_binding"] not in cmd[cmd.index("--arm")+1].split():
    raise ValueError("expected original archived CHECK binding")
  families=plan.get("sample_families",plan["choices"])
  if not families or set(families)-plan["choices"].keys(): raise ValueError(f"invalid sample families {families}")
  return "regex:^("+"|".join(re.escape(plan["choices"][f]["symbol"]) for f in families)+")$"


def _archived_spans(file,rows,*,capture=False):
  archive_window = owner_import("boltbeam.workflow.archive_window"); rv = owner_import("boltbeam.workflow.round_verify")
  snap=rv.Snapshots()
  f,_,_,_=rv._archived_run(pathlib.Path(file),snap,capture=capture)
  events=archive_window.events(f.text,"GGML_ARCHIVE_DIRECT")
  symbols=set()
  for event in events:
    for case in event["routes"].values() if "routes" in event else [event]:
      symbols.update(s["reference"]["symbol"] for s in case.get("stages",[case]))
      symbols.update(s["symbol"] for k in ("retained_prefix","retained_stages") for s in case.get(k,[]))
  if any(r["kernel"] in symbols for r in rows): raise ValueError(f"{file}: selected symbol overlaps the archived reference")
  snap.unchanged()
  return {e["entry"]:e["first_spans"] for e in events if "first_spans" in e}


def _session_profiles(path,doc,signed,digest,target):
  """Require every numbered application pass, original signed payload, identical requests, dispatch and full replies."""
  from boltbeam.profiler.ncu_counters import request
  p=doc["provenance"]
  cmd,plan=p["command"],p["family_plan"]
  filters=request(cmd)["filters"]
  if plan["manifest_sha256"]!=digest or plan["target"]!=target or filters["--kernel-name"]!=sample_filter(plan,cmd) or (
      filters["--filter-mode"],filters["--graph-profiling"],filters["--replay-mode"],filters["--launch-count"])!=(
      "per-launch-config","node","application","1"):
    raise ValueError(f"{path}: inconsistent profile plan or command")
  lines=pathlib.Path(p["source_report"]).with_suffix(".passes").read_text().splitlines()
  passes=len(lines)
  if lines!=[str(i+1) for i in range(passes)]: raise ValueError("nonconsecutive pass ledger")
  receipts=[]
  direct=None
  if passes<1 or passes>1024: raise ValueError(f"{path}: invalid replay pass count")
  for i in range(1,passes+1):
    file=pathlib.Path(cmd[cmd.index("--out")+1].replace("{pass}",str(i)))/"session_ab.json"
    record=json.loads(file.read_text())
    arm=_signed_arm(record,signed,digest)
    if arm["binary"]["sha256"]!=plan["binary_sha256"] or not record["inputs"]["count_only"] or (
        record["inputs"]["session"]["sha256"]!=plan["fixture_sha256"] or len(arm["turns"])!=len(plan["indices"])):
      raise ValueError(f"{file}: server or sample changed")
    matched=set(arm["kernel_load"]["matched"])
    if plan.get("archive_binding") and arm.get("switches",{}).get("GGML_ARCHIVE_BINDING_SHA256")!=plan["archive_binding"]:
      raise ValueError(f"{file}: missing original CHECK binding")
    if arm.get("switches",{}).get("GGML_ARCHIVE_BINDING"):
      spans=_archived_spans(file,doc["rows"])
      if receipts and direct!=spans: raise ValueError(f"{file}: archive preimages changed")
      direct=spans
    elif direct is not None: raise ValueError(f"{file}: archived CHECK missing")
    replies=[t["sha256"] for t in arm["turns"]]
    if not all(replies) or (receipts and (matched,replies)!=previous): raise ValueError(f"{file}: dispatch or outputs changed between passes")
    receipts.append(str(file))
    previous=matched,replies
  by_symbol={}
  for entry in signed["entries"]:
    if entry["id"] not in matched: continue
    for k in entry.get("launches") or [entry]:
      by_symbol.setdefault(k["kernel"]["symbol"],[]).append((entry,k))
  for symbol in sorted({r["kernel"] for r in doc["rows"]}):
    group=by_symbol.get(symbol,[])
    keys={(e["evidence"]["family"],e["target"],l["kernel"]["sha256"]) for e,l in group}
    if len(keys)!=1: raise ValueError(f"{symbol}: no unique signed family, target and payload")
    (family,chip,sha),=keys
    if chip!=target or family not in plan.get("sample_families",plan["choices"]) or plan["choices"][family]["symbol"]!=symbol:
      raise ValueError(f"{symbol}: wrong target or plan")
    for ordinal,row in enumerate(r for r in doc["rows"] if r["kernel"]==symbol):
      possible=[e["id"] for e,l in group if all(len(d:=re.findall(r"\d+",row[k]))==3 and all(
          isinstance(a,dict) or a==int(b) for a,b in zip(l["launch"][k],d,strict=True)) for k in ("grid","block"))]
      if not possible: raise ValueError(f"{symbol}: no compatible signed launch shape")
      if len(possible)!=1 or possible[0]!=plan["choices"][family]["entry"]:
        raise ValueError(f"{symbol}: ambiguous or unplanned dispatch")
      # GGML_ARCHIVE_DIRECT pins preimages only on the first dispatch. Later configs have no witnessed spans.
      evidence={}
      if direct is not None and ordinal==0:
        evidence["first_spans"]=direct[possible[0]]
      elif plan.get("archive_binding") and direct is None: raise ValueError(f"{symbol}: missing archived CHECK")
      yield dict(family=family,entry=possible[0],possible_entries=possible,symbol=symbol,sha256=sha,
                 grid=list(map(int,re.findall(r"\d+",row["grid"]))),block=row["block"],receipts=receipts,passes=passes,**evidence),[row]


def _attention_span(file,node,registry):
  import struct
  src={x["ext"]:x for x in node["src"] if x and x.get("ext")}
  if "mask" in src:
    w=window_facts(file,registry)
    if w["missing"] or not w.get("mask_live_cells"): raise ValueError("missing finite attention mask")
    return dict(cells=w["mask_live_cells"],pairs=w["mask_live_pairs"],columns=src["mask"]["ne"][1],source="finite mask")
  if "pos" not in src or "bin" in src: return None
  pos=src["pos"]
  cols=src["q"]["ne"][2]
  path=(file.parent/pos["file"]).resolve()
  if path.parent!=file.parent or pos["type"]!="i32" or pos["nb"][0]!=4 or pos["ne"][0]<cols:
    raise ValueError("position tensor layout")
  ids=struct.unpack_from(f"<{cols}i",path.read_bytes())
  if ids[0]<0 or ids!=tuple(range(ids[0],ids[0]+cols)): raise ValueError("non-contiguous captured attention positions")
  # The prompt graph stores n_swa following the subop, extent, scale and layer.
  span=node["op_params"][4] if "cell" in src else 0
  if "cell" in src and (span<=0 or src["cell"]["ne"][0]<span-1+cols): raise ValueError("invalid attention cell range")
  start=max(0,ids[0]-span+1) if span else 0
  return dict(cells=ids[-1]+1-start,pairs=sum(min(span,x+1) if span else x+1 for x in ids),
              columns=cols,source="captured positions",window=span)


def _direct_reads(m,spans,grid):
  """Check logical reads against verified first dispatch spans. A grid rounded to tiles cannot supply rows."""
  roles={("region_mmf.route","logits"):{"x":"src0","gate":"src1"},
         ("prompt_short_conv","short_conv"):{"cur":"current","past":"past","weights":"weights"}}.get((m["family"],m["op"]))
  if not roles: raise ValueError("unsupported archived read contract")
  args={a["role"]:t for a,t in zip(m["arguments"],m["shapes"],strict=True) if a["access"]=="read"}
  if args.keys()!=roles.keys(): raise ValueError("unexpected read roles")
  expected=list(m["grid"])
  for role,t in args.items():
    span,=[s for s in spans if s["roles"]==[roles[role]] and s["write"] is False]
    ne=t["ne"]
    if role=="cur":
      if ne[1:]!=[-1,1,1] or expected[0]!={"ne":[0,-1,1],"div":8}: raise ValueError("unknown row expression")
      rows=span["bytes"]//(4*ne[0])
      out,=[s for s in spans if s["roles"]==["output"] and s["write"] is True]
      if not t["ne_min"][1]<=rows<=t["ne_max"][1] or out["bytes"]!=span["bytes"]: raise ValueError("unbound current rows")
      ne[1]=rows
      expected[0]=(rows+7)//8
    if t["type"]!="f32" or min(ne)<=0 or 4*math.prod(ne)!=span["bytes"]: raise ValueError(f"{role}: archived input bytes")
  if grid is not None and expected!=grid: raise ValueError("first archive span does not match profiled grid")
  return expected


def _captured_math(signed,manifest,annotations,profile,grid,registry):
  import copy
  from boltbeam.workflow import routing, kernel_keys, session_map
  read_capture = owner_import("boltbeam.search.region_time", "read_capture")
  key=profile["entry"]
  entry=copy.deepcopy(annotations[key])
  if routing.runtime(entry)!=routing.runtime(signed) or entry["evidence"]["family"]!=profile["family"]:
    raise ValueError(f"{key}: signed launch differs from annotation")
  launches=entry.get("launches") or [entry]
  origin,=[m for m,l in zip(kernel_keys.launch_math(entry),launches,strict=True) if l["kernel"]["symbol"]==profile["symbol"]]
  if not origin["math"].get("shapes"): raise ValueError(f"{key}: missing annotated shapes")
  if "first_spans" in profile:
    expected=_direct_reads(origin["math"],profile["first_spans"],grid)
    return dict(session_map.operand_roofline(origin,{},grid=expected,traffic_only=True),archive_grid=expected)
  if "captured" not in profile: return dict(missing=f"{key}: capture required")
  file=pathlib.Path(profile["captured"])
  cap=json.loads(file.read_bytes())
  if cap["id"]!=key: raise ValueError(f"{key}: wrong capture")
  m=origin["math"]
  chip={}
  for arg,t in zip(m["arguments"],m["shapes"],strict=True):
    b=arg["binding"]
    if not t or "ne" not in t or -1 not in t["ne"] or "node" not in b: continue
    node=cap["nodes"][b["node"]]
    actual=node["out"] if b["src"]==-1 else node["src"][b["src"]]
    ne=actual["ne"][:len(t["ne"])]
    for i,(n,x) in enumerate(zip(t["ne"],ne,strict=True)):
      # ext_same compares a fixed dimension literally. Zero min/max placeholders are ignored for it.
      allowed=n==x if n!=-1 else (t.get("ne_min") or ne)[i]<=x<=t["ne_max"][i]
      if x<=0 or not allowed:
        raise ValueError(f"{key}: {arg['role']} capture extent outside math contract")
    t["ne"]=ne
  if m["op"]=="tile": chip["capture_span"]=_attention_span(file,cap["nodes"][0],registry)
  selected=None
  if m["family"]=="region_mmf.tiles":
    data=read_capture(file,entry,pathlib.Path(manifest),manifest_schema=json.loads(pathlib.Path(manifest).read_bytes())["schema"],original_input_layout=True)
    selected=routing.selected_experts(entry,data)
  if m["op"]=="indexed_max":
    lengths={x["ne"][0] for x in cap["nodes"][0]["src"] if x and x.get("ext") in ("bias_values","bias_ids")}
    if lengths: chip["sampler_bias"],=lengths
  if m["family"]=="controller_q8":
    n=cap["nodes"][0]["out"]["ne"][1]
    lo,hi=m["facts"]["runtime_rows"]
    if not lo<=n<=hi: raise ValueError(f"{key}: controller rows outside range")
    m["facts"]=dict(m["facts"],runtime_rows=[n,n])
  result=session_map.operand_roofline(origin,chip,grid=grid,traffic_only=True,selected=selected)
  if selected: result["selection"]=selected
  return result


def _annotations(signed,path):
  metadata=pathlib.Path(path).read_bytes()
  data=json.loads(metadata)
  annotations={e["id"]:e for e in data["entries"]}
  if annotations.keys()!={e["id"] for e in signed["entries"]} or len(annotations)!=len(data["entries"]) or data["engine"]!=signed["engine"]:
    raise ValueError("math annotation inventory or engine differs")
  return annotations,metadata


def _sample_bandwidth(stats,launches,bw):
  """A counter reconciliation on the profiled shape only. Stall samples are not elapsed time."""
  values={name:cell["mean"] for name,cell in stats.items()}
  duration=values.get("duration")
  dram=values.get("dram_bytes")
  if not duration or dram is None: return dict(missing="profiled duration and DRAM bytes on the same launches")
  if not all(math.isfinite(x) and x>=0 for x in (duration,dram)) or duration<=0:
    raise ValueError("invalid sampled traffic or duration")
  reads,hits=(values.get("l2_read_sectors_from_l1"+suffix) for suffix in ("","_hit"))
  if hits is not None and reads is not None and not 0<=hits<=reads: raise ValueError("invalid sampled L2 sector counts")
  def mean(key):
    vals=[r.get(key) for r in launches]
    return sum(vals)/len(vals) if vals and None not in vals else None
  return dict(duration_us=duration/1000,dram_gbs=dram/duration,dram_service_us=dram/bw/1000,
              residual_us=(duration-dram/bw)/1000,l2_read_hit_pct=100*hits/reads if reads and hits is not None else None,
              occupancy_pct=mean("achieved_occupancy_pct"),sm_throughput_pct=mean("sm_throughput_pct"),
              stall_samples=[r.get("top_stall_reasons") or None for r in launches],
              missing="matched timing intervention for causal split of residual among waits, compute and cache")


def profile_loads(manifest, counters, target, math_manifest=None):
  """Collect observed traffic on exact captured inputs. Cache traffic includes repeated reads and sector rounding.
  Compare only with the corresponding capture's required bytes. DRAM counters include writes and cache effects."""
  import hashlib
  raw=pathlib.Path(manifest).read_bytes()
  signed=json.loads(raw)
  digest=hashlib.sha256(raw).hexdigest()
  entries={e["id"]:e for e in signed["entries"]}
  if not entries or len(entries)!=len(signed["entries"]): raise ValueError("missing or duplicate entry")
  families={e["evidence"]["family"] for e in entries.values()}
  rows=kernel_diff_rows(target)
  metric=next(d["metric"] for d in rows["metrics"] if d["name"]=="global_ld_sectors")
  profiles=[]
  verified={}
  bandwidth=None
  if math_manifest:
    from boltbeam.target.targets import measured_roofline
    annotations,metadata=_annotations(signed,math_manifest)
    bandwidth=measured_roofline(target)["sources"]["memory_bandwidth_gbs"]
  def add(info,launches,path):
    for r in launches:
      if r["metric_units"].get(metric)!="sector" or metric not in r["metrics"]:
        raise ValueError(f"{path}: {info['symbol']} missing {metric} in sectors")
      if not math.isfinite(r["metrics"][metric]) or r["metrics"][metric]<0:
        raise ValueError(f"{path}: {info['symbol']} invalid sectors")
    stats=_arm(dict(metric_launches=[dict(metrics=r["metrics"],units=r["metric_units"]) for r in launches]),rows)
    profiles.append(dict(**info,counters=str(path),launches=len(launches),
                         **(dict(sample=_sample_bandwidth(stats,launches,bandwidth["value_gbs"])) if bandwidth else {}),
                         min_global_load_bytes=32*min(r["metrics"][metric] for r in launches),
                         global_load_bytes_per_launch=32*stats["global_ld_sectors"]["mean"],metrics=stats))
  for path in counters:
    doc=load_counters(json.loads(pathlib.Path(path).read_text()))
    if not doc["rows"]: raise ValueError(f"{path}: empty launch counters")
    if doc["provenance"].get("family_plan"):
      for info,launches in _session_profiles(path,doc,signed,digest,target): add(info,launches,path)
      continue
    cmd=doc["provenance"]["command"]
    if not isinstance(cmd,list) or "region-time" not in cmd or "--captured-reference" not in cmd or cmd.count("--out")!=1:
      raise ValueError(f"{path}: missing captured region-time receipt")
    receipt=cmd[cmd.index("--out")+1]
    run=json.loads(pathlib.Path(receipt).read_text())
    entry=entries[run["entry"]]
    cap=run["captured"]["provenance"]
    exact=run["identity"]["exact"]
    if entry["target"]!=target or cap.get("captured_list_sha256")!=digest or not cap.get("build") or not any(
        b.startswith(cap["build"]) and len(cap["build"])>=9 for b in signed["engine"]["builds"]):
      raise ValueError(f"{path}: wrong captured list, build or target")
    if not exact or not all(v is True for v in exact.values()) or run["identity"]["words_compared"]<=0 or (
        run["captured"]["kernel_vs_engine_ext"]["exact"]!=exact):
      raise ValueError(f"{path}: failed captured identity")
    capture_bytes=pathlib.Path(cap["file"]).read_bytes()
    if pathlib.Path(cmd[cmd.index("--captured")+1]).resolve()!=pathlib.Path(cap["file"]) or hashlib.sha256(
        capture_bytes).hexdigest()!=cap["sha256"]:
      raise ValueError(f"{path}: capture file mismatch")
    rv = owner_import("boltbeam.workflow.round_verify")
    file=pathlib.Path(cap["file"]).resolve()
    folder=file.parents[1]
    if folder not in verified:
      snap=rv.Snapshots()
      fixture,_,_,_=rv._archived_run(folder.parent.parent/"session_ab.json",snap,capture=True,counter_sample=True)
      if not fixture.arm["valid"] or pathlib.Path(fixture.arm["captures"]["dir"]).resolve()!=folder:
        raise ValueError(f"{path}: invalid capture session or mismatched capture directory")
      snap.unchanged()
      verified[folder]=fixture.arm
    arm=verified[folder]
    label=file.parent.name
    turn=label.removeprefix("turn-")
    captured_node=json.loads(capture_bytes)
    if (label!="turn-"+turn or turn not in {str(t["i"]) for t in arm["turns"]} or
        str(file.relative_to(folder)) not in arm["captures"]["turns"].get(turn,[]) or
        captured_node.get("label")!=label or captured_node.get("id")!=run["entry"]):
      raise ValueError(f"{path}: capture not recorded on verified turn")
    record=run["value"]["record"]
    executed=record.get("launches") or [record["kernel"]]
    signed_launches=entry.get("launches") or [entry]
    from boltbeam.search.kernel_list import extent_spec, extent_apply, V3, V4
    def dimension(term):
      if type(term) is int: return term
      if "launches" not in entry: raise ValueError(f"{path}: dynamic grid outside launches")
      (node,src,dim),transform=extent_spec(term,"grid",signed.get("schema") in (V3,V4))
      n=captured_node["nodes"][node]
      size=(n["out"] if src==-1 else n["src"][src])["ne"][dim]
      return extent_apply(size,transform,(1<<31)-1)
    for l,x in zip(signed_launches,executed,strict=True):
      if any(l["kernel"][k]!=x[k] for k in ("symbol","sha256")) or l["launch"]["block"]!=x["block"] or [dimension(t) for t in l["launch"]["grid"]]!=x["grid"]:
        raise ValueError(f"{path}: signed launch payload differs")
    for symbol in sorted({r["kernel"] for r in doc["rows"]}):
      matches=[x for x in executed if x["symbol"]==symbol]
      if len(matches)!=1: raise ValueError(f"{path}: {symbol} missing or ambiguous in receipt")
      x=matches[0]
      launches=[]
      for r in doc["rows"]:
        if r["kernel"]!=symbol: continue
        if any(list(map(int,re.findall(r"\d+",r[k])))!=x[k] for k in ("grid","block")):
          raise ValueError(f"{path}: {symbol} grid/block mismatch")
        launches.append(r)
      add(dict(family=entry["evidence"]["family"],entry=entry["id"],symbol=symbol,sha256=x["sha256"],
               captured=cap["file"],capture_sha256=cap["sha256"],receipt=receipt,grid=x["grid"]),launches,path)
  extra={}
  if math_manifest:
    checked=set()
    for p in profiles:
      entry=entries[p["entry"]]
      model=_captured_math(entry,manifest,annotations,p,p["grid"],rows)
      p["math"]=model
      if not model.get("missing"):
        issued=p["global_load_bytes_per_launch"]
        model["issued_over_required"]=issued/model["read_bytes"]
        if p["min_global_load_bytes"]<model["read_bytes"]: model["missing"]="issued global reads below logical demand; check instruction path and scope"
        else: checked.add(p["family"])
    extra=dict(math_sha256=hashlib.sha256(metadata).hexdigest(),unchecked_families=sorted(families-checked),
               measured_bandwidth=bandwidth,sample_scope="per profiled launch only. DRAM includes writes. Residual is not recoverable time.")
  return dict(**extra,target=target,manifest_sha256=digest,profiles=profiles,missing_families=sorted(families-{p["family"] for p in profiles}),
              rule=f"{metric} x 32 B per sector; issued global reads, including repeats. DRAM bytes include writes. Coverage only, no floor verdict.")


def window_facts(capture:str | pathlib.Path, rows:Mapping[str, Any]) -> dict[str, Any]:
  """A capture's (session-ab --capture-turns) KV bytes (the K and V sources, by format) and the mask's live fraction
  (KV cells with a finite entry in any query row); a fact the capture lacks is named under missing."""
  import struct
  from boltbeam import formats
  path, w = pathlib.Path(capture), rows["window"]
  nodes = json.loads(path.read_text()).get("nodes") or []
  out: dict[str, Any] = {"source": str(path), "missing": []}
  if len(nodes) != 1:
    return {**out, "missing": [f"one node's KV and mask: the capture holds {len(nodes)} nodes (a one-node window's capture)"]}
  srcs = [x for x in nodes[0].get("src") or () if x]
  kv = [x for x in srcs if x.get("ext") in w["kv_exts"]]
  if kv and all(formats.elem_bytes(x["type"]) for x in kv):
    out["kv"] = [{"ext": x["ext"], "type": x["type"], "ne": x["ne"], "bytes": formats.elem_bytes(x["type"]) * math.prod(x["ne"])} for x in kv]
    out["full_kv_bytes"] = sum(x["bytes"] for x in out["kv"])
  else:
    out["missing"].append(f"the KV bytes: sources {w['kv_exts']} of a known format (data/formats.json) in the capture")
  mask = [x for x in srcs if x.get("ext") in w["mask_exts"]]
  m = mask[0] if len(mask) == 1 else {}
  raw = (path.parent / m["file"]).read_bytes() if m.get("file") and (path.parent / m["file"]).is_file() else b""
  ne, nb = m.get("ne") or [0] * 4, m.get("nb") or [0] * 4
  if m.get("type") == "f16" and nb[0] == 2 and len(raw) >= sum((n - 1) * b for n, b in zip(ne[1:], nb[1:])) + 2 * ne[0]:
    live = [False] * ne[0]
    pairs=0
    for i3 in range(ne[3]):
      for i2 in range(ne[2]):
        for i1 in range(ne[1]):
          at = i1 * nb[1] + i2 * nb[2] + i3 * nb[3]
          for c, (v,) in enumerate(struct.iter_unpack("<e", raw[at:at + 2 * ne[0]])):
            if math.isfinite(v):
              live[c]=True
              pairs+=1
            elif v!=-math.inf: raise ValueError("invalid mask value")
    out.update({"n_kv": ne[0], "mask_live_cells": sum(live), "mask_live_pairs":pairs, "mask_live_fraction": sum(live) / ne[0]})
  else:
    out["missing"].append(f"the mask's live fraction: one f16 source {w['mask_exts']} (contiguous rows) with its whole file beside the capture")
  return out


def kernel_diff(doc:Mapping[str, Any], rows:Mapping[str, Any], lines:Mapping[str, Any] | None = None, facts:Mapping[str, Any] | None = None,
                next_cmd:str = "ncu-audit --pair REFERENCE=OURS --collect DIR --target CHIP -- <the target>", pdl:Mapping[str, Any] | None = None,
                weights:tuple[str, str] | None = None) -> dict[str, Any]:
  """The pair record (pair()) read as causes: memory rows ranked, then each cause class of data kernel_diff.causes that the
  counters, the extra lines (ncu_source.line_diff of the two memory_lines records) and the window facts (window_facts)
  show; a fact a class needs and the inputs lack is named with the command that gives it, never guessed."""
  ref, our, sig, tiers, C = _arm(doc["reference"], rows), _arm(doc["ours"], rows), rows["significance"], rows["tiers"], rows["causes"]
  mem, missing, causes, claimed = [], [], [], set()
  if not ref or not our:
    missing.append({"fact": f"the absolute counters of kernel_diff.metric_sets.{rows['target']} on both arms", "next": next_cmd})
  elif min(x["launches"] for x in (*ref.values(), *our.values())) < sig["min_launches"]:
    missing.append({"fact": f"the launch-to-launch spread (fewer than {sig['min_launches']} launches a side: noise unmeasured, only the {sig['min_relative']:.0%} floor applied)",
                    "next": f"--launch-count {sig['min_launches']} or more"})
  for d in rows["metrics"]:
    if not (a := ref.get(d["name"])) or not (b := our.get(d["name"])): continue
    delta, big = b["mean"] - a["mean"], max(abs(a["mean"]), abs(b["mean"]))
    mem.append({"name": d["name"], "metric": d["metric"], "tier": d["tier"], "unit": d["unit"], "part_of": d.get("part_of"), "reference": a["mean"], "ours": b["mean"],
                "ratio": b["mean"] / a["mean"] if a["mean"] else None, "delta": delta, "share": delta / big if big else 0.0,
                "significant": bool(big) and abs(delta) > sig["spread_multiple"] * (a["spread"] + b["spread"]) and abs(delta) >= sig["min_relative"] * big})
  mem.sort(key=lambda m: (tiers.index(m["tier"]), not m["significant"], -abs(math.log(m["ratio"])) if m["ratio"] else -math.inf if m["delta"] else 0.0))   # 0 -> N: first
  by = {m["name"]: m for m in mem}
  up = lambda n: n in by and by[n]["significant"] and by[n]["delta"] > 0   # noqa: E731
  def cause(cls, lead, evidence, metrics=()):
    claimed.update((lead, *metrics))
    causes.append({"class": cls, "lead_metric": lead, "tier": by[lead]["tier"], "ratio": by[lead]["ratio"], "what": C[cls]["what"], "evidence": evidence,
                   "generator_term": C[cls]["generator_term"], "term_note": C[cls]["term_note"]})
  if up("dram_bytes") and weights:   # --weights REF=OURS: format rows (data/formats.json); our bytes an element above the reference's
    from boltbeam import formats
    rb, ob = (formats.elem_bytes(w) for w in weights)
    if rb is None or ob is None:
      missing.append({"fact": f"bytes an element of {weights[0] if rb is None else weights[1]}: no data/formats.json row", "next": "--weights with registry row names"})
    elif ob > rb:
      cause("weight_format_wider", "dram_bytes", {"reference": weights[0], "ours": weights[1], "bytes_ratio": ob / rb, "dram_ratio": by["dram_bytes"]["ratio"]},
            ("l2_bytes", "l2_read_sectors_from_l1"))
  if up("dram_bytes") and "dram_bytes" not in claimed:
    if facts and facts.get("full_kv_bytes") and facts.get("mask_live_fraction") is not None:
      full, live, w = facts["full_kv_bytes"], facts["mask_live_fraction"], rows["window"]
      o, r = by["dram_bytes"]["ours"], by["dram_bytes"]["reference"]
      if live < w["live_below"] and o >= w["read_whole_share"] * full:
        cause("mask_dead_reads", "dram_bytes", {"full_kv_bytes": full, "mask_live_fraction": live, "live_kv_bytes": full * live,
              "ours_reads_x_live": o / (full * live) if live else None, "reference_reads_x_live": r / (full * live) if live else None,
              "ours_share_of_full_kv": o / full, "reference_share_of_full_kv": r / full, "skippable_bytes": max(0.0, o - full * live)},
              ("l2_read_sectors_from_l1", "l2_bytes", "global_ld_sectors", "global_ld_requests", "global_ld_instructions", "shared_ld_instructions", "instructions"))   # a dead chunk's whole work
    else:
      missing.append({"fact": "the window's KV bytes and the mask's live fraction (DRAM bytes differ: are masked cells read?)" + (f": {'; '.join(facts['missing'])}" if facts else ""),
                      "next": "the same command with --captured CAPTURE (a session-ab --capture-turns file of this entry; read from the target's own --captured when it has one)"})
  if up("global_ld_requests") or up("global_ld_instructions"):
    if lines is None:
      missing.append({"fact": "a per-line memory census of both arms (ncu's SourceCounters source page)", "next": "--source REFERENCE.source.csv --source OURS.source.csv (ncu-collect --source-counters), or " + next_cmd})
    elif runs := [x for x in lines["ours_extra"] if x["uniform"] and (x["per_trip"] or 0) >= rows["line_classes"]["min_per_trip"]]:
      ext, dl, hit, sec = sum(x["executed"] for x in runs), by.get("global_ld_instructions"), by.get("global_ld_sectors_l1_hit"), by.get("global_ld_sectors")
      cause("loop_invariant_reload", "global_ld_requests" if "global_ld_requests" in by else "global_ld_instructions",
            {"runs": runs, "lines": sum(x["lines"] for x in runs), "loads_a_trip": sum(x["lines"] * (x["per_trip"] or 0) for x in runs), "extra_load_instructions": ext,
             "share_of_load_instruction_delta": ext / dl["delta"] if dl and dl["delta"] > 0 else None,
             "l1_hit_share_of_extra_sectors": hit["delta"] / sec["delta"] if hit and sec and sec["delta"] > 0 else None,
             "dram_bytes_level": "dram_bytes" in by and not by["dram_bytes"]["significant"]},
            ("global_ld_instructions", "global_ld_sectors", "instructions"))
  if pdl and pdl.get("reference") and pdl.get("ours"):   # SASS order: loads before the dependency wait, the trigger's place (no counter shows it)
    r, o = pdl["reference"], pdl["ours"]
    keys = ("wait", "trigger")
    late = lambda p: p["trigger"] is not None and p.get("global_loads") and p["global_loads_before_trigger"] == p["global_loads"]   # noqa: E731 (triggers after every load)
    differs = [k for k in ("global_loads_before_wait", "trigger_before_wait") if r[k] != o[k]] + [f"{k} present" for k in keys if (r[k] is None) != (o[k] is None)] \
              + (["trigger after every load"] if late(o) != late(r) else [])
    if differs:
      causes.append({"class": "pdl_protocol_mismatch", "lead_metric": None, "tier": "instructions", "ratio": None, "what": C["pdl_protocol_mismatch"]["what"],
                     "evidence": {"differs": differs, "reference": r, "ours": o}, "generator_term": C["pdl_protocol_mismatch"]["generator_term"],
                     "term_note": C["pdl_protocol_mismatch"]["term_note"]})
  elif pdl is not None:
    missing.append({"fact": "both kernels' SASS order (an ncu source export of each) for the PDL protocol", "next": "--source REFERENCE.source.csv --source OURS.source.csv, or " + next_cmd})
  for tier in rows["cause_tiers"]:   # a significant increase no class claimed (a hits row is its parent's breakdown)
    if left := [m["name"] for m in mem if m["tier"] == tier and m["name"] not in claimed and not m["part_of"] and up(m["name"])]:
      cause("unclassified", left[0], {"metrics": left})
  causes.sort(key=lambda c: (c["class"] == "unclassified", tiers.index(c["tier"]), -(c["ratio"] or math.inf)))   # classified first, each by tier then ratio
  return {"schema": "boltbeam.kernel_diff.v1", "target": rows["target"], "rule": "causes a class reads first, then unclassified; each and the counters by memory tier (DRAM, L2, L1, shared, instructions), then ratio; a delta counts past "
          f"{sig['spread_multiple']}x the launches' spread and {sig['min_relative']:.0%} of the larger arm. Causes, not gains: what one costs is a timed question",
          "memory": mem, "causes": causes, "missing_facts": missing, "window": facts, "lines": lines, "pdl": pdl}


def _x(v:float | None, fmt:str = ".2f") -> str:
  return "new" if v is None else format(v, fmt)


def _qty(v:float, unit:str) -> str:
  return f"{v / 1e6:.3g} MB" if unit == "bytes" else f"{v:.3g}%" if unit == "pct" else f"{v:.4g}"


def kernel_diff_lines(doc:Mapping[str, Any]) -> list[str]:
  """A pair record's kernel_diff as lines: the causes, the facts missing, then the memory rows."""
  if not (k := doc.get("kernel_diff")): return []
  out = [f"kernel-diff ({k['target']}): {k['rule']}"]
  for i, c in enumerate(k["causes"], 1):
    e = c["evidence"]
    why = ("; ".join(f"{'/'.join(x['ops'])} x{x['lines']} at {', '.join(f'{p:#x}' for p in x['pcs'][:3])}{'..' if x['lines'] > 3 else ''} (base {x['base']}, stride {x['stride']}, "
                     f"{_x(x['sectors_per_request'])} sectors/request, {_x(x['per_trip'])} a trip)" for x in e["runs"])
           + f"; {e['extra_load_instructions']:.4g} load instructions a launch = {(e['share_of_load_instruction_delta'] or 0):.0%} of the load delta, "
           f"L1 hits {(e['l1_hit_share_of_extra_sectors'] or 0):.0%} of the extra sectors, DRAM {'level' if e['dram_bytes_level'] else 'not level'}") if c["class"] == "loop_invariant_reload" else (
           f"ours reads {e['ours_share_of_full_kv']:.0%} of the full KV ({e['full_kv_bytes'] / 1e6:.3g} MB) = {e['ours_reads_x_live'] or 0:.2f}x the bytes the mask leaves live "
           f"({e['mask_live_fraction']:.1%}), reference {e['reference_reads_x_live'] or 0:.2f}x; skippable ~{e['skippable_bytes'] / 1e6:.3g} MB") if c["class"] == "mask_dead_reads" else (
           f"reference {e['reference']['global_loads_before_wait']} global loads before the wait (at {e['reference']['wait']}, trigger at {e['reference']['trigger']}), "
           f"ours {e['ours']['global_loads_before_wait']} (wait at {e['ours']['wait']}, trigger at {e['ours']['trigger']}); differs: {', '.join(e['differs'])}") if c["class"] == "pdl_protocol_mismatch" else (
           f"weights {e['reference']} -> {e['ours']}: {e['bytes_ratio']:.2f}x the bytes an element, DRAM {_x(e['dram_ratio'])}x") if c["class"] == "weight_format_wider" else f"metrics {', '.join(e['metrics'])}"
    out.append(f"  cause {i}: {c['class']} ({c['lead_metric'] + ' ' + _x(c['ratio']) + 'x' if c['lead_metric'] else 'SASS order'}): {c['what']}; {why}; generator term: {c['generator_term'] or 'none'} ({c['term_note']})")
  out += [f"  missing fact: {m['fact']}; next: {m['next']}" for m in k["missing_facts"]]
  out += [f"  {m['tier']:12s} {m['name']:28s} {_qty(m['reference'], m['unit']):>10s} -> {_qty(m['ours'], m['unit']):>10s}"
          + (f" ({m['ratio']:.2f}x)" if m["ratio"] is not None else "") + ("" if m["significant"] else " level") for m in k["memory"]]
  return out


__all__ = ["NAMED_STALLS", "SCHEMA", "audit", "pair", "pair_lines", "kernel_diff", "kernel_diff_lines", "kernel_diff_rows", "window_facts", "census_from_ncu", "census_from_sass", "load_taxonomy", "markdown", "technique_diff"]
