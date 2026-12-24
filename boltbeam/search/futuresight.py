"""FutureSight: static rejection and ordering of a candidate population, before anything runs.

CPU-only and policy-free. Candidates arrive already built and hashed by BoltBeam;
this module reads their schedule and their supplied ``candidate_hash`` and never
derives, normalizes, expands or measures. Its ordering is a measurement order,
never a verdict. Target facts are read through BubbleBeam's reader, so both sides
judge against the same facts.

Ported from tinygrad-arkey ``extra/llm_research/bubblebeam_futuresight.py``
(35459866b) with the same names and behaviour. The flash builders
(``build_flash_legality``, ``build_flash_static_priority``) read flash
candidates only through BoltBeam's schema
(``boltbeam.search.flash_decode_candidate``), which owns their geometry,
identity and legality rules.

The launch rules (``judge_launch``: R1 fill, R2 in flight, R3 L1 left, R5 padding) judge a compiled launch reading against
the chip's launch facts; the generator's ``kernel-list --machine-check`` reads its lists into launch readings and calls them.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
from typing import Any

from boltbeam.search.bubblebeam import JSONValue, _legal_transform_sequence, _positive_int, _static_facts, in_flight_need
from boltbeam.search.flash_decode_candidate import (
  FLASH_DECODE_CANDIDATE_SCHEMA_VERSION, FlashDecodeCandidate, flash_legality_violations,
)
from boltbeam.search.futuresight_evidence import ASSESSMENT_VERSION
from boltbeam.search.target_fact_keys import OCCUPANCY_FACTS, MissingTargetFacts, read_target_limits, require_launch_facts


CanonicalCandidate = Mapping[str, Any]


@dataclass(frozen=True)
class StaticRejection:
  candidate_hash: str
  reason: str


@dataclass(frozen=True)
class StaticAssessment:
  candidate_hash: str
  score: int
  reason: str


Legality = Callable[[CanonicalCandidate], str | None]
Priority = Callable[[CanonicalCandidate], tuple[int, str]]


def _at_path(value: Mapping[str, Any], path: str) -> Any:
  current: Any = value
  for part in path.split("."):
    if not isinstance(current, Mapping) or part not in current: return None
    current = current[part]
  return current


def build_static_legality(workload_facts: Mapping[str, Any], target_facts: Mapping[str, Any]) -> Legality:
  """Build a pure generic legality check from the same supplied live facts."""
  facts = _static_facts(workload_facts, target_facts)
  shape, vocabulary, supported = facts.shape, facts.vocabulary, facts.vocabulary.transforms
  one_subgroup = frozenset(target_facts.get("single_subgroup_families") or ())
  # families whose subgroups own whole rows and whose lanes split a block's code bytes (data/emitter_kinds.json), and
  # each format's code bytes per block, both BoltBeam's own facts (futuresight_adapter.boltbeam_emitter_facts)
  row_owner = frozenset(target_facts.get("subgroup_row_families") or ())
  block_code_bytes = dict(target_facts.get("block_code_bytes") or {})
  cta_rows = frozenset(target_facts.get("cta_row_families") or ())

  def check(candidate: CanonicalCandidate) -> str | None:
    schedule = candidate.get("schedule", {})
    plan_kind = schedule.get("plan_kind") if isinstance(schedule, Mapping) else None
    if vocabulary.plan_kinds and plan_kind not in vocabulary.plan_kinds: return "unsupported_plan_kind"
    transforms = schedule.get("transforms") if isinstance(schedule, Mapping) else None
    if not _legal_transform_sequence(transforms, supported): return "unsupported_or_invalid_transform"
    if vocabulary.generic_control_plan_kind == plan_kind and transforms: return "heuristic_control_has_explicit_transforms"
    threads = _at_path(candidate, "schedule.launch.threads")
    if not _positive_int(threads): return "non_positive_threads"
    if facts.max_threads is not None and threads > facts.max_threads: return "over_threads"
    for axis in ("m", "n", "k"):
      tile, extent = _at_path(candidate, f"schedule.tile.{axis}"), shape.get(axis)
      if not _positive_int(tile): return f"non_positive_tile_{axis}"
      if _positive_int(extent) and extent % tile: return f"non_divisible_tile_{axis}"
    # a kernel family that reduces inside one subgroup (the compiler says which) cannot launch more threads than one
    family, width = _at_path(candidate, "schedule.compute.family"), _at_path(candidate, "workload.target.subgroup_size")
    if family in one_subgroup and _positive_int(width) and threads > width: return "threads_exceed_one_subgroup"
    if family in cta_rows:  # one row a CTA of whole subgroups
      if _at_path(candidate, "schedule.tile.n") != 1: return "cta_owns_one_row"
      if _positive_int(width) and threads % width: return "threads_not_whole_subgroups"
    if family in row_owner:  # a coupled row alone carries no workload: each rule runs once its facts are present
      quant, lane = _at_path(candidate, "workload.operands.b.quantization"), _at_path(candidate, "schedule.memory.b.vector_width")
      code = block_code_bytes.get(str(quant)) if quant is not None else None
      if quant is not None and code is None: return "no_block_layout_for_format"
      if _positive_int(width) and threads != _at_path(candidate, "schedule.tile.n") * width: return "threads_not_one_subgroup_per_row"
      if not _positive_int(lane): return "non_positive_lane_bytes"
      if code is not None and (code % lane or (_positive_int(width) and width % (code // lane))): return "lanes_do_not_split_the_block"
    local_limit = _at_path(candidate, "static_constraints.max_local_memory_bytes")
    if local_limit is not None and not _positive_int(local_limit): return "non_positive_local_memory"
    if facts.max_local_memory is not None and _positive_int(local_limit) and local_limit > facts.max_local_memory: return "over_local_memory"
    return None
  return check


def build_static_priority(preferences: Mapping[str, Sequence[JSONValue]]) -> Priority:
  """Build deterministic preference scoring without target or backend policy."""
  for path, values in preferences.items():
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
      raise ValueError(f"priority preferences for {path!r} must be a non-empty sequence")
  ordered = tuple((path, tuple(values)) for path, values in sorted(preferences.items()))

  def priority(candidate: CanonicalCandidate) -> tuple[int, str]:
    score, matched = 0, []
    for path, values in ordered:
      actual = _at_path(candidate, path)
      try: index = next(index for index, value in enumerate(values) if actual == value)
      except StopIteration: continue
      score += len(values) - index
      matched.append(path)
    return score, "preferred:" + ",".join(matched) if matched else "no_static_preference"
  return priority


def _flash_candidate(candidate: CanonicalCandidate) -> FlashDecodeCandidate | str:
  """The schema's reading of one flash envelope, or the rejection reason when there is none."""
  if candidate.get("schema_version") != FLASH_DECODE_CANDIDATE_SCHEMA_VERSION: return "unsupported_schema_version"
  try: return FlashDecodeCandidate.from_envelope(dict(candidate))
  except ValueError: return "invalid_flash_geometry"


def build_flash_legality(workload_facts: Mapping[str, Any], target_facts: Mapping[str, Any]) -> Legality:
  """Build flash decode legality from supplied target facts only.

  The rules are the schema's (``flash_legality_violations``); this adapts them to
  one rejection reason per candidate, the first violated rule. The subgroup rule
  reads the candidate's own target, a missing thread or memory limit is a
  ``missing_fact:<key>`` rejection, and a present but invalid fact raises here.
  """
  facts = dict(target_facts)
  read_target_limits(facts)

  def check(candidate: CanonicalCandidate) -> str | None:
    flash = _flash_candidate(candidate)
    if isinstance(flash, str): return flash
    violations = flash_legality_violations(flash, facts)
    return violations[0][0] if violations else None
  return check


def build_flash_static_priority(target_facts: Mapping[str, Any]) -> Priority:
  """Cold-L2-aware static ordering for flash candidates, derived from facts and geometry.

  The estimate prefers wider column parallelism capped at the physical subgroup
  size, shorter shuffle ladders, and KV staging that keeps the score resident in
  local memory, while penalizing small ``stage_width`` values that force more
  cooperative staging passes (each pass is a cold-L2 relaunch). The subgroup
  size is the candidate's own ``target.subgroup_size``, the source legality
  uses. Residency uses the largest single launch, since launches are held to
  the limit one at a time. None of the weights encode a vendor win table;
  rank_static_candidates breaks score ties deterministically by candidate_hash.
  """
  limits = read_target_limits(target_facts)

  def priority(candidate: CanonicalCandidate) -> tuple[int, str]:
    flash = _flash_candidate(candidate)
    if flash == "unsupported_schema_version": return 0, "flash_candidate_required"
    if isinstance(flash, str): return 0, flash
    tile = flash.tile
    column = min(tile.group_width, flash.target["subgroup_size"])
    ladder = tile.reduce_stages
    local = max(flash.launch_local_memory_bytes(limits.reserved_local_memory).values())
    resident = 2 if limits.max_local_memory is not None and local * 2 <= limits.max_local_memory else 1
    hot = 1 if tile.staging == "KV_BOTH" else 0
    relaunch = max(0, (tile.threads // tile.stage_width - 1).bit_length())
    score = column - ladder + resident + hot - relaunch
    return score, f"flash:column={column},ladder={ladder},resident={resident},hot={hot},relaunch={relaunch}"
  return priority


def _candidate_hash(candidate: CanonicalCandidate) -> str:
  """Read BoltBeam's identity without deriving or normalizing it locally.

  The hash is the identity. A schedule is required to be a mapping only when
  present, because some candidate schemas carry none.
  """
  if not isinstance(candidate.get("schema_version"), str) or not candidate["schema_version"]:
    raise ValueError("canonical candidate requires schema_version")
  if not isinstance(candidate.get("candidate_hash"), str) or not candidate["candidate_hash"]:
    raise ValueError("canonical candidate requires candidate_hash")
  if candidate.get("schedule") is not None and not isinstance(candidate.get("schedule"), Mapping):
    raise ValueError("canonical candidate schedule must be a mapping when present")
  return candidate["candidate_hash"]


def classify_candidates(candidates: Iterable[CanonicalCandidate], legalities: Iterable[Legality] = ()) -> tuple[list[CanonicalCandidate], list[StaticRejection]]:
  """Classify an authoritative population without changing or expanding it."""
  accepted, rejected = [], []
  predicates = tuple(legalities)
  for candidate in candidates:
    candidate_hash = _candidate_hash(candidate)
    reason = next((result for check in predicates if (result := check(candidate)) is not None), None)
    (rejected if reason is not None else accepted).append(StaticRejection(candidate_hash, reason) if reason is not None else candidate)
  return accepted, rejected


def apply_coupled_row(baseline: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
  """Apply dotted schedule fields to a JSON baseline for static row legality."""
  value = json.loads(json.dumps(baseline))
  for path, replacement in sorted(row.items()):
    current = value
    parts = path.split(".")
    if not isinstance(path, str) or not parts or any(not part for part in parts): raise ValueError("invalid coupled row path")
    for part in parts[:-1]:
      if not isinstance(current, dict) or part not in current: raise ValueError("coupled row path does not exist")
      current = current[part]
    if not isinstance(current, dict) or parts[-1] not in current: raise ValueError("coupled row path does not exist")
    current[parts[-1]] = replacement
  return value


def classify_coupled_rows(baseline: Mapping[str, Any], proposed_rows: Iterable[Mapping[str, Any]], workload_facts: Mapping[str, Any], target_facts: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
  check = build_static_legality(workload_facts, target_facts); legal, rejected = [], []
  for row in proposed_rows:
    candidate = apply_coupled_row(baseline, row); reason = check(candidate)
    (legal if reason is None else rejected).append(dict(row) if reason is None else {"row":dict(row),"reason":reason})
  return legal, rejected


def rank_static_candidates(candidates: Iterable[CanonicalCandidate], priority: Priority) -> list[StaticAssessment]:
  """Deterministically order candidates for measurement; this is never a verdict."""
  scored = [StaticAssessment(_candidate_hash(candidate), *priority(candidate)) for candidate in candidates]
  return sorted(scored, key=lambda row: (-row.score, row.candidate_hash))


def candidate_report(candidates: Iterable[CanonicalCandidate], legalities: Iterable[Legality], priority: Priority) -> dict[str, Any]:
  """Report only static assessments keyed by BoltBeam-supplied identity."""
  accepted, rejected = classify_candidates(candidates, legalities)
  ranked = rank_static_candidates(accepted, priority)
  return {"assessment_version": ASSESSMENT_VERSION,
          "assessments": [{"candidate_hash": row.candidate_hash, "static_score": row.score,
                           "static_reason": row.reason} for row in ranked],
          "rejections": [{"candidate_hash": row.candidate_hash, "reason": row.reason} for row in rejected]}


# ---- launch rules: a compiled launch reading (the generator's, see judge_launch) against the chip's launch facts ------
# R1 fill: predicted over floor > FILL_RATIO (excess over one graph dispatch); R6 join: join_legality on a reading's join; R8 load width: a byte-bound
# launch whose average global byte arrives by a sub-word load (LOAD_WORD_BYTES); rank_launches orders judged candidates of one node; R2 in flight: a byte-bound launch's bytes in
# flight an SM below DRAM GB/s / SMs x idle latency; R3 L1 left: an activation every block re-reads over the L1 the shared
# carveout leaves; R5 padding: a run-time grid dim's tiles / (tiles + padding) < PAD_FILL. Each a flag, a missing fact refuses.
FILL_RATIO = 2.0   # R1: flag a launch predicted at more than twice its floor
PAD_FILL = 0.5     # R5: under half the launched tiles' rows are rows
LOAD_WORD_BYTES = 4  # R8: a lane's 32-bit register word. A structural threshold, neither fitted nor derived. Evidence is one node
                     # (cproof-1222, recurrent input, width 4, census readings): generated tensor-core 3.231 B, hand 10.857,
                     # transplanted 14.4. No per-launch time of the generated kernel exists; its warm turns were slower than the
                     # hand kernel's by about 0.24 (bf16) and 0.94 (exact3) ms a window (one 36-window turn). The +2 ms/step first reported was
                     # mostly host sampler time. So R8 orders candidates for measurement; it does not reject one.
LAUNCH_RULE_FACTS = ("compute_units", "memory_bandwidth_gbs", "sm_stream_gbs", "stream_block_threads", *OCCUPANCY_FACTS,
                     "l1_unified", "carveouts", "dram_latency_ns", "dispatch_us", "matrix_tflops", "fp32_tflops")


class LaunchDoesNotFit(ValueError):
  """A block that fits no SM (no resident block by registers, threads, shared memory or the block cap)."""
  def __init__(self, why:str, limits:Mapping[str, int]):
    super().__init__(why)
    self.limits = dict(limits)


def launch_occupancy(facts:Mapping[str, Any], threads:int, resources:Mapping[str, int], dyn_shared:int) -> dict[str, Any]:
  """session_map.blocks_per_sm (the one occupancy rule) on a compiled block (static_shared without the driver's reserve)."""
  from boltbeam.workflow.session_map import blocks_per_sm
  c = require_launch_facts(facts, *OCCUPANCY_FACTS)
  smem = resources["static_shared"] + dyn_shared
  bps, bound = blocks_per_sm(threads, resources["registers"], smem, c)
  if bps < 1: raise LaunchDoesNotFit(f"a block of {threads} threads, {resources['registers']} registers, {smem} B shared does not fit an SM (bound by {bound})", {bound: bps})
  u = c["shared_memory_allocation_unit"]
  return {"blocks_per_sm": bps, "bound_by": bound, "warps_a_block": -(-threads // c["warp_size"]), "shared_a_block": -(-(smem + c["reserved_shared_mem_per_block_bytes"]) // u) * u}


def judge_launch(reading:Mapping[str, Any], facts:Mapping[str, Any]) -> dict[str, Any]:
  """The launch rules on one launch reading {symbol, grid, grid_dims [{dim, rows, tiles, tile_rows, padding, run_time}],
  block, dyn_shared, resources {registers, static_shared}, in_flight {bytes_a_thread, unread}, work {bytes, flops,
  peak_path, activations [{bytes}]}[, join {form, claim, cooperative, tail_blocks}]}: its figures and `flags` [{rule, words}], one a rule failure."""
  chip = require_launch_facts(facts, *LAUNCH_RULE_FACTS)
  grid, dyn, w = list(reading["grid"]), list(reading["grid_dims"]), reading["work"]
  threads = math.prod(reading["block"])
  occ = launch_occupancy(chip, threads, reading["resources"], reading.get("dyn_shared", 0))
  sms, blocks = chip["compute_units"], math.prod(grid)
  dram = chip["memory_bandwidth_gbs"]
  bps_used = min(occ["blocks_per_sm"], -(-blocks // sms))
  warps_sm = occ["warps_a_block"] * bps_used
  resident_warps = min(blocks, sms * occ["blocks_per_sm"]) * occ["warps_a_block"]
  if w["peak_path"] and w["peak_path"] not in chip["matrix_tflops"]:
    raise MissingTargetFacts(f"the chip states no matrix_tflops {w['peak_path']}", [f"matrix_tflops.{w['peak_path']}"])
  peak = chip["matrix_tflops"][w["peak_path"]] if w["peak_path"] else chip["fp32_tflops"]
  per_warp_gbs = chip["sm_stream_gbs"] / (chip["stream_block_threads"] / 32)
  stream = min(dram, resident_warps * per_warp_gbs)
  cfill = min(1.0, blocks / sms) * min(1.0, warps_sm / chip["sm_subpartitions"])
  floor_us = max(w["bytes"] / dram / 1e3, w["flops"] / peak / 1e6)
  pred_us = max(w["bytes"] / stream / 1e3, w["flops"] / (peak * cfill) / 1e6)
  byte_bound = w["bytes"] / dram / 1e3 >= w["flops"] / peak / 1e6
  row = {"symbol": reading["symbol"], "grid": grid, "block": reading["block"], "blocks": blocks, "registers": reading["resources"]["registers"],
         "shared_a_block": occ["shared_a_block"], "blocks_per_sm": occ["blocks_per_sm"], "occupancy_bound_by": occ["bound_by"], "warps_an_sm": warps_sm,
         "bytes": w["bytes"], "flops": w["flops"], "peak_tflops": peak, "bound": "bytes" if byte_bound else "compute",
         "stream_gbs": round(stream, 1), "compute_fill": round(cfill, 4), "floor_us": round(floor_us, 3), "predicted_us": round(pred_us, 3), "flags": []}
  ratio = pred_us / floor_us if floor_us > 0 else 1.0
  row["fill_ratio"] = round(ratio, 3)
  if ratio > FILL_RATIO and pred_us - floor_us > chip["dispatch_us"]:
    why = (f"{blocks} blocks x {occ['warps_a_block']} warps stream {stream:.0f} of {dram} GB/s" if byte_bound
           else f"{blocks} blocks fill {cfill:.0%} of {sms} SMs x {chip['sm_subpartitions']} sub-partitions")
    row["flags"].append({"rule": "R1 fill", "words": f"{row['symbol']}: predicted {pred_us:.2f} us = {ratio:.2f}x its floor {floor_us:.2f} us ({why})"})
  # R2: Little's law at the idle DRAM latency (BubbleBeam's unroll_for proposes from the same need)
  flight = reading["in_flight"]
  need = in_flight_need(dram, sms, chip["dram_latency_ns"])
  have = warps_sm * 32 * flight["bytes_a_thread"]
  row |= {"in_flight_an_sm": have, "in_flight_need": round(need), "in_flight_a_thread": flight["bytes_a_thread"]}
  if flight.get("unread"): row["in_flight_unchecked"] = flight["unread"]
  elif byte_bound and w["bytes"] / dram / 1e3 > chip["dispatch_us"] and have < need:
    row["flags"].append({"rule": "R2 in flight", "words": f"{row['symbol']}: {warps_sm} warps x 32 x {flight['bytes_a_thread']} B = {have} B in flight an SM < "
                         f"{dram} GB/s / {sms} SMs x {chip['dram_latency_ns']} ns = {need:.0f} B"})
  # R8: the width the launch's global bytes travel at (sass_schedule.thread_bytes_in_flight load_width): sub-word loads
  lw = (flight.get("load_width") or {}).get("bytes_a_load")
  row["load_width"] = lw
  if lw is None: row["load_width_unchecked"] = "no load-width reading (a census before cproof-1222, or no global loads)"
  elif byte_bound and w["bytes"] / dram / 1e3 > chip["dispatch_us"] and lw < LOAD_WORD_BYTES:
    lwr = flight["load_width"]
    row["flags"].append({"rule": "R8 load width", "words": f"{row['symbol']}: its global bytes arrive at {lw} B a lane a load instruction (byte-weighted over "
                         f"{lwr['scope']}: {lwr['instructions']} loads, widths {lwr['widths']}) < a {LOAD_WORD_BYTES}-byte word: a byte-bound launch "
                         f"issuing {16 / lw:.1f}x the loads 16-byte loads need"})
  # R3: the L1 the carveout leaves, against an activation every block re-reads
  per_sm_shared = bps_used * occ["shared_a_block"]
  carve = min((c for c in chip["carveouts"] if c >= per_sm_shared), default=max(chip["carveouts"]))
  l1_left = chip["l1_unified"] - carve
  split = math.prod(d["tiles"] for d in dyn if d["run_time"])   # tiles over the run-time (token) extent: a block reads its tile's share
  reread = sum(a["bytes"] for a in w["activations"]) // split
  row |= {"carveout": carve, "l1_left": l1_left, "reread_an_sm": reread}
  if reread > l1_left:
    row["flags"].append({"rule": "R3 L1 left", "words": f"{row['symbol']}: activation {reread} B read in full by every block > L1 left {l1_left} B "
                         f"({chip['l1_unified']} unified - {carve} carveout for {bps_used} x {occ['shared_a_block']} B shared)"})
  # R5: padding tiles
  for d in dyn:
    if d["padding"]:
      fill = d["tiles"] / (d["tiles"] + d["padding"])
      row.setdefault("padding", []).append({**d, "fill": round(fill, 4)})
      if fill < PAD_FILL:
        row["flags"].append({"rule": "R5 padding", "words": f"{row['symbol']}: grid dim {d['dim']}: {d['rows']} rows in {d['tiles']} tiles of {d['tile_rows']} + {d['padding']} "
                             f"padding tiles: {fill:.0%} of the launched tiles' rows are rows"})
  # R6: a join across the launch's blocks (reading["join"] {form, claim, cooperative, tail_blocks}) must be able to finish
  if j := reading.get("join"):
    row["join"] = dict(j)
    if why := join_legality(j["form"], grid=blocks, slots=sms * occ["blocks_per_sm"], claim=j.get("claim"), cooperative=bool(j.get("cooperative")),
                            tail_blocks=j.get("tail_blocks")):
      row["flags"].append({"rule": "R6 join", "words": f"{row['symbol']}: {why}"})
  return row


def rank_launches(rows:Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
  """FutureSight's static order of judged launches that serve one node (judge_launch rows, one candidate each): a launch the
  rules flag after every unflagged one, then by predicted us, then the wider load width first (R8's reading; none last). An
  order of measurement, never a verdict; each row gets `rank` and `rank_why`."""
  def key(r):
    lw = r.get("load_width")
    return (bool(r["flags"]), r["predicted_us"], -(lw if lw is not None else -1.0))
  out = [dict(r) for r in sorted(rows, key=key)]
  for i, r in enumerate(out):
    r["rank"] = i + 1
    r["rank_why"] = (f"flagged ({', '.join(f['rule'] for f in r['flags'])})" if r["flags"] else "unflagged") + f", predicted {r['predicted_us']} us, load width {r.get('load_width')} B"
  return out


def join_legality(form:str, *, grid:int, slots:int, claim:str | None = None, cooperative:bool = False,
                  tail_blocks:int | None = None) -> str | None:
  """R6 legality of a join form (region_cost.JOINS) on one launch: None, or why it cannot run.
  grid_join: a block that waits on others must not hold the slot one of them needs. Items claimed in order from a
  counter (claim "ticket": a waiter waits only on items claimed before its own, by running blocks) are safe at any
  grid within one launch; a counter shared by every launch of a symbol must be first claimed after the PDL wait (else
  a later launch's early blocks claim from the live set). Items by block index need every block resident: a
  cooperative launch with grid <= slots.
  last_block: the tail is one block's (tail_blocks 1)."""
  if form in ("separate", "in_block"): return None
  if form == "last_block": return None if tail_blocks in (None, 1) else f"last_block: the tail is one block's, not {tail_blocks}"
  if form != "grid_join": return f"join form {form!r} unknown"
  if claim == "ticket": return None
  if claim == "block_index" and not cooperative: return "grid_join by block index: residency of every block is not guaranteed without a cooperative launch"
  if claim == "block_index": return None if grid <= slots else f"grid_join cooperative: grid {grid} over {slots} resident slots"
  return f"grid_join: claim {claim!r} (ticket or block_index)"


def stage_legality(facts:Mapping[str, Any], *, threads:int, shared:int, row_bytes:Sequence[int], items:int) -> str | None:
  """R7 legality of stage bulk_prewait: None, or why it cannot run: a chip with bulk async copies (compute capability 9
  or later), every copy a whole number of 16 bytes (the bulk copy's rule; the emitter's plan holds the offsets 16-byte
  aligned), the block's shared memory within the per-block limit (shared_mem_per_sm_bytes less the block reserve), and
  every item resident at once at it."""
  c = require_launch_facts(facts, "shared_mem_per_sm_bytes", "reserved_shared_mem_per_block_bytes", "compute_units", "compute_capability")
  if float(c["compute_capability"]) < 9: return f"compute capability {c['compute_capability']}: no bulk async copy (9.0 or later)"
  if bad := [b for b in row_bytes if b <= 0 or b % 16]: return f"bulk copies of {bad[0]} B: whole 16 bytes only"
  limit = c["shared_mem_per_sm_bytes"] - c["reserved_shared_mem_per_block_bytes"]
  if shared > limit: return f"{shared} B shared a block over the {limit} B a block may hold"
  from boltbeam.search.bubblebeam import slots
  if items > (n := slots(facts, threads, shared)): return f"{items} items over the {n} resident slots at {shared} B shared"
  return None


__all__ = ["CanonicalCandidate", "FILL_RATIO", "LAUNCH_RULE_FACTS", "LaunchDoesNotFit", "Legality", "PAD_FILL", "Priority",
           "StaticAssessment", "StaticRejection", "apply_coupled_row", "build_flash_legality", "build_flash_static_priority",
           "join_legality", "judge_launch", "launch_occupancy", "rank_launches", "stage_legality",
           "build_static_legality", "build_static_priority", "candidate_report", "classify_candidates",
           "classify_coupled_rows", "rank_static_candidates"]
