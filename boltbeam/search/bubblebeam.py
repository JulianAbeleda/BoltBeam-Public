"""BubbleBeam: legal dimension values proposed from a target's declared facts.

CPU-only and policy-free. It reads the target facts an adapter supplies
(``boltbeam.search.futuresight_adapter.target_facts``) and filters caller-declared
axis values into the dimensions ``instantiate_candidates`` expands. It proposes
values per axis; it never builds, hashes or ranks a population. FutureSight
(``boltbeam.search.futuresight``) judges the population with the same facts.

Launch proposals (k_split, unroll_for and their occupancy helpers) give the one value of a launch axis a chip's launch
facts call for (target_fact_keys.read_launch_facts); generators call them, never a copy (the generator's launch rules forward to them).

BoltBeam owns this proposal logic. The tinygrad research adapter re-exports it.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from boltbeam.search.kernel_candidate import JSONValue, LegalDimensionProposal
from boltbeam.search.target_fact_keys import BLOCK_FACTS, OCCUPANCY_FACTS, read_target_limits, require_launch_facts
from boltbeam.core.refused import owner_import   # owner tooling (exp only), refused by name where absent


def dimension_mapping(proposals: Iterable[LegalDimensionProposal]) -> dict[str, tuple[JSONValue, ...]]:
  """Adapt proposal rows to ``instantiate_candidates`` dimensions."""
  rows = tuple(proposals)
  if len({row.path for row in rows}) != len(rows): raise ValueError("dimension proposal paths must be unique")
  return {row.path: row.values for row in sorted(rows, key=lambda row: row.path)}


def _positive_int(value: Any) -> bool:
  return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _legal_transform_sequence(value: Any, supported: frozenset[str]) -> bool:
  if not isinstance(value, (list, tuple)): return False
  for transform in value:
    if not isinstance(transform, Mapping) or set(transform) != {"op", "axis", "arg"}: return False
    if transform["op"] not in supported: return False
    if transform["axis"] is not None and (not isinstance(transform["axis"], int) or isinstance(transform["axis"], bool)): return False
  return True


@dataclass(frozen=True)
class ScheduleVocabulary:
  """Adapter from target-admitted tinygrad transforms to data dimensions."""
  transforms: frozenset[str]
  plan_kinds: frozenset[str]
  generic_control_plan_kind: str | None

  def propose_dimension(self, path: str, values: Iterable[JSONValue]) -> LegalDimensionProposal:
    legal = tuple(value for value in values if isinstance(value, str) and value in self.transforms)
    return LegalDimensionProposal(path, legal)


def target_schedule_vocabulary(target_facts: Mapping[str, JSONValue]) -> ScheduleVocabulary:
  """Consume target facts supplied by an adapter; no backend table is embedded here."""
  transforms = target_facts.get("compiler_transforms", ())
  if not isinstance(transforms, (list, tuple, frozenset)): raise ValueError("target compiler_transforms must be a sequence")
  if not all(isinstance(transform, str) for transform in transforms): raise ValueError("target compiler_transforms must contain strings")
  plan_kinds = target_facts.get("supported_plan_kinds", ())
  if not isinstance(plan_kinds, (list, tuple, frozenset)) or not all(isinstance(kind, str) for kind in plan_kinds):
    raise ValueError("target supported_plan_kinds must be a sequence of strings")
  control = target_facts.get("generic_control_plan_kind")
  if control is not None and (not isinstance(control, str) or control not in plan_kinds):
    raise ValueError("generic_control_plan_kind must name a supported plan kind")
  return ScheduleVocabulary(frozenset(transforms), frozenset(plan_kinds), control)


@dataclass(frozen=True)
class _StaticFacts:
  shape: Mapping[str, Any]
  vocabulary: ScheduleVocabulary
  max_threads: int | None
  max_local_memory: int | None


def _static_facts(workload_facts: Mapping[str, Any], target_facts: Mapping[str, Any]) -> _StaticFacts:
  """The one reader of workload/target facts; FutureSight's legality uses it too."""
  shape = workload_facts.get("shape", {})
  if not isinstance(shape, Mapping): raise ValueError("workload shape must be a mapping")
  limits = read_target_limits(target_facts)
  return _StaticFacts(dict(shape), target_schedule_vocabulary(target_facts), limits.max_threads, limits.max_local_memory)


def propose_legal_dimensions(workload_facts: Mapping[str, Any], target_facts: Mapping[str, Any],
                             axis_choices: Mapping[str, Sequence[JSONValue]]) -> tuple[LegalDimensionProposal, ...]:
  """Filter caller-declared axes using only supplied compiler/resource facts.

  The result is a sorted set of path/value rows, not a candidate population.
  Quantization, scalar/accumulator dtype, layout, and schedule remain separate
  paths; this function never infers one axis from another.
  """
  facts = _static_facts(workload_facts, target_facts); shape, vocabulary = facts.shape, facts.vocabulary
  supported = vocabulary.transforms

  proposals = []
  for path in sorted(axis_choices):
    raw_values = axis_choices[path]
    if isinstance(raw_values, (str, bytes)) or not isinstance(raw_values, Sequence):
      raise ValueError(f"axis choices for {path!r} must be a sequence")
    values: list[JSONValue] = []
    for value in raw_values:
      legal = True
      if path == "schedule.plan_kind": legal = isinstance(value, str) and value in vocabulary.plan_kinds
      elif path == "schedule.transforms": legal = _legal_transform_sequence(value, supported)
      elif path == "schedule.launch.threads": legal = _positive_int(value) and (facts.max_threads is None or value <= facts.max_threads)
      elif path.startswith("schedule.tile.") and path.rsplit(".", 1)[-1] in {"m", "n", "k"}:
        axis = path.rsplit(".", 1)[-1]; extent = shape.get(axis)
        legal = _positive_int(value) and _positive_int(extent) and extent % value == 0
      elif path.endswith((".vector_width", ".alignment", ".stage_count")): legal = _positive_int(value)
      elif path == "static_constraints.max_local_memory_bytes":
        legal = value is None or (_positive_int(value) and (facts.max_local_memory is None or value <= facts.max_local_memory))
      if legal: values.append(value)
    proposals.append(LegalDimensionProposal(path, tuple(values)))
  return tuple(proposals)


def _powers_of_two(limit:int) -> list[int]:
  out, n = [], 1
  while n <= limit:
    out.append(n)
    n *= 2
  return out


def subgroup_row_block_unit_rows(*, code_bytes:int, unit_bytes:int, block_elems:int, subgroup_size:int,
                                 max_threads:int | None) -> list[dict[str, JSONValue]]:
  """Coupled rows for an emitter whose subgroups each own one output row and whose lanes split one block's code bytes
  in whole load units (data/emitter_kinds.json: row_owner subgroup, lane_split block_code_units). From the chip's facts
  and the block layout only:

  - lane bytes (memory.b.vector_width): unit_bytes x units per lane, units per lane a power of two dividing the
    block's units; lanes per block = code_bytes / lane bytes, which must divide the subgroup.
  - rows per group (tile.n) = subgroups per group, powers of two while the group fits the chip's thread limit
    (launch.threads = rows per group x subgroup size).
  - tile.k = one block: k must be whole blocks.
  An unknown thread limit proposes one subgroup per group."""
  for name, value in (("code_bytes", code_bytes), ("unit_bytes", unit_bytes), ("block_elems", block_elems), ("subgroup_size", subgroup_size)):
    if not _positive_int(value): raise ValueError(f"{name} must be a positive int, got {value!r}")
  if code_bytes % unit_bytes: raise ValueError(f"{code_bytes} code bytes are not whole {unit_bytes}-byte load units")
  units = code_bytes // unit_bytes
  groups = _powers_of_two(max_threads // subgroup_size) if _positive_int(max_threads) else [1]
  rows: list[dict[str, JSONValue]] = []
  for per_lane in _powers_of_two(units):
    lanes = units // per_lane
    if units % per_lane or lanes > subgroup_size or subgroup_size % lanes: continue
    for g in groups:
      rows.append({"schedule.launch.threads": g * subgroup_size, "schedule.tile.n": g, "schedule.tile.k": block_elems,
                   "schedule.memory.b.vector_width": per_lane * unit_bytes, "schedule.memory.a.space": "global",
                   "schedule.pipeline.stage_count": 1})
  return rows


def cta_row_k_sweep_rows(*, block_elems:int, lanes_per_block_slice:int, subgroup_size:int,
                         max_threads:int | None) -> list[dict[str, JSONValue]]:
  """Coupled rows for an emitter that gives each output row one CTA of whole subgroups, each subgroup holding
  subgroup_size / lanes_per_block_slice slices that each read one block (data/emitter_kinds.json: row_owner cta,
  lane_split k_sweep). Subgroups per CTA are powers of two within the chip's thread limit; tile.k is one sweep of the
  CTA over k, so FutureSight's divisibility rule refuses a k that is not whole sweeps."""
  for name, value in (("block_elems", block_elems), ("lanes_per_block_slice", lanes_per_block_slice), ("subgroup_size", subgroup_size)):
    if not _positive_int(value): raise ValueError(f"{name} must be a positive int, got {value!r}")
  if subgroup_size % lanes_per_block_slice: raise ValueError("a subgroup must hold whole block slices")
  slices = subgroup_size // lanes_per_block_slice
  warps = _powers_of_two(max_threads // subgroup_size) if _positive_int(max_threads) else [1]
  return [{"schedule.launch.threads": w * subgroup_size, "schedule.tile.n": 1, "schedule.tile.k": block_elems * w * slices,
           "schedule.memory.b.vector_width": 2, "schedule.memory.a.space": "global", "schedule.pipeline.stage_count": 1} for w in warps]


# ---- launch proposals (every generator family's): facts from target_fact_keys.read_launch_facts -----------------------

def k_split(tiles:int, slots:int | Callable[[int], int], units:int) -> int:
  """R1 k_split: a product whose tiles do not fill the resident slots splits its K into d parts: 1 when tiles >= slots(1)
  > 0; else the largest divisor d of units with tiles x d <= slots(d) (one wave). slots is an int, or a function of d
  when the split changes a block's resources (its shared memory); slots(1) 0: an unsplit block does not fit, the split is
  chosen among those that do."""
  at = slots if callable(slots) else (lambda d: slots)
  if at(1) and tiles >= at(1): return 1
  ok = [d for d in range(1, max(1, units) + 1) if units % d == 0 and tiles * d <= at(d)]
  return max(ok) if ok else 1


def blocks_an_sm(facts:Mapping[str, Any], threads:int, shared:int, registers:int = 0) -> int:
  """Resident blocks an SM: session_map.blocks_per_sm (the one occupancy rule); registers 0 before a compile knows them."""
  from boltbeam.workflow.session_map import blocks_per_sm
  return blocks_per_sm(threads, registers, shared, require_launch_facts(facts, *(OCCUPANCY_FACTS if registers else BLOCK_FACTS)))[0]


def slots(facts:Mapping[str, Any], threads:int, shared:int, registers:int = 0) -> int:
  """Resident block slots of the chip (SMs x blocks an SM) at a block's threads, shared memory and (once compiled) registers."""
  return require_launch_facts(facts, "compute_units")["compute_units"] * blocks_an_sm(facts, threads, shared, registers)


def in_flight_need(bandwidth_gbs:float, sms:int, latency_ns:float) -> float:
  """Bytes an SM keeps in flight to stream its share of DRAM bandwidth at that latency (Little's law)."""
  return bandwidth_gbs / sms * latency_ns


def warps_an_sm(facts:Mapping[str, Any], blocks:int, warps_a_block:int, threads:int, shared:int) -> int:
  sms = require_launch_facts(facts, "compute_units")["compute_units"]
  return min(blocks_an_sm(facts, threads, shared), -(-blocks // sms)) * warps_a_block


def unroll_for(facts:Mapping[str, Any], warps_sm:int, bytes_a_load:int, trips:int, active_sms:int | None = None) -> tuple[int, str]:
  """R2 unroll_for, (unroll, why): Little's law at the idle DRAM latency: the least power of two u with warps_sm x 32 x
  bytes_a_load x u >= the in-flight need, at most the largest power of two <= trips (a loop of trips iterations a lane).
  active_sms: the SMs that stream (a grid of fewer blocks than SMs): each carries bandwidth / active_sms."""
  c = require_launch_facts(facts, "memory_bandwidth_gbs", "compute_units", "dram_latency_ns")
  sms = min(c["compute_units"], active_sms) if active_sms else c["compute_units"]
  want = in_flight_need(c["memory_bandwidth_gbs"], sms, c["dram_latency_ns"])
  per = max(1, warps_sm) * 32 * bytes_a_load
  u = 1 << max(0, math.ceil(math.log2(max(1.0, want / per))))
  cap = 1 << max(0, int(math.log2(max(1, trips))))
  u = min(u, cap)
  return u, (f"{warps_sm} warps an SM x 32 x {bytes_a_load} B x {u} = {per * u} B in flight vs {c['memory_bandwidth_gbs']} GB/s / "
             f"{sms} {'streaming ' if sms != c['compute_units'] else ''}SMs x {c['dram_latency_ns']} ns = {want:.0f} B" + (f" (capped at the loop's {trips} trips)" if u == cap and per * u < want else ""))


def rows_for_reuse(tokens:int, act_bytes:float, weight_bytes:float) -> int:
  """R4 rows_for_reuse: the least output rows a block owns so that the activation it stages (tokens x K x act_bytes, read
  again by every block of its K part) moves no more bytes than the weights it streams (rows x K x weight_bytes): rows >=
  tokens x act_bytes / weight_bytes (f32 activations on 1-byte codes: 4 T)."""
  if tokens < 1 or act_bytes <= 0 or weight_bytes <= 0: raise ValueError("tokens, act_bytes and weight_bytes must be positive")
  return max(1, math.ceil(tokens * act_bytes / weight_bytes))


def stage_for(facts:Mapping[str, Any], *, bytes_item:int, items:int, threads:int, shared_other:int, row_bytes:Sequence[int]) -> tuple[str, str]:
  """R7 stage_for, (stage, why): an item's weight rows streamed in its product loop or staged by one bulk async copy
  before the PDL wait, the cheaper by region_cost.stage_cost among the forms FutureSight's stage_legality admits (the
  staged rows and the block's other shared memory within the block's limit, every row run 16-byte whole, every item
  resident at that shared memory)."""
  from boltbeam.search import futuresight as fs; rc = owner_import("boltbeam.search.region_cost")
  why = fs.stage_legality(facts, threads=threads, shared=shared_other + bytes_item, row_bytes=row_bytes, items=items)
  costs = {f: rc.stage_cost(facts, f, bytes_item=bytes_item, items=items, threads=threads) for f in rc.STAGES}
  best = "stream" if why else min(costs, key=lambda f: costs[f][0])
  return best, "; ".join(w for _, w in costs.values()) + (f"; bulk_prewait not legal: {why}" if why else "") + f" -> {best}"


def combine_for(facts:Mapping[str, Any], *, tail_bytes:int, tail_blocks:int, threads:int, forms:Sequence[str] | None = None,
                recompute_bytes_a_block:int | None = None, consumers:int | None = None) -> tuple[str, dict[str, Any], str]:
  """R6 combine_for, (form, {form: us or None}, why): how a reduction-shaped region joins its phases across blocks, the
  form of least predicted cost (region_cost.join_cost) among `forms` (the emitter's forms FutureSight's join_legality
  admits; default every form). Ties keep the order of region_cost.JOINS (separate first: no new code path for nothing)."""
  rc = owner_import("boltbeam.search.region_cost")
  forms = tuple(rc.JOINS if forms is None else forms)
  costs = {f: rc.join_cost(facts, f, tail_bytes=tail_bytes, tail_blocks=tail_blocks, threads=threads,
                           recompute_bytes_a_block=recompute_bytes_a_block, consumers=consumers) for f in forms}
  priced = [f for f in rc.JOINS if f in costs and costs[f][0] is not None]
  if not priced: raise ValueError(f"no join form of {forms} has a cost")
  best = min(priced, key=lambda f: costs[f][0])
  return best, {f: costs[f][0] for f in forms}, "; ".join(costs[f][1] for f in forms) + f" -> {best}"


# ---- weight-read proposals: what a decode-width product's weight read allows (prewait, the FMA path) ------------------
def _flop_a_byte(facts:Mapping[str, Any]) -> float:
  c = require_launch_facts(facts, "memory_bandwidth_gbs", "fp32_tflops")
  return c["fp32_tflops"] * 1e12 / (c["memory_bandwidth_gbs"] * 1e9)


def weight_read_bound(weight_bytes:float, flops:float, facts:Mapping[str, Any]) -> bool:
  """The launch's weight read takes at least as long as its FP32 work on this chip."""
  return weight_bytes * _flop_a_byte(facts) >= flops


def fma_width_bound(code_bytes_per_value:float, facts:Mapping[str, Any]) -> float:
  """Largest width T whose dequant-and-FMA product, (2 T + 1) flop a weight, stays under its weight read."""
  return (_flop_a_byte(facts) * code_bytes_per_value - 1) / 2


def prewait_applies(weight_bytes:float, flops:float, facts:Mapping[str, Any], early_bytes:float | None = None) -> tuple[bool, str]:
  """Weights to L2 before the PDL wait: the launch reads weights, is weight-read bound, and its early bytes fit half the L2."""
  if weight_bytes <= 0: return False, "reads no weights"
  c = require_launch_facts(facts, "memory_bandwidth_gbs", "fp32_tflops", "l2_cache_bytes")
  eb = weight_bytes if early_bytes is None else early_bytes
  if eb > c["l2_cache_bytes"] / 2: return False, f"{eb:.0f} B prefetched before the wait over half the L2 ({c['l2_cache_bytes']} B)"
  if not weight_read_bound(weight_bytes, flops, c): return False, "compute bound at this width"
  return True, f"weight-read bound ({weight_bytes:.0f} B, {flops:.0f} flop), fits L2"


def fp8_path(T:int, facts:Mapping[str, Any]) -> tuple[str, float]:
  """FP8 rows (1 code byte a weight) at width T: dequant_fma within fma_width_bound, else mma_f8; and the bound."""
  bound = fma_width_bound(1, facts)
  return ("dequant_fma" if T <= bound else "mma_f8"), bound


__all__ = ["JSONValue", "LegalDimensionProposal", "ScheduleVocabulary", "blocks_an_sm", "combine_for", "cta_row_k_sweep_rows", "dimension_mapping", "fma_width_bound", "fp8_path",
           "in_flight_need", "k_split", "prewait_applies", "propose_legal_dimensions", "rows_for_reuse", "slots", "stage_for", "subgroup_row_block_unit_rows", "target_schedule_vocabulary",
           "unroll_for", "warps_an_sm", "weight_read_bound"]
