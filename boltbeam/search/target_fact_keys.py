"""One key per target fact, read in one place.

BubbleBeam, FutureSight and the flash decode legality rules read the same chip
limits. Each fact has exactly one key here; a provider that spells a fact
differently is translated in its adapter, never by an alias list, and a
different quantity (a per-CU ``lds_bytes_per_cu``) is never read as a
per-threadgroup limit. A present fact must be a positive int or reading fails
closed; an absent fact reads as ``None`` and each rule states what absence
means. The subgroup size is not read here: each candidate carries it in its
own target block.
"""
from __future__ import annotations

import json
import pathlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

MAX_THREADS = "max_threads_per_threadgroup"
MAX_LOCAL_MEMORY = "max_threadgroup_memory_bytes"
# Fixed shared-memory bytes the runtime adds to every launch on top of the kernel's own arrays.
RESERVED_LOCAL_MEMORY = "reserved_threadgroup_memory_bytes"
TARGETS_JSON = pathlib.Path(__file__).resolve().parents[1] / "data" / "targets.json"


def positive_fact(target_facts: Mapping[str, Any], key: str) -> int | None:
  """The fact's value, ``None`` when absent; a present non-positive or non-int value raises."""
  value = target_facts.get(key)
  if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
    raise ValueError(f"{key} must be positive")
  return value


@dataclass(frozen=True)
class TargetLimits:
  """Per-threadgroup limits of one target; ``None`` means the target did not supply the fact."""
  max_threads: int | None
  max_local_memory: int | None
  reserved_local_memory: int | None


def read_target_limits(target_facts: Mapping[str, Any]) -> TargetLimits:
  if not isinstance(target_facts, Mapping): raise ValueError("target facts must be a mapping")
  return TargetLimits(positive_fact(target_facts, MAX_THREADS), positive_fact(target_facts, MAX_LOCAL_MEMORY),
                      positive_fact(target_facts, RESERVED_LOCAL_MEMORY))


# The launch facts BubbleBeam's launch proposals and FutureSight's launch rules read, each by one name, at one path in a
# target's row of data/targets.json (``capabilities.fact_sources`` rows are where measured chip facts live). A fact is
# read here and nowhere else; a rule names the facts it needs and reading refuses every missing one by its name and path.
_FS = "capabilities.fact_sources."
LAUNCH_FACTS = {
  "compute_units": "compute_units", "memory_bandwidth_gbs": "memory_bandwidth_gbs",
  "matrix_tflops": "matrix_tflops", "fp32_tflops": "peak_tflops.fp32",
  "sm_stream_gbs": _FS + "sm_stream_gbs.value_gbs", "stream_block_threads": _FS + "sm_stream_gbs.block_threads",
  "registers_per_sm": _FS + "occupancy_scan.registers_per_sm", "registers_per_block": _FS + "occupancy_scan.registers_per_block",
  "max_registers_per_thread": _FS + "occupancy_scan.max_registers_per_thread", "l2_cache_bytes": _FS + "occupancy_scan.l2_cache_bytes",
  "max_threads_per_sm": _FS + "occupancy_scan.max_threads_per_sm", "max_blocks_per_sm": _FS + "occupancy_scan.max_blocks_per_sm",
  "reserved_shared_mem_per_block_bytes": _FS + "occupancy_scan.reserved_shared_mem_per_block_bytes",
  "warp_size": _FS + "hardware_scan.warp_size", "max_threads_per_block": _FS + "hardware_scan.max_threads_per_block",
  "shared_mem_per_sm_bytes": _FS + "hardware_scan.shared_mem_per_sm_bytes",
  "register_allocation_unit": _FS + "sm_architecture.register_allocation_unit", "sm_subpartitions": _FS + "sm_architecture.sm_subpartitions",
  "shared_memory_allocation_unit": _FS + "sm_architecture.shared_memory_allocation_unit",
  "l1_unified": _FS + "l1_unified_bytes_per_sm.value_bytes", "carveouts": _FS + "l1_unified_bytes_per_sm.shared_carveout_bytes",
  "dram_latency_ns": _FS + "dram_latency_ns.idle_ns", "l2_hit_ns": _FS + "dram_latency_ns.l2_hit_ns",
  "dispatch_us": _FS + "graph_dispatch_us.value_us", "launch_us": _FS + "step_launch_us.value_us",
  "l2_bandwidth_gbs": _FS + "l2_bandwidth_gbs.value_gbs", "compute_capability": "capabilities.match.compute_capability",
}
# the facts session_map.blocks_per_sm (the one occupancy rule, cuda_occupancy.h's limits) reads, by their registry names:
# BLOCK_FACTS before registers are known (BubbleBeam), OCCUPANCY_FACTS with them (FutureSight)
BLOCK_FACTS = ("warp_size", "max_threads_per_block", "max_blocks_per_sm", "max_threads_per_sm", "register_allocation_unit",
               "reserved_shared_mem_per_block_bytes", "shared_memory_allocation_unit", "shared_mem_per_sm_bytes")
OCCUPANCY_FACTS = BLOCK_FACTS + ("sm_subpartitions", "registers_per_block", "max_registers_per_thread", "registers_per_sm")
# A fact that may be 0 (no reserve); every other present number must be above 0.
_MAY_BE_ZERO = frozenset({"reserved_shared_mem_per_block_bytes"})


class MissingTargetFacts(ValueError):
  """Launch facts a rule needs that the target does not state; ``facts`` names each one."""
  def __init__(self, why:str, facts:list[str]):
    super().__init__(why)
    self.facts = list(facts)


def _absent(name:str, value:Any) -> bool:
  return value is None or value == {} or value == [] or (value == 0 and name not in _MAY_BE_ZERO)


def _at(row:Mapping[str, Any], path:str) -> Any:
  value: Any = row
  for part in path.split("."):
    if not isinstance(value, Mapping): return None
    value = value.get(part)
  return value


def read_launch_facts(row:Mapping[str, Any], names:Iterable[str] | None = None, *, strict:bool = True) -> dict[str, Any]:
  """The named launch facts (default all of LAUNCH_FACTS) of one targets.json row, flat by name. strict: a missing one
  refuses (MissingTargetFacts, every missing fact by name and path); else it reads as None."""
  if not isinstance(row, Mapping): raise ValueError("target row must be a mapping")
  names = list(LAUNCH_FACTS if names is None else names)
  unknown = [n for n in names if n not in LAUNCH_FACTS]
  if unknown: raise ValueError(f"no launch fact named {', '.join(unknown)} (target_fact_keys.LAUNCH_FACTS)")
  got = {n: _at(row, LAUNCH_FACTS[n]) for n in names}
  miss = [n for n in names if _absent(n, got[n])]
  if strict and miss:
    raise MissingTargetFacts(f"target {row.get('target_id')} states no {', '.join(f'{n} ({LAUNCH_FACTS[n]})' for n in miss)}", miss)
  return {n: (None if n in miss else v) for n, v in got.items()}


def require_launch_facts(facts:Mapping[str, Any] | None, *names:str) -> Mapping[str, Any]:
  """A flat launch-facts mapping (read_launch_facts' output, or a caller's own) holding every named fact; a missing one
  refuses by name. The one check every launch proposal and launch rule makes before it reads a fact."""
  facts = facts or {}
  miss = [n for n in names if _absent(n, facts.get(n))]
  if miss: raise MissingTargetFacts(f"launch facts {', '.join(miss)} missing (BoltBeam data/targets.json: "
                                    + ", ".join(LAUNCH_FACTS.get(n, n) for n in miss) + ")", miss)
  return facts


def target_row(target_id:str, targets_json:str | pathlib.Path | None = None) -> tuple[pathlib.Path, dict[str, Any]]:
  """(path, the one row of target_id) of a targets.json (default BoltBeam's data/targets.json)."""
  path = pathlib.Path(targets_json) if targets_json else TARGETS_JSON
  rows = [r for r in json.loads(path.read_text()).get("targets") or [] if isinstance(r, Mapping) and r.get("target_id") == target_id]
  if len(rows) != 1: raise MissingTargetFacts(f"{path} has no one row for target {target_id!r}", ["target_id"])
  return path, rows[0]


__all__ = ["BLOCK_FACTS", "LAUNCH_FACTS", "OCCUPANCY_FACTS", "MAX_LOCAL_MEMORY", "MAX_THREADS", "MissingTargetFacts", "RESERVED_LOCAL_MEMORY", "TARGETS_JSON",
           "TargetLimits", "positive_fact", "read_launch_facts", "read_target_limits", "require_launch_facts", "target_row"]
