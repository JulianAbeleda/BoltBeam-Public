"""Match the native launch and graph submissions to actual recorded turns."""
from __future__ import annotations

from bisect import bisect_left
import json
from pathlib import Path
from typing import Iterable, Mapping

from boltbeam.search.kernel_list import FRONTIER, FRONTIER_CONTRACT

ACK = b"GGML_CUDA_EXT_FRONTIER_ACK: "
SUBMISSIONS = b"GGML_CUDA_EXT_FRONTIER_SUBMISSIONS: "
ONE_USE = b"GGML_CUDA_EXT_FRONTIER_ONE_USE: "
FIXED_DIRECT = {"first_use", "instantiate_pending"}


def requirements(entries:Iterable[Mapping]) -> dict:
  return {(e["id"], i): {"sha256": q["kernel"]["sha256"],
                         "immutable_prefix": "immutable_prewait" in q["launch"],
                         "reads": [(a["node"], a["src"]) for a in q["launch"][FRONTIER]["reads"]],
                         "writes": [(a["node"], a["src"]) for a in q["args"] if a.get("writes") is True]}
          for e in entries for i, q in enumerate(e.get("launches") or []) if FRONTIER in (q.get("launch") or {})}


def _object(raw:bytes) -> dict:
  row = json.loads(raw)
  if not isinstance(row, dict) or row.get("contract") != FRONTIER_CONTRACT:
    raise ValueError("invalid receipt contract")
  return row


def _capture(row:dict, graph:bool) -> tuple[int, int, int]:
  uid, generation, capture = row.get("graph_uid"), row.get("generation"), row.get("capture_id")
  if not all(type(n) is int for n in (uid, generation, capture)) or uid <= 0 or generation <= 0 or (capture <= 0 if graph else capture != 0):
    raise ValueError("invalid graph/generation/capture identity")
  return uid, generation, capture


def _fixed_program(row:dict, *, graph:bool) -> tuple[int, str] | None:
  key, phase = row.get("fixed_program_key"), row.get("fixed_lifecycle")
  if "fixed_program_key" not in row and "fixed_lifecycle" not in row:
    return None
  phases = {"capture"} if graph else FIXED_DIRECT | {"check", "direct"}
  if type(key) is not int or not 0 <= key <= (1 << 64) - 1 or not isinstance(phase, str) or phase not in phases:
    raise ValueError("invalid fixed-program ownership or lifecycle")
  return key, phase


def _coordinates(row:dict, name:str) -> list[tuple[int, int]]:
  values = row.get(name)
  if not isinstance(values, list) or any(
    not isinstance(a, dict) or not all(type(a.get(k)) is int for k in ("node", "src", "data", "bytes"))
    or min(a["node"], a["src"]) < 0 or min(a["data"], a["bytes"]) <= 0 for a in values):
    raise ValueError(f"invalid {name} spans")
  return sorted((a["node"], a["src"]) for a in values)


def _ack(row:dict, required:dict, mode:str, *, submitted:bool = True) -> tuple[tuple, tuple, int] | None:
  if not isinstance(row.get("entry"), str) or type(row.get("launch")) is not int:
    raise ValueError("invalid entry/launch identity")
  key = row["entry"], row["launch"]
  if key not in required:
    return None
  want = required[key]
  graph = mode == "actual_capture_edges"
  anchor, candidate, at = row.get("frontier_node"), row.get("candidate_node"), row.get("at_us", 0)
  if (row.get("mode") != mode or row.get("kernel_sha256") != want["sha256"] or row.get("effective_pdl") is not True or
      row.get("immutable_prefix", False) is not want["immutable_prefix"] or
      row.get("submitted") is not submitted or row.get("sealed") is not graph or not all(type(n) is int for n in (anchor, candidate)) or
      not 0 <= anchor < candidate or type(at) is not int or (at <= 0 if submitted else at != 0) or
      any(_coordinates(row, name) != sorted(want[name]) for name in ("reads", "writes"))):
    raise ValueError(f"{key[0]} launch {key[1]} differs from the required {mode} launch")
  return key, _capture(row, graph), at


def _site(row:dict) -> tuple:
  spans = tuple(sorted((kind, x["node"], x["src"], x["data"], x["bytes"])
                       for kind in ("reads", "writes") for x in row[kind]))
  return row["generation"], row["frontier_node"], row["candidate_node"], spans


def _times(row:dict) -> list[int]:
  times = row.get("times_us")
  if (row.get("clock") != "ggml_time_us" or not isinstance(times, list) or not times or
      not all(type(t) is int and t > 0 for t in times) or any(a > b for a, b in zip(times, times[1:]))):
    raise ValueError("invalid monotonic submission times")
  return times


def inspect(log:Path, turns:dict[int, dict], required:dict, mode:str) -> tuple[dict, list[str]]:
  """A warm-up or cache-fill launch alone cannot qualify a recorded turn."""
  if mode not in ("actual_capture_edges", "direct_same_stream"):
    raise ValueError(f"unknown stream-frontier mode {mode!r}")
  raw = log.read_bytes() if log.is_file() else b""
  acknowledgments, submits, found, errors = [], {}, {}, []
  fixed_graphs, fixed_direct, retired = set(), {}, {}
  graph = mode == "actual_capture_edges"

  def remember(key, identity, turn):
    row = found.setdefault(key, {"entry": key[0], "launch": key[1], "kernel_sha256": required[key]["sha256"],
                                 "first_identity": list(identity), "turns": set()})
    row["turns"].add(turn)

  if graph:
    for line in raw.splitlines():
      try:
        if SUBMISSIONS in line:
          row = _object(line.partition(SUBMISSIONS)[2])
          identity = _capture(row, True)
          if identity in submits:
            raise ValueError("duplicate graph submission summary")
          submits[identity] = _times(row)
        if ONE_USE in line:
          row = _object(line.partition(ONE_USE)[2])
          if verified := _ack(row, required, mode, submitted=False):
            key, identity, _ = verified
            owner = _fixed_program(row, graph=True)
            if owner is None:
              raise ValueError("one-use graph has no fixed-program owner")
            sites = retired.setdefault((key, identity[0], owner[0]), set())
            site = _site(row)
            if site in sites:
              raise ValueError("duplicate one-use graph site")
            sites.add(site)
        if ACK in line:
          row = _object(line.partition(ACK)[2])
          if row.get("mode") != "direct_same_stream" and (verified := _ack(row, required, mode)):
            fixed_owner = _fixed_program(row, graph=True)
            acknowledgments.append((*verified, fixed_owner))
      except (ValueError, UnicodeError) as exc:
        errors.append(str(exc))
  for turn, span in turns.items():
    for line in raw[span["start_byte"]:span["end_byte"]].splitlines():
      if ACK not in line:
        continue
      try:
        row = _object(line.partition(ACK)[2])
        if not graph or row.get("mode") == "direct_same_stream":
          if verified := _ack(row, required, "direct_same_stream"):
            key, identity, at = verified
            fixed_owner = _fixed_program(row, graph=False)
            if not span["start_us"] <= at <= span["end_us"]:
              continue
            if not graph:
              remember(key, identity, turn)
            elif fixed_owner and fixed_owner[1] in FIXED_DIRECT:
              uid, _, _ = identity
              program, stage = fixed_owner
              record = fixed_direct.setdefault((key, uid, program, stage), {"turns": set(), "sites": set(), "count": 0})
              record["turns"].add(turn)
              record["sites"].add(_site(row))
              record["count"] += 1
            else:
              raise ValueError(f"{key[0]} launch {key[1]} lacks an admitted fixed-program direct lifecycle during graph timing")
      except (ValueError, UnicodeError) as exc:
        errors.append(f"turn {turn}: {exc}")
  for key, identity, at, fixed_owner in acknowledgments:
    times = submits.get(identity, [])
    if times and times[0] != at:
      errors.append(f"entry {key[0]} launch {key[1]}: first sealed submission does not match its acknowledgment")
      continue
    for turn, span in turns.items():
      lo, hi = span["start_us"], span["end_us"]
      if (i := bisect_left(times, lo)) < len(times) and times[i] <= hi:
        remember(key, identity, turn)
        if fixed_owner:
          fixed_graphs.add((key, identity[0], fixed_owner[0]))
  fixed_proof = []
  for (key, uid, program, stage), evidence in fixed_direct.items():
    owner = key, uid, program
    row = {"entry": key[0], "launch": key[1], "graph_uid": uid, "fixed_program_key": program,
           "fixed_lifecycle": stage, "turns": sorted(evidence["turns"]), "count": evidence["count"]}
    if owner not in fixed_graphs:
      sites = evidence["sites"]
      if stage != "first_use" or len(sites) != evidence["count"] or not sites <= retired.get(owner, set()):
        errors.append(f"{key[0]} launch {key[1]}: fixed program {program} has direct submissions but no sealed graph submission in recorded turns")
        continue
      row["retired_without_submission"] = True
    fixed_proof.append(row)
  for entry, launch in sorted(required.keys() - found.keys()):
    errors.append(f"entry {entry} launch {launch}: no {mode} submission during recorded turns")
  proof = {"mode": mode, "log": str(log), "turn_spans": turns,
           "launches": [{**row, "turns": sorted(row["turns"])} for row in found.values()]}
  if fixed_proof:
    proof["fixed_direct"] = fixed_proof
  return proof, [f"stream frontier: {why}" for why in dict.fromkeys(errors)]


def recorded(arm:Mapping, entries:Iterable[Mapping], mode:str, expected_log:Path) -> list[str]:
  """Recheck a completed arm's raw log before reusing its result."""
  required = requirements(entries)
  if not required:
    return []
  proof = arm.get("stream_frontier") or {}
  try:
    log = Path(proof["log"]).resolve(strict=True)
    spans = {int(i): span for i, span in proof["turn_spans"].items()}
    if (proof["mode"] != mode or log != expected_log.resolve() or
        set(spans) != {t["i"] for t in arm["turns"]} or any(
          not (0 <= span["start_byte"] <= span["end_byte"] <= log.stat().st_size and
               0 < span["start_us"] <= span["end_us"]) for span in spans.values())):
      raise ValueError("mode, log path, or turn bounds differ from the recorded arm")
    fresh, errors = inspect(log, spans, required, mode)
    supported = {(row["entry"], row["launch"]): row for row in proof["launches"]}
    if any(supported.get((row["entry"], row["launch"])) != row for row in fresh["launches"]):
      raise ValueError("saved launch evidence differs from the recorded log")
    saved_direct = [row for row in proof.get("fixed_direct", []) if (row["entry"], row["launch"]) in required]
    if fresh.get("fixed_direct", []) != saved_direct:
      raise ValueError("saved fixed-program direct evidence differs from the recorded log")
    return errors
  except (KeyError, TypeError, ValueError, OSError) as exc:
    return [f"stream frontier: cannot verify recorded arm: {exc}"]
