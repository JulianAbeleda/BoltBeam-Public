"""Where one request's wall time went, from a GPU trace: the time budget.

    wall = kernels (their union) + exposed copy + idle + host time outside the GPU window

The window runs from the first GPU operation to the last (kernel, copy or memset) inside the span asked for. Kernels are
the union of every kernel's span, split into families by a data table (data/kernel_registry.json, rows keyed by the
engine and the GPU vendor). Exposed copy is copy time with no kernel running; idle is window time with neither a kernel
nor a copy in flight. Each idle gap above a threshold is attributed: its neighbouring kernels and, per instant, the GPU
API call in flight on the host (data/gap_causes.json; no call in flight is CPU work). Host time outside the window is
the client's wall time for the request less the window.

The four parts are measured each on its own (idle is the sum of the gaps, not the window less the rest), and the record
says how far their sum is from the wall. It never forces the sum: what does not add up is `unattributed_ms`.

Engine-neutral by rule (policy/guards.py, budget core): nothing in this module names an engine or a kernel; an engine
and a vendor are keys into the data tables. The trace is a Timeline (kernels, copies, API calls, in ns); nsys's sqlite
export is one reader of it (timeline_from_nsys).

A decode request (decode_budget) is the same budget over the request, then one per step: the request cut into forwards at
the reads of their results, the prompt's those read before the first generated token reached the client, the rest told
the model's or the draft head's by the engine's own counts (its decode row and the request's spec-decode counters), a
step from one verify's result read to the next. Its span and first-token mark are the driver's (runtime/vllm_mtp_drive,
llama_server_decode_drive --mtp-prompts --first-token-mark: on the host's CLOCK_MONOTONIC, placed by the trace's
systemClockNs as a prefill request's is); a cut that does not give the engine's counts is refused.
The capture is the driver under nsys with the flags vendor_capture._nsys_argv uses (CUDA and NVTX traced, graph nodes
traced, sampling and context switches off, a flush timer for a server stopped by signal), then `nsys export --type sqlite`;
the same driver command untraced gives the capture overhead (the CLI's --untraced)."""
from __future__ import annotations

import bisect
import heapq
import json
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any, NamedTuple

SCHEMA = "boltbeam.time_budget.v1"
DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
GAP_MS = 1.0  # a named constant, not derived: the prefill record's gap split (gaps at least this long attributed one by one, shorter
# ones summed as small gaps), kept as the records before it were made so they compare; a decode attributes every gap (decode_budget)
# Named constants, not derived, each the prefill record's as it was made (changing one changes that record): the
# allowance of the sums check (`sums`, recorded as tolerance_ms beside it; a decode's parts meet its wall by construction,
# host time being the residual), and how many names a reader is shown, display cuts only (every call, gap and kernel stays
# in the sums; the lists are the largest first).
TOLERANCE_PCT = 1.0  # the parts must sum to the wall within this share of it (or TOLERANCE_MIN_MS, the larger)
TOLERANCE_MIN_MS = 2.0
LIST_GAPS = 12  # the largest gaps listed one by one
OTHER_NAMES = 8  # the largest kernels no family row took, listed so a missing row is seen
CALLS_PER_CAUSE = 4  # the calls named under each cause
CALLS_PER_GAP = 3  # the calls named under each listed gap


@dataclass
class Timeline:
  """One GPU trace, session-relative ns. kernels: (start, end, name, stream); copies: {start_ns, end_ns, bytes, kind,
  memory, stream}; calls: (start, end, name) host API calls; clock: how the trace's ns map to the host's monotonic clock."""
  kernels: list[tuple[int, int, str, Any]] = field(default_factory=list)
  copies: list[dict[str, Any]] = field(default_factory=list)
  calls: list[tuple[int, int, str]] = field(default_factory=list)
  monotonic_origin_ns: int | None = None  # host CLOCK_MONOTONIC at trace ns 0, when the reader knows it
  source: str = ""
  grids: list[tuple[int, int, int]] = field(default_factory=list)  # each kernel's launch grid, aligned with kernels, when the reader has it
  # parallel lists, when the reader has them: the launching call of each kernel and copy (correlation id), and each
  # call's thread and correlation id (aligned with calls, after their sort): a launch -> its work, a thread's own order
  kernel_correlations: list[int] = field(default_factory=list)
  copy_correlations: list[int] = field(default_factory=list)
  call_threads: list[int] = field(default_factory=list)
  call_correlations: list[int] = field(default_factory=list)
  idents: list[tuple[str, tuple[int, int, int]]] = field(default_factory=list)  # each kernel's demangled name and block, aligned with kernels, when the reader has them
  # when the reader has them: each kernel's and copy's CUDA graph (None: launched eagerly), each call's stream (the stream
  # of the eager work it put on one: a launch, a copy, a stream sync, an event record; None for a graph launch or a call
  # with no stream), and each kernel's resources (registers a thread, static and dynamic shared bytes a block)
  kernel_graphs: list[Any] = field(default_factory=list)
  copy_graphs: list[Any] = field(default_factory=list)
  call_streams: list[Any] = field(default_factory=list)
  resources: list[tuple[Any, Any, Any]] = field(default_factory=list)
  clusters: list[tuple[int, int, int] | None] = field(default_factory=list)  # CUPTI observed dimensions; absent on older exports
  kernel_launch_attributes: list[tuple[int | None, ...]] = field(default_factory=list)  # CUPTI_LAUNCH_ATTRIBUTES, aligned with kernels
  kernel_graph_nodes: list[Any] = field(default_factory=list)  # each graphed kernel's CUDA graph node id (CUPTI graphNodeId: capture order), aligned with kernels
  kernel_pids: list[int] = field(default_factory=list)
  relinked: int = 0  # graph launches whose kernels CUPTI left without a correlation, joined by relink_graph_launches


CUPTI_LAUNCH_ATTRIBUTES = {
    "cacheConfig": "cache_config_raw",
    "sharedMemoryLimitConfig": "shared_limit_config_raw",
    "sharedMemoryRequestedPercentage": "requested_shared_percentage",
    "sharedMemoryExecuted": "executed_shared_bytes",
    "staticSharedMemory": "static_shared_bytes",
    "dynamicSharedMemory": "dynamic_shared_bytes",
}


_COPY_KINDS = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}
_MEM_KINDS = {0: "pageable", 1: "pinned", 2: "device"}
_SHORT = {"Host-to-Device": "HtoD", "Device-to-Host": "DtoH", "Device-to-Device": "DtoD", "Peer-to-Peer": "PtoP"}


def timeline_from_nsys(db:str | pathlib.Path) -> Timeline:
  """An nsys capture's sqlite export as a Timeline: CUPTI kernel, memcpy, memset and runtime/driver API rows."""
  import sqlite3
  with sqlite3.connect(db) as con:
    tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    has = tables.__contains__
    strings = dict(con.execute("select id, value from StringIds")) if has("StringIds") else {}
    enum = lambda t, d: {i: n for i, _, n in con.execute(f"select * from {t}")} if has(t) else d  # noqa: E731
    oper, mem = enum("ENUM_CUDA_MEMCPY_OPER", _COPY_KINDS), enum("ENUM_CUDA_MEM_KIND", _MEM_KINDS)
    mk = lambda m: str(mem.get(m, m)).lower().replace("cuda_memopr_memory_kind_", "")  # noqa: E731
    columns = lambda t: {r[1] for r in con.execute(f"pragma table_info({t})")}  # noqa: E731
    opt = lambda t, c: c if c in columns(t) else "null"  # noqa: E731  (an older export, or a hand-made one, lacks the column)
    kc = columns("CUPTI_ACTIVITY_KIND_KERNEL") if has("CUPTI_ACTIVITY_KIND_KERNEL") else set()
    grid = ", gridX, gridY, gridZ" if "gridX" in kc else ""
    ident = ", demangledName, blockX, blockY, blockZ" if {"demangledName", "blockX"} <= kc else ""  # the template and the block: the kernel key's (workflow/kernel_keys)
    rows = list(con.execute(f"select start, end, shortName, streamId, {opt('CUPTI_ACTIVITY_KIND_KERNEL', 'correlationId')}{grid}{ident} from CUPTI_ACTIVITY_KIND_KERNEL order by rowid")) if kc else []
    cluster = ", clusterX, clusterY, clusterZ" if {"clusterX", "clusterY", "clusterZ"} <= kc else ""
    extra = list(con.execute(f"select {opt('CUPTI_ACTIVITY_KIND_KERNEL', 'graphId')}, {opt('CUPTI_ACTIVITY_KIND_KERNEL', 'registersPerThread')}, "
                             f"{opt('CUPTI_ACTIVITY_KIND_KERNEL', 'staticSharedMemory')}, {opt('CUPTI_ACTIVITY_KIND_KERNEL', 'dynamicSharedMemory')}{cluster} "
                             "from CUPTI_ACTIVITY_KIND_KERNEL order by rowid")) if kc else []  # the same rows in the same order
    attrs = []
    if kc.intersection(CUPTI_LAUNCH_ATTRIBUTES):
      cols = ", ".join(c if c in kc else "null" for c in CUPTI_LAUNCH_ATTRIBUTES)
      attrs = list(con.execute(f"select {cols} from CUPTI_ACTIVITY_KIND_KERNEL order by rowid"))
    nodes = [r[0] for r in con.execute("select graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL order by rowid")] if "graphNodeId" in kc else []
    pids = [(r[0] >> 24) & 0xffffff for r in con.execute("select globalPid from CUPTI_ACTIVITY_KIND_KERNEL order by rowid")] if "globalPid" in kc else []
    kernels = [(a, e, str(strings.get(n, n)), st) for a, e, n, st, *_ in rows]
    g0 = 5 + (3 if grid else 0)
    kinds: dict[tuple, tuple[str, tuple[int, int, int]]] = {}  # one shared (demangled, block) a kind of launch, not one a launch
    cps = [(a, e, b, _SHORT.get(oper.get(k), oper.get(k, str(k))), mk(src), st, c, mk(dst), g, pid) for a, e, b, k, src, st, c, dst, g, pid in
           con.execute(f"select start, end, bytes, copyKind, srcKind, streamId, {opt('CUPTI_ACTIVITY_KIND_MEMCPY', 'correlationId')}, "
                       f"{opt('CUPTI_ACTIVITY_KIND_MEMCPY', 'dstKind')}, {opt('CUPTI_ACTIVITY_KIND_MEMCPY', 'graphNodeId')}, {opt('CUPTI_ACTIVITY_KIND_MEMCPY', 'globalPid')} from CUPTI_ACTIVITY_KIND_MEMCPY")] if has("CUPTI_ACTIVITY_KIND_MEMCPY") else []
    cps += [(a, e, b, "memset", "device", st, c, "device", g, None) for a, e, b, st, c, g in
            con.execute(f"select start, end, bytes, streamId, {opt('CUPTI_ACTIVITY_KIND_MEMSET', 'correlationId')}, {opt('CUPTI_ACTIVITY_KIND_MEMSET', 'graphNodeId')} "
                        "from CUPTI_ACTIVITY_KIND_MEMSET")] if has("CUPTI_ACTIVITY_KIND_MEMSET") else []
    # a call's stream: the eager work it put on a stream (a graph's kernels and copies run on the graph's own streams)
    graphed = {c for (_, _, _, _, c, *_), (g, *_) in zip(rows, extra) if g is not None}   # a graph launch's call: its copies may carry no node id
    on = {c: st for (_, _, _, st, c, *_), (g, *_) in zip(rows, extra) if g is None and c is not None}
    on.update({x[6]: x[5] for x in cps if x[8] is None and x[6] is not None and x[6] not in graphed})
    for t, col in (("CUPTI_ACTIVITY_KIND_SYNCHRONIZATION", "streamId"), ("CUPTI_ACTIVITY_KIND_CUDA_EVENT", "streamId")):
      if has(t) and {"correlationId", col} <= columns(t):
        on.update({c: st for c, st in con.execute(f"select correlationId, {col} from {t}") if st is not None and 0 <= st < 0xFFFFFFFF})
    copies = [{"start_ns": a, "end_ns": e, "bytes": b, "kind": k, "memory": m, "stream": st, **({"dst_memory": d} if d != "none" else {}), **({"pid": (pid >> 24) & 0xffffff} if pid is not None else {})}
              for a, e, b, k, m, st, _, d, _, pid in cps]
    calls = sorted([(a, e, re.sub(r"_v\d+$", "", str(strings.get(n, n))), t, c) for a, e, n, t, c in
                   con.execute(f"select start, end, nameId, {opt('CUPTI_ACTIVITY_KIND_RUNTIME', 'globalTid')}, {opt('CUPTI_ACTIVITY_KIND_RUNTIME', 'correlationId')} from CUPTI_ACTIVITY_KIND_RUNTIME")], key=lambda c: c[:3]) if has("CUPTI_ACTIVITY_KIND_RUNTIME") else []
    origin = None
    if has("TARGET_INFO_SESSION_START_TIME"):
      cols = [d[0] for d in con.execute("select * from TARGET_INFO_SESSION_START_TIME").description]
      row = con.execute("select * from TARGET_INFO_SESSION_START_TIME").fetchone()
      if row and "systemClockNs" in cols:
        origin = int(row[cols.index("systemClockNs")])  # the session's start on the host's CLOCK_MONOTONIC
  return relink_graph_launches(Timeline(kernels, copies, [c[:3] for c in calls], origin, str(db), [tuple(r[5:8]) for r in rows] if grid else [],
                  [r[4] for r in rows], [c[6] for c in cps], [c[3] for c in calls], [c[4] for c in calls],
                  [kinds.setdefault(r[g0:g0 + 4], (str(strings.get(r[g0], r[g0])), tuple(r[g0 + 1:g0 + 4]))) for r in rows] if ident else [],
                  [x[0] for x in extra] if "graphId" in kc else [], [c[8] for c in cps],
                  [on.get(c[4]) for c in calls] if "correlationId" in kc and has("CUPTI_ACTIVITY_KIND_RUNTIME") and "correlationId" in columns("CUPTI_ACTIVITY_KIND_RUNTIME") else [],
                  [tuple(x[1:4]) for x in extra],
                  [tuple(x[4:7]) if any(v is not None for v in x[4:7]) else None for x in extra] if cluster else [], attrs, nodes, pids))


def relink_graph_launches(tl:Timeline) -> Timeline:
  """Graph kernels CUPTI left with correlation 0 (12-23 idle-1223/tp1: 391 of 529 replays) get their launching
  cudaGraphLaunch back. Each graph's kernels in start order split into replays where a node id repeats; the replays in
  start order pair one to one with the graph launch calls in call order (on idle-1223/tr4 this pairing gives every one of
  529 recorded correlations). Joined only when the counts are equal and every replay that kept a correlation agrees with
  its pair; otherwise nothing changes (those kernels' submit stream stays unresolved)."""
  if not (tl.kernel_graphs and tl.kernel_graph_nodes and tl.call_correlations) or all(c for g, c in zip(tl.kernel_graphs, tl.kernel_correlations) if g is not None):
    return tl
  runs, seen = [], {}
  for i in sorted((i for i, g in enumerate(tl.kernel_graphs) if g is not None), key=lambda i: tl.kernels[i][0]):
    g, n = tl.kernel_graphs[i], tl.kernel_graph_nodes[i]
    if g not in seen or n in seen[g][1]:
      seen[g] = (len(runs), set())
      runs.append([])
    seen[g][1].add(n)
    runs[seen[g][0]].append(i)
  launches = [tl.call_correlations[j] for j, c in enumerate(tl.calls) if c[2].startswith("cudaGraphLaunch")]
  if len(launches) != len(runs) or any({tl.kernel_correlations[i] for i in r} - {0, None} - {c} for r, c in zip(runs, launches)):
    return tl
  tl.relinked = sum(1 for r in runs if not {tl.kernel_correlations[i] for i in r} - {0, None})
  for r, c in zip(runs, launches):
    for i in r: tl.kernel_correlations[i] = c
  return tl


# --- the data tables ----------------------------------------------------------------------------------------------

def _table(name:str) -> dict[str, Any]:
  """A data table, its owner half merged in where present (core/refused.owner_rows)."""
  from boltbeam.core.refused import owner_rows
  return owner_rows(DATA / name)


def step_axes_row(engine:str | list[str] | None) -> dict[str, Any]:
  """Read step axes along the registry's engine chain, with the first key winning each part."""
  rows = _table("step_axes.json")["engines"]
  out = {}
  for key, _ in registry_engines(_table("kernel_registry.json"), engine):
    out = {**(rows.get(key) or {}), **out}
  return out



class Rule(NamedTuple):
  """A family row: a launch whose name matches `pattern` goes to `family`. A row with `after` matches a launch only when,
  on the same stream, a kernel whose name matches `after` ran since this row last matched there: the name alone does not
  tell the launch's role, the call before it does (one helper launch, then the launch it prepares)."""
  pattern: re.Pattern
  family: str
  after: re.Pattern | None = None


def timing_rows(engine:dict):
  """Reuse the class matcher for a type and stage when its entire pattern belongs to one timing family."""
  patterns = {}
  for row in engine.get("class_rows", []):
    if not row.get("hand_type"): continue
    key = ".".join(filter(None, (row["hand_type"], row.get("stage"))))
    if key in patterns: raise ValueError(f"kernel_registry.json: ambiguous class reference {key}")
    patterns[key] = row["pattern"]
  for r in engine.get("rows") or []:
    refs = r.get("class_refs", [])
    if bad := set(refs) - patterns.keys(): raise ValueError(f"kernel_registry.json: unresolved class references {sorted(bad)}")
    if refs:
      parts = [r["pattern"]] if r.get("pattern") else []
      r = {**r, "pattern": "|".join(parts + [patterns[k] for k in refs])}
    yield r


def families_for(engine:str | list[str] | None, vendor:str | None, table:dict[str, Any] | None = None, decode:bool = False) -> list[Rule]:
  """The family rows for a trace of this engine on this vendor's GPU, in the order they are tried: the engine's (or each
  key's, given a list: a fork, then its root), the engines it lists in `also`, the vendor's, then `any`. Fails closed on
  a row naming a family the table does not list."""
  t = table or _table("kernel_registry.json")
  rows = []
  for _, e in registry_engines(t, engine, depth_first=True):
    rows.extend([*((e.get("decode_rows") or []) if decode else []), *timing_rows(e)])
  rows += ((t.get("vendors") or {}).get(vendor or "") or {}).get("rows") or []
  rows += t.get("any") or []
  bad = [r for r in rows if r["family"] not in t["families"]]
  if bad:
    raise ValueError(f"kernel_registry.json: a row names a family the table does not list: {bad[0]}")
  return [Rule(re.compile(r["pattern"]), r["family"], re.compile(r["after"]) if r.get("after") else None) for r in rows]


def engine_keys(engine:str | list[str] | None) -> list[str]:
  return [k for k in ([engine] if isinstance(engine, str) or engine is None else engine) if k]


def unknown_engines(engine:str | list[str] | None, table:dict[str, Any] | None = None) -> list[str]:
  """The engine keys the family table has no rows for: their kernels fall to the vendor rows or `other`."""
  t = table or _table("kernel_registry.json")
  return [k for k in engine_keys(engine) if k not in (t.get("engines") or {})]


def engine_names(table:dict[str, Any] | None = None) -> list[str]:
  """The engine keys the family table has rows for (directly or through `also`)."""
  return sorted((table or _table("kernel_registry.json")).get("engines") or {})


def family_of(name:str, rules:list[Rule]) -> str:
  """The family of a name on its own: rows that need the call before a launch (`after`) do not apply."""
  return next((r.family for r in rules if r.after is None and r.pattern.search(name)), "other")


def launch_families(kernels:list[tuple[int, int, str, Any]], rules:list[Rule]) -> list[str]:
  """Each launch's family, in the order given: launches are walked per stream in start order, so a row with `after`
  sees the kernels before the launch on its stream."""
  armed: dict[tuple[int, Any], bool] = {}  # (row, stream): its `after` kernel ran since the row last matched there
  ctx = [i for i, r in enumerate(rules) if r.after is not None]
  out = [""] * len(kernels)
  for j in sorted(range(len(kernels)), key=lambda j: (kernels[j][0], kernels[j][1])):
    _, _, name, stream = kernels[j]
    fam = None
    for i, r in enumerate(rules):
      if not r.pattern.search(name):
        continue
      if r.after is None:
        fam = r.family
        break
      if armed.get((i, stream)):
        armed[(i, stream)] = False
        fam = r.family
        break
    for i in ctx:
      if rules[i].after.search(name):
        armed[(i, stream)] = True
    out[j] = fam or "other"
  return out


def causes(table:dict[str, Any] | None = None, decode:bool = False) -> tuple[list[tuple[re.Pattern, str]], str, dict[str, str]]:
  """The cause rows in the order tried (a decode's own rows first), the cause of no call in flight, and the words."""
  t = table or _table("gap_causes.json")
  rows = [*((t.get("decode_rows") or []) if decode else []), *t["rows"]]
  bad = [r for r in rows if r["cause"] not in t["causes"]] + ([] if t["cpu"] in t["causes"] else [t])
  if bad:
    raise ValueError(f"gap_causes.json: a row names a cause the table does not list: {bad[0]}")
  return [(re.compile(r["call"]), r["cause"]) for r in rows], t["cpu"], dict(t["causes"])


# --- intervals ----------------------------------------------------------------------------------------------------

def union(spans) -> list[list[int]]:
  out: list[list[int]] = []
  for a, b in sorted(spans):
    if b <= a:
      continue
    if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
    else: out.append([a, b])
  return out


def meet(u:list[list[int]], v:list[list[int]]) -> int:
  i = j = t = 0
  while i < len(u) and j < len(v):
    t += max(0, min(u[i][1], v[j][1]) - max(u[i][0], v[j][0]))
    if u[i][1] < v[j][1]: i += 1
    else: j += 1
  return t


def length(u:list[list[int]]) -> int:
  return sum(b - a for a, b in u)


def inside(kernels:list[tuple[int, int, str, Any]], span:tuple[int, int] | None) -> list[int]:
  """The indexes of the kernels that overlap [a, b) (all of them without a span), in order: clip keeps these."""
  return [i for i, (s, e, _, _) in enumerate(kernels) if span is None or (e > span[0] and s < span[1])]


def clip(tl:Timeline, span:tuple[int, int] | None) -> Timeline:
  """The timeline cut to [a, b) ns: events outside dropped, events across an edge cut at it."""
  if span is None:
    return tl
  a, b = span
  c = lambda s, e: (max(s, a), min(e, b))  # noqa: E731
  ki = inside(tl.kernels, span)
  xi = [i for i, x in enumerate(tl.copies) if x["end_ns"] > a and x["start_ns"] < b]
  ci = [i for i, (s, e, _) in enumerate(tl.calls) if e > a and s < b]
  pick = lambda xs, idx: [xs[i] for i in idx] if xs else []  # noqa: E731  (the parallel lists follow their rows)
  kernels = [(*c(s, e), n, st) for s, e, n, st in (tl.kernels[i] for i in ki)]
  copies = [{**x, "start_ns": c(x["start_ns"], x["end_ns"])[0], "end_ns": c(x["start_ns"], x["end_ns"])[1]} for x in (tl.copies[i] for i in xi)]
  calls = [(*c(s, e), n) for s, e, n in (tl.calls[i] for i in ci)]
  return Timeline(kernels, copies, calls, tl.monotonic_origin_ns, tl.source, pick(tl.grids, ki), pick(tl.kernel_correlations, ki),
                  pick(tl.copy_correlations, xi), pick(tl.call_threads, ci), pick(tl.call_correlations, ci), pick(tl.idents, ki),
                  pick(tl.kernel_graphs, ki), pick(tl.copy_graphs, xi), pick(tl.call_streams, ci), pick(tl.resources, ki), pick(tl.clusters, ki), pick(tl.kernel_launch_attributes, ki),
                  pick(tl.kernel_graph_nodes, ki), pick(tl.kernel_pids, ki))


def span_from_monotonic(tl:Timeline, start_ns:int, end_ns:int) -> tuple[int, int] | None:
  """A request's span on the host's monotonic clock (the driver's request_spans_ns) as trace ns, when the reader knows
  the trace's origin on that clock (nsys: TARGET_INFO_SESSION_START_TIME.systemClockNs)."""
  if tl.monotonic_origin_ns is None:
    return None
  return start_ns - tl.monotonic_origin_ns, end_ns - tl.monotonic_origin_ns


def turn_windows(tl:Timeline, turns:list[dict[str, Any]]) -> list[dict[str, tuple[int, int]] | None]:
  """Each traced turn's prefill and decode windows in trace ns. A turn is {span_ns (the driver's, on the host's monotonic
  clock), prompt_ms, decode_ms (the engine's own timings)}: its decode ends at the end of the last GPU operation (kernel
  or copy) that starts inside the span and began decode_ms before; its prefill is the prompt_ms before that. The request's
  HTTP and template time before the prefill is in neither. None for a turn the trace cannot place (no clock origin, no
  GPU operation in its span)."""
  ops = sorted([(s, e) for s, e, *_ in tl.kernels] + [(c["start_ns"], c["end_ns"]) for c in tl.copies])
  starts, out = [s for s, _ in ops], []
  for t in turns:
    span = span_from_monotonic(tl, *t["span_ns"])
    i0, i1 = (bisect.bisect_left(starts, x) for x in span) if span else (0, 0)
    if i1 <= i0:
      out.append(None)
      continue
    last = max(e for _, e in ops[i0:i1])
    d0 = last - int(t["decode_ms"] * 1e6)
    out.append({"prefill": (d0 - int(t["prompt_ms"] * 1e6), d0), "decode": (d0, last)})
  return out


# --- the parts ----------------------------------------------------------------------------------------------------

def kernel_families(kernels:list[tuple[int, int, str, Any]], rules:list[Rule],
                    fams:list[str] | None = None, *, intervals=None) -> tuple[dict[str, int], dict[str, int]]:
  """The kernels' union split into families: each instant goes to the family of the kernel that started last among
  those running (exact on one stream; on several streams the overlap goes to the newer kernel). Also each `other`
  kernel name's busy ns, so the names no row took are listed. fams: each launch's family when the caller labelled
  them (a decode's forwards: decode_budget), else launch_families."""
  fams = fams if fams is not None else launch_families(kernels, rules)
  out: dict[str, int] = {}
  other: dict[str, int] = {}
  for (s, e, n, _), f in zip(kernels, fams):
    if f == "other":
      other[n] = other.get(n, 0) + max(0, e - s)
  ks = sorted((s, e, f) for (s, e, _, _), f in zip(kernels, fams) if e > s)
  points = sorted({p for s, e, _ in ks for p in (s, e)})
  heap: list[tuple[int, int, str]] = []  # (-start, end, family): the newest running kernel on top
  i = 0
  for a, b in zip(points, points[1:]):
    while i < len(ks) and ks[i][0] <= a:
      heapq.heappush(heap, (-ks[i][0], ks[i][1], ks[i][2]))
      i += 1
    while heap and heap[0][1] <= a:
      heapq.heappop(heap)
    if heap:
      f = heap[0][2]
      out[f] = out.get(f, 0) + (b - a)
      if intervals is not None: intervals.append((a,b,f))
  return out, other


def copy_rows(copies:list[dict[str, Any]], ku:list[list[int]]) -> list[dict[str, Any]]:
  """Per stream, kind and source memory: rows, bytes, busy ms (their union), GB/s over it, and exposed ms (busy time
  with no kernel running anywhere). Two streams' exposed copies can overlap, so the rows' exposed ms may sum to more
  than the budget's exposed copy."""
  groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
  for c in copies:
    groups.setdefault((str(c.get("stream")), c["kind"], c["memory"]), []).append(c)
  rows = []
  for (stream, kind, memory), cs in groups.items():
    u = union([(c["start_ns"], c["end_ns"]) for c in cs])
    busy, total = length(u), sum(int(c.get("bytes") or 0) for c in cs)
    rows.append({"stream": stream, "kind": kind, "memory": memory, "rows": len(cs), "bytes": total, "busy_ms": busy / 1e6,
                 "gbs": total / busy if busy else None, "exposed_ms": (busy - meet(u, ku)) / 1e6})
  return sorted(rows, key=lambda r: (-r["busy_ms"], r["stream"], r["kind"]))


def idle_gaps(au:list[list[int]]) -> list[tuple[int, int]]:
  return [(au[i][1], au[i + 1][0]) for i in range(len(au) - 1) if au[i + 1][0] > au[i][1]]


def attribute_gaps(gaps:list[tuple[int, int]], calls:list[tuple[int, int, str]], kernels:list[tuple[int, int, str, Any]],
                   cause_rows:list[tuple[re.Pattern, str]], cpu:str, *, idle_spans=None) -> list[dict[str, Any]]:
  """Each gap: its neighbouring kernels (the last to end before it, the first to start after it), the ns of each
  cause (per instant, the first cause row whose call is in flight; none in flight is cpu) and of each call name."""
  rank = {c: i for i, c in enumerate(dict.fromkeys(c for _, c in cause_rows))}
  cause_of: dict[str, str] = {}
  cause = lambda n: cause_of.setdefault(n, next((c for p, c in cause_rows if p.search(n)), None) or cpu)  # noqa: E731
  inflight: list[list[tuple[int, int, str]]] = [[] for _ in gaps]
  ends = [b for _, b in gaps]
  for s, e, n in calls:
    j = bisect.bisect_right(ends, s)
    while j < len(gaps) and gaps[j][0] < e:
      a, b = gaps[j]
      if min(e, b) > max(s, a):
        inflight[j].append((max(s, a), min(e, b), n))
      j += 1
  by_end = sorted((e, n) for _, e, n, _ in kernels)
  by_start = sorted((s, n) for s, _, n, _ in kernels)
  end_keys, start_keys = [e for e, _ in by_end], [s for s, _ in by_start]
  out = []
  for (a, b), cs in zip(gaps, inflight):
    pts = sorted({a, b, *(p for s, e, _ in cs for p in (s, e))})
    split: dict[str, int] = {}
    for x, y in zip(pts, pts[1:]):
      live = [cause(n) for s, e, n in cs if s <= x and e >= y]
      c = min(live, key=lambda k: rank.get(k, len(rank))) if live else cpu
      split[c] = split.get(c, 0) + (y - x)
      if idle_spans is not None: idle_spans.append((x,y,(c,None)))
    names: dict[str, int] = {}
    for s, e, n in cs:
      names[n] = names.get(n, 0) + (e - s)
    i, k = bisect.bisect_right(end_keys, a) - 1, bisect.bisect_left(start_keys, b)
    out.append({"start_ns": a, "end_ns": b, "causes": split, "calls": names,
                "before": by_end[i][1] if i >= 0 else None, "after": by_start[k][1] if k < len(by_start) else None})
  return out


def pass_roles(ks:list[tuple], main:list[bool], heads:set[int], ups:list[int], begins:list[bool] | None = None,
               apart:list[bool] | None = None) -> tuple[list[str], list[int]]:
  """Each launch's pass (a host round trip: the launches between two idle gaps in which an input copy starts; ups: their
  start ns; a copy that starts while a kernel runs, or an upload inside a forward, does not or does cut one) and its role,
  from the trace alone: "verify" when it holds a launch of a model forward (main, kernel_ledger.cut), else "draft" when it
  holds an output layer (heads) or starts at a draft pass's first launch (begins, draft_begins), else "catch-up" (a
  draft-head pass that picks no token). apart (backend_split): launches on another backend than the target's; a pass
  never spans two backends, and a pass on another backend is never a verify, whatever the cut says (a draft head with
  its own output layer cuts like a forward)."""
  num = pass_numbers(ks, ups, begins, apart)
  off = lambda j: bool(apart and apart[j])  # noqa: E731
  v = {num[j] for j in range(len(ks)) if main[j] and not off(j)}
  d = {num[j] for j in heads} | {num[j] for j in range(len(ks)) if begins and begins[j]}
  return ["verify" if p in v else "draft" if p in d else "catch-up" for p in num], num


def pass_numbers(ks:list[tuple], ups:list[int], begins:list[bool] | None = None, apart:list[bool] | None = None) -> list[int]:
  """Each launch's host round trip (pass): a new one at every idle gap in which an input copy starts (ups: start ns), at
  every launch begins marks (draft_begins: an engine whose draft pass runs on the device with no round trip), and where
  the backend changes (apart: backend_split)."""
  num, n, end, prev = [0] * len(ks), 0, None, None
  for j in sorted(range(len(ks)), key=lambda j: ks[j][:2]):
    if end is not None and ((ks[j][0] > end and bisect.bisect_left(ups, ks[j][0]) > bisect.bisect_left(ups, end)) or (begins and begins[j])
                            or (apart and apart[j] != prev)):
      n += 1
    num[j], end, prev = n, ks[j][1] if end is None else max(end, ks[j][1]), apart[j] if apart else None
  return num


def draft_begins(names:list[str], engine:str | list[str] | None) -> list[bool] | None:
  """Per launch, whether it is a draft pass's first (the engine's decode row draft_pass_start: a pattern for the kernel
  every draft pass opens with, when the pass has no output layer a shapes row names and no input copy before it); None
  for an engine whose row states none."""
  pat = ((decode_row(engine) or {}).get("draft_pass_start") or {}).get("pattern")
  return [bool(re.search(pat, n)) for n in names] if pat else None


def submit_streams(tl:Timeline) -> dict[str, Any]:
  """Each kernel's and copy's submit stream: the stream the host put the work on, which names the backend (an engine
  context's queue) that ran it. Eager work: its own stream. A graph's kernels and copies run on the graph's own streams
  (the trace's streamId is then the graph's, one per launch or replay), so their submit stream is the launching call's:
  the stream of the next call on the same thread that puts eager work on a stream (a copy, a launch, a stream sync, an
  event record: a backend reads or fences its graph's results on its own queue), else of the previous such call; None
  when neither exists. Returns {kernels, copies, by: {eager, graph_next, graph_previous, unresolved}, disagree: graph
  launches whose previous and next stream calls name different streams (the next one is taken)}; {"refused": why} when
  the reader gave no graph or call-stream facts (an older export: the trace's streams are all there is)."""
  if not tl.kernel_graphs or not tl.call_streams or not tl.kernel_correlations or not tl.call_correlations:
    return {"refused": "the export has no graph ids or call streams (CUPTI graphId, the sync and event rows): only the trace's own streams"}
  at = {c: i for i, c in enumerate(tl.call_correlations) if c is not None}
  by_thread: dict[Any, list[int]] = {}
  for i, t in enumerate(tl.call_threads):
    by_thread.setdefault(t, []).append(i)
  nxt_of, prv_of = {}, {}   # per call: the next / previous stream a call on its thread names (one pass each way)
  for xs in by_thread.values():
    cur = None
    for i in reversed(xs):
      nxt_of[i], cur = cur, tl.call_streams[i] if tl.call_streams[i] is not None else cur
    cur = None
    for i in xs:
      prv_of[i], cur = cur, tl.call_streams[i] if tl.call_streams[i] is not None else cur
  memo: dict[int, tuple[Any, str]] = {}
  by = dict.fromkeys(("eager", "graph_next", "graph_previous", "unresolved"), 0)
  disagree = 0

  def launch(corr:Any) -> tuple[Any, str]:
    nonlocal disagree
    if (i := at.get(corr)) is None:
      return None, "unresolved"
    if i not in memo:
      nxt, prv = nxt_of[i], prv_of[i]
      disagree += nxt is not None and prv is not None and nxt != prv
      memo[i] = (nxt, "graph_next") if nxt is not None else (prv, "graph_previous") if prv is not None else (None, "unresolved")
    return memo[i]

  def one(stream:Any, graph:Any, corr:Any) -> Any:
    if graph is None:
      by["eager"] += 1
      return stream
    s, how = launch(corr)
    by[how] += 1
    return s

  ks = [one(k[3], g, c) for k, g, c in zip(tl.kernels, tl.kernel_graphs, tl.kernel_correlations)]
  cg = tl.copy_graphs or [None] * len(tl.copies)
  cc = tl.copy_correlations or [None] * len(tl.copies)
  graphed = {c for c, g in zip(tl.kernel_correlations, tl.kernel_graphs) if g is not None}   # a graph's copy may carry no node id
  cs = [one(x.get("stream"), g if g is not None or c not in graphed else c, c) for x, g, c in zip(tl.copies, cg, cc)]
  return {"kernels": ks, "copies": cs, "by": by, "disagree": disagree}


def backend_split(tl:Timeline, sub:list[Any], wins:list[tuple[int, int]], heads:set[int] | None = None) -> dict[str, Any]:
  """The target's backend: the resolved submit stream with the most kernel busy time in the windows (a draft model is the
  smaller by design: it must cost less than the verify it saves). The draft's: the busiest other stream that launches an
  output layer in the windows (heads: kernel indexes, output_layers); none without heads, or when no other stream
  computes one (no draft model: a side or prefetch stream is no draft). apart[j]: kernel j ran on the draft's backend;
  any other stream and an unresolved launch keep their place in time (T13 S: a read-ahead stream split each verify
  into tiny passes when every other stream counted as the draft's). Each stream's busy ms, unresolved apart."""
  st = sorted(wins)
  starts = [a for a, _ in st]
  busy: dict[Any, float] = {}
  holds: set[Any] = set()
  for j, ((s, e, *_), q) in enumerate(zip(tl.kernels, sub)):
    if (i := bisect.bisect_right(starts, s) - 1) >= 0 and s < st[i][1]:
      busy[q] = busy.get(q, 0.0) + (e - s) / 1e6
      if heads and j in heads:
        holds.add(q)
  known = [q for q in busy if q is not None]
  target = max(known, key=lambda q: busy[q]) if known else None
  rest = [q for q in known if q != target and q in holds]
  draft = max(rest, key=lambda q: busy[q]) if rest else None
  return {"target": target, "draft": draft, "unresolved_ms": busy.get(None, 0.0),
          "busy_ms": {str(q): v for q, v in sorted(((q, v) for q, v in busy.items() if q is not None), key=lambda x: -x[1])},
          "apart": [draft is not None and q == draft for q in sub]}


def transitions(tl:Timeline, wins:list[tuple[int, int]], roles:list[str], passes:list[int], steps:int, waits:re.Pattern) -> dict[str, Any]:
  """GPU idle (no kernel, no copy) per decode step in the decode windows, keyed by the passes around each gap (pass_roles,
  aligned with tl.kernels): "draft -> verify", or "inside verify" within one pass (gaps between a forward's launches; a
  graph re-capture sits in the round trip before the pass, where its inputs are copied). Per key: round trips a step
  (launch pairs, however many pieces copies cut the idle into) and blocked_ms, the kernel time while the host sat in a
  wait call (waits: gap_causes host_waits; overlapping waits merged) that ended in the gap: what a host that ran ahead
  could overlap. host_blocked_ms: every wait's kernel time a step. Engine-neutral: roles and the wait row are inputs."""
  order = sorted(range(len(tl.kernels)), key=lambda j: tl.kernels[j][:2])
  by_end = sorted(range(len(tl.kernels)), key=lambda j: tl.kernels[j][1])
  kst, ken = [tl.kernels[j][0] for j in order], [tl.kernels[j][1] for j in by_end]
  ops = sorted([(s, e) for s, e, *_ in tl.kernels] + [(c["start_ns"], c["end_ns"]) for c in tl.copies])
  ost = [o[0] for o in ops]
  hold = [tuple(x) for x in union((s, e) for s, e, n in tl.calls if waits.search(n))]
  ends = sorted((e, s) for s, e in hold)
  rows: dict[str, dict[str, Any]] = {}
  blocked = 0.0
  for a, b in wins:
    au = [x for x in union(ops[bisect.bisect_left(ost, a):bisect.bisect_left(ost, b)]) if x[1] > a and x[0] < b]
    ku = union((tl.kernels[j][0], tl.kernels[j][1]) for j in order[bisect.bisect_left(kst, a):bisect.bisect_left(kst, b)])
    kus = [x[0] for x in ku]
    busy = lambda s, e: meet([[s, e]], ku[max(0, bisect.bisect_right(kus, s) - 1):bisect.bisect_left(kus, e)])  # noqa: E731
    for g0, g1 in idle_gaps(au):
      i, k = bisect.bisect_right(ken, g0) - 1, bisect.bisect_left(kst, g1)
      if i < 0 or k >= len(order):
        continue
      p, q = by_end[i], order[k]
      r = rows.setdefault(f"inside {roles[p]}" if passes[p] == passes[q] else f"{roles[p]} -> {roles[q]}", {"ms": 0.0, "edges": set(), "blocked_ms": 0.0})
      r["ms"] += (g1 - g0) / 1e6
      r["blocked_ms"] += sum(busy(s, g0) for e, s in ends[bisect.bisect_left(ends, (g0,)):bisect.bisect_right(ends, (g1, g1))]) / 1e6
      r["edges"].add((p, q))
    blocked += sum(busy(s, min(e, b)) for s, e in hold[bisect.bisect_left(hold, (a,)):bisect.bisect_left(hold, (b,))]) / 1e6
  return {"steps": steps, "host_blocked_ms": blocked / steps, "rows": [{"transition": k, "ms": v["ms"] / steps, "gaps": len(v["edges"]) / steps,
                                                                         "blocked_ms": v["blocked_ms"] / steps} for k, v in sorted(rows.items(), key=lambda x: -x[1]["ms"])]}


def budget(tl:Timeline, *, wall_ms:float | None = None, engine:str | list[str] | None = None, vendor:str | None = None,
           span:tuple[int, int] | None = None, gap_ms:float = GAP_MS, tolerance_ms:float | None = None,
           families_table:dict[str, Any] | None = None, causes_table:dict[str, Any] | None = None,
           what:str | None = None, labels:list[str] | None = None, span_is_window:bool = False,
           decode:bool = False, idle_spans=None) -> dict[str, Any]:
  """The time budget of one request (boltbeam.time_budget.v1, schemas/time_budget.schema.json). span: the request's
  [start, end) in trace ns (None: the whole trace). wall_ms: the client's wall time for it (None: host time outside the
  window is not known and the sum is checked over the window alone). decode: the tables' decode rows are read first
  (decode_budget; the prefill record reads the rows it always read). labels: each kernel's family, aligned with tl.kernels (decode_budget's forwards). span_is_window: the window is the
  span itself, so the time before the first operation and after the last is GPU idle, attributed like any gap (a
  decode step inside a request: its edges are the host between two steps, not outside the request)."""
  if labels is not None:
    labels = [labels[i] for i in inside(tl.kernels, span)]
  tl = clip(tl, span)
  kspans = [(s, e) for s, e, _, _ in tl.kernels]
  cspans = [(c["start_ns"], c["end_ns"]) for c in tl.copies]
  everything = [x for x in kspans + cspans if x[1] > x[0]]
  base = {"schema": SCHEMA, "kind": "time_budget", "what": what, "engine": engine, "vendor": vendor, "source": tl.source,
          "span_ns": list(span) if span else None, "wall_ms": wall_ms}
  if not everything:
    return {**base, "refused": "the trace holds no GPU operation in this span"}
  t0, t1 = (span if span_is_window and span else (min(a for a, _ in everything), max(b for _, b in everything)))
  window = t1 - t0
  ku, cu = union(kspans), union(cspans)
  au = union(everything)
  exposed = length(cu) - meet(cu, ku)
  gaps = ([(t0, au[0][0])] if au[0][0] > t0 else []) + idle_gaps(au) + ([(au[-1][1], t1)] if t1 > au[-1][1] else [])
  idle = sum(b - a for a, b in gaps)
  fams, other = kernel_families(tl.kernels, families_for(engine, vendor, families_table, decode), labels)
  rows, cpu, cause_words = causes(causes_table, decode)
  big = [g for g in gaps if g[1] - g[0] >= gap_ms * 1e6]
  attributed = attribute_gaps(big, tl.calls, tl.kernels, rows, cpu, idle_spans=idle_spans)
  by_cause: dict[str, dict[str, Any]] = {}
  for g in attributed:
    for c, ns in g["causes"].items():
      row = by_cause.setdefault(c, {"cause": c, "words": cause_words.get(c, c), "ms": 0.0, "gaps": 0, "calls": {}})
      row["ms"] += ns / 1e6
      row["gaps"] += 1
    for n, ns in g["calls"].items():
      if r := by_cause.get(next((c for p, c in rows if p.search(n)), cpu)):
        r["calls"][n] = r["calls"].get(n, 0.0) + ns / 1e6
  for r in by_cause.values():
    r["calls"] = dict(sorted(((n, v) for n, v in r["calls"].items() if v > 0), key=lambda x: -x[1])[:CALLS_PER_CAUSE])
  kernels_ms, exposed_ms, idle_ms, window_ms = length(ku) / 1e6, exposed / 1e6, idle / 1e6, window / 1e6
  total = wall_ms if wall_ms is not None else window_ms
  tol = tolerance_ms if tolerance_ms is not None else max(TOLERANCE_MIN_MS, TOLERANCE_PCT / 100.0 * total)
  # a residual (see "host_how"); unknown (None), never 0, when the trace's GPU work is longer than the wall
  host_ms = None if wall_ms is None or window_ms > wall_ms + tol else max(0.0, wall_ms - window_ms)
  parts = kernels_ms + exposed_ms + idle_ms + (host_ms or 0.0)
  unattributed = total - parts
  ms = lambda ns: ns / 1e6  # noqa: E731
  return {**base,
          "window_ms": window_ms, "kernels_ms": kernels_ms, "exposed_copy_ms": exposed_ms, "idle_ms": idle_ms,
          "host_outside_ms": host_ms, "parts_ms": parts, "unattributed_ms": unattributed, "tolerance_ms": tol,
          "sums": abs(unattributed) <= tol,
          "host_how": None if wall_ms is None else "wall_less_window",  # with it the parts meet the wall by construction
          "window_fits_wall": None if wall_ms is None else window_ms <= wall_ms + tol,  # the check that is not an identity
          "engine_rows_missing": unknown_engines(engine, families_table),
          "trace_longer_than_wall_ms": (window_ms - wall_ms) if wall_ms is not None and window_ms > wall_ms else None,
          "duty": length(ku) / window if window else None,
          "families": [{"family": f, "ms": ms(v)} for f, v in sorted(fams.items(), key=lambda x: -x[1])],
          "other_kernels": [{"name": n, "busy_ms": ms(v)} for n, v in sorted(other.items(), key=lambda x: -x[1])[:OTHER_NAMES]],
          "copies": copy_rows(tl.copies, ku),
          "gaps": {"threshold_ms": gap_ms, "count": len(big), "ms": sum(ms(b - a) for a, b in big),
                   "small_count": len(gaps) - len(big), "small_ms": idle_ms - sum(ms(b - a) for a, b in big),
                   "by_cause": sorted(by_cause.values(), key=lambda r: -r["ms"]),
                   "largest": [{"at_ms": ms(g["start_ns"] - t0), "ms": ms(g["end_ns"] - g["start_ns"]), "before": g["before"],
                                "after": g["after"], "causes": {c: ms(v) for c, v in sorted(g["causes"].items(), key=lambda x: -x[1])},
                                "calls": {n: ms(v) for n, v in sorted(g["calls"].items(), key=lambda x: -x[1])[:CALLS_PER_GAP]}}
                               for g in sorted(attributed, key=lambda g: g["start_ns"] - g["end_ns"])[:LIST_GAPS]]}}


def from_nsys(db:str | pathlib.Path, **kw) -> dict[str, Any]:
  return budget(timeline_from_nsys(db), **kw)


def request_budget(db:str | pathlib.Path, driver:dict[str, Any], index:int, **kw) -> dict[str, Any] | None:
  """The budget of one timed request of a prefill driver's capture: its span from the driver's request_spans_ns (the
  host's monotonic clock) cut out of the trace, its wall from wall_samples_ms. None when the driver or the trace lacks
  what places the request (no spans, no clock origin)."""
  spans, walls = driver.get("request_spans_ns") or [], driver.get("wall_samples_ms") or []
  if not (0 <= index < len(spans) and index < len(walls)):
    return None
  tl = timeline_from_nsys(db)
  span = span_from_monotonic(tl, *spans[index])
  if span is None:
    return None
  return budget(tl, wall_ms=float(walls[index]), span=span, **kw)


# --- a decode request: its forwards, and a step per token the target model verifies ------------------------------

def forward_rule(table:dict[str, Any] | None = None) -> dict[str, Any]:
  """How a trace is cut into forwards (kernel_registry.json `forward`): the copy kind that reads a forward's result back
  (the host needs it to pick the next token), the copy kind a step's input arrives by, the families that run once per
  layer, the tail rows (the last launch of a family in a forward becomes another: the output layer), and the family a
  draft forward's kernels go to. Fails closed on a family the table does not list."""
  t = table or _table("kernel_registry.json")
  f = t["forward"]
  named = [*f["layer_families"], f["draft"], *(x for r in f["tail"] for x in (r["family"], r["becomes"]))]
  if bad := [x for x in named if x not in t["families"]]:
    raise ValueError(f"kernel_registry.json: forward names a family the table does not list: {bad[0]}")
  return f


def registry_engines(table:dict, engine:str | list[str] | None, *, depth_first=False):
  """Visit each engine once. Timing rules follow each fork immediately, decode uses caller priority first."""
  engines, todo, seen = table.get("engines") or {}, engine_keys(engine), set()
  while todo:
    key = todo.pop(0)
    if key in seen or key not in engines: continue
    seen.add(key)
    yield key, engines[key]
    children = engines[key].get("also") or []
    if depth_first: todo[:0] = children
    else: todo.extend(children)


def decode_row(engine:str | list[str] | None, table:dict[str, Any] | None = None) -> dict[str, Any] | None:
  """The engine's decode row (kernel_registry.json engines.<key>.decode, the first along the chain a fork's rows are read
  in): how many tokens its prompt forward gives, how many forwards a prompt takes, and how many draft forwards it runs
  per drafted token and per forward of the model (null: its draft passes run inside a step with no result read between)."""
  return next((e["decode"] for _, e in registry_engines(table or _table("kernel_registry.json"), engine) if "decode" in e), None)


def decode_steps(tokens:int, accepted:int, row:dict[str, Any] | None) -> int:
  """The step rule, stated once: a decode's verify steps are its tokens less the ones its prompt pass made (the engine's
  decode row, tokens_from_prompt) less the accepted drafts. With accepted 0: the tokens made inside the decode window."""
  return tokens - (row or {}).get("tokens_from_prompt", 0) - accepted


def shape_rows(engine:str | list[str] | None, target_id:str | None, extra:list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
  """The engine's `shapes` rows (kernel_registry.json) along its `also` chain, each with the chip's by_target facts merged
  in, after `extra` rows (an installed kernel manifest's, kernel_ledger.manifest_rows): what a matmul launch computes."""
  out = [{**r, "re": re.compile(r["pattern"])} for r in extra or []]
  for _, e in registry_engines(_table("kernel_registry.json"), engine):
    out += [{**r, **(r.get("by_target") or {}).get(target_id or "", {}), "re": re.compile(r["pattern"])} for r in e.get("shapes") or []]
  return out


def shape_of(name:str, rows:list[dict[str, Any]]) -> dict[str, Any] | None:
  return next((r for r in rows if r["re"].search(name)), None)


def shape_index(names, rows):
  """One ordered match per distinct symbol in this capture, scoped to the given manifest."""
  return {name:shape_of(name, rows) or {} for name in dict.fromkeys(names)}


def per_columns(rpb:Any, cols:int) -> list[int]:
  """A shapes row's rows per block at this column count (a list, or keyed "1" and "more")."""
  return rpb if isinstance(rpb, list) else rpb.get("1" if cols == 1 else "more", [])


def out_rows(row:dict[str, Any], grid:Any, cols:int) -> set[int]:
  """The output rows a launch of this shapes row computes: its own `n` (a kernel built for one shape) or the grid's row
  axis (gridX, or the row's `grid_axis`) x rows per block; a row whose grid is ceil(N / rows per block) (`rows_ceil`: the
  last block partly idle) computes any N that rounds up to it. A row whose rows per block are a chip's fact (by_target)
  and has none for this chip is a ValueError with the row to add: its launches cannot be joined to the model's matrices
  on this chip, and a guess would join them to the wrong ones."""
  if not row.get("n") and "rows_per_block" not in row:
    raise ValueError(f"data/kernel_registry.json has no rows per block for {row['re'].pattern} on this chip (its by_target rows: "
                     f"{', '.join(sorted(row.get('by_target') or {})) or 'none'}): add this chip's, from the engine's own table")
  x = grid[row.get("grid_axis", 0)] if isinstance(grid, (tuple, list)) else grid
  return set(row["n"]) if row.get("n") else {n for b in per_columns(row["rows_per_block"], cols) for n in range(x * b - (b - 1 if row.get("rows_ceil") else 0), x * b + 1)}


def output_layers(names_grids:list[tuple[str, Any]], rows:list[dict[str, Any]], vocab:int) -> list[int]:
  """The indexes of the launches that compute the output layer: a matmul (its shapes row) whose output rows, at one column
  or more, are the vocabulary's (vocab's `rows` when it has them: kernel_ledger.Vocab, the unpadded count too). Every
  forward of the model and of a draft head ends with one."""
  want = getattr(vocab, "rows", None) or {vocab}
  def is_head(r:dict[str, Any], grid:Any) -> bool:
    if r["op"] == "output_terminal": return True
    if bound := r.get("head_binding"):
      return getattr(vocab,"head_key",None)==tuple(bound["weight"]) and list(grid)==bound["grid"]
    return r["op"]=="matmul" and bool(want & {x for c in (1,2) for x in out_rows(r,grid,c)})
  index = shape_index((n for n,g in names_grids if g), rows)
  return [i for i,(n,g) in enumerate(names_grids) if g and (r:=index[n]) and is_head(r,g)]


def forwards(tl:Timeline, fams:list[str], rule:dict[str, Any], heads:list[int] | None = None,
             row_bytes:int | None = None) -> list[dict[str, Any]]:
  """The trace's forwards in order: the kernels between two reads of a result (copies of rule["result_read"]; no other
  copy cuts one), or, with heads (output_layers: the header's vocabulary known), between two output-layer launches, so
  a read inside a forward (an expert cache's lookup) does not split it; a run of kernels with no per-layer launch (a
  sampler) joins the forward before it, or the one after it when it comes first; with heads, so do the launches after the
  last output layer (a catch-up pass the window ends with). Each: its kernel indexes, start, end
  (the last result read before the next forward, else its last kernel) and its per-layer launches. row_bytes: the
  model's output row (its vocabulary in f32); when some reads are whole rows (an engine that reads the logits back), only
  those are results: the others are a layer's activations handed to the host and back (layers the CPU computes)."""
  back = [c for c in tl.copies if c["kind"] == rule["result_read"]]
  rows = [c for c in back if row_bytes and c["bytes"] and c["bytes"] % row_bytes == 0]
  reads = sorted(c["end_ns"] for c in rows or back)
  cuts = sorted(tl.kernels[j][1] for j in heads) if heads else reads
  layer = set(rule["layer_families"])
  groups: dict[int, list[int]] = {}
  for j in sorted(range(len(tl.kernels)), key=lambda j: tl.kernels[j][:2]):
    groups.setdefault(bisect.bisect_right(cuts, tl.kernels[j][0]), []).append(j)
  tail = heads and len(cuts) in groups and len(groups) > 1
  if tail:  # launches after the last output layer (a last catch-up) end no forward
    groups[max(g for g in groups if g < len(cuts))] += groups.pop(len(cuts))
  segs: list[dict[str, Any]] = []
  for _, ks in sorted(groups.items()):
    n = sum(fams[j] in layer for j in ks)
    if segs and not n:
      segs[-1]["kernels"] += ks
    elif segs and not segs[-1]["layers"]:  # the first run had no per-layer launch: it joins this forward
      segs[-1].update(kernels=segs[-1]["kernels"] + ks, layers=n)
    else:
      segs.append({"kernels": ks, "layers": n})
  if tail and segs:
    segs[-1]["tail"] = True  # it holds a pass after its output layer: classify counts it as a catch-up
  for i, s in enumerate(segs):
    s["start"] = min(tl.kernels[j][0] for j in s["kernels"])
    last = max(tl.kernels[j][1] for j in s["kernels"])
    nxt = segs[i + 1]["kernels"] if i + 1 < len(segs) else None
    limit = min(tl.kernels[j][0] for j in nxt) if nxt else None
    s["end"] = max([last, *(r for r in reads if r >= last and (limit is None or r <= limit))])
  return segs


def classify(segs:list[dict[str, Any]], mains:int, catchups:int = 0, drafted:tuple[int, int] = (0, 0), at_heads:bool = False, wide:bool = False) -> bool:
  """Mark each forward main (the whole model) or draft from the engine's counts: `mains` forwards of the model,
  `catchups` catch-up passes of the draft head (one per model forward, when the engine runs them) and between drafted[0]
  and drafted[1] draft passes (the drafted tokens, and at most the passes the engine runs without counting them). The
  split is the per-layer launch count at and above which exactly `mains` forwards fall; below it each forward is draft
  passes and at most one catch-up, by their launch counts (shapes read from the trace, never written: a draft pass's x
  launches, a catch-up's y; a build that runs a catch-up and a draft pass with no result read between them shows one
  forward of y + x, counted as both; when catch-up and draft are one shape they are counted together). Each draft
  forward gets "passes" (the head passes it holds) and "catchups". No catch-up and no draft: every forward is the
  model's. False when no split and shapes give the counts: the cut is refused, never guessed. wide (asked only when no
  cut fits without it): a forward of a catch-up and a draft pass run with no read between, the pass its shape less a
  catch-up's; the prompt's own catch-up run in the first draft forward, after the mark (one catch-up more than counted)."""
  lo, hi = drafted
  if not (catchups or hi):
    for x in segs:
      x["kind"] = "main"
    return len(segs) == mains
  freq: dict[int, int] = {}
  for x in segs:
    freq[x["layers"]] = freq.get(x["layers"], 0) + 1
  for c, late in [(c, late) for late in ((0, 1) if wide else (0,)) for c in sorted(freq)]:
    low = [x for x in segs if x["layers"] < c]
    if not low or len(segs) - len(low) != mains:
      continue
    shapes = sorted({x["layers"] for x in low}, key=lambda n: -freq[n])
    tails = sum(1 for x in segs if x.get("tail") and x["layers"] >= c)  # a catch-up after a main forward's output layer
    both = [(n - u, u) for u in shapes for n in shapes if n - u > 0 and n - u not in shapes] if wide and catchups and not at_heads else []
    for d, u in [(d, u) for d in shapes for u in (list(dict.fromkeys([*shapes, *((n - d for n in shapes if n > d) if at_heads else ())])) if catchups else [None])] + both:
      # a catch-up's shape is a forward's own, or a forward's less one draft pass (cut at output layers they share one); cut at
      # result reads, a catch-up run with its draft pass and no read between is one forward of both: the pass a forward's
      # shape less a catch-up's, tried after every pair of shapes seen
      got = _passes(low, d, u)
      if got is None:
        continue
      a, b = sum(g[0] for g in got) + tails, sum(g[1] for g in got)
      if (catchups + lo <= a + b <= catchups + hi) if u in (None, d) else (a == catchups + late and lo <= b <= hi and (not late or (low[0] is segs[0] and got[0][0]))):
        for x in segs:
          x["kind"], x["passes"], x["catchups"] = ("main", 0, 0)
        for x, (ca, dr) in zip(low, got):
          x["kind"], x["passes"], x["catchups"] = "draft", ca + dr, ca
        return True
  return False


def _passes(low:list[dict[str, Any]], d:int, u:int | None) -> list[tuple[int, int]] | None:
  """Each draft forward as (catch-ups, draft passes): its launches as b x d + a x u with a 0 or 1, the one way they
  divide (u None or equal to d: whole passes of d, not told apart). None when a forward divides no way or two ways."""
  out = []
  for x in low:
    n = x["layers"]
    if u is None or u == d:
      if n % d:
        return None
      out.append((0, n // d))
      continue
    ways = [(a, (n - a * u) // d) for a in (0, 1) if n - a * u >= 0 and (n - a * u) % d == 0 and (a or n)]
    if len(ways) != 1:
      return None
    out.append(ways[0])
  return out


def forward_labels(tl:Timeline, fams:list[str], segs:list[dict[str, Any]], rule:dict[str, Any]) -> list[str]:
  """Each launch's family with the forwards applied: a draft forward's kernels go to the draft family; in a main forward
  the last launch of a tail row's family becomes that row's (the output layer: the last matmul before the result read)."""
  out = list(fams)
  for s in segs:
    if s["kind"] == "draft":
      for j in s["kernels"]:
        out[j] = rule["draft"]
      continue
    for r in rule["tail"]:
      if hit := [j for j in s["kernels"] if fams[j] == r["family"]]:
        out[max(hit, key=lambda j: tl.kernels[j][0])] = r["becomes"]
  return out


def input_copies(tl:Timeline, kind:str, a:int, b:int, ku:list[list[int]], rows:dict[str, int]) -> dict[str, dict[str, Any]]:
  """A step's input copies (kind: the forward rule's input_copy) by what they carry: a copy whose bytes are a whole
  number of one input's rows (rows: {input: bytes a token's row takes on the way in}, from the model file and the
  engine's row: its host tables and any other per-token upload of known size) is that input's; one that is a whole
  number of two inputs' rows is "ambiguous" (never named as either); any other is "unidentified" (token ids, positions
  and the like). Per group: count, bytes, busy and exposed ms, and for a named input the GPU idle right before each copy
  (0 when other work runs as it starts): the host gathering what it sends; none for an ambiguous or unidentified copy."""
  groups: dict[str, list[dict[str, Any]]] = {}
  for c in (c for c in tl.copies if c["kind"] == kind and a <= c["start_ns"] < b):
    n = int(c.get("bytes") or 0)
    hits = [name for name, per in rows.items() if per and n and n % per == 0]
    groups.setdefault(hits[0] if len(hits) == 1 else "ambiguous" if hits else "unidentified", []).append(c)
  au = union([(s0, e0) for s0, e0, _, _ in tl.kernels] + [(c["start_ns"], c["end_ns"]) for c in tl.copies])
  starts = [x for x, _ in au]

  def idle_before(c:dict[str, Any]) -> int:  # 0 when other work runs as it starts; else back to the last op's end (or a)
    i = bisect.bisect_right(starts, c["start_ns"]) - 1
    if au[i][0] < c["start_ns"]:
      return 0
    return c["start_ns"] - max(a, au[i - 1][1] if i > 0 else a)
  out = {}
  for name, cs in groups.items():
    u = union((c["start_ns"], c["end_ns"]) for c in cs)
    before = None if name in ("ambiguous", "unidentified") else sum(idle_before(c) for c in cs) / 1e6
    out[name] = {"copies": len(cs), "bytes": sum(int(c.get("bytes") or 0) for c in cs), "busy_ms": length(u) / 1e6,
                 "exposed_ms": (length(u) - meet(u, ku)) / 1e6, "host_before_ms": before}
  return out


def decode_budget(tl:Timeline, *, tokens:int, accepted:int = 0, drafted:int = 0, k:int = 0, first_token:int | None = None,
                  span:tuple[int, int] | None = None, wall_ms:float | None = None, engine:str | list[str] | None = None,
                  vendor:str | None = None, read:dict[str, Any] | None = None, overhead:dict[str, Any] | None = None,
                  input_rows:dict[str, int] | None = None, streaming:dict[str, Any] | None = None, prompt_from_counts:bool = False,
                  families_table:dict[str, Any] | None = None, output_row_bytes:int | None = None,
                  causes_table:dict[str, Any] | None = None, what:str | None = None, vocab:int | None = None,
                  target_id:str | None = None, engine_row:dict[str, Any] | None = None) -> dict[str, Any]:
  """The time budget of one decode request (budget, over the whole request) and its `decode` part. The request is cut
  into forwards (forwards). The prompt's are every forward whose result was read before the first generated token
  reached the client (first_token, trace ns: the driver's mark), however many the server ran (batches, checkpoints,
  a draft head's catch-up). The rest are told the model's or the draft head's by the engine's own counts (classify,
  decode_row): tokens, accepted and drafted are the driver's generated tokens and the engine's spec-decode counters, k
  the draft count asked; the model ran tokens - tokens_from_prompt - accepted steps, the head the draft forwards its
  row says (none when nothing could be drafted, k 0). A cut that does not give those counts is refused: no shares. Each
  step runs from the previous main forward's result read to this one's and is budgeted on its own, its edges idle
  attributed by the call in flight; every gap is attributed (no threshold). read: {"gbs", "source", "verify_bytes",
  "draft_bytes", "how", "residency"} for what bounds a step, or {"refused": key}. input_rows: input_copies' inputs.
  overhead: the capture's measured overhead. streaming: whether the request was streamed and its unstreamed control.
  prompt_from_counts: with no first-token mark, the prompt's forwards are the fewest leading forwards after which the
  rest give the engine's counts (said in the record: the count check is then weaker, it chose the prompt).
  vocab: the header's vocabulary (its output layer's rows): forwards are then cut at output-layer launches (the engine's
  shapes rows, the chip's facts by target_id), not at result reads, so reads inside a forward do not split it.
  output_row_bytes: the model's output row, for forwards (layers on the CPU hand activations back between results).
  engine_row: the decode row for this request's draft head (a block head's: workflow/kernel_ledger.draft_row, one pass a
  block of `block` tokens), in place of the engine's own."""
  tl = clip(tl, span)
  t = families_table or _table("kernel_registry.json")
  rule, row = forward_rule(t), engine_row or decode_row(engine, t)
  fams = launch_families(tl.kernels, families_for(engine, vendor, t, True))
  heads = output_layers(list(zip((k[2] for k in tl.kernels), tl.grids)), shape_rows(engine, target_id), vocab) if vocab and tl.grids else None
  segs = forwards(tl, fams, rule, heads, output_row_bytes)
  kw = dict(engine=engine, vendor=vendor, families_table=t, causes_table=causes_table, gap_ms=0.0, decode=True)
  steps_expected = decode_steps(tokens, accepted, row)
  per = (row or {}).get("draft_forwards") if k else None
  catchups = per["per_main_forward"] * steps_expected if per else 0
  lo = (per["per_step"] * steps_expected if "per_step" in per else per["per_draft_token"] * drafted) if per else 0
  span_drafts = (lo, lo + per.get("uncounted_per_step", 0) * steps_expected) if per else (0, 0)
  fits = lambda rest, wide=False: classify(rest, steps_expected, catchups, span_drafts, bool(heads), wide)  # noqa: E731
  if first_token is not None:
    prompt = [x for x in segs if x["end"] <= first_token]
    ok = bool(prompt) and (fits(segs[len(prompt):]) or fits(segs[len(prompt):], True))
  elif prompt_from_counts:
    cut, wide = next(((n, w) for w in (False, True) for n in range(1, len(segs)) if fits(segs[n:], w)), (None, False))
    prompt, ok = segs[:cut or 0], cut is not None
    if ok:
      fits(segs[cut:], wide)  # the marks of the fit
  else:
    prompt, ok = [], False
  rest = segs[len(prompt):]
  check = {"steps_expected": steps_expected, "forwards_found": len(segs), "prompt_forwards": len(prompt), "mains_expected": steps_expected,
           "catchups_expected": catchups, "drafts_expected": list(span_drafts), "drafted": drafted, "layers_found": sorted({x["layers"] for x in rest}),
           "prompt_from": "first_token_mark" if first_token is not None else "counts" if prompt_from_counts else None}
  refused = ("no_decode_row" if row is None else "no_steps" if steps_expected < 1 else
             "no_first_token" if first_token is None and not prompt_from_counts else
             "prompt_unmatched" if first_token is not None and not prompt else None if ok else "forwards_unmatched")
  if refused:
    return {**budget(tl, wall_ms=wall_ms, span=span, what=what, **kw), "decode": {"refused": refused, "check": check}}
  for x in prompt:
    x["kind"] = "prompt"
  labels = forward_labels(tl, fams, segs, rule)
  whole = budget(tl, wall_ms=wall_ms, span=span, what=what, labels=labels, **kw)
  ms = lambda ns: ns / 1e6  # noqa: E731
  main = [prompt[-1]] + [x for x in rest if x["kind"] == "main"]
  begin, finish = (span if span else (segs[0]["start"], segs[-1]["end"]))
  ku = union((s0, e0) for s0, e0, _, _ in tl.kernels)
  w = lambda ss: ms(length(union((tl.kernels[j][0], tl.kernels[j][1]) for x in ss for j in x["kernels"])))  # noqa: E731
  steps = []
  for prev, cur in zip(main, main[1:]):
    a, b = prev["end"], cur["end"]
    got = budget(tl, wall_ms=ms(b - a), span=(a, b), labels=labels, span_is_window=True, **kw)
    passes = [x for x in rest if x["kind"] == "draft" and a < x["start"] <= b]
    weight = None
    if read and not read.get("refused") and read.get("gbs") and read.get("verify_bytes") and (not passes or read.get("draft_bytes")):
      weight = (read["verify_bytes"] + sum(x["passes"] for x in passes) * (read.get("draft_bytes") or 0)) / read["gbs"] / 1e6
    steps.append({"at_ms": ms(a - begin), "wall_ms": ms(b - a), "draft_passes": sum(x["passes"] for x in passes), "draft_forwards": len(passes), "verify_ms": w([cur]), "draft_ms": w(passes),
                  "families": {f["family"]: f["ms"] for f in got["families"]}, "exposed_copy_ms": got["exposed_copy_ms"],
                  "idle_ms": got["idle_ms"], "idle_by_cause": {c["cause"]: c["ms"] for c in got["gaps"]["by_cause"]},
                  "input_copy": input_copies(tl, rule["input_copy"], a, b, ku, input_rows or {}), "weight_read_ms": weight})
  decode_ms = sum(x["wall_ms"] for x in steps)
  out_tokens = decode_steps(tokens, 0, row)
  add = lambda key: {n: sum(x[key].get(n, 0.0) for x in steps) for n in dict.fromkeys(n for x in steps for n in x[key])}  # noqa: E731
  pct = lambda d: {n: 100.0 * v / decode_ms for n, v in sorted(d.items(), key=lambda x: -x[1])}  # noqa: E731
  one = lambda v: 100.0 * v / decode_ms  # noqa: E731
  weights = [x["weight_read_ms"] for x in steps]
  weight_ms = sum(weights) if None not in weights else None
  import statistics
  walls = [x["wall_ms"] for x in steps]
  inputs: dict[str, dict[str, Any]] = {}
  for x in steps:
    for name, g in x["input_copy"].items():
      acc = inputs.setdefault(name, {"copies": 0, "bytes": 0, "busy_ms": 0.0, "exposed_ms": 0.0, "host_before_ms": None if g["host_before_ms"] is None else 0.0})
      for key in ("copies", "bytes", "busy_ms", "exposed_ms"):
        acc[key] += g[key]
      if g["host_before_ms"] is not None:
        acc["host_before_ms"] += g["host_before_ms"]
  for g in inputs.values():
    g.update(per_token_bytes=g["bytes"] / out_tokens, per_token_ms=(g["exposed_ms"] + (g["host_before_ms"] or 0.0)) / out_tokens,
             pct=one(g["exposed_ms"] + (g["host_before_ms"] or 0.0)))
  decode = {
    "prompt_ms": ms(prompt[-1]["end"] - begin), "decode_ms": decode_ms, "tail_ms": ms(finish - main[-1]["end"]),
    "tokens": tokens, "out_tokens": out_tokens, "steps": len(steps), "draft_passes": sum(x["draft_passes"] for x in steps),
    "check": check, "gaps": "every gap attributed (no threshold)",
    "layers_per_forward": {"main": sorted({x["layers"] for x in main[1:]}), "draft": sorted({x["layers"] for x in rest if x["kind"] == "draft"})},
    "drafts_apart": bool(row.get("draft_forwards")),
    **({"block": {"kind": row.get("draft_kind"), "tokens_a_pass": row["block"], "passes_expected": lo, "passes_a_step": sum(x["passes"] - x["catchups"] for x in rest if x["kind"] == "draft" and main[0]["end"] < x["start"] <= main[-1]["end"]) / len(steps),
                  "tokens_a_step": out_tokens / len(steps), "draft_ms_a_step": sum(x["draft_ms"] for x in steps) / len(steps), "step_ms": decode_ms / len(steps)}} if row.get("block") else {}),
    "draft_forwards": sum(x["draft_forwards"] for x in steps), "draft_forwards_holding_more": sum(x.get("passes", 0) > 1 for x in rest),
    "catchups": sum(x.get("catchups", 0) for x in rest),
    "input_rows": input_rows or {}, "input_element_bytes": row.get("host_rows_element_bytes"), "streaming": streaming or {"streamed": False},
    "constants": {"gap_ms": "none: every gap attributed", "tolerance": f"{TOLERANCE_PCT:g}% or {TOLERANCE_MIN_MS:g} ms (named, the sums check)",
                  "display_cuts": f"gaps {LIST_GAPS}, other kernels {OTHER_NAMES}, calls {CALLS_PER_CAUSE} a cause and {CALLS_PER_GAP} a gap (named, lists only)"},
    "per_token_ms": decode_ms / out_tokens,
    "step_ms": {"median": statistics.median(walls), "min": min(walls), "max": max(walls)},
    "input_copy": inputs,
    "pct": {"families": pct(add("families")), "idle_by_cause": pct(add("idle_by_cause")),
            "exposed_copy": one(sum(x["exposed_copy_ms"] for x in steps)), "verify": one(sum(x["verify_ms"] for x in steps)),
            "draft": one(sum(x["draft_ms"] for x in steps))},
    "bound": None if weight_ms is None else {
      "weight_read_ms": weight_ms, "weight_share": weight_ms / decode_ms, "rest_ms": decode_ms - weight_ms,
      "per_token_weight_ms": weight_ms / out_tokens, "read": read},
    "bound_missing": None if weight_ms is not None else (read or {}).get("refused") or ("no_read" if not read else "no_draft_bytes"),
    "capture_overhead": overhead or {"pct": None, "words": None, "why": "no_untraced"},
    "steps_list": steps,
  }
  return {**whole, "decode": decode}


def session_rows(turns:list[dict[str, Any]], window:str, k:int, model:dict[int, int] | None = None) -> list[dict[str, Any]]:
  """A traced session-ab run's turns of one capture window as decode driver rows (request_decode_budget reads them): the
  request's span (span_ns: the client's send to its last byte, host monotonic clock), the engine's tokens and draft
  counters (no count of verify steps that drafted: a bound that needs it is refused), k the draft count the run asked.
  No first-token mark: session-ab's ttft_ms is the first visible text, which can come a step after the first token (the
  Inkling 2 Mini DFlash2 trace: two forwards late), so the counts place the prompt (--prompt-from-counts). model: each
  turn's tokens drafted by a model pass (session_ab.model_drafted), kept as model_draft_tokens where a mix's n-gram drafts make them fewer."""
  return [{"prompt": f"turn {t['i']}", "depth": int(t.get("cache_n") or 0) + int(t.get("prompt_n") or 0), "k": k, "tokens": int(t["predicted_n"]),
           "decode_tok_s": t["predicted_n"] / t["predicted_ms"] * 1e3, "span_ns": t["span_ns"],
           "spec": {"draft_tokens": int(t.get("draft_n") or 0), "accepted_tokens": int(t.get("draft_accepted") or 0),
                    **({"model_draft_tokens": m} if (m := (model or {}).get(t["i"], int(t.get("draft_n") or 0))) != int(t.get("draft_n") or 0) else {})}}
          for t in turns if t.get("win") == window and t.get("span_ns") and t.get("predicted_ms")]


def spans_from_trace(tl:Timeline, walls_ms:list[float]) -> list[tuple[int, int]]:
  """Request spans for a driver that recorded none, from the trace itself: the requests are the trace's last ones, in
  order; the last ends where the trace's last GPU operation ends, each starts its own wall time (the driver's client
  wall) before its end, and the one before it ends where the last GPU operation before that start ends. The host time
  after a request's last GPU work (its reply's way back) is not in its span: a span from the trace is the GPU's end
  of the request, said by the caller."""
  ops = sorted([(s0, e0) for s0, e0, _, _ in tl.kernels] + [(c["start_ns"], c["end_ns"]) for c in tl.copies])
  starts, ends, m = [s0 for s0, _ in ops], [], 0
  for _, e0 in ops:
    m = max(m, e0)
    ends.append(m)
  out, end = [], ends[-1] if ends else 0
  for wall in reversed(walls_ms):
    a = end - int(wall * 1e6)
    out.append((a, end))
    i = bisect.bisect_left(starts, a) - 1
    end = ends[i] if i >= 0 else a
  return out[::-1]


def request_decode_budget(db:str | pathlib.Path, row:dict[str, Any], *, tl:Timeline | None = None,
                          trace_span:tuple[int, int] | None = None, **kw) -> dict[str, Any] | None:
  """The decode budget of one driver row (runtime/llama_server_decode_drive.py --mtp-prompts --first-token-mark,
  runtime/vllm_mtp_drive.py): its span_ns cut out of the trace on the host's monotonic clock (as a prefill request's),
  its first_token_ns placed the same way, its wall the span's length, its tokens, k and spec counters from the row.
  None without the trace's clock origin. trace_span: the span in trace ns when the driver recorded none (spans_from_trace);
  tl: the trace, read once for several rows."""
  tl = tl or timeline_from_nsys(db)
  span = trace_span or span_from_monotonic(tl, *row["span_ns"])
  if span is None:
    return None
  spec, mark, ctl = row.get("spec") or {}, row.get("first_token_ns"), row.get("unstreamed")
  streaming = {"streamed": bool(row.get("streamed")), "unstreamed_tok_s": (ctl or {}).get("decode_tok_s"),
               "pct": 100.0 * (ctl["decode_tok_s"] / row["decode_tok_s"] - 1) if ctl and row.get("decode_tok_s") else None}
  return decode_budget(tl, span=span, wall_ms=(span[1] - span[0]) / 1e6, tokens=int(row["tokens"]),
                       accepted=int(spec.get("accepted_tokens") or 0), drafted=int(spec.get("model_draft_tokens", spec.get("draft_tokens")) or 0), k=int(row.get("k") or 0),
                       first_token=None if mark is None or trace_span else mark - tl.monotonic_origin_ns, streaming=streaming, **kw)


def compare_steps(base, rec, counts, steps, wall, pairs):
  """Exclusive trace accounting. Different graphs, outputs and formats can confound every row."""
  import math
  def positive(v):
    if not math.isfinite(v) or v <= 0: raise ValueError("expected finite positive measurement")
    return v
  def take(d, names):
    values = [d.pop(n) for n in names.split(",")]
    if any(not math.isfinite(x) or x < 0 for x in values): raise ValueError("bad family time")
    return sum(values)
  a = {k:v["exclusive_ms"] for k,v in base["families"].items()}
  b = {r["family"]:r["ms"]/positive(steps) for r in rec["families"]}
  a["stock_q8"] = base["stock_q8"]["exposed"]
  rows = []
  def row(name,x,y):
    if not math.isfinite(x-y): raise ValueError("invalid step delta")
    rows.append(dict(family=name,base_ms=x,reference_ms=y,lead_ms=x-y))
  if not pairs or not rec["sums"] or not base["trace_sha256"]: raise ValueError("missing family pairs or evidence")
  for name, members in pairs:
    if name not in counts or counts[name]<=0: raise ValueError("expected one observed reference family")
    row(name,take(a,members),take(b,name))
    rows[-1].update(base_members=members,reference_launches=counts[name]/steps)
  for k in ("idle","copies"):
    row("copies or unjoined vs exposed copies" if k=="copies" else k,base["waterfall"][k],rec["idle_ms" if k=="idle" else "exposed_copy_ms"]/steps)
  x,y = positive(base["trace"]),positive(rec["window_ms"])/steps
  row("remaining",x-sum(r["base_ms"] for r in rows),y-sum(r["reference_ms"] for r in rows))
  if min(rows[-1]["base_ms"],rows[-1]["reference_ms"]) < -1e-8: raise ValueError("overlapping family charges")
  row("wall minus trace",positive(base["wall"])-x,positive(wall)-y)
  return dict(rows=rows,unpaired=[sorted(a),sorted(b)],lead_ms=base["wall"]-wall,
              launches=[positive(base["launches"]["all"]),sum(counts.values())/steps],
              trace_steps=[positive(base["steps"]),steps],base_turns=base["turns"],base_sha256=base["trace_sha256"],
              scope="Unverified request pairing. Descriptive only. Check prompt, power, width, precision and output separately before attribution.")


def check_histogram(r):
  if type(r["steps"])!=int or r["steps"]<=0 or any(type(n)!=int or n<0 for n in r["widths"]) or sum(r["widths"])!=r["steps"]:
    raise ValueError("invalid reference width histogram")


def compare_control(on, off, depth, path_on, path_off):
  """Replay sensitivity only. A matching histogram cannot establish reply identity."""
  import math
  from boltbeam.core.canonical import sha256_file
  if sha256_file(pathlib.Path(path_on))==sha256_file(pathlib.Path(path_off)): raise ValueError("control repeats one file")
  for row in (on,off):
    check_histogram(row)
    if row["n"]!=depth or not 0<row["ms_step"]<math.inf: raise ValueError("invalid control depth or timing")
  changed=[k for k in ("tokens","steps","widths","first_eos") if on[k]!=off[k]]
  return dict(paths=[path_on,path_off],ms_step=[on["ms_step"],off["ms_step"]],changed=changed,
              disabled_minus_enabled_ms=off["ms_step"]-on["ms_step"],identity="unknown",direction="caller supplied")


def width_intervals(kernels, marker, pattern, histogram):
  """Bin complete marker-end intervals by current verify branch, keeping the censored first width."""
  from collections import Counter, defaultdict
  rx = re.compile(pattern)
  markers=sorted((s,e) for s,e,name,_ in kernels if name==marker)
  if len(markers)<2 or any(s>=e or i and s<markers[i-1][1] for i,(s,e) in enumerate(markers)): raise ValueError("need two or more nonoverlapping markers")
  ends=[e for _,e in markers]
  if rx.groups!=1 or len(ends)!=sum(histogram):
    raise ValueError("need one width group and distinct markers matching the replay count")
  tags = [set() for _ in ends]
  for start,end,name,_ in kernels:
    if match:=rx.fullmatch(name):
      i=bisect.bisect_right(ends,start)
      if i==len(ends) or end>ends[i] or end<=start: raise ValueError("width witness crosses marker")
      tags[i].add(int(match[1] or ""))
  if any(len(s)!=1 for s in tags): raise ValueError("missing or conflicting width witness")
  widths=[next(iter(s)) for s in tags]
  if min(widths)<1 or Counter(widths)!={k:n for k,n in enumerate(histogram) if n}: raise ValueError("width histogram mismatch")
  bins=defaultdict(list)
  for w,x,y in zip(widths[1:],ends[:-1],ends[1:],strict=True): bins[w].append((y-x)/1e6)
  return dict(witness=pattern,censored_first=widths[0],scope="traced marker ends, observed mix, no causal assignment",
              by_width={w:dict(intervals=len(v),mean_ms=sum(v)/len(v)) for w,v in sorted(bins.items())})


def launch_requests(entries, pattern):
  """Report what the manifest requests, never infer effective hardware overlap."""
  rx=re.compile(pattern)
  out={}
  for entry in entries:
    for stage in entry.get("launches",[entry]):
      name=stage.get("kernel",{}).get("symbol","")
      if rx.fullmatch(name):
        pdl=stage["launch"].get("pdl",False)
        if type(pdl)!=bool or (name in out and out[name]!=pdl): raise ValueError("ambiguous PDL request "+name)
        out[name]=pdl
  if not out: raise ValueError("no matching launch")
  return dict(symbols=out,requested=sum(out.values()),distinct=len(out))


def logical_reads(kernels,bounds,steps):
  """Logical payload bounds, never counter bytes. Duration includes overlap and waits."""
  if type(steps)!=int or steps<1: raise ValueError("invalid step count")
  totals={}
  for pattern,low,high in bounds:
    lo,hi=int(low),int(high)
    if not 0<lo<=hi<=2**63-1: raise ValueError("invalid logical byte range")
    rx=re.compile(pattern)
    by_name={}
    for start,end,name,_ in kernels:
      if rx.fullmatch(name):
        if name in totals or end<=start: raise ValueError(f"overlap or invalid duration for {name}")
        by_name.setdefault(name,[]).append(end-start)
    if not by_name: raise ValueError(f"no logical read match for {pattern}")
    for name,ns in by_name.items():
      totals[name]=dict(pattern=pattern,launches=len(ns),mean_us=sum(ns)/len(ns)/1000,bytes_launch=[lo,hi],
                        MB_step=[v*len(ns)/steps/1e6 for v in (lo,hi)],logical_GBs=[v*len(ns)/sum(ns) for v in (lo,hi)])
  return totals
