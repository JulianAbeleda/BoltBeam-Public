"""The kernel ledger: every kernel a decode step launches, grouped by shape, with its launches, time, bytes, limit and
distance from it, in two rankings (bytes known; bound unknown), and whether the search can propose a candidate.

    capture     an nsys sqlite export (collectors/time_budget.timeline_from_nsys, with each launch's grid) or an extract
                of one (JSON, gzip allowed: names, kernel_cols, kernels, copy_cols, copies, counters); one per depth. With
                the session's traced turns, only their decode windows are read (read: a capture that holds prefills).
    steps       the output layer is the matmul launch whose output rows (gridX x rows_per_block, the engine's `shapes`
                rows in data/kernel_registry.json) are the header's vocabulary. Launches up to one are a forward (a
                cut by result reads, time_budget.forwards, also splits a forward at every small read, such as an expert
                cache's lookup); one with at least half the most per-layer launches is a verify, the rest draft passes.
                A forward starts at the first idle gap after the output layer before it that holds an input copy (else
                the longest); a step runs from one verify's output layer end to the next. The draft passes a step ran are
                checked against the engine's counters (decode_steps over the request's turns, the decode row's
                draft_forwards): a cut that disagrees fails its check.
    time        exclusive: launches in start order, each counts what it adds to the union (first-started wins, so a
                downstream PDL wait is charged to the launch upstream); overlap across streams is measured and checked.
                Every time is the traced run's; the untraced step, given, discloses the trace's overhead.
    join        a matmul group is tied to the header's tensors by launches per forward (the most common count a step, so
                a step a cut shortens does not unjoin it; cells by class, format, K, N; 1-D tensors are N = 1): N = gridX x
                rows_per_block (or the row's own n: an installed manifest's kernel, manifest_rows), the row's formats, K >= min_k, columns >= min_cols,
                counts that sum to the launches (to tensors_per_launch x launches for a fused launch), the one subset that
                does, repeated until nothing changes. Unmatched is "unattributed". Chip facts are the row's by_target.
                A tensor_read row (a non-matmul kernel that reads a header tensor) joins the same way.
    bytes       matmul: the joined weights + activations read and written (derived). Experts: weights / experts x
                distinct experts a launch reads: under a measured routing profile, the experts a forward of its columns
                reaches (derived); else experts_used, a lower bound (derived; experts_used x columns the range's high end).
                tensor_read: the joined tensors + the row's `bytes` rule (elements a column and a launch, derived).
                convert (a convert or gather): elements a launch from its grid and block by the row's `elements` rule x
                (read + write bytes an element), derived; a range (lower bound) where the grid does not fix the row length.
                Attention: KV cells read x bytes a cell (estimate: cells = the selection when given, else a windowed
                layer's window or the depth; a cell at the phase header's heads and the launch template's K/V formats,
                else --kv-type). A launch's layer type: its place among a pass's attention launches against the header's
                attention visits (layers_of); a pass that does not match is unknown, named. Else unknown. limit = bytes / the target's measured bandwidth; distance = time - limit.
    floor       launches x the cheapest mean duration of launches no other launch overlaps: an estimate and a lower
                bound, never a limit; a row with no bytes ranks by time - floor, an upper bound of what it can give.
    limits      per row (launch_limits): bandwidth (bytes / bandwidth); launch + bytes (launches x t0 + bytes / bandwidth,
                t0 fitted per capture: launch_cost); launch count for a row with no bytes (launches x its kernel's p10
                lone duration: type_floors); compute (the joined work / the target's matrix rate). The row's floor is
                their max and names the binding one; floor_low takes the empty-kernel floor in place of the kernel's own.
    critical    per row a step: what removing its launches could save given their neighbours (collectors/critical_path;
                PDL overlap and late host launches save nothing), its share of launches saving 0, and min(headroom, it).
                Shown beside the rankings, never ranking them.
    coverage    per depth: search_can_propose (the region search covers the row: data/region.json has the engine's row, a
                generator row with a generate action, and the kernel among the engine's graph-op kernels; then
                formats.refusal, decode_graph.json kinds), check (a reference), install_path (engine_patches.json).

Engine-blind: an engine is a key into data rows; nothing here names one or a kernel.
Labels: measured (source), derived (formula, inputs), estimate (formula, test), unknown (test, no value)."""
from __future__ import annotations

import bisect, collections, gzip, itertools, json, math, pathlib, re, statistics
from typing import Any

from boltbeam import formats
from boltbeam.collectors import critical_path, time_budget as tb
from boltbeam.collectors.kernel_kind import kind_of
from boltbeam.profile.decode_roles import _physical_bytes
from boltbeam.profile.roles import role_from_tensor_name
from boltbeam.profile.weight_ledger import draft_blocks
from boltbeam.workflow import generator_coverage as gc, step_axes
from boltbeam.workflow.context_audit import derived, measured, unknown, unlabelled, within

SCHEMA = "boltbeam.kernel_ledger.v1"
MATMUL = ("matmul", "expert_matmul")
BYTE_MOVING_OPS = frozenset(tb._table("kernel_registry.json")["byte_moving_ops"]["ops"])  # a shapes row op whose floor is bytes / bandwidth (its note)
JOINED = (*MATMUL, "tensor_read")  # tensor_read: a non-matmul kernel that reads a header tensor (its shapes row's `bytes` rule)
SUBSET_MAX = 16  # the most cells a subset search tries (2^16 subsets); more is unmatched, never guessed
DOT_DEFAULT = {True: ["bf16"], False: ["int8"]}  # a labelled default dot class (float format?) for a format formats.json gives no dot_classes
EXCLUSIVE = "first-started wins: a downstream PDL wait is charged to the launch upstream"
DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
Z = json.loads((DATA / "realization.json").read_text())["z"]  # the z a limit is refuted at (the audit's)


def estimate(value:Any, formula:str, test:str, **kw) -> dict[str, Any]:
  return {"value": value, "label": "estimate", "formula": formula, "test": test, **kw}


def critical(r:dict[str, Any], n:int, g0:float | None, headroom:float | None) -> dict[str, Any]:
  """A group's critical-path figures a step (collectors/critical_path): what removing its launches could save given their
  neighbours, the share of its launches that save nothing, and min(headroom, that): what shortening it can give."""
  known = r["launches"] - r["cp_unknown"]
  if not known or g0 is None:
    no = unknown("launch call times (an nsys export with the runtime API rows) and a launch not made late")
    return {"critical_path_ms": no, "hidden_share": no, "critical_path_headroom_ms": no}
  how = (f"collectors/critical_path: sum of single-removal ceilings a step (an upper bound), typical gap {g0:g} ns"
         + (f"; {r['cp_unknown']} of {r['launches']} launches with no successor's call time left out" if r["cp_unknown"] else ""))
  ms, test = r["cp"] / n, "the candidate's own trace (span-saving)"
  return {"critical_path_ms": estimate(ms, how, test), "hidden_share": derived(r["hidden"] / known, "launches whose ceiling is 0 / launches with a ceiling", ["ceilings"]),
          "critical_path_headroom_ms": unknown("a limit or a launch floor") if headroom is None else estimate(min(headroom, ms), "min(distance, or time - floor; critical path)", test)}


def read(path:str | pathlib.Path, turns:list[dict[str, Any]] | None = None, part:str = "decode", tl:tb.Timeline | None = None,
         split:dict[str, Any] | None = None) -> dict[str, Any]:
  """Kernels (start, end, name, grid, stream) and copies (start, end, bytes, kind) of a capture, ns, and its counters.
  turns (an nsys export only: traced turns, time_budget.turn_windows): only each turn's `part` window is kept, the turns
  joined end to end with the time between them taken out (the next turn's prefill and the reply's way back), so a capture
  that holds prefills is cut as a decode; the step across a join is shortened by that time (one of each turn's steps).
  Its counters are the turns' (tokens, accepted, drafted). split (time_budget.backend_split of tl, its caller's): each
  launch's `apart` (the draft's backend) kept beside it, for cut and the pass roles."""
  p = pathlib.Path(path)
  if p.suffix == ".sqlite":
    if not (tl := tl or tb.timeline_from_nsys(p)).grids and tl.kernels:
      raise ValueError(f"{p.name}: the export has no launch grids (gridX): the join needs them")
    ids = tl.idents or [None] * len(tl.kernels)
    q = (split or {}).get("apart") or [False] * len(tl.kernels)
    rk = sorted((((a, e, n, g, st), r, i, b, at) for at, ((a, e, n, st), g, r, i, b) in enumerate(zip(tl.kernels, tl.grids, critical_path.ready_of(tl), ids, q))), key=lambda x: x[0])
    ks, ready, ident, qs = [x[0] for x in rk], [x[1] for x in rk], [x[2] for x in rk], [x[3] for x in rk]  # ready: each launch's call start (critical_path); ident: (demangled, block); qs: on the draft's backend
    cs = sorted((c["start_ns"], c["end_ns"], c["bytes"], c["kind"]) for c in tl.copies)
    # An upload inside a single graph invocation cannot start another host pass. Keep the copy for traffic accounting.
    spans = {}
    for (a,e,*_), corr, graph in zip(tl.kernels, tl.kernel_correlations, tl.kernel_graphs):
      if graph is not None and corr:
        lo, hi = spans.get(corr, (a,e))
        spans[corr] = min(lo,a), max(hi,e)
    inside = sorted((c["start_ns"], c["end_ns"], c["bytes"], c["kind"]) for c, corr in zip(tl.copies, tl.copy_correlations) if corr in spans and spans[corr][0] < c["start_ns"] < spans[corr][1])
    apart = qs if split and split.get("draft") is not None else None
    if turns is None:
      return {"source": p.name, "kernels": ks, "copies": cs, "ready": ready, "ident": ident, "apart": apart, "internal_uploads": inside}
    wins = [w[part] for w in tb.turn_windows(tl, turns) if w]
    if len(wins) < len(turns):
      raise ValueError(f"{p.name}: {len(turns) - len(wins)} of {len(turns)} turns are not in the trace (no clock origin, or no GPU work in the span)")
    out_k, out_c, out_r, out_i, out_a, shift, prev = [], [], [], [], [], 0, None
    internal, positions = [], []
    for a, b in sorted(wins):
      shift += a - prev if prev is not None else 0
      keep = lambda xs: [(x[0] - shift, x[1] - shift, *x[2:]) for x in xs[bisect.bisect_left(xs, (a,)):bisect.bisect_left(xs, (b,))]]  # noqa: E731
      part_idx = slice(bisect.bisect_left(ks, (a,)),bisect.bisect_left(ks, (b,)))
      out_r += [None if r is None else max(r, a) - shift for r in ready[part_idx]]
      positions.extend(x[4] for x in rk[part_idx])
      out_i += ident[part_idx]
      out_a += (apart or [False] * len(ks))[part_idx]
      internal.extend(keep(inside))
      out_k, out_c, prev = out_k + keep(ks), out_c + keep(cs), b
    return {"source": f"{p.name}, {part} windows of {len(wins)} turns", "kernels": out_k, "positions": positions, "copies": out_c, "ready": out_r, "ident": out_i,
            "apart": out_a if apart else None, "internal_uploads": internal,
            "counters": [{"tokens": t["tokens"], "accepted": t["accepted"], "drafted": t["drafted"], **({"model_drafted": t["model_drafted"]} if "model_drafted" in t else {})} for t in turns]}
  d = json.loads((gzip.open(p, "rt") if p.suffix == ".gz" else p.open()).read())
  kc, cc = {c: i for i, c in enumerate(d["kernel_cols"])}, {c: i for i, c in enumerate(d["copy_cols"])}
  rk = sorted(((r[kc["start"]], r[kc["start"]] + r[kc["dur"]], d["names"][r[kc["name"]]], (r[kc["gx"]], r[kc["gy"]], r[kc["gz"]]), r[kc["stream"]]),
               (d["names"][r[kc["demangled"]]], (r[kc["bx"]], r[kc["by"]], r[kc["bz"]])) if "demangled" in kc and r[kc["demangled"]] >= 0 else None)
              for r in d["kernels"])   # an extract with a demangled column keys its launches as an export does (identities)
  cs = [(r[cc["start"]], r[cc["start"]] + r[cc["dur"]], r[cc["bytes"]], r[cc["kind"]]) for r in d["copies"]]
  return {"source": p.name, "from": d.get("from"), "counters": d.get("counters"), "kernels": [k for k, _ in rk], "copies": cs,
          **({"ident": [i for _, i in rk]} if "demangled" in kc else {})}


# --- the model header ----------------------------------------------------------------------------------------------

def loop_of(table:dict[str, Any] | None, engine:str | list[str] | None) -> tuple[dict[str, Any], tuple[int, int, int], str] | None:
  """The engine's applications row, the header's loop (start, end, count) by its meta keys, and the key prefix; None when
  the header states no loop."""
  row = next((r for k in tb.engine_keys(engine) if (r := ((tb._table("kernel_registry.json")["engines"].get(k) or {}).get("applications")))), None)
  meta = (table or {}).get("meta") or {}
  pre = f"{meta.get('general.architecture')}."
  got = {q: meta.get(pre + key) for q, key in ((row or {}).get("meta") or {}).items()}
  return None if not row or None in got.values() or not got else (row, tuple(int(got[q]) for q in ("start", "end", "count")), pre)


def attention_visits(table:dict[str, Any] | None, engine:str | list[str] | None, file:str = "main") -> dict[str, Any]:
  """A forward's attention layer visits in launch order, each the KV cells it attends: None the whole context, else the
  header's window (data/min_memory.json window, window_pattern: a flag a block, true windowed). The blocks that hold a
  key projection (min_memory attention_layers) in order, a loop's blocks [start, end) count times in a row (loop_of); a
  main pass leaves out the embedded draft blocks, file "embedded" keeps only them (a draft phase with no draft header).
  {} for a header that states no window, or a window of 0 (each launch reads the context);
  {"refused": the missing fact} for a window with no per-block list, or a list that does not cover the blocks."""
  from boltbeam.workflow.min_memory import TAB, block
  if not table or not (win := fact(table, "window")) and (pat := fact(table, "window_pattern", whole=True)) is None or win == 0:   # 0: no window (llama.cpp n_swa 0)
    return {}
  pat, meta, att = fact(table, "window_pattern", whole=True), table.get("meta") or {}, next(b["counts"]["attention_layers"] for b in [block(table.get("meta"), table.get("tensors")) or {}, *TAB["blocks"]] if "attention_layers" in b.get("counts", {}))
  skip = draft_blocks(meta, meta.get("general.architecture")) if file != "draft" else ()   # embedded: only the main file's draft blocks
  blocks = sorted({int(m.group(1)) for n, *_ in table.get("tensors") or [] if re.search(att, n) and (file == "embedded") == n.startswith(skip or ("\0",)) and (m := re.match(r"blk\.(\d+)\.", n))})
  if why := "no draft header, and the main file embeds no draft block" if file == "embedded" and not skip else "no window size" if not win else "no per-block list (a scalar period's rule is the engine's per-architecture code: no data row)" if not isinstance(pat, list) else "no block with a key projection" if not blocks else f"{len(pat)} flags for block {max(blocks)}" if max(blocks) >= len(pat) else None:
    return {"refused": f"the header's sliding window size and a window flag for each attention block (attention.sliding_window, attention.sliding_window_pattern): {why}"}
  lo, hi, n = (loop_of(table, engine) or (None, (0, 0, 1), ""))[1]
  order = [b for b in blocks if b < lo] + [b for _ in range(n) for b in blocks if lo <= b < hi] + [b for b in blocks if b >= max(hi, lo)]
  return {"visits": [int(win) if pat[b] else None for b in order], "window": int(win)}


def applications(table:dict[str, Any] | None, engine:str | list[str] | None) -> tuple[dict[str, int], str]:
  """How many times a forward applies each of the header's tensors (the engine's `applications` row, data/kernel_registry.json:
  a loop the header states runs its blocks count times, its later-pass tensors count - 1), and the words for it; {} when the
  header states no loop (every tensor once)."""
  if not (lp := loop_of(table, engine)):
    return {}, "each tensor once (the header states no loop)"
  row, (start, end, count), pre = lp
  blk, later, out = re.compile(row["block"]), re.compile(row["later_passes"]), {}
  for name, _, _ in table.get("tensors") or []:
    if (m := blk.search(name)) and start <= int(m.group(1)) < end:
      out[name] = count - 1 if later.search(name) else count
  return out, f"blocks [{start}, {end}) {count} times a forward (their later-pass tensors {count - 1}), the header's loop ({', '.join(pre + k for k in row['meta'].values())})"


def cells(table:dict[str, Any], file:str, apps:dict[str, int] | None = None, *, names=None) -> list[dict[str, Any]]:
  """The header's matrices by (class, format, K, N): count and bytes (a 1-D tensor is K x 1; the roles no matmul reads
  are left out, kernel_registry.json not_matmul_roles; a conv's taps are kept with `taps`, joined only by a row that
  reads_taps). A main pass omits the embedded draft blocks. apps (applications): count and bytes are a forward's, each
  tensor times its applications; `tensors` and `stored_bytes` are the header's own."""
  out: dict[tuple, dict[str, Any]] = {}
  skip, ct, meta = (nm := tb._table("kernel_registry.json")["not_matmul_roles"])["roles"], nm["conv_taps"], table.get("meta") or {}
  taps = meta.get(f"{meta.get('general.architecture')}.{ct['meta']}")  # the conv length: a *_conv tensor of that K is taps
  inactive = draft_blocks(meta, meta.get("general.architecture")) if file == "main" else ()
  for name, dims, typ in table["tensors"]:
    if name.startswith(inactive) or not 1 <= len(dims) <= 3 or (role := role_from_tensor_name(name, tuple(dims))) in skip:
      continue
    tap = bool(taps and len(dims) == 2 and dims[0] == taps and any(p.endswith(ct["suffix"]) for p in name.split(".")))
    d, a = [*dims, 1], (apps or {}).get(name, 1)
    key = (re.sub(r"^blk\.\d+\.", "", name).removesuffix(".weight"), formats.header_type(typ), d[0], d[1], len(dims))
    if names is not None and d[1] > 1: names[name] = key[0]
    c = out.setdefault(key, {"class": key[0], "format": key[1], "k": d[0], "n": d[1], "experts": dims[2] if len(dims) == 3 else 0,
                             "count": 0, "bytes": 0, "tensors": 0, "stored_bytes": 0, "role": role, "file": file, **({"taps": True} if tap else {})})
    b = _physical_bytes(math.prod(dims), typ, tensor_name=name)
    c["count"], c["bytes"], c["tensors"], c["stored_bytes"] = c["count"] + a, c["bytes"] + b * a, c["tensors"] + 1, c["stored_bytes"] + b
  return list(out.values())


def fact(table:dict[str, Any] | None, name:str, whole:bool = False) -> Any:
  """A metadata fact by data/min_memory.json's name for it under the header's architecture (None when not given). The
  header's own block names the key; a header that shows no block's tensors reads the key the blocks name for the fact (a
  metadata key name, the same in every block: expert_used_count is the experts a token uses whatever else the model has).
  whole: a per-layer list as the header gives it (else its one value, min_memory.one)."""
  from boltbeam.workflow.min_memory import TAB, block, one
  arch = ((table or {}).get("meta") or {}).get("general.architecture")
  key = (block((table or {}).get("meta"), (table or {}).get("tensors")) or {}).get("meta", {}).get(name) or \
    next((b["meta"][name] for b in TAB["blocks"] if name in b.get("meta", {})), None)
  return (lambda v: v if whole else one(v))(table["meta"].get(f"{arch}.{key}")) if key else None


shape_rows, shape_of, per_columns = tb.shape_rows, tb.shape_of, tb.per_columns


def targs(template:str | None) -> list[str] | None:
  """A kernel key's template (workflow/kernel_keys.template_of) as its top-level arguments; None when the trace gave none."""
  if template in (None, "?"): return None
  out, depth, cur = [], 0, ""
  for ch in template:
    depth += {"<": 1, "(": 1, ">": -1, ")": -1}.get(ch, 0)
    if ch == "," and depth == 0:
      out, cur = out + [cur], ""
    else:
      cur += ch
  return out + [cur] if cur or out else []


def _int(word:str) -> int | None:
  m = re.fullmatch(r"(?:\([a-z_ ]+\))?(-?\d+)", word.strip())
  return int(m.group(1)) if m else None



OWNER_DISPATCH = "its dispatch columns are in data/region_reference.json attention_rows: owner data, not in this build"


def _attention_rows() -> dict | None:
  """data/region_reference.json attention_rows: which attention kernel the engine dispatches by column count (owner data,
  exp only); None where absent: the tile's served columns are then unknown, said (column_tile), and the ledger still runs."""
  if not (tb.DATA / "region_reference.json").exists():
    return None
  return tb._table("region_reference.json")["attention_rows"]


def column_tile(rule:dict[str, Any], name:str | None, args:list[str] | None) -> dict[str, Any]:
  """The query counts one launch of an attention tile serves (the shapes row's template column_tile: the kernel's ncols
  argument, read through the engine's dispatch columns_to_ncols, data/region_reference.json attention_rows): {serves_columns:
  [low, high]} (high None: any more, as more x blocks), else {columns_why: the missing fact}."""
  k = (rule.get("kernels") or {}).get(name or "")
  w, n = (k or {}).get("when"), _int(args[k["arg"]]) if k and args is not None and k["arg"] < len(args) else None
  rows = _attention_rows() if k else {}
  d = ((rows or {}).get((k or {}).get("dispatch")) or {}).get("dispatch") if k else None
  pairs = sorted(map(tuple, (d or {}).get("columns_to_ncols") or []))
  i = next((j for j, (_, c) in enumerate(pairs) if c == n), None)
  off = next((c for c in (w or []) if args is not None and (c["arg"] >= len(args) or (args[c["arg"]].strip() != c["equals"] if "equals" in c else (_int(args[c["arg"]]) or 0) > c["at_most"]))), None)
  why = (f"no column_tile entry for {name} (data/kernel_registry.json attention template)" if not k else OWNER_DISPATCH if rows is None
         else "its template is not in the trace (no demangled name)" if args is None
         else f"template argument {off['arg']} is not {off.get('equals') or 'at most ' + str(off.get('at_most'))} (the dispatch states that case only)" if off
         else f"its template has no argument {k['arg']}" if n is None else f"no dispatch columns_to_ncols in region_reference.json attention_rows {k['dispatch']}" if not pairs else f"{n} columns a block is no tile of the dispatch {k['dispatch']}" if i is None else None)
  return {"columns_why": f"which query counts a launch serves: {why}"} if why else \
    {"serves_columns": [max(pairs[i][0] + 1, d.get("min_columns") or 1), pairs[i + 1][0] if i + 1 < len(pairs) else None]}


def served_words(sc:list[int | None] | None) -> str | None:
  """A served query range as the unit's word: c5-8, c17+ (no upper end), None when not stated."""
  return None if not sc else f"c{sc[0]}+" if sc[1] is None else f"c{sc[0]}" if sc[0] == sc[1] else f"c{sc[0]}-{sc[1]}"


def unit_of(sr:dict[str, Any] | None, template:str | None, block:Any, grid:Any, used:int | None, name:str | None = None) -> dict[str, Any]:
  """What one launch identity of a shapes row computes, from the kernel's own template and launch shape (the row's
  `template` and `ids_grid` facts, data/kernel_registry.json): the weight's format, rows per block, columns and op; None
  for what the row or the trace does not state (the row's own facts then hold); an attention tile's served query counts
  (column_tile, by the kernel's name). tag: the unit's words, one ledger row each."""
  sr, args = sr or {}, targs(template)
  t, out = sr.get("template") or {}, {"format": None, "rows_per_block": None, "columns": sr.get("columns"), "op": sr.get("op")}
  if args is not None:
    if (f := t.get("format")) and f["arg"] < len(args):
      w = args[f["arg"]].strip()
      out["format"] = formats.from_c_type(w) if f["as"] == "c_type" else formats.header_type(int(m.group(1))) if (m := re.match(f["pattern"], w)) else None
    if (r := t.get("rows_per_block")) and r["arg"] < len(args):
      if "equals" not in r:
        out["rows_per_block"] = [n] if (n := _int(args[r["arg"]])) else None
      elif args[r["arg"]].strip() == r["equals"] and r.get("from") == "block_y" and block and len(block) > 1:
        out["rows_per_block"] = [int(block[1])]
    if (c := t.get("columns")) and c["arg"] < len(args):
      out["columns"] = _int(args[c["arg"]])
    if not out["rows_per_block"] and out["format"] and out["columns"]:
      by_format = (sr.get("rows_per_block_by_format") or {}).get(out["format"])
      if by_format:
        out["rows_per_block"] = tb.per_columns(by_format, out["columns"])
    if (f := t.get("fused_tensors")) and f["arg"] < len(args) and args[f["arg"]].strip() == f["equals"]:
      out["tensors_per_launch"] = f["count"]
    if (q := t.get("reads_if")) and q["arg"] < len(args):  # a template flag that says the launch reads the row's tensor at all
      out["reads"] = args[q["arg"]].strip() == q["equals"]
    if (q := t.get("kv_formats")) and len(ids := [int(m.group(1)) for a in args if (m := re.match(q["pattern"], a.strip()))]) >= 2:  # the K and V formats: the first two
      out["kv_formats"] = [formats.header_type(x) for x in ids[:2]]
  if t.get("column_tile"):
    out |= column_tile(t["column_tile"], name, args)
  if (e := sr.get("elements")) and grid and block:
    out |= grid_elements(e, args, [int(x) for x in block], [int(x) for x in grid])
  if (g := sr.get("ids_grid")) and used and used > 1 and grid and len(grid) > g["axis"] and grid[g["axis"]] - used in range(g["plus"][0], g["plus"][1] + 1):
    out["op"] = "expert_matmul"
  words = [w for w in (out["format"], f"r{out['rows_per_block'][0]}" if out["rows_per_block"] else None, f"c{out['columns']}" if out["columns"] else None,
                       "experts" if out["op"] == "expert_matmul" and sr.get("op") != "expert_matmul" else None, "reads none" if out.get("reads") is False else None,
                       "kv " + "/".join(dict.fromkeys(out["kv_formats"])) if out.get("kv_formats") else None,
                       served_words(out.get("serves_columns")), "elements a range" if out.get("elements") and out["elements"][0] != out["elements"][1] else None) if w]
  return {**out, "tag": " ".join(words)}



def grid_elements(rule:dict[str, Any], args:list[str] | None, block:list[int], grid:list[int]) -> dict[str, Any]:
  """A convert or gather launch's elements and formats from its grid and block by the engine's launch rule (a shapes row's
  `elements`): rows (a grid axis, else 1) x row blocks (an axis) x elements a block (a constant, or blockX x a factor) x
  planes (an axis, else 1), as [lo, hi]: the last block of a row partly idle (lo = (blocks - 1) x per + 1) unless the
  template's exact_if holds; an axis at the engine's cap loops, so hi is None (unbounded). read / write: a format, or a
  template argument (its C type, or a pattern's engine type name). {} when a format is not stated."""
  def fmt(f:Any) -> str | None:
    if isinstance(f, str) or f is None: return f
    if args is None or f["arg"] >= len(args): return None
    w = args[f["arg"]].strip()
    if f["as"] == "c_type": return formats.from_c_type(w)
    m = re.search(f["pattern"], w)
    return m and (formats.from_type_name(m.group(1)) or formats.canonical(m.group(1).upper()))
  ax = lambda q: 1 if rule.get(q) is None else grid[rule[q]]  # noqa: E731
  per = rule["per_block"].get("const") or block[0] * rule["per_block"]["block_x"]
  rows, blocks, planes, cap = ax("rows"), ax("blocks"), ax("planes"), rule.get("cap")
  read, write = fmt(rule.get("read")), fmt(rule.get("write"))
  if not (read and write): return {}
  q = rule.get("exact_if")
  exact = bool(q) and args is not None and q["arg"] < len(args) and args[q["arg"]].strip() == q["equals"]
  looped = cap is not None and any(rule.get(a) is not None and grid[rule[a]] >= cap for a in ("blocks", "planes"))
  lo = rows * (blocks * per if exact else (blocks - 1) * per + 1) * planes
  return {"elements": [lo, None if looped else rows * blocks * per * planes], "moves": [read, write], "index_rows": rows * planes if rule.get("index_bytes") else 0,
          "index_bytes": rule.get("index_bytes") or 0, **({"structure": True} if rule.get("structure") else {})}   # one id a gathered row of each plane (getrows.cu:14-22)


def manifest_head(e:dict[str, Any], engine:str | list[str] | None, main:dict[str, Any] | None) -> dict[str, Any] | None:
  """An engine-owned selected-manifest HEAD ABI; publication only, never a weight-byte/join assertion."""
  if not main: return None
  rules = [r for _, e in tb.registry_engines(tb._table("kernel_registry.json"), engine) for r in e.get("manifest_heads") or []]
  hits = []
  for node,o in enumerate(e["match"]["ops"]):
    raw = bytes.fromhex(o.get("op_params_hex") or "")
    for rule in rules:
      slot,value = rule["param"]
      if o["op"]==rule["op"] and len(raw)>=4*(slot+1) and int.from_bytes(raw[4*slot:4*slot+4],"little",signed=True)==value:
        hits.append((node,o,raw,rule))
  if not hits: return None
  def refuse(why:str) -> None: raise ValueError(f"manifest head boundary {e['id']}: {why}")
  if len(hits)!=1: refuse("ambiguous semantic head nodes")
  node,o,raw,rule = hits[0]
  outputs = e["match"].get("outputs")
  if not isinstance(outputs,list) or len(outputs)!=1 or type(outputs[0]) is not int or outputs[0]!=node: refuse("the semantic head must be the sole designated live output")
  def shape(v:Any) -> list[int]:
    if not isinstance(v,list) or len(v)!=4 or any(type(n) is not int or not 1<=n<=(1<<63)-1 for n in v): refuse("head geometry must be four concrete positive int64 extents")
    return v
  try:
    act,weight = rule["activation"],rule["weight"]
    a,w,y = shape(o["src_ne"][act]),shape(o["src_ne"][weight]),shape(o["ne"])
    if o["type"].upper()!=rule["output_type"] or o["src_types"][act].upper()!=rule["activation_type"] or o["src_types"][weight].upper()!=rule["weight_type"]: refuse("head ABI tensor types differ")
    if a!=[w[0],y[1],1,1] or w[2:]!=[1,1] or y[2:]!=[1,1] or y[0]>w[1]: refuse("head K, columns or cropped rows disagree")
    off = 4*rule["live_rows_param"]
    if len(raw)<off+4 or int.from_bytes(raw[off:off+4],"little",signed=True)!=y[0]: refuse("live rows disagree with the head ABI parameter")
    heads = [c for c in cells(main,"main") if c["role"]=="lm_head"]
    if len(heads)!=1 or heads[0]["tensors"]!=1: refuse("main header has no unique head weight role")
    head = heads[0]
    if any(type(head[k]) is not int or head[k]<1 for k in ("k","n")) or (head["k"],head["n"],head["format"])!=(w[0],w[1],o["src_types"][weight].upper()): refuse("head weight shape/type differs from the main header role")
    launches = e.get("launches") if "launches" in e else [e]
    if not isinstance(launches,list) or not launches: refuse("head has no publishing launch")
    bindings = [(i,j) for i,q in enumerate(launches) for j,arg in enumerate(q.get("args") or [])
                if isinstance(arg,dict) and arg.get("node")==node and arg.get("src")==-1]
    if bindings!=[(len(launches)-1,rule["output_arg"])]: refuse("head needs exactly one designated output_arg binding, in the final launch")
    publisher = launches[-1]
    output_arg = publisher["args"][rule["output_arg"]]
    if output_arg!={"node":node,"src":-1} or type(output_arg.get("node")) is not int or type(output_arg.get("src")) is not int: refuse("publisher output argument differs from the head ABI")
    grid = publisher["launch"]["grid"]
    if not isinstance(grid,list) or len(grid)!=3 or any(type(n) is not int or not 1<=n<=(1<<31)-1 for n in grid): refuse("publisher grid must be concrete positive int32 geometry")
    symbol = publisher["kernel"]["symbol"]
    if not isinstance(symbol,str) or not symbol: refuse("publisher has no kernel symbol")
  except (KeyError,IndexError,TypeError,AttributeError) as exc:
    refuse(f"incomplete head ABI: {exc}")
  return {"pattern":"^"+re.escape(symbol)+"$","op":"region","family":"elementwise","manifest":e["id"],
          "head_binding":{"role":"target","weight":[w[0],w[1],head["format"]],"live_rows":y[0],"columns":y[1],"grid":grid},
          "why":f"the selected manifest's declared final head publisher, {e['id']}: {rule['why']}"}


def manifest_matmul_launches(launches:list[dict[str, Any]], math=None) -> tuple[str, list[str]] | None:
  """Prove which symbol reads the original weight in a single-node matrix entry."""
  weight, helpers = [], []
  for ordinal, launch in enumerate(launches):
    if "kernel" not in launch: return None
    args = launch.get("args")
    if not args or any(not isinstance(a, dict) or not (
        ("scratch" in a and "node" not in a) or (a.get("node") == 0 and a.get("src") in (-1, 0, 1))
    ) for a in args):
      return None
    sym = launch["kernel"]["symbol"]
    srcs = {a.get("src") for a in args if a.get("node") == 0}
    if math and math[ordinal]:
      stage = math[ordinal]["math"]
      reads = [a for a in stage["arguments"] if a["access"] in ("read","readwrite")]
      weights = [a for a in reads if a["role"] in stage["facts"].get("weights", [])]
      if any(a["binding"].get("src") != 0 for a in weights) or len(weights) != int(0 in srcs):
        raise ValueError(f"{sym}: math weight readers disagree with matrix ABI")
    if 0 in srcs:
      if -1 not in srcs: return None
      weight.append(sym)
    else:
      helpers.append(sym)
  return (weight[0], helpers) if len(weight) == 1 and weight[0] not in helpers else None


def fused_weight_classes(manifest, engine, header):
  """Class coverage only. A bound weight is not a second charge for bytes or a layer count."""
  from boltbeam.workflow.kernel_keys import launch_math
  if not manifest: return {}
  index={(x["class"],x["format"].lower(),x["k"],x["n"]):x.get("tensors",1) for x in header if x["file"]=="main" and not x.get("experts")}
  result={}
  for _,provider in tb.registry_engines(tb._table("kernel_registry.json"),engine):
    spec=provider.get("fused_weights")
    if not spec or not any(manifest.get("engine")=={"name":spec["engine"],"builds":[pin]} for pin in spec["builds"]): continue
    for entry in manifest["entries"]:
      for launch,fact in zip(entry.get("launches") or [entry],launch_math(entry,required=False),strict=True):
        if "kernel" not in launch: continue
        name=launch["kernel"]["symbol"]
        found=set()
        m=fact.get("math",{})
        for a,shape in zip(m.get("arguments",[]),m.get("shapes",[])):
          if a["access"]!="read" or a["role"] not in m["facts"].get("weights",[]): continue
          b=a["binding"]
          if b.get("node")!=0 or b.get("src",-1)<0: continue
          op=entry["match"]["ops"][0]
          if op["op"]!=spec["op"]: continue
          raw=bytes.fromhex(op["op_params_hex"])
          params=[int.from_bytes(raw[i:i+4],"little") for i in range(0,len(raw)-3,4)]
          src=b["src"]
          for prefix,roles in spec["selectors"]:
            if len(params)<len(prefix) or any(x is not None and x!=params[i] for i,x in enumerate(prefix)): continue
            for slot,role,cls in roles:
              if role!=a["role"] or src!=(params[1] if slot=="param1" else slot): continue
              dim,fmt=op["src_ne"][src],op["src_types"][src]
              if shape.get("ne")!=dim or shape.get("type")!=fmt or dim[2:]!=[1,1]: continue
              if packed:=spec.get("packed_columns",{}).get(cls):
                if fmt.lower()!=packed["format"] or params[packed["parameter"]]!=dim[1]: continue
                if any((c,f,k)==(cls,fmt.lower(),dim[0]) and dim[1] in (n,n*count) for (c,f,k,n),count in index.items()): found.add(cls)
              elif (cls,fmt.lower(),*dim[:2]) in index: found.add(cls)
        result[name]=result.get(name,found)&found
  return {sym:sorted(classes) for sym,classes in result.items() if classes}


def manifest_rows(manifest:dict[str, Any] | None, engine:str | list[str] | None = None, main:dict[str, Any] | None = None) -> list[dict[str, Any]]:
  """Shapes rows for the kernels an installed manifest (boltbeam.kernel_manifest.v1, the engine's external-kernel hook)
  puts in place of the engine's: a kernel whose match holds a matmul is that matmul (its weight's format, its output rows);
  any other is a region of elementwise nodes. The manifest is the engine's own statement of what each kernel computes."""
  out = []
  heads = {}
  prefixes = {e["manifest_op_prefix"] for e in tb._table("kernel_registry.json")["engines"].values() if e.get("manifest_op_prefix")}
  for e in (manifest or {}).get("entries") or []:
    if head := manifest_head(e,engine,main):
      if head["pattern"] in heads and heads[head["pattern"]]!=head["head_binding"]: raise ValueError("manifest head boundary: a publisher symbol has conflicting selected contracts")
      heads[head["pattern"]] = head["head_binding"]; out.append(head)
    mm = [o for o in e["match"]["ops"] if o["op"].endswith("MUL_MAT")]
    syms = [q["kernel"]["symbol"] for q in e["launches"] if "kernel" in q] if "launches" in e else [e["kernel"]["symbol"]]  # hook R5: one a launch
    row = {"pattern": "^(" + "|".join(map(re.escape, syms)) + ")$", "manifest": e["id"], "why": f"the installed manifest's entry {e['id']}"}
    if any(o["op"].endswith("FLASH_ATTN_EXT") for o in e["match"]["ops"]):
      out.append({**row, "op": "attention", "family": "attention"})
    elif len(mm) == 1 and len(mm[0].get("src_ne") or []) == 2:
      node = mm[0]
      fmt = node["src_types"][0].upper()
      weight, activation = node["src_ne"]
      matrix = {**row, "op": "matmul", "family": "dense_gemm", "act": node["src_types"][1].upper(), "n": [weight[1]],
                "format_families": [(formats.row(fmt) or {}).get("family")]}
      if len(e["match"]["ops"]) == 1 and any(node["op"] == prefix + "MUL_MAT" for prefix in prefixes):
        matrix["formats"] = [fmt]
        if type(weight[0]) is int and weight[0] > 0:
          matrix["weight_k"] = weight[0]
        columns = activation[1] if len(activation) > 1 else None
        output = node.get("ne") or ()
        if type(columns) is int and columns > 0 and len(output) > 1 and output[1] == columns:
          matrix["columns"] = columns
        if len(syms) > 1:
          from boltbeam.workflow.kernel_keys import launch_math
          if roles := manifest_matmul_launches(e["launches"], launch_math(e, required=False)):
            symbol, helpers = roles
            matrix["pattern"] = "^" + re.escape(symbol) + "$"
            out.extend({**row, "pattern": "^" + re.escape(s) + "$", "op": "region", "family": "elementwise",
                        "why": f"manifest entry {e['id']}: launch binds no header weight"} for s in dict.fromkeys(helpers))
          else:
            matrix["matrix_binding_error"] = f"manifest entry {e['id']}: cannot identify the weight-reading launch"
      out.append(matrix)
    else:
      out.append({**row, "op": "region", "family": "elementwise"})
  return out


# --- steps and groups -----------------------------------------------------------------------------------------------

class Vocab(int):
  """The vocabulary's rows (the header's lm_head), with `rows`: every row count an output layer computes, those and the
  header's unpadded vocabulary (<arch>.vocab_size_unpadded: a head that computes only the real tokens' rows)."""
  rows: frozenset = frozenset()


def vocab_of(table:dict[str, Any] | None) -> Vocab | None:
  """The header's Vocab, or None without an lm_head."""
  head = next((x for x in cells(table, "main") if x["role"] == "lm_head"), None) if table else None
  n = head["n"] if head else None
  if not n: return None
  meta = table.get("meta") or {}
  u = meta.get(f"{meta.get('general.architecture')}.vocab_size_unpadded")
  v = Vocab(n)
  v.head_key = (head["k"],head["n"],head["format"])
  v.rows = frozenset({n, *([int(u)] if isinstance(u, (int, float)) and u else [])})
  return v


def cut(ks:list[tuple], fams:list[str], rows:list[dict[str, Any]], vocab:int, layer:set[str], ups:list[int], width:dict[str, Any] | None = None,
        cols:int | None = None, begins:list[bool] | None = None, apart:list[bool] | None = None) -> dict[str, Any]:
  """Each launch's forward, which forwards are verifies, and the steps (see the module). A model pass (a host round trip:
  each forward needs its input copy) holds at least half the per-layer launches of the largest pass no wider than cols (the
  verify's k + 1, its width by step_axes.width_of under the width row), so a wider n-gram verify sets no reference. A
  segment holding several model passes (a forward whose output layer no shapes row names) is cut at each later pass's
  first launch; those steps end at no named output layer (unclosed). begins (time_budget.draft_begins): a draft pass that
  runs inside a segment (no output layer a shapes row names, no input copy) starts at its marked launch; each pass is then
  its own segment, and a step's draft passes are the marked passes between its two model forwards. apart
  (time_budget.backend_split: launches another backend ran, a draft head's own context): steps are cut at the target's
  output layers only, a pass never spans two backends, no pass on another backend is a model forward, each pass is its
  own segment, and a step's draft passes are the passes on another backend that hold an output layer between its two
  forwards (one with none is a catch-up)."""
  every = tb.output_layers([(n, g) for _, _, n, g, _ in ks], rows, vocab)
  apart = apart if apart and any(apart) else None
  heads = [h for h in every if not apart or not apart[h]]
  if len(heads) < 3:
    off = f" on the target's backend ({len(every) - len(heads)} on the draft's: the target's head is a kernel no shapes row gives the vocabulary's rows)" if apart else ""
    return {"refused": f"{len(heads)} output-layer launches (a matmul of the vocabulary's {vocab} rows){off}: a step needs two verifies after a first"}
  ends = list(itertools.accumulate((e for _, e, *_ in ks), max))
  starts = [0]
  for h0, h1 in zip(heads, heads[1:]):
    end, best, at = ends[h0], -1, h0 + 1
    for i in range(h0 + 1, h1 + 1):
      if ks[i][0] > end and bisect.bisect_left(ups, ks[i][0]) > bisect.bisect_left(ups, end):
        at = i  # the first idle gap that holds an input copy
        break
      if ks[i][0] - end > best and fams[i] not in layer:
        best, at = ks[i][0] - end, i
      end = max(end, ks[i][1])
    starts.append(at)
  seg, num, first, grids = [bisect.bisect_right(starts, i) - 1 for i in range(len(ks))], tb.pass_numbers(ks, ups, begins, apart), {}, collections.defaultdict(list)
  for i, k in enumerate(ks):
    first.setdefault(q := (seg[i], num[i]), i)
    grids[q].append((k[2], k[3]))
  per = collections.Counter((seg[i], num[i]) for i, f in enumerate(fams) if f in layer and not (apart and apart[i]))
  wid = {q: step_axes.width_of(grids[q], width) for q in per}
  top = max((x for q, x in per.items() if cols is None or (wid[q] or 0) <= cols), default=0)
  fw = sorted(q for q, x in per.items() if x * 2 >= top)  # model passes, in order
  if len(fw) < 2:
    return {"refused": f"{len(fw)} model forward(s) (a pass of at least half the {top} per-layer launches of the largest no wider than {cols}): a step needs two"}
  close = [heads[j] if k + 1 == len(fw) or fw[k + 1][0] != j else first[fw[k + 1]] - 1 for k, (j, _) in enumerate(fw)]  # each forward's last launch
  out = {"seg": seg, "num": num, "main": {j for j, _ in fw}, "steps": list(zip(close, close[1:])), "widths": [wid[q] for q in fw[1:]],
         "drafts": [max(0, b[0] - a[0] - 1) for a, b in zip(fw, fw[1:])], "unclosed": [int(c != heads[b[0]]) for c, b in zip(close[1:], fw[1:])]}
  if begins or apart:   # each pass its own segment; a step's draft passes: the marked passes between its two forwards
    ids = {q: x for x, q in enumerate(sorted(first))}
    marked = sorted({ids[(seg[i], num[i])] for i in range(len(ks)) if begins and begins[i]} | {ids[(seg[i], num[i])] for i in every if apart and apart[i]})
    out |= {"seg": [ids[(seg[i], num[i])] for i in range(len(ks))], "main": {ids[q] for q in fw},
            "drafts": [bisect.bisect_left(marked, ids[b]) - bisect.bisect_right(marked, ids[a]) for a, b in zip(fw, fw[1:])]}
  return out


def layers_of(ks:list[tuple], c:dict[str, Any], rows:list[dict[str, Any]], visits:dict[str, dict[str, Any]] | None) -> dict[int, dict[str, Any]]:
  """Each attention launch's layer type (launch index -> unit facts): the n-th attention launch of a model pass (cut: its
  segment and host round trip) is the n-th visit of the phase's header (attention_visits); a pass whose attention launches
  are not the header's visits in number, or a header that refused, is `layer U` with why (no guess by duration)."""
  out, by = {}, collections.defaultdict(list)
  shapes = tb.shape_index((k[2] for k in ks), rows)
  for i in (i for i, k in enumerate(ks) if shapes[k[2]].get("op") == "attention"):
    by[(c["seg"][i], c["num"][i])].append(i)
  for q, idx in by.items():
    v = (visits or {}).get("verify" if q[0] in c["main"] else "draft") or {}
    why = v.get("refused") or (None if len(v.get("visits", idx)) == len(idx) else f"{len(idx)} attention launches in a pass against the header's {len(v['visits'])} attention layer visits: which layer a launch serves is not known")
    out |= {i: {"layer": "layer U " + ("header" if v.get("refused") else "count"), "layer_why": why} if why else {"layer": "full context"} if w is None else {"layer": f"window {w}", "window": w} for i, w in (zip(idx, idx if why else v["visits"]) if v else [])}
  return out


def groups(cap:dict[str, Any], *, engine:str | list[str], vendor:str | None, vocab:int, rows:list[dict[str, Any]], cols:int | None = None, used:int | None = None, visits:dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
  """Per group (phase, name, grid, unit) and step: launches, exclusive ms, summed ms, launch gaps, durations of lone launches;
  per step: wall, union, idle, overlap across streams. unit (unit_of): what the launch's own template and shape say it
  computes (format, rows per block, columns, op), so one name and grid that runs several formats is several groups; ''
  where the shapes row states no template facts or the trace has no demangled names. An attention launch's layer type
  (layers_of, visits: per phase the header's attention_visits) is part of its unit: a windowed layer's launches and a
  full-context layer's are two groups. Per identity (demangled name and block) within a group: launches a step,
  exclusive and summed ms."""
  ks=cap["kernels"]
  c,fams,shapes,apart,roles,passes,outs = pass_cut(cap,engine,vendor,rows,vocab,cols)
  if "refused" in c: return c
  lay = layers_of(ks, c, rows, visits)
  ready = cap.get("ready") if len(cap.get("ready") or []) == len(ks) else [None] * len(ks)
  ident = cap.get("ident") if len(cap.get("ident") or []) == len(ks) else [None] * len(ks)
  lo, hi = c["steps"][0][0], c["steps"][-1][1] + 1  # the typical gap over the steps' launches only (cut refuses fewer than two forwards)
  g0 = critical_path.typical_gap(ks[lo:hi], ready[lo:hi])
  ceil = critical_path.ceilings(ks, ready, g0) if g0 is not None else [None] * len(ks)
  g: dict[tuple, dict[str, Any]] = {}
  n = len(c["steps"])
  units: dict[tuple, dict[str, Any]] = {}
  pass_widths: dict[tuple, set[int]] = collections.defaultdict(set)
  pass_grids = collections.defaultdict(list)

  def unit(name:str, grid:Any, idt:Any) -> dict[str, Any]:
    k = (name, grid, idt)
    if k not in units:
      from boltbeam.workflow.kernel_keys import template_of
      sr = shape_of(name, rows)
      units[k] = unit_of(sr, template_of(idt[0], name) if idt else None, idt[1] if idt else None, grid, used, name) if sr and (sr["op"] in MATMUL or sr.get("template") or sr.get("elements")) else {"tag": ""}
    return units[k]
  per = {q: [0.0] * n for q in ("wall", "union", "idle", "cross", "copy")}
  cps = sorted(cap["copies"])
  cst, longest = [x[0] for x in cps], max((x[1] - x[0] for x in cps), default=0)
  for s, (h0, h1) in enumerate(c["steps"]):
    a, b = ks[h0][1], ks[h1][1]
    cur, held, busy, spans = a, None, 0, []
    for i in range(h0 + 1, h1 + 1):
      st, en, name, grid, stream = ks[i]
      u = unit(name, grid, ident[i]) if i not in lay else {**(u0 := unit(name, grid, ident[i])), **lay[i], "tag": f"{u0['tag']} {lay[i]['layer']}".strip()}
      if "dispatch" in cap and (shapes.get(name) or {}).get("op")=="matmul":
        witness = cap["dispatch"]
        products = witness.get("direct",{}).get(witness["ids"][i],())
        widths = {x[-1] for x in products} if isinstance(products,list) else set()
        if len(widths)==1:
          width, = widths
          if u.get("columns") not in (None,width): raise ValueError(f"observed width conflict for {name} {grid}: {products} {u}")
          role = "+".join(x[1] for x in products)
          u = dict(u,columns=width,observed_columns=width,tag=f"{u['tag']} observed {role} c{width}")
      r = g.setdefault(("verify" if c["seg"][i] in c["main"] else "draft", name, *grid, u["tag"]),
                       {"launches": 0, "per_step": [0] * n, "excl": [0.0] * n, "dur": 0.0, "gap": 0.0, "lone": [], "ex_us": [], "family": fams[i], "cp": 0.0, "hidden": 0, "cp_unknown": 0,
                        "idents": {}, "unit": u, "passes": {"draft": [0] * n, "catch-up": [0] * n}})
      r["output_layer"] = r.get("output_layer", False) or i in outs
      r["passes"]["catch-up" if roles[i] == "catch-up" else "draft"][s] += 1  # the trace's pass of the launch (time_budget.pass_roles)
      if roles[i] != "verify" and apart and apart[i]:
        pass_grids[roles[i], passes[i]].append((name, grid))
      if roles[i] != "verify" and u.get("columns") and u.get("op") == "matmul" and (sr := shapes[name]) and sr.get("manifest") and sr.get("weight_k") and not sr.get("matrix_binding_error"):
        pass_widths[roles[i], passes[i]].add(u["columns"])
        r.setdefault("matrix_passes", collections.Counter())[passes[i]] += 1
      ex = max(0, min(en, b) - max(st, cur))
      if ident[i] is not None:  # the launch's demangled name and block: one group (name, grid, unit) can hold several templates
        q = r["idents"].setdefault(ident[i], {"n": 0, "ms": 0.0, "dur": 0.0, "per_step": [0] * n})
        q["n"], q["ms"], q["dur"] = q["n"] + 1, q["ms"] + ex / 1e6, q["dur"] + (en - st) / 1e6
        q["per_step"][s] += 1
        if "dispatch" in cap: q.setdefault("dispatch",set()).add(cap["dispatch"]["ids"][i])
      if ceil[i] is None:
        r["cp_unknown"] += 1
      else:
        r["cp"], r["hidden"] = r["cp"] + ceil[i] / 1e6, r["hidden"] + (ceil[i] == 0)
      r["launches"] += 1
      r["per_step"][s] += 1
      if "dispatch" in cap:
        r.setdefault("witnesses",collections.Counter())[cap["dispatch"]["ids"][i]] += 1
      r["excl"][s] += ex / 1e6
      r["ex_us"].append(ex / 1e3)
      r["dur"] += (en - st) / 1e6
      r["gap"] += max(0, st - cur) / 1e6
      if st >= cur and (i + 1 >= len(ks) or en <= ks[i + 1][0]):
        r["lone"].append((en - st) / 1e3)
      if st < cur and held is not None and held != stream:
        per["cross"][s] += (min(en, cur) - st) / 1e6
      busy += ex
      spans.append((max(st, a), min(en, b)))
      held = stream if en > cur else held
      cur = max(cur, en)
    cu = tb.union((max(x[0], a), min(x[1], b)) for x in cps[bisect.bisect_left(cst, a - longest):bisect.bisect_left(cst, b)])
    per["copy"][s] = (tb.length(cu) - tb.meet(cu, tb.union(spans))) / 1e6  # copies running with no kernel: the idle that is not the host's
    per["wall"][s], per["idle"][s] = (b - a) / 1e6, (b - a - busy) / 1e6
    per["union"][s] = busy / 1e6
  # Inventory draft-backend passes even when the measured product is entirely absent.
  width_rule = step_axes.engine_row(engine).get("width")
  for pass_id, grids in pass_grids.items():
    widths = pass_widths[pass_id]
    if observed := step_axes.width_of(grids, width_rule):
      widths.add(observed)
  # A catch-up need not process the draft block or the full verify. Count every host pass
  # of its manifest width, including draft passes when the same group runs in both.
  for key, r in g.items():
    counts = r.pop("matrix_passes", None)
    if key[0]=="verify" and r["unit"].get("op")=="expert_matmul" and r["unit"].get("columns") and all(c["widths"]):
      r["width_counts"]=verify_counts(c["widths"],r["per_step"],r["unit"]["columns"])
    if key[0] == "draft" and counts and any(r["passes"]["catch-up"]):
      width = r["unit"]["columns"]
      r["width_counts"] = [counts[p] if widths == {width} else 0 for (role, p), widths in pass_widths.items()
                           if (not widths or width in widths) and (role == "catch-up" or any(r["passes"]["draft"]))]
  return {"groups": g, "steps": n, **per, "drafts": c["drafts"], "unclosed": c["unclosed"], "widths": c["widths"], "typical_gap_ns": g0,
          "launch_slice":(lo+1,hi)}



def anchor_products(draft, rule, kernels, group):
  """Recognize only the one-column dynamic score, with both row gathers and the intervening gate."""
  meta=draft["meta"]
  pre=meta["general.architecture"]+"."
  rank,k=(meta.get(pre+rule[f]) for f in ("rank","choices"))
  if not rank or not k or len(group["idents"])!=1: return
  tables={n:dims for n,dims,_ in draft["tensors"] if n in rule["tables"]}
  if len(tables)!=2 or any(len(d)!=2 or d[0]!=rank for d in tables.values()) or len({d[1] for d in tables.values()})!=1: return
  unit=group["unit"]
  if unit.get("format")!="F32" or unit.get("columns")!=1: return
  b=rule["broadcast"]
  seq=[(rule["gather"],k),(rule["gather"],1),(rule["gate"],None),(b,1),(b,1),(rule["product"],k),(b,1)]
  hits=0
  for i,(_,_,name,grid,stream) in enumerate(kernels):
    if name!=rule["product"] or tuple(grid)!=(k,1,1): continue
    if i<5 or i+1>=len(kernels): return
    for (_,_,sym,g,s),(want,x) in zip(kernels[i-5:i+2],seq,strict=True):
      if stream!=s or sym!=want or (x and tuple(g)!=(x,1,1)): return
    hits+=1
  if hits and hits==group["launches"]:
    return dict(k=rank,n=k,columns=1,format=unit["format"],source=rule["source"],launches=hits)


def expert_tile_join(rule, key, group, widths, cells, used, sms):
  """Only a complete routed tile grid identifies N. Never invert a grid capped by SM count."""
  from boltbeam.workflow.kernel_keys import template_of
  phase,name,x,y,z,*_=key
  if phase!="verify" or name!=rule["symbol"] or group["family"]!="expert_mmq" or not used or not sms: return
  if (y,z)!=(1,1) or x<=sms or 100*x//(-(-x//sms)*sms)<rule["min_efficiency"]: return
  if sum(i["n"] for i in group["idents"].values())!=sum(group["per_step"]): return
  if any(list(bl)!=rule["block"] or template_of(dm,name)!=rule["template"] for dm,bl in group["idents"]): return
  observed={w for w,n in zip(widths,group["per_step"],strict=True) if n}
  if len(observed)!=1 or not all(observed): return
  w,=observed
  count=verify_counts(widths,group["per_step"],w)
  if len(set(count))!=1 or not count[0]: return
  tiles=-(-w*used//rule["columns"])
  matches=[c for c in cells if c["experts"] and c["format"]==rule["format"] and
           (tiles+c["experts"])*-(-c["n"]//rule["rows"])==x]
  if matches and sum(c["count"] for c in matches)==count[0]: return matches,count[0],w


def verify_counts(widths, launches, columns):
  """A template width can be rare. Only count it if every launch is on a step of that width."""
  if any(n and w!=columns for w,n in zip(widths,launches,strict=True)): return []
  return [n for w,n in zip(widths,launches,strict=True) if w==columns]


def each_pass(p:dict[str, list[int]] | None, per:dict[str, list[int]], f:list[int]) -> bool:
  """Launches in both passes (p: by the trace's pass), one count a forward in each (per: its forwards) and over both (f)."""
  mode = lambda xs, ys: statistics.mode([x / y for x, y in zip(xs, ys) if y] or [0])  # noqa: E731
  return bool(p) and all(sum(p[q]) for q in per) and len({mode(p[q], per[q]) for q in per} | {mode([sum(x) for x in zip(*p.values())], f)}) == 1


def join(gs:dict[tuple, dict[str, Any]], by_phase:dict[str, list[dict[str, Any]]], rows:list[dict[str, Any]], steps:int,
         forwards:dict[str, list[tuple[int, list[int]]]], cols:dict[str, int], why:dict[tuple, str] | None = None,
         facts:dict[str, dict[str, Any]] | None = None, by_count:dict[tuple, list[str]] | None = None) -> dict[tuple, tuple[list[dict[str, Any]], int]]:
  """Each matmul or tensor_read group's cells and launches per forward (see the module). forwards: per phase, (columns, its forwards each step) for
  each column regime it runs: the verify at k + 1; the draft head's passes at one column and its catch-up at more (decode row).
  A group's unit (groups: what its template and launch shape state) narrows the cells to its format, its rows per block
  and op, and the regimes to its columns. A row's `formats` keeps only those, its `k_fact` only a K equal to that header fact
  (facts: per phase, data/min_memory.json names), `k_from_grid` only a K whose ceil(K / per_block) is that grid axis, and
  `rows_from_grid` N off a grid axis less a pad; a template `reads_if`: only a launch whose template says it reads one. why,
  by_count (given, filled): each group unjoined, why; a join chosen by count among cells of one shape, those classes."""
  taken: set[tuple[int, int]] = set()
  out: dict[tuple, tuple[list[dict[str, Any]], int]] = {}
  fam = lambda f: (formats.row(f) or {}).get("family")  # noqa: E731
  said: dict[tuple, str] = {}
  while True:
    done = False
    for key in sorted(k for k in gs if (sr := shape_of(k[1], rows)) and sr["op"] in JOINED and k not in out):
      sr, phase, hits, u = shape_of(key[1], rows), key[0], [], gs[key].get("unit") or {}
      tpl, op = u.get("tensors_per_launch", max(sr.get("tensors_per_launch", [1]))), u.get("op") or sr["op"]
      kf, kg = ((facts or {}).get(phase) or {}).get(sr.get("k_fact")), sr.get("k_from_grid")
      fits = lambda x, c: (x["format"] == u["format"] if u.get("format") else fam(x["format"]) in sr["format_families"]) \
        and x["format"] in sr.get("formats", [x["format"]]) and (not sr.get("k_fact") or x["k"] == kf) \
        and x["k"] == sr.get("weight_k", x["k"]) \
        and (not kg or -(-x["k"] // kg["per_block"]) == key[2 + kg["axis"]])  # noqa: E731
      gate = (sr.get("template") or {}).get("reads_if")
      reasons = [] if not gate or u.get("reads") else [("its template says it reads no tensor" if u.get("reads") is False else
                                                         "its template (reads_if) is not in the trace: no demangled name") + f" ({gate['why']})"]
      if binding_error := sr.get("matrix_binding_error"):
        reasons.append(binding_error)
      regimes = forwards[phase]
      if (counts := gs[key].get("width_counts")) is not None:
        if not counts or len(set(counts)) != 1 or not counts[0] or sum(counts) != sum(gs[key]["per_step"]):
          reasons.append("conflicting widths or unequal launches per traced pass at the manifest width")
        regimes = [(u["columns"], [1] * len(counts))]
      for c, f, *both in [] if reasons else (r for r in regimes if len(r) < 3 or not hits):  # a regime with a third item: a last resort, only when no other joined
        if both and both[0] != "last" and not each_pass(gs[key].get("passes"), both[0], f):
          reasons.append("not the same launches a forward in its draft passes and its catch-ups (the trace's passes)")
          continue
        if u.get("columns") and u["columns"] != c:
          reasons.append(f"its template runs {u['columns']} columns, the phase {c}")
          continue
        if not u.get("rows_per_block") and not sr.get("n") and "rows_per_block" not in sr and (sr.get("template") or {}).get("rows_per_block"):
          reasons.append("its rows per block are a template argument and the trace gives no demangled name")
          continue
        rows_out = {key[2] * r for r in u["rows_per_block"]} if u.get("rows_per_block") else \
          {key[2 + g["axis"]] - p for p in g["minus"]} if (g := sr.get("rows_from_grid")) else tb.out_rows(sr, key[2:5], c)
        near = [x for x in by_phase[phase] if (id(x), c) not in taken and (x["experts"] > 0) == (op == "expert_matmul") and x["n"] in rows_out
                and x.get("taps", False) == sr.get("reads_taps", False)]
        cand = [x for x in near if fits(x, c) and x["k"] >= sr.get("min_k", 0) and c >= (sr.get("min_cols") or {}).get(x["format"], 0 if "min_cols" not in sr else math.inf)]
        per = counts or [x / y for x, y in zip(gs[key]["per_step"], f) if y]  # launches a forward
        w = statistics.mode(per) if per else 0  # the most common: a step the cut shortens does not unjoin it
        what = f"{'expert ' if op == 'expert_matmul' else ''}tensors of N {'/'.join(map(str, sorted(rows_out)))}" + (f" {u['format']}" if u.get("format") else "")
        if not cand:
          reasons.append(f"no header {what} at {c} columns" + (f" (of that N: {', '.join(sorted({x['class'] + ':' + x['format'] for x in near}))})" if near else ""))
          continue
        if abs(w - round(w)) > 0.05 or round(w) < 1:
          reasons.append(f"{w:g} launches a forward, not a whole count")
          continue
        if len(cand) > SUBSET_MAX:
          reasons.append(f"{len(cand)} candidate cells, more than {SUBSET_MAX}")
          continue
        w = round(w)  # a fused launch: the whole set, its count between w and tpl x w; else the subsets that sum to w
        got = ([(cand, w, c)] if w <= sum(x["count"] for x in cand) <= tpl * w else []) if tpl > 1 else \
          [(list(h), w, c) for m in range(1, len(cand) + 1) for h in itertools.combinations(cand, m) if sum(x["count"] for x in h) == w]
        if not got:
          below = max(((sum(x["count"] for x in h), h) for m in range(1, len(cand) + 1) for h in itertools.combinations(cand, m) if sum(x["count"] for x in h) < w),
                      key=lambda x: x[0], default=None) if tpl == 1 else None
          reasons.append(f"{w} launches a forward; no subset of the {what} sums to it (counts x applications: "
                         + ", ".join(f"{x['class']} {x['count']}" for x in cand) + ")"
                         + (f"; the most a subset reaches below it is {below[0]} ({'+'.join(x['class'] for x in below[1])}), {w - below[0]} launches a forward of no "
                            "header tensor of that size (measured: no tensor; why is not read here)" if below else ""))
        hits += got
      hits = list({(tuple(map(id, h[0])), h[1], h[2]): h for h in hits}.values())  # two regimes of one width giving one join are one way
      if len(hits) == 1:
        out[key], shape = hits[0], lambda x: (x["k"], x["n"], x["format"], x["experts"])  # noqa: E731
        if by_count is not None and (same := {x["class"] for x in by_phase[phase] if shape(x) in {shape(y) for y in hits[0][0]}}) - {x["class"] for x in hits[0][0]}:
          by_count[key] = sorted(same)
        taken |= {(id(x), hits[0][2]) for x in hits[0][0]}  # a tensor one group reads at a column count
        done = True
      else:
        said[key] = (f"{len(hits)} ways to join it (" + "; ".join("+".join(x["class"] for x in h[0]) for h in hits[:3]) + ")") if hits else "; ".join(reasons) or "no column regime"
    if not done:
      if why is not None:
        why.update({k: v for k, v in said.items() if k not in out})
      return out


# --- bytes, limit, coverage -------------------------------------------------------------------------------------------

def bytes_of(op:str, joined:tuple | None, sr:dict[str, Any] | None, launches:float, cols:int, depth:int | None, kv:dict[str, Any]) -> dict[str, Any]:
  """Bytes a step's launches of this group move (see the module), labelled."""
  if op in MATMUL and joined:
    cs, w, cols = joined  # the columns the join found it at
    fwd = launches / w  # forwards a step
    act = formats.elem_bytes(sr["act"]) if sr.get("act") else None
    io = None if act is None else sum(x["count"] * (x["k"] + x["n"]) for x in cs) * cols * act * fwd
    if op == "matmul":
      return derived(sum(x["bytes"] for x in cs) * fwd + (io or 0), "(joined weight bytes + (K + N) x columns x act bytes each) x forwards a step",
                     {"tensors": [x["class"] for x in cs], "columns": cols, "act": sr.get("act"), "forwards_a_step": fwd})
    used, n_exp = kv.get("experts_used"), max(x["experts"] for x in cs)
    if not used:
      return unknown("the header's expert_used_count")
    hi, lo = min(n_exp, used * cols), min(n_exp, used)
    per = sum(x["bytes"] / x["experts"] for x in cs) * fwd
    if (reach := (kv.get("reached") or {}).get(cols)) is not None:
      f, i = f"weight bytes / experts x the distinct experts a launch of these columns reads, {'measured over that many consecutive prefill tokens (routing_profile.consecutive' if kv.get('reach_measured') else 'from per-token hotness, tokens independent (routing_profile.reached'}, the visits' mean) + activations", {"reached": reach, "columns": cols, "forwards_a_step": fwd}
      return derived(per * reach + (io or 0), f, i) if kv.get("reach_measured") else estimate(per * reach + (io or 0), f, "a profile's distinct experts over consecutive tokens (boltbeam routing from an adapter whose source is in text order)", inputs=i)
    return {**derived(per * lo + (io or 0), "weight bytes / experts x experts_used + activations: a lower bound (every column reads experts_used distinct experts, so "
                      "a forward at least that many; at most experts_used x columns, the range's high end)", {"experts_used": used, "columns": cols, "forwards_a_step": fwd}), "bound": "lower",
            "range": [per * lo + (io or 0), per * hi + (io or 0)], "test": "the routing counts (distinct experts a launch reads per step)"}
  if op == "tensor_read" and joined and (rule := (sr or {}).get("bytes")):
    (cs, w, cols), term = joined, lambda x, t: sum(v * {"k": x["k"], "n": x["n"], "kn": x["k"] * x["n"]}[q] for q, v in (t or {}).items())  # noqa: E731
    fwd, io = launches / w, sum(x["count"] * (term(x, rule.get("per_column")) * cols + term(x, rule.get("per_launch"))) for x in cs) * formats.elem_bytes(rule["elem"]) * launches / w
    return derived(sum(x["bytes"] for x in cs) * fwd + io, "(joined tensor bytes + the row's elements a launch (per_column x columns + per_launch, in K, N, "
                   "K x N of each tensor) x elem bytes) x forwards a step" + (f": {rule['bound']}" if rule.get("bound") else ""),
                   {"tensors": [x["class"] for x in cs], "columns": cols, "rule": {q: rule[q] for q in ("elem", "per_column", "per_launch") if q in rule}, "forwards_a_step": fwd}) | ({"bound": "lower"} if rule.get("bound") else {})
  if op == "attention":
    u, (h, k_len, v_len, kw, vw) = kv.get("unit") or {}, kv.get("heads") or [None] * 5
    (k_len, v_len), (fk, fv) = (kw or k_len, vw or v_len) if u.get("window") else (k_len, v_len), u.get("kv_formats") or [kv.get("kv_type")] * 2   # a windowed layer's own (_swa) lengths when stated
    if u.get("layer_why") or not (h and k_len and v_len and fk and fv and depth):
      return unknown(u.get("layer_why") or "the phase header's KV heads and key/value lengths and the KV formats (the launch's template, else --kv-type)")
    cb, cells = h * (k_len * formats.elem_bytes(fk) + v_len * formats.elem_bytes(fv)), min(depth, u.get("window") or depth, kv.get("selection") or depth)
    return estimate(cells * cb * launches, "KV cells read (a windowed layer's window, else the depth; the selection when sparse) x bytes a cell (kv_heads x (key x K format + value x V "
                    "format): the formats the launch's template states, else --kv-type) x launches", "the cells each launch reads (the engine's sparse selection at this depth)",
                    inputs={"cells": cells, "cell_bytes": cb, "kv_formats": [fk, fv], "layer": u.get("layer") or "every layer the context"})
  u = kv.get("unit") or {}
  if op == "convert" and u.get("elements") and None not in (eb := [formats.elem_bytes(f) for f in u["moves"]]):
    (lo, hi), per = u["elements"], sum(eb)
    b = lambda n: None if n is None else (n * per + u["index_rows"] * u["index_bytes"]) * launches  # noqa: E731
    f, i = "(elements a launch from its grid and block (the row's `elements` rule) x (read + write bytes an element) + ids) x launches", {"elements": u["elements"], "formats": u["moves"], "launches": launches}
    s = {"structure": True} if u.get("structure") else {}   # a copy only another kernel reads: reported, kept out of the floor (launch_limits)
    return {**derived(b(lo), f, i), **s} if lo == hi else {**derived(b(lo), f + ": a lower bound, the last block of a row partly idle", i), "bound": "lower", "range": [b(lo), b(hi)],
                                                          "test": "the graph's tensor sizes (the row length; an axis at the launch cap loops)", **s}
  rec = kv.get("recurrent") or {}
  if op == "recurrent_state" and all(rec.get(q) for q in ("state", "groups", "rank", "inner")):
    st, act = formats.elem_bytes(sr["state"]), formats.elem_bytes(sr["act"])
    state = rec["rank"] * rec["state"] * (rec["inner"] // rec["rank"]) * st  # one layer's state: rank heads x state x value length
    io = cols * (2 * rec["groups"] * rec["state"] + 2 * rec["inner"] + 2 * rec["rank"]) * act  # q, k, v, out, gate, beta a column
    return estimate((2 * state + io) * launches, "(state read + one state write + columns x (q, k, v, out, gate, beta)) x launches",
                    "the engine's snapshot flag (keep_rs writes a state a column, up to the columns): the measured time at this limit",
                    inputs={**rec, "columns": cols, "state_bytes": state}, range=[(2 * state + io) * launches, ((1 + cols) * state + io) * launches])
  return unknown("a join of this group to the header's tensors (a shapes row for its kernel)" if op in MATMUL else
                 "the shapes this kernel reads and writes (the engine's graph), not in the trace or the header")


def region_covers(engine:str, name:str) -> str | None:
  """Why the region search (the only search since 2026-11-21) does not cover a kernel of this engine, or None. From
  data/region.json alone: the engine's row, a generator row with a generate action, the kernel among the engine's
  graph-op kernels (engines.<E>.graph_ops.kernels)."""
  path = DATA / "region.json"
  if not path.is_file():
    return "region search: not in this build (no data/region.json)"
  rows = json.loads(path.read_text())
  row = gc.region_engine(rows.get("engines") or {}, engine)
  if not row:
    return f"region search: data/region.json has no engines row for {engine}"
  if not any(g.get("generate") for g in (rows.get("region_generators") or {}).values()):
    return "region search: no generator row with a generate action (data/region.json region_generators)"
  if not gc.ops_of(row.get("graph_ops", {}), name):
    return f"region search: {name} is no graph op's kernel in data/region.json engines.{engine}.graph_ops"
  return None


def coverage(op:str, name:str, joined:tuple | None, m:int, engine:str, ctx:dict[str, Any]) -> dict[str, Any]:
  """search_can_propose (whether the region search covers the row: region_covers, for the engine that ran), check (a
  reference) and install_path (data/engine_patches.json). m is the columns a launch takes (the row's pass)."""
  from boltbeam.search import fusion_space
  cs = joined[0] if joined else []
  fmts, check = sorted({x["format"] for x in cs}), []
  miss = [why] if (why := region_covers(ctx.get("provider", engine), name)) else []
  if op in MATMUL:
    miss += [f"format: {r}" for f in fmts if (r := formats.refusal("search", f, op=op))] or ([] if fmts else ["format: unknown (not joined to the header)"])
    check += [f"reference: {r}" for f in fmts if (r := formats.refusal("reference", f))] + \
      [f"search check pending: {st[1]}" for f in fmts if (st := formats.status("search", f, op=op))[0] == "pending"]
  elif op != "attention":
    kinds = fusion_space.graph().get("kinds") or {}
    ops = kinds.get(kind := kind_of({"kernel": name})) or []
    if isinstance(ops, dict):
      refs = ops.keys() & gc.ops_of(gc.graph_ops(ctx.get("provider", engine)), name).keys()
      check.extend(ops[key]["reference"] for key in sorted(refs))
      ops = []
    miss += [] if check else [f"graph node: no data/decode_graph.json node for kind '{kind}'"] if not ops else \
      [f"check: no reference for {', '.join(ops)}"] if not set(ops) & set(fusion_space.REFERENCE_OPS) else []
  from boltbeam.workflow import mods
  inst = (mods.pointer().get("install_paths") or {}).get(engine)
  return {"search_can_propose": not miss, "missing": miss, "check": check or ["a reference exists" if op in MATMUL and fmts else "n/a"],
          "install_path": {"status": inst["status"], "mod": inst["mod"], "switch": next((mods.switch(m) for m in mods.named(engine, inst["mod"])), None),
                           "missing": inst["missing"], "evidence": inst["evidence"]} if inst else
          {"status": "none", "missing": f"an install path for {engine} (data/engine_patches.json install_paths)"}}


# --- the ledger ---------------------------------------------------------------------------------------------------

def launch_cost(rows:list[tuple[float, float, float]], bw:float | None) -> dict[str, Any]:
  """t0, us a launch: per group with derived bytes (launches, ms, bytes a step; a lower bound of bytes only raises its
  term) its exclusive ms less bytes / bandwidth, a launch; the smallest above 0 over them (one group shows it reachable)."""
  t = sorted(x for n, ms, by in rows if n and bw and (x := (ms - by / (bw * 1e9) * 1e3) / n * 1e3) > 0)
  return estimate(t[0], "min over the capture's byte-bound groups of (ms - bytes / bandwidth) / launches, us", "a kernel that "
                  "loads its weights before the PDL wait and shows a smaller fixed cost", spread=[t[0], statistics.median(t), t[-1]], groups=len(t)) \
    if t else unknown("a byte-bound group (derived bytes) in the capture")


def type_floors(gs:dict[tuple, dict[str, Any]]) -> dict[str, float]:
  """Per kernel name, the p10 of its launches' exclusive time (us) over the capture: what a launch of that kernel is charged
  at least, like with like against a row's exclusive time (a lone launch's duration is not: under PDL overlap a launch's
  wait is charged upstream, so lone durations ran above the rows' exclusive time, roofline review 11-24)."""
  by: dict[str, list[float]] = collections.defaultdict(list)
  for key, r in gs.items():
    by[key[1]] += r["ex_us"]
  return {n: statistics.quantiles(xs, n=10)[0] if len(xs) >= 10 else min(xs) for n, xs in by.items() if xs}


def work_ms(op:str | None, joined:tuple | None, launches:float, used:int | None, target:dict[str, Any]) -> dict[str, Any]:
  """A joined matmul's work a step / the target's matrix rate for its weights' dot class (formats.json dot_classes; else
  bf16 for a float format, int8 for a quantized one)."""
  rates = target.get("matrix_tflops") or {}
  rate = lambda f: rates.get((((formats.row(f) or {}).get("capability") or {}).get("dot_classes") or DOT_DEFAULT[(formats.row(f) or {}).get("family") == "float"])[0])  # noqa: E731
  if op not in MATMUL or not joined or not all(rate(x["format"]) for x in joined[0]) or (op == "expert_matmul" and not used):
    return unknown("the row's work (a join to the header's tensors) and the target's matrix rate for its format")
  cs, w, cols = joined
  ms = sum(2 * x["k"] * x["n"] * x["count"] * cols * (used if x["experts"] else 1) / (rate(x["format"]) * 1e12) for x in cs) * 1e3 * launches / w
  return estimate(ms, "2 x K x N x columns (x experts_used) x forwards a step / the matrix rate of the format's dot class (a format with no dot_classes row: "
                  "the default, bf16 for a float format, int8 for a quantized one)", "the kernel's issue rate (ncu)")


def launch_limits(launches:float, ms:float, se:float | None, lim:dict[str, Any], t0:dict[str, Any], own_us:float | None, empty_us:float | None, work:dict[str, Any],
                  z:float, moves:bool = False, hi_ms:Any = False, structure:bool = False) -> dict[str, Any]:
  """The row's limits (see the module), its floor = the max of the limits its time does not refute, with the binding one
  named; floor_low (the empty kernel's launch floor in place of the kernel's own) and bytes_only (bytes / bandwidth, else
  the empty-kernel launch floor). A limit above the row's time by more than z standard errors (se: the time's) is refuted
  by the measurement: dropped from the max and named in `refuted` (its inputs are wrong). A kernel with no exclusive
  launch time takes the empty kernel's floor. moves: a row whose op moves bytes (kernel_registry.json byte_moving_ops): with
  its bytes unknown, or a range whose high end (hi_ms: bytes / bandwidth, None unbounded; False: no range) outweighs its
  launch term, the launch floor is only a lower bound and the binding is 'bytes U', never launch. structure: the row's
  bytes are a copy only another kernel reads (an f16 copy of a quantized cache; its elements rule's `structure`): they
  are reported (structure_ms) but kept out of the floor, which is its launches at the empty kernel's floor, binding
  'structure', so its time stays a gap."""
  if structure:
    lim, own_us, moves, kept = unknown("structure bytes: kept out of the floor (structure_ms)"), empty_us, False, lim
  lb, test, own_us = lim["value"], "the row run alone at its limit (a region timer)", own_us if own_us is not None else empty_us
  cand = {"bandwidth": lb, "launch_bytes": None if lb is None or t0["value"] is None else launches * t0["value"] / 1e3 + lb,
          "launch_count": None if lb is not None or own_us is None else launches * own_us / 1e3, "compute": work["value"]}
  over = lambda v: v is not None and v - ms > z * (se or 0.0)  # noqa: E731
  refuted = {k: v for k, v in cand.items() if over(v)}
  cand = {k: None if k in refuted else v for k, v in cand.items()}
  low = {**cand, "launch_count": None if lb is not None or empty_us is None or over(launches * empty_us / 1e3) else launches * empty_us / 1e3}
  pick = lambda c: max(((v, k) for k, v in c.items() if v is not None), default=(None, None))  # noqa: E731
  (hi, k), (lo, _) = pick(cand), pick(low)
  lo = None if hi is None or lo is None else min(lo, hi)  # the range's low end: an exclusive per-kernel floor can sit under the empty kernel's
  bind = None if k is None else "launch" if k == "launch_count" or (k == "launch_bytes" and launches * t0["value"] / 1e3 > lb) else "bandwidth" if k == "launch_bytes" else k
  if moves and bind == "launch" and (k == "launch_count" or hi_ms is None or (hi_ms is not False and hi_ms > launches * t0["value"] / 1e3)):
    bind = "bytes U"
  bind = "structure" if structure and bind else bind
  e = lambda v, f, **kw: estimate(v, f, test, **kw) if v is not None else unknown("bytes or a lone launch of the row's kernel")  # noqa: E731
  bo = lb if lb is not None and "bandwidth" not in refuted else None if empty_us is None or lb is not None else launches * empty_us / 1e3
  return {"bandwidth_ms": lim, "launch_bytes_ms": e(cand["launch_bytes"], "launches x t0 + bytes / bandwidth"), "compute_ms": work,
          "launch_count_ms": e(cand["launch_count"], "launches x the kernel's p10 exclusive time a launch (a row with no bytes)"),
          "floor_ms": {**e(hi, "max of the row's unrefuted limits"), "binding": bind, "refuted": [[k, v] for k, v in refuted.items()],
                       "launch_part_ms": hi if k == "launch_count" else hi - lb if k == "launch_bytes" else 0.0},  # the floor's launch-count term: no bytes behind it
          "floor_low_ms": e(lo, "max of the unrefuted limits, the empty kernel's launch floor for a row with no bytes"),
          "bytes_only_ms": e(bo, "bytes / bandwidth (unrefuted), else launches x the empty kernel's floor"), **({"structure_ms": kept} if structure else {})}


def ledger(captures:list[dict[str, Any]], *, main:dict[str, Any], draft:dict[str, Any] | None, engine:str | list[str], vendor:str | None,
           target:dict[str, Any], k:int, kv_type:str | None = None, selection:dict[str, int] | None = None, lowering:Any = None,
           manifest:dict[str, Any] | None = None, routing:dict[str, Any] | None = None) -> dict[str, Any]:
  """The record (boltbeam.kernel_ledger.v1). captures: {cap, depth, untraced_ms?, counters?}, shallowest first; ranked at the last.
  selection: the KV cells a phase's attention launch reads when it is sparse ({"verify": cells}); a phase not named reads all.
  manifest: the kernel manifest the engine ran with (its kernels joined by what each entry computes, manifest_rows).
  routing: the model's measured routing profile (roofline/routing_profile): expert bytes from the experts a forward
  reaches under it (derived), not the experts_used x columns upper estimate."""
  eng, rows_t = tb.engine_keys(engine)[-1], shape_rows(engine, target.get("id"), manifest_rows(manifest,engine,main))
  apps, apps_words = applications(main, engine)
  vocab = vocab_of(main)
  if not vocab:
    return {"schema": SCHEMA, "refused": "the main header has no output layer (lm_head) to find the steps by"}
  bw = measured(target["memory_bandwidth_gbs"], target.get("bandwidth_source") or f"{target['id']} memory_bandwidth_gbs (roofline/limit.targets)") if target.get("memory_bandwidth_gbs") else \
    unknown("the target's measured read bandwidth (cuda_bandwidth)")
  k = (row_d := draft_row(tb.decode_row(engine) or {}, draft, k)).get("block", k)  # the engine clamps the asked draft count to what a block yields (common/speculative.cpp:1084): the verify's width
  cols = {"verify": k + 1, "draft": row_d.get("draft_columns", 1)}
  anchor=row_d.get("anchor_product")
  by_phase = {"verify": cells(main, "main", apps), "draft": cells(draft_matrices(draft,row_d), "draft", applications(draft, engine)[0]) if draft else []}
  fused=fused_weight_classes(manifest,engine,by_phase["verify"])
  if draft and not any(x["role"] == "lm_head" for x in by_phase["draft"]):  # a draft file with no output layer reads the target's
    by_phase["draft"] += [{**x, "file": "main"} for x in by_phase["verify"] if x["role"] == "lm_head"]
  heads = {ph: [fact(h, x) for x in ("kv_heads", "key_len", "value_len", "key_len_window", "value_len_window")] for ph, h in (("verify", main), ("draft", draft or main))}  # a phase's own header
  visits = {ph: attention_visits(h, engine, f) for ph, h, f in (("verify", main, "main"), ("draft", draft or main, "draft" if draft else "embedded")) if h}  # each attention launch's layer type (layers_of)
  kv = {"experts_used": fact(main, "experts_used"), "kv_type": kv_type, "recurrent": {q: fact(main, q) for q in ("state", "groups", "rank", "inner")}}
  if routing:
    from boltbeam.roofline import routing_profile as rp
    got = rp.consecutive(routing, k + 1)  # a verify's k + 1 columns: measured over consecutive tokens, else independent tokens
    kv["reach_measured"], kv["reached"] = got is not None, {k + 1: statistics.fmean(got or rp.reached(routing, k + 1, visits=True))}  # a launch: a visit
  facts = {ph: {q: fact(h, q) for q in {r["k_fact"] for r in rows_t if r.get("k_fact")}} for ph, h in (("verify", main), ("draft", draft)) if h}  # a tensor_read row's K
  selection = selection or {}
  ctx = {"kv_type": kv_type, "provider": tb.engine_keys(engine)[0]}   # the engine that ran: a fork, not its root
  depths, rows = [], {}
  for c in captures:
    cap, depth = c["cap"], c.get("depth")
    got = groups(cap, engine=engine, vendor=vendor, vocab=vocab, rows=rows_t, cols=k + 1, used=kv["experts_used"], visits=visits)
    if "refused" in got:
      return {"schema": SCHEMA, "refused": f"{cap['source']}: {got['refused']}"}
    n, gs, d = got["steps"], got["groups"], str(depth)
    if "step_slice" in c:
      c["step_slice"].update(launches=got["launch_slice"],widths=got["widths"])
    src = f"{cap['source']}: {n} steps, traced"
    catchups = (row_d.get("draft_forwards") or {}).get("per_main_forward", 0)  # a catch-up pass a verify, with no output layer of its own
    unjoined: dict[tuple, str] = {}
    both = [(k + 1, [d + catchups for d in got["drafts"]], {"draft": got["drafts"], "catch-up": [catchups] * n})] if cols["draft"] == k + 1 and catchups else []  # a pass and a catch-up of one width
    ws = got["widths"] if collections.Counter(got["widths"]).most_common(1)[0][0] == k + 1 else []  # the width row read the verify's own width on most steps
    wide = [(w, [int(x == w) for x in ws], "last") for w in sorted({x for x in ws if x and x != k + 1})]  # verifies of another width: a last resort
    tied = join(gs, by_phase, rows_t, n, {"verify": [(k + 1, [1] * n), *wide], "draft": [(cols["draft"], got["drafts"]), (k + 1, [catchups] * n), *both]}, cols, unjoined, facts, by_count := {})
    if "dispatch" in cap: bind_dense(gs,cap["dispatch"].get("direct",{}),by_phase,rows_t,tied,unjoined,by_count)
    lone = [(statistics.fmean(r["lone"]), key) for key, r in gs.items() if r["lone"] and r["launches"] >= n]
    if anchor:
      lo,hi=got["launch_slice"]
      for key,g in gs.items():
        if key[:2]==("draft",anchor["product"]) and key not in tied and (p:=anchor_products(draft,anchor,cap["kernels"][lo:hi],g)) and tuple(key[2:5])==(p["n"],1,1):
          g["dynamic_product"]=p
    for _,provider in tb.registry_engines(tb._table("kernel_registry.json"),engine):
      for row in provider.get("rows",[]):
        rule=row.get("expert_tiles")
        if not rule or rule["target"]!=target.get("id"): continue
        for key,g in gs.items():
          if key in tied or key[1]!=rule["symbol"]: continue
          match=expert_tile_join(rule,key,g,got["widths"],by_phase["verify"],kv["experts_used"],target.get("compute_units"))
          if match and not any(w==match[2] and any(a is b for a in cs for b in match[0]) for cs,_,w in tied.values()):
            tied[key]=match
    fl = estimate(min(lone)[0], "the cheapest group's mean duration over its launches no other launch overlaps, us", "an empty kernel launched in the same graph",
                  inputs={"group": list(min(lone)[1])}) if lone else unknown("a group of a launch a step no other launch overlaps")
    pre = {}
    for key, r in gs.items():
      sr = shape_of(key[1], rows_t) or {}
      op = "expert_matmul" if r["family"] == "expert_mmq" else (r.get("unit") or {}).get("op") or sr.get("op")
      if r.get("dynamic_product"): op = "matmul"
      pre[key] = (sr, op, bytes_of(op, tied.get(key), sr, r["launches"] / n, cols[key[0]], depth, {**kv, "selection": selection.get(key[0]), "reached": kv.get("reached") if key[0] == "verify" else None, "heads": heads[key[0]], "unit": r.get("unit") or {}}))
      if (p:=r.get("dynamic_product")) and "batch" in p:
        k0,n0,c0 = p["k"],p["n"],p["columns"]
        traffic = (k0*n0+k0*c0+n0*c0)*math.prod(p["batch"])*formats.elem_bytes(p["format"])
        pre[key] = sr,op,estimate(traffic*r["launches"]/n,"one logical read per operand and one output write per observed dense product","profile cache reuse and split launches")
    t0 = launch_cost([(gs[q]["launches"] / n, sum(gs[q]["excl"]) / n, by["value"]) for q, (_, op, by) in pre.items() if by["label"] == "derived" and op not in BYTE_MOVING_OPS], bw["value"])   # the groups it fit before convert rows had bytes: t0 unmoved
    own = type_floors(gs)
    for key, r in gs.items():
      sr, op, by = pre[key]
      ms, launches, sd = sum(r["excl"]) / n, r["launches"] / n, statistics.stdev(r["excl"]) if n > 1 else None
      lim = (estimate if by["label"] == "estimate" else derived)(by["value"] / (bw["value"] * 1e9) * 1e3, "bytes / bandwidth",
                                                                   **({"test": by["test"]} if by["label"] == "estimate" else {"inputs": ["bytes", "bandwidth"]})) \
        if by["value"] is not None and bw["value"] else unknown(by.get("test") or "the target's bandwidth")
      dist = {**lim, "value": None if lim["value"] is None else ms - lim["value"], "formula": "time - limit"}
      floor = estimate(None if fl["value"] is None else launches * fl["value"] / 1e3, "launches x launch floor (a lower bound)", fl["test"])
      cs = (tied.get(key) or ([],))[0]
      u = {q: v for q, v in (r.get("unit") or {}).items() if v not in (None, "")}
      row = rows.setdefault(key, {"phase": key[0], "kernel": key[1], "grid": list(key[2:5]), "family": r["family"], "op": op or "none (no shapes row)", "depths": {},
                                  **({"unit": u} if u else {}), **({"output_layer": True} if r.get("output_layer") else {})})
      row["serves"] = {"tensors": [{"class": x["class"], "format": x["format"], "count": x["count"], "file": x["file"], "bytes": x["bytes"]} for x in cs], "role": sorted({x["role"] for x in cs})} \
        if cs else ("unattributed" if op in MATMUL or r["family"] == "other" else {"family": r["family"]})
      if key[0]=="verify" and key[1] in fused: row["fused_weight_classes"]=fused[key[1]]
      if cs and op in MATMUL:   # the joined shapes (K x N), each with its launches a forward: count = the header's tensors x applications
        row["shapes"] = [{"class": x["class"], "format": x["format"], "k": x["k"], "n": x["n"], "experts": x["experts"], "a_forward": x["count"], "tensors": x.get("tensors", x["count"])} for x in cs]
      if p:=r.get("dynamic_product"):
        row.setdefault("dynamic_products",{})[d]=p
      elif op in MATMUL and not cs:
        row.setdefault("unjoined", {})[d] = unjoined.get(key) or "no shapes row for its kernel"
      if key in by_count:   # chosen by count among cells of one shape: which of them it reads is not proven
        row.setdefault("join_by_count", {})[d] = by_count[key]
      if "witnesses" in r: row["witnesses"] = r["witnesses"]
      row["depths"][d] = {"launches": measured(launches, src), "time_ms": {**measured(ms, src), "step_sd": sd}, "summed_ms": measured(r["dur"] / n, src),
                          "launch_gap_ms": measured(r["gap"] / n, src), "bytes": by, "limit_ms": lim, "distance_ms": dist, "floor_ms": floor,
                          "limits": launch_limits(launches, ms, None if sd is None else sd / math.sqrt(n), lim, t0, own.get(key[1]), fl["value"],
                                                  work_ms(op, tied.get(key), launches, kv["experts_used"], target), Z, op in BYTE_MOVING_OPS,
                                                  (None if by["range"][1] is None else by["range"][1] / (bw["value"] * 1e9) * 1e3) if by.get("range") and bw["value"] else False, bool(by.get("structure"))),
                          "above_floor_ms": {**floor, "value": None if floor["value"] is None else ms - floor["value"], "formula": "time - floor: an upper bound"},
                          **critical(r, n, got["typical_gap_ns"], dist["value"] if dist["value"] is not None else None if floor["value"] is None else ms - floor["value"]),
                          "coverage": coverage(op, key[1], tied.get(key), (tied.get(key) or (0, 0, cols[key[0]]))[2], eng, {**ctx, "selection": selection.get(key[0])}),
                          "identities": [{"demangled": dm, **({"dispatch":sorted(q["dispatch"])} if "dispatch" in q else {}), "block": "x".join(map(str, bl)), "launches": measured(q["n"] / n, src), "time_ms": measured(q["ms"] / n, src),
                                          "summed_ms": measured(q["dur"] / n, src), "us_mean": measured(q["dur"] / q["n"] * 1e3, f"{src}: mean duration a launch (not exclusive)"),
                                          "per_step": measured([min(q["per_step"]), statistics.median(q["per_step"]), max(q["per_step"])], f"{src}: launches a step, min, median, max")}
                                         for (dm, bl), q in sorted(r["idents"].items(), key=lambda x: -x[1]["ms"])]}
    depths.append({**one_depth(c, got, rows, d, fl, bw, src, row_d, k, by_phase["verify"]), "launch_cost_us": t0})
  return {**finish(depths, rows, captures, eng, vendor, target, cols), "applications": apps_words}


def one_depth(c:dict[str, Any], got:dict[str, Any], rows:dict[tuple, Any], d:str, fl:dict[str, Any], bw:dict[str, Any], src:str,
              row_d:dict[str, Any], k:int, main_cells:list[dict[str, Any]]) -> dict[str, Any]:
  """A depth's totals and checks."""
  n, cap = got["steps"], c["cap"]
  here = [r for r in rows.values() if d in r["depths"]]
  t = lambda pick, q="time_ms": sum(r["depths"][d][q]["value"] or 0.0 for r in here if pick(r))  # noqa: E731
  se = lambda xs: statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else None  # noqa: E731
  band = lambda xs, what: {**(measured(v, f"{src}: standard error of {what}") if (v := se(xs)) is not None else unknown("a capture of at least two steps")), "n": n}  # noqa: E731
  step, union, idle, copy = (statistics.fmean(got[q]) for q in ("wall", "union", "idle", "copy"))
  mat = [sum(gr["excl"][s] for key, gr in got["groups"].items() if (rows[key]["op"] in MATMUL)) for s in range(n)]
  def unresolved(r): return r["op"] in MATMUL and r["serves"]=="unattributed" and d not in r.get("dynamic_products",{})
  loose = t(unresolved)
  fused={name for r in here for name in r.get("fused_weight_classes",[])}
  evidence = dispatch_evidence(cap,here,d,got) if "dispatch" in cap else {}
  if evidence:
    dispatch = evidence["dispatch"]
    expected = sum(x["tensors"] for x in main_cells if x["n"]>1)
    if dispatch["matrix_counts"].get("main")== (expected,expected):
      fused.update(t["matrix"] for t in dispatch["operands"] if t["file"]=="main" and t["matrix"])
  never = sorted({x["class"] for x in main_cells if x["n"] > 1} - fused - {s["class"] for r in here if isinstance(r["serves"], dict) for s in r["serves"].get("tensors", []) if s["file"] == "main"})
  below = [f"{r['phase']} {r['kernel']} {r['grid'][0]}: {x['time_ms']['value']:.3f} < {x['limit_ms']['value']:.3f}" for r in here
           if (x := r["depths"][d])["limit_ms"]["label"] == "derived" and x["time_ms"]["step_sd"] is not None
           and x["time_ms"]["value"] < x["limit_ms"]["value"] - 3 * x["time_ms"]["step_sd"] / math.sqrt(n)]
  names = ", ".join(f"{r['phase']} {r['kernel']} {r['grid'][0]}" for r in here if unresolved(r))
  checks = [within("join coverage: matmul time no row joined", loose, {**band(mat, "the matmul time a step"), "value": 3 * (se(mat) or 0) if n > 1 else None},
                   f"{loose:.3f} of {statistics.fmean(mat):.3f} ms unjoined, 3 standard errors allowed" + (f" ({names})" if names else ""), " ms"),
            {"check": "join coverage: every main-file matrix joined", "ok": not never, "why": "each main-pass matrix class (N > 1, embedded draft blocks excluded) serves a group by launch or observed input. Coverage only" if not never else "never joined: " + ", ".join(never)},
            {"check": "no row below its limit", "ok": not below, "why": "every derived limit is at or under its time (3 standard errors)" if not below else "; ".join(below)},
            within("overlap across streams", statistics.fmean(got["cross"]), band(got["wall"], "the step"), f"{statistics.fmean(got['cross']):.4f} ms a step", " ms"),
            counts_check(c.get("counters") or cap.get("counters"), got["drafts"], row_d, k), traced_check(c.get("untraced_ms"), step, band(got["wall"], "the step")),
            unclosed_check(got, src)]
  totals = {"step_ms": {**measured(step, src), "step_sd": statistics.stdev(got["wall"]) if n > 1 else None, "n": n}, "union_ms": measured(union, src), "idle_ms": measured(idle, f"{src}: these steps, not the session"),
            "exposed_copies_ms": measured(copy, f"{src}: copy time with no kernel running"), "host_idle_ms": measured(idle - copy, f"{src}: no kernel and no copy running"),
            "limit_ms": derived(t(lambda r: r["depths"][d]["limit_ms"]["label"] == "derived", "limit_ms"), "sum of the derived limits", "rows"),
            "limit_estimate_ms": estimate(t(lambda r: r["depths"][d]["limit_ms"]["label"] == "estimate", "limit_ms"), "sum of the estimated limits", "their rows' tests"),
            "unattributed_ms": measured(t(lambda r: r["serves"] == "unattributed" and d not in r.get("dynamic_products",{})), src)}
  return {"depth": c.get("depth"), "source": cap["source"], "from": cap.get("from"), "steps": measured(n, src), "launch_floor_us": fl, "bandwidth_gbs": bw,
          "exclusive": EXCLUSIVE, "totals": totals, "checks": checks, **evidence}


def draft_matrices(table,row):
  # Gathered rows can share vocabulary geometry with a full output projection.
  gathers=(row.get("anchor_product") or {}).get("tables",())
  return {**table,"tensors":[x for x in table["tensors"] if x[0] not in gathers]} if gathers else table

def draft_row(row:dict[str, Any], draft:dict[str, Any] | None, k:int) -> dict[str, Any]:
  """The decode row for this draft head: a header that states a block (the row's block_draft: <arch>.<meta>) drafts
  min(k, block - less) tokens in one pass (less and columns: the first kinds row the header matches); else the row."""
  b, per, meta = row.get("block_draft"), row.get("draft_forwards"), (draft or {}).get("meta") or {}
  pre, names = f"{meta.get('general.architecture')}.", {t[0] for t in (draft or {}).get("tensors") or []}
  size = meta.get(pre + b["meta"]) if b and per else None
  kd = {} if size is None else next(r for r in b["kinds"] if (r["tensor"] in names if "tensor" in r else r["key"] in meta if "key" in r else True))
  kd = {**kd, **kd["when"][str(bool(meta.get(pre + f["meta"], f["default"]))).lower()]} if (f := kd.get("flag")) else kd
  return row if (n := min(k, int(size) - kd["less"]) if kd else 0) < 1 else {**row, "draft_forwards": {**per, "per_draft_token": 1 / n}, "block": n, "draft_kind": kd["kind"], **({"anchor_product":kd["anchor_product"]} if "anchor_product" in kd else {}),
          "draft_columns": int(size) if kd.get("columns") == "block" else n + kd["anchor"]}


def counts_check(counters:Any, drafts:list[int], row:dict[str, Any], k:int) -> dict[str, Any]:
  """Draft passes a step in the cut against the engine's counters ([{tokens, accepted, drafted}] over the capture's turns):
  their mean lies between drafted / steps x per_draft_token less 3 standard errors and that plus uncounted_per_step, no
  step runs more than k x per_draft_token + uncounted_per_step."""
  per = row.get("draft_forwards") or {}
  most = per.get("per_step", k * per.get("per_draft_token", 1)) + per.get("uncounted_per_step", 0)   # per_step: one draft pass a step whatever it drafts
  if max(drafts) > most:
    return {"check": "draft passes against the counters", "ok": False, "why": f"a step ran {max(drafts)} draft passes, more than k x per_draft_token + uncounted ({most}): a wrong --k or cut"}
  if not counters:
    return {"check": "draft passes against the counters", "ok": False, "why": "not judged: no counters (test: the request's tokens, accepted and drafted)"}
  steps = sum(tb.decode_steps(c["tokens"], c["accepted"], row) for c in counters)
  mixed = any(c.get("model_drafted", c["drafted"]) != c["drafted"] for c in counters)  # n-gram drafts in the mix: only the model sources' tokens ran the head
  rate = per["per_step"] if "per_step" in per else sum(c.get("model_drafted", c["drafted"]) for c in counters) / steps * per.get("per_draft_token", 1)
  mean, se = statistics.fmean(drafts), statistics.stdev(drafts) / math.sqrt(len(drafts)) if len(drafts) > 1 else 0.0
  ok = rate - 3 * se <= mean <= rate + per.get("uncounted_per_step", 0)
  blk = f" / {row['block']} (a block draft: one pass drafts up to {row['block']})" if row.get("block") else ""
  how = "the engine's draft passes a step (its decode row's per_step)" if "per_step" in per else f"drafted{' by a model pass' if mixed else ''} / decode_steps(tokens, accepted){blk}"
  srv = (f"; not checked against the server (it counts no draft passes): the cut's {len(drafts)} steps and {sum(drafts)} draft passes beside the server's "
         f"tokens - accepted = {steps} steps (drafted {sum(c['drafted'] for c in counters)})") if "per_step" in per else ""   # per_step is the engine's rule, not a count
  return {"check": "draft passes against the counters", "ok": ok, "why": f"cut {mean:.2f} a step against {how} = {rate:.2f} "
          f"(+ up to {per.get('uncounted_per_step', 0)} uncounted){srv}"}


def unclosed_check(got:dict[str, Any], src:str) -> dict[str, Any]:
  """Steps that end at a model pass whose output layer no shapes row names (cut: the launch before the next model pass)."""
  s = [i for i, x in enumerate(got.get("unclosed") or []) if x]
  ms = sum(got["wall"][i] for i in s) / got["steps"]
  return {"check": "every model pass closed by an output layer", "ok": not s, "steps": s, "ms_a_step": measured(ms, f"{src}: those steps' wall / all steps"),
          "why": f"{len(s)} of {got['steps']} steps end at a model pass whose output layer no shapes row names (cut at the next model pass's first launch; "
          f"kept in every figure and band); those steps' wall {ms:.3f} ms a step (measured); missing fact: a shapes row for the kernel that computed it" if s else
          "each step's model passes end at an output-layer launch a shapes row names"}


def traced_check(untraced:float | None, step:float, band:dict[str, Any]) -> dict[str, Any]:
  if untraced is None:
    return {"check": "traced against untraced", "ok": False, "why": "not judged: no untraced step (test: the same turns untraced); every time here is traced"}
  over = 100.0 * (step / untraced - 1)
  return {"check": "traced against untraced", "ok": step >= untraced - 3 * (band["value"] or 0), "overhead_pct": over,
          "why": f"traced {step:.3f} against untraced {untraced:.3f} ms: {over:+.1f}% (a trace may not run faster than untraced); every time here is traced"}


def finish(depths:list[dict[str, Any]], rows:dict[tuple, Any], captures:list[dict[str, Any]], eng:str, vendor:str | None, target:dict[str, Any],
           cols:dict[str, int]) -> dict[str, Any]:
  """Slopes, the two rankings, the family roll-up, the missing pieces and the checks."""
  last, first = str(captures[-1].get("depth")), str(captures[0].get("depth"))
  for row in rows.values():
    if len(captures) > 1 and first in row["depths"] and last in row["depths"] and None not in (captures[0].get("depth"), captures[-1].get("depth")):
      a, b = (row["depths"][q]["time_ms"]["value"] for q in (first, last))
      row["slope_ms_per_1k"] = derived((b - a) / ((int(last) - int(first)) / 1e3), "(time at the deepest - at the shallowest) / depths apart, per 1k tokens", [first, last])
    else:
      row["slope_ms_per_1k"] = unknown("captures at two depths with the group in both")
  here = [r for r in rows.values() if last in r["depths"]]
  known = sorted((r for r in here if r["depths"][last]["distance_ms"]["value"] is not None), key=lambda r: -r["depths"][last]["distance_ms"]["value"])
  bound = sorted((r for r in here if r["depths"][last]["distance_ms"]["value"] is None), key=lambda r: -(r["depths"][last]["above_floor_ms"]["value"] or -math.inf))
  fams: dict[tuple, dict[str, Any]] = {}
  miss: dict[str, list[float]] = {}
  for r in here:
    x = r["depths"][last]
    f = fams.setdefault((r["phase"], r["family"]), {"phase": r["phase"], "family": r["family"], **estimate(None, "sums of the family's rows at the deepest", "its rows'"),
                                                    "launches": 0.0, "time_ms": 0.0, "distance_ms": 0.0, "above_floor_ms": 0.0, "rows_bound_unknown": 0})
    f["launches"] += x["launches"]["value"]
    f["time_ms"] += x["time_ms"]["value"]
    f["distance_ms"] += x["distance_ms"]["value"] or 0.0
    f["above_floor_ms"] += (x["above_floor_ms"]["value"] or 0.0) if x["distance_ms"]["value"] is None else 0.0
    f["rows_bound_unknown"] += x["distance_ms"]["value"] is None
    for m in x["coverage"]["missing"] + ([] if x["coverage"]["install_path"]["status"] != "none" else ["install path: none"]):
      got = miss.setdefault(m.split(" (")[0], [0, 0.0, 0.0])
      got[0] += 1
      got[1 if x["distance_ms"]["value"] is not None else 2] += x["distance_ms"]["value"] if x["distance_ms"]["value"] is not None else max(0.0, x["above_floor_ms"]["value"] or 0.0)
  out = {"schema": SCHEMA, "engine": eng, "vendor": vendor, "target": target.get("id"), "columns": cols, "depths": depths,
         "byte_limited": known, "bound_unknown": bound, "families": sorted(fams.values(), key=lambda f: -f["distance_ms"]),
         "missing": [{"piece": m, **estimate(ms, "sum of the rows' distance (bytes known)", "each row's", rows=c, bound_unknown_ms=ub)}
                     for m, (c, ms, ub) in sorted(miss.items(), key=lambda x: -(x[1][1] + x[1][2]))]}
  bad = unlabelled({"totals": [d["totals"] for d in depths], "rows": [{q: v for q, v in x.items() if q != "coverage"} for r in rows.values() for x in r["depths"].values()]})
  out["checks"] = [c for d in depths for c in d["checks"]] + [{"check": "every figure labelled", "ok": not bad, "why": "; ".join(bad[:5]) or "each figure carries its label"}]
  out["ok"] = all(c["ok"] for c in out["checks"])
  return out


def lines(rec:dict[str, Any], top:int = 20) -> list[str]:
  if rec.get("refused"):
    return [f"kernel-ledger refused: {rec['refused']}"]
  d = rec["depths"][-1]
  t, last = d["totals"], str(d["depth"])
  v = lambda f: "?" if f is None or f.get("value") is None else f"{f['value']:.3f}"  # noqa: E731
  out = [f"kernel ledger, {rec['engine']} on {rec['target']}, depth {d['depth']}: {d['steps']['value']} steps of {d['source']} (traced; {d['exclusive']})",
         f"step {v(t['step_ms'])} ms = kernels {v(t['union_ms'])} + idle {v(t['idle_ms'])} (these steps); limits {v(t['limit_ms'])} derived + {v(t['limit_estimate_ms'])} estimated; "
         f"unattributed {v(t['unattributed_ms'])}; launch floor {v(d['launch_floor_us'])} us (estimate)"]

  def row(i:int, r:dict[str, Any], q:str) -> str:
    x = r["depths"][last]
    serves = r["serves"] if isinstance(r["serves"], str) else ",".join(f"{s['class']}:{s['format']}x{s['count']}" for s in r["serves"].get("tensors", [])) or r["serves"]["family"]
    cov = x["coverage"]
    return (f"{i:3d} {r['phase'][0]} {r['kernel'][:30]} {'x'.join(map(str, r['grid']))} {x['launches']['value']:.0f} {v(x['time_ms'])} {v(x['limit_ms'])}{x['limit_ms']['label'][0]} "
            f"{v(x[q])} cp {v(x['critical_path_ms'])} hidden {v(x['hidden_share'])} {v(r['slope_ms_per_1k'])} {serves[:50]} search:{'yes' if cov['search_can_propose'] else 'no'} install:{cov['install_path']['status']}")
  out += ["byte-limited (distance = time - bytes / bandwidth): rank phase kernel grid launches ms limit distance cp (critical path ms) hidden (share of launches saving 0) slope/1k serves"]
  out += [row(i, r, "distance_ms") for i, r in enumerate(rec["byte_limited"][:top], 1)]
  out += ["bound unknown (time - launch floor: an upper bound):"] + [row(i, r, "above_floor_ms") for i, r in enumerate(rec["bound_unknown"][:top], 1)]
  out += [f"  {f['phase']} {f['family']}: {f['launches']:.0f} launches, {f['time_ms']:.3f} ms, distance {f['distance_ms']:.3f}"
          + (f" + up to {f['above_floor_ms']:.3f} in {f['rows_bound_unknown']} rows of unknown bound" if f["rows_bound_unknown"] else "") for f in rec["families"]]
  out += ["missing pieces: " + "; ".join(f"{m['piece']} ({m['rows']} rows, {m['value']:.2f} ms + up to {m['bound_unknown_ms']:.2f})" for m in rec["missing"])]
  return out + [f"{'ok' if c['ok'] else 'FAIL'} {c['check']}: {c['why']}" for c in rec["checks"]]

def pass_cut(cap,engine,vendor,rows,vocab,cols):
  ks, rule = cap["kernels"], tb.forward_rule()
  fams = tb.launch_families([(a, e, n, st) for a, e, n, _, st in ks], tb.families_for(engine, vendor, decode=True))
  shapes = tb.shape_index((k[2] for k in ks), rows)
  fams = [shapes[n].get("family", f) for (_, _, n, _, _), f in zip(ks, fams)]
  begins = tb.draft_begins([n for _, _, n, _, _ in ks], engine)
  apart = cap.get("apart") if len(cap.get("apart") or []) == len(ks) else None
  external = collections.Counter(cap["copies"]) - collections.Counter(cap.get("internal_uploads", []))
  c = cut(ks, fams, rows, vocab, set(rule["layer_families"]), ups := sorted(a for a, _, _, kind in external if kind == rule["input_copy"]),
          step_axes.engine_row(engine).get("width"), cols, begins, apart)
  if "refused" in c:
    return c,fams,shapes,apart,None,None,None
  outs = set(tb.output_layers([(n, g) for _, _, n, g, _ in ks], rows, vocab))   # the launches that compute the vocabulary's rows
  roles, passes = tb.pass_roles(ks, [c["seg"][i] in c["main"] for i in range(len(ks))], outs, ups, begins, apart)
  return c,fams,shapes,apart,roles,passes,outs


def dispatch_evidence(cap,rows,d,got):
  """Evidence for the exact ledger slice. Storage behind a group does not prove a particular read."""
  witness = cap["dispatch"]
  lo,hi = got["launch_slice"]
  observed = collections.Counter(witness["ids"][lo:hi])
  counted = collections.Counter()
  links = witness["links"]
  conflicts = []
  for r in rows:
    counted.update(r["witnesses"])
    x = r["depths"][d]
    floor = x["limit_ms"]
    if floor["label"] != "derived" or floor["value"] <= x["time_ms"]["value"]: continue
    service = x["summed_ms"]["value"]
    classes = sorted({c for fid in r["witnesses"] for _,_,c in links.get(fid,()) if c})
    conflicts.append(dict(phase=r["phase"],kernel=r["kernel"],grid=r["grid"],exclusive_ms=x["time_ms"]["value"],
                          service_ms=service,limit_ms=floor["value"],exceeds_service=floor["value"]>service,
                          observed_classes=classes,inputs=x["bytes"].get("inputs"),facts=sorted(r["witnesses"])))
  if counted != observed: raise ValueError("ledger slice disagrees with witnessed launches")
  names = collections.defaultdict(set)
  for fid in observed:
    for key in links.get(fid,()): names[key].add(fid)
  return {"dispatch":dict(source=witness["source"],headers=witness["headers"],launches=sum(observed.values()),
                          operations={fid:witness["operations"][fid] for fid in observed} if "operations" in witness else {},
                          matrix_counts={f:(sum(k==f and c is not None for k,_,c in names),v["total"]) for f,v in witness["counts"].items()},
                          operands=[dict(file=f,name=n,matrix=c,facts=sorted(s)) for (f,n,c),s in sorted(names.items())],
                          concurrency=stream_account(cap["kernels"],lo,hi,got),limit_conflicts=conflicts)}


def stream_account(kernels,lo,hi,got):
  """Separate simultaneous streams from same-stream launch overlap and step boundaries."""
  a,b = kernels[lo-1][1],kernels[hi-1][1]
  spans = collections.defaultdict(list)
  elapsed = 0
  for start,end,_,_,stream in kernels[lo:hi]:
    if stream is None: raise ValueError("missing stream identity")
    spans[stream].append((max(a,start),min(b,end)))
    elapsed += end-start
  merged = {s:tb.union(xs) for s,xs in spans.items()}
  service = sum(tb.length(x) for x in merged.values())
  busy = tb.length(tb.union(i for xs in merged.values() for i in xs))
  clipped = sum(max(0,y-x) for xs in spans.values() for x,y in xs)
  denom = got["steps"]*1e6
  if abs(busy - denom*statistics.fmean(got["union"])) > 1: raise ValueError("stream union disagrees with recorded step boundaries")
  return dict(unit="ms/step",streams=len(spans),summed=elapsed/denom,edge=(elapsed-clipped)/denom,
              same_stream=(clipped-service)/denom,cross_stream=(service-busy)/denom,union=busy/denom,
              residual=busy/denom-statistics.fmean(got["union"]),old_cross_estimate=statistics.fmean(got["cross"]))


def bind_dense(groups,direct,headers,shapes,tied,missing,guesses):
  """Replace a count guess only when all observed launches agree on the product and visit ratios."""
  for key,g in groups.items():
    sr = shape_of(key[1],shapes) or {}
    u = g.get("unit") or {}
    if sr.get("manifest") or sr.get("matrix_binding_error"): continue
    if u.get("reads") is False or not g.get("witnesses") or not all(i in direct for i in g["witnesses"]): continue
    records = [direct[fid] for fid in g["witnesses"]]
    dense = (u.get("op") or sr.get("op"))=="matmul"
    if not dense and g.get("family")!="dense_gemm": continue
    if any(isinstance(r,dict) for r in records):
      if not all(isinstance(r,dict) for r in records): continue
      if all(r==records[0] for r in records):
        g["dynamic_product"] = dict(records[0],launches=g["launches"])
        tied.pop(key,None)
        guesses.pop(key,None)
      continue
    if not dense: continue
    visits = collections.Counter()
    for fid,count in g["witnesses"].items():
      for spec in direct[fid]: visits[spec] += count
    widths = {spec[-1] for spec in visits}
    if len(widths)!=1: raise ValueError(f"mixed recorded column widths for {key}")
    width, = widths
    cells, ratios = [], set()
    for (file,cls,k,n,fmt,_),count in visits.items():
      found = [x for x in headers[key[0]] if (x["file"],x["class"],x["k"],x["n"],x["format"].lower(),x["experts"])==(file,cls,k,n,fmt,0)]
      if len(found)!=1: break
      x, = found
      ratios.add(count/x["count"])
      cells.append(x)
    if len(cells)!=len(visits) or len(ratios)!=1 or u.get("columns",width)!=width: raise ValueError(f"dense witness conflicts with header, width or visit ratio for {key}: {visits} {ratios} {width} {u.get('columns')} {len(cells)}")
    tied[key] = (cells,g["launches"]/ratios.pop(),width)
    guesses.pop(key,None)
    missing.pop(key,None)
