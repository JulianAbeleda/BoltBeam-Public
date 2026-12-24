"""workflow/generator_coverage: the coverage column a kernel row takes from the kernel generator's own answer to "can you
render this window" (boltbeam.generator_answers.v1: the owner's region search stage asks it on a run's recorded windows
with its existing generate action, compile false, and writes answers.json per generator revision; search/region_stage).
Users never run the generator (they only `boltbeam mods apply`): without answers every row says "not asked" and keeps
BoltBeam's own tables, labelled so.

    answer    one reply as {answer: expressible | missing | nothing to replace | unstructured, missing: {kind, what}, reason}.
              A refusal of kind `request` (NOT_A_GAP: the window itself is no target, e.g. its live outputs are all views of
              outside tensors) is "nothing to replace": never a missing capability, never queued, never makes a row refused. kind and what are
              the generator's own (its kinds: decode, order, dispatch, axis, vocab, internal, unknown); a reply with
              no missing field (an older generator) is "refused, reason unstructured" with its raw reason. The reason text
              is never classified here (ingest review finding 4).
    for_row   the answer for one kernel row: the recorded one-op windows of the ops the engine runs as that kernel
              (data/region.json engines.<E>.graph_ops: kernels, columns_axis, ledger_ops), of the row's weight formats
              and columns. A multi-op window's answer is a fusion's: summary() prints it, no kernel row takes it.
    decide    a ledger row's coverage with the generator's answer as search_can_propose; BoltBeam's own verdict (its
              tables: region.json, formats.json, decode_graph.json) kept beside it as `tables`, and a disagreement said,
              never resolved. With no answers (no generator here) the column says "not asked" and keeps the tables'.
Reason text keeps no home paths (privacy: replies can carry them)."""
from __future__ import annotations

import collections, json, pathlib, re
from collections.abc import Callable, Mapping
from typing import Any

SCHEMA, FILE = "boltbeam.generator_answers.v1", "answers.json"
NOTHING = "nothing to replace"   # a refusal of the request itself (kind `request`: e.g. a window whose live outputs are all views of
NOT_A_GAP = ("request",)         # outside tensors has no kernel to replace): no generator capability is missing, so it is no target
MATMULS = ("MUL_MAT", "MUL_MAT_ID")   # an op whose src0 is the weight (its format is the row's)
NOT_ASKED = "not asked"


def _clean(text:Any) -> str | None:
  """Text with every absolute path (/home, /tmp, /mnt, ...: two parts or more) replaced by <path>."""
  return None if text is None else re.sub(r"(?<![\w.])/[\w.~+-]+(?:/[\w.~+-]*)+", "<path>", str(text))


def _cleaned(m:Mapping[str, Any]) -> dict[str, Any]:
  return {"kind": str(m["kind"]), "what": json.loads(_clean(json.dumps(m.get("what") or {})) or "{}")}


def answer(result:Mapping[str, Any]) -> dict[str, Any]:
  """One generate reply's answer (module docstring)."""
  if result.get("generated"):
    out: dict[str, Any] = {"answer": "expressible"}
  elif isinstance(m := result.get("missing"), Mapping) and m.get("kind") in NOT_A_GAP:
    out = {"answer": NOTHING, "missing": _cleaned(m), "reason": _clean(result.get("reason"))}
  elif isinstance(m := result.get("missing"), Mapping) and m.get("kind"):
    out = {"answer": "missing", "missing": _cleaned(m), "reason": _clean(result.get("reason"))}
  else:
    out = {"answer": "unstructured", "reason": _clean(result.get("reason")) or "no reason given"}
  if isinstance(result.get("launch_shapes"), list):
    out["launch_shapes"] = len(result["launch_shapes"])
  if isinstance(m := result.get("launch_shapes_missing"), Mapping) and m.get("kind"):
    out["launch_shapes_missing"] = _cleaned(m)
  return out


def region_engine(rows, engine):
  """Share the parent ABI, overriding only the named graph dispatch rows."""
  row = rows.get(engine, {})
  if "extends" not in row: return row
  ops = (base := rows[row["extends"]])["graph_ops"]
  return dict(base, graph_ops=dict(ops, classes=row.get("classes",{}), kernels=ops["kernels"] | row["kernels"]))

def graph_ops(engine:str) -> dict[str, Any]:
  """The engine's graph_ops row (data/region.json, owner data: {} on a build without it)."""
  path = pathlib.Path(__file__).resolve().parents[1] / "data" / "region.json"
  return region_engine(json.loads(path.read_text())["engines"], engine).get("graph_ops", {}) if path.is_file() else {}


def dispatch_op(go, op):
  key = op["op"] + ":" + op.get("params","")[:8]
  return key if key in go.get("classes",{}) else op["op"]

def shape(c:Mapping[str, Any], engine:str) -> dict[str, Any]:
  """A window's launching ops, the first one's weight format (a matmul's src0) and columns (its output's columns axis)."""
  go = graph_ops(engine)
  ops = [o for o in c.get("ops") or [] if o.get("op") not in (go.get("no_launch") or ())]
  first = ops[0] if ops else {}
  src0 = (first.get("src") or [[None, None]])[0]
  fmt = c["inputs"][src0[1]]["dtype"] if first.get("op") in MATMULS and src0[0] == "x" else None
  ax = (go.get("columns_axis") or {}).get(first.get("op"), 1)
  dims, srcs = first.get("shape") or [], first.get("src") or []
  slots = {"formats": [c["inputs"][srcs[i][1]]["dtype"] if i < len(srcs) and srcs[i] and srcs[i][0] == "x" else None for i in sl]} \
    if (sl := (go.get("format_slots") or {}).get(first.get("op"))) else {}   # the slots a kernel row's template states the types of
  return {"ops": [dispatch_op(go,o) for o in ops], "format": fmt, "columns": dims[ax] if len(dims) > ax else 1, **slots,
          "views": len(c.get("ops") or []) - len(ops),
          **({"kv": c["inputs"][srcs[x["src"]][1]]["shape"][x["dim"]]} if (x := (go.get("layer_extent") or {}).get(first.get("op"))) and x["src"] < len(srcs)
             and srcs[x["src"]] and srcs[x["src"]][0] == "x" else {})}   # the window's nodes that launch nothing (a reshape beside the op)


def words(m:Mapping[str, Any]) -> str:
  """kind: what, as the generator gave it (its fields printed, never read); site left to the record; a kind the generator
  inferred from the refusal's site (what.by site), not one the site raised, is marked (inferred)."""
  what = m.get("what") or {}
  w = ", ".join(f"{k} {v}" for k, v in what.items() if k not in ("site", "by"))
  return f"{m['kind']}{' (inferred)' if what.get('by') == 'site' else ''}" + (f": {w}" if w else "")


def summary(rec:Mapping[str, Any]) -> list[str]:
  """The answers by kind and what: one line each, most windows first (the windows the generator refused, with their ops)."""
  ws = rec.get("windows") or {}
  n = collections.Counter(w["answer"] for w in ws.values())
  out = [f"generator answers ({rec.get('generator')} {(rec.get('revision') or {}).get('revision', 'revision unknown')[:12]}): "
         + ", ".join(f"{k} {v}" for k, v in sorted(n.items())) + ("" if rec.get("reusable") else f"; not kept for reuse: {rec.get('not_reusable')}")]
  by = collections.Counter()
  for w in ws.values():
    if w["answer"] == "missing":
      by[(words(w["missing"]), "+".join(w["ops"]))] += 1
    elif w["answer"] == NOTHING:
      by[(f"{NOTHING} (no target): {words(w['missing'])}", "+".join(w["ops"]))] += 1
    elif w["answer"] == "unstructured":
      by[(f"refused, reason unstructured: {w['reason'][:120]}", "+".join(w["ops"]))] += 1
    if w.get("launch_shapes_missing"):
      by[(f"launch shapes {words(w['launch_shapes_missing'])}", "+".join(w["ops"]))] += 1
  return out + [f"  {c:>4}  {k}  [{ops}]" for (k, ops), c in by.most_common()]


def ops_of(go:Mapping[str, Any], kernel:str) -> dict[str, Callable[[Mapping[str, Any]], bool]]:
  """{graph op: a test of a window} for the ops the engine runs as this kernel (graph_ops.kernels): a matmul whose kernels
  are named by weight kind (float / quantized) takes only windows of that kind, an op named per query column (1 / more)
  only windows of those columns."""
  from boltbeam import formats
  def fmt_family(f): return (formats.row(f) or {}).get("family") if f else None
  hit = lambda k: re.fullmatch(k[3:], kernel) if k.startswith("re:") else kernel == k or kernel.startswith(k + "<")  # noqa: E731
  kind = {"float": lambda w: fmt_family(w.get("format")) == "float", "quantized": lambda w: fmt_family(w.get("format")) != "float",
          "1": lambda w: w["columns"] == 1, "more": lambda w: w["columns"] > 1}
  out: dict[str, Callable[[Mapping[str, Any]], bool]] = {}
  for op, v in (go.get("kernels") or {}).items():
    if isinstance(v, str) and hit(v):
      out[op] = lambda w: True
    elif isinstance(v, dict) and (keys := [k for k, ks in v.items() if any(hit(x) for x in ([ks] if isinstance(ks, str) else ks))]):
      out[op] = lambda w, keys=keys: any(kind.get(k, lambda _: True)(w) for k in keys)
  return out


def for_row(rec:Mapping[str, Any] | None, kernel:str, fmts:list[str], columns:int | list[int | None] | None, op:str | None = None, engine:str | None = None,
            slot_formats:list[str] | None = None, columns_why:str | None = None, layer:str | None = None, window:int | None = None,
            phase_columns:int | None = None, *, include_hashes:bool = False) -> dict[str, Any]:
  """The generator's answer for a kernel row (module docstring), or not asked with why. op: the ledger row's op word
  (graph_ops.ledger_ops narrows the graph ops it stands for); engine: the map's (else the record's). expressible only
  when every format the row serves has an asked window and every asked window is expressible; a format with none makes
  the row not asked for it; some windows expressible and some not is partial (never proposable); windows of several
  column counts are not pooled for a row whose columns are unknown (columns_why: the row's own why). columns: one count,
  or the [low, high] query counts an attention tile serves (high None: any more): the windows whose queries the tile
  runs, and no others. A row with one-node windows (views 0) is judged on those alone: a window that adds a node launching
  nothing (a reshape) is another proposal for the same launch (view_windows: [asked, expressible]). slot_formats: the
  types the row's template states for an op's graph_ops.format_slots (attention's K, V): only windows of those types; a
  row that states none takes no windows of several types. layer (a map row's: full context, window N) takes, for an op
  with graph_ops.layer_extent, the windows of its layer type by their K extent against the windowed layers' cache
  (window: the header's N; a full-context row with no N is not asked, named). phase_columns: the row's phase queries; a
  served range with no window at them is not asked for them."""
  if not rec:
    return {"answer": NOT_ASKED, "why": "no generator answers (the generator is the owner's; this run did not ask it)"}
  go = graph_ops(engine or rec["engine"])
  ops = ops_of(go, kernel)
  if (only := (go.get("ledger_ops") or {}).get(op)) is not None:
    ops = {o: t for o, t in ops.items() if o in only}
  ws = [w for w in (rec.get("windows") or {}).values() if len(w["ops"]) == 1 and w["ops"][0] in ops and ops[w["ops"][0]](w)
        and (not fmts or w["ops"][0] not in MATMULS or w.get("format") in fmts) and w["answer"] != NOT_ASKED
        and not w.get("basis")]   # a derived window (header + trace, not recorded) answers only coverage-scan's own key, never a row here
  if ws and all(w["answer"] == NOTHING for w in ws):   # only windows with no kernel to replace: no target, nothing refused
    return {"answer": NOTHING, "why": f"{len(ws)} window(s) of the row's ops have no kernel to replace ({words(ws[0]['missing'])})"}
  ws = [w for w in ws if w["answer"] != NOTHING]
  sl = {o for o in ops if o in (go.get("format_slots") or {})}
  if slot_formats:   # a window that states no slot types (an older record) is not the row's: never assumed
    ws = [w for w in ws if w["ops"][0] not in sl or w.get("formats") == list(slot_formats)]
  if layer and (le := {o: x for o, x in (go.get("layer_extent") or {}).items() if o in ops}):
    if (n := window if layer == "full context" else int(layer.split()[-1]) if layer.startswith("window ") else None) is None:
      return {"answer": NOT_ASKED, "why": f"the {layer} row's windows are told apart by the header's sliding window, which is not given"}
    cap = lambda x: -(-(n + x["ubatch"]) // x["pad"]) * x["pad"]  # noqa: E731  a windowed layer's cache, at most (the data row's why)
    ws = [w for w in ws if w["ops"][0] not in le or w.get("kv") is not None and (w["kv"] > cap(le[w["ops"][0]])) == (layer == "full context")]
  lo, hi = (columns[0], columns[1]) if isinstance(columns, (list, tuple)) else (columns, columns)
  at = [w for w in ws if columns is None or lo <= w["columns"] and (hi is None or w["columns"] <= hi)]
  viewed = [w for w in at if w.get("views") and w["ops"][0] in sl] if any(w.get("views") == 0 and w["ops"][0] in sl for w in at) else []   # an op with slot types (one launch a node): its one-node windows decide it
  at = [w for w in at if w not in viewed]
  span = None if columns is None else f"{lo}" if lo == hi else f"{lo} to {hi}" if hi is not None else f"{lo} or more"
  where = f"{'/'.join(sorted(ops)) or 'an op the engine runs as ' + kernel}{f' at {span} columns' if span else ''}"
  if not at:
    return {"answer": NOT_ASKED, "why": f"no recorded one-op window of {where}{' (' + ', '.join(fmts) + ')' if fmts else ''} was asked"
                                        + (f" ({len(ws)} at other columns)" if ws else "")}
  if columns is None and len({w["columns"] for w in at}) > 1:
    return {"answer": NOT_ASKED, "why": f"windows of {where} at {sorted({w['columns'] for w in at})} columns and the row's columns unknown"
                                        + (f" ({columns_why})" if columns_why else "") + ": not pooled"}
  if not slot_formats and len(fs := {tuple(w.get("formats") or ()) for w in at if w["ops"][0] in sl}) > 1:
    return {"answer": NOT_ASKED, "why": f"windows of {where} of {sorted('/'.join(map(str, f)) for f in fs)} types and the row's own unknown (no template types): not pooled"}
  mm = any(w["ops"][0] in MATMULS for w in at)
  unasked = [f for f in fmts if mm and not any(w.get("format") == f for w in at)] + \
    ([f"{phase_columns} columns"] if isinstance(columns, (list, tuple)) and phase_columns is not None and lo <= phase_columns and (hi is None or phase_columns <= hi)
     and not any(w["columns"] == phase_columns for w in at) else [])   # the row's own queries with no asked window
  ok = [w for w in at if w["answer"] == "expressible"]
  ms = collections.Counter(json.dumps(w["missing"], sort_keys=True) for w in at if w["answer"] == "missing")
  first = {json.dumps(w["missing"], sort_keys=True): w["missing"] for w in reversed(at) if w["answer"] == "missing"}   # as the generator ordered it
  raw = [w["reason"] for w in at if w["answer"] == "unstructured"]
  missing = [first[m] for m, _ in ms.most_common()]
  base = {"windows": len(at), "expressible": len(ok), **({"not_asked_for": unasked} if unasked else {}),
          **({"view_windows": [len(viewed), sum(w["answer"] == "expressible" for w in viewed)]} if viewed else {})}
  if include_hashes:
    matched = set(map(id, at))
    base["candidate_hashes"] = sorted(h for h, w in rec["windows"].items() if id(w) in matched)
  if len(ok) == len(at) and not unasked:
    return {"answer": "expressible", **base}
  if missing:
    return {"answer": "partial" if ok else "missing", "missing": missing[0], "all_missing": missing, **base, **({"unstructured": raw[:3]} if raw else {})}
  if raw:
    return {"answer": "partial" if ok else "unstructured", "reason": raw[0], **base}
  return {"answer": NOT_ASKED, "why": f"not asked for {', '.join(unasked)} ({len(ok)} window(s) of the row's other formats or columns expressible)", **base}


def decide(cov:Mapping[str, Any], rec:Mapping[str, Any] | None, kernel:str, fmts:list[str], columns:int | list[int | None] | None, op:str | None = None,
           engine:str | None = None, unit:Mapping[str, Any] | None = None) -> dict[str, Any]:
  """A ledger row's coverage, the generator's answer deciding search_can_propose (module docstring): only expressible
  proposes; partial does not (its missing piece and the formats not asked are said)."""
  u = unit or {}   # the ledger unit: an attention tile's served queries and K/V types (kernel_ledger.unit_of)
  g = for_row(rec, kernel, fmts, u.get("serves_columns") or (None if u.get("columns_why") else columns), op, engine, u.get("kv_formats"), u.get("columns_why"),
              u.get("layer"), u.get("full_window"), columns if u.get("serves_columns") else None)
  tables = {"search_can_propose": cov["search_can_propose"], "missing": list(cov["missing"])}
  if g["answer"] in (NOT_ASKED, NOTHING):   # its why says which format or columns, or that there is nothing to replace
    return {**cov, "generator": g, "tables": tables, "by": "tables, generator not asked" if g["answer"] == NOT_ASKED else f"tables; generator: {NOTHING}"}
  said = [words(g["missing"])] if g.get("missing") else [f"refused, reason unstructured: {g['reason']}"] if g.get("reason") else []
  said += [f"not asked for {', '.join(g['not_asked_for'])}"] if g.get("not_asked_for") else []
  said = [f"partial ({g['expressible']} of {g['windows']} windows expressible): {m}" for m in said[:1]] + said[1:] if g["answer"] == "partial" else said
  can = g["answer"] == "expressible"
  out = {**cov, "search_can_propose": can, "missing": said, "generator": g, "tables": tables, "by": "generator"}
  if can != tables["search_can_propose"]:
    out["disagree"] = (f"tables say {'yes' if tables['search_can_propose'] else 'no'}{(' (' + tables['missing'][0] + ')') if tables['missing'] else ''}; "
                       f"the generator says {g['answer']}{(' (' + said[0] + ')') if said else ''}")
  return out


def header(rec:Mapping[str, Any] | None) -> str:
  """The answers' header line in the map: generator, revision, target, and not_reusable when set; or not asked."""
  if not rec:
    return "generator answers: not asked (no --generator-answers): every row's can_express is BoltBeam's tables, labelled so"
  rv = rec.get("revision") or {}
  return (f"generator answers: {rec.get('generator')} at {str(rv.get('revision') or 'revision unknown')[:12]}{' (dirty)' if rv.get('dirty') else ''}, "
          f"{rec.get('target')} {rec.get('arch')}, {len(rec.get('windows') or {})} windows" + (f"; not reusable: {rec['not_reusable']}" if rec.get("not_reusable") else ""))


def refusal(rec:Mapping[str, Any], engines:list[str], target:str, arch:str | None) -> str | None:
  """Why an answers record is not this map's (its engine, target or arch differ), or None."""
  if rec.get("schema") != SCHEMA:
    return f"not a {SCHEMA} record (the region stage's answers.json)"
  if rec.get("engine") not in engines:
    return f"its engine {rec.get('engine')} is not the map's ({', '.join(engines)})"
  if rec.get("target") != target or (arch and rec.get("arch") != arch):
    return f"its target {rec.get('target')} {rec.get('arch')} is not the map's ({target} {arch})"
  return None


def by_words(by:list[str] | None) -> str:
  """Who answered a class's coverage, for the map's column: the generator, the tables (generator not asked), or both."""
  if not by:
    return ""
  return " (generator)" if by == ["generator"] else f" ({'; '.join(sorted(by, key=lambda b: b != 'generator'))})"


def apply(led:dict[str, Any], rec:Mapping[str, Any] | None, cols:Mapping[str, int], engine:str | None = None) -> None:
  """Every row of a kernel ledger record decided by decide(), in place (the row's phase gives its columns; engine: the map's)."""
  wins: dict[str, set[int]] = {}   # per phase, the windowed layers' window (kernel_ledger.layers_of): a full-context row's windows are told apart by it
  for r in led.get("byte_limited", []) + led.get("bound_unknown", []):
    if (r.get("unit") or {}).get("window"):
      wins.setdefault(r["phase"], set()).add(r["unit"]["window"])
  for r in led.get("byte_limited", []) + led.get("bound_unknown", []):
    w = wins.get(r["phase"], set())
    r = {**r, "unit": {**(r.get("unit") or {}), "full_window": next(iter(w)) if len(w) == 1 else None}}
    fmts = sorted({s["format"] for s in (r["serves"].get("tensors") or [])}) if isinstance(r.get("serves"), dict) else []
    for x in r["depths"].values():
      if "generator" not in x["coverage"]:
        x["coverage"] = decide(x["coverage"], rec, r["kernel"], fmts, cols.get(r["phase"]), r.get("op"), engine, r.get("unit"))


__all__ = ["FILE", "NOTHING", "NOT_A_GAP", "NOT_ASKED", "SCHEMA", "answer", "apply", "by_words", "decide", "for_row", "shape", "summary", "words"]
