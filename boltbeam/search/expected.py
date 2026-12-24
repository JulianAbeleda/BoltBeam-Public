"""search/expected: the one expected saving of a change to a row (playbook gate 12; nothing else computes it).

    expected   min(now - floor, critical path, the rows' predicted hi) x the realization factor of the row's key, a RANGE
               with its label and the rows it rests on, in ms a step. key = (family, binding, change, rung): the map's
               class, the binding limit as a measurement named it (data/realization.json `bindings`), the kind of change
               (`changes`) and the rung its rows were measured at (a: region timer or CPU span count alone; b engine step;
               c replayed session; d live).
    scope      a binding covers the kernels its measurement read (`bindings[family].kernels`: kernel keys, or a name pattern for a
               scope that reads the whole class; phase);
               now, floor and cp are those kernels' ledger rows only (scope()), and the rest of the class's gap is U. The
               gap is also capped at the calibrating rows' predicted hi, until per-kernel rows calibrate per kernel.
    U          no measured binding, no kernel of its scope, no critical path, or no calibrating row of that exact key:
               never a factor borrowed from another binding, change, family or rung.
    factor     a row's is its measured range over its predicted range (measured lo / predicted hi .. hi / lo); the key's
               spans its rows'. A row's predicted carries its frame (roofline_ceiling, run_readme_gap, map_gap). Always an
               estimate (E).
    few rows   a CHOICE, not a derivation: under FEW = 3 rows the low end is set to 0. Order statistics say why some widening
               is due: for n exchangeable rows the next one falls below the least with probability 1 / (n + 1) (one-sided),
               outside min..max with 2 / (n + 1) (two-sided). The high end is equally unbounded by so few rows; it is kept at
               the rows' largest and stays capped by the gap (a factor above 1 needs a wrong floor), which the words say.
Rows whose binding a measurement did not name are kept as history under binding "unmeasured" and match nothing."""
from __future__ import annotations

import json, pathlib, re
from typing import Any

RECORD = pathlib.Path(__file__).resolve().parents[1] / "data" / "realization.json"
KEY = ("family", "binding", "change", "rung")
RUNGS = ("a", "b", "c", "d")
FEW = 3   # a choice (see the module): under it the low end is 0; the high end is not bounded either and says so


def record(path:pathlib.Path | str | None = None) -> dict[str, Any]:
  return json.loads(pathlib.Path(path or RECORD).read_text())


def binding(family:str, rec:dict[str, Any] | None = None) -> dict[str, Any] | None:
  """The family's binding limit as a measurement named it ({binding, label M or D, source, kernels}), or None (unmeasured)."""
  b = ((rec or record()).get("bindings") or {}).get(family)
  return b if b and b.get("label") in ("M", "D") and b.get("binding") not in (None, "unmeasured") else None


def covers(b:dict[str, Any], kernel:str, grid:Any, phase:str, key:str | None = None) -> bool:
  """Whether the binding's measurement read this kernel: a scope entry names its kernel key (workflow/kernel_keys:
  symbol<template>|b<block>|g<grid>, the launch the measurement read), or a name pattern (and grid) for a scope that reads a
  whole class; phase when the entry names it."""
  return any((k["key"] == key if "key" in k else bool(re.search(k["kernel"], kernel)) and list(k.get("grid") or grid or []) == list(grid or []))
             and k.get("phase", phase) == phase for k in b.get("kernels") or [])


def scope(family:str, rows:list[dict[str, Any]], rec:dict[str, Any] | None = None) -> dict[str, Any] | None:
  """now / floor / cp (ms) of the class rows' kernels the family's binding covers (not one whose own floor binds on another
  derived limit), summed, with the class's own gap; None without a measured binding, a scope, or the rows' kernels (an older map)."""
  b = binding(family, rec)
  if b is None or not b.get("kernels") or any("kernels" not in r for r in rows):
    return None
  ks = [k for r in rows for k in r["kernels"] if covers(b, k["kernel"], k.get("grid"), r["phase"], k.get("key")) and k.get("binding") in (None, b["binding"], "bytes U")]   # a kernel whose own floor binds on another limit (a convert's derived bytes) is not the measurement's
  if not ks:
    return None
  cp = None if any(k.get("cp_ms") is None for k in ks) else sum(k["cp_ms"] for k in ks)
  return {"now_ms": sum(k["ms"] for k in ks), "floor_ms": sum(k["floor_ms"] or 0.0 for k in ks), "cp_ms": cp, "kernels": len(ks), "binding": b["binding"]}


def factor(key:dict[str, Any], rec:dict[str, Any] | None = None) -> dict[str, Any]:
  """The key's factor range from the rows of exactly that key (not superseded), or {label: U, why}."""
  if (miss := [k for k in KEY if not key.get(k)]) or key["binding"] == "unmeasured":
    return {"label": "U", "why": f"no {' or '.join(miss) or 'measured binding'} for the row: nothing to calibrate against"}
  rows = [r for r in (rec or record()).get("rows") or [] if all(r["key"].get(k) == key[k] for k in KEY) and not r.get("superseded_by")]
  if not rows:
    return {"label": "U", "why": "no calibrating row for " + "/".join(str(key[k]) for k in KEY)}
  lo = min(r["measured"]["lo"] / r["predicted"]["hi"] for r in rows)
  hi = max(r["measured"]["hi"] / r["predicted"]["lo"] for r in rows)
  few = len(rows) < FEW
  return {"label": "E", "lo": min(0.0, lo) if few else lo, "hi": hi, "n": len(rows), "rows": [r["id"] for r in rows], "rows_lo": lo,
          "cap_ms": max(r["predicted"]["hi"] for r in rows), "frames": sorted({r["predicted"].get("frame") or "unstated" for r in rows}),
          "widened": f"{len(rows)} row{'s' if len(rows) > 1 else ''}: low end set to 0, high end unbounded by so few (choice: under {FEW})" if few else None}


def expected(key:dict[str, Any], now:float | None, floor:float | None, cp:float | None, rec:dict[str, Any] | None = None) -> dict[str, Any]:
  """The expected saving, ms a step: {label E, lo, hi, gap, capped, factor, rows} or {label U, why}."""
  if now is None or floor is None or cp is None:
    return {"label": "U", "why": "no " + ("critical path" if cp is None else "now or floor") + " for the row"}
  f, gap = factor(key, rec), max(0.0, min(now - floor, cp))
  if f["label"] == "U":
    return {**f, "gap": gap}
  used = min(gap, f["cap_ms"])
  return {"label": "E", "lo": used * f["lo"], "hi": used * f["hi"], "gap": used, "capped": used < gap, "factor": f, "rung": key["rung"], "binding": key["binding"]}


def keys(family:str, rung:str = "a", rec:dict[str, Any] | None = None) -> list[dict[str, Any]]:
  """The keys a family's measured binding has calibrating rows for at the rung (one a change kind), or [] (U)."""
  rec = rec or record()
  if (b := binding(family, rec)) is None:
    return []
  return [dict(zip(KEY, k)) for k in dict.fromkeys(tuple(r["key"][q] for q in KEY) for r in rec.get("rows") or [] if not r.get("superseded_by")
                                                    and (r["key"]["family"], r["key"]["binding"], r["key"]["rung"]) == (family, b["binding"], rung))]


def words(e:dict[str, Any], unit:str = "ms") -> str:
  if e["label"] == "U":
    return f"expected U ({e['why']})"
  f, d = e["factor"], 1 if unit == "s" else 3
  return (f"expected {e['lo']:.{d}f}-{e['hi']:.{d}f} {unit} E ({e['binding']}, {e.get('change') or ''}{' ' if e.get('change') else ''}rung {e['rung']}, "
          f"x{f['lo']:.2f}-{f['hi']:.2f} of {e['gap']:.{d}f}{' (capped at the rows predicted hi)' if e.get('capped') else ''}; {', '.join(f['rows'])}"
          f" [{'/'.join(f['frames'])}]{'; ' + f['widened'] if f['widened'] else ''}{'; rest of the class gap U' if e.get('rest') else ''})")


def for_family(family:str, now:float | None, floor:float | None, cp:float | None, rung:str = "a", rec:dict[str, Any] | None = None) -> list[dict[str, Any]]:
  """expected() for each change kind the family's measured binding has rows for; one U entry when there is none. now /
  floor / cp: the binding's scope (scope()), not the whole class."""
  rec = rec or record()
  if binding(family, rec) is None:
    return [{"label": "U", "why": f"{family}: binding not measured"}]
  ks = keys(family, rung, rec)
  return [{**expected(k, now, floor, cp, rec), "change": k["change"]} for k in ks] or [{"label": "U", "why": f"{family}: no calibrating row at rung {rung}"}]


def for_rows(family:str, rows:list[dict[str, Any]], rung:str = "a", rec:dict[str, Any] | None = None) -> list[dict[str, Any]]:
  """for_family on the class rows (one window, ms a step): the scope's kernels only; rest: the class gap outside the scope (U)."""
  rec = rec or record()
  if binding(family, rec) is None:
    return [{"label": "U", "why": f"{family}: binding not measured"}]
  if any(r.get("saving_ms", 0.0) is None for r in rows):
    return [{"label": "U", "why": "the floor does not cover the row"}]
  if (sc := scope(family, rows, rec)) is None:
    return [{"label": "U", "why": f"{family}: no kernel of the binding's scope in the rows (or an older map without kernels)"}]
  rest = sum(r["now_ms"] - r["floor_ms"] for r in rows) - (sc["now_ms"] - sc["floor_ms"]) > 1e-9
  return [{**e, "rest": rest, "scope": sc} for e in for_family(family, sc["now_ms"], sc["floor_ms"], sc["cp_ms"], rung, rec)]
