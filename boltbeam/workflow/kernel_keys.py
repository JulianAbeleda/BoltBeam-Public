"""Kernel keys: a stable name for every launch the session map reads, where the kernel comes from, what it computes, and
the diff of two maps' keys (`session-map --since`).

    key       symbol<template>|b<block>|g<grid>: the trace's short name, the template argument list of its demangled name
              (numbers kept, spaces only between words), the launch's block and grid. One symbol with other template arguments or another
              launch shape is another key. A trace with no demangled names or blocks keys by symbol and grid ("?" for each part
              it lacks), and the map says so.
    origin    rule 0: a symbol an entry of the loaded kernel list launches is `generated`, its identity the entry (id and the
              cubin's sha256), never a source hash; then the engine's origin rows (along its `also` chain) and the vendor's
              (data/kernel_registry.json `origins`: a mods module's kernel, a vendor library's), the first that matches; else
              `stock`. A mod that edits a stock kernel's body leaves it stock (data/kernel_registry.json origin_kinds).
    families  the compute families of what the kernel runs (data/kernel_registry.json `compute`): a generated kernel's from
              its entry's ops (a fused kernel carries several); any other's from the first compute row it matches; [] is U.
    since     this map's keys against a previous map's: new (a symbol the previous map never launched), gone (a symbol this
              map never launches), changed (a symbol in both: a key of one map the other lacks, or one key whose origin or
              entry differs), each with its ms a step (the mean over the map's windows of the key's rows, phases summed);
              whether both maps hold the same windows (label and depth): a deeper window launches other kernels.

Engine-blind: an engine is a key into data rows; nothing here names an engine, a library or a kernel."""
from __future__ import annotations

import collections, re
from typing import Any

from boltbeam.collectors import time_budget as tb
_OPERANDS = tb.DATA / "region_reference.json"   # owner data (exp only): the generated kernel families' operand layouts
OPERAND_LAYOUTS = tb._table("region_reference.json")["operand_layouts"] if _OPERANDS.exists() else None


def operand_layout(family) -> dict:
  """A generated kernel family's operand layout row ({} for a family with none); where the table is absent (main), a
  kernel with a family refuses by name: its layout is not known here, never guessed."""
  if OPERAND_LAYOUTS is None:
    if family is None: return {}
    raise ValueError(f"kernel family {family!r}: its operand layout is in data/region_reference.json operand_layouts, owner data, not in this build")
  return OPERAND_LAYOUTS.get(family, {})

UNKNOWN = "?"  # a key part the trace does not give (an export without demangled names or blocks)


def template_of(demangled:str | None, symbol:str) -> str:
  """The template argument list of the function a demangled name declares, spaces kept only between words ("" when it has none, "?" without
  a demangled name). The function's parameter list is the first '(' outside angle brackets; a '>' just before it closes
  the template list."""
  if not demangled:
    return UNKNOWN
  demangled, depth, paren = demangled.replace("(anonymous namespace)", "anonymous"), 0, None
  for i, ch in enumerate(demangled):
    if ch == "<":
      depth += 1
    elif ch == ">":
      depth -= 1
    elif ch == "(" and depth == 0:
      paren = i
      break
  head = demangled[:paren].rstrip() if paren is not None else demangled.rstrip()
  if not head.endswith(">"):
    return ""
  depth = 0
  for i in range(len(head) - 1, -1, -1):
    depth += {">": 1, "<": -1}.get(head[i], 0)
    if depth == 0:
      return re.sub(r" ?([,<>()&*]) ?", r"\1", re.sub(r"\s+", " ", head[i + 1:-1]).strip())
  return UNKNOWN


def key(symbol:str, template:str, block:str | None, grid:Any) -> str:
  """symbol<template>|b<block>|g<grid>."""
  g = "x".join(map(str, grid)) if grid else UNKNOWN
  return f"{symbol}<{template}>|b{block or UNKNOWN}|g{g}"


def launch_math(entry, *, required=True):
  """Validate generator facts before attributing a single launch. Legacy manifests have no math coverage."""
  from boltbeam.core.canonical import sha256_json
  ev = entry.get("evidence") or {}
  ls = entry.get("launches") or [entry]
  if not required and not {"math", "math_sha256"}.intersection(ev):
    return [{} for _ in ls]
  math = ev.get("math") or {}
  stages = math.get("stages") or []
  if not ev.get("order") or not math.get("facts") or len(stages) != len(ls):
    raise ValueError(f"{entry['id']}: missing math order, facts or stage")
  binding, result = [], []
  for i, (s, l) in enumerate(zip(stages, ls)):
    k, args = l["kernel"], l["args"]
    if not s.get("op") or len(s.get("roles", ())) != len(args) or not k.get("sha256"):
      raise ValueError(f"{entry['id']}: missing math binding at launch {i}")
    binding.append([k["symbol"], k["sha256"], args])
    shape={}
    if "shapes" in s:
      shapes=s["shapes"]
      if not isinstance(shapes,list) or len(shapes)!=len(args): raise ValueError(f"{entry['id']}: missing shape at stage {i}")
      for (role,access),tensor in zip(s["roles"],shapes):
        if access in ("constant","unused"): continue
        if not isinstance(tensor,dict) or not (tensor.get("bytes") or tensor.get("type") and tensor.get("ne")):
          raise ValueError(f"{entry['id']}: missing shape for {role}")
      launch=l.get("launch",{})
      shape=dict(shapes=shapes,family=ev["family"],pdl=launch.get("pdl",False),grid=launch.get("grid"))
      if operand_layout(ev["family"]).get("partial")==s["op"]:
        tile=stages[0]
        q=next((t for (role,_),t in zip(tile["roles"],tile["shapes"],strict=True) if role=="q"),None)
        if not q or tile["op"]!="tile": raise ValueError(f"{entry['id']}: missing split producer")
        dim,a,b,_=q["ne"]
        x,kv,z=ls[0]["launch"]["grid"]
        heads,cols=(a,b) if s["op"]=="combine" else (b,a)
        if min(dim,cols,heads,kv,x,z)<=0 or heads%kv: raise ValueError(f"{entry['id']}: invalid attention geometry")
        tiles=1
        if s["op"]=="combine":
          bm=(ev.get("axes") or {}).get("bm")
          if not bm: raise ValueError(f"{entry['id']}: missing attention bm")
          tiles=-(-(cols*(heads//kv))//bm)
        if tiles not in (x,z): raise ValueError(f"{entry['id']}: tile grid disagrees with attention geometry")
        shape["partials"]=dict(parts=x*z//tiles,dim=dim,heads=heads,columns=cols)
    result.append({"math": {"ordinal": i, "op": s["op"], "order": ev["order"], "facts": math["facts"], **shape,
                             "arguments": [dict(role=r, access=a, binding=b) for (r,a),b in zip(s["roles"], args)]}})
  if sha256_json([entry["id"], ev["family"], ev["order"], entry["match"], entry.get("scratch"), binding, math]) != ev.get("math_sha256"):
    raise ValueError(f"{entry['id']}: conflicting math or launch binding")
  return result


def _shared_args(item, entries):
  """Join external inputs by tensor contract across selectors. Preserve the actual slot for each entry."""
  ordinal = item["math"].get("ordinal")
  if ordinal is None: return
  rows = [entries[i] for i in item["entries"]]
  launches = [(e.get("launches") or [e])[ordinal] for e in rows]
  if not launches[0].get("launch") or any(l.get("launch") != launches[0]["launch"] or e.get("scratch") != rows[0].get("scratch")
                                            for e,l in zip(rows, launches)): return
  variants = [launch_math(e)[ordinal]["math"]["arguments"] for e in rows]
  if any(len(args) != len(variants[0]) for args in variants): return
  merged = []
  for group in zip(*variants):
    arg = group[0]
    if all(a == arg for a in group):
      merged.append(arg)
      continue
    contracts, slots = [], {}
    for e,a in zip(rows,group):
      b = a["binding"]
      if (a["access"] != "read" or a["role"] != arg["role"] or set(b) != {"node","src"}
          or not all(type(i) is int and i >= 0 for i in b.values())): return
      try:
        op = e["match"]["ops"][b["node"]]
        ext = op["src"][b["src"]]
        if not isinstance(ext, dict) or not ext.get("ext"): return
        contract = {k:op[k][b["src"]] for k in ("src_types","src_ne","src_nb","src_ne_min","src_ne_max") if k in op}
      except (IndexError, KeyError, TypeError): return
      if not all(contract.get(k) for k in ("src_types","src_ne","src_nb")): return
      contracts.append(dict(source=ext, **contract))
      slots[e["id"]] = b
    if any(c != contracts[0] for c in contracts): return
    merged.append(dict(arg, binding=dict(**contracts[0], by_entry=slots)))
  item["math"]["arguments"] = merged
  item["unknown"].remove("arguments")


def manifest_index(manifest:dict[str, Any] | None, op_prefix:str = "", loaded:list[str] | None = None) -> dict[str, dict[str, Any]]:
  """symbol -> {entry, sha256, ops} for every kernel the kernel list launches (rule 0). op_prefix: the engine's op-name
  prefix (data/kernel_registry.json manifest_op_prefix); loaded: the entry ids the engine's log says it loaded (None: not
  checked), an entry outside it is no kernel of this run."""
  out = {}
  for e in (manifest or {}).get("entries") or []:
    if loaded is not None and e["id"] not in loaded:
      continue
    ops = [o["op"].removeprefix(op_prefix) for o in (e.get("match") or {}).get("ops") or []]
    for l, facts in zip(e.get("launches") or [e], launch_math(e, required=False)):
      if "kernel" not in l: continue
      k = l["kernel"]
      item = {"entry": e["id"], "sha256": k.get("sha256"), "ops": ops, **facts}
      prev = out.get(k["symbol"])
      if prev and ("math" in item or "math" in prev or "entries" in prev) and prev != item:
        ids = prev.get("entries", [prev["entry"]])
        if e["id"] in ids or not facts or not ("math" in prev or "entries" in prev) or prev["sha256"] != item["sha256"]:
          raise ValueError(f"{k['symbol']}: conflicting math identity for {ids} and {e['id']}")
        item.update(entry=None, entries=ids+[e["id"]], ops=[op for op in prev["ops"] if op in ops])
        common = {key:v for key,v in item["math"].items() if prev.get("math", {}).get(key) == v}
        item["math"] = common
        item["unknown"] = ["entry"] + sorted(facts["math"].keys() - common.keys())
      out[k["symbol"]] = item
  entries = {e["id"]:e for e in (manifest or {}).get("entries") or []}
  for sym,item in out.items():
    if "arguments" in item.get("unknown", ()): _shared_args(item, entries)
    if "shapes" in item.get("unknown", ()):
      variants={}
      for i in item["entries"]:
        e=entries[i]
        for l,s in zip(e.get("launches") or [e],e["evidence"]["math"]["stages"],strict=True):
          if l["kernel"]["symbol"]!=sym: continue
          if not s.get("shapes"): raise ValueError(f"{i}: missing operand shapes for {sym}")
          variants[i]=dict(shapes=s["shapes"],grid=l["launch"]["grid"],rows=e["evidence"]["math"]["facts"].get("runtime_rows"))
      item["shape_variants"]=variants
  return out


def _rows(engine:str | list[str], vendor:str | None, field:str, table:dict[str, Any] | None = None) -> list[dict[str, Any]]:
  """The engine's `field` rows along its `also` chain, then the vendor's."""
  t = table or tb._table("kernel_registry.json")
  out = [r for _, e in tb.registry_engines(t, engine) for r in e.get(field) or []]
  return out + (((t.get("vendors") or {}).get(vendor or "") or {}).get(field) or [])


def rules(engine:str | list[str], vendor:str | None, table:dict[str, Any] | None = None) -> dict[str, Any]:
  """The origin and compute rows compiled, checked against the table's own lists (fail closed)."""
  t = table or tb._table("kernel_registry.json")
  comp = t["compute"]
  org, cmp_ = _rows(engine, vendor, "origins", t), _rows(engine, vendor, "compute_rows", t)
  if bad := [r for r in org if r["origin"] not in t["origin_kinds"]] + [r for r in cmp_ if set(r["compute"]) - set(comp["families"])] + \
            [o for o, fs in comp["ops"].items() if set(fs) - set(comp["families"])]:
    raise ValueError(f"kernel_registry.json: an origins or compute row names a kind or family the table does not list: {bad[0]}")
  rx = lambda r: (re.compile(r["pattern"]) if r.get("pattern") else None, re.compile(r["demangled"]) if r.get("demangled") else None)  # noqa: E731
  prefix = next((e["manifest_op_prefix"] for k in tb.engine_keys(engine) if "manifest_op_prefix" in (e := (t.get("engines") or {}).get(k) or {})), "")
  return {"origins": [(*rx(r), r) for r in org], "compute": [(*rx(r), r) for r in cmp_], "ops": comp["ops"], "op_prefix": prefix}


def _hit(p:re.Pattern | None, d:re.Pattern | None, symbol:str, demangled:str | None) -> bool:
  return (p is None or bool(p.search(symbol))) and (d is None or bool(d.search(demangled or ""))) and (p or d) is not None


def origin_of(symbol:str, demangled:str | None, index:dict[str, dict[str, Any]], rs:dict[str, Any]) -> dict[str, Any]:
  """{origin, and entry + sha256 (generated), module (mods) or library (vendor), by: the rule}."""
  if (e := index.get(symbol)):
    return {"origin": "generated", "entry": e["entry"], "sha256": e["sha256"], "by": "rule 0: the loaded kernel list",
            **{k:e[k] for k in ("math","entries","unknown","shape_variants") if k in e}}
  for p, d, r in rs["origins"]:
    if _hit(p, d, symbol, demangled):
      return {"origin": r["origin"], **{q: r[q] for q in ("module", "library") if q in r}, "by": "origins row"}
  return {"origin": "stock", "by": "no origins row and not in the kernel list"}


def families_of(symbol:str, demangled:str | None, index:dict[str, dict[str, Any]], rs:dict[str, Any]) -> list[str]:
  """The compute families (see the module); [] when no row says (U)."""
  if (e := index.get(symbol)):
    return sorted({f for o in e["ops"] for f in rs["ops"].get(o, [])})
  return next((list(r["compute"]) for p, d, r in rs["compute"] if _hit(p, d, symbol, demangled)), [])


# --- since: two maps' keys ---------------------------------------------------------------------------------------------

def keyed(rec:dict[str, Any]) -> dict[str, dict[str, Any]] | None:
  """A map record's keys: {key: {symbol, template, block, grid, origin, entry, sha256, ms_step}} (ms a step: mean over the
  windows of the key's rows, phases summed); None for a record with no per-kernel rows (made before them)."""
  ws = [w for w in rec.get("windows") or [] if "kernels" in w]
  if not ws:
    return None
  out: dict[str, dict[str, Any]] = {}
  for w in ws:
    for r in w["kernels"]:
      x = out.setdefault(r["key"], {q: r.get(q) for q in ("symbol", "template", "block", "grid")} | {"ms_step": 0.0, **{q: r["origin"].get(q) for q in ("origin", "entry", "sha256")}})
      x["ms_step"] += r["ms_step"] / len(ws)
  return out


def since(prev:dict[str, Any], cur:dict[str, Any]) -> dict[str, Any]:
  """new / gone / changed keys of cur against prev (see the module), each list largest ms first; {refused} when either
  record has no per-kernel rows."""
  a, b = keyed(prev), keyed(cur)
  if a is None or b is None:
    return {"refused": f"the {'previous' if a is None else 'current'} map has no per-kernel rows (a map made before kernel keys): run session-map on it again"}
  by = lambda m: collections.defaultdict(list, {s: [k for k in m if m[k]["symbol"] == s] for s in {x["symbol"] for x in m.values()}})  # noqa: E731
  pa, pb = by(a), by(b)
  ms = lambda m, ks: sum(m[k]["ms_step"] for k in ks)  # noqa: E731
  new = [{"key": k, "origin": b[k]["origin"], "ms_step": b[k]["ms_step"]} for s in pb if s not in pa for k in pb[s]]
  gone = [{"key": k, "origin": a[k]["origin"], "ms_step": a[k]["ms_step"]} for s in pa if s not in pb for k in pa[s]]
  changed = []
  for s in sorted(set(pa) & set(pb)):
    only_b, only_a = [k for k in pb[s] if k not in a], [k for k in pa[s] if k not in b]
    moved = [k for k in pb[s] if k in a and any(a[k][q] != b[k][q] for q in ("origin", "entry", "sha256"))]
    if not (only_b or only_a or moved):
      continue
    what = sorted({q for k in only_b for q in ("template", "block", "grid") if all(a[j][q] != b[k][q] for j in pa[s])} |
                  {q for k in moved for q in ("origin", "entry", "sha256") if a[k][q] != b[k][q]})
    changed.append({"symbol": s, "differs": what or ["shape set"], "keys": only_b + moved, "was": only_a + moved, "ms_step": ms(b, pb[s]), "previous_ms_step": ms(a, pa[s])})
  key_ms = lambda x: -x["ms_step"]  # noqa: E731
  wins = lambda m: [[w.get("window"), w.get("depth")] for w in m.get("windows") or []]  # noqa: E731
  return {"new": sorted(new, key=key_ms), "gone": sorted(gone, key=key_ms), "changed": sorted(changed, key=key_ms),
          "previous": prev.get("name"), "new_ms_step": sum(x["ms_step"] for x in new),
          "windows": {"previous": wins(prev), "current": wins(cur), "same": wins(prev) == wins(cur)}}


def since_lines(d:dict[str, Any]) -> list[str]:
  if d.get("refused"):
    return [f"since: refused: {d['refused']}"]
  out = [f"since {d.get('previous') or 'the previous map'}: {len(d['new'])} new keys ({d['new_ms_step']:.3f} ms a step), {len(d['gone'])} gone, {len(d['changed'])} symbols changed"]
  if not d["windows"]["same"]:
    out.append(f"  WARNING: the windows differ (previous {d['windows']['previous']}, this {d['windows']['current']}): a kernel another depth launches "
               "shows as new or changed; the since check is not gated")
  out += [f"  new     {x['ms_step']:.3f} ms  {x['origin']:<9} {x['key']}" for x in d["new"]]
  out += [f"  gone    {x['ms_step']:.3f} ms  {x['origin']:<9} {x['key']}" for x in d["gone"]]
  for x in d["changed"]:
    out.append(f"  changed {x['ms_step']:.3f} ms (was {x['previous_ms_step']:.3f})  {x['symbol']}: {', '.join(x['differs'])}")
    out += [f"            now {k}" for k in x["keys"]] + [f"            was {k}" for k in x["was"]]
  return out
