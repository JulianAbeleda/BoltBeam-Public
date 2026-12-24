"""search/kernel_list: reading a kernel list (boltbeam.kernel_manifest.v1-v5, schemas/kernel_manifest_v2.schema.json), what
the engine's kernel hook loads: its schemas, an entry's kernels, its own build, the stream-frontier contract, the extent
grammar and its load-time bounds, and upgrade() of an older list. Product: session-ab, the list gate, routing and the
ncu audit read lists with it; writing one (search/manifest_writer, the generator glue) is owner tooling and re-exports
these names."""
from __future__ import annotations

import json, pathlib
from collections.abc import Mapping
from typing import Any

from boltbeam.target.targets import compiler_arch

SCHEMA, V1, V3 = "boltbeam.kernel_manifest.v2", "boltbeam.kernel_manifest.v1", "boltbeam.kernel_manifest.v3"
V4, V5 = "boltbeam.kernel_manifest.v4", "boltbeam.kernel_manifest.v5"   # v5: v4 + a route ladder (entry width / activation_policy, selectors: the generator's width_family); frontier optional


def is_kernel_list(document) -> bool:
  """A JSON document is a kernel list: it has entries and no schema other than a kernel_manifest one (a machine check or
  other report written beside the list, with entries of its own, is not one)."""
  return isinstance(document, dict) and bool(document.get("entries")) and str(document.get("schema") or "boltbeam.kernel_manifest").startswith("boltbeam.kernel_manifest")
FRONTIER = "requires_stream_frontier"
FRONTIER_CONTRACT = "cuda.plain_frontier.v1"


BUILD_KEYS = ("file", "sha256", "symbol")
NEEDS = {"": ("id", "target", "match", "kernel", "launch", "args", "evidence"), "kernel": ("file", "sha256", "symbol", "format"), "match": ("ops", "outputs"), "launch": ("grid", "block")}
LAUNCH_NEEDS = {"": ("kernel", "launch", "args"), "kernel": NEEDS["kernel"], "launch": NEEDS["launch"]}   # one launch of a launches entry


def kernels(e:Mapping[str, Any]) -> list[dict[str, Any]]:
  """An entry's kernels in launch order: its launches' (hook R5; a kv_stream step has none), else its one kernel."""
  return [q["kernel"] for q in e["launches"] if "kv_stream" not in q] if "launches" in e else [e["kernel"]]



def _build(e:Mapping[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
  """An entry's own build as builds[arch] holds it: its kernel's file, sha256 and symbol; a launches entry's a list, one a launch."""
  got = [{k: x.get(k) for k in BUILD_KEYS} for x in kernels(e)]
  return got if "launches" in e else got[0]


def _builds(b:Any) -> list[dict[str, Any]]:
  return b if isinstance(b, list) else [b]



def arch_of(target:str) -> str:
  """A kernel list entry's target (a BoltBeam target id) as the chip architecture its builds are keyed by."""
  if not (arch := compiler_arch(target)):  # the row's compiler_arch, else the arch its id spells (nvidia_sm89, amd_gfx1201)
    raise ValueError(f"data/targets.json gives {target} no compiler_arch and its id spells none: the arch its kernel is built for is not known")
  return str(arch)


def _own_build(e:Mapping[str, Any]) -> None:
  """An entry whose builds name its target's arch must name its kernel there; a launches entry's builds are lists (one
  build a launch), a single kernel's one build."""
  if bad := [a for a, b in (e.get("builds") or {}).items() if isinstance(b, list) != ("launches" in e)]:
    raise ValueError(f"entry {e['id']!r}: its builds for {', '.join(bad)} are not {'one a launch' if 'launches' in e else 'one build'}")
  if e.get("builds") and not any(x.get("placeholder") for x in kernels(e)) and (b := e["builds"].get(arch_of(e["target"]))) is not None \
     and [{k: x.get(k) for k in BUILD_KEYS} for x in _builds(b)] != _builds(_build(e)):
    raise ValueError(f"entry {e['id']!r}: its build for {arch_of(e['target'])} is not its kernel (file, sha256, symbol)")



def frontier_launches(entry:Mapping[str, Any]) -> list[Mapping[str, Any]]:
  return [q for q in entry.get("launches") or [] if FRONTIER in (q.get("launch") or {})]


def validate_frontiers(doc:Mapping[str, Any]) -> None:
  """Validate wire coordinates. Physical aliasing and graph edges belong to the native hook."""
  if FRONTIER in doc or FRONTIER in (doc.get("engine") or {}):
    raise ValueError("stream-frontier contract belongs in a launches entry's launch configuration")
  guarded = []
  for entry in doc.get("entries") or []:
    if any(FRONTIER in row for row in (entry, entry.get("launch") or {}, *(entry.get("launches") or []))):
      raise ValueError("stream-frontier contract belongs in a launches entry's launch configuration")
    for launch in entry.get("launches") or []:
      config = launch.get("launch") or {}
      if "immutable_prewait" in config and FRONTIER not in config:
        raise ValueError("immutable pre-wait requires a stream frontier")
    guarded.extend((entry, q) for q in frontier_launches(entry))
  if doc.get("schema") != V5 and bool(guarded) != (doc.get("schema") == V4):
    raise ValueError("not a kernel list: v4 requires a stream-frontier contract, and a stream-frontier contract requires v4")
  for entry, launch in guarded:
    config = launch["launch"]
    guard = config[FRONTIER]
    cert = config.get("immutable_prewait")
    if ("kv_stream" in launch or not isinstance(guard, dict) or set(guard) != {"contract", "reads"} or
        guard["contract"] != FRONTIER_CONTRACT or launch["launch"].get("pdl") is not True or
        not isinstance(guard["reads"], list) or bool(guard["reads"]) == ("immutable_prewait" in config)):
      raise ValueError(f"{entry['id']}: invalid required stream-frontier contract")
    ops = entry["match"]["ops"]

    def outside(ref):
      node, src = ref.get("node"), ref.get("src")
      if type(node) is int and type(src) is int and 0 <= node < len(ops) and src >= 0:
        sources = ops[node].get("src") or []
        if src < len(sources) and isinstance(sources[src], dict) and set(sources[src]) == {"ext"}:
          return node, src
      return None

    args = launch["args"]
    writes = {outside(a) for a in args if a.get("writes") is True}
    inputs = {outside(a) for a in args if a.get("writes") is not True}
    reads = [outside(ref) if isinstance(ref, dict) and set(ref) == {"node", "src"} else None for ref in guard["reads"]]
    if not writes or None in writes or None in reads or len(set(reads)) != len(reads) or not set(reads) <= inputs - writes:
      raise ValueError(f"{entry['id']}: stream-frontier needs distinct outside read arguments and owning outside writes")
    if "immutable_prewait" in config:
      if (len(ops) != 1 or not isinstance(cert, dict) or set(cert) != {"contract", "kernel_sha256", "reads"} or
          cert["contract"] != "cuda.immutable_prewait.v1" or cert["kernel_sha256"] != launch["kernel"]["sha256"] or
          not isinstance(cert["reads"], list) or not cert["reads"]):
        raise ValueError(f"{entry['id']}: invalid immutable pre-wait certificate")
      seen = set()
      for read in cert["reads"]:
        if (not isinstance(read, dict) or set(read) != {"argument", "end"} or type(read["argument"]) is not int or
            type(read["end"]) is not int or not 0 < read["end"] < (1 << 64) or
            not 0 <= read["argument"] < len(args) or read["argument"] in seen):
          raise ValueError(f"{entry['id']}: invalid immutable pre-wait byte window")
        arg = args[read["argument"]]
        if set(arg) != {"node", "src"} or outside(arg) is None or outside(arg) in writes:
          raise ValueError(f"{entry['id']}: immutable pre-wait requires a direct read-only argument")
        seen.add(read["argument"])


_REGION = pathlib.Path(__file__).resolve().parents[1] / "data" / "region.json"   # owner data (exp only): each engine's registered cast
_CAST_SOURCES = {key: (r["op"], r["src"]) for key, row in json.loads(_REGION.read_text())["engines"].items()
                 if (r := (row.get("region_match") or {}).get("cast_self_source"))} if _REGION.exists() else {}


def cast_self_source(op:str, src:int, engine:str | None = None) -> bool:
  """An unbound entry can name a registered cast. A bound list must use its own engine's mapping."""
  if not _REGION.exists():
    raise ValueError("an extent wired to its own node needs data/region.json's cast_self_source rows: owner data, not in this build")
  return (op, src) in _CAST_SOURCES.values() if engine is None else _CAST_SOURCES.get(engine) == (op, src)


def extent_spec(value:Any, use:str, v3:bool = False) -> tuple[tuple[int,int,int],tuple[int,int,int]]:
  """The native ext-extent.h wire grammar; no expression or mixed-pointer selectors."""
  if use not in ("grid","scalar","relation"): raise ValueError("unknown extent use")
  if isinstance(value,Mapping):
    ref = value.get("ne")
    allowed = {"ne","mul","div","add"} | ({"type"} if use=="scalar" else set())
    if v3 and (set(value)-allowed or value.get("type","i32")!="i32"):
      raise ValueError("unknown extent transform field or scalar type (i32 required)")
    if not v3 and ("mul" in value or "add" in value or use=="relation" or use!="grid" and "div" in value):
      raise ValueError("extent transforms require boltbeam.kernel_manifest.v3")
    if not v3 and use=="grid" and (type(value.get("div")) is not int or not 1 <= value["div"] <= (1<<31)-1):
      raise ValueError("legacy extent grids require div an integer 1..2^31-1")
    transform = tuple(value.get(k,d) for k,d in (("mul",1),("div",1),("add",0)))
    if any(type(x) is not int or not low <= x <= (1<<63)-1 for x,low in zip(transform,(1,1,0))):
      raise ValueError("extent coefficients need positive int64 mul/div and nonnegative int64 add")
  else:
    if use!="relation": raise ValueError("grid and scalar extents need an object")
    ref,transform = value,(1,1,0)
  if not isinstance(ref,(list,tuple)) or len(ref)!=3 or any(type(x) is not int for x in ref) or not 0 <= ref[0] <= (1<<31)-1 or not -1 <= ref[1] <= (1<<31)-1 or not 0 <= ref[2] < 4:
    raise ValueError("an extent reference is [node, src, dim] inside int32 node/src and dim0..3")
  return tuple(ref),transform


def extent_apply(value:int, transform:tuple[int,int,int], limit:int = (1<<63)-1) -> int:
  """Checked signed-int64 product BEFORE division, then ceil and checked addition."""
  maximum = (1<<63)-1
  if type(value) is not int or not 1 <= value <= maximum or type(limit) is not int or not 1 <= limit <= maximum or len(transform)!=3 or any(type(x) is not int or not low <= x <= maximum for x,low in zip(transform,(1,1,0))):
    raise ValueError("extent value/transform/limit must fit positive native int64 geometry")
  mul,div,add = transform
  if value > maximum//mul: raise ValueError("extent product overflows int64 before division")
  product = value*mul
  divided = product//div + (product%div != 0)
  if divided > maximum-add: raise ValueError("extent addition overflows int64")
  result = divided+add
  if result > limit: raise ValueError("extent result exceeds native scalar/grid int32 or relation int64 limit")
  return result


def extent_bound(ops:list, value:Any, use:str, v3:bool = False, *, engine:str | None = None) -> int:
  """Load-time native bound: a wired source uses its producer's own extent."""
  (node,src,dim),transform = extent_spec(value,use,v3)
  if node>=len(ops) or src>=len(ops[node].get("src_types") or []) or src>=0 and ops[node]["src_types"][src] is None:
    raise ValueError("extent reference names a tensor outside the window or unset source")
  op = ops[node]
  wire = ((op.get("src") or [])+[None]*(src+1))[src] if src>=0 else None
  if isinstance(wire,Mapping) and "node" in wire:
    producer = wire["node"]
    if type(producer) is not int or not 0 <= producer <= node or producer>=len(ops) or producer==node and not cast_self_source(op["op"],src,engine):
      raise ValueError("extent wired source names an invalid producer")
    op,src = ops[producer],-1
  shape = op["ne"] if src<0 else op["src_ne"][src]
  bounds = op.get("ne_max") if src<0 else ((op.get("src_ne_max") or [])+[[]]*(src+1))[src]
  actual = (list(shape)+[1]*4)[dim]
  if actual==-1:
    if not isinstance(bounds,list) or dim>=len(bounds) or type(bounds[dim]) is not int or not 2 <= bounds[dim] <= (1<<63)-1:
      raise ValueError("wildcard extent requires an explicit int64 bound at least 2")
    maximum = bounds[dim]
  else: maximum = actual if v3 or use=="scalar" else 0
  return extent_apply(maximum,transform,(1<<63)-1 if use=="relation" else (1<<31)-1)


def entry_extents(entry:Mapping[str,Any], v3:bool = False, *, engine:str | None = None) -> None:
  """Validate every extent term at the hook's load-time bounds, without comparing unequal maxima."""
  ops = entry["match"]["ops"]; multi = "launches" in entry
  if multi and (not isinstance(entry["launches"],list) or not entry["launches"]): raise ValueError("launches must be a nonempty array")
  for op in ops:
    for stride in op.get("nb") or []:
      if isinstance(stride, Mapping):
        if not multi or not v3: raise ValueError("derived layout needs v3 launches")
        extent_bound(ops,stride,"relation",v3,engine=engine)
  groups = entry["match"].get("same_extents",[])
  if not isinstance(groups,list): raise ValueError("same_extents must be groups")
  for group in groups:
    if not multi or not isinstance(group,list) or len(group)<2: raise ValueError("same_extents needs at least two members in a launches entry")
    for member in group: extent_bound(ops,member,"relation",v3,engine=engine)
  for launch in entry.get("launches") or [entry]:
    if "kv_stream" in launch: continue
    if v3 and (not isinstance(launch["launch"]["grid"],list) or len(launch["launch"]["grid"])!=3): raise ValueError("v3 grid needs three dimensions")
    for grid in launch["launch"]["grid"]:
      if isinstance(grid,Mapping):
        if not multi: raise ValueError("extent grid needs a launches entry")
        extent_bound(ops,grid,"grid",v3,engine=engine)
      elif v3 and (type(grid) is not int or not 1 <= grid <= (1<<31)-1):
        raise ValueError("v3 grid constants must be positive int32")
    for arg in launch.get("args") or []:
      if any(k in arg for k in ("mul","div","add")) and (not v3 or "ne" not in arg):
        raise ValueError("extent arithmetic requires a v3 ne scalar argument")
      if "ne" in arg:
        if not multi: raise ValueError("extent scalar needs a launches entry")
        extent_bound(ops,arg,"scalar",v3,engine=engine)


def requires_extent_v3(entry:Mapping[str,Any]) -> bool:
  if not isinstance(entry.get("match"),Mapping): return False
  groups = entry["match"].get("same_extents") or []
  if isinstance(groups,list) and any(isinstance(member,Mapping) for group in groups if isinstance(group,list) for member in group): return True
  for launch in entry.get("launches") or [entry]:
    if "kv_stream" in launch: continue
    if any(any(k in arg for k in ("mul","div","add")) for arg in launch.get("args") or []): return True
    geometry = launch.get("launch")
    if not isinstance(geometry,Mapping): continue
    if any(isinstance(grid,Mapping) and ("mul" in grid or "add" in grid or "div" not in grid) for grid in geometry.get("grid") or []): return True
  try: entry_extents(entry)
  except (ValueError,TypeError,KeyError,IndexError):
    try: entry_extents(entry,True)
    except (ValueError,TypeError,KeyError,IndexError): return False
    return True
  return False


def upgrade(doc:Mapping[str, Any]) -> dict[str, Any]:
  """Read a kernel list, upgrading legacy v1 to v2 and preserving explicit newer contracts."""
  if doc.get("schema") not in (V1, SCHEMA, V3, V4):
    raise ValueError(f"not a kernel list ({V1}, {SCHEMA}, {V3} or {V4}): {doc.get('schema')!r}")
  for e in doc["entries"]:
    needs = [(e, {"": ("id", "target", "match", "launches", "evidence"), "match": NEEDS["match"]} if "launches" in e else NEEDS, "")]
    needs += [(q, LAUNCH_NEEDS, f"launch {i}'s ") for i, q in enumerate(e.get("launches") or []) if "kv_stream" not in q]
    for x, need, who in needs:
      for part, keys in need.items():
        if miss := [k for k in keys if k not in (x[part] if part else x)]:
          raise ValueError(f"entry {e.get('id')!r}: {who}{part or 'the entry'} has no {', '.join(miss)}")
    if "launches" in e and (not kernels(e) or any(k in e for k in ("kernel", "launch", "args"))):
      raise ValueError(f"entry {e.get('id')!r}: launches, with a kernel, in place of kernel / launch / args")
    _own_build(e)
    if doc["schema"] in (V3, V4): entry_extents(e,True,engine=doc["engine"].get("name"))
    elif requires_extent_v3(e): raise ValueError("extent transforms require boltbeam.kernel_manifest.v3")
  validate_frontiers(doc)
  return {"schema": SCHEMA if doc["schema"] == V1 else doc["schema"], "engine": dict(doc["engine"]), "entries": [dict(e) for e in doc["entries"]]}
