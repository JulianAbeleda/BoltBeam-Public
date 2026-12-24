"""ncu-store: agents' ncu requests on captured nodes (llama-node-replay alone under ncu: seconds a kernel, not a 258K prompt
replay), one ncu-collect a group of requests sharing build, capture, switches and cache control (the union of their kernels and
counter bundles, counter_registry.json ncu_bundles); a record a request at STORE/r/KEY.json, answered again with no GPU time
(store:KEY in ncu-audit --counters / ncu-sites). profile-consolidate-20261219: profile jobs held the lock 1.63 h at 5% util."""
from __future__ import annotations

import hashlib, json, os, pathlib, re, subprocess, time
from typing import Any, Mapping, Sequence

from boltbeam.profiler.ncu_audit import REGISTRY_PATH
from boltbeam.core.refused import Refused, owner_import   # owner tooling (exp only), refused by name where absent


def bundles(target:str, path:str | pathlib.Path = REGISTRY_PATH) -> dict[str, dict[str, Any]]:
  """The named counter bundles for a chip: metrics (kernel_diff: the chip's kernel_diff metric set), sections, source counters."""
  reg = json.loads(pathlib.Path(path).read_text())
  out = {}
  for name, b in reg["ncu_bundles"]["bundles"].items():
    metrics = b.get("metrics") or []
    if b.get("metric_set") == "kernel_diff":
      if target not in reg["kernel_diff"]["metric_sets"]: raise ValueError(f"no kernel_diff metric set for {target!r} in {path}")
      metrics = [d["metric"] for d in reg["kernel_diff"]["metric_sets"][target]]
    out[name] = {"metrics": metrics, "sections": bool(b.get("sections")), "source_counters": bool(b.get("source_counters"))}
  return out


def _sha(path:pathlib.Path, cache:dict[str, Any]) -> str:
  st = path.stat(); k = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
  if k not in cache:
    h = hashlib.sha256()
    with path.open("rb") as f:
      for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    cache[k] = h.hexdigest()
  return cache[k]


def identity(replay:str, capture:str, env:Mapping[str, str], ncu:str, cache:dict[str, Any]) -> dict[str, str]:
  """What decides the counters, as hashes: the build (the replay binary and the libraries beside it), the capture (its JSON
  and bytes), the switches (a file value, a kernel list, by its bytes) and the profiler (ncu --version)."""
  rp, cp = pathlib.Path(replay), pathlib.Path(capture)
  if not rp.is_file(): raise ValueError(f"--replay {replay}: no such file (a build's bin/llama-node-replay)")
  cap = json.loads(cp.read_text())
  if cap.get("schema") != "ggml_cuda.node_capture.v1": raise ValueError(f"{capture}: not a node capture (schema ggml_cuda.node_capture.v1)")
  h = lambda paths: hashlib.sha256("".join(_sha(p, cache) for p in paths).encode()).hexdigest()[:16]   # noqa: E731
  sw = [f"{k}={v}#{_sha(pathlib.Path(v), cache)[:16] if os.path.isfile(v) else ''}" for k, v in sorted(env.items())]
  return {"build": h(sorted({p.resolve() for p in [rp, *rp.parent.glob("lib*.so*")]})), "capture": h([cp, *(cp.parent / d["file"] for d in [*cap["src"], cap["out"]] if d)]),
          "env": hashlib.sha256("\n".join(sw).encode()).hexdigest()[:16], "ncu": subprocess.run([ncu, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1:]}


def make_request(*, replay:str, capture:str, kernel:str, bundle:str, target:str, env:Mapping[str, str], cache_control:str,
                 repeat:int, by:str | None, cache:dict[str, Any], ncu:str = "ncu") -> dict[str, Any]:
  if bundle not in bundles(target): raise ValueError(f"bundle {bundle!r}: one of {', '.join(bundles(target))} (counter_registry.json ncu_bundles)")
  re.compile(kernel)
  env = {k: os.path.abspath(v) if os.path.isfile(v) else v for k, v in env.items()}   # a file switch means the same file at serve
  ids = identity(replay, capture, env, ncu, cache)
  group = hashlib.sha256(json.dumps([ids, cache_control, repeat]).encode()).hexdigest()[:12]
  key = hashlib.sha256(json.dumps([group, kernel, bundle, target]).encode()).hexdigest()[:16]
  return {"schema": "boltbeam.ncu_request.v1", "key": key, "group": group, "ids": ids, "replay": str(pathlib.Path(replay).resolve()),
          "capture": str(pathlib.Path(capture).resolve()), "env": env, "kernel": kernel, "bundle": bundle, "target": target,
          "cache_control": cache_control, "repeat": repeat, "by": by, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


class Store:
  def __init__(self, root:str | pathlib.Path | None = None):
    from boltbeam.core.refused import box
    if not (where := root or os.environ.get("BOLTBEAM_NCU_STORE") or box("ncu_store")):
      raise Refused("ncu-store: no store folder: give --store or set $BOLTBEAM_NCU_STORE (no default: a store is the machine's own)")
    self.root = pathlib.Path(where)
    self._cache_path = self.root / "hash_cache.json"
    self.cache = json.loads(self._cache_path.read_text()) if self._cache_path.is_file() else {}

  def save_cache(self) -> None:
    self.root.mkdir(parents=True, exist_ok=True)
    tmp = self._cache_path.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(json.dumps(self.cache)); tmp.replace(self._cache_path)

  def record(self, key:str) -> pathlib.Path: return self.root / "r" / f"{key}.json"

  def requests(self) -> list[dict[str, Any]]:
    p = self.root / "requests.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.is_file() else []

  def pending(self) -> list[dict[str, Any]]:
    return list({r["key"]: r for r in self.requests() if not self.record(r["key"]).is_file()}.values())

  def add(self, req:Mapping[str, Any]) -> str:
    """STORED (answered, no GPU), PENDING (asked already) or QUEUED (appended for the next serve)."""
    self.save_cache()
    if self.record(req["key"]).is_file(): return "STORED"
    if any(r["key"] == req["key"] for r in self.pending()): return "PENDING"
    with (self.root / "requests.jsonl").open("a") as f: f.write(json.dumps(req) + "\n")   # one short append a request
    return "QUEUED"


def plan(reqs:Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
  """Requests grouped by build, capture, switches, cache control and repeats: one ncu run a group, the union of its
  kernels and of its bundles' counters."""
  groups: dict[str, dict[str, Any]] = {}
  for r in reqs:
    g = groups.setdefault(r["group"], {"group": r["group"], "replay": r["replay"], "capture": r["capture"], "env": r["env"],
                                       "cache_control": r["cache_control"], "repeat": r["repeat"], "requests": [], "metrics": [],
                                       "sections": False, "source_counters": False})
    b = bundles(r["target"])[r["bundle"]]
    g["requests"].append(r); g["metrics"] = list(dict.fromkeys([*g["metrics"], *b["metrics"]]))
    g["sections"] |= b["sections"]; g["source_counters"] |= b["source_counters"]
  for g in groups.values(): g["kernel"] = "regex:" + "|".join(f"(?:{k})" for k in dict.fromkeys(r["kernel"] for r in g["requests"]))
  return list(groups.values())


def serve(store:Store, *, mem_max:str, ncu:str = "ncu", dry_run:bool = False, collect=None, selected=()) -> dict[str, Any]:
  """Every pending request, one ncu-collect a group (collect: ncu_counters.collect, a parameter for tests). A record is
  written only when it holds launches, every counter asked, and the replay's node bytes equal the capture's output (the
  replay ran the node the engine ran); else the request stays pending and the reason goes to served.jsonl."""
  from boltbeam.profiler.ncu_counters import collect as ncu_collect
  collect, groups, done = collect or ncu_collect, plan(store.pending()), []
  if selected:
    missing = set(selected) - {g["group"] for g in groups}
    if missing: raise ValueError(f"groups not pending: {sorted(missing)}")
    groups = [g for g in groups if g["group"] in selected]
    for g in groups:
      if identity(g["replay"],g["capture"],g["env"],ncu,store.cache) != g["requests"][0]["ids"]:
        raise ValueError(f"stale build, capture, switches or profiler for {g['group']}")
  for g in groups:
    run = store.root / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{g['group']}"
    g["command"] = [g["replay"], "--arms", "node", "--repeat", str(g["repeat"]), "--out", str(run / "replay"), g["capture"]]
    if dry_run: continue
    t0, log = time.monotonic(), {"group": g["group"], "run": str(run), "keys": [r["key"] for r in g["requests"]]}
    try:
      doc = collect(g["command"], out=run / "ncu", side="ours", ncu=ncu, sudo_mem_max=None, user_mem_max=mem_max, env=g["env"],
                    kernel_name=g["kernel"], kernel_name_base="demangled", from_start=True, allow_replay=True, metrics=g["metrics"],
                    source_counters=g["source_counters"], with_sections=g["sections"], cache_control=g["cache_control"])
      c = pathlib.Path(g["capture"]); got = run / "replay" / f"{c.parent.name}.{c.stem}.node.bin"
      log["replay_matches_capture"] = got.is_file() and got.read_bytes() == (c.parent / json.loads(c.read_text())["out"]["file"]).read_bytes()
      missing = doc["provenance"].get("missing_metrics")
    except (RuntimeError, ValueError, OSError) as e: log["refused"] = f"ncu run failed: {e}"
    log["wall_s"] = round(time.monotonic() - t0, 1)
    for r in g["requests"] if "refused" not in log else ():
      rows = [x for x in doc["rows"] if re.search(r["kernel"], x.get("kernel") or "")]
      if why := (not rows and "no launch matched") or (missing and f"ncu reported no {missing}") or (not log["replay_matches_capture"] and "replay bytes differ from the capture's output"):
        log.setdefault("not_stored", {})[r["key"]] = why; continue
      store.record(r["key"]).parent.mkdir(parents=True, exist_ok=True)
      store.record(r["key"]).write_text(json.dumps({**doc, "rows": rows, "request": r, "store": {**log, "group_requests": len(g["requests"]), "served_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}}, indent=1) + "\n")
      done.append({"key": r["key"], "rows": len(rows), "group": g["group"], "wall_s": log["wall_s"]})
    g["log"] = log
    with (store.root / "served.jsonl").open("a") as f: f.write(json.dumps(log) + "\n")
  return {"groups": [{k: v for k, v in g.items() if k != "requests"} | {"keys": [r["key"] for r in g["requests"]]} for g in groups], "served": done}


def resolve(spec:str, what:str = "record", root:str | None = None) -> str:
  """store:KEY -> the stored record's path (what=record) or its ncu report with SourceCounters (what=report); else unchanged."""
  if not spec.startswith("store:"): return spec
  p = Store(root).record(spec[6:])
  if not p.is_file(): raise ValueError(f"{spec}: nothing stored under that key in {p.parent} (ncu-store show --pending)")
  if what == "record": return str(p)
  prov = json.loads(p.read_text())["provenance"]
  if not prov.get("source_csv"): raise ValueError(f"{spec}: collected without SourceCounters (bundle sites or kernel_diff has them)")
  return prov["source_report"]


def show_lines(store:Store, pending:bool = False, selected=None, ring=None, indexed=False) -> list[str]:
  if selected and pending: raise ValueError("use --pending alone or --group for stored launch limits")
  seen = set()
  if pending: return [f"PENDING {r['key']} {r['bundle']:<11} {r['kernel'][:40]:<40} {r['capture']}" for r in store.pending()]
  out = []
  for p in sorted((store.root / "r").glob("*.json"), key=lambda p: p.stat().st_mtime):
    rec = json.loads(p.read_text()); r, d = rec["request"], sorted(x["duration_us"] for x in rec["rows"] if x.get("duration_us"))
    if selected and r["group"] not in selected: continue
    seen.add(r["group"])
    out.append(f"{r['key']} {r['bundle']:<11} launches {len(rec['rows']):>3} median {d[len(d) // 2] if d else float('nan'):9.2f} us  "
               f"group wall {rec['store']['wall_s']:6.1f} s  {r['kernel'][:40]}  {p}")
    if selected:
      if ring or indexed:
        if identity(r["replay"],r["capture"],r["env"],"ncu",store.cache)!=r["ids"]: raise ValueError("profile analysis needs the profiled inputs and build")
        cap=json.loads(pathlib.Path(r["capture"]).read_text())
        if indexed: out.append("INDEXED "+json.dumps(indexed_traffic(cap,pathlib.Path(r["capture"]).parent,rec["rows"],r["cache_control"])))
      for kernel in sorted({x["kernel"] for x in rec["rows"]}):
        limits = {json.dumps(launch_limits(x,r["target"],(cap,ring) if ring else None),sort_keys=True) for x in rec["rows"] if x["kernel"]==kernel}
        out.extend(f"  {kernel} {v}" for v in sorted(limits))
  if selected and set(selected)-seen: raise ValueError(f"groups not stored: {sorted(set(selected)-seen)}")
  return out


def launch_limits(row, target, study=None):
  """Apply FutureSight's compiled-block rule to one measured launch. Residency is a bound, not achieved overlap."""
  from boltbeam.search.futuresight import LaunchDoesNotFit, launch_occupancy
  from boltbeam.search.target_fact_keys import read_launch_facts, target_row, OCCUPANCY_FACTS
  import math
  match = re.fullmatch(r"\(\s*(\d+),\s*(\d+),\s*(\d+)\s*\)",str(row.get("block")))
  if not match or min(map(int,match.groups()))<=0: raise ValueError("missing or invalid launch block dimensions")
  def count(key, minimum=0):
    n=row.get(key)
    if type(n) not in (int,float) or not math.isfinite(n) or n<minimum or int(n)!=n: raise ValueError(f"missing or invalid {key}")
    return int(n)
  chip=read_launch_facts(target_row(target)[1], OCCUPANCY_FACTS)
  res=dict(registers=count("registers_per_thread",1),static_shared=count("static_shared_bytes"))
  occ=launch_occupancy(chip,math.prod(map(int,match.groups())),res,count("dynamic_shared_bytes"))
  result=dict(**occ,shared_per_sm=chip["shared_mem_per_sm_bytes"],shared_left_after_one=chip["shared_mem_per_sm_bytes"]-occ["shared_a_block"])
  if study:
    from boltbeam import formats
    cap,(rows,chunk,slots)=study
    if len(cap.get("src",[]))<2 or not all(cap["src"][:2]): raise ValueError("missing activation or weight operand")
    x,w=cap["src"][:2]
    k,t,*tail=x["ne"]
    block=(formats.row(formats.canonical(w["type"])) or {}).get("block")
    elem=formats.elem_bytes(x["type"])
    warps=occ["warps_a_block"]
    if math.prod(map(int,match.groups()))!=warps*chip["warp_size"] or not block or not elem or tail!=[1,1] or min(k,t,rows,chunk,slots-1)<=0 or k%chunk or chunk%block[0] or w["ne"][0]!=k:
      raise ValueError("invalid staged activation or weight ring")
    fixed=int(k*t*elem)
    slot=rows*(chunk//block[0])*block[1]
    if fixed+warps*slots*slot!=count("dynamic_shared_bytes"): raise ValueError("warp ring disagrees with measured shared bytes")
    result["same_registers_estimate"]=[]
    for n in range(warps,warps*slots//2+1):
      depth=warps*slots//n
      threads=n*chip["warp_size"]
      if threads>chip["max_threads_per_block"]: break
      try: fit=launch_occupancy(chip,threads,res,fixed+n*depth*slot)
      except LaunchDoesNotFit: continue
      result["same_registers_estimate"].append(dict(warps=n,slots=depth,prefetch_bytes=n*(depth-1)*slot,shared=fit["shared_a_block"]))
  return result


def compare_pair(store, base, test, program=None):
  """Compare isolated launches only. Build and switches may vary and are reported."""
  import math, statistics
  arms, match = [], {}
  for key in (base,test):
    if not re.fullmatch("[0-9a-f]{16}", key): raise ValueError("expected stored profile key")
    doc=json.loads(store.record(key).read_text())
    r, rows=doc["request"],doc["rows"]
    if r.get("key")!=key or doc["store"].get("replay_matches_capture") is not True:
      raise ValueError(f"{key}: unverified replay")
    if not rows or len(rows)!=r.get("repeat") or len({(x.get("kernel"),x.get("grid"),x.get("block")) for x in rows})!=1:
      raise ValueError(f"{key}: expected one stable launch per repeat")
    for field in ("capture","ncu","target","cache_control","bundle","repeat"):
      value=(r["ids"] if field in ("capture","ncu") else r).get(field)
      if not value or match.setdefault(field,value)!=value: raise ValueError(f"{key}: missing or unmatched {field}")
    times=[x.get("duration_us") for x in rows]
    if not all(t and math.isfinite(t) and t>0 for t in times): raise ValueError(f"{key}: invalid duration")
    arms.append(dict(key=key,build=r["ids"]["build"],env=r["ids"]["env"],median_us=statistics.median(times),
                     **{k:rows[0][k] for k in ("kernel","grid","block")}))
    if program is not None: arms[-1]["traffic"]=_ring_traffic(program,match,len(arms)-1,arms[-1],rows)
  return dict(**match,arms=arms,saved_us=arms[0]["median_us"]-arms[1]["median_us"])


def _ring_traffic(program,match,index,arm,rows):
  """One activation copy per block, one weight read per product. Independent cache and DRAM counters."""
  import math,statistics
  from boltbeam import formats
  from boltbeam.profiler.ncu_audit import _BYTES
  projection_weight_bytes = owner_import("boltbeam.search.work_queue", "projection_weight_bytes")
  study=program["ring_profile"]
  expected=study["profile"]
  if any(match[k]!=expected[k] for k in ("target","capture","ncu","bundle")) or any(
      arm[k]!=expected["arms"][index][k] for k in ("kernel","build","env","block","grid")):
    raise ValueError("projection profile does not match capture, build or schedule")
  parts=[program["launches"][j]["projection"] for j in study["launches"]]
  if not parts or any(p!=parts[0] for p in parts): raise ValueError("mixed projection sites")
  p=parts[0]
  if p["T"]!=program["width"]: raise ValueError("projection width mismatch")
  weights=projection_weight_bytes(p)
  activation=p["T"]*p["K"]*formats.elem_bytes(p["activation"])
  dims=list(map(int,re.findall(r"\d+",arm["grid"])))
  if len(dims)!=3 or min(dims)<=0: raise ValueError("invalid projection grid")
  blocks=math.prod(dims)
  def med(metric,scales): return _median_counter(rows,metric,scales)
  l2=med("lts__t_sectors_srcunit_tex_op_read.sum",{"sector":32})
  dram=med("dram__bytes.sum",_BYTES)
  return dict(width=p["T"],weight_bytes=weights,activation_bytes=activation,staged_bytes=activation*blocks,
              l2_read_bytes=l2,l2_residual_bytes=l2-weights-activation*blocks,dram_read_write_bytes=dram,
              warp_instructions=med("smsp__inst_executed.sum",{"inst":1}),weight_gbs=weights/(1000*arm["median_us"]),
              dram_gbs=dram/(1000*arm["median_us"]),scope=study["scope"])

def _median_counter(rows,metric,scales):
  import math,statistics
  values=[]
  for r in rows:
    unit=r["metric_units"].get(metric,"").lower()
    value=r["metrics"].get(metric)
    if unit not in scales or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
      raise ValueError(f"missing or invalid {metric} ({unit})")
    values.append(value*scales[unit])
  return statistics.median(values)

def indexed_traffic(cap,root,rows,cache):
  import struct
  from boltbeam.workflow.routing import distinct
  projection_weight_bytes = owner_import("boltbeam.search.work_queue", "projection_weight_bytes")
  from boltbeam.profiler.ncu_audit import _BYTES
  pair=cap["op"]=="INDEXED_PAIR_GLU" and cap["fused"]==2
  if (not pair and (cap["op"]!="MUL_MAT_ID" or cap["fused"])) or not rows or len({(r["kernel"],r["grid"],r["block"]) for r in rows})!=1:
    raise ValueError("need one unfused indexed product or a captured indexed pair")
  w,_,ids=cap["src"][:3]
  k,t,a,b=ids["ne"]
  cols,n,e,z=w["ne"]
  size=projection_weight_bytes(dict(K=cols,products=[dict(format=w["type"],rows=n)]))
  if (ids["type"]!="i32" or (a,b,z)!=(1,1,1) or ids["nb"][:2]!=[4,4*k] or ids["bytes"]!=4*k*t
      or w["nb"][1:3]!=[size//n,size] or cap["out"]["ne"]!=[n,k,t,1]): raise ValueError("unsupported indexed strides or shape")
  if pair:
    half,rem=divmod(len(cap["src"]),2)
    if (rem or half<3 or cap["src"][half+1:half+3]!=[None,None] or
        any(cap["src"][half][k]!=w[k] for k in ("type","ne","nb"))): raise ValueError("invalid indexed pair")
    size*=2
  data=(root/ids["file"]).read_bytes()
  if len(data)!=ids["bytes"]: raise ValueError("truncated index plane")
  count=len(distinct(struct.unpack(f"<{k*t}i",data),k,t,e))
  import statistics, math
  times=[r["duration_us"] for r in rows]
  if not all(t and t>0 and math.isfinite(t) for t in times): raise ValueError("invalid profile duration")
  us=statistics.median(times)
  common=dict(width=t,products=2 if pair else 1,cache=cache,slots=k*t,distinct=count,unique_bytes=count*size,slot_bytes=k*t*size,
              median_us=us,unique_weight_gbs=size*count/(1000*us))
  stall="smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
  if stall in rows[0]["metrics"]:
    common["long_scoreboard"]=_median_counter(rows,stall,{"inst":1,"":1})
    if "dram__bytes.sum" not in rows[0]["metrics"]: return common
  dram=_median_counter(rows,"dram__bytes.sum",_BYTES)
  l2=_median_counter(rows,"lts__t_sectors_srcunit_tex_op_read.sum",{"sector":32})
  return dict(**common,dram_gbs=dram/(1000*us),
              dram_read_write_bytes=dram,l2_read_bytes=l2,dram_minus_unique_bytes=dram-count*size,
              scope="All DRAM traffic less logical unique weights includes activations, outputs and cache effects.")
