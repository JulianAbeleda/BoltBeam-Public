"""`boltbeam routing MODEL --engine E`: a routing profile of the model on real text (roofline/routing_profile.py), from
the engine's own record through its adapter (data/routing_adapters.json), saved where the prompt limit, the offload
plan and tune find it (~/.boltbeam/routing/<model id>.json). Engine-blind: an engine is a row and its adapter module."""
from __future__ import annotations

import importlib
import collections
import hashlib
import json
import pathlib
import statistics
import struct
from typing import Any

from boltbeam.core.canonical import sha256_file
from boltbeam.core.refused import Refused
from boltbeam.roofline import routing_profile as rp
from boltbeam.core.refused import owner_import   # owner tooling (exp only), refused by name where absent

TABLE = pathlib.Path(__file__).resolve().parents[1] / "data" / "routing_adapters.json"
CORPUS = pathlib.Path(__file__).resolve().parents[1] / "data" / "gate_corpus.json"
TOKENS = 10000


def table() -> dict[str, Any]:
  return json.loads(TABLE.read_text())["engines"]


def engines() -> list[str]:
  return sorted(table())


def distinct(pairs,k,t,n):
  if not (0<k<=n and t>0 and len(pairs)==k*t): raise ValueError("invalid routing dimensions")
  unique=sorted(set(pairs))
  if unique[0]<0 or unique[-1]>=n or any(len(set(pairs[i:i+k]))!=k for i in range(0,t*k,k)):
    raise ValueError("expert ID outside range or repeated within a token")
  return unique


def check_plan(pairs,k,unique,plan,layout):
  """Rebuild live plan fields from the independently captured ID plane. Unused slots have no contract."""
  p=len(pairs)
  order=sorted(range(p),key=pairs.__getitem__)
  starts=[i for i,j in enumerate(order) if not i or pairs[j]!=pairs[order[i-1]]]
  expected={"n_groups":[len(unique)],"start":starts+[p,p],"expert":unique,
            "tok":[j//k for j in order],"dst":order}
  words=struct.unpack(f"<{layout['plan_ints']-2*p}i",plan)
  for field,values in expected.items():
    at=layout[field]-2*p
    if at<0 or list(words[at:at+len(values)])!=values:
      raise ValueError(f"captured expert plan disagrees on {field}")
  return sum(map(len,expected.values()))


def selected_experts(entry, capture,layout=None):
  """A union across actual tokens within one dispatch, never across layers or successive visits."""
  src, facts = capture["inputs"], entry["evidence"]["math"]["facts"]
  if "experts_ids" not in src: raise ValueError(f"{entry['id']}: missing expert IDs")
  ids=src["experts_ids"]
  k,t,_,_=facts["routed_shape"]
  n,=set(src[r]["ne"][2] for r in ("experts_gate_up","experts_down"))
  if ids["ne"]!=[k,t,1,1] or ids["nb"][:2]!=[4,4*k] or ids["type"]!="i32":
    raise ValueError("invalid expert ID layout")
  file=pathlib.Path(ids["file"])
  if not (0<k<=n and t>0): raise ValueError("invalid routing dimensions")
  raw=file.read_bytes()
  pairs=struct.unpack(f"<{t*k}i",raw)
  unique=distinct(pairs,k,t,n)
  result=dict(width=t,top_k=k,n_expert=n,distinct=len(unique),selected=unique,source=str(file),source_sha256=sha256_file(file))
  if layout:
    from boltbeam import formats
    plan=src["experts_plan"]
    if plan["type"]!="i32" or plan["nb"][0]!=4 or plan["ne"]!=[layout["plan_ints"]-2*k*t,1,1,1]:
      raise ValueError("invalid plan geometry")
    path=pathlib.Path(plan["file"])
    result["plan_words_checked"]=check_plan(pairs,k,unique,path.read_bytes(),layout)
    result["plan_sha256"]=sha256_file(path)
    sizes={}
    for role in ("experts_gate_up","experts_down"):
      w=src[role]
      block,size=formats.require(w["type"].upper(),role)["block"]
      a,b,_,_=w["ne"]
      if a%block or a//block*size*b>w["nb"][2]: raise ValueError(f"{role}: weight geometry")
      sizes[role]=len(unique)*(a//block)*size*b
    result["matrix_bytes"]=sizes
  return result


def route_rows(doc):
  """Bind select's packed IDs and the downstream plan view using only sealed math and launch contracts."""
  from boltbeam.workflow.kernel_keys import launch_math
  routes,consumers={},{}
  symbols=collections.Counter()
  for e in doc["entries"]:
    launches=e.get("launches") or [e]
    symbols.update(l["kernel"]["symbol"] for l in launches)
    facts=((e.get("evidence") or {}).get("math") or {}).get("facts")
    if not isinstance(facts,dict): raise ValueError(f"{e['id']}: missing math facts")
    if "routed_shape" in facts:
      launch_math(e)
      k,t,a,b=facts["routed_shape"]
      op,=e["match"]["ops"]
      stage=e["evidence"]["math"]["stages"][0]
      if (stage["op"]!="gate_up" or stage["roles"][0]!=["experts_plan","read"] or
          launches[0]["args"][0]!={"node":0,"src":op["src"].index({"ext":"experts_plan"})} or a*b!=1):
        raise ValueError(f"{e['id']}: expert plan ABI")
      n,=set(op["src_ne"][op["src"].index({"ext":r})][2] for r in ("experts_gate_up","experts_down"))
      if (k,t,n) in consumers: raise ValueError("ambiguous expert consumer")
      consumers[k,t,n]=(e["id"],launches[0]["kernel"]["symbol"],op["src_ne"][launches[0]["args"][0]["src"]])
    elif "ids" in (facts.get("layout") or {}):
      launch_math(e)
      layout,s=facts["layout"],facts["shape"]
      k,t,n=s["k"],s["T"],s["E"]
      op,=e["match"]["ops"]
      stage=e["evidence"]["math"]["stages"][-1]
      if (stage["op"]!="select" or stage["roles"][0]!=["plan","write"] or launches[-1]["args"][0]!={"node":0,"src":-1}
          or op["type"]!="i32" or op["ne"]!=[layout["buffer_ints"],1,1,1] or e["match"]["outputs"]!=[0]
          or (layout["ids"],layout["weights"],layout["n_groups"])!=(0,k*t,2*k*t)
          or not 2*k*t<layout["plan_ints"]<=layout["buffer_ints"] or not 0<k<=n or t<1):
        raise ValueError(f"{e['id']}: router output ABI")
      if (k,t,n) in routes: raise ValueError("ambiguous router")
      routes[k,t,n]=(e["id"],launches[-1]["kernel"]["symbol"],layout)
  if not routes or routes.keys()!=consumers.keys(): raise ValueError("incomplete router to expert mapping")
  rows={}
  for (k,t,n),(key,symbol,layout) in routes.items():
    entry,consumer,view=consumers[k,t,n]
    if symbols[symbol]!=1 or symbols[consumer]!=1 or view!=[layout["plan_ints"]-2*k*t,1,1,1]:
      raise ValueError(f"{key}: ambiguous symbol or wrong plan view")
    rows[symbol]=dict(entry=key,expert=entry,consumer=consumer,bytes=4*layout["buffer_ints"],width=t,top_k=k,n_expert=n)
  return rows


def parse_observations(path,rows,spans,checks):
  """Include warmup in completeness checks. Only attribute launches inside one measured turn."""
  seen=collections.Counter()
  samples=[]
  last=end=0
  with path.open() as lines:
    for i,line in enumerate(lines):
      fields=line.split()
      if end: raise ValueError("data past observation footer")
      if fields==["end",str(i)]:
        end=i
        continue
      index,time,symbol,groups,*raw=fields
      r=rows[symbol]
      stamp=int(time)
      if int(index)!=i or stamp<last: raise ValueError("out-of-order router observation")
      last=stamp
      pairs=list(map(int,raw))
      ids=distinct(pairs,r["top_k"],r["width"],r["n_expert"])
      if int(groups)!=len(ids): raise ValueError("distinct experts disagree with plan group count")
      seen[symbol]+=1
      turns=[int(t) for t,v in spans.items() if v["start_us"]<=stamp<v["end_us"]]
      if not turns: continue
      turn,=turns
      samples.append(dict(entry=r["expert"],ordinal=seen[symbol]-1,turn=turn,us=stamp,width=r["width"],distinct=len(ids),selected=ids,
                          ids_sha256=hashlib.sha256(struct.pack(f"<{len(pairs)}i",*pairs)).hexdigest()))
  if not end or not samples: raise ValueError("missing observation footer or measured launches")
  for symbol,r in rows.items():
    for key in (r["entry"],r["expert"]):
      if seen[symbol]!=checks.get(key,{}).get("checks",0): raise ValueError(f"{key}: observed count differs from final CHECK")
  return dict(scope="host CHECK router plans",step_join=False,observed=end,samples=samples)


def device_plan_events(events,rows,spans,checks,*,samples=None,traffic=None):
  """Check the complete observer stream against *both* endpoints of each routed plan."""
  by_id={r["entry"]:r for r in rows.values()}
  seen=collections.Counter()
  last=0
  turns=collections.defaultdict(list)
  for v in events:
    key=v["entry"]
    r=by_id[key]
    if any(type(v[k]) is not int for k in ("width","top_k","n_expert","ordinal","visit","us","distinct")) or (
        v["ordinal"]!=seen[key] or v["us"]<=last or any(v[k]!=r[k] for k in ("width","top_k","n_expert"))):
      raise ValueError(f"{key}: unexpected routing order or shape")
    seen[key]+=1
    last=v["us"]
    ids=v["ids"]
    unique=distinct(ids,r["top_k"],r["width"],r["n_expert"]) if all(type(i) is int for i in ids) else None
    if not unique or len(unique)!=v["distinct"]:
      raise ValueError(f"{key}: group count differs from selected experts")
    hits=[int(t) for t,span in spans.items() if span["start_us"]<=last<span["end_us"]]
    if hits:
      turn,=hits
      turns[turn].append((key,v["distinct"],v["visit"]))
      if traffic is not None: traffic.setdefault(turn,[]).append((v["visit"],v["width"],v["n_expert"],unique))
      if samples is not None:
        samples.append(dict(entry=r["expert"],turn=turn,ordinal=v["ordinal"],
                            ids_sha256=hashlib.sha256(struct.pack(f"<{len(ids)}i",*ids)).hexdigest()))
  for r in rows.values():
    for key in (r["entry"],r["expert"]):
      if seen[r["entry"]]!=checks.get(key,{}).get("checks",0):
        raise ValueError(f"{key}: routed launches differ from archive CHECK")
  if not turns: raise ValueError("no routed launches inside request spans")
  return turns


def _route_span(ref,requests,diagnostic,observed,turns):
  """A suffix still depends on the entire recorded prefix, including the context fill."""
  lo,hi=ref["turns"]
  if (lo<1 or hi<lo or [t["i"] for t in turns]!=list(range(lo,hi+1)) or
      diagnostic["turns"]!=[lo,len(observed["turns"])] or len(requests["turns"])<hi or
      requests.get("seed")!=observed.get("seed") or requests.get("system")!=observed.get("system") or requests["turns"][:hi]!=observed["turns"][:hi]):
    raise ValueError("route replay range or recorded prefix differs")


def device_plan_session(source,diagnostic,manifest,*,reference=None,traffic=None):
  """Diagnostic clocks never supply timing. Only route counts from replay of the same work can transfer."""
  rv = owner_import("boltbeam.workflow.round_verify"); aw = owner_import("boltbeam.workflow.archive_window")
  from boltbeam.workflow.session_compare import runs_of
  snap=rv.Snapshots()
  (_,_,a),=runs_of("signed="+source)
  ref=snap.read(pathlib.Path(a["folder"])/"session_ab.json")["inputs"]
  start=ref["turns"][0]
  if start!=1 and reference: raise ValueError("reference comparison requires a complete route observation")
  f,checks,_,_=rv._archived_run(pathlib.Path(diagnostic),snap,**({"route_start":start} if start!=1 else {}))
  b=f.arm
  label=table()[f.engine]["device_plan_event"]
  if not b["valid"] or b["switches"].get(label)!="1": raise ValueError("missing diagnostic route observation switch")
  path,=a["kernels"]
  signed=snap.read(pathlib.Path(path))
  if snap.hashes[str(path)]!=a["files"][path] or signed["engine"]!=manifest["engine"]:
    raise ValueError("changed signed list or wrong annotation engine")
  def inventory(entries):
    result={e["id"]:runtime(e) for e in entries}
    if len(result)!=len(entries): raise ValueError("duplicate routing entry")
    return result
  original=inventory(signed["entries"])
  for candidate in (manifest["entries"],f.entries):
    items=inventory(candidate)
    if items!=original or list(items)!=list(original):
      raise ValueError("route measurement payload, ABI or dispatch order differs")
  inp=ref["session"]
  requests=snap.read(pathlib.Path(inp["path"]))
  if requests.get("seed"):
    requests,_=rv.sab.read_session(inp["path"],"recorded")
    requests.pop("seed")
  n=len(a["turns"])
  _route_span(ref,requests,f.rec["inputs"],f.raw,a["turns"])
  if (snap.hashes[inp["path"]]!=inp["sha256"] or ref["history"]!="recorded" or
      len(b["turns"])<n or ref["server_argv"][1:]!=f.rec["inputs"]["server_argv"][1:]):
    raise ValueError("route session requests or model settings differ")
  for x,y in zip(a["turns"],b["turns"][:n],strict=True):
    if not x["sha256"] or any(x[k]!=y[k] for k in ("i",*rv.FIELDS)):
      raise ValueError(f"routing replay turn {x['i']}: prefill, reply or draft mismatch")
  rows=route_rows(manifest)
  samples=[] if reference else None
  obs=device_plan_events(aw.iter_events(f.text,label),rows,b["stream_frontier"]["turn_spans"],checks,samples=samples,traffic=traffic)
  receipt=dict(session=str(diagnostic),sha256=sha256_file(pathlib.Path(diagnostic)),
               binary=b["binary"]["sha256"],signed=a["binary"]["sha256"],matched_requests=n,span=ref["turns"])
  if traffic is not None:receipt.update(recording=inp["sha256"],signed_list=a["files"][path],settings_sha256=hashlib.sha256(json.dumps(ref["server_argv"][1:]).encode()).hexdigest())
  if reference:
    receipt.update(exact_inputs=compare_ids(dict(samples=samples,signed_sha256=a["files"][path]),reference),
                   reference_session_sha256=reference["session_sha256"])
  snap.unchanged()
  return dict(rows=rows,turns=obs,receipt=receipt)


def compare_ids(data,other):
  """Require deterministic order, not just the same count or set of experts."""
  if not other.get("samples") or data["signed_sha256"]!=other["signed_sha256"]:
    raise ValueError("empty or different signed reference")
  observed={(x["entry"],x["turn"],x["ordinal"]):x["ids_sha256"] for x in data["samples"]}
  for item in other["samples"]:
    key=item["entry"],item["turn"],item["ordinal"]
    if observed.get(key)!=item["source_sha256"]: raise ValueError(f"router IDs differ from captured input at {key}")
  return len(other["samples"])


def observe_plans(manifest,engine,folder,source,compare=None):
  from boltbeam.collectors import cuda_module_load as ml
  import subprocess
  try:
    doc=json.loads(manifest.read_bytes())
    if doc["engine"]["name"]!=engine: raise ValueError("different engine")
    rows=route_rows(doc)
    if not source:
      if compare: raise ValueError("--compare requires --from")
      return ml.routing_observer(folder,rows,manifest)
    data=captured_launches(manifest,engine,pathlib.Path(source),observer=(folder,rows))
    if compare:
      other=captured_launches(manifest,engine,pathlib.Path(compare))
      data["exact_inputs"]=compare_ids(data,other)
      data["reference_session_sha256"]=other["session_sha256"]
    return data
  except (KeyError,TypeError,ValueError,IndexError,OSError,subprocess.SubprocessError) as exc:
    raise Refused(f"routing observer: {exc}") from exc


def runtime(e):
  """Remove evidence and relocation paths only, preserving cubin hashes and launch ABI."""
  from boltbeam.search.kernel_list import kernels
  import copy
  data=copy.deepcopy(e)
  for kernel in kernels(data): kernel.pop("file",None)
  data.pop("evidence",None)
  return data


def captured_launches(manifest:pathlib.Path,engine:str,session:pathlib.Path,*,observer=None):
  """One observed sample per checked capture. An entry's ordinal is not a global decode step."""
  from boltbeam.collectors import session_ab as sab
  checked_capture_files = owner_import("boltbeam.search.capture_coverage", "checked_capture_files")
  read_capture = owner_import("boltbeam.search.region_time", "read_capture")
  from boltbeam.workflow.kernel_keys import launch_math
  from filecmp import cmp
  try:
    rec=json.loads(session.read_bytes())
    arm,=rec["arms"]
    if rec["inputs"]["engine"]!=engine or not arm["valid"] or arm.get("diagnostic_exit")!=0 or not (observer or arm.get("captures")):
      raise ValueError("need one valid diagnostic capture arm with normal exit")
    tag,=[v for key,v in arm["switches"].items() if key.endswith("TRIPWIRE_ARM")]
    log=sab.log_of(session.parent,arm).read_text(errors="replace")
    if not sab.clean_tripwire(log,tag):
      raise ValueError("missing clean tripwire")
    path,=map(pathlib.Path,arm["kernels"])
    signed=json.loads(path.read_bytes())
    if sha256_file(path)!=arm["files"][str(path)]: raise ValueError("captured list changed")
    by_id={e["id"]:e for e in signed["entries"]}
    facts=json.loads(manifest.read_bytes())
    entries={e["id"]:e for e in facts["entries"]}
    if len(entries)!=len(facts["entries"]) or len(by_id)!=len(signed["entries"]): raise ValueError("duplicate entry")
    if observer:
      rv = owner_import("boltbeam.workflow.round_verify")
      folder,rows=observer
      identity=json.loads((folder/"capture_identity.json").read_bytes())
      switches=identity["switches"]
      if (identity["schema"]!="boltbeam.route_observation.v1" or identity["test"] or identity["rows"]!=rows or
          not rec["inputs"]["count_only"] or rec["inputs"]["history"]!="recorded" or rec.get("stopped") or
          switches!={"CUDA_INJECTION64_PATH":str(folder.resolve()/"observer.so"),"BOLTBEAM_ROUTE_OUT":str(folder.resolve()/"ids.txt")} or
          switches["CUDA_INJECTION64_PATH"] not in identity["files"] or
          any(arm["switches"].get(k)!=v for k,v in switches.items()) or
          any(sha256_file(pathlib.Path(f))!=digest for f,digest in identity["files"].items()) or
          identity["files"].get(str(manifest.resolve()))!=sha256_file(manifest) or
          entries.keys()!=by_id.keys() or any(runtime(e)!=runtime(by_id[k]) for k,e in entries.items())):
        raise ValueError("observer identity, runtime or manifest differs")
      kernel=dict(rv.list_gate.row(engine),**rv._adapter_row(engine,"checker_evidence"))
      checks=rv._checker_rows(log,kernel,"host",arm["kernel_load"]["matched"])
      file=folder/"ids.txt"
      result=parse_observations(file,rows,arm["stream_frontier"]["turn_spans"],checks)
      return dict(result,source_sha256=sha256_file(file),session_sha256=sha256_file(session),signed_sha256=sha256_file(path))
    layout_by_id={r["expert"]:entries[r["entry"]]["evidence"]["math"]["facts"]["layout"] for r in route_rows(facts).values()}
    data=arm["captures"]
    root=pathlib.Path(data["dir"]).resolve()
    if data.get("missing") or data.get("budget_reached") or not root.is_relative_to(session.resolve().parent):
      raise ValueError("missing, truncated or foreign capture")
    samples,seen=[],set()
    turns={str(t["i"]):t for t in arm["turns"]}
    for turn,listed in data["turns"].items():
      for f in checked_capture_files(root,turn,listed,sab.capture_row(engine)):
        if f.resolve().parent!=root/f"turn-{turn}": raise ValueError("capture outside requested turn")
        key=json.loads(f.read_bytes())["id"]
        e=entries[key]
        launch_math(e)
        if runtime(e)!=runtime(by_id[key]):
          raise ValueError(f"{key}: annotated entry differs from signed entry")
        cap=read_capture(f,e,path,manifest_schema=signed["schema"],original_input_layout=True)
        p=cap["provenance"]
        if p["label"]!=f"turn-{turn}" or p["engine_check_worst"]!=0 or any(
            not cmp(o["stock"],o["ext"],shallow=False) for o in (*cap["outputs"].values(),*cap["writes"].values())):
          raise ValueError(f"{key}: invalid label or inexact capture")
        index=(key,p["ordinal"])
        if index in seen: raise ValueError(f"{key}: duplicate launch ordinal")
        seen.add(index)
        samples.append(dict(entry=key,turn=int(turn),prompt_tokens=turns[turn]["prompt_tokens"],ordinal=p["ordinal"],
                            graph_node=p["graph_node"],capture_sha256=p["sha256"],**selected_experts(e,cap,layout_by_id[key])))
    if not samples: raise ValueError("no captured launches")
    return dict(scope="observed launches only",step_join=False,samples=samples,session_sha256=sha256_file(session),
                manifest_sha256=sha256_file(manifest),signed_sha256=arm["files"][str(path)])
  except (KeyError,TypeError,ValueError,IndexError,OSError,struct.error) as exc:
    raise Refused(f"routing launch evidence: {exc}") from exc


def run(model:str, engine:str, *, tokens:int = TOKENS, source:str | None = None, out:pathlib.Path | None = None,
        build:str | None = None, port:int = 0, work:pathlib.Path | None = None, corpus:str | None = None) -> dict[str, Any]:
  """The profile, saved; {profile, path}. source: the engine's own record to read (--from), whose text is `corpus` (what
  the run that wrote it read; unnamed by default); else the adapter captures one on data/gate_corpus.json when its row
  says it can. A Refused says why there is none."""
  row = table().get(engine)
  if row is None:
    raise Refused(f"no routing adapter for {engine}; the engines with one: {', '.join(engines())}")
  from boltbeam.roofline.offload_shapes import moe_split
  sh = moe_split(model)  # a Refused for a model with no expert tensors
  ident = rp.identity(model)
  lp = sh.get("loop")  # blocks [start, end) visited count times a forward: a record a visit
  if lp and (how := (row.get("loops") or {}).get(lp["arch"])) is None:
    raise Refused(f"the header ({lp['arch']}) loops blocks {lp['start']}-{lp['end'] - 1} {lp['count']} times a forward, and data/routing_adapters.json {engine}.loops has no row for {lp['arch']}: which visit a record is is not stated")
  kw = {"loop": {**lp, "numbering": how["numbering"]}} if lp else {}
  mod = importlib.import_module(row["adapter"])
  try:
    if source:
      p = mod.profile(source, ident, n_expert=sh["experts"], corpus=corpus or "the text the source run read", tokens=tokens, **kw)
    elif row["captures"]:
      from boltbeam.workflow import mods
      with mods.switched(mods.run_env(mods.modded(engine, build) or {})):  # a modded build is captured as it runs
        p = mod.capture(model, work or pathlib.Path.home() / ".boltbeam" / "routing" / f"capture-{ident['id']}", tokens=tokens,
                        ident=ident, corpus=CORPUS, build=build, port=port, **kw)
    else:
      raise Refused(f"{engine}: BoltBeam reads its record but does not start it; pass --from ({row['from']})")
  except (OSError, ValueError, struct.error) as exc:
    looked = f"--from {source}" if source else f"the capture's record under {work or pathlib.Path.home() / '.boltbeam' / 'routing' / ('capture-' + ident['id'])}"
    writes = (f"`boltbeam routing {model} --engine {engine}` (no --from) captures one" + (f"; {engine} writes it as {row['from']}" if row.get("from") else "") +
              ("; a session_ab.json is read with --launches and an annotated manifest in place of MODEL" if source and str(source).endswith("session_ab.json") else ""))
    why = Refused(f"the {engine} routing record could not be read from {looked}: it is missing, damaged or not the kind this engine writes "
                  f"({'not found' if source and not pathlib.Path(source).expanduser().exists() else type(exc).__name__}); {writes}")
    why.detail = f"{engine}: {exc}"  # the raw reader text, for a log; not the reason shown
    raise why from exc
  want = sum(lp["count"] if lp and lp["start"] <= i < lp["end"] else 1 for i in sh.get("expert_layer_ids") or range(sh["layers"]))  # visits a forward
  if p["layers"] and (len(p["layers"]) + len(p["source"].get("layers_not_measured", [])) != want):
    raise Refused(f"the profile has {len(p['layers'])} layer visits, the model {want} ({sh['layers']} expert layers, the header's loop: {lp}): a profile of another model")
  return {"profile": p, "path": str(rp.save(p, out))}


def text(res:dict[str, Any], other:dict[str, Any] | None = None) -> str:
  p = res["profile"]
  lines = [f"routing profile: {res['path']}", f"  source: {p['source'].get('how')} ({p['source'].get('file', 'captured')})",
           f"  measured on: {rp.phase_words(p)}"]
  if not p["layers"]:
    return "\n".join(lines + [f"  a ranking of {len(p['ranking'])} (layer, expert) pairs, no counts: a cross-check only (no reach, no hit rate)"])
  d = p["derived"]
  lines.append(f"  {d['tokens']} tokens, {d['layers']} layers measured" + (f" ({d['visits']} visits)" if d.get("visits") else "") + (f" (not measured: {p['source']['layers_not_measured']})"
                                                                         if p["source"].get("layers_not_measured") else "") + f", top {d['top_k']} of {p['n_expert']}")
  lines.append(f"  the hottest 10% of experts take {d['top10_share']:.0%} of selections (uniform: 10%)")
  lines.append(f"  a hit rate from this profile is {rp.IN_SAMPLE}")
  for w in rp.CHUNKS:
    r = d["reached"][str(w)]
    lines.append(f"  experts a {w}-token chunk reaches per layer a forward (estimate: tokens independent{', visits summed' if d.get('visits') else ''}): mean {sum(r) / len(r):.1f}, range {min(r):.1f}-{max(r):.1f} (uniform {d['uniform'][str(w)]:.1f})")
  if got := [(w, statistics.fmean(c), statistics.fmean(rp.reached(p, w, visits=True))) for w in (2, 4, 8, 16) if (c := rp.consecutive(p, w))]:
    lines.append("  distinct experts over w consecutive tokens a layer visit, measured (estimate, tokens independent): " + ", ".join(f"{w}: {m:.1f} ({e:.1f})" for w, m, e in got))
  if other:
    lines.append(f"  rank correlation with {other['source'].get('how')}: {rp.spearman(rp.ranks(p), rp.ranks(other))['rho']:.3f}")
  return "\n".join(lines)
