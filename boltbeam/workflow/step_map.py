"""Step accounting for session-map, using the kernel ledger's exact forward boundaries."""
import bisect, collections, gzip, json, math, pathlib, re, statistics
from boltbeam.core.canonical import sha256_file
from boltbeam.math.numerics import INTERVAL_ATOL

from boltbeam.collectors import time_budget as tb
from boltbeam.workflow import kernel_ledger as kl, session_map as sm
from boltbeam.core.refused import owner_import   # owner tooling (exp only), refused by name where absent


def fit(widths, times):
  """OLS on individual intervals. Singleton widths have no repeatability check."""
  groups=collections.defaultdict(list)
  for x,y in zip(widths,times,strict=True):
    if type(x)!=int or x<1 or not math.isfinite(y) or y<0: raise ValueError(f"invalid width or exclusive time {x}, {y}")
    groups[x].append(y)
  refused={w:f"width {w}: {len(v)} step, need at least two" for w,v in groups.items() if len(v)<2}
  pairs=[(x,y) for x,y in zip(widths,times) if x not in refused]
  if len(groups)-len(refused)<2: raise ValueError(f"need two repeated widths, counts {dict(collections.Counter(widths))}")
  xs,ys=zip(*pairs)
  slope,intercept=statistics.linear_regression(xs,ys)
  errors=[y-intercept-slope*x for x,y in pairs]
  return dict(label="derived",source="unweighted steps, repeated widths only, linear approximation",
              fixed_ms=intercept,extra_ms=slope,rmse_ms=math.sqrt(statistics.mean(e*e for e in errors)),
              included=len(xs),total=len(widths),refused=refused,
              widths={x:dict(n=len(v),mean_ms=statistics.mean(v),label="measured",
                             residual_ms=None if x in refused else statistics.mean(v)-intercept-slope*x)
                      for x,v in sorted(groups.items())})


def elapsed_steps(kernels,steps):
  return [(kernels[hi][1]-kernels[lo][1])/1e6 for lo,hi in steps]



def intervals(cap,c,roles,by_width=None,draft_symbols=None,geometry=None,steps=None):
  ks,verify,draft=cap["kernels"],[],[]
  for lo,hi in c["steps"]:
    cur,end,cost=ks[lo][1],ks[hi][1],collections.Counter()
    if steps is not None: steps.append(collections.defaultdict(collections.Counter))
    for i in range(lo+1,hi+1):
      a,b=ks[i][:2]
      exposed=max(0,min(b,end)-max(cur,a))
      cost[roles[i]]+=exposed
      if by_width is not None and roles[i] in ("verify","catch-up"):
        by_width[c["widths"][len(verify)]][ks[i][2]]+=exposed
      if geometry is not None and roles[i] in ("verify","catch-up","draft"):
        key=roles[i],ks[i][2],tuple(ks[i][3])
        if steps is not None: steps[-1][key].update(ns=exposed,calls=1,busy_ns=b-a)
        if steps is not None and roles[i]=="verify":
          prev=ks[i-1][2] if i>lo+1 and roles[i-1]=="verify" and ks[i-2][0]<ks[i-1][0]<a and (i+1==len(ks) or ks[i+1][0]>a) else ""
          steps[-1][key].update({"prev_calls/"+prev:1,"prev_ns/"+prev:exposed})
        geometry.setdefault(key,{}).setdefault(c["widths"][len(verify)],collections.Counter()).update(launches=1,busy_ns=b-a,exposed_ns=exposed)
      if draft_symbols is not None and roles[i]=="draft": draft_symbols[ks[i][2]]+=exposed
      cur=max(cur,b)
    verify.append((cost["verify"]+cost["catch-up"])/1e6)
    draft.append(cost["draft"]/1e6)
  return verify,draft


def attach(result,records,specs,engines,out,runs):
  if not runs: raise ValueError("step map requires matched --untraced arms")
  if not out or pathlib.Path(out).exists(): raise ValueError("need an unused --out path for step map")
  if len(records)!=len(specs): raise ValueError("one --step-map TRACE@ARM per map")
  windows={w["window"]:w for w in result["windows"]}
  from boltbeam.workflow.session_ab import attribution_runs
  traced=[]
  for record,spec in zip(records,specs,strict=True):
    path,sep,arm=spec.partition("@")
    if not sep: raise ValueError("step map requires trace@arm")
    folder,engine=pathlib.Path(path).parent,engines or record["engine"]
    if tb.engine_keys(engine)[-1]!=record["engine"]: raise ValueError("step-map engine differs")
    doc=json.loads(pathlib.Path(path).read_text())
    run,=attribution_runs(doc,arm)
    traced.append(run)
    inputs=sm.record_inputs(doc,arm,folder,engine,dict(model=True,manifest=True,server_log=True))
    if inputs["missing"]: raise ValueError(str(inputs["missing"]))
    main=inputs["main"]
    vocab=kl.vocab_of(main)
    shapes=tb.shape_rows(engine,record["target"],kl.manifest_rows(json.loads(pathlib.Path(inputs["manifest"]).read_text()),engine,main))
    for w in record["windows"]:
      name,dst=w["window"],windows[w["window"]]
      tl,turns,wins,digest=sm.trace_window(record,spec,w)
      split=sm.backends_of(tl,turns,shapes,vocab)[1]
      cap=kl.read(pathlib.Path(tl.source),turns,tl=tl,split=split)
      c,_,_,_,roles,_,_=kl.pass_cut(cap,engine,record["vendor"],shapes,vocab,record["k"]+1)
      if "refused" in c: raise ValueError(f"{name}: {c['refused']}")
      widths,by_width=c["widths"],collections.defaultdict(collections.Counter)
      draft_symbols,geometry,cells=collections.Counter(),{},[]
      v,d=intervals(cap,c,roles,by_width,draft_symbols,geometry,cells)
      times=[a+b for a,b in zip(v,d,strict=True)]
      if len(times)!=w["decode_steps"]["value"] or round(sum(times)*1e6)!=round(dst["step_account_ms"]["exclusive"]*len(times)*1e6):
        raise ValueError(f"{name}: exclusive interval mismatch n={len(times)}, mean={statistics.mean(times)}")
      elapsed=elapsed_steps(cap["kernels"],c["steps"])
      if any(t<busy-1e-9 for t,busy in zip(elapsed,times,strict=True)): raise ValueError(f"{name}: busy exceeds step")
      dst["step_map"]=dict(trace_sha256=digest,traced_elapsed=fit(widths,elapsed),exclusive=fit(widths,times),verify_catchup=fit(widths,v),draft=fit(widths,d),
                           verify_width_ledger=width_ledger(dst["kernels"],geometry,len(widths)),
                           verify_catchup_ns_by_width_symbol=dict(by_width),draft_ns_by_symbol=dict(draft_symbols))
      dst["step_map"]["break_even"]=thresholds(dst["step_map"],dst["throughput_sensitivity"]["identity"],w["axes"])
      m=dst["step_map"]
      spans=[]
      env=next(a["env"] for a in doc["inputs"]["arms"] if a["name"]==arm)
      threshold=int(env.get("LLAMA_HOST_MARKS_MIN_TOKENS",0))
      expected={t["prompt_tokens"] for t in turns if t["prompt_tokens"]>=threshold} if threshold else None
      marks=markers(inputs["server_log"],tl.monotonic_origin_ns,wins,expected)
      m["host"]=host(cap,c,tl.calls+marks,wins,dst["step_account_ms"]["idle"],f"{out}.{len([x for x in windows.values() if x.get('step_map')])}.tsv.gz",spans)
      m["turn_width"]=turn_width(dst["kernels"],w["turns"],widths,elapsed,cells,spans)
      del cells,cap,tl,roles,split,c,_
  account(result,records,runs,traced,windows)


def thresholds(step,identity,axes):
  """Extra accepted tokens per offer must beat current tokens/ms times incremental ms."""
  rate=identity["tok_s"]/1000
  fit_v=step["verify_catchup"]
  rows=fit_v["widths"]
  pass_ms=axes["passes"]["draft"]["busy_ms"]["value"]
  if not pass_ms or pass_ms<=0 or rate<=0: raise ValueError("draft pass time or throughput missing")
  def price(delta):
    return dict(verify_plus_catchup_ms=delta,reuse_pass=rate*delta,extra_pass=rate*(delta+pass_ms))
  positions={}
  for width in range(1,max(rows)):
    bad=[x for x in (width,width+1) if x not in rows or x in fit_v["refused"]]
    if bad:
      positions[width]=dict(label="unknown",missing=f"session-map repeated widths {bad}")
      continue
    delta=rows[width+1]["mean_ms"]-rows[width]["mean_ms"]
    positions[width]=(dict(label="derived",**price(delta)) if delta>=0 else
                      dict(label="unknown",observed_ms=delta,missing="paired width cost, negative observational delta"))
  return dict(label="derived",linear=price(fit_v["extra_ms"]),observed_adjacent=positions,
              pass_busy_ms=pass_ms,pass_widths=list(axes["rows_by_role"]["draft"]),
              assumption="reuse_pass costs zero extra draft ms, extra_pass costs one busy pass fully exposed. Idle unchanged.",
              probability="whole prefix including added token accepted per offer. Above one cannot break even.",
              actual_marginal=dict(label="unknown",missing="Y1 shadow extensions with incremental draft and verify times"))


def turn_width(rows,turns,widths,elapsed,cells,spans):
  index=collections.defaultdict(list)
  for r in rows: index[r["phase"],r["symbol"],tuple(r["grid"])].append(r)
  groups={}
  for width,ms,cell,(turn,idle) in zip(widths,elapsed,cells,spans,strict=True):
    label=str(turns[turn]) if turn is not None else "join"
    group=groups.setdefault(label,{}).setdefault(str(width),dict(n=0,ms=0.,parts={}))
    group["n"]+=1
    group["ms"]+=ms
    def add(name,now,floor):
      item=group["parts"].setdefault(name,dict(ms=0.,known_floor=0.,unpriced_ms=0.))
      item["ms"]+=now
      if floor is None: item["unpriced_ms"]+=now
      else: item["known_floor"]+=floor
    for key,obs in cell.items():
      phase,symbol,_=key
      r=index[key][0] if len(index[key])==1 else {}
      roof=r.get("roofline") or {}
      name=roof.get("family") or symbol
      if r.get("class")=="expert_matmul": name+="/"+roof.get("op","unknown")
      floor=r.get("exclusive_floor_ms")
      # Transfer a launch price only for one shape. Routed bytes can vary by request.
      terms=roof.get("width_terms",[])
      prices=[max(t["limits_ms_launch"].values()) for t in terms if t.get("width")==width and t.get("limits_ms_launch")]
      if len(prices)==1 and floor is not None and roof.get("floor_ms"):
        floor=prices[0]*obs["calls"]*floor/roof["floor_ms"]
      elif floor is not None and r["launches_step"]>0 and (len(terms)==1 or ("limits_ms_launch" in roof and not terms)) and r.get("class")!="expert_matmul":
        floor=floor*obs["calls"]/r["launches_step"]
      else: floor=None
      add(phase+"/"+name,obs["ns"]/1e6,floor)
      if "busy_ns" in obs:
        key_name=json.dumps([phase,symbol,key[2]],separators=(",",":"))
        point=group.setdefault("launch_groups",{}).setdefault(key_name,collections.Counter())
        point.update(obs)
      if roof.get("class")=="attention":
        k=(phase,roof.get("op","unknown"),str(roof.get("window")),symbol)
        a=group.setdefault("attention",{}).setdefault("/".join(k),dict(now=0.,floor=0.,held=0.,calls=0))
        a["calls"]+=obs["calls"]
        a["now"]+=obs["ns"]/1e6
        if floor is None: a["held"]+=obs["ns"]/1e6
        else: a["floor"]+=floor
      if roof.get("distinct_terms") and r.get("exclusive_floor_ms") is not None:
        p=group["parts"][phase+"/"+name]
        p["pooled_route_estimate"]=p.get("pooled_route_estimate",0.)+obs["calls"]*r["exclusive_floor_ms"]/r["launches_step"]
    for name,ns in idle.items(): add("idle/"+name,ns/1e6,None)
    copies=ms-(sum(x["ns"] for x in cell.values())+sum(idle.values()))/1e6
    if copies < -1e-8: raise ValueError("negative turn copy residual")
    add("copies_or_unjoined",max(0,copies),None)
  return groups


def host(cap,c,calls,wins,expected,path,spans=None):
  """Move runtime calls onto the ledger's decode-only clock. Split at joins and remove actual copies."""
  if not calls: raise ValueError("host attribution needs session-ab trace with GPU API timestamps")
  events,ends=[],[]
  for win in wins:
    a,b=win["decode"]
    shift=a-ends[-1] if ends else 0
    events.extend((max(a,t)-shift,min(b,u)-shift,n) for t,u,n in calls if t<b and u>a)
    ends.append(b-shift)
  events.sort()
  start=[t for t,_,_ in events]
  longest=max((u-t for t,u,_ in events),default=0)
  copies=cap["copies"]
  if not events: raise ValueError("no runtime calls inside decode windows")
  ct=[x[0] for x in copies]
  maxcopy=max((x[1]-x[0] for x in copies),default=0)
  ks=cap["kernels"]
  rows,cpu,_=tb.causes(decode=True)
  fallback=next(i for i,(_,cause) in enumerate(rows) if cause=="other_call")
  rows[fallback:fallback]=[(re.compile("^"+re.escape(name)+"$"),name) for name in MARKS]
  totals,idle_width=collections.Counter(),collections.Counter()
  pairs=collections.defaultdict(collections.Counter)
  n,count=len(c["steps"]),0
  with gzip.open(path,"xt",compresslevel=1) as out:
    print("step","turn_index","start_joined_ns","end_joined_ns","before","after","api_overlap_ns",sep="\t",file=out)
    for step,(lo,hi) in enumerate(c["steps"]):
      a,b=ks[lo][1],ks[hi][1]
      if spans is not None:
        turn=bisect.bisect_right(ends,a)
        spans.append((turn if turn<len(ends) and b<=ends[turn] else None,collections.Counter()))
      kernels=[(s,e,name,stream) for s,e,name,_,stream in ks[lo:hi+1]]
      busy=tb.union([(s,e) for s,e,_,_ in kernels]+[(x[0],x[1]) for x in copies[bisect.bisect_left(ct,a-maxcopy):bisect.bisect_left(ct,b)]])
      gaps=[(max(a,x),min(b,y)) for x,y in tb.idle_gaps(busy) if min(b,y)>max(a,x)]
      clipped=[(s,e) for x,y in gaps for s,e in zip([x]+[t for t in ends if x<t<y],[t for t in ends if x<t<y]+[y])]
      cl=events[bisect.bisect_left(start,a-longest):bisect.bisect_left(start,b)]
      for g in tb.attribute_gaps(clipped,cl,kernels,rows,cpu):
        x,y=g["start_ns"],g["end_ns"]
        costs=g["causes"]
        if cpu in costs: costs["unknown_host"]=costs.pop(cpu)
        totals.update(costs)
        if spans is not None: spans[-1][1].update(costs)
        if "widths" in c: idle_width[c["widths"][step]]+=y-x
        pair=g["before"],g["after"]
        pairs[pair].update(costs)
        print(step,bisect.bisect_right(ends,x),x,y,*pair,",".join(f"{k}={v}" for k,v in costs.items()),sep="\t",file=out)
        count+=1
  if abs(sum(totals.values())-expected*1e6*n)>1: raise ValueError(f"API gaps differ from idle: {sum(totals.values())} ns vs {expected*1e6*n}")
  def per(x): return {k:v/1e6/n for k,v in x.most_common()}
  return dict(label="derived",scope="API overlap, no causal credit. Zero-based turn index. Boundary labels span joins.",
              idle_ns_by_width=dict(idle_width),spans=count,file=path,sha256=sha256_file(path),ms_step=per(totals),
              unknown_host=dict(label="unknown",missing="session-ab with sampler, draft acceptance and submit markers on the trace clock"),
              boundaries=[dict(before=p[0],after=p[1],ms=sum(x.values())/1e6/n,by_api=per(x))
                          for p,x in sorted(pairs.items(),key=lambda item:-sum(item[1].values()))])


MARKS=("srv.sample","srv.sampler_accept","spec.accept","spec.draft_policy","spec.draft")
MARKS=MARKS+tuple("srv.process_token srv.add_sampled spec.df2_launch spec.policy_sync spec.policy_pre_lookup spec.df2_draft spec.dflash_store spec.dflash_chunk srv.spec_ckpt srv.tgt_sync sched.sync llama.sync sched.wait_inputs pu.plan_set_inputs pu.plan_compute pu.set_inputs pu.compute dec.fixed_run dec.dep_wait dec.init_batch dec.balloc_init dec.output_reserve dec.ubatch_outputs dec.process_ubatch dec.prelude dec.tail llama.memory_update srv.batch_render srv.pre_decode srv.spec_process srv.tgt_process srv.spec_draft llama.decode".split())


def markers(path,origin,wins,expected=None):
  """Read only the trace arm's framed monotonic marks. GPU APIs take precedence."""
  _target_marks = owner_import("boltbeam.search.realize", "_target_marks")
  if not path and not expected: return []
  spans,seen=[],set()
  with open(path,errors="replace") as log:
    for prompt,events in _target_marks(log,MARKS):
      if expected is not None and int(prompt) not in expected: continue
      if events: seen.add(int(prompt))
      active={}
      for name,kind,ns,_ in events:
        if origin is None: raise ValueError("host marks need trace clock origin")
        t=ns-origin
        if kind=="B" and name not in active: active[name]=t
        elif kind=="E" and name in active and t>=active[name]: spans.append((active.pop(name),t,name))
        else: raise ValueError(f"ambiguous host scope {name}")
      if active: raise ValueError(f"unclosed host scopes {sorted(active)}")
  if expected and expected-seen: raise ValueError(f"missing host frames {sorted(expected-seen)}")
  if spans and not any(s<w["decode"][1] and e>w["decode"][0] for s,e,_ in spans for w in wins):
    raise ValueError("host marks outside trace window, check clock and arm")
  return spans


def read_sample(paths,chip):
  from boltbeam.collectors.cuda_memory import UNITS
  files,rates,samples={},[],collections.defaultdict(list)
  key="dram__bytes_op_read.sum"
  for p in paths:
    data=json.loads(pathlib.Path(p).read_text())
    device=data["provenance"]["device_name"]
    if not device or device not in chip["sources"]["memory_bandwidth_gbs"]["scope"]:
      raise ValueError(f"read profile device mismatch: {p}")
    digest=sha256_file(p)
    if digest in files or not data["rows"]: raise ValueError(f"empty or duplicate profile {p}")
    files[digest]=p
    for row in data["rows"]:
      unit=row["metric_units"][key]
      if unit not in UNITS or not unit.endswith("byte"): raise ValueError(f"unknown read unit {unit}")
      rate=row["metrics"][key]*UNITS[unit]/(1000*row["duration_us"]) if row["duration_us"]>0 else 0
      if not math.isfinite(rate) or rate<=0: raise ValueError(f"invalid read sample {p}")
      rates.append((rate,p,row["kernel"]))
      samples[row["kernel"]].append(rate)
  rate,p,symbol=max(rates)
  if rate>chip["bandwidth_gbs"]: raise ValueError("workload read rate exceeds streaming calibration")
  return dict(label="measured",peak_gbs=chip["bandwidth_gbs"],sample_gbs=rate,launches=len(rates),
              winner=p,symbol=symbol,files=files),samples


def adjusted(model,n,ratio):
  cost=collections.Counter()
  for part,freq in sm.launch_mix_terms(model,n):
    limits=dict(part["limits_ms_launch"])
    limits["bandwidth"]*=ratio
    binding=max(limits,key=limits.get)
    cost[binding]+=limits[binding]*freq
  floor=sum(cost.values())
  if floor>model["now_ms"]+1e-10:
    return dict(label="unknown",floor_ms=None,missing="sample ceiling contradicted by service, needs in-session DRAM counters",
                excess_ms=floor-model["now_ms"])
  return dict(label="assumed",floor_ms=floor,dominant=max(cost,key=cost.get),limits_ms=dict(cost))


def calibrate(result,cache,paths):
  ref,samples=read_sample(paths,result["measured_chip"])
  result["workload_reads"]=ref
  ratio=ref["peak_gbs"]/ref["sample_gbs"]
  intervals={w["window"]:w["decode_steps"]["value"] for w in cache["windows"]}
  for window in result["windows"]:
    n=intervals[window["window"]]
    groups,rates=collections.defaultdict(list),collections.defaultdict(list)
    for row in window["kernels"]:
      m=row["roofline"]
      alt=row["sample_limit"]=adjusted(m,n,ratio)
      pair=groups[m["family"]]
      if alt["floor_ms"] is not None:
        alt["exclusive_ms"]=alt["floor_ms"]*row["ms_step"]/m["now_ms"]
        pair.append(row["ms_step"]-alt["exclusive_ms"])
      else: pair.append(None)
      if sm.operand_layout(m).get("matrix")=="routed" and m["op"] in ("gate_up","down"):
        rd=sum(t["read_bytes"]*t["launches"] for t in m["distinct_terms"])/n
        rates[m["op"]].append(dict(width=row["origin"]["math"]["facts"]["routed_shape"][1],
                                  logical_gbs=rd/(1e6*m["now_ms"]),isolated_gbs_same_symbol_only=samples.get(row["symbol"],[])))
    window["sample_gap_ms"]={f:None if None in xs else sum(xs) for f,xs in groups.items()}
    window["expert_rates"]=dict(label="derived",by_stage=dict(rates),
      held_out={k:held_widths(v,ref["sample_gbs"]) for k,v in rates.items()},
      binding=dict(label="unknown",missing="matched profile varying memory supply independently of issue rate at fixed routing"))
    window["sample_conflicts"]=sum(r["sample_limit"]["floor_ms"] is None for r in window["kernels"])


def held_widths(rows,peak):
  """Hold out each width. Predict its service time from bytes using other widths, or peak."""
  if len(rows)<2 or len({r["width"] for r in rows})!=len(rows):
    return dict(label="unknown",missing="session-map distinct single-row widths")
  errors=[]
  for r in rows:
    base=statistics.median(x["logical_gbs"] for x in rows if x is not r)
    errors.append((abs(r["logical_gbs"]/base-1),abs(r["logical_gbs"]/peak-1)))
  cost,memory=map(statistics.mean,zip(*errors))
  return dict(label="derived",widths=len(rows),constant_rate_mape=cost,peak_mape=memory,
              scope="equal weight per held-out width. A constant effective rate does not establish its cause.")


def projection(w,identity):
  f=w["step_map"]["exclusive"]
  t=w["step_account_ms"]
  fixed,extra=f["fixed_ms"],f["extra_ms"]
  width=1+identity["drafted_per_step"]
  work=fixed+extra*width
  return dict(fixed_ms=fixed,extra_ms=extra,width=width,variable_ms=extra*width,
              idle_ms=t["idle"],copies_ms=t["exposed_copies"],fit_residual_ms=t["exclusive"]-work,
              traced_ms=t["traced"],trace_delta_ms=t["traced"]-t["untraced"])


def session_part(runs,engine,windows,omit,subset=None):
  buckets=collections.defaultdict(list)
  for t in runs[0]["normalized"]:
    if t["i"] not in omit and (subset is None or t["i"] in subset):
      name=min(windows,key=lambda k:abs(windows[k]["depth"]-t["depth"]))
      buckets[name].append(t["i"])
  out=[]
  for name,ids in buckets.items():
    same=sm.window_identity(ids,[r["normalized"] for r in runs],engine)
    if not all(same) or any(i["excluded"] for i in same): raise ValueError("missing step identity in session")
    ms=statistics.median(i["ms_per_step"] for i in same)
    out.append(dict(window=name,ids=ids,tokens=same[0]["tokens"],steps=same[0]["steps"],ms_step=ms,**projection(windows[name],same[0])))
  return out


def weighted(parts):
  if not parts: return dict(label="unknown",missing="no retained requests")
  n=sum(x["steps"] for x in parts)
  tokens=sum(x["tokens"] for x in parts)
  def avg(key): return sum(x[key]*x["steps"] for x in parts)/n
  values={k:avg(k) for k in ("fixed_ms","variable_ms","width","idle_ms","copies_ms","trace_delta_ms","ms_step","traced_ms")}
  raw=sum(values[k] for k in ("fixed_ms","variable_ms","idle_ms","copies_ms"))
  return dict(label="derived",scope="sum tokens / sum step-weighted band median durations across recorded segments",
              parts=parts,steps=n,tokens=tokens,tok_per_step=tokens/n,tok_s=1000*tokens/(n*values["ms_step"]),
              extra_ms=values["variable_ms"]/values["width"],model_ms=raw,
              model_tok_s=1000*tokens/(n*raw),model_minus_wall_ms=raw-values["ms_step"],**values)


def account(result,records,runs,traced,windows):
  from boltbeam.workflow.session_ab import loop_bound
  from boltbeam.workflow.session_compare import SCHEDULE
  all_parts,clean,flagged,seen=[],[],set(),set()
  for record,trace in zip(records,traced,strict=True):
    group,runs=runs[:len(record["identity"])],runs[len(record["identity"]):]
    ref=group[0]["turns"]
    signature=lambda r:[tuple(t[k] for k in ("i","prompt_tokens","sha256",*SCHEDULE)) for t in r["turns"]]
    if any(signature(r)!=signature(group[0]) for r in [trace,*group]): raise ValueError("changed replies or schedule between trace and timing arms")
    if any(not t.get("sha256") or t.get("repeat") is None or t.get("repeat_ref") is None for t in ref):
      raise ValueError("missing reply hash or repeat counters")
    ids={t["i"] for t in ref}
    if ids&seen or len(ids)!=len(ref): raise ValueError("overlapping session turn IDs")
    seen.update(ids)
    exclude={t["i"] for t in ref if t["i"]>1 and t["repeat"]>loop_bound(ref,t)}
    flagged.update(exclude)
    all_parts+=session_part(group,record["engine"],windows,set())
    clean+=session_part(group,record["engine"],windows,exclude)
    for source in record["windows"]:
      w=windows[source["window"]]
      w["step_map"]["retained"]=weighted(session_part(group,record["engine"],{w["window"]:w},exclude,source["turns"]))
      w["step_map"]["terms"]=dict(label="derived",turns=source["turns"],repeat_flags=sorted(exclude.intersection(source["turns"])),
                                  **projection(w,w["throughput_sensitivity"]["identity"]))
  result["recorded_session"]=dict(all_recorded=weighted(all_parts),repeat_filtered=weighted(clean),
      repeat_flags=sorted(flagged),missing_ids=sorted(set(range(min(seen),max(seen)+1))-seen),
      caveat="Separate recordings. Session costs use nearest traced depth. Filtered rates retain the original trace fits.")


def reconcile(t,identity):
  wall=identity["ms_per_step"]
  raw=sum(t[k] for k in ("fixed_ms","variable_ms","idle_ms","copies_ms"))
  delta=t["trace_delta_ms"]
  error=raw-wall
  bridge=sum(t.get(k,0.) for k in ("width_bridge_ms","singleton_bridge_ms"))
  return dict(label="derived",raw_ms=raw,raw_minus_wall_ms=error,trace_minus_wall_ms=delta,
              accounted_ms=raw+bridge,accounted_within_delta=abs(error+bridge)<=abs(delta)+1e-9,
              fit_minus_trace_ms=raw-t["traced_ms"],raw_within_delta=abs(error)<=abs(delta)+1e-9,
              corrected_error_ms=error-delta,within_delta=abs(error-delta)<=abs(delta)+1e-9)


def levers(w):
  s=w["throughput_sensitivity"]
  i=s["identity"]
  t=w["step_map"]["terms"]
  def gain(ms):
    cost=i["ms_per_step"]-ms*s["intervals"]/s["steps"]
    if cost<=0 or ms<0: raise ValueError("invalid step cost for ceiling")
    return 1000*i["tok_per_step"]/cost-i["tok_s"]
  def row(value,reason,state="open"):
    return dict(label="assumed" if value is not None else "unknown",delta_tok_s=value,state=state,reason=reason)
  glue={"fused_post","fused_mixnorm_f32","fused_mixnorm_q8","fused_prep_kv","finish_rows"}
  launch=[r["exclusive_floor_ms"] for r in w["kernels"] if r["roofline"]["family"] in glue and r["roofline"]["binding"]=="launch"]
  out={"idle":row(gain(t["idle_ms"]),"remove every traced gap, transfer to untraced unknown"),
       "yield":row(1000*t["width"]/i["ms_per_step"]-i["tok_s"],"accept every offered token at unchanged cost"),
       "extra positions":row(None,"missing Y1 shadow proposal and marginal cost measurement"),
       "fixed":row(gain(t["fixed_ms"]),"erase intercept, mathematical limit only"),
       "variable":row(gain(t["variable_ms"]),"erase width-dependent work, mathematical limit only"),
       "fusion":row(gain(sum(launch)) if launch else None,"erase launch-bound glue floors, graph proof missing" if launch else "missing launch-bound glue rows")}
  out.update({k:row(v["delta_tok_s"],"reach family streaming floor") for k,v in s["families"].items()})
  return out


def scoreboard(result):
  lines=["M7 | accounting only | CPU replay of recordings | GPU no | no speed verdict",
         "Derived except recorded wall and yield. Times in ms/step. Copies separate. Width includes the base token.",
         "Ceilings are independent assumed upper scenarios in extra tok/s. Never add them.",
         "Repeat filter changes request mix. No re-fit of traced costs."]
  def show(name,t,i):
    check=t["reconciliation"]=reconcile(t,i)
    lines.append(f"{name} yield {i['tok_per_step']:.4f} fixed {t['fixed_ms']:.4f} + {t['extra_ms']:.4f} x {t['width']:.4f} + idle {t['idle_ms']:.4f} + copies {t['copies_ms']:.4f} = {check['raw_ms']:.5f} | wall {i['ms_per_step']:.5f} | {i['tok_s']:.2f} tok/s")
    lines.append(f"  raw-wall {check['raw_minus_wall_ms']:+.6f} trace-wall {check['trace_minus_wall_ms']:+.6f} raw within {check['raw_within_delta']} | after trace adjustment {check['corrected_error_ms']:+.6f} within {check['within_delta']}")
  for w in result["windows"]:
    m=w["step_map"]
    t,f=m["terms"],m["exclusive"]
    t["interval_width"]=sum(x*r["n"] for x,r in f["widths"].items())/f["total"]
    t["width_bridge_ms"]=t["extra_ms"]*(t["interval_width"]-t["width"])
    t["singleton_bridge_ms"]=sum((r["mean_ms"]-t["fixed_ms"]-x*t["extra_ms"])*r["n"]
                                  for x,r in f["widths"].items() if x in f["refused"])/f["total"]
    show(f"{w['window']} depth {w['depth']}",m["terms"],w["throughput_sensitivity"]["identity"])
    check=t["reconciliation"]
    if "retained" in m:
      r=m["retained"]
      lines.append("  retained "+(r["missing"] if "missing" in r else f"{r['parts'][0]['ids']} {r['tok_s']:.2f} tok/s, {r['tok_per_step']:.4f} tokens/step"))
    if abs(check["accounted_ms"]-t["traced_ms"])>1e-9: raise ValueError("unexplained interval cost")
    lines.append(f"  observed width alignment {t['width_bridge_ms']:+.6f} singleton residual {t['singleton_bridge_ms']:+.6f} accounted {check['accounted_ms']:.6f} within {check['accounted_within_delta']} (in-sample)")
    if "verify_catchup_ns_by_width_symbol" in m:
      m["fixed_verify"]=fixed_verify(w)
      for family,row in m["fixed_verify"].items():
        lines.append(f"  {family} fixed verify | "+(row["missing"] if "missing" in row else f"raw byte {row['byte_ms']:.6f} exposed {row['exposed_ms']:.6f} gap {row['gap_ms']:.6f} ms"))
    m["ceilings"]=levers(w)
    for k,r in m["ceilings"].items():
      v=r["delta_tok_s"]
      worth="unknown" if v is None else f"{v:+.2f} tok/s assumed"
      lines.append(f"  {k} | {worth} | CPU map, GPU no | {r['state']} | {r['reason']}")
    lines.append(f"  unknown host ms {m['host']['ms_step'].get('unknown_host',0):.5f} | {m['host']['unknown_host']['missing']}")
  session=result["recorded_session"]
  for k in ("all_recorded","repeat_filtered"):
    t=session[k]
    if "missing" in t: lines.append(f"{k} unknown {t['missing']}")
    else: show(k,t,dict(t,ms_per_step=t["ms_step"]))
  lines.append(f"Missing turns {session['missing_ids']}, repeat flags {session['repeat_flags']}")
  return "\n".join(lines)

def fixed_verify(w):
  """Fit byte demand before applying overlap. No inference for unbound or missing widths."""
  m=w["step_map"]
  counts={int(k):v["n"] for k,v in m["exclusive"]["widths"].items()}
  total=sum(counts.values())
  widths=[k for k,n in counts.items() if n>=2]
  lookup=collections.defaultdict(list)
  for r in w["kernels"]:
    if r["phase"]=="verify": lookup[r["symbol"]].append(r)
  categories={"attention":"attention","expert_matmul":"expert tiles","dense_quant":"dense"}
  groups=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(collections.Counter)))
  unknown={}
  excluded=collections.defaultdict(collections.Counter)
  for key,symbols in m["verify_catchup_ns_by_width_symbol"].items():
    k=int(key)
    for symbol,ns in symbols.items():
      matches=lookup.get(symbol,[])
      if k not in widths or not matches:
        excluded["singleton" if k not in widths else "no_verify_record"][symbol]+=ns
        continue
      family=categories.get(matches[0]["class"])
      if family is None:
        if "norm" not in (matches[0]["roofline"].get("op") or ""):
          excluded["outside_four_groups"][symbol]+=ns
          continue
        family="norms including fused"
        matches=[r for r in matches if r["grid"][0]==k]
      if len(matches)!=1: raise ValueError(f"ambiguous verify binding {symbol} at width {k}")
      r=matches[0]
      p=r["roofline"]
      raw=p.get("limits_ms",{}).get("bandwidth")
      if raw is None and p.get("binding")=="bandwidth": raw=p.get("floor_ms")
      if not raw or not p.get("floor_ms") or r.get("exclusive_floor_ms") is None:
        unknown[family]=f"{symbol} at width {k}: missing byte or exposure facts"
        continue
      exposed=r["exclusive_floor_ms"]/p["floor_ms"]
      if not 0<=exposed<=1+1e-9: raise ValueError(f"invalid exposure {symbol} at width {k}")
      raw*=total/counts[k]
      groups[family][p["family"],p["op"]][k].update(now=ns/1e6/counts[k],raw=raw,visible=raw*exposed)
  result={}
  for family,parts in groups.items():
    if family in unknown: continue
    now=raw=visible=0.
    for name,rows in parts.items():
      if set(rows)!=set(widths):
        unknown[family]=f"{name} missing widths {sorted(set(widths)-set(rows))}"
        break
      x=[k for k in widths for _ in range(counts[k])]
      def intercept(field):
        return fit(x,[rows[k][field] for k in x])["fixed_ms"]
      b=intercept("raw")
      if b < -1e-10:
        unknown[family]=f"{name} negative fixed byte term {b}"
        break
      raw+=max(0.,b)
      now+=intercept("now")
      visible+=max(0.,b)*statistics.mean(rows[k]["visible"]/rows[k]["raw"] for k in x)
    if now<visible: unknown[family]="exposed byte floor exceeds fitted service"
    gap=now-visible
    result[family]=dict(fixed_ms=now,byte_ms=raw,exposed_ms=visible,gap_ms=gap)
    clean=m.get("retained",{})
    if clean.get("ms_step",0)>gap>=0:
      result[family]["clean_if_closed_tok_s"]=clean["tok_s"]*clean["ms_step"]/(clean["ms_step"]-gap)
  for family,reason in unknown.items(): result[family]={"missing":reason}
  m["fixed_verify_exclusions"]={key:dict(symbols=len(v),ns_by_symbol=dict(v),ms_per_all_steps=sum(v.values())/1e6/total) for key,v in excluded.items()}
  return result


def width_ledger(kernels, groups, n):
  """Match observed geometry before pricing. A shared record has no measured per-width floor."""
  records,observed=collections.defaultdict(list),collections.defaultdict(dict)
  for r in kernels:
    if r["phase"] in ("verify","catch-up","draft"): records[r["symbol"],tuple(r["grid"])].append(r)
  for (phase,symbol,grid),bins in groups.items(): observed[symbol,grid][phase]=bins
  out=[]
  for (symbol,grid),parts in observed.items():
    if parts.keys()=={"draft"}: continue
    rows=records[symbol,grid]
    if rows:
      for field,scale,expected in (("launches",1,"launches_step"),("busy_ns",1e6,"busy_ms"),("exposed_ns",1e6,"ms_step")):
        actual=sum(b[field] for bins in parts.values() for b in bins.values())
        target=round(sum(r[expected] for r in rows)*n*scale)
        if actual!=target: raise ValueError(f"width ledger {symbol} {grid} {field}: {actual} differs from {target}")
    for phase,bins in parts.items():
      if phase=="draft": continue
      item=dict(phase=phase,symbol=symbol,grid=grid,widths=bins)
      matches=[r for r in rows if r["phase"]==phase]
      if len(matches)!=1: item["missing"]=f"{len(matches)} {phase} records for geometry"
      else:
        r,=matches
        item.update(key=r["key"],family=r["roofline"].get("family"),op=r["roofline"].get("op"))
        if len(parts)>1: item["missing"]="shared phase allocation"
        elif len(bins)>1: item["missing"]="multiple widths share the same floor record"
      out.append(item)
  return out


REPRICE=("boltbeam session-map --reprice MAP --workload-reads NCU.json... --untraced SESSION@ARM --step-map TRACE@ARM --out REPRICED "
         "(NCU: boltbeam ncu-audit --profile-loads SIGNED_MANIFEST --target CHIP --counters JSON...)")


def need_repriced(doc,what,keys=("workload_reads",)):
  """Refuse a plain session-map where a repriced one is read, naming each missing input and the command that writes it."""
  miss=[f"--workload-reads ({k})" for k in keys if k not in doc]
  if not doc.get("windows") or any("step_map" not in w for w in doc["windows"]): miss.append("--step-map (each window's step_map)")
  if miss: raise ValueError(f"{what} reads a repriced session map; this one has no {', '.join(miss)}: write it with {REPRICE}")


def width_roofline(doc):
  """Width-local exclusive costs. Transfer only that width's frequency to the filtered mix."""
  need_repriced(doc,"--width-roofline")
  chip=doc["workload_reads"]
  result=dict(peak_gbs=chip["peak_gbs"],sample_gbs=chip["sample_gbs"],windows={})
  for w in doc["windows"]:
    m=w["step_map"]
    if not m.get("retained",{}).get("ms_step"): continue
    clean=m["retained"]
    widths=m["traced_elapsed"]["widths"]
    total=sum(x["n"] for x in widths.values())
    rec={(r["phase"],r["key"]):r for r in w["kernels"]}
    out=result["windows"][w["window"]]=dict(depth=w["depth"],intervals=total,base_tok_s=clean["tok_s"],widths={},entries={})
    if "step_account_ms" in w: out["step_floor"]=fixed_exposure(w)
    for width,stats in widths.items():
      n,elapsed=stats["n"],stats["mean_ms"]
      idle=m["host"]["idle_ns_by_width"].get(width,0)/1e6/n
      draft=m["draft"]["widths"][width]["mean_ms"]
      copies=elapsed-m["exclusive"]["widths"][width]["mean_ms"]-idle
      if copies < -1e-8: raise ValueError(f"negative copies {width}")
      parts=collections.defaultdict(list)
      for item in m["verify_width_ledger"]:
        if width not in item["widths"]: continue
        v=item["widths"][width]
        now=v["exposed_ns"]/1e6/n
        r=rec.get((item["phase"],item.get("key")),{})
        family={"expert_matmul":"experts","expert_routing":"routing","attention":"attention","dense_quant":"dense"}.get(r.get("class"))
        if not family:
          family={"controller_q8":"controller","fused_mixnorm_q8":"mixnorm","fused_mixnorm_f32":"mixnorm","fused_post":"post"}.get(item.get("family"),"other")
        if item["phase"]=="catch-up": family="catchup"
        if item["symbol"]=="mul_mat_vec_q_moe": family="stock_q8"
        parts[family].append((now,r.get("exclusive_floor_ms"),(r.get("sample_limit") or {}).get("exclusive_ms"),item.get("missing")))
        entry=(r.get("origin") or {}).get("entry")
        if family=="attention" and entry:
          z=out["entries"].setdefault(entry,dict(busy_ms=0.,exposed_ms=0.,widths=[]))
          z["busy_ms"]+=v["busy_ns"]/1e6/total
          z["exposed_ms"]+=v["exposed_ns"]/1e6/total
          if width not in z["widths"]: z["widths"].append(width)
      for k,t in (("draft",draft),("idle",idle),("copies",max(0,copies))):
        parts[k].append((t,None,None,"no width-specific minimum"))
      families={}
      for family,values in parts.items():
        now=sum(x[0] for x in values)
        cell=families[family]=dict(ms=now)
        for i,label in enumerate(("peak","sample"),1):
          miss=sorted({x[3] or "missing or contradicted kernel floor" for x in values if x[3] or x[i] is None})
          if miss:
            cell[label]=dict(missing=miss)
            continue
          floor=sum(x[i] for x in values)*total/n
          if floor>now+1e-8: raise ValueError(f"{family} width {width}: floor {floor} > exposed {now}")
          gap=max(0.,now-floor)
          denominator=clean["ms_step"]-gap*n/total
          cell[label]=dict(floor=floor,gap=gap,if_closed_tok_s=clean["tok_s"]*clean["ms_step"]/denominator)
      delta=elapsed-sum(row["ms"] for row in families.values())
      if abs(delta)>1e-8: raise ValueError(f"unreconciled {w['window']} width {width}: {delta}")
      out["widths"][width]=dict(steps=n,ms=elapsed,families=families)
  return result


def _tile_delta(seed,alt,warm,*,prime=False):
  def samples(item,hot):
    xs=item["value"]["record"]["warm"] if hot else item["value"]
    values=sorted(xs["kernel_us"])
    if len(values)<20 or not all(math.isfinite(x) and x>0 for x in values): raise ValueError("missing tile readings")
    return values
  a,b=samples(seed,warm),samples(alt,warm or prime)
  # Require the lower quartile of the baseline to beat the upper quartile
  # of the change by more than the sum of the two reported bench resolutions.
  noise=sum(x["value"]["record"]["resolution_us"] for x in (seed,alt))
  return dict(delta_us=statistics.median(a)-statistics.median(b),resolution_us=noise,
              clearance_us=a[len(a)//4-1]-b[-len(b)//4]-noise)


def tile_repeats(view,tsv,prefix,manifest):
  """Isolated screening only; apply observed exposed/busy to within-tile changes."""
  import csv
  path=pathlib.Path(manifest)
  checksum=sha256_file(path)
  doc=json.loads(path.read_bytes())
  build,=doc["engine"]["builds"]
  keys={e["id"] for e in doc["entries"]}
  history=pathlib.Path(tsv)
  deep=max(view["windows"].values(),key=lambda w:w["depth"])
  rows=[]
  with history.open() as file:
    for line in csv.DictReader(file,delimiter="\t"):
      if line["family"] not in ("full","indexed"): continue
      key=line["signed_entry"]
      entry=deep["entries"][key]
      width=line["width"]
      if list(map(str,entry["widths"]))!=[width]: raise ValueError(f"tile width mismatch {key}")
      trials=[]
      for side,name in (("seed",key),("alt",line["alternative"])):
        old=history.parent/line[side+"_receipt"]
        pair=[json.loads(p.read_bytes()) for p in (old,pathlib.Path(prefix+old.name))]
        for r in pair:
          p=r["captured"]["provenance"]
          if (r["entry"]!=name or r["candidate"]!=pair[0]["candidate"] or r["identity"]["rule"]!="bit-identical"
              or not r["identity"]["words_compared"] or not all(r["identity"]["exact"].values())
              or any(r["identity"]["differ"].values()) or r["copies"]!=1 or r["value"]["record"]["reference"]!="captured_stock"
              or p["sha256"]!=line["input_sha256"] or (p.get("captured_for") or name)!=key or key not in keys or not build.startswith(p["build"])
              or p["captured_list_sha256"]!=checksum):
            raise ValueError(f"tile identity {name}")
        trials.append(pair)
      priced=float(line["calls_step"])*entry["exposed_ms"]/entry["busy_ms"]/1000
      results=[[_tile_delta(a,b,warm) for warm in (False,True)] for a,b in zip(*trials)]
      deltas=[x["delta_us"] for pair in results for x in pair]
      clearance=min(x["clearance_us"] for pair in results for x in pair)
      rows.append(dict(index=line["index"],family=line["family"],width=width,axis=line["axis"],value=line["value"],
                       input=line["input_sha256"],signed=key,alternative=line["alternative"],rounds=results,
                       signed_exposed_ms=entry["exposed_ms"],scale=priced,
                       projected_warm_ms=results[-1][1]["delta_us"]*priced,projected_cold_ms=results[-1][0]["delta_us"]*priced,
                       conservative_ms=min(deltas)*priced,clearance_us=clearance,passes=clearance>0))
  if not rows: raise ValueError("empty timing selection")
  return rows


def width_mix(view,counts):
  """Apply observed request-band frequencies without changing the trace or inventing missing widths."""
  result={}
  for band,record in counts["wide"].items():
    win=view["windows"][band]
    report=result[band]={}
    for name in ("A","B"):
      hist=record["counts"][name]
      n=sum(hist.values())
      if not n: raise ValueError("empty step mix")
      missing={k:v for k,v in hist.items() if k not in win["widths"]}
      cells={}
      for key,count in hist.items():
        if key in missing: continue
        cell=cells[key]=dict(count=count,share=count/n,gaps={})
        for k,v in win["widths"][key]["families"].items():
          cell["gaps"][k]={label:v[label]["gap"]*count/n if "gap" in v[label] else None for label in ("peak","sample")}
      report[name]=dict(steps=n,missing=missing,by_width=cells)
      for label in ("peak","sample"):
        valid={k:v["gaps"]["attention"][label] for k,v in cells.items() if "attention" in v["gaps"] and v["gaps"]["attention"][label] is not None}
        report[name][label]=dict(ranking=sorted(valid,key=valid.get,reverse=True),sum_known_ms=sum(valid.values()),
                                 attention_6_8_ms=sum(valid[str(i)] for i in (6,7,8)) if all(str(i) in valid for i in (6,7,8)) else None)
  return result


def fixed_exposure(w):
  """Conditional trace floor. Freeze observed stock, host and copy exposure, never service sums."""
  t,host=w["step_account_ms"],w["step_map"]["host"]["ms_step"]
  stock=collections.Counter()
  for r in w["coverage"]["unpriced"]: stock[r["symbol"]]+=r["measured_ms"]
  generated,lower=(sum(r[k] for r in w["kernels"]) for k in ("ms_step","exclusive_floor_ms"))
  values=[*stock.values(),*host.values(),t["untraced"],t["exposed_copies"],lower,generated,w["step_floor"]["floor_ms"]]
  if not all(math.isfinite(x) and x>=0 for x in values) or lower>generated+INTERVAL_ATOL:
    raise ValueError("invalid fixed exposure or generated floor")
  for label,left,right in (("stock",sum(stock.values()),w["coverage"]["unpriced_ms"]),
                           ("kernels",generated+sum(stock.values()),t["exclusive"]),
                           ("host",sum(host.values()),t["idle"]),
                           ("trace",t["exclusive"]+t["idle"]+t["exposed_copies"],t["traced"])):
    if not abs(left-right)<=INTERVAL_ATOL: raise ValueError(f"step exposure mismatch: {label}")
  device=max(lower+sum(stock.values()),w["step_floor"]["floor_ms"])
  floor=device+t["exposed_copies"]+t["idle"]
  if floor>min(t["traced"],t["untraced"])+INTERVAL_ATOL: raise ValueError("conditional step floor exceeds measured time")
  return dict(scope="fixed trace shares, stock, API gaps and copies held constant; no causal or speed credit",
              generated_ms=generated,generated_exclusive_floor_ms=lower,stock_ms=dict(stock),host_ms=host,
              copies_ms=t["exposed_copies"],resource_bound_ms=w["step_floor"]["floor_ms"],
              conditional_floor_ms=floor,traced_ms=t["traced"],trace_gap_ms=t["traced"]-floor,
              untraced_ms=t["untraced"],trace_delta_ms=t["traced"]-t["untraced"],
              physical_floor_ms=None,missing=sorted({r["missing"] for r in w["coverage"]["unpriced"]}|
                 {"host dependency and minimum API cost","copy bytes and dependency order"}))

def fixed_times(events,widths):
  if not widths or len(events)<2*len(widths) or len(events)%2: raise ValueError("incomplete fixed scopes")
  costs=[]
  last=-1
  for a,b in zip(events[::2],events[1::2],strict=True):
    if a[1]!="B" or b[1]!="E" or a[2]<last or b[2]<=a[2] or b[3] not in (0,a[3]): raise ValueError("unordered fixed scopes")
    last=b[2]
    costs.append((a[3],(b[2]-a[2])/1000))
  if [x for x,_ in costs[-len(widths):]]!=widths: raise ValueError("fixed widths differ")
  return [x for _,x in costs[-len(widths):]]

def host_envelope(traced,plain,turn):
  _target_marks, _decode_starts = owner_import("boltbeam.search.realize", "_target_marks", "_decode_starts")
  from boltbeam.collectors.session_ab import log_of
  baseline=None
  report=[]
  for path,trace in ((traced,True),(plain,False)):
    path=pathlib.Path(path)
    doc=json.loads(path.read_text())
    if not doc["arms"] or doc["inputs"].get("count_only"): raise ValueError("missing timing or trace")
    for run in doc["arms"]:
      if not (run.get("attribution") if trace else run["valid"] and not run.get("attribution")): raise ValueError("wrong arm type")
      t,=[x for x in run["turns"] if x["i"]==int(turn)]
      log=log_of(path.parent,run)
      with log.open(errors="replace") as f:
        events,=[e for p,e in _target_marks(f,("srv.tgt_process","dec.fixed_run")) if p==t["prompt_tokens"]]
      starts=_decode_starts([x for x in events if x[0]=="srv.tgt_process"],t,tb.decode_row(doc["inputs"]["engine"]))
      widths=[w for w,_ in starts]
      identity=(doc["inputs"]["session"]["sha256"],doc["inputs"]["turns"],run["binary"]["sha256"],t["prompt_tokens"],t["sha256"],t["predicted_n"],t["draft_accepted"],widths)
      if baseline is not None and identity!=baseline: raise ValueError("matched replay required")
      baseline=identity
      values=fixed_times([x for x in events if x[0]=="dec.fixed_run"],widths)[1:]
      report.append(dict(log=str(log),traced=trace,n=len(values),mean_us=statistics.mean(values),median_us=statistics.median(values),max_us=max(values)))
  return dict(turn=int(turn),trace_sha256=sha256_file(traced),fixed_program_host_only=report)

TURNAROUND_CAP_US=1000.  # a graph build or a direct run, not a steady step

def turnaround_steps(events):
  """Host self time by scope between a pass's result and the next launch. Innermost scope owns the time."""
  cuts=dict(pick_to_draft=[],draft_to_verify=[],launch_to_wait=[])
  stack,seg,last=[],None,None
  for name,kind,ns,arg in events:
    if seg is not None: cuts[seg][-1][scope_label(stack)]+=(ns-last)/1000
    last=ns
    if kind=="B":
      stack.append((name,arg))
      if seg=="launch_to_wait" and name in ("srv.tgt_sync","srv.tgt_process"):
        if name=="srv.tgt_process": cuts[seg].pop()   # a prompt chunk, nobody waited for it
        seg=None
    elif kind=="E":
      if not stack or stack[-1][0]!=name: raise ValueError(f"unbalanced host mark {name}")
      stack.pop()
      inside=[n for n,_ in stack]
      pick="pick_to_draft" if name=="srv.tgt_sync" else "draft_to_verify" if name=="sched.sync" and "srv.spec_draft" in inside else None
      if pick:
        seg=pick
        cuts[seg].append(collections.Counter())
      elif (name,seg) in (("spec.draft","pick_to_draft"),("srv.tgt_process","draft_to_verify")) or (
            name=="fg.launch" and (inside[-1:],seg) in ((["fg.draft"],"pick_to_draft"),(["fg.target"],"draft_to_verify"))):
        seg=None
      if name=="srv.tgt_process":   # work queued behind the verify pass; a drafter that blocks shows here
        seg="launch_to_wait"
        cuts[seg].append(collections.Counter())
  return cuts   # a recording may end inside a scope

def scope_label(stack):
  if not stack: return "server loop"
  names=[n for n,_ in stack]
  owner=next((n for n in reversed(names[:-1]) if n.startswith(("srv.","fg."))),None)
  return f"{owner} > {names[-1]}" if owner else names[-1]

def host_turnarounds(path,turns):
  """Print the untraced host cost of both turnarounds, per arm run, from LLAMA_HOST_MARKS=1 server logs."""
  _target_marks = owner_import("boltbeam.search.realize", "_target_marks")
  from boltbeam.collectors.session_ab import log_of
  path=pathlib.Path(path)
  for run in json.loads(path.read_text())["arms"]:
    label=f"{run['name']} block {run['block']+1}"
    want={t["prompt_tokens"] for t in run["turns"] if t["i"] in turns}
    with log_of(path.parent,run).open(errors="replace") as f: cuts=[turnaround_steps(e) for p,e in _target_marks(f,None) if p in want]
    if not cuts: print(f"{label}: no host marks, left out")
    elif not len(want)==len(turns)==len(cuts): raise ValueError(f"{label}: missing host marks for turns {turns}")
    for seg in cuts and cuts[0]:
      steps=[c for x in cuts for c in x[seg]]
      if not steps: print(f"{label} {seg}: no steps"); continue
      kept=[c for c in steps if sum(c.values())<=TURNAROUND_CAP_US]
      if not kept: raise ValueError(f"{label}: no {seg} under {TURNAROUND_CAP_US:.0f} us in {len(steps)} steps")
      sums=[sum(c.values()) for c in kept]
      print(f"{label} {seg}: mean {statistics.mean(sums):.1f} us, median {statistics.median(sums):.1f} us, {len(kept)} steps, {len(steps)-len(kept)} above {TURNAROUND_CAP_US:.0f} us left out")
      parts=sum(kept,collections.Counter())
      for k,v in parts.most_common():
        if v/len(kept)>=.5: print(f"  {v/len(kept):7.1f}  {k}")

def clean_stock(doc,view,pairs):
  from boltbeam.core.canonical import sha256_json
  view["source_map"]=sha256_json(doc)
  stock_forward_receipt, stock_price = owner_import("boltbeam.search.region_time", "stock_forward_receipt", "stock_price")
  sources=[doc[k] for k in ("source","extra_depth") if doc.get(k)]
  if len(sources)!=len(pairs): raise ValueError("one count and trace pair per source")
  for src,(count,trace) in zip(sources,pairs,strict=True):
    if sha256_file(pathlib.Path(src["path"]))!=src["sha256"]: raise ValueError("changed shape map")
    base=json.loads(pathlib.Path(src["path"]).read_bytes())
    run,=json.loads((pathlib.Path(trace)/"session_ab.json").read_bytes())["arms"]
    if run["binary"]["sha256"]!=base["config"]["binary_sha256"]: raise ValueError("trace build mismatch")
    for original in base["windows"]:
      name=original["window"]
      w,=[item for item in doc["windows"] if item["window"]==name]
      m=w["step_map"]
      if sha256_file(pathlib.Path(trace)/f"cap-{name}.sqlite")!=m["trace_sha256"]: raise ValueError("trace mismatch")
      prices=[]
      for part in m["retained"]["parts"]:
        for turn in part["ids"]:
          rec=stock_forward_receipt(count,trace,turn)
          prices.append(stock_price(rec,base,doc))
      view["windows"][name]["clean_waterfall"]=dict(waterfall(w,prices),trace_sha256=sha256_file(pathlib.Path(trace)/"session_ab.json"))

def waterfall(w,prices):
  m=w["step_map"]
  clean=m["retained"]
  ids=[str(i) for p in clean["parts"] for i in p["ids"]]
  bins=[b for i in ids for b in m["turn_width"][i].values()]
  n=sum(b["n"] for b in bins)
  if not n or n!=sum(p["intervals"] for p in prices) or n+len(ids)!=clean["steps"]: raise ValueError("interior step mismatch")
  sums=collections.Counter()
  for b in bins:
    for key,x in b["parts"].items():
      if key.startswith("idle/") or key=="copies_or_unjoined":
        sums[key]+=x["ms"]/n
      else:
        sums["device"]+=x["ms"]/n
        sums["priced"]+=x["known_floor"]/n
        sums["held"]+=x["unpriced_ms"]/n
        if "pooled_route_estimate" in x:
          sums["routed"]+=x["pooled_route_estimate"]/n
          sums["held"]-=x["unpriced_ms"]/n
  if any(r["conflict"] for p in prices for r in p["widths"].values()): raise ValueError("stock cold model exceeds exposure")
  exposed=0.
  for p in prices:
    exposed+=p["exposed"]*p["intervals"]/n
    sums["cold_q8"]+=p["cold"]*p["intervals"]/n
    sums["held"]-=p["exposed"]*p["intervals"]/n
  traced=sum(b["ms"] for b in bins)/n
  host=sum(v for k,v in sums.items() if k.startswith("idle/"))
  other=host+sums["copies_or_unjoined"]
  floor=sum(sums[k] for k in ("priced","routed","held","cold_q8"))+other
  if not all(math.isfinite(v) and v>=0 for v in sums.values()) or abs(sums["device"]+other-traced)>INTERVAL_ATOL or floor>min(traced,clean["ms_step"])+INTERVAL_ATOL:
    raise ValueError("invalid clean exposure")
  stock=dict(exposed=exposed,cold=sums["cold_q8"],gap=exposed-sums["cold_q8"],conflicts=0)
  return dict(stock_q8=stock,turns=ids,intervals=n,wall_ms=clean["ms_step"],trace_ms=traced,host_ms=host,parts_ms=dict(sums),
              conditional_ms=floor,scope="trace exposure with host, copies and unresolved work held, pooled routes and cold Q8. No speed credit")
