"""workflow/session_compare: session-ab runs compared turn by turn, across arms, runs and machines (docs/session-ab.md
"Comparing runs"): each turn's reply (sha256) and its draft schedule (SCHEDULE: tokens predicted, drafted and accepted,
as session-ab records them), against the first run named; plus each run's count-only totals. Reads records only: two
session_ab.json files from two machines compare as two from one. A differing reply is located to its first differing
token when both runs saved their replies (--save-replies). --fusions-off (fusions): the same two arms with the engine's
stock fusions off (session-ab --fusions-off twins) says whether a divergence is the engine's own fusion choice."""
from __future__ import annotations

import json
import math
import pathlib
import re
import statistics
from collections.abc import Mapping
from typing import Any

from boltbeam.vocab import SCHEMA_SESSION_COMPARE

FILE = "session_ab.json"
SCHEDULE = ("predicted_n", "draft_n", "draft_accepted")   # a turn's draft schedule: session-ab's turn row fields
COUNTS = ("prompt_n", *SCHEDULE)


def _cumulative(log, turns):
  """One position counter vector per turn boundary. Align by both cumulative token deltas, including warm-up."""
  pat = r"statistics\s+\S+: #calls\(b,g,a\) =\s*\d+\s+\d+\s+(\d+), #gen drafts =\s*\d+, #acc drafts =\s*(\d+), #gen tokens =\s*(\d+), #acc tokens =\s*(\d+), .*?#acc rate/pos = \(([^)]*)\)"
  rows = [(0,0,0,0,[])]
  for m in re.finditer(pat,log):
    rows.append((*map(int,m.groups()[:4]), [float(x) for x in m[5].split(",") if x.strip()]))
  want = [(t["draft_n"],t["draft_accepted"]) for t in turns]
  diff = [(b[2]-a[2],b[3]-a[3]) for a,b in zip(rows,rows[1:])]
  fit = [i for i in range(len(rows)-len(turns)) if diff[i:i+len(turns)]==want]
  if len(fit)!=1: raise ValueError("draft position counters: absent or ambiguous turn alignment")
  return rows[fit[0]:fit[0]+len(turns)+1]


def _draft_positions(a,b,counts=None):
  """Conservative integer intervals. Rates are cumulative, rounded to 3 places, per call with a proposal."""
  def bounds(r,i):
    if i==1: return r[1],r[1]
    if i>len(r[4]): return 0,0
    v=round(r[4][i-1]*1000)
    return (-(-(2*v-1)*r[0]//2000), (2*v+1)*r[0]//2000)
  calls,total=b[0]-a[0],b[3]-a[3]
  if counts is not None and (calls!=sum(n for w,n in counts.items() if w>1) or b[2]-a[2]!=sum((w-1)*n for w,n in counts.items())):
    raise ValueError("verify widths disagree with proposed tokens or draft calls")
  offers=[calls]*len(b[4]) if counts is None else [sum(n for w,n in counts.items() if w>i) for i in range(1,max(counts))]
  lo,hi=[],[]
  for i,n in enumerate(offers,1):
    (l,u),(x,y)=bounds(a,i),bounds(b,i)
    lo.append(max(0,x-u))
    hi.append(min(n,y-l))
  # Accepted prefixes are nested. Intersect with the exact total before predicting capped yield.
  while True:
    before=lo[:],hi[:]
    for i in range(len(lo)):
      lo[i]=max(lo[i],max(lo[i:]),total-sum(hi)+hi[i])
      hi[i]=min(hi[i],min(hi[:i+1]),total-sum(lo)+lo[i])
      if lo[i]>hi[i]: raise ValueError(f"impossible accepted count at position {i+1}")
    if before==(lo,hi): break
  if not sum(lo)<=total<=sum(hi): raise ValueError("accepted count outside position bounds")
  if counts is None: return list(zip(lo,hi))
  # Feasible central estimate, not independent rounded differences, which need not sum to total.
  t=(total-sum(lo))/max(1,sum(hi)-sum(lo))
  return [dict(position=i+1,offered=n,accepted_bounds=[l,h],accepted_est=l+t*(h-l),accepted_per_step=(l+t*(h-l))/sum(counts.values()),
               rate_if_offered=(l+t*(h-l))/n,rate_bounds=[l/n,h/n]) for i,(n,l,h) in enumerate(zip(offers,lo,hi))]


def accepted_prefixes(folder,arm,ids):
  """Cumulative counters bound accepted counts. They do not say how often each position was offered."""
  from boltbeam.collectors.session_ab import log_of
  c=_cumulative(log_of(folder,arm).read_text(errors="replace"),arm["turns"])
  return {r["i"]:_draft_positions(a,b) for r,a,b in zip(arm["turns"],c,c[1:]) if r["i"] in ids}


def _draft_band(window, turns, counters):
  axis=window["axes"]
  ids=window["turns"]
  indices=[j for j,t in enumerate(turns) if t["i"] in ids]
  if not ids or len(indices)!=len(ids) or indices!=list(range(indices[0],indices[-1]+1)): raise ValueError("need contiguous traced turns")
  block=[turns[i] for i in indices]
  steps=sum(t["predicted_n"]-1-t["draft_accepted"] for t in block)
  if steps<=0 or steps!=window["counted_steps"] or any(t.get("win")!=window["window"] for t in block):
    raise ValueError("map and traced run disagree on turns or steps")
  roles=axis["rows_by_role"]
  def widths(role):
    if "U" in roles[role]: raise ValueError(f"{role} width unknown")
    return {int(w):round(x["a_step"]["value"]*steps) for w,x in roles[role].items()}
  counts=widths("verify")
  if sum(counts.values())!=steps or widths("catch-up")!=counts: raise ValueError("verify and catch-up width counts disagree")
  pos=_draft_positions(counters[indices[0]],counters[indices[-1]+1],counts)
  wall=window["untraced_step_ms"]["value"]
  if not wall or wall<=0: raise ValueError("untraced step time required")
  total=sum(t["draft_accepted"] for t in block)
  baseline=1000*(1+total/steps)/wall
  draft=axis["passes"]["draft"]
  d=draft["busy_ms"]["value"]
  draft_step=d*draft["a_step"]["value"]
  verify={w:roles["verify"][str(w)]["busy_ms"]["value"] for w in counts}
  catch={w:roles["catch-up"][str(w)]["busy_ms"]["value"] for w in counts}
  def predict(k,fixed=False,flat=False):
    def cost(w):
      return (verify[1] if flat and w<=5 else verify[w])+catch[w]
    delta=sum(n*(cost(k+1 if fixed else min(w,k+1))-cost(w)) for w,n in counts.items())/steps
    step=wall+delta+((d if k else 0)-draft_step if fixed else 0)
    if step<=0: raise ValueError("impossible projected step time")
    lower=max(sum(p["accepted_bounds"][0] for p in pos[:k]),total-sum(p["accepted_bounds"][1] for p in pos[k:]))
    upper=min(sum(p["accepted_bounds"][1] for p in pos[:k]),total-sum(p["accepted_bounds"][0] for p in pos[k:]))
    est=sum(p["accepted_est"] for p in pos[:k])
    if fixed:
      # Advisory sensitivity only. Longer forced windows have unobserved prefix outcomes.
      prev=1.0
      est=upper=0
      max_seen=steps
      for p in pos[:k]:
        prev=min(prev,p["rate_if_offered"])
        max_seen=min(max_seen,steps-p["offered"]+p["accepted_bounds"][1])
        est+=prev*steps
        upper+=max_seen
    def rate(v): return 1000*(1+v/steps)/step
    return dict(draft=k,verify_width=k+1,step_ms=step,tok_s=rate(est),delta_tok_s=rate(est)-baseline,
                accepted_per_step_est=est/steps,break_even_accepted_per_step=baseline*step/1000-1,
                delta_bounds=[rate(v)-baseline for v in (lower,upper)])
  caps=[predict(w-1) for w in sorted(counts) if w>1]
  fixed=[predict(w-1,True) for w in sorted(counts) if w<=max(map(int,roles["draft"]))]
  flat=[predict(w-1,flat=True) for w in sorted(counts) if w>1]
  def best(rows): return max(rows,key=lambda row: row["tok_s"]) if rows else None
  return dict(window=window["window"],depth=window["depth"],steps=steps,turns=[{k:t[k] for k in ("i","prompt_tokens","predicted_n","draft_accepted")} for t in block],
              baseline_tok_s=baseline,step_ms=wall,positions=pos,verify_counts=counts,verify_busy_ms=verify,catch_up_busy_ms=catch,
              draft_busy_ms_step=draft_step,draft_busy_ms_pass=d,adaptive_caps=caps,best=best(caps),flat_through_five=best(flat),
              fixed_sensitivity=fixed,fixed_best_scenario=best(fixed),fixed_optimum=None,
              missing_verify_widths=sorted(set(range(1,max(counts)+1))-set(counts)))


def draft_prediction(spec, reference, path):
  from boltbeam.collectors.session_ab import log_of
  runs=runs_of(spec)
  if len(runs)!=1 or not runs[0][2].get("attribution"): raise ValueError("draft map requires one traced attribution run")
  run=runs[0][2]
  from boltbeam.workflow.session_ab import untraced_runs
  _,arm,_,doc=_record(reference)
  if not arm:
    if len(refs:=runs_of(reference))!=1: raise ValueError("select one reference arm with @ARM")
    arm=refs[0][2]["name"]
  timing=untraced_runs(doc,arm)
  if any(run.get("files")!=ref.get("files") for ref in timing): raise ValueError("sampled and untraced payloads differ")
  log=log_of(run["folder"],run)
  counters=_cumulative(log.read_text(errors="replace"),run["turns"])
  windows=json.loads(pathlib.Path(path).expanduser().read_text())["windows"]
  if not windows: raise ValueError("no traced windows")
  for w in windows:
    per=[sum(t["predicted_ms"] for t in ref["turns"] if t["i"] in w["turns"])/w["counted_steps"] for ref in timing]
    if len(per)>1 and per!=w.get("untraced_runs_ms"): raise ValueError("draft map timing repeats differ")
    if not math.isclose(statistics.median(per),w["untraced_step_ms"]["value"] or 0):
      raise ValueError(f"{w['window']}: map untraced step does not match timing reference")
  return dict(map=str(path),log=str(log),bands=[_draft_band(w,run["turns"],counters) for w in windows],
              interpretation="Estimate only. Decode excludes first token. Width=1+draft. Adaptive caps retain observed shorter windows and prefixes, with draft cost unchanged. "
              "Untraced step plus change in traced verify and catch-up GPU busy time. Host time, overlap and subsequent decisions held fixed. "
              "Bounds cover log rounding only for caps. Fixed optimum unidentified. Fixed sensitivity optimistically transfers proposal-conditional acceptance to all steps "
              "(monotone prefix), one draft pass, no draft pass at zero. Fixed bounds allow every withheld position to fail or succeed subject to prefix. "
              "Missing widths excluded. No statistical timing interval.")


def runs_of(spec:str) -> list[tuple[str, str, dict[str, Any]]]:
  """NAME=PATH[@ARM] (PATH a record or its folder) as (label, the @ARM given or '', the arm's run) per valid run, in record order.
  An attribution run (traced or timed: never a timing row) is read as one: its replies and draft schedule are the run's own."""
  name,arm,p,doc=_record(spec)
  got = [a for a in doc.get("arms") or [] if (a.get("valid") or a.get("attribution")) and (not arm or a["name"] == arm)]
  if not got: raise ValueError(f"{spec}: no valid run{' of arm ' + arm if arm else ''} in {p}")
  many = {a["name"]: sum(b["name"] == a["name"] for b in got) for a in got}
  folder = p if p.is_dir() else p.parent
  return [(f"{name}:{a['name']}" + (f"#{a['block'] + 1}" if many[a["name"]] > 1 else ""), arm, {**a, "folder": str(folder)}) for a in got]


def _record(spec):
  name, _, src = spec.partition("=")
  path, _, arm = src.rpartition("@") if "@" in src and "/" not in src.rpartition("@")[2] else (src, "", "")
  if not name or not src:
    raise ValueError(f"{spec!r}: give NAME=PATH[@ARM]")
  p = pathlib.Path(path).expanduser()
  return name,arm,p,json.loads((p / FILE if p.is_dir() else p).read_text())


def replies(a:Mapping[str, Any]) -> dict[int, dict[str, Any]]:
  """A run's saved replies by turn (session-ab --save-replies: replies/PAIR-NAME-ATTEMPT.jsonl); {} when not saved."""
  f = pathlib.Path(a.get("folder") or ".") / "replies" / f"{a.get('pair', a['block']) + 1}-{a['name']}-{a.get('attempt', 0) + 1}.jsonl"
  return {(r := json.loads(x))["i"]: r for x in f.read_text().splitlines() if x.strip()} if a.get("folder") and f.is_file() else {}


def first_token(a:Mapping[str, Any] | None, b:Mapping[str, Any] | None, context:int = 60) -> dict[str, Any]:
  """Where two saved replies of one turn part: the first token index that differs (or where the shorter one ends), the
  two tokens, and the text both share before it (its tail) with each reply's next characters."""
  if not a or not b or not isinstance(a.get("tokens"), list) or not isinstance(b.get("tokens"), list):
    return {"token": None, "why": "no saved token ids for this turn (session-ab --save-replies)"}
  ta, tb = a["tokens"], b["tokens"]
  k = next((j for j, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
  if k == len(ta) == len(tb):
    return {"token": None, "why": "the token ids match (the text differs only after tokenizing)"}
  xa, xb = a.get("text") or "", b.get("text") or ""
  c = next((j for j, (x, y) in enumerate(zip(xa, xb)) if x != y), min(len(xa), len(xb)))
  return {"token": k, "of": [len(ta), len(tb)], "ids": [ta[k] if k < len(ta) else None, tb[k] if k < len(tb) else None],
          "before": xa[max(0, c - context):c], "next": [xa[c:c + context // 2], xb[c:c + context // 2]]}


def pair(ref:list[dict[str, Any]], run:list[dict[str, Any]], ra:Mapping[int, Any] | None = None, rb:Mapping[int, Any] | None = None) -> dict[str, Any]:
  """Two runs' turns by index: replies equal (sha256, both present), schedules equal (every SCHEDULE field), the turns
  that differ and how (a differing reply's first token when ra and rb, the runs' saved replies, hold it), and turns only one run has."""
  a, b = ({t["i"]: t for t in x} for x in (ref, run))
  both = sorted(a.keys() & b.keys())
  differ = []
  for i in both:
    what = ["reply"] if not (a[i].get("sha256") and a[i].get("sha256") == b[i].get("sha256")) else []
    what += [f for f in SCHEDULE if a[i].get(f) != b[i].get(f)]
    if what:
      differ.append({"i": i, "differ": what, **{f: [a[i].get(f), b[i].get(f)] for f in SCHEDULE if f in what},
                     **({"first": first_token(ra.get(i), rb.get(i))} if "reply" in what and ra and rb else {})})
  return {"turns": len(both), "replies": len(both) - sum("reply" in d["differ"] for d in differ),
          "schedules": len(both) - sum(any(f in d["differ"] for f in SCHEDULE) for d in differ), "differ": differ,
          "only": sorted(a.keys() ^ b.keys()), "same": not differ and a.keys() == b.keys()}


def totals(run:Mapping[str, Any]) -> dict[str, Any]:
  """A run's count-only figures: turns, the counters summed, acceptance, the kernel list's loads and the switches ignored."""
  t = run.get("turns") or []
  out: dict[str, Any] = {"turns": len(t), **{f: sum(x.get(f) or 0 for x in t) for f in COUNTS}}
  out["acceptance"] = out["draft_accepted"] / out["draft_n"] if out["draft_n"] else None
  kl = run.get("kernel_load") or {}
  return {**out, "loaded": len(kl.get("loaded") or []), "dropped": len(kl.get("dropped") or {}), "not_loaded": len(run.get("not_loaded") or []), "switch_ignored": len(run.get("switch_ignored") or {})}


def record(specs:list[str]) -> dict[str, Any]:
  """Every run against the first in its group: one group when every spec names its arm (all against the first), else
  one per arm name (each record's runs of that arm against the first spec's)."""
  names = [s.partition("=")[0] for s in specs]
  if len(set(names)) != len(names):
    raise ValueError(f"a NAME twice in {', '.join(names)}: each run is labelled by its spec's name")
  from boltbeam.collectors.session_ab import request_mode_of
  if len(modes := {s: request_mode_of(_record(s)[3]) for s in specs}) and len(set(modes.values())) > 1:   # --request: another request is another workload
    raise ValueError("NOT comparable: the runs were sent in different request modes (session-ab --request): " + "; ".join(f"{k}: {v}" for k, v in modes.items()))
  runs = [r for s in specs for r in runs_of(s)]
  one = all(arm for _, arm, _ in runs)   # every spec named its arm: all against the first; else by arm name
  groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
  for label, _, a in runs:
    groups.setdefault("" if one else a["name"], []).append((label, a))
  out = {"schema": SCHEMA_SESSION_COMPARE, "specs": list(specs), "schedule": list(SCHEDULE), "totals": {label: totals(a) for label, _, a in runs}, "pairs": []}
  for arm, rs in groups.items():
    if len(rs) < 2:
      out.setdefault("unpaired", []).append(rs[0][0])
    for label, a in rs[1:]:
      out["pairs"].append({"reference": rs[0][0], "run": label, **pair(rs[0][1]["turns"], a["turns"], replies(rs[0][1]), replies(a))})
  from boltbeam.workflow.session_ab import reasoning_mismatch
  if why := reasoning_mismatch([(label, a) for label, _, a in runs]):   # a run at another reasoning setting decodes another workload
    out["reasoning"] = why
  out["same"] = bool(out["pairs"]) and all(p["same"] for p in out["pairs"]) and not out.get("unpaired")   # a run left unpaired was not shown identical
  return out


def lines(rec:Mapping[str, Any]) -> list[str]:
  out = [f"{label}: {t['turns']} turns, predicted {t['predicted_n']:,}, drafted {t['draft_n']:,}, accepted {t['draft_accepted']:,}"
         + (f" ({t['acceptance']:.3f})" if t["acceptance"] is not None else "") + f", prompt {t['prompt_n']:,}; kernels loaded {t['loaded']}, "
         f"dropped {t['dropped']}, not loaded {t['not_loaded']}, switches ignored {t['switch_ignored']}" for label, t in rec["totals"].items()]
  for p in rec["pairs"]:
    out.append(f"{p['run']} against {p['reference']}: replies {p['replies']}/{p['turns']}, draft schedules {p['schedules']}/{p['turns']}"
               + (f", turns in one run only: {p['only']}" if p["only"] else "") + (" IDENTICAL" if p["same"] else ""))
    out += [f"  turn {d['i']}: " + ", ".join(f + (f" {d[f][0]} vs {d[f][1]}" if f in d else "") for f in d["differ"]) + _first(d.get("first")) for d in p["differ"][:20]]
    if len(p["differ"]) > 20:
      out.append(f"  ... {len(p['differ']) - 20} more (the record lists all)")
  out += [f"unpaired (nothing to compare with): {', '.join(rec['unpaired'])}"] if rec.get("unpaired") else []
  out += [rec["reasoning"]] if rec.get("reasoning") else []
  if f := rec.get("fusions"):
    return out + [f"fusions off: {f['off']['run']} against {f['off']['reference']}: replies {f['off']['replies']}/{f['off']['turns']}"] + \
      [x for d in f["off"]["differ"][:20] if "first" in d for x in [f"  turn {d['i']}: reply" + _first(d["first"])]] + \
      [f"tensor: {f['tensor']}", f"RESULT: {FUSION_SAYS[f['verdict']]}"]
  return out + [f"RESULT: {'IDENTICAL' if rec['same'] else 'DIFFER' if any(not p['same'] for p in rec['pairs']) else 'NOT ALL COMPARED (unpaired runs)'}"]


def _first(f:Mapping[str, Any] | None) -> str:
  if not f:
    return ""
  return (f"; first differing token {f['token']} (of {f['of'][0]} / {f['of'][1]}), ids {f['ids'][0]} vs {f['ids'][1]}, after ...{f['before']!r}: "
          f"{f['next'][0]!r} vs {f['next'][1]!r}") if f["token"] is not None else f"; {f['why']}"


FUSION_SAYS = {"same": "the two arms' replies match with the stock fusions on and off: no divergence to explain",
               "fusion": "FUSION-SENSITIVE: the replies differ only with the engine's stock fusions on; with them off they match. The change moved "
                         "which fusions the engine takes (a fusion check that reads buffer placement), not its own arithmetic",
               "not_fusion": "NOT THE FUSIONS: the replies differ with the stock fusions off too (the change's own arithmetic, or another layout dependence)",
               "off_only": "the replies match with the fusions on and differ with them off (the fusion-off path itself is order-sensitive here)"}


def fusions(on:list[str], off:list[str]) -> dict[str, Any]:
  """Two arms with the engine's stock fusions on (the comparison's own two specs) and off (two more: their session-ab
  --fusions-off twins): the verdict (FUSION_SAYS). One run a spec and the same turns on both sides, else refused."""
  sides = []
  for specs in (on, off):
    got = record(specs)
    if len(got["pairs"]) != 1 or len(got["totals"]) != 2:
      raise ValueError(f"{' '.join(specs)}: give two specs that name one valid run each (NAME=PATH@ARM): the fusion check compares one pair a side")
    if not got["pairs"][0]["turns"] or got["pairs"][0]["only"]:
      raise ValueError(f"{' '.join(specs)}: the two runs do not hold the same turns (a run cut short): nothing to compare turn by turn")
    sides.append(got)
  s_on, s_off = (g["pairs"][0] for g in sides)
  verdict = {(True, True): "same", (False, True): "fusion", (False, False): "not_fusion", (True, False): "off_only"}[
    (s_on["replies"] == s_on["turns"], s_off["replies"] == s_off["turns"])]
  return {**sides[0], "fusions": {"off": s_off, "off_specs": list(off), "verdict": verdict,
                                  "tensor": "not located: no BoltBeam command reads a graph node's values on two runs (tool gap)"}}


__all__ = ["COUNTS", "FUSION_SAYS", "SCHEDULE", "cross_engine", "cross_lines", "cross_teacher", "first_token", "fusions", "lines", "pair", "record", "replies", "runs_of", "totals"]


def first_prompt(specs):
  """Server task zero only, with matched counts. Excludes load, generation and client time."""
  from boltbeam.collectors.session_ab import log_of
  result={}
  for spec in specs:
    for label,arm,run in runs_of(spec):
      if not arm or not run.get("valid") or label in result: raise ValueError("select distinct valid @arms")
      path=log_of(run["folder"],run).resolve()
      if any(path.samefile(r["log"]) for r in result.values()): raise ValueError("repeated task 0 log")
      with path.open(errors="replace") as f:
        matches=[m.groups() for line in f if (m:=re.search(r" I slot +print_timing: id +0 \| task 0 \| prompt eval time = +(\d+\.\d+) ms / +([1-9]\d*) tokens\b",line))]
      if len(matches)!=1: raise ValueError(f"{path}: expected one slot 0 task 0 prompt timing")
      ms,n=matches[0]
      result[label]=dict(prompt_ms=float(ms),tokens=int(n),log=str(path))
  if len(result)<2 or len({r["tokens"] for r in result.values()})!=1: raise ValueError("need matched first prompt counts")
  ref=next(iter(result.values()))["prompt_ms"]
  for row in result.values(): row["delta_ms"]=round(row["prompt_ms"]-ref,3)
  return result


# --- session-ab --cross: one session on several engines (collectors/session_ab.cross_run) ------------------------------------
CROSS_SAME = ("session", "turns", "history", "lengths", "gaps")   # inputs every engine's records must share, with the request mode


def _kind(t:Mapping[str, Any]) -> str:
  r, c = t.get("reasoning_chars"), t.get("content_chars")
  return "unknown" if r is None and c is None else "reasoning only" if r and not c else "content only" if c and not r else "reasoning and content" if r and c else "empty"


def _width(engine:str, run:Mapping[str, Any]) -> int | None:
  """The verify width a run's command fixes, or None: NInfer `--spec-length-policy fixed --draft-tokens K` is K + 1 (its
  captured target widths are {4, K+1}: ninfer q4/work.cpp:16-20); the port's forced control BB_TEACHER_WIDTH=W."""
  from boltbeam.collectors.replay import flag_value
  argv = [str(x) for x in run.get("command") or []]
  if engine == "ninfer":
    k = flag_value(argv, ("--draft-tokens",))
    return int(k) + 1 if flag_value(argv, ("--spec-length-policy",)) == "fixed" and k and k.isdigit() else None
  w = (run.get("switches") or {}).get("BB_TEACHER_WIDTH")
  return int(w) if w and str(w).isdigit() else None


def _engine_figures(engine:str, runs:list[Mapping[str, Any]]) -> dict[str, Any]:
  """One engine's runs pooled: decode tok/s, ms and tokens a step, accepted/drafted, cold prefill and TTFT, each engine's
  own step convention stated (its adapter's `steps`, else steps = decode intervals - accepted, the 12-20 rule)."""
  from boltbeam.collectors.replay import REPLAY_ENGINES
  row = REPLAY_ENGINES.get(engine, {})
  first = row.get("decode_first", 1)   # tokens of a reply its decode clock does not cover (llama.cpp, NInfer: the first, from the prompt)
  turns = [t for r in runs for t in r.get("turns") or []]
  own = bool(turns) and all(t.get("decode_steps") is not None for t in turns)
  n = sum(max(0, (t.get("predicted_n") or 0) - first) for t in turns)
  ms = sum(t.get("predicted_ms") or 0.0 for t in turns)
  acc, dr = sum(t.get("draft_accepted") or 0 for t in turns), sum(t.get("draft_n") or 0 for t in turns)
  steps = sum(t["decode_steps"] for t in turns) if own else n - acc
  rounds = sum(t.get("spec_rounds") or 0 for t in turns)
  cold, warm = [], []
  for r in runs:
    f, ts = r.get("fill") or {}, r.get("turns") or []
    if f.get("prompt_ms") is not None:
      cold.append({"run": r.get("block"), "prompt_tokens": f.get("prompt_tokens"), "prefill_s": f["prompt_ms"] / 1e3, "ttft_s": (f.get("wall_ms") or 0) / 1e3, "from": "the untimed history fill"})
    elif ts and ts[0]["i"] == 1 and ts[0].get("prompt_ms") is not None:
      cold.append({"run": r.get("block"), "prompt_tokens": ts[0].get("prompt_tokens"), "prefill_s": ts[0]["prompt_ms"] / 1e3, "ttft_s": (ts[0].get("ttft_ms") or 0) / 1e3, "from": "turn 1"})
    warm += [t["ttft_ms"] for t in ts if t["i"] > 1 and t.get("ttft_ms") is not None]
  rate = lambda rr: 1e3 * sum(max(0, (t.get("predicted_n") or 0) - first) for t in rr["turns"]) / sum(t.get("predicted_ms") or 0.0 for t in rr["turns"]) if rr.get("turns") and sum(t.get("predicted_ms") or 0.0 for t in rr["turns"]) else None  # noqa: E731
  widths = {_width(engine, r) for r in runs}
  return {"engine": engine, "runs": len(runs), "turns": len(turns), "decode_tokens": n, "decode_ms": ms,
          "decode_tok_s": 1e3 * n / ms if ms else None, "per_run_tok_s": [rate(r) for r in runs],
          "steps": steps, "ms_per_step": ms / steps if steps else None, "tokens_per_step": n / steps if steps else None,
          "accepted": acc, "drafted": dr, "acceptance": acc / dr if dr else None,
          **({"spec_rounds": rounds, "drafted_per_round": dr / rounds} if rounds else {}),
          "width": widths.pop() if len(widths) == 1 else "mixed",
          "steps_from": ("the engine's own count: " + row.get("steps", "decode_steps on the turn rows")) if own else
                        "derived: decode intervals - accepted drafts, tails included (ninfer-measure-20261220 README, '12-20 Go replay')",
          "decode_intervals": f"predicted_n - {first} a reply", "cold_prefill": cold, "warm_ttft_ms": statistics.fmean(warm) if warm else None,
          "unknown": next((r.get("unknown") for r in runs if r.get("unknown")), {})}


def cross_engine(folder:str | pathlib.Path) -> dict[str, Any]:
  """Read a session-ab --cross folder (cross_runs.json): per engine its valid runs pooled (_engine_figures), and the
  text each engine produced, turn by turn against the first engine's first run: reply sha256, kind (reasoning / content
  by streamed characters) and length, a reply ended before its max_tokens, prompt tokens. Refused when the records differ
  in request mode or in CROSS_SAME; a matched-width claim only when every engine's command fixes the same width."""
  from boltbeam.collectors.session_ab import CROSS_RUNS, request_mode_of
  root = pathlib.Path(folder).expanduser()
  plan = json.loads((root / CROSS_RUNS).read_text())
  recs = [(x, json.loads(pathlib.Path(x["path"]).read_text())) for x in plan["records"] if pathlib.Path(x["path"]).is_file()]
  if not recs: raise ValueError(f"{root}: no session-ab record of the --cross plan")
  keys = {(request_mode_of(d), *(json.dumps((d["inputs"].get(k) or {}).get("sha256") if k == "session" else d["inputs"].get(k), sort_keys=True) for k in CROSS_SAME)) for _, d in recs}
  if len(keys) > 1:
    return {"schema": "boltbeam.session_cross.v1", "refused": "NOT comparable: the engines' records differ in request mode, session, turns, history, lengths or gaps: "
            + "; ".join(f"{x['name']}#{x['block'] + 1}: mode {request_mode_of(d)}, history {d['inputs'].get('history')}, turns {d['inputs'].get('turns')}" for x, d in recs)}
  names = list(dict.fromkeys(s["name"] for s in plan["specs"]))
  runs = {n: [{**a, "block": x["block"]} for x, d in recs if x["name"] == n for a in d["arms"] if a.get("valid")] for n in names}
  engines = {s["name"]: s["engine"] for s in plan["specs"]}
  out = {"schema": "boltbeam.session_cross.v1", "request_mode": request_mode_of(recs[0][1]), "history": recs[0][1]["inputs"].get("history"),
         "turns": recs[0][1]["inputs"].get("turns"), "engines": {n: _engine_figures(engines[n], runs[n]) if runs[n] else {"engine": engines[n], "runs": 0} for n in names}}
  ws = {f.get("width") for f in out["engines"].values()}
  out["matched_width"] = ws.pop() if len(ws) == 1 and None not in ws and "mixed" not in ws else None
  ref = names[0]
  text = []
  for n in names[1:]:
    if not runs[ref] or not runs[n]: continue
    a, b = ({t["i"]: t for t in runs[x][0]["turns"]} for x in (ref, n))
    for i in sorted(a.keys() & b.keys()):
      x, y = a[i], b[i]
      text.append({"engine": n, "i": i, "same": bool(x.get("sha256")) and x.get("sha256") == y.get("sha256"), "kind": [_kind(x), _kind(y)],
                   "predicted_n": [x.get("predicted_n"), y.get("predicted_n")], "ended_early": [(t.get("predicted_n") or 0) < (t.get("reply_wanted") or 0) for t in (x, y)],
                   "prompt_tokens": [x.get("prompt_tokens"), y.get("prompt_tokens")]})
  out["text"] = text
  out["text_same"] = bool(text) and all(t["same"] for t in text)
  return out


def cross_lines(got:Mapping[str, Any]) -> list[str]:
  if got.get("refused"):
    return [got["refused"], "RESULT: REFUSED"]
  f = lambda v, d=3: "unknown" if v is None else f"{v:.{d}f}"  # noqa: E731
  out = [f"session-ab --cross: request mode {got['request_mode']}, history {got['history']}, turns {got['turns'][0]}-{got['turns'][1]}"
         + (f", every engine at verify width {got['matched_width']}" if got.get("matched_width") else ", verify widths not matched (each engine's own)")]
  for n, e in got["engines"].items():
    if not e.get("runs"):
      out.append(f"  {n} ({e['engine']}): no valid run"); continue
    out.append(f"  {n} ({e['engine']}): {e['runs']} runs, {e['turns']} turns: decode {f(e['decode_tok_s'], 2)} tok/s (runs {', '.join(f(x, 2) for x in e['per_run_tok_s'])}), "
               f"{f(e['ms_per_step'])} ms/step, {f(e['tokens_per_step'])} tok/step, accepted/drafted {e['accepted']}/{e['drafted']} ({f(e['acceptance'])})"
               + (f", {f(e['drafted_per_round'], 2)} drafts a round over {e['spec_rounds']} rounds" if e.get("spec_rounds") else "") + f", width {e['width']}")
    out.append(f"    steps: {e['steps_from']}; decode intervals {e['decode_intervals']}")
    out += [f"    cold prefill ({c['from']}, run {c['run'] + 1}): {c['prompt_tokens']} prompt tokens, {f(c['prefill_s'])} s prefill, {f(c['ttft_s'])} s TTFT" for c in e["cold_prefill"]]
    out.append(f"    warm TTFT {f(e['warm_ttft_ms'], 1)} ms" + "".join(f"; not reported: {k} ({v})" for k, v in (e.get("unknown") or {}).items()))
  diff = [t for t in got["text"] if not t["same"]]
  out.append("  text: the same reply on every compared turn" if got["text_same"] else
             f"  text DIFFERS on {len(diff)}/{len(got['text'])} turns: the engines decoded different tokens, so tokens per step and acceptance are not same-work figures")
  out += [f"    turn {t['i']} {t['engine']}: kind {t['kind'][0]} vs {t['kind'][1]}, tokens {t['predicted_n'][0]} vs {t['predicted_n'][1]}, "
          f"ended early {t['ended_early'][0]} vs {t['ended_early'][1]}, prompt tokens {t['prompt_tokens'][0]} vs {t['prompt_tokens'][1]}" for t in diff]
  return out + [f"RESULT: {'COMPARED, SAME TEXT' if got['text_same'] else 'COMPARED, TEXT DIFFERS (not a same-work ranking)'}"]


def cross_teacher(reference:str, ours:str, out:str | pathlib.Path) -> dict[str, Any]:
  """The port's forced-text file (BB_TEACHER: `depth index token` lines, depth = the forced request's prompt tokens) from a
  NInfer run's own reply ids (its --request-log-jsonl request_done result.generated_token_ids, src/serve/request_log.cpp:637),
  placed at our depths (the ours record's prompt_tokens of the same turn). Both NAME=PATH[@ARM] specs: one valid run each,
  the same session, turns and request mode, history recorded (forced replies must not enter the history). Refused by name
  when a turn's request_done is not found exactly once (prompt and completion counts)."""
  from boltbeam.collectors.replay import flag_value
  from boltbeam.collectors.session_ab import request_mode_of
  (_, _, _, dr), (_, _, _, do) = _record(reference), _record(ours)
  ra, ro = (runs_of(x) for x in (reference, ours))
  if len(ra) != 1 or len(ro) != 1: raise ValueError("give each spec as NAME=PATH@ARM naming one valid run")
  ra, ro = ra[0][2], ro[0][2]
  for d in (dr, do):
    if d["inputs"].get("history") != "recorded": raise ValueError("forced text needs --history recorded on both runs")
  if request_mode_of(dr) != request_mode_of(do) or any(dr["inputs"].get(k) != do["inputs"].get(k) for k in ("turns", "lengths")) or \
     (dr["inputs"].get("session") or {}).get("sha256") != (do["inputs"].get("session") or {}).get("sha256"):
    raise ValueError("the two runs differ in session, turns, lengths or request mode")
  log = flag_value([str(x) for x in ra.get("command") or []], ("--request-log-jsonl",))
  if not log or not pathlib.Path(log).is_file(): raise ValueError("the reference run's command names no --request-log-jsonl file that exists")
  done = [e["result"] for e in map(json.loads, pathlib.Path(log).read_text().splitlines()) if e.get("event") == "request_done"]
  depth = {t["i"]: t["prompt_tokens"] for t in ro["turns"]}
  lines = []
  for t in ra["turns"]:
    hit = [r for r in done if r.get("prompt_tokens") == t["prompt_tokens"] and r.get("completion_tokens") == t["predicted_n"]]
    if len({tuple(r["generated_token_ids"]) for r in hit}) != 1 or t["i"] not in depth: raise ValueError(f"turn {t['i']}: {len(hit)} request_done rows, not one reply, match its counts in {log}")
    lines += [f"{depth[t['i']]} {j} {int(x)}\n" for j, x in enumerate(hit[0]["generated_token_ids"])]
  payload = "".join(lines).encode()
  with pathlib.Path(out).expanduser().open("xb") as fh: fh.write(payload)
  import hashlib
  return {"teacher": str(out), "turns": len(ra["turns"]), "tokens": len(lines), "sha256": hashlib.sha256(payload).hexdigest(),
          "min_depth": min(depth[t["i"]] for t in ra["turns"]),
          "use": "ours arm env BB_TEACHER=<file> BB_TEACHER_MIN_DEPTH=<min_depth> BB_TEACHER_READ|BB_TEACHER_WRITE=<logit file> BB_IDENTITY_DEPTH=0 [BB_TEACHER_WIDTH=W] "
                 "(port patch 9b1b0e6c84 'force W3 replies', not in the q4-one-1221 head)"}

