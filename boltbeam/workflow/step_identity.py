"""The decode identity (boltbeam.step_identity.v1): tok/s = tokens a step / ms a step, every figure from the engine's own
per-request counts, so a speed difference splits exactly into what the draft did and what the step cost.

    tokens       the decode's own tokens: the engine's count less the tokens its prompt pass made (decode row
                 tokens_from_prompt, kernel_registry.json; llama-server's first token is sampled from the prompt and its
                 decode timer starts after it).
    steps        the engine's own count where its timings give one (a turn's `steps`: Basalt's decode windows), else
                 time_budget.decode_steps: those tokens less the accepted drafts (one verify emits its accepted drafts + 1).
    tok/step     tokens / steps = 1 + acceptance x drafted a step (acceptance = accepted / drafted).
    ms/step      decode ms / steps. Residual: a request that stops inside a step still counts that step's accepted drafts
                 (llama-server adds them before its emit loop ends at the stop), so steps can read low by at most the
                 draft length once a request.
    split        ln(tok/s b / tok/s a) = ln(tok/step b / a) - ln(ms/step b / a), exactly; each part is also given in tok/s
                 (the difference x the part's share of the log). The tok/step part splits again (not additively in tok/s):
                 ln((tok/step - 1) b / a) = ln(acceptance b / a) + ln(drafted/step b / a).
Sources: a server log (engine row `log` decode + draft lines in data/step_axes.json, each request's decode followed by its
draft line) or a session record's turns (collectors/replay.llama_turns: tokens, accepted, drafted, decode_ms).
Engine-blind: the log lines are data rows. Every figure is measured (the engine's counters) or derived from them."""
from __future__ import annotations

import math, re, itertools
import statistics
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
from boltbeam.math.numerics import LOGIT_ROUNDTRIP, PAIR_RECONSTRUCTION, PARTITION_ATOL, YIELD_ATOL
from typing import Any

from boltbeam.collectors import time_budget as tb
from boltbeam.workflow import step_axes

SCHEMA = "boltbeam.step_identity.v1"


def clean_yield(turns, engine, depth, arm=None):
  from boltbeam.workflow.session_ab import loop_bound
  row = tb.decode_row(engine)
  if not row or depth < 0: raise ValueError("need known decode row and nonnegative depth")
  if len({t["i"] for t in turns}) != len(turns) or any(not t.get("sha256") or t.get("repeat") is None or t.get("repeat_ref") is None for t in turns):
    raise ValueError("duplicate turn or missing reply hash or repeat counters")
  deep = [t for t in turns if t["prompt_tokens"] >= depth and tb.decode_steps(t["predicted_n"],0,row)>0]
  if deep and arm and arm.get("command") and all(t.get("draft_accepted", -1) is None and t.get("draft_n", -1) is None for t in turns):
    from boltbeam.collectors.session_ab import spec_types
    from boltbeam.workflow.context_audit import _rows
    eng = tb.engine_keys(engine)[-1]
    names = {n for r in _rows("engine_knobs.json","audit_flags") if r["engine"]==eng and r.get("role")=="speculative" for n in r["names"]}
    if names and not names.intersection(x.split("=")[0] for x in arm["command"]) and not spec_types(arm["command"],eng,arm.get("switches"))[0]:
      deep = [dict(t,draft_accepted=0,draft_n=0) for t in deep]
  if any(t.get("draft_accepted") is None or t.get("draft_n") is None or not 0 <= t["draft_accepted"] <= t["draft_n"] for t in deep): raise ValueError("missing or invalid draft acceptance")
  def counts(ts):
    steps = [t["decode_steps"] if t.get("decode_steps") is not None else tb.decode_steps(t["predicted_n"],t["draft_accepted"],row) for t in ts]
    if any(n<=0 for n in steps): raise ValueError("nonpositive verify steps")
    tokens = sum(tb.decode_steps(t["predicted_n"],0,row) for t in ts)
    return dict(ids=[t["i"] for t in ts],tokens=tokens,steps=sum(steps),tok_per_step=tokens/sum(steps) if steps else None)
  return dict(all=counts(deep),clean=counts([t for t in deep if t["i"]<=1 or t["repeat"]<=loop_bound(turns,t)]))


def from_log(text:str, engine:str | list[str] | None) -> list[dict[str, Any]]:
  """Per request from a server log: decode ms and tokens, then the accepted and drafted counts of its draft line. A
  request with no draft line (no draft head) counts 0 drafted."""
  row = step_axes.engine_row(engine).get("log") or {}
  if not row.get("decode") or not row.get("draft"): raise ValueError("the engine has no decode/draft log rows (data/step_axes.json)")
  ev, dr, out, pend = re.compile(row["decode"]), re.compile(row["draft"]), [], None
  for line in text.splitlines():
    if (m := ev.search(line)) and "prompt eval" not in line:
      pend = {"i": len(out) + 1, "decode_ms": float(m["ms"]), "tokens": int(m["tokens"]), "accepted": 0, "drafted": 0}
      out.append(pend)
    elif (m := dr.search(line)) and pend:
      pend.update(accepted=int(m["accepted"]), drafted=int(m["drafted"]))
      pend = None
  return out


def identity(turns:list[dict[str, Any]], engine:str | list[str] | None) -> dict[str, Any] | None:
  """The identity over turns ({tokens, accepted, drafted, decode_ms}) under the engine's decode row; None when no turn has
  a decode step. Turns with no step or no decode time are left out and counted (excluded)."""
  row = tb.decode_row(engine)
  if row is None:
    raise ValueError(f"no decode row for engine {engine} (kernel_registry.json): the tokens its prompt pass makes are unknown")
  st = lambda t: t["steps"] if t.get("steps") is not None else tb.decode_steps(t["tokens"], t["accepted"], row)  # noqa: E731  the engine's count first
  ts = [t for t in turns if st(t) >= 1 and t["decode_ms"] > 0]
  if not ts: return None
  own = sum(t["tokens"] - row.get("tokens_from_prompt", 0) for t in ts)
  acc, dra, ms = (sum(t[k] for t in ts) for k in ("accepted", "drafted", "decode_ms"))
  steps = sum(st(t) for t in ts)
  residuals=[dict(turn=t.get("i"),tokens=d) for t in ts if (d:=tb.decode_steps(t["tokens"],t["accepted"],row)-st(t))]
  return {**({"step_residuals":residuals} if residuals else {}),"turns": len(ts), "excluded": len(turns) - len(ts), "tokens": own, "steps": steps, "tok_s": own / ms * 1e3, "tok_per_step": own / steps,
          "ms_per_step": ms / steps, "acceptance": acc / dra if dra else None, "drafted_per_step": dra / steps}


def of_turns(raw:list[dict[str, Any]], engine:str | list[str] | None) -> dict[str, Any] | None:
  """The identity of a record's raw turns (llama-server's timings, as a driver or session-ab keeps them); None without them."""
  from boltbeam.collectors import replay
  try:
    return identity(replay.llama_turns(raw), engine)
  except (ValueError, KeyError, TypeError):
    return None


def per_turn(turns:list[dict[str, Any]], engine:str | list[str] | None) -> list[dict[str, Any]]:
  return [{"i": t.get("i"), **x} for t in turns if (x := identity([t], engine))]


def split(a:dict[str, Any], b:dict[str, Any]) -> dict[str, Any]:
  """b against a (see the module): the log difference and its two parts, and each in tok/s."""
  d, tp, ms = math.log(b["tok_s"] / a["tok_s"]), math.log(b["tok_per_step"] / a["tok_per_step"]), -math.log(b["ms_per_step"] / a["ms_per_step"])
  dt = b["tok_s"] - a["tok_s"]
  sub = None
  if not (a.get("step_residuals") or b.get("step_residuals")) and a["acceptance"] and b["acceptance"] and a["tok_per_step"] > 1 and b["tok_per_step"] > 1:
    sub = {"log_tok_per_step_minus_1": math.log((b["tok_per_step"] - 1) / (a["tok_per_step"] - 1)), "log_acceptance": math.log(b["acceptance"] / a["acceptance"]),
           "log_drafted_per_step": math.log(b["drafted_per_step"] / a["drafted_per_step"])}
  return {"tok_s_delta": dt, "log_delta": d, "log_tok_per_step": tp, "log_ms_per_step": ms,
          "break_even_tok_per_step": a["tok_s"] * b["ms_per_step"] / 1000,
          "yield_margin_fraction": dt / b["tok_s"],
          "tok_s_from_tok_per_step": (dt / d if d else a["tok_s"]) * tp,
          "tok_s_from_ms_per_step": (dt / d if d else a["tok_s"]) * ms, "tok_per_step_parts": sub}


def record(runs:dict[str, list[dict[str, Any]]], engine:str | list[str] | None, turns:bool = False) -> dict[str, Any]:
  """Per named run its identity (and per turn when asked); with two runs or more, each against the first."""
  ids = {n: identity(t, engine) for n, t in runs.items()}
  base = next(iter(ids), None)
  return {"schema": SCHEMA, "runs": ids, **({"turns": {n: per_turn(t, engine) for n, t in runs.items()},
          "warm": {n: identity([r for r in t if (r.get("i") or 0)>1],engine) for n,t in runs.items()}} if turns else {}),
          "against": base, "splits": {n: split(ids[base], x) for n, x in ids.items() if n != base and x and ids[base]}}


def line(name:str, x:dict[str, Any] | None) -> str:
  if not x: return f"{name}: no decode step"
  acc = "n/a" if x["acceptance"] is None else f"{x['acceptance']:.3f}"
  warning=f" [tokens beyond steps + accepted: {x['step_residuals']}]" if x.get("step_residuals") else ""
  return (f"{name}: {x['tok_s']:.1f} tok/s = {x['tok_per_step']:.3f} tok/step / {x['ms_per_step']:.3f} ms/step; acceptance {acc}, "
          f"drafted/step {x['drafted_per_step']:.2f} ({x['turns']} turns, {x['steps']} steps" + (f"; {x['excluded']} turns with no step left out)" if x.get("excluded") else ")")) + warning


def lines(rec:dict[str, Any]) -> list[str]:
  out = [line(n, x) for n, x in rec["runs"].items()]
  for n, s in rec["splits"].items():
    p = s["tok_per_step_parts"]
    out.append(f"{n} - {rec['against']}: {s['tok_s_delta']:+.1f} tok/s = tok/step {s['tok_s_from_tok_per_step']:+.1f} + ms/step {s['tok_s_from_ms_per_step']:+.1f} "
               f"(log {s['log_delta']:+.4f} = {s['log_tok_per_step']:+.4f} {s['log_ms_per_step']:+.4f})" +
               (f"; tok/step - 1: log {p['log_tok_per_step_minus_1']:+.4f} = acceptance {p['log_acceptance']:+.4f} + drafted/step {p['log_drafted_per_step']:+.4f}" if p else ""))
  for n, ts in (rec.get("turns") or {}).items():
    out.extend("  {} turn {}: {}".format(n,t["i"],line("",t)[2:]) for t in ts)
  return out


def shadow_steps(lines, pairs=None, prompts=None):
  """Read one served sequence. Keep token IDs local to the scorer."""
  task = ranks = None
  cap = post = None
  for line in lines:
    if pairs is not None and "llama_model_loader:" in line:
      if "dflash.final_logit_softcapping " in line: cap = float(line.split()[-1])
      if "dflash.selector_softcap_after_correction " in line: post = line.split()[-1]
    if pairs is not None and "BB_PAIRS " in line:
      fields = line.split("BB_PAIRS ",1)[1].split()
      pos,slot,k = map(int,fields[:3])
      if task is None or pos < depth or k < 2 or slot != len(pairs)+1: raise ValueError("invalid pair slot")
      if post not in ("true","false") or (post=="true" and (cap is None or cap<=0)): raise ValueError("missing selector softcap facts")
      pairs.append((pos-depth,k,fields[3:],cap if post=="true" else 0.))
    if "BB_YIELD_" not in line: continue
    it = iter(line[line.index("BB_YIELD_"):].split())
    tag = next(it)
    def num(): return int(next(it))
    def ids():
      n = num()
      if n < 0: raise ValueError("negative shadow length")
      return [num() for _ in range(n)]
    try:
      if ranks is not None and tag != "BB_YIELD_STEP": raise ValueError("unpaired lattice")
      if tag == "BB_YIELD_PROMPT":
        if task is not None: yield depth, target, steps
        task, prompt, target, steps = num(), ids(), [], []
        depth=len(prompt)
        if prompts is not None: prompts.append(prompt)
      elif task is None: raise ValueError("missing shadow prompt")
      elif tag == "BB_YIELD_TARGET":
        if num() != task: raise ValueError("interleaved shadow tasks")
        target.append(num())
      elif tag == "BB_YIELD_RANKS": base, ranks = num()-depth, [ids() for _ in range(num())]
      elif tag == "BB_YIELD_OFFER":
        steps.append((num()-depth, num(), [], [], None, [], ids(), None, None, None, None, None))
      elif tag == "BB_YIELD_STEP":
        at, anchor, skipped, n = num()-depth, num(), num(), num()
        if skipped not in (0,1) or n < 0 or (skipped and n): raise ValueError("invalid neural count")
        choices = [(num(),num(),float(next(it))) for _ in range(n)]
        neural, second, confidence = map(list,zip(*choices)) if choices else ([],[],[])
        if any(not 0 <= c <= 1 for c in confidence): raise ValueError("invalid confidence")
        match, lookup, source, hybrid, served = num(), ids(), num(), num(), ids()
        if source not in (0,1) or hybrid not in (0,1): raise ValueError("invalid draft flags")
        if ranks is not None and (skipped or base!=at or not ranks or len(ranks)!=n or any(
            len(r)!=len(ranks[0]) or len(set(r))!=len(r) or r[:2]!=[a,b] for r,a,b in zip(ranks,neural,second))):
          raise ValueError("invalid ranked lattice")
        steps.append((at, anchor, neural, second, match, lookup, served, skipped, confidence, source, hybrid, ranks))
        if pairs is not None:
          if len(pairs)!=n or any(p[0]!=at for p in pairs): raise ValueError("missing pair slots or offset drift")
          steps[-1] += (pairs.copy(),)
          pairs.clear()
        ranks = None
      else: raise ValueError("unknown shadow record")
      if next(it,None) is not None: raise ValueError("trailing shadow fields")
    except (StopIteration,RuntimeError) as exc: raise ValueError(f"malformed {tag} record") from exc
  if ranks is not None: raise ValueError("unpaired lattice")
  if task is not None: yield depth, target, steps


def shadow_yield(lines, turns, long_order, fill=None, pair_turns=None, costs=None, vocab_prefix=None,capacity=None,prior=None):
  """Score only observed target positions along a correct prefix, at frozen served states."""
  if long_order < 1: raise ValueError("invalid long match threshold")
  prompts=[] if costs is not None else None
  results, requests = {}, list(shadow_steps(lines, [] if pair_turns is not None else None,prompts))
  if prompts is not None and fill is not None: prompts=prompts[1+bool(fill.get("turns")):-1]
  if fill is not None:
    if len(requests)!=len(turns)+2+bool(fill.get("turns")): raise ValueError("shadow request count")
    if requests[0][:2]!=requests[-1][:2]: raise ValueError("shadow warmup mismatch")
    requests = requests[1:-1]
    if fill.get("turns") and requests.pop(0)[0]!=fill["prompt_tokens"]: raise ValueError("shadow fill mismatch")
  for turn,(depth,target,steps) in zip(turns,requests,strict=True):
    key = turn["i"]
    if prompts is not None: prompt=prompts.pop(0)
    if (depth,len(target)) != (turn["prompt_tokens"],turn["predicted_n"]):
      raise ValueError(f"turn {key}: prompt or target length differs ({depth}, {len(target)})")
    rows, at = [], 0
    for offset,anchor,neural,second,match,lookup,served,skip,confidence,source,hybrid,ranks,*pairs in steps:
      if offset != at or at >= len(target) or target[at] != anchor:
        raise ValueError(f"turn {key}: shadow anchor {offset} expected {at}")
      # Reserve the verifier's own token, as get_n_draft_max does before policy selection.
      available = turn["reply_wanted"] - at - 2
      if available < len(served): raise ValueError(f"turn {key}: draft exceeds request budget")
      truth = target[at+1:at+1+min(available,max(len(neural),len(lookup),len(served)))]
      def score(chain):
        return next((i for i,(a,b) in enumerate(zip(chain,truth)) if a!=b),min(len(chain),len(truth)))
      ns, accepted, width = score(neural),score(served),len(served)
      row = dict(width=width+1, accepted=accepted, observed=len(truth), offset=at)
      if pair_turns is not None and key in pair_turns and skip==0:
        if not pairs or ranks is None: raise ValueError("pair capture absent")
        row["_lattice"] = pair_rows(pairs[0], ranks, confidence, truth, row.setdefault("_residuals",[]))
      if ranks is not None:
        positions = [r.index(t)+1 if t in r else None for t,r in zip(truth,ranks)]
        row.update(selector_k=len(ranks[0]),ranks=positions,oracle=positions.index(None) if None in positions else len(positions))
      if skip is not None:
        row.update(match=match,lookup=len(lookup),lookup_hits=score(lookup),skipped=skip,suffix_override=source,hybrid=hybrid)
      if skip==0:
        union = lookup if lookup and match>=long_order else neural
        row.update(neural=len(neural),neural_hits=ns,union=len(union),union_hits=score(union),confidence=confidence)
        row["served_confidence"] = confidence[:width] if neural[:width]==served else []
        row.update(appendable=neural[:width]==served,runner_positions=[j for j,x in enumerate(second[:len(truth)]) if x>=0])
        row["second"] = [int(token==truth[j]) if token>=0 else None for j,token in enumerate(second[:min(ns+1,len(truth))])]
        if neural[:width]==served and accepted==width:
          row["extra"] = [int(neural[j]==truth[j]) for j in range(width,min(ns+1,len(truth),len(neural)))]
      rows.append(row)
      at += accepted+1
    # get_n_draft_max reserves the last token. Keep a non-proposal separate from a failed proposal.
    if at==len(target)-2:
      rows.append(dict(width=1,accepted=0,skipped=1,terminal_without_proposal=True))
      at += 1
    if sum(r["accepted"] for r in rows)!=turn["draft_accepted"] or sum(r["width"]-1 for r in rows)!=turn["draft_n"] or at!=len(target)-1:
      raise ValueError(f"turn {key}: shadow totals differ ({at} transitions, {len(rows)} steps)")
    if costs is not None and key in pair_turns: costs[key]=draft_options(prompt,target,steps,rows,vocab_prefix,capacity,prior,key)
    results[key] = rows
  return results


def shadow_counts(rows):
  """A branch is paid for even if an earlier token misses. Also expose prefix-conditional odds."""
  groups = {}
  def add(kind, pos, hit, reached):
    g = groups.setdefault((kind,r["width"],pos), Counter(kind=kind,width=r["width"],position=pos))
    g.update(paid=1,reached=reached,hits=hit)
  for r in rows:
    if r.get("skipped")!=0: continue
    for j in r["runner_positions"]:
      add("runner",j+1,j<len(r["second"]) and r["second"][j]==1,j<len(r["second"]))
    if r["appendable"]:
      for j in range(r["width"]-1,min(r["neural"],r["observed"])):
        add("extend",j+1,r["neural_hits"]>j,r["neural_hits"]>=j)
  return list(map(dict, groups.values()))


def pair_rows(records, ranks, confidence, truth, residuals=None, *, audit_odds=None):
  """Reproduce served rankings and full-vocabulary confidence before any counterfactual."""
  import numpy as np
  rows, pred = [], 0
  for (_,k,fields,cap),ranked,chance in zip(records,ranks,confidence,strict=True):
    values = np.asarray(fields,dtype=float)
    if values.size!=2*k*(k+2) or not np.isfinite(values).all(): raise ValueError("bad lattice size or score")
    ids,s,u,p,unary,raw = np.split(values,[k,k+k*k,2*k+k*k,3*k+k*k,4*k+k*k])
    if (ids!=ids.astype(int)).any() or (p<0).any() or p.max()<=0 or p.sum()>1.001: raise ValueError("bad lattice probabilities")
    scores = s.reshape(k,k)
    combined = raw.astype(np.float32).reshape(k,k)+unary.astype(np.float32)
    if cap: combined = np.float32(cap)*np.tanh(combined*np.float32(1.0/cap))
    near = np.allclose(scores,combined,**PAIR_RECONSTRUCTION)
    if residuals is not None:
      residuals.append((float(np.max(abs(scores-combined))),int(not near),int(np.sum(scores.argmax(axis=1)!=combined.argmax(axis=1)))))
    elif not near:
      a,b=np.unravel_index(np.abs(scores-combined).argmax(),scores.shape)
      raise ValueError(f"pair + unary mismatch at {a},{b} score {scores[a,b]} vs {combined[a,b]}, unary {unary[b]}, pair {raw[a*k+b]}")
    if list(ids[np.argsort(-scores[pred],kind="stable")])!=ranked: raise ValueError("greedy path differs")
    j = int(p.argmax())
    top = scores.max(axis=1,keepdims=True)
    mass = np.exp(scores-top)
    tail = max(0,1-p.sum())*np.exp(u[j]-math.log(p[j])-top)
    odds = mass/(mass.sum(axis=1,keepdims=True)+tail)
    pred_next = int(scores[pred].argmax())
    if audit_odds is not None: audit_odds.append(float(abs(odds[pred,pred_next]-chance)))
    elif abs(odds[pred,pred_next]-chance)>1e-5: raise ValueError("served chance differs")
    pred = pred_next
    rows.append((ids.astype(int),scores,odds,combined.astype(float),raw.reshape(k,k)+unary))
  return rows, truth[:len(rows)]


def best_path(matrices, payoff=False):
  """Exact max-sum Viterbi or max expected accepted prefix by backward induction."""
  import numpy as np
  choices, future = [], 0
  for matrix in reversed(matrices):
    value = matrix*(1+future) if payoff else matrix+future
    choices.append(value.argmax(axis=1))
    future = value.max(axis=1)
  path, prev = [], 0
  for decision in reversed(choices):
    prev = int(decision[prev])
    path.append(prev)
  return path


def pair_comparison(runs, prices):
  """Leave whole turns out. Change selection alone, preserving served launch widths."""
  import numpy as np
  grouped, turns = {}, {}
  for item in prices: grouped.setdefault(item["turn"],[]).append(item)
  for run in runs.values():
    for turn, rows in run["shadow"].items():
      if turn not in grouped: continue
      if turn in turns: raise ValueError(f"duplicate pair turn {turn}")
      turns[turn] = rows
  if turns.keys()!=grouped.keys() or len(turns)<2: raise ValueError("missing turn or no calibration fold")
  modes={"eligible" in p for p in prices}
  if len(modes)!=1: raise ValueError("mixed fixed and variable price rows")
  variable=modes.pop()
  eligible=False
  def bucket(p): return np.minimum((p*20).astype(int),19)
  stats = {}
  for turn,rows in turns.items():
    counts = stats[turn] = np.zeros((3,20))
    for row,price in zip(rows,grouped[turn],strict=True):
      if row.get("offset")!=price.get("offset") or (row.get("offset") is None and not row.get("terminal_without_proposal")) or any(row[k]!=price[k] for k in ("accepted","width")):
        raise ValueError(f"turn {turn} at {row.get('offset')} differs from reference")
      if "_lattice" not in row: continue
      slots,truth = row["_lattice"]
      width=row["width"]
      if not row["suffix_override"] and not row["hybrid"] and width>1:
        eligible=True
        k=width-1
        if min(len(slots),len(truth))<k or row["neural_hits"]<row["accepted"]:
          raise ValueError(f"turn {turn} incomplete neural proposal")
        if price["prices"].get(str(width)) is None: raise ValueError(f"turn {turn} unpriced neural width {width}")
        if min(k,row["neural_hits"])!=row["accepted"]: raise ValueError("greedy differs from pure neural offer")
      if variable: continue
      prev = 0
      for (ids,_,odds,_,_),token in zip(slots,truth):
        # Only the true predecessor is an observed conditional example.
        prob,hit = odds[prev],ids==token
        for arr,weight in zip(counts,(None,prob,hit)):
          arr += np.bincount(bucket(prob),weights=weight,minlength=20)
        if not hit.any(): break
        prev = int(hit.argmax())
  if not eligible: raise ValueError("no neural proposals")
  if variable: return stopped_paths(turns,grouped)
  table = {}
  for turn,rows in turns.items():
    n,total,hits = sum(c for t,c in stats.items() if t!=turn)
    for row,price in zip(rows,grouped[turn],strict=True):
      band = price["band"]
      rec = table.setdefault(band,dict(steps=0,priced=0,ms=0.,width_ms=0.,eligible=0,turns=[],accepted=dict.fromkeys(("served","greedy","viterbi","payoff","reconstructed","raw"),0)))
      if turn not in rec["turns"]: rec["turns"].append(turn)
      rec["steps"] += 1
      for error,failed,changes in row.get("_residuals",[]):
        rec["slots_checked"]=rec.get("slots_checked",0)+1
        rec["raw_reconstruction_failures"]=rec.get("raw_reconstruction_failures",0)+failed
        rec["raw_argmax_differences"]=rec.get("raw_argmax_differences",0)+changes
        rec["raw_max_error"]=max(error,rec.get("raw_max_error",0.))
      rec["ms"] += price["ms"]
      width = row["width"]
      cost = price["prices"].get(str(width))
      if cost is not None:
        rec["width_ms"] += cost
        rec["priced"] += 1
      results = dict.fromkeys(rec["accepted"],row["accepted"])
      lattice = row.get("_lattice")
      if lattice and not row["suffix_override"] and not row["hybrid"] and width>1:
        slots,truth = lattice
        k = width-1
        rec["eligible"] += 1
        scores,cal = [],[]
        for _,s,p,_,_ in slots[:k]:
          b = bucket(p)
          # Shrink bucket residuals toward zero. Preserve within-bin differences.
          cal.append(np.clip(p+(hits[b]-total[b])/(n[b]+20),0,1))
          scores.append(s)
        results["greedy"] = min(k,row["neural_hits"])
        best = best_path(scores)
        rebuilt = best_path([x[3] for x in slots[:k]])
        raw = best_path([x[4] for x in slots[:k]])
        rec["reconstructed_path_changes"] = rec.get("reconstructed_path_changes",0)+int(best!=rebuilt)
        for name,chain in (("viterbi",best),("payoff",best_path(cal,True)),("reconstructed",rebuilt),("raw",raw)):
          results[name] = next((i for i,j in enumerate(chain) if slots[i][0][j]!=truth[i]),k)
      for name,value in results.items(): rec["accepted"][name] += value
  for rec in table.values():
    steps = rec["steps"]
    rec["policies"] = {name:dict(accepted_step=count/steps,normalized_tok_s=1000*(steps+count)/rec["ms"],
      width_tok_s=1000*(steps+count)/rec["width_ms"] if rec["priced"]==steps else None) for name,count in rec["accepted"].items()}
  return table

def stopped_paths(turns,grouped):
  """Hold out a whole turn. Price only the width delta against the recorded baseline."""
  import numpy as np
  boundaries=[.3,.5,.7,.8,.9,.95,.98,.995]
  def bucket(p): return np.searchsorted(boundaries,p,side="right")
  training={}
  for t,rows in turns.items():
    counts=Counter()
    for row,x in zip(rows,grouped[t],strict=True):
      if not x["eligible"]: continue
      if row["neural_hits"]!=x["neural_hits"]: raise ValueError("neural reference mismatch")
      for j,p in enumerate(x["confidence"][:x["slots"]]):
        if j>x["neural_hits"]: break
        counts[j,int(bucket(p)),int(j<x["neural_hits"])]+=1
    training[t]=counts
  table={}
  for t,rows in turns.items():
    fit=sum((v for u,v in training.items() if u!=t),Counter())
    for row,x in zip(rows,grouped[t],strict=True):
      band=x["band"]
      r=table.setdefault(band,dict(folds={},steps=0,eligible=0,scored=0,unpriced=0,over7=0,terminal=0,policies={}))
      r["folds"][t]={"train_turns":sorted(set(turns)-{t}),"train_slots":sum(fit.values()),"test_steps":len(rows)}
      r["steps"]+=1
      prices=x["prices"]
      k=x["width"]-1
      old=prices.get(str(k+1))
      def add(name,offer,hits):
        a=r["policies"].setdefault(name,dict(accepted=0,offered=0,ms=0.,width_ms=0.,widths=Counter()))
        if old is None and offer!=k: raise ValueError("cannot price a change on missing baseline")
        price=prices[str(offer+1)] if old is not None else None
        a["accepted"]+=int(hits)
        a["offered"]+=offer
        a["ms"]+=x["ms"]+(price-old if old is not None else 0)
        a["width_ms"]+=price or 0
        a["widths"][offer+1]+=1
      add("served",k,x["accepted"])
      r["eligible"]+=int(x["eligible"])
      r["unpriced"]+=int(old is None)
      if not x["eligible"] or old is None:
        for name in ("greedy","viterbi","payoff","oracle_served","oracle_7","oracle_stop"):
          add(name,k,x["accepted"])
        continue
      r["scored"]+=1
      slots,truth=row["_lattice"]
      n=x["slots"]
      if not 1<=n<=7 or min(len(slots),len(truth))<n: raise ValueError("incomplete lattice")
      r["over7"]+=int(k>7)
      r["terminal"]+=int(n<7)
      cal=[]
      greedy=[]
      prev=0
      for j,(ids,score,p,_,_) in enumerate(slots[:n]):
        pick=int(score[prev].argmax())
        greedy.append(pick)
        p=p.copy()
        p[prev,pick]=x["confidence"][j]
        b=bucket(p)
        h=np.array([fit[j,i,1] for i in range(len(boundaries)+1)])
        m=h+np.array([fit[j,i,0] for i in range(len(boundaries)+1)])
        cal.append((h[b]+10*p)/(m[b]+10))
        prev=pick
      oracle=next((j for j in range(n) if truth[j] not in slots[j][0]),n)
      if oracle!=min(n,row["oracle"]): raise ValueError("oracle rank disagreement")
      add("oracle_served",k,max(x["accepted"],min(k,oracle)))
      add("oracle_7",n,oracle)
      add("oracle_stop",oracle,oracle)
      with np.errstate(divide="ignore"):
        paths={"greedy":greedy,"viterbi":best_path([np.log(p) for p in cal]),"payoff":best_path(cal,True)}
      for name,path in paths.items():
        joint=1.
        prev=offer=0
        for j,pick in enumerate(path):
          joint*=cal[j][prev,pick]
          marginal=prices[str(j+2)]-prices[str(j+1)]
          if joint<=marginal*x["rate"]/1000: break
          prev=pick
          offer+=1
        hits=next((j for j in range(offer) if slots[j][0][path[j]]!=truth[j]),offer)
        if name=="greedy" and hits!=min(offer,x["neural_hits"]): raise ValueError("greedy prefix mismatch")
        add(name,offer,hits)
  for r in table.values():
    for a in r["policies"].values():
      a["accepted_step"]=a["accepted"]/r["steps"]
      a["tok_s"]=1000*(a["accepted"]+r["steps"])/a["ms"]
      a["width_tok_s"]=None if r["unpriced"] else 1000*(a["accepted"]+r["steps"])/a["width_ms"]
  return table



def exhaustive_lookup(prompt,target,offsets,limit=32):
  """Longest match, newest tie. History includes anchor but never the subsequent target."""
  histories=list(prompt)+list(target)
  keys={tuple(histories[len(prompt)+i-2:len(prompt)+i+1]):[] for i in offsets}
  for j in range(2,len(histories)):
    k=tuple(histories[j-2:j+1])
    if k in keys: keys[k].append(j)
  for i in offsets:
    cur=len(prompt)+i
    best=end=-1
    for p in reversed(keys[tuple(histories[cur-2:cur+1])]):
      if p>=cur: continue
      n=3
      while n<limit and p>=n and histories[p-n]==histories[cur-n]: n+=1
      if n>best: best,end=n,p
      if best==limit: break
    yield (max(best,0),histories[end+1] if end>=0 else None,end<len(prompt)-1)


def draft_options(prompt,target,steps,rows,vocab_prefix=None,capacity=None,prior=None,turn=None):
  if vocab_prefix is not None and vocab_prefix <= 0: raise ValueError("nonpositive vocabulary prefix")
  source=prompt[:vocab_prefix]
  order=[t for t,_ in Counter(source).most_common()]
  vocab={n:set(order[:n]) for n in (2048,8192,32768)}
  lookup=Counter()
  groups={str(n):Counter(unique=len(v)) for n,v in vocab.items()}
  if capacity is not None:
    if capacity<=0 or len(order)>capacity: raise ValueError("prompt vocabulary exceeds refresh capacity")
    vocab["refresh"]=set(order)
    initial=set(order)
    static_key=next((n for n,v in vocab.items() if n!="refresh" and v==initial),None)
    if static_key is None:
      static_key="initial"
      vocab[static_key]=initial
      groups[static_key]=Counter(unique=len(initial))
      vocab["refresh"]=vocab.pop("refresh")
    changes=[]
    refresh=groups["refresh"]=Counter(unique=len(order),capacity=capacity,updates=0,skipped_new=0)
    seen,cursor=set(order),0
  if prior is not None:
    if capacity is None or turn is None or turn<=prior.get("last",0): raise ValueError("need increasing prior turns and capacity")
    freq=prior.setdefault("counts",Counter())
    required=initial.union(prior.get("reserve",()))
    if len(required)>capacity: raise ValueError(f"turn {turn}: {len(initial)} prompt + {len(required)-len(initial)} reserved exceeds {capacity} rows")
    spare=[t for t,_ in freq.most_common() if t not in required][:capacity-len(required)]
    vocab["prior"]=required.union(spare)
    groups["prior"]=Counter(unique=len(vocab["prior"]),added=len(spare),previous=prior.get("trained",0))
    if "reserve" in prior: groups["prior"].update(reserved=len(prior["reserve"]),reserved_extra=len(required)-len(initial))
  candidates=[(s,r) for s,r in zip(steps,rows) if s[4] is not None and s[0]+1<len(target)]
  for (s,row),(match,pred,old) in zip(candidates,exhaustive_lookup(prompt,target,[s[0] for s,_ in candidates]),strict=True):
    true=target[s[0]+1]
    lookup["steps"]+=1
    if pred is not None:
      lookup.update(full=1,full_hits=int(pred==true),prompt=int(old),prompt_hits=int(old and pred==true))
    if s[5]:
      lookup.update(offers=1,hits=int(s[5][0]==true),changed=int(s[5][0]!=pred))
      for name,test in [("long",s[4]>=8),("short",s[4]<8)]:
        if test: lookup.update({name:1,name+"_hits":int(s[5][0]==true)})
    if "_lattice" not in row: continue
    lattice,truth=row["_lattice"]
    if capacity is not None:
      # Consume only emitted history, including the anchor, never the proposed suffix.
      end=s[0]+1
      if end<cursor: raise ValueError("refresh offsets out of order")
      added=0
      for token in target[cursor:end]:
        if token in seen: continue
        seen.add(token)
        if len(vocab["refresh"])==capacity: refresh["skipped_new"]+=1
        else:
          vocab["refresh"].add(token)
          added+=1
      cursor=end
      refresh.update(unique=added,updates=int(added>0))
    static_hits=None
    for n,allowed in vocab.items():
      stats=groups[str(n)]
      stats.update(steps=1,baseline=row["neural_hits"])
      if row["appendable"]:
        stats.update(_shortlist_bounds(lattice,truth,allowed,row["width"]-1))
        stats.update(_shortlist_mass(lattice[:min(len(truth),row["width"]-1)],allowed))
      prev=hits=0
      for (ids,scores,*_),token in zip(lattice,truth):
        eligible=[j for j,t in enumerate(ids) if int(t) in allowed]
        if not eligible:
          stats["abstain"]+=1
          break
        prev=max(eligible,key=lambda j:scores[prev,j])
        if int(ids[prev])!=token: break
        hits+=1
      stats["hits"]+=hits
      if row["appendable"]:
        width=row["width"]-1
        if row["accepted"]!=min(row["neural_hits"],width): raise ValueError("served prefix mismatch")
        stats.update(repriced_steps=1,original_prefix_hits=row["accepted"],new_prefix_hits=min(hits,width))
        if capacity is not None:
          if n==static_key: static_hits=min(hits,width)
          if n=="refresh" and static_hits is not None and static_hits!=min(hits,width):
            changes.append(dict(offset=s[0],offered=width,served=row["accepted"],initial=static_hits,refreshed=min(hits,width)))
  for group in groups.values():
    group.update(total_steps=len(rows),served_accepted=sum(r["accepted"] for r in rows),
                 offered=sum(r["width"]-1 for r in rows))
    group["proxy_accepted"]=group["served_accepted"]+group["new_prefix_hits"]-group["original_prefix_hits"]
  if capacity is not None: refresh["changes"]=changes
  if prior is not None and turn<=prior.get("through",turn):
    for row in rows:
      if "_lattice" in row:
        for slot in row["_lattice"][0]: freq.update(map(int,slot[0]))
    prior["trained"]=turn
  if prior is not None: prior["last"]=turn
  return dict(prompt=len(prompt),unique=len(order),vocabulary=groups,lookup=lookup,
              source_tokens=len(source),source_sha256=sha256(str(source).encode()).hexdigest())


def _shortlist_mass(slots,allowed):
  """Bound removed probability on the original path. No assumption about replacement scores."""
  result=Counter()
  prev=0
  for ids,scores,odds,*_ in slots:
    p=odds[prev]
    if len(set(ids))!=len(ids) or len(ids)!=len(p) or any(not 0<=x<=1 for x in p) or sum(p)>1.000001:
      raise ValueError("invalid shortlist probabilities")
    pick=int(scores[prev].argmax())
    missing=[j for j,tok in enumerate(ids) if tok not in allowed]
    result.update(slots_seen=1,removed_choices=len(missing),choices=len(ids),
                  missing_winner=int(pick in missing),incomplete=int(bool(missing)),
                  excluded_mass=sum(float(p[j]) for j in missing),tail_mass=max(0.,1.-float(sum(p))))
    prev=pick
  return result


def _shortlist_bounds(lattice,truth,allowed,width):
  """Conditional on fixed offers, identical retained logits and stable ties. Never impute promoted scores."""
  n=min(width,len(truth))
  if width<0 or n>len(lattice): raise ValueError("missing offered lattice rows")
  certain=prev=0
  first=None
  ceiling=n
  for i,((ids,scores,*_),token) in enumerate(zip(lattice[:n],truth)):
    if token not in allowed:
      ceiling=min(ceiling,i)
    if first is not None: continue
    if any(t not in allowed for t in ids):
      if certain==i and token in ids:
        # A higher retained score cannot be displaced in favor of a lower retained one.
        target_score=scores[prev,list(ids).index(token)]
        if any(t in allowed and scores[prev,j]>target_score for j,t in enumerate(ids)):
          ceiling=min(ceiling,i)
      first=i
      continue
    if certain!=i: continue
    prev=int(scores[prev].argmax())
    if ids[prev]!=token:
      ceiling=min(ceiling,i)
    else: certain+=1
  return dict(complete_offers=int(first is None),empty_offers=int(n==0),
              full_lattice=int(all(all(t in allowed for t in slot[0]) for slot in lattice)),
              first_slot_missing=int(first==0),certain_hits=certain,possible_hits=ceiling,
              uncertain_offers=int(ceiling>certain))


def check_prior_order(prior,inputs):
  digest=inputs["session"]["sha256"]
  first,last=inputs["turns"]
  if not digest or prior.setdefault("archive",digest)!=digest or not prior.get("end",0)<first<=last:
    raise ValueError("prior rows require one recording in chronological, non-overlapping ranges")
  prior["end"]=last


def _identity_rows(log, wanted=None, require_hash=False):
  pending=None
  out,eog={},set()
  with Path(log).open(errors="replace") as lines:
    for line in lines:
      if "print_info: EOG token" in line and "=" in line: eog.add(int(line.split("=",1)[1].split()[0]))
      if require_hash and line.startswith("BB_TARGET_HASH "):
        _,offset,digest=line.split()
        if pending or len(digest)!=16 or any(c not in "0123456789abcdef" for c in digest): raise ValueError("invalid target hash")
        pending=(int(offset),digest)
        continue
      if not line.startswith("BB_IDENTITY "): continue
      _,depth,idx,w,row,lo,hi,tok,first,score,second,s2,margin=line.split()
      depth,idx,w,row,tok=map(int,(depth,idx,w,row,tok))
      if require_hash:
        if not pending or pending[0]!=idx: raise ValueError("missing or misaligned target hash")
        digest=pending[1]
        pending=None
      if wanted is not None and depth not in wanted: continue
      group=out.setdefault(depth,[])
      if idx!=len(group) or not 0<=row<w: raise ValueError(f"invalid row at depth {depth}, offset {idx}")
      step=(group[-1]["step"] if group else -1)+int(row==0)
      group.append(dict(step=step,index=idx,width=w,row=row,pick=tok,winner=int(first),margin=float(margin),
                        top_score=float(score),second=int(second),second_score=float(s2)))
      if require_hash: group[-1]["digest"]=digest
  if pending: raise ValueError("orphan target hash")
  if wanted is None and len(out)!=1: raise ValueError("vector comparison requires a single depth")
  return out,eog


def compare_vectors(logs, dirs):
  """Only the first differently grouped input has the same preceding width schedule."""
  import numpy as np
  if len(logs)!=2 or len(dirs)!=2: raise ValueError("two aligned logs and vector roots required")
  ((da,a),), ((db,b),) = (_identity_rows(log)[0].items() for log in logs)
  shared=True
  rows=[]
  for k in range(min(len(a),len(b))):
    paths=[Path(d)/f"{k}.f32" for d in dirs]
    if not any(p.exists() for p in paths): break
    x,y=[np.fromfile(p,dtype="<f4") for p in paths]
    if x.shape!=y.shape or x.size<2 or da!=db: raise ValueError("different vocabulary or depth")
    for logits,rec in ((x,a[k]),(y,b[k])):
      if not np.isfinite(logits).all() or logits.argmax()!=rec["winner"] or np.float32(rec["top_score"])!=logits[rec["winner"]]:
        raise ValueError(f"offset {k}: vector and logged winner disagree")
    delta=np.abs(x.astype(float)-y)
    j=int(delta.argmax())
    same=bool(np.array_equal(x.view("u4"),y.view("u4")))
    widths=[a[k]["width"],b[k]["width"]]
    rows.append(dict(index=k,position=da+k-1,widths=widths,rows=[a[k]["row"],b[k]["row"]],
                     matched_schedule_before=shared,identical=same,token=j,max_delta=float(delta[j]),
                     logits=[float(x[j]),float(y[j])],vocab=int(x.size),flip=a[k]["pick"]!=b[k]["pick"]))
    if rows[-1]["flip"]: break
    shared=shared and same and widths[0]==widths[1] and a[k]["row"]==b[k]["row"]
  if not rows: raise ValueError("no paired vectors")
  return dict(rows=rows,largest=max(rows,key=lambda r:r["max_delta"]),
              first_width_change=next((r for r in rows if r["widths"][0]!=r["widths"][1]),None))


def check_policy_pair(base, pair):
  """Only the observed engine and policy may change across these count-only requests."""
  if not base.get("count_only") or not pair.get("count_only"): raise ValueError("count-only evidence required")
  if not base.get("session",{}).get("sha256") or base["session"]["sha256"]!=pair["session"]["sha256"]:
    raise ValueError("different request archive")
  for k in ("turns","history","gaps","lengths","engine","server_env","wrap"):
    if base[k]!=pair[k]: raise ValueError(f"replay setting changed: {k}")
  if base["server_argv"][1:]!=pair["server_argv"][1:]: raise ValueError("server arguments changed")
  signed,=base["arms"]
  off,on=pair["arms"]
  if signed["flags"]!=off["flags"] or off["flags"]!=on["flags"]: raise ValueError("arm flags changed")
  if off["binary"]!=on["binary"]: raise ValueError("different diagnostic programs")
  env=dict(on["env"])
  policy,depth="LLAMA_DRAFT_ONE_SLOT","LLAMA_DRAFT_DEPTH_POLICY"
  if any(key in settings for key in (policy,depth) for settings in (signed["env"],off["env"],base["server_env"])):
    raise ValueError("policy present on reference")
  if "LLAMA_DRAFT_SHORTLIST_RESERVED" in env:
    if not all(env.pop("LLAMA_DRAFT_SHORTLIST_"+k,None) for k in ("RESERVED","PRIOR")) or env!=off["env"]: raise ValueError("not a shortlist-only comparison")
  elif depth in env:
    if env.pop(depth)!="1" or env!=off["env"]: raise ValueError("not a depth-only comparison")
  elif not env.pop(policy,None) or env!=off["env"]: raise ValueError("not a one-slot comparison")
  for key in signed["env"].keys() | env.keys():
    if key not in ("LD_LIBRARY_PATH","GGML_CUDA_EXT_KERNELS","BB_IDENTITY_DEPTH","BB_RESPONSE_STOP") and signed["env"].get(key)!=env.get(key):
      raise ValueError(f"baseline setting changed: {key}")


def _shared_logit_shifts(x,y):
  """Only tokens actually observed on both sides. Never impute missing logits."""
  def scores(t): return {t["winner"]:t["top_score"],t["second"]:t["second_score"]}
  a,b=scores(x),scores(y)
  return [dict(token=k,off=a[k],on=b[k],abs_shift=abs(a[k]-b[k])) for k in sorted(a.keys() & b.keys())]


def _prefix_evidence(left,right):
  """Only compare scores through the first different sampled token."""
  width=score=flip=None
  keys=("winner","second","top_score","second_score")
  for x,y in zip(left,right):
    i=x["index"]
    if width is None and (x["width"],x["row"])!=(y["width"],y["row"]): width=i
    if score is None and any(x[k]!=y[k] for k in keys): score=i
    if x["pick"]!=y["pick"]:
      flip=i
      break
  return dict(first_width=width,first_score=score,first_flip=flip,
              score_before_width=score is not None and (width is None or score<width),
              entry_shifts=_shared_logit_shifts(left[0],right[0]) if left and right else [])



def _post_eos_rows(rows, turn, eog):
  """Account only for a contiguous suffix in the same sampled batch as a verified EOS."""
  n=turn["predicted_n"]
  status=turn.get("reply_status") or {}
  if not (0<n<len(rows) and status.get("stop_type")=="eos" and
          status.get("wire_status")=="completed" and status.get("requires_stop_evidence") is False): return 0
  end=rows[n-1]
  if end["pick"] not in eog or any(r["pick"] in eog for r in rows[:n-1]): return 0
  for i,r in enumerate(rows[n:],1):
    if (r["step"]!=end["step"] or r["width"]!=end["width"] or
        r["row"]!=end["row"]+i or not 0<=r["row"]<r["width"]): return 0
  return len(rows)-n


def _prefix_lengths(prefix,seq):
  # Z lengths against every suffix. None separates the two integer sequences.
  s=list(prefix)+[None]+list(seq)
  z=[0]*len(s)
  l=r=0
  for i in range(1,len(s)):
    k=min(r-i,z[i-l]) if i<r else 0
    while i+k<len(s) and s[k]==s[i+k]: k+=1
    z[i]=k
    if i+k>r: l,r=i,i+k
  return z[len(prefix)+1:]+[0]

def _token_repeat(ids,visit=None):
  """Largest consecutive repeated token span by extra tokens. Evidence only, never a semantic loop verdict."""
  def best(s,offset=0):
    n=len(s)
    if n<2: return (0,0,0)
    m=n//2
    # Any repeat crossing the cut covers it in one of two copies.
    # Match on both sides of the cut, once for every possible period.
    left=_prefix_lengths(s[:m][::-1],s[::-1])
    right=_prefix_lengths(s[m:],s)
    out=(0,0,0)
    for b in range(n+1):
      p=abs(b-m)
      extra=left[n-b]+right[b]
      if p and extra>=p:
        if visit: visit(offset+min(b,m)-left[n-b],p,1+extra//p)
        out=max(out,(extra,-p,left[n-b]-min(b,m)))
    if not visit and out[0]>=n-m: return out
    x,y,i=best(s[m:],offset+m)
    return max(out,best(s[:m],offset),(x,y,i-m))
  extra,p,i=best(ids)
  if extra:
    return dict(start=-i,period=-p,span=extra-p,extra=extra,whole=1+extra//(-p))


def stopping_gate(signed,run,tools=False):
  from boltbeam.workflow.session_ab import loop_bound
  def read(path): return json.loads(Path(path).read_bytes())
  reference=read(signed)
  base,=reference["arms"]
  data=read(run)
  check_policy_pair(reference["inputs"],data["inputs"])
  if tools:
    from boltbeam.workflow.vocab_subset import adapter
    argv=reference["inputs"]["server_argv"]
    models=[v for k,v in zip(argv,argv[1:]) if k in ("-m","--model")]
    if not models: raise ValueError("missing tool reference model")
    compare=adapter(reference["inputs"]["engine"]).tool_comparator(models[-1],tools=="visible")
  if not base["valid"] or not data["inputs"]["count_only"]: raise ValueError("invalid baseline or non-count arm")
  ref=base["turns"]
  a,b=data["arms"]
  if not (a["valid"] and b["valid"] and a["name"]=="A" and b["name"]=="B"): raise ValueError("invalid arms")
  if len(ref)!=len(a["turns"]) or len(ref)!=len(b["turns"]): raise ValueError("missing turns")
  wanted={t["prompt_tokens"] for t in ref}
  if len(wanted)!=len(ref): raise ValueError("ambiguous prompt sizes")
  (ra,ea),(rb,eb)=(_identity_rows(Path(run).parent/"logs"/f"1-{arm}-1.log",wanted) for arm in "AB")
  results=[]
  for t,u,v in zip(ref,a["turns"],b["turns"]):
    boundary=[]
    for key in ("i","prompt_tokens","prompt_n","cache_n","reply_wanted"):
      if t[key]!=u[key] or (t[key]!=v[key] and key not in ("prompt_n","cache_n")):
        raise ValueError(f"boundary mismatch turn {t['i']} {key}")
      if t[key]!=v[key]: boundary.append(f"boundary mismatch {key}: {t[key]} vs {v[key]}")
    if any(u[key]!=t[key] for key in ("sha256","predicted_n","draft_n","draft_accepted")):
      raise ValueError(f"OFF did not reproduce signed turn {t['i']}")
    changed=u["sha256"]!=v["sha256"]
    res=dict(turn=t["i"],depth=t["prompt_tokens"],changed=changed,
             drafts=[u["draft_n"],v["draft_n"]],accepted=[u["draft_accepted"],v["draft_accepted"]])
    results.append(res)
    res["draft_counts_changed"]=u["draft_n"]!=v["draft_n"] or u["draft_accepted"]!=v["draft_accepted"]
    if boundary: res["refusals"]=boundary
    if v.get("reply_status"): res["stream"]=v["reply_status"]
    left,right=ra.get(t["prompt_tokens"],[]),rb.get(t["prompt_tokens"],[])
    err=list(boundary)
    res["sampled_minus_reported"]=[len(left)-u["predicted_n"],len(right)-v["predicted_n"]]
    tails=[_post_eos_rows(left,u,ea),_post_eos_rows(right,v,eb)]
    res["post_eos_rows"]=tails
    if tails!=res["sampled_minus_reported"]: err.append("emission count differs from sampled trace")
    else:
      res["prefix"]=_prefix_evidence(left[:u["predicted_n"]],right[:v["predicted_n"]])
      x,y=([r["pick"] for r in arm[:t0["predicted_n"]]] for arm,t0 in ((left,u),(right,v)))
      res["token_repeat"]=[_token_repeat(x),_token_repeat(y)]
      if changed: res["repeat_witness"]=[_repeat_witness(x,y),_repeat_witness(y,x)]
      if changed and tools:
        counts=[t0["reply_status"]["tool_count"] for t0 in (u,v)]
        if any(counts) or tools=="visible": res["tool_comparison"]=compare(x,y,*counts)
    if not changed:
      if err: res["refusals"]=err
      continue
    left,right=left[:u["predicted_n"]],right[:v["predicted_n"]]
    flip=next(((x,y) for x,y in zip(left,right) if x["pick"]!=y["pick"]),None)
    if not flip: err.append("first different token missing")
    else:
      x,y=flip
      res.update(off=x,on=y)
      res["shared_logits"]=_shared_logit_shifts(x,y)
      if x["pick"]!=x["winner"] or y["pick"]!=y["winner"]: err.append("non-argmax choice")
    status=v.get("reply_status",{})
    if status.get("finish") not in ("stop","tool_calls"): err.append("natural finish not proven")
    if "requires_stop_evidence" in status and (status["requires_stop_evidence"] or status.get("stop_type")!="eos"):
      err.append("no explicit Responses EOS")
    if status.get("stop_type")=="loop" or v["repeat"] is None or v["repeat"]>loop_bound(ref,v):
      err.append("loop check failed")
    if status.get("argument_objects") is not True or not status.get("tool_count"):
      err.append("valid tool calls not demonstrated")
    elif status.get("schema_valid") is not True: err.append("tool schema not validated")
    res.update(stream=status,repeat=v["repeat"],bound=loop_bound(ref,v),refusals=err)
  return dict(status="refused" if any(row.get("refusals") for row in results) else "quality_only",requires="teacher-gate",
              changed=sum(r["changed"] for r in results),turns=results)


def _terminal_evidence(rows, turn, eog):
  """Describe verifier evidence only. A non-final sample does not reveal the proposal ID."""
  n=turn["predicted_n"]
  status=turn.get("reply_status") or {}
  if status.get("stop_type")!="eos": return None
  end=rows[n-1]
  if end["pick"] not in eog or any(z["pick"] in eog for z in rows[:n-1]):
    raise ValueError("terminal evidence disagrees with emitted rows")
  if len(rows)>n:
    if _post_eos_rows(rows,turn,eog)!=len(rows)-n: raise ValueError("unverified terminal suffix")
    kind="sampled_after_eog"
  elif end["row"]==end["width"]-1: kind="target_only_row"
  else: kind="proposal_unknown"
  return dict(kind=kind,width=end["width"],row=end["row"],suffix=len(rows)-n)


def _request_guards(log,depths):
  """Optional diagnostic for one-slot, unique-depth identity runs. Never credit startup or warmup."""
  out={}
  marker=None
  audited=False
  with log.open(errors="replace") as lines:
    for line in lines:
      if "BB_GUARD " in line:
        audited=True
        marker=re.fullmatch(r"thinking=([01]) answer=([01]) stop_token=(-?\d+)",line.split("BB_GUARD ",1)[1].strip())
      if "new prompt," not in line: continue
      m=re.search(r"id\s+(\d+) .*task\.n_tokens = (\d+)",line)
      if m and (depth:=int(m[2])) in depths:
        if depth in out or int(m[1]) or not marker: out[depth]=None
        else:
          think,answer,stop=map(int,marker.groups())
          out[depth]=dict(thinking=bool(think),answer=bool(answer and stop>=0),stop_token=stop)
      marker=None
  if audited and any(not out.get(d) for d in depths): raise ValueError("missing or ambiguous request guard evidence")
  return out if audited else {}


def compare_prefix_hashes(left,right):
  """Count-only paired diagnostic. Compare through the first emitted flip, not after EOG."""
  def read(spec):
    path,_,name=spec.split("=",1)[-1].rpartition("@")
    data=json.loads(Path(path).read_bytes())
    arm,=[a for a in data["arms"] if a["name"]==name]
    inp=data["inputs"]
    if not arm["valid"] or not inp["count_only"] or not inp["session"]["sha256"]:
      raise ValueError("valid count-only arm with session hash required")
    if not name.isalpha() or not name.isascii(): raise ValueError("invalid arm name")
    turns=arm["turns"]
    depths={t["prompt_tokens"] for t in turns}
    if not turns or len(depths)!=len(turns): raise ValueError("ambiguous or empty request set")
    logs=list((Path(path).parent/"logs").glob(f"*-{name}-*.log"))
    if len(logs)!=1: raise ValueError("need exactly one log per arm")
    rows,eog=_identity_rows(logs[0],depths,require_hash=True)
    guards=_request_guards(logs[0],depths)
    for t in turns:
      t["guard"]=guards.get(t["prompt_tokens"])
      r=rows.get(t["prompt_tokens"],[])
      n=t["predicted_n"]
      if n<=0 or len(r)-n!=_post_eos_rows(r,t,eog):
        raise ValueError(f"invalid sampled row count on {name} turn {t['i']}")
      t["terminal_evidence"]=_terminal_evidence(r,t,eog)
    return inp,turns,rows
  a,x,p=read(left)
  b,y,q=read(right)
  if any(a[k]!=b[k] for k in ("history","turns","lengths","engine")) or a["session"]["sha256"]!=b["session"]["sha256"] or len(x)!=len(y):
    raise ValueError("different replay inputs")
  out=[]
  for u,v in zip(x,y):
    if any(u[k]!=v[k] for k in ("i","prompt_tokens","reply_wanted")): raise ValueError("different requests")
    d=u["prompt_tokens"]
    l,r=p[d][:u["predicted_n"]],q[d][:v["predicted_n"]]
    row=_prefix_evidence(l,r)
    n=row["first_flip"]+1 if row["first_flip"] is not None else min(len(l),len(r))
    row.update(turn=u["i"],depth=d,cache=[u["cache_n"],v["cache_n"]],same_reply=u["sha256"]==v["sha256"],
               terminal=[u["terminal_evidence"],v["terminal_evidence"]],
               compared=n,emitted=[len(l),len(r)],sampled=[len(p[d]),len(q[d])],
               first_hash=next((i for i in range(n) if l[i]["digest"]!=r[i]["digest"]),None))
    row["request_guards"]=[u["guard"],v["guard"]]
    # every verify window as [width, rows used]: equal lists are what "same widths" means
    row["windows"]=[[[w,len(list(g))] for (_,w),g in itertools.groupby(z,key=lambda e:(e["step"],e["width"]))] for z in (l,r)]
    row["first_window_change"]=next((i for i,(e,f) in enumerate(itertools.zip_longest(*row["windows"])) if e!=f),None)
    flip=row["first_flip"]
    if flip is not None:
      pair=(l[flip],r[flip])
      row.update(flip_tokens=[z["pick"] for z in pair],flip_raw_top1=[z["winner"] for z in pair],
                 flip_widths=[z["width"] for z in pair],flip_steps=[z["step"] for z in pair],flip_margins=[z["margin"] for z in pair],
                 flip_argmax=all(z["pick"]==z["winner"] for z in pair))
    k=row["first_hash"]
    if k is not None:
      row.update(hash_widths=[l[k]["width"],r[k]["width"]],hash_rows=[l[k]["row"],r[k]["row"]],hash_steps=[l[k]["step"],r[k]["step"]])
    out.append(row)
  return dict(session_sha256=a["session"]["sha256"],turns=out)


def _repeat_witness(ids,other):
  """Longest repeated slice, including non-adjacent and overlapping copies. Only export lengths and offsets."""
  rank=ids
  size=1
  # Equal length-2k slices have the same pair of length-k ranks.
  while 2*size<=len(ids):
    seen={}
    pairs=[seen.setdefault(pair,len(seen)) for pair in zip(rank,rank[size:])]
    if len(seen)==len(pairs): break
    rank=pairs
    size*=2
  def match(n):
    seen={}
    for i in range(len(ids)-n+1):
      key=(rank[i],rank[i+n-size])
      if key in seen: return seen[key]
      seen[key]=i
  lo,hi=size,min(2*size-1,len(ids)-1)
  if lo>hi or match(lo) is None: return None
  while lo<hi:
    mid=(lo+hi+1)//2
    if match(mid) is not None: lo=mid
    else: hi=mid-1
  i=match(lo)
  pattern=ids[i:i+lo]
  def offsets(seq): return [k for k,n in enumerate(_prefix_lengths(pattern,seq)) if n==lo]
  return dict(tokens=lo,starts=offsets(ids),other_starts=offsets(other))


def teacher_export(signed,run,out):
  ref,pair=(json.loads(Path(p).read_bytes()) for p in (signed,run))
  check_policy_pair(ref["inputs"],pair["inputs"])
  base,off=ref["arms"][0],pair["arms"][0]
  if not base["valid"] or not off["valid"] or off["name"]!="A": raise ValueError("invalid signed or OFF arm")
  wanted={t["prompt_tokens"] for t in base["turns"]}
  if not wanted or len(wanted)!=len(base["turns"]): raise ValueError("ambiguous depths")
  rows,eog=_identity_rows(Path(run).parent/"logs/1-A-1.log",wanted)
  lines=[]
  for t,u in zip(base["turns"],off["turns"],strict=True):
    for k in ("i","sha256","prompt_tokens","prompt_n","cache_n","predicted_n","draft_n","draft_accepted","reply_wanted"):
      if t[k]!=u[k]: raise ValueError(f"OFF mismatch {t['i']} {k}")
    d,n=t["prompt_tokens"],t["predicted_n"]
    r=rows[d]
    if n<=0 or len(r)-n!=_post_eos_rows(r,u,eog): raise ValueError(f"invalid teacher length at {d}")
    lines.extend(f"{d} {j} {v['pick']}\n" for j,v in enumerate(r[:n]))
  payload="".join(lines).encode()
  with Path(out).open("xb") as f: f.write(payload)
  return dict(status="pass",signed=str(signed),off=str(run),turns=len(wanted),tokens=len(lines),sha256=sha256(payload).hexdigest())


def _step_drift(rows,values):
  result=[]
  for r,(kl,diff,shift) in zip(rows,values,strict=True):
    if r["row"]==0: result.append([r["width"],0,0.,0.,0.])
    if not result or r["row"]!=result[-1][1] or r["width"]!=result[-1][0]: raise ValueError("invalid verification step")
    st=result[-1]; st[1]+=1; st[2]+=kl; st[3]+=1-diff; st[4]=max(st[4],shift)
  for st in result: st[2]/=st[1]; st[3]/=st[1]
  return result

def _drift_stats(values):
  import numpy as np
  a=np.array(values,dtype=float)
  if a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all() or a.min()<0 or not np.isin(a[:,1],[0,1]).all():
    raise ValueError("invalid teacher metrics")
  out={"top1_disagreement":float(a[:,1].mean())}
  for name,v in (("kld",a[:,0]),("shift",a[:,2])):
    out[name+"_mean"]=float(v.mean())
    for p in (95,99,100): out[f"{name}_p{p}"]=float(np.percentile(v,p))
  return out


def _drift_verdict(controls,arms):
  """Empirical tolerance across forced widths on identical positions. No independent-token assumption."""
  import numpy as np
  if set(controls)!=set(range(1,17)) or not arms: raise ValueError("need all 16 controls and a policy")
  limits={}
  for key in controls[1]:
    med,upper=map(float,np.percentile([r[key] for r in controls.values()],[50,95]))
    limits[key]=dict(center=med,margin=upper-med,limit=upper)
  failures={name:[k for k,r in limits.items() if a[k]>r["limit"]] for name,a in arms.items()}
  return dict(status="refused" if any(failures.values()) else "pass",limits=limits,violations=failures)


def teacher_gate(receipt,runs,policy_run=None):
  def read(p): return json.loads(Path(p).read_bytes())
  meta=read(receipt)
  ids=Path(receipt).with_suffix(".ids")
  if sha256(ids.read_bytes()).hexdigest()!=meta["sha256"]: raise ValueError("teacher digest mismatch")
  signed,old=read(meta["signed"]),read(meta["off"])
  check_policy_pair(signed["inputs"],old["inputs"])
  anchor=read(policy_run)["inputs"] if policy_run else None
  ref=signed["arms"][0]["turns"]
  wanted={t["prompt_tokens"] for t in ref}
  historic=_identity_rows(Path(meta["off"]).parent/"logs/1-A-1.log",wanted,True)[0]
  common=None
  controls,policies,by_turn,cache={},{},{},{}
  steps={}; refused=[]
  reference=None
  for run in runs:
    data=read(run)
    inp=data["inputs"]
    base=signed["inputs"]
    extra=_teacher_prefix(base,inp)
    if not inp["count_only"] or any(
      inp[k]!=base[k] for k in ("history","lengths","engine","server_env","wrap","gaps")) or inp["server_argv"][1:]!=base["server_argv"][1:]:
      raise ValueError("changed teacher replay configuration")
    for arm in data["arms"]:
      name=arm["name"]
      if not arm["valid"]:
        refused.append([run,name]); continue
      config,=[c for c in inp["arms"] if c["name"]==name]
      e=dict(config["env"])
      if config["flags"] or config["binary"] or e.pop("BB_TEACHER")!=str(ids):
        raise ValueError("invalid teacher arm")
      width=int(e.pop("BB_TEACHER_WIDTH",0))
      if extra and (not width or int(e.pop("BB_TEACHER_MIN_DEPTH"))!=min(wanted) or len(arm["turns"])!=len(ref)+extra or any(t["prompt_tokens"]>=min(wanted) for t in arm["turns"][len(ref):])): raise ValueError("coverage overlaps teacher")
      write=e.pop("BB_TEACHER_WRITE",None)
      path=write or e.pop("BB_TEACHER_READ")
      keys=[k for k in ("LLAMA_DRAFT_ONE_SLOT","LLAMA_DRAFT_DEPTH_POLICY","LLAMA_DRAFT_SHORTLIST_RESERVED") if k in e]
      if len(keys)>1 or keys and (write or width): raise ValueError("mixed control")
      if keys:
        kind=keys[0]
        if not e.pop(kind): raise ValueError("missing policy")
        if kind.endswith("RESERVED") and not e.pop("LLAMA_DRAFT_SHORTLIST_PRIOR"): raise ValueError("missing prior")
      else: kind="OFF"
      if anchor:
        actual=dict(config["env"])
        for k in ("BB_TEACHER","BB_TEACHER_WIDTH","BB_TEACHER_READ","BB_TEACHER_WRITE","BB_TEACHER_MIN_DEPTH","BB_TEACHER_SPLIT_BYTES"): actual.pop(k,None)
        kind=_yield_teacher(anchor,base,actual,kind)
        e.pop("LLAMA_DRAFT_ONE_SLOT_YIELD",None)
      settings=(inp["server_argv"][0],e,path)
      if common is None: common=settings
      if common!=settings: raise ValueError("different teacher binary, reference or switches")
      for k in e.keys() | old["inputs"]["arms"][0]["env"].keys():
        if anchor: continue
        if k not in ("LD_LIBRARY_PATH","GGML_CUDA_EXT_KERNELS") and e.get(k)!=old["inputs"]["arms"][0]["env"].get(k):
          raise ValueError(f"changed teacher setting {k}")
      log=Path(run).parent/"logs"/f"1-{name}-1.log"
      rows,eog=_identity_rows(log,wanted,True)
      stream=[]
      for t,u in zip(ref,arm["turns"][:-extra or None],strict=True):
        d=t["prompt_tokens"]
        n=t["predicted_n"]
        if t["cache_n"]!=u["cache_n"]: cache.setdefault(name,[]).append([t["i"],t["cache_n"],u["cache_n"]])
        keys=("i","prompt_tokens","predicted_n","sha256")+(("cache_n","prompt_n","draft_n","draft_accepted") if write or (not width and kind=="OFF") else ())
        if any(t[k]!=u[k] for k in keys) or len(rows[d])-n!=_post_eos_rows(rows[d],u,eog):
          raise ValueError(f"{name}: teacher reply or boundary mismatch {t['i']}")
        for r in rows[d][:n]:
          i=r["index"]
          h=historic[d][i]
          if r["pick"]!=h["pick"] or write and r["digest"]!=h["digest"]:
            raise ValueError(f"{name}: token or OFF logit mismatch {d}:{i}")
          stream.append((d,i,r["width"],r["row"],r["pick"],r["winner"]))
      if write:
        if reference or width: raise ValueError("duplicate or forced reference")
        reference=stream
        continue
      if not reference: raise ValueError("reference must come first")
      if width and max(r[2] for r in stream)!=width: raise ValueError(f"forced width {width} not exercised")
      values=[]
      with log.open(errors="replace") as f:
        lines=(l.split() for l in f if l.startswith("BB_DRIFT "))
        for line,r,h in zip(lines,stream,reference,strict=True):
          if tuple(map(int,line[1:8]))!=(*r[:5],h[-1],r[-1]): raise ValueError("misaligned drift row")
          values.append((float(line[8]),int(h[-1]!=r[-1]),float(line[9])))
      table,key=(controls,width) if width else (policies,kind)
      if key in table: raise ValueError("duplicate control or policy")
      table[key]=_drift_stats(values)
      start=0
      for t in ref:
        end=start+t["predicted_n"]
        by_turn.setdefault(t["i"],{})[str(key)]=_drift_stats(values[start:end])
        steps.setdefault(t["i"],{})[str(key)]=_step_drift(rows[t["prompt_tokens"]][:end-start],values[start:end])
        start=end
  if "OFF" in policies and any(policies["OFF"].values()): raise ValueError("forced OFF self-check missing or nonzero")
  result=dict(rejected_arms=refused,steps=steps,columns=["width","emitted","mean_KL","top1_agreement","max_shift"],cache_changes=cache,controls=controls,policies=policies,by_turn=by_turn,positions=meta["tokens"],status="incomplete")
  if anchor and reference and not refused and set(policies)=={"OFF","yield"} and 2<=len(controls)<16:
    result["bound"]=_drift_bound(controls,policies)
  if anchor and reference and not refused and set(policies)=={"OFF","yield"} and len(controls)==16:
    result.update(_drift_verdict(controls,policies))
  if set(policies)=={"OFF","LLAMA_DRAFT_ONE_SLOT","LLAMA_DRAFT_DEPTH_POLICY","LLAMA_DRAFT_SHORTLIST_RESERVED"} and len(controls)==16:
    result.update(_drift_verdict(controls,policies))
  return result


def _periods(seq,n,k,w):
  freq,queue=Counter(),deque()
  peak=0
  for i in range(n,len(seq)+1):
    key=tuple(seq[i-n:i])
    if len(queue)>=w-n+1: freq[queue.popleft()]-=1
    queue.append(key); freq[key]+=1
    peak=max(peak,freq[key])
  hits={}
  def add(i,p,c):
    hits[p]=max(hits.get(p,0),c)
  _token_repeat(seq,add)
  return sorted(hits.items()),peak


def loop_sweep(specs,known=()):
  from boltbeam.profile import gguf
  samples=[]; tags={}; budgets=set(); seen=set()
  def read(path): return json.loads(Path(path).read_bytes())
  for spec in specs:
    label,paths=spec.split("=",1)
    source,path=paths.split(",",1)
    record=read(path); proof=read(source)
    opts=record["inputs"]; argv=opts["server_argv"]
    if not opts["count_only"] or opts["session"]["sha256"]!=proof["inputs"]["session"]["sha256"]: raise ValueError("different archives")
    model=[v for a,v in zip(argv,argv[1:]) if a in ("-m","--model")][-1]
    if model not in tags:
      tokens=gguf.read_gguf_split(model)[0]["tokenizer.ggml.tokens"]
      tags[model]=[tokens.index("<|"+s+"|>") for s in ("content_thinking","end_message")]
    start,end=tags[model]
    budgets.add(int(argv[argv.index("--reasoning-budget")+1]))
    ref=proof["arms"][0]
    if not ref["valid"]: raise ValueError("invalid signed arm")
    for arm in record["arms"]:
      name=arm["name"]
      if not arm["valid"]: raise ValueError("invalid arm")
      env=next(a["env"] for a in opts["arms"] if a["name"]==name)
      params={s:tuple(map(int,env[f"LLAMA_{s}_LOOP_NGRAM"].split(","))) for s in ("THINK","ANSWER")}
      wanted={t["prompt_tokens"] for t in arm["turns"]}
      log=Path(path).parent/"logs"/f"1-{name}-1.log"
      shadow=env.get("BB_YIELD_SHADOW")=="1"
      if shadow:
        with log.open(errors="replace") as f: eog={int(l.split("=",1)[1].split()[0]) for l in f if "print_info: EOG token" in l and "=" in l}
        with log.open(errors="replace") as f: requests=list(shadow_steps(f))[1+bool(arm["fill"].get("turns")):-1]
        if len(requests)!=len(arm["turns"]): raise ValueError("shadow count")
      else: rows,eog=_identity_rows(log,wanted)
      for u,t in zip(ref["turns"],arm["turns"],strict=True):
        if u["i"]!=t["i"] or u["prompt_tokens"]!=t["prompt_tokens"]: raise ValueError("unmatched request")
        if name=="A" and any(t[k]!=u[k] for k in ("sha256","predicted_n","cache_n","prompt_n")): raise ValueError("OFF mismatch")
        n=t["predicted_n"]
        if shadow:
          d,target,_=requests.pop(0)
          if (d,len(target))!=(t["prompt_tokens"],n): raise ValueError("shadow alignment")
          r=[dict(pick=v) for v in target]
        else: r=rows[t["prompt_tokens"]]
        if len(r)-n!=_post_eos_rows(r,t,eog): raise ValueError(f"invalid rows {label} {name} {t['i']}")
        uid=(opts["session"]["sha256"],t["i"],t["prompt_tokens"],t["sha256"])
        if name=="A" and uid in seen: continue
        if name=="A": seen.add(uid)
        sections={"THINK":[], "ANSWER":[]}; thinking=False
        for x in r[:n]:
          v=x["pick"]
          if v==start: thinking=True; sections["THINK"].append([])
          elif thinking and v==end: thinking=False; sections["ANSWER"].append([])
          else:
            chunks=sections["THINK" if thinking else "ANSWER"]
            if not chunks: chunks.append([])
            chunks[-1].append(v)
        status=t.get("reply_status") or {}
        normal=(not status and r[n-1]["pick"] in eog) or status.get("stop_type")=="eos" or status.get("finish") in ("stop","tool_calls") and status.get("stop_type") not in ("length","loop")
        sample=dict(archive=label,ended_eog=r[n-1]["pick"] in eog,arm=name,turn=t["i"],normal=normal,tokens=n)
        for s,chunks in sections.items():
          data=[_periods(chunk,*params[s]) for chunk in chunks]
          sample[s]=dict(periods=[p for ps,_ in data for p in ps],peak=max((v for _,v in data),default=0),tokens=sum(map(len,chunks)))
        samples.append(sample)
  if len(budgets)!=1: raise ValueError("different reasoning budgets")
  clean=[r for r in samples if r["arm"]=="A" and r["normal"]]
  if not clean: raise ValueError("no normal signed replies")
  thresholds={}
  key=lambda r:f"{r['archive']}:{r['arm']}:{r['turn']}"
  if set(known)-set(map(key,samples)): raise ValueError("missing known repeat")
  protected=[r for r in samples if r["arm"]=="A" and key(r) not in known]
  max_period=max((min(p for p,c in r[s]["periods"] if p*c==max(x*y for x,y in r[s]["periods"])) for s in ("THINK","ANSWER") for r in samples if key(r) in known and r[s]["periods"]),default=0)
  for s in ("THINK","ANSWER"):
    result=[]
    for copies in range(2,9):
      lower=1+max((p for r in clean for p,c in r[s]["periods"] if c>=copies),default=0)
      fires=[(r["archive"],r["arm"],r["turn"]) for r in samples if any(p>=lower and c>=copies for p,c in r[s]["periods"])]
      minimum=1+max((p for r in protected for p,c in r[s]["periods"] if c>=copies),default=0)
      upper=max(max_period,next(iter(budgets))//copies)
      guarded=[key(r) for r in samples if any(minimum<=p<=upper and c>=copies for p,c in r[s]["periods"])]
      result.append(dict(minimum=lower,copies=copies,hits=fires,protected_min=minimum,maximum=upper,protected_hits=guarded))
    thresholds[s]=result
  return dict(thresholds=thresholds,protected=len(protected),max_period=max_period,budget=budgets.pop(),signed_normal=len(clean),samples=samples)


def _guard_events(lines,depths):
  hits={}
  d=None
  for line in lines:
    if line.startswith("BB_IDENTITY "): d=int(line.split()[1])
    if "reasoning-budget:" not in line or "loop (long)" not in line: continue
    m=re.search(r"section=(thinking|answer) period=(\d+) copies=(\d+)",line)
    if not m or d not in depths: raise ValueError("unbound loop event")
    section,p,c=m.groups()
    hits.setdefault(depths[d],[]).append(dict(section=section,period=int(p),copies=int(c)))
  return hits


def _count_arm(spec):
  file,name=spec.rsplit("@",1)
  data=json.loads(Path(file).read_bytes())
  matches=[a for a in data["arms"] if a["name"]==name]
  if len(matches)!=1 or not matches[0]["valid"]: raise ValueError(f"need one valid arm {name}")
  inp=data["inputs"]
  return inp,matches[0]["turns"],next((a["env"] for a in inp.get("arms",[]) if a["name"]==name),{}),Path(file).parent/"logs"/f"1-{name}-1.log"

def loop_proof(before,after,expected=()):
  base,ref,orig,_=_count_arm(before)
  inp,turns,e,log=_count_arm(after)
  if not inp["count_only"] or base["session"]["sha256"]!=inp["session"]["sha256"] or any(
      inp[k]!=base[k] for k in ("history","turns","lengths","engine","server_env","wrap","gaps")) or inp["server_argv"][1:]!=base["server_argv"][1:]:
    raise ValueError("different replay configuration")
  for k in orig.keys() | e.keys():
    if k in ("LD_LIBRARY_PATH","GGML_CUDA_EXT_KERNELS","BB_IDENTITY_DEPTH","BB_RESPONSE_STOP","BB_YIELD_SHADOW"): continue
    if k in ("LLAMA_THINK_LOOP_LONG","LLAMA_ANSWER_LOOP_LONG"):
      if orig.get(k): raise ValueError("reference has guard")
    elif orig.get(k)!=e.get(k): raise ValueError(f"changed setting {k}")
  if e.get("LLAMA_THINK_REOPEN")!="end" or not all(e.get(f"LLAMA_{s}_LOOP_LONG") for s in ("THINK","ANSWER")):
    raise ValueError("guard switches missing")
  depths={t["prompt_tokens"]:t["i"] for t in turns}
  if len(depths)!=len(turns) or not set(map(int,expected))<=set(depths.values()): raise ValueError("ambiguous or missing requests")
  with log.open(errors="replace") as lines: hits=_guard_events(lines,depths)
  results=[]
  for a,b in zip(ref,turns,strict=True):
    i=a["i"]
    if i!=b["i"] or a["prompt_tokens"]!=b["prompt_tokens"]: raise ValueError("different prompt")
    events=hits.get(i,[])
    want=str(i) in expected
    status=b.get("reply_status") or {}
    valid=bool(status.get("finish")=="tool_calls" and status.get("argument_objects") and status.get("schema_valid") and status.get("tool_count") and status.get("stop_type")=="eos")
    same=a["sha256"]==b["sha256"] and a["predicted_n"]==b["predicted_n"]
    saved=a["predicted_n"]-b["predicted_n"]
    if len(events)==1: events[0]["tokens_saved"]=saved
    results.append(dict(turn=i,expected=want,identical=same,fires=events,before=a["predicted_n"],after=b["predicted_n"],
                        stop=status.get("stop_type"),finish=status.get("finish"),valid_call=valid,
                        passed=bool(events and valid) if want else same and not events))
  return dict(status="pass" if all(r["passed"] for r in results) else "refused",turns=results,
              identical=sum(r["identical"] for r in results),fired=sum(bool(r["fires"]) for r in results))


def teacher_coverage(signed,extra,out):
  from boltbeam.collectors.session_ab import read_session
  meta=json.loads(Path(signed).read_bytes())["inputs"]
  a,orig=read_session(meta["session"]["path"],"recorded")
  b,other=read_session(extra,"recorded")
  if orig!=meta["session"] or meta["turns"]!=[1,orig["turns"]]: raise ValueError("signed source changed or partial")
  tail=b["turns"][:3]
  if not tail or any("request" not in t for t in tail): raise ValueError("missing raw requests")
  a.pop("seed",None)
  a["coverage"]=dict(source=other,count=len(tail),signed=orig)
  a["turns"].extend(dict(t,i=j) for j,t in enumerate(tail,orig["turns"]+1))
  with Path(out).open("x") as f: json.dump(a,f)


def _teacher_prefix(base,inp):
  from boltbeam.collectors.session_ab import read_session
  if inp["session"]["sha256"]==base["session"]["sha256"] and inp["turns"]==base["turns"]: return 0
  a,x=read_session(base["session"]["path"],"recorded")
  b,y=read_session(inp["session"]["path"],"recorded")
  cover=b["coverage"]
  c,z=read_session(cover["source"]["path"],"recorded")
  n=cover["count"]
  if (x!=base["session"] or y!=inp["session"] or cover["signed"]!=x or z!=cover["source"] or n<=0 or
      inp["turns"]!=[1,x["turns"]+n] or b["turns"]!=a["turns"]+[dict(t,i=j) for j,t in enumerate(c["turns"][:n],x["turns"]+1)]):
    raise ValueError("changed signed prefix or coverage tail")
  return n


def _margin_stats(rows):
  from statistics import mean, median
  reject=[r for r in rows if not r["accepted"]]
  second=[r for r in reject if r["draft"]==r["second"]]
  def gaps(group):
    values=sorted(r["top_score"]-r["draft_score"] for r in group)
    return dict(mean=mean(values),median=median(values),p90=values[(9*len(values)-1)//10]) if values else None
  def counts(group):
    return {str(t):sum(r["margin"]<t for r in group) for t in (.01,.05,.1,.25,.5,1,2)}
  return dict(verified=len(rows),below=counts(rows),rejections=len(reject),draft_second=len(second),
              second_below=counts(second),all_rejected_gap=gaps(reject),second_gap=gaps(second),
              sampled_not_top=sum(r["pick"]!=r["winner"] for r in rows))


def verify_margins(before,after,positions):
  from .session_ab import bands
  base,ref,_,_=_count_arm(before)
  inp,turns,_,log=_count_arm(after)
  if (not inp["count_only"] or base["session"]["sha256"]!=inp["session"]["sha256"] or
      any(inp[k]!=base[k] for k in ("history","turns","lengths","engine","wrap","gaps")) or
      inp["server_argv"][1:]!=base["server_argv"][1:]): raise ValueError("replay boundaries differ")
  fields="i prompt_tokens prompt_n cache_n sha256 predicted_n draft_n draft_accepted".split()
  if not turns or len(turns)!=len(ref): raise ValueError("turn count")
  for a,b in zip(ref,turns):
    for k in fields:
      if a[k]!=b[k]: raise ValueError(f"turn {b['i']} {k} differs")
  depths={t["prompt_tokens"] for t in turns}
  if len(depths)!=len(turns): raise ValueError("nonunique turn depths")
  identity,_=_identity_rows(log,depths,require_hash=True)
  drafts={}
  with log.open(errors="replace") as lines:
    for line in lines:
      line=re.sub(r"^[0-9.]+ (?:[IWE] )?(?=BB_VERIFY )","",line)
      if not line.startswith("BB_VERIFY "): continue
      _,depth,index,n,row,ok,token,score=line.split()
      key=(int(depth),int(index))
      if key[0] not in depths: continue
      if key in drafts or ok not in ("0","1"): raise ValueError(f"invalid draft {key}")
      drafts[key]=(int(n),int(row),bool(int(ok)),int(token),float(score))
  result=[]
  for t in turns:
    d=t["prompt_tokens"]
    rows=identity[d]
    accepted=offered=0
    for i,r in enumerate(rows):
      if not r["row"]: offered+=r["width"]-1
      if r["row"]==r["width"]-1: continue  # standalone or bonus
      n,slot,ok,token,score=drafts.pop((d,i))
      if (n+1,slot)!=(r["width"],r["row"]) or ok!=(r["pick"]==token) or ok!=(i+1<len(rows) and rows[i+1]["row"]>0):
        raise ValueError(f"decision mismatch {d}/{i}")
      top,second=r["top_score"],r["second_score"]
      if (not all(map(math.isfinite,[score,top,second,r["margin"]])) or top<second or
          not math.isclose(top-second,r["margin"],**LOGIT_ROUNDTRIP) or r["winner"]==r["second"] or
          (score!=top if token==r["winner"] else score!=second if token==r["second"] else score>second)):
        raise ValueError(f"inconsistent logits {d}/{i}")
      accepted+=ok
      result.append(dict(turn=t["i"],depth=d,**r,accepted=ok,draft=token,draft_score=score))
    if (offered,accepted)!=(t["draft_n"],t["draft_accepted"]): raise ValueError(f"{d} counts {offered}/{accepted} vs receipt {t['draft_n']}/{t['draft_accepted']}")
  if drafts or not result: raise ValueError("unmatched verification data")
  summaries=[]
  for group in bands(turns)[:-1]:
    ids=group["turns"]
    ds=[t["prompt_tokens"] for t in turns if t["i"] in ids]
    summaries.append(dict(label=group["label"],depth=[min(ds),max(ds)],turns=sorted(ids),
                          **_margin_stats([r for r in result if r["turn"] in ids])))
  with Path(positions).open("x") as dest:
    for r in result: print(json.dumps(r,separators=(",",":")),file=dest)
  return dict(reference=before,observed=after,positions=positions,matched=len(turns),offered=sum(t["draft_n"] for t in turns),
              bands=summaries,total=_margin_stats(result))


def _stop_prices(path):
  table={}
  with open(path) as f:
    for line in f:
      r=json.loads(line)
      costs={int(w):v for w,v in r["prices"].items()}
      if table.setdefault(r["band"],costs)!=costs or any(not math.isfinite(v) or v<=0 for v in costs.values()):
        raise ValueError(f"inconsistent width prices {r['band']}")
  def price(b,w):
    p=table[b]
    if w in p: return p[w]
    if not min(p)<w<max(p): raise ValueError(f"missing width {w} in {b}")
    lo,hi=max(i for i in p if i<w),min(i for i in p if i>w)
    return p[lo]+(p[hi]-p[lo])*(w-lo)/(hi-lo)
  return table,price


def _stop_counts(log,turns,table,price,policy,arm):
  by_depth={t["prompt_tokens"]:t for t in turns}
  if len(by_depth)!=len(turns): raise ValueError("ambiguous depths")
  events=defaultdict(list)
  fires=Counter()
  depth=None
  with log.open(errors="replace") as lines:
    for line in lines:
      if "reasoning-budget:" in line and " loop (" in line:
        fires[depth]+=1
      if "BB_STOP_" not in line: continue
      tag,d,*values=line[line.index("BB_STOP_"):].split()
      depth=int(d)
      if depth in by_depth: events[depth].append((tag,*map(int,values)))
  for d,t in by_depth.items():
    bands=[b for b in policy["bands"] if b["first"]<=d<=b["last"]]
    if len(bands)!=1: raise ValueError(f"unknown policy depth {d}")
    b,=[k for k,p in table.items() if k!="S" and [p[i+1] for i in range(len(bands[0]["ms"]))]==bands[0]["ms"]]
    kinds,widths,missing=Counter(),Counter(),Counter()
    pending=None
    sent=accepted=offset=0
    for tag,*v in events[d]:
      if tag=="BB_STOP_KIND":
        if pending: raise ValueError(f"{d}: unconsumed proposal")
        pending=v
        continue
      i,w,a=v
      if tag!="BB_STOP_ROW" or i!=offset or not 0<=a<w: raise ValueError(f"unaligned row {d} {v} expected {offset}")
      if pending:
        planned,lookup,hybrid,skip,priced=pending
        if planned!=w: raise ValueError(f"width changed at {d}/{i}: {planned} vs {w}")
        if priced and (arm=="C" or (arm=="B" and not (lookup or hybrid))) and priced!=w:
          raise ValueError(f"override failed at {d}/{i}")
        kinds["skipped" if skip else "lookup" if lookup else "hybrid" if hybrid else "neural"]+=1
        pending=None
      elif w!=1: raise ValueError(f"missing kind {d}/{i}")
      else: kinds["standalone"]+=1
      if i: widths[w]+=1  # first token belongs to prefill
      if i and w not in table[b]: missing[w]+=1
      offset+=1+a
      sent+=w-1
      accepted+=a
    if pending or (t["draft_n"],t["draft_accepted"])!=(sent,accepted) or offset<t["predicted_n"]:
      raise ValueError(f"incomplete {d}: {pending} {sent} {accepted} {offset} vs {t['draft_n']} {t['draft_accepted']} {t['predicted_n']}")
    kinds["standalone"]-=1
    yield dict(turn=t["i"],depth=d,band=b,steps=sum(widths.values()),sent=sent,accepted=accepted,
               tokens=t["predicted_n"]-1,ms=sum(price(b,w)*n for w,n in widths.items()),terminal_extra=offset-t["predicted_n"],
               fires=fires[d],kinds=dict(kinds),widths=dict(widths),interpolated=dict(missing),sha256=t["sha256"])


def stop_counts(runs,prices):
  table,price=_stop_prices(prices)
  def total(rows):
    s={k:sum(x[k] for x in rows) for k in ("tokens","ms","steps","accepted","sent","fires","changed","terminal_extra")}
    for k in ("kinds","widths","interpolated"): s[k]=dict(sum((Counter(x[k]) for x in rows),Counter()))
    return dict(**s,tok_s=1000*s["tokens"]/s["ms"],sent_step=s["sent"]/s["steps"],accepted_step=s["accepted"]/s["steps"])
  result={}
  names="ABCP" if "P" in [a["name"] for a in json.loads(Path(runs[0]).read_bytes())["arms"]] else "ABC"
  for run in runs:
    arms=[_count_arm(run+"@"+name) for name in names]
    env=arms[1][2]
    policy=json.loads(Path(env["LLAMA_DRAFT_ONE_SLOT"]).read_bytes())
    if any(n or h for slot in policy["bins"] for n,h in slot): raise ValueError("expected empty calibration")
    base=arms[0][1]
    report={}
    for name,(inp,turns,e,log) in zip(names,arms):
      expected={k:v for k,v in env.items() if not (k=="LLAMA_DRAFT_ONE_SLOT_YIELD" and name!="B" or k=="LLAMA_DRAFT_ONE_SLOT" and name in ("A","P"))}
      if name=="P": expected["BB_EOG_PREFIX_DEPTH"]=str(base[1]["prompt_tokens"])
      if (e!=expected or not inp["count_only"] or len(turns)!=len(base) or env.get("LLAMA_DRAFT_ONE_SLOT_YIELD")!="1"
          or not all(e.get(f"LLAMA_{s}_LOOP_TIERS" if "P" in names else f"LLAMA_{s}_LOOP_LONG") for s in ("THINK","ANSWER"))): raise ValueError("stop arm mismatch")
      rows=list(_stop_counts(log,turns,table,price,policy,name))
      for a,x in zip(base,rows,strict=True):
        x["changed"]=x["sha256"]!=a["sha256"]
        if (a["i"],a["prompt_tokens"])!=(x["turn"],x["depth"]) or not x["changed"] and x["tokens"]!=a["predicted_n"]-1:
          raise ValueError("different requests or unstable token count")
      if "P" in names:
        ids=_identity_rows(log,{t["prompt_tokens"] for t in turns})[0]
        trim=[line.split("BB_EOG_PREFIX ",1)[1].strip() for line in log.read_text(errors="replace").splitlines() if "BB_EOG_PREFIX " in line]
        for x,t in zip(rows,turns,strict=True):
          status=t["reply_status"]
          emitted=[r["pick"] for r in ids[x["depth"]][:t["predicted_n"]]]
          if len(emitted)!=t["predicted_n"]: raise ValueError("incomplete reply token trace")
          x["stop"]=status
          x["repetition"]=_token_repeat(emitted)
          if name=="P" and x["turn"]==base[1]["i"]: x["trim"]=trim
          if x["changed"]:
            xx=[r["pick"] for r in a_ids[x["depth"]][:base[turns.index(t)]["predicted_n"]]]
            try: x["call_match"]=compare(xx,emitted,base[turns.index(t)]["reply_status"]["tool_count"],status["tool_count"])
            except ValueError as err: x["tool_error"]=str(err)
        if name=="A":
          a_ids=ids
          from boltbeam.workflow.vocab_subset import adapter
          argv=inp["server_argv"]
          model=next(v for k,v in zip(argv,argv[1:]) if k in ("-m","--model"))
          compare=adapter(inp["engine"]).tool_comparator(model)
      report[name]=dict(total(rows),rows=rows)
    result[run]=report
  pooled={a:total([x for group in result.values() for x in group[a]["rows"]]) for a in names}
  status="B above A" if pooled["B"]["tok_s"]>pooled["A"]["tok_s"] else "refuted"
  rows={a:[x for group in result.values() for x in group[a]["rows"]] for a in names}
  same=[i for i,x in enumerate(rows["B"]) if not x["changed"]]
  identical={a:total([rows[a][i] for i in same]) for a in "AB"} if same else {}
  widths={b:dict(counts={a:dict(sum((Counter(r["widths"]) for r in rr if r["band"]==b),Counter())) for a,rr in rows.items()},
                 prices=table[b],cliff=table[b][6]-table[b][5]) for b in {r["band"] for r in rows["B"]}}
  return dict(status=status,archives=result,pooled=pooled,unchanged_AB=identical,wide=widths,
              break_even_extra_ms={k:_wide_penalty(pooled["A"],pooled["B"],*v) for k,v in (("5-8",(5,8)),("5+",(5,math.inf)))})

def _wide_penalty(a,b,lo,hi):
  """Same additive price error on both arms. Solve equal milliseconds per emitted token."""
  def exposure(r): return sum(n for w,n in r["widths"].items() if lo<=w<=hi)/r["tokens"]
  delta=exposure(b)-exposure(a)
  gap=a["ms"]/a["tokens"]-b["ms"]/b["tokens"]
  return max(0.,gap/delta) if delta>0 else None


def _stop_length(survival,cost,rate,cross=False):
  gain=best=0.
  length=0
  for j,q in enumerate(survival,1):
    delta=q-rate*(cost[j]-cost[j-1])
    if cross and delta<=0: break
    gain+=delta
    if gain>best: best,length=gain,j
  return length


def _conserve(rows,policy):
  # On re-entry between anchors pay the remaining fraction of the original step.
  pos=0
  for r in rows:
    start=r["at"]
    end=start+r["span"]
    if pos>=end: continue
    if pos<start: raise ValueError("hole between served positions")
    if pos==start and policy in r["lengths"]:
      n=r["lengths"][policy]
      span=min(1+min(n,r["hits"]),rows[-1]["at"]+rows[-1]["span"]-pos)
      yield r,span,r["cost"][n]
      pos+=span
    if pos<end:
      yield r,end-pos,r["ms"]*(end-pos)/r["span"]
      pos=end


def _stop_data(run,price):
  import itertools
  inp,turns,_,log=_count_arm(run)
  bydepth={t["prompt_tokens"]:t for t in turns}
  if len(bydepth)!=len(turns): raise ValueError("duplicate depth")
  result={}
  prompts=[]
  tok=ms=0
  with log.open(errors="replace") as lines:
    for depth,target,steps in shadow_steps(lines,[],prompts):
      prompt=prompts.pop(0)
      if depth not in bydepth: continue
      turn=bydepth[depth]
      key=turn["i"]
      if key in result or len(target)!=turn["predicted_n"]: raise ValueError(f"turn mismatch {key}")
      rows=[]
      for at,anchor,g,_,_,_,served,skip,confidence,lookup,hybrid,ranks,pairs in steps:
        if at!=(rows[-1]["at"]+rows[-1]["span"] if rows else 0) or target[at]!=anchor:
          raise ValueError(f"misaligned step {key}/{at}")
        truth=target[at+1:at+1+max(len(g),len(served))]
        def hits(ids): return next((j for j,(a,b) in enumerate(zip(ids,truth)) if a!=b),min(len(ids),len(truth)))
        band="ABCDE"[sum(depth+at>=x for x in (64000,128000,192000,232919))]
        kind="skipped" if skip else "lookup" if lookup else "hybrid" if hybrid else "neural"
        r=dict(turn=key,band=band,kind=kind,at=at,span=1+hits(served),ms=price(band,len(served)+1),lengths={})
        rows.append(r)
        if kind!="neural" or not truth or not g: continue
        if not ranks or not pairs: raise ValueError(f"missing pair evidence {key}/{at}")
        lattice,_=pair_rows(pairs,ranks,confidence,truth,[],audit_odds=r.setdefault("errors",[]))
        n=min(len(g),len(truth))
        prev=0
        odds=[]
        margins=[]
        for ids,_,p,_,_ in lattice[:n]:
          probs=p[prev]
          prev=int(probs.argmax())
          odds.append(float(probs[prev]))
          margins.append(float(probs[prev]-sorted(probs)[-2]))
        q=list(itertools.accumulate(odds,lambda a,b:a*b))
        costs=[price(band,i+1) for i in range(n+1)]
        rate=tok/ms if ms else .2
        h=hits(g)
        r.update(cost=costs,hits=h,q=q,odds=odds,g=g[:n],truth=truth[:n],margins=margins,rate=rate,
                 lengths=dict(stop=_stop_length(q,costs,rate),cross=_stop_length(q,costs,rate,True),perfect=h))
        tok+=r["span"]
        ms+=costs[min(len(served),n)]
        r["served_review"]=costs[min(len(served),n)]
      result[key]=(rows,prompt,target)
  if len(result)!=len(turns): raise ValueError("incomplete shadow log")
  return result


def _stop_table(data):
  totals=defaultdict(lambda:[0,0.,0])
  def add(group,t,m):
    a=totals[group]
    a[0]+=t
    a[1]+=m
    a[2]+=1
  policies={"served"}.union(*(r["lengths"] for rows,_,_ in data.values() for r in rows))
  for key,(rows,_,_) in data.items():
    for policy in sorted(policies):
      for r in rows:
        if not r["lengths"]: continue
        n=r["lengths"].get(policy)
        t,m=(r["span"],r["served_review"]) if n is None else (1+min(n,r["hits"]),r["cost"][n])
        add(("frozen",r["band"],policy),t,m)
      for r,t,m in _conserve(rows,policy):
        for group in ("all",r["kind"],f"turn{key}"): add((group,r["band"],policy),t,m)
  result={}
  for (group,b,pol),(t,m,s) in totals.items():
    result.setdefault(group,{}).setdefault(b,{})[pol]=dict(tokens=t,ms=m,steps=s,tok_s=1000*t/m)
  for b,pols in result["all"].items():
    if len({x["tokens"] for x in pols.values()})!=1: raise ValueError(f"token imbalance {b} {pols}")
    base=pols["served"]["tok_s"]
    gap=pols["perfect"]["tok_s"]-base
    for p in pols.values(): p["share"]=(p["tok_s"]-base)/gap if gap>0 else None
  errors=[e for rows,_,_ in data.values() for r in rows for e in r.get("errors",[])]
  result["odds_error"]=dict(slots=len(errors),maximum=max(errors,default=None),outside=sum(e>1e-5 for e in errors))
  return result


def stop_replay(runs,prices):
  _,price=_stop_prices(prices)
  data=[_stop_data(run,price) for run in runs]
  return dict(status="model only",runs={run:_stop_table(x) for run,x in zip(runs,data)})


def _mix_features(data):
  """Features from the committed prefix and proposed tokens only. Labels stay separate."""
  for turn,(rows,prompt,target) in data.items():
    stream=prompt+target
    need=set()
    for r in rows:
      if "g" not in r: continue
      ctx=stream[r["at"]+len(prompt)-3:r["at"]+len(prompt)+1]
      for g in r["g"]:
        for k in (1,4): need.add(tuple(ctx[-k:]))
        ctx.append(g)
    counts=defaultdict(Counter)
    pos=1
    for r in rows:
      if "g" not in r: continue
      end=len(prompt)+r["at"]+1
      while pos<end:
        for k in (1,4):
          if pos<k: continue
          key=tuple(stream[pos-k:pos])
          if key in need: counts[key][stream[pos]]+=1
        pos+=1
      ctx=stream[end-4:end]
      for j,g in enumerate(r["g"]):
        cnt=counts.get(tuple(ctx[-4:])) or counts[tuple(ctx[-1:])]
        n=sum(cnt.values())
        features=[cnt[g]/max(1,n),math.log1p(n),float(bool(cnt) and g==max(cnt,key=cnt.get)),r["margins"][j]]
        yield turn,r,j,features,(ctx[-1],g),r["truth"][j]
        ctx.append(g)


def _fit_odds(train,test,y):
  import numpy as np
  w=np.zeros(train.shape[1])
  for _ in range(15):
    p=1/(1+np.exp(-np.clip(train@w,-35,35)))
    h=train.T@(train*(p*(1-p))[:,None])+np.eye(len(w))
    update=np.linalg.solve(h,train.T@(y-p)-w)
    w+=update
    if np.linalg.norm(update)<1e-6: break
  return 1/(1+np.exp(-np.clip(test@w,-35,35)))


def _mix_fit(data):
  import numpy as np

  samples=list(_mix_features(data))
  keys={k:i for i,k in enumerate({s[4] for s in samples})}
  turn,slot,context=np.array([(t,j,keys[c]) for t,r,j,f,c,y in samples]).T
  if len(set(turn))<2: raise ValueError("need at least two turns")
  nkeys=len(keys)
  hit=np.array([c[1]==y for t,r,j,f,c,y in samples],float)
  y=np.array([j<r["hits"] for t,r,j,f,c,truth in samples],float)
  p=np.clip([r["q"][j] for t,r,j,f,c,truth in samples],1e-6,1-1e-6)
  base=np.column_stack([np.ones(len(p)),np.log(p/(1-p)),np.array([f for t,r,j,f,c,y in samples])])
  pred={}
  for j in range(max(slot)+1):
    ix=np.flatnonzero(slot==j)
    for t in set(turn[ix]):
      train=ix[turn[ix]!=t]
      test=ix[turn[ix]==t]
      if not len(train): raise ValueError(f"slot {j} lacks training turns")
      for name,d in (("calibrated",2),("mixer",6)):
        pred.setdefault(name,np.zeros(len(samples)))[test]=_fit_odds(base[train,:d],base[test,:d],y[train])
  # Train the corrector on every observed target slot. Exclude the scored turn
  # and each training row's own turn from its context counts.
  def totals(idx):
    return np.column_stack([np.bincount(context[idx],weights=w[idx],minlength=nkeys) for w in (hit,np.ones(len(hit)))])
  counts=totals(slice(None))
  own=np.empty((len(samples),2))
  for t in set(turn):
    test=turn==t
    own[test]=totals(test)[context[test]]
  pred["corrector"]=np.zeros(len(samples))
  for t in set(turn):
    test=turn==t
    v=(counts-totals(test))[context]
    v[~test]-=own[~test]
    a,b=v.T
    full=np.column_stack([base,(a+1)/(b+2),np.log1p(b)])
    for j in set(slot[test]):
      tr=(slot==j)&~test
      te=(slot==j)&test
      pred["corrector"][te]=_fit_odds(full[tr],full[te],y[tr])
  for i,(t,r,j,f,c,truth) in enumerate(samples):
    if j: continue
    for name,v in pred.items():
      odds=np.minimum.accumulate(v[i:i+len(r["g"])])
      r["lengths"][name]=_stop_length(odds,r["cost"],r["rate"])
  return dict(slots=len(samples),turns=len(set(turn)),contexts=nkeys,conditional_hits=int(hit.sum()))


def stop_mixer(runs,prices):
  _,price=_stop_prices(prices)
  result={}
  for run in runs:
    data=_stop_data(run,price)
    fit=_mix_fit(data)
    table=_stop_table(data)
    for band,pols in table["all"].items():
      for name in ("calibrated","mixer","corrector"):
        deltas=[v[band][name]["tok_s"]-v[band]["stop"]["tok_s"] for k,v in table.items() if k.startswith("turn") and band in v]
        gain=pols[name]["tok_s"]-pols["stop"]["tok_s"]
        spread=statistics.stdev(deltas) if len(deltas)>1 else None
        pols[name].update(gain=gain,turns=len(deltas),spread=spread,above=spread is not None and gain>spread)
    result[run]=dict(fit=fit,table=table)
  return dict(status="leave-one-turn-out; model only",runs=result)


def _clock_rows(path,turns):
  trace={}
  pending=None
  with path.open(errors="replace") as lines:
    for line in lines:
      if "BB_STOP_CLOCK " in line:
        if pending: raise ValueError("clock without row")
        d,i,clock=map(int,line.split("BB_STOP_CLOCK ",1)[1].split())
        pending=d,i,clock
      if "BB_STOP_ROW " not in line: continue
      d,i,w,a=map(int,line.split("BB_STOP_ROW ",1)[1].split())
      if not pending or pending[:2]!=(d,i): raise ValueError("unaligned monotonic mark")
      if d in turns: trace.setdefault(d,[]).append((i,w,a,pending[2]))
      pending=None
  if pending or trace.keys()!=turns.keys(): raise ValueError("incomplete clock turns")
  for d,rows in trace.items():
    t=turns[d]
    if (sum(w-1 for _,w,_,_ in rows),sum(a for _,_,a,_ in rows))!=(t["draft_n"],t["draft_accepted"]):
      raise ValueError(f"clock vs server counts {d}")
    if rows[0][:3]!=(0,1,0): raise ValueError("missing prefill boundary")
    for (i,_,a,before),(j,w,_,end) in zip(rows,rows[1:]):
      if j!=i+1+a or end<=before: raise ValueError(f"clock order {d}/{i}")
      yield d,t["i"],j,w,(end-before)/1000


def stop_clock(runs,prices,counts,reference=None):
  _,price=_stop_prices(prices)
  source=json.loads(Path(counts).read_bytes())
  clock=defaultdict(lambda:defaultdict(list))
  evidence=[]
  configs={}
  for run in runs:
    inp,ts,e,log=_count_arm(run+"@B")
    if not inp["count_only"] or len(inp["arms"])!=1 or any(e.get(k)!="1" for k in ("BB_STOP_COUNT","BB_STOP_CLOCK","LLAMA_DRAFT_ONE_SLOT_YIELD")):
      raise ValueError("require one instrumented yielding arm")
    policy=json.loads(Path(e["LLAMA_DRAFT_ONE_SLOT"]).read_bytes())
    if len({t["prompt_tokens"] for t in ts})!=len(ts): raise ValueError("duplicate clock depth")
    for d,k,i,w,ms in _clock_rows(log,{t["prompt_tokens"]:t for t in ts}):
      band,=[b for b in policy["bands"] if b["first"]<=d<=b["last"]]
      name,=[b for b in source["wide"] if band["ms"]==[price(b,j+1) for j in range(len(band["ms"]))]]
      clock[name][w].append(ms)
      clock[f"{name}:{d}"][w].append(ms)
      evidence.append((run,k,d,i,w,ms))
    configs[run]=[t["sha256"] for t in ts]
  out={}
  for b,bins in clock.items():
    widths={}
    for w,v in bins.items():
      widths[w]=dict(n=len(v),mean=statistics.mean(v),median=statistics.median(v),old=price(b.split(":")[0],w),
                     sd=statistics.stdev(v) if len(v)>1 else None)
    out[b]=dict(widths=widths,cliff=widths[6]["mean"]-widths[5]["mean"] if {5,6}<=widths.keys() else None)
  fixed=_aligned_costs(*reference,out,evidence) if reference else []
  return dict(fixed=fixed,status="B-only wall intervals; first completion excluded",sources=configs,prices=out,reprice=_reprice(source,out),
              columns=["run","turn","depth","offset","width","ms"],samples=evidence)

def _reprice(source,out):
  def estimate(rows,wide):
    missing=set()
    tokens=sum(x["tokens"] for x in rows)
    old=cost=sum(x["ms"] for x in rows)
    for x in rows:
      for key,n in x["widths"].items():
        w=int(key)
        if wide and not 5<=w<=8: continue
        obs=out.get(x["band"],{}).get("widths",{}).get(w)
        if not obs: missing.add((x["band"],w))
        else: cost+=n*(obs["mean"]-obs["old"])
    return dict(turns=len(rows),tokens=tokens,original=1000*tokens/old,tok_s=1000*tokens/cost,retained_old=sorted(missing)) if rows else None
  rows={a:[x for group in source["archives"].values() for x in group[a]["rows"]] for a in source["pooled"]}
  rates={key:{a:estimate(xs,key=="5-8") for a,xs in rows.items()} for key in ("5-8","all")}
  for b in [*source["wide"],"pooled"]:
    for same in (False,True):
      rates[b+("_same" if same else "")]={a:estimate([x for x,y in zip(xs,rows["B"],strict=True)
          if (b=="pooled" or x["band"]==b) and not (same and y["changed"])],False) for a,xs in rows.items() if not same or a in "AB"}
  return rates

def _aligned_costs(signed,shadow,b,out,evidence):
  def read(path):
    run=json.loads(Path(path).read_bytes())
    inp,arm=run["inputs"],run["arms"][0]
    if not arm["valid"]: raise ValueError("invalid arm")
    return (inp["session"]["sha256"],inp["history"],inp["turns"],inp["gaps"],arm["fill"]["prompt_tokens"]),arm
  profile,base=read(signed)
  check,a=read(shadow)
  trial,y=read(b)
  if profile!=check or profile!=trial or [base["name"],a["name"],y["name"]]!=["A","A","B"]: raise ValueError("reference mismatch")
  with (Path(shadow).parent/"logs/1-A-1.log").open(errors="replace") as f: rows=shadow_yield(f,a["turns"],1,fill=a["fill"])
  result=[]
  for s,t,u in zip(base["turns"],a["turns"],y["turns"],strict=True):
    for k in ("i","cache_n","prompt_tokens","reply_wanted","predicted_n","sha256","draft_n","draft_accepted"):
      if s[k]!=t[k] or k not in ("sha256","draft_n","draft_accepted") and t[k]!=u[k]: raise ValueError(f"unaligned {k} at {s['i']}")
    d=t["prompt_tokens"]
    band,=[key for key in out if ":" not in key and f"{key}:{d}" in out]
    costs=out[band]["widths"]
    arms=[Counter(r["width"] for r in rows[t["i"]]),Counter(w for path,_,depth,_,w,_ in evidence if path==b and depth==d)]
    if not all(arms) or any(w not in costs for x in arms for w in x): raise ValueError(f"missing band cost or width rows at {d}")
    result.append(dict(turn=t["i"],depth=d,same=t["sha256"]==u["sha256"],tokens=t["predicted_n"]-1,widths=arms,
                       ms=[sum(n*costs[w]["mean"] for w,n in x.items()) for x in arms]))
  return result

def _yield_teacher(anchor,base,actual,kind):
  if anchor["session"]["sha256"]!=base["session"]["sha256"] or anchor["turns"]!=base["turns"]:
    raise ValueError("wrong policy archive")
  key="LLAMA_DRAFT_ONE_SLOT_YIELD"
  if kind!="OFF" and (kind!="LLAMA_DRAFT_ONE_SLOT" or actual.get(key)!="1"):
    raise ValueError("expected yielding one-slot selector")
  wanted,=[x["env"] for x in anchor["arms"] if x["name"]==("A" if kind=="OFF" else "B")]
  if not all(wanted.get("LLAMA_"+s+"_LOOP_TIERS") for s in ("THINK","ANSWER")):
    raise ValueError("unguarded anchor")
  expected=dict(wanted,BB_IDENTITY_DEPTH="0")
  for k in ("LD_LIBRARY_PATH","GGML_CUDA_EXT_KERNELS"):
    expected.pop(k)
    actual.pop(k)
  if actual!=expected: raise ValueError("teacher settings differ from timed policy")
  return "OFF" if kind=="OFF" else "yield"

def _drift_bound(controls,policies):
  """A lower bound for the linear 95th percentile of 16 nonnegative metrics."""
  import numpy as np
  if not set(controls)<=set(range(1,17)) or not 2<=len(controls)<16: raise ValueError("invalid width sample")
  lower={}
  for key in next(iter(controls.values())):
    observed=sorted(float(c[key]) for c in controls.values())
    if observed[0]<0 or not np.isfinite(observed).all(): raise ValueError("invalid control metric")
    lower[key]=float(np.percentile(observed[-2:],25))
  unresolved={k:[m for m,v in lower.items() if not 0<=row[m]<=v] for k,row in policies.items()}
  return dict(lower=lower,unresolved=unresolved,proven=not any(unresolved.values()),unmeasured=sorted(set(range(1,17))-controls.keys()))


def draft_id_coverage(lines, turns, allowed, depth,tokens,other,requests=None,row_cap=None):
  """Fixed-history necessary condition only. No new target calls or claims about reselected proposals."""
  if not tokens or len(tokens)!=len(other or []): raise ValueError("different vocabulary sizes")
  different={i for i,(a,b) in enumerate(zip(tokens,other)) if a!=b}
  def validate(ids):
    if not ids or min(ids)<0 or max(ids)>=len(tokens) or different.intersection(ids): raise ValueError("unverified draft token identity")
  validate(allowed)
  if row_cap is not None and (requests is None or not len(allowed)<=row_cap<=len(tokens)): raise ValueError("invalid request row cap")
  forward=_request_trie(tokens,allowed,different) if requests else None
  rankings={i:request_row_ranks(texts,tokens,allowed,different,trie=forward) for i,texts in (requests or {}).items()}
  del forward
  scan=_request_scan(requests,tokens,allowed,different,row_cap-len(allowed),rankings) if row_cap is not None else None
  needed={i:dict.fromkeys(rule,0) for i,rule in rankings.items()}
  spans=sorted((t["prompt_tokens"],t["prompt_tokens"]+t["predicted_n"],t["i"]) for t in turns)
  if any(x[1]>y[0] for x,y in zip(spans,spans[1:])): raise ValueError("ambiguous draft turn ranges")
  counts=defaultdict(Counter)
  seen=set()
  history=defaultdict(set)
  last={}
  for line in lines:
    if "BB_DRAFT_IDS " not in line: continue
    pos,sent,accepted,*ids=map(int,line.split("BB_DRAFT_IDS ",1)[1].split())
    if len(ids)!=sent or not 0<=accepted<=sent: raise ValueError("invalid draft ID window")
    for start,end,i in spans:
      if start<=pos<end:
        validate(ids)
        if pos in seen: raise ValueError("duplicate draft position")
        seen.add(pos)
        if pos<=last.get(i,-1): raise ValueError("out-of-order draft position")
        last[i]=pos
        prefix=ids[:accepted]
        prior=history[i]
        retained=next((k for k,tok in enumerate(prefix) if tok not in allowed and tok not in prior),accepted)
        novel=set(prefix).difference(allowed,prior)
        counts[i].update(prior_accepted_prefix=retained,first_missing_rows=len(novel),first_missing_windows=int(retained<accepted))
        if requests is not None:
          for policy,ranks in rankings[i].items():
            if row_cap is not None:
              keep=next((j for j,x in enumerate(prefix) if x not in allowed and ranks.get(x,len(tokens)+1)>row_cap-len(allowed)),accepted)
              counts[i][policy+"_prefix"]+=keep
            if novel-set(ranks): needed[i][policy]=None
            elif needed[i][policy] is not None: needed[i][policy]=max([needed[i][policy],*(ranks[x] for x in novel)])
          def absent(tok): return tok not in allowed and not any(tokens[tok] in s for s in requests[i])
          r=next((k for k,tok in enumerate(prefix) if absent(tok)),accepted)
          both=next((k for k,tok in enumerate(prefix) if tok not in prior and absent(tok)),accepted)
          counts[i].update(request_prefix_bound=r,request_prior_bound=both,request_absent=sum(map(absent,prefix)))
        prior.update(novel)
        keep=next((k for k,tok in enumerate(ids[:accepted]) if tok not in allowed),accepted)
        counts[i].update(windows=1,sent=sent,accepted=accepted,retained_prefix=keep,
                         outside_sent=sum(t not in allowed for t in ids),
                         missing_accepted=sum(t not in allowed for t in ids[:accepted]),affected_windows=int(keep<accepted))
        break
  total=Counter()
  for t in turns:
    r=counts[t["i"]]
    if (r["sent"],r["accepted"])!=(t["draft_n"],t["draft_accepted"]): raise ValueError(f"draft ID counts differ on turn {t['i']}: {dict(r)}")
    if t["prompt_tokens"]>=depth: total.update(r)
    else: counts.pop(t["i"])
  if not total["sent"]: raise ValueError("no draft IDs in range")
  return dict(**(dict(selector=scan,row_cap=row_cap,spare_rows=None if row_cap is None else row_cap-len(allowed),request_rows={i:dict(matches=len(rankings[i]["recent"]),min_extra=needed[i]) for i in counts},request_scope="Visible request byte substrings only. All matched rows ranked before proposals. Static plus request only for capped prefixes. No tokenization or reselection.") if requests is not None else {}),by_turn=counts,total=total,unused_differing_ids=len(different),condition="static tier and sent token strings matched, fixed proposals. Prior accepted prefix adds only earlier accepted IDs in the same turn, no eviction, prompt, bonus or reselection")


def region_scenarios(rec,comparison,window,turn):
  """Conditional transfer of a profiled step difference. Never a speed verdict."""
  windows=[w for w in comparison["windows"] if w["window"]==window]
  if len(windows)!=1: raise ValueError("need one matching window")
  steady=windows[0]["width_contrast"]["steady_wall"]
  rows=steady.get("region_wall")
  if not isinstance(rows,list) or not rows: raise ValueError("need matched read sequences")
  gaps={r["region"]:r["delta_ms"] for r in rows}
  if len(gaps)!=len(rows) or not math.isclose(math.fsum(gaps.values()),steady["delta_ms"],abs_tol=PARTITION_ATOL):
    raise ValueError("regions do not reconcile")
  gaps["net all regions"]=steady["delta_ms"]
  out={}
  for name,overall in rec["runs"].items():
    ids=[overall] if turn is None else [t for t in rec["turns"][name] if t["i"]==turn]
    if len(ids)!=1 or not ids[0] or ids[0]["excluded"]: raise ValueError("need complete replay identity")
    x=ids[0]
    base=x["ms_per_step"]
    scenarios=[]
    for label,gap in gaps.items():
      if not math.isfinite(gap) or gap>=base: raise ValueError("invalid time transfer")
      rate=1000*x["tok_per_step"]/(base-gap)
      scenarios.append(dict(region=label,transfer_ms=gap,conditional_tok_s=rate,delta_tok_s=rate-x["tok_s"]))
    out[name]=dict(baseline=x,scenarios=scenarios)
  return dict(scope="replay sensitivity only, unchanged yield and full B minus A transfer, no causal forecast",window=window,turn=turn,runs=out)


def _inferred_steps(r):
  if not r.get("step_residuals"): return r
  steps=r["steps"]+sum(x["tokens"] for x in r["step_residuals"])
  if steps<1: raise ValueError("nonpositive inferred step count")
  scale=r["steps"]/steps
  return dict(r,steps=steps,tok_per_step=r["tok_per_step"]*scale,ms_per_step=r["ms_per_step"]*scale)


def _step_slack(a,b):
  """Additional full steps compatible with a strict win at the measured mean step price."""
  if any(not r.get(k) for r in (a,b) for k in ("tokens","steps","ms_per_step")): return dict(unknown="missing step counters")
  if a["tokens"]!=b["tokens"] or a.get("step_residuals") or b.get("step_residuals"):
    return dict(unknown="different reply length or step accounting residual")
  base=a["steps"]*a["ms_per_step"]
  cost=b["ms_per_step"]
  slack=base-b["steps"]*cost
  limit=base/cost
  if math.isclose(limit,round(limit),abs_tol=YIELD_ATOL,rel_tol=0): limit=round(limit)
  return dict(time_saved_ms=slack,strict_extra_steps=math.ceil(limit)-1-b["steps"],
              extra_step_tok_s=1000*b["tokens"]/((b["steps"]+1)*cost),
              scope="Same length at fixed mean step price. Verify reply identity separately. Negative means steps must be removed.")


def _step_pair(a,b):
  if not a or not b or a["excluded"] or b["excluded"]: raise ValueError("missing timed steps")
  alt=split(_inferred_steps(a),_inferred_steps(b))
  return dict(a=a,b=b,step_slack=_step_slack(a,b),split=split(a,b),inferred_step_sensitivity=alt,at_b_time_a_yield=1000*a["tok_per_step"]/b["ms_per_step"],
              ms_to_match_at_a_yield=a["ms_per_step"]-1000*a["tok_per_step"]/b["tok_s"])


def workload_key(t):
  """Content and schedule counts for matching trace and replay. No timing fields."""
  fields=("i","prompt_tokens","sha256","predicted_n","draft_n","draft_accepted")
  if not t.get("sha256") or any(t.get(k) is None for k in fields): return None
  return sha256(json.dumps([t[k] for k in fields]).encode()).hexdigest()


def compare_steps(specs):
  """Cross-engine accounting only. Reuse each arm's own counters and timer convention."""
  from boltbeam.collectors import replay
  from boltbeam.workflow.session_ab import untraced_runs
  sources=[]
  for spec in specs:
    path,sep,arm=spec.partition("=")[2].rpartition("@")
    if not sep or not arm: raise ValueError("expected NAME=PATH@ARM")
    d=json.loads(Path(path).read_text())
    engine=d["inputs"]["engine"]
    key=(d["inputs"]["session"]["sha256"],d["power_cap_w"])
    if not all(key) or d["inputs"].get("count_only"): raise ValueError("need timed session hash and power")
    blocks={}
    for run in untraced_runs(d,arm):
      block=run["block"]
      if block in blocks: raise ValueError("ambiguous block")
      ts=replay.llama_turns(replay.arm_turns(run,Path(path).parent,engine))
      turns=[(t["i"],t.get("prompt_tokens"),t.get("sha256")) for t in run["turns"]]
      if not turns or [t.get("i") for t in ts]!=[t[0] for t in turns]: raise ValueError("turn counter mismatch")
      counts=identity(ts,engine)
      counts["workload_keys"]=[workload_key(t) for t in run["turns"]]
      blocks[block]=(turns,counts,per_turn(ts,engine))
    sources.append((key,blocks,engine))
  (key,x,e),(other,y,f)=sources
  if key!=other or not x or x.keys()!=y.keys(): raise ValueError("session, power or block mismatch")
  rows=[]
  for k in sorted(x):
    (u,a,p),(v,b,q)=x[k],y[k]
    if [r[0] for r in u]!=[r[0] for r in v]: raise ValueError("request mismatch")
    row=_step_pair(a,b)
    row["yield_bridge"]=_yield_bridge(a,b,p,q)
    rows.append(dict(block=k,**row,turns=[dict(i=i,prompt_tokens=[n,m],same_reply=(h==g if h and g else None),
                     **_step_pair(s,t)) for (i,n,h),(_,m,g),s,t in zip(u,v,p,q,strict=True)]))
  return dict(scope="Replay accounting only. Check prompt rendering, reply hashes and step residuals before interpretation.",
              session=key[0],power_w=key[1],engines=[e,f],sources=specs,blocks=rows)


def _yield_bridge(a,b,p,q):
  """Separate turn weighting from within-turn yield. Midpoint products conserve both signs."""
  for run,turns in ((a,p),(b,q)):
    if sum(t["steps"] for t in turns)!=run["steps"] or sum(t["tokens"] for t in turns)!=run["tokens"]:
      raise ValueError("turn totals disagree with run")
  rows=[]
  for x,y in zip(p,q,strict=True):
    if x["i"]!=y["i"]: raise ValueError("turn alignment")
    u,v=x["steps"]/a["steps"],y["steps"]/b["steps"]
    d,e=x["drafted_per_step"],y["drafted_per_step"]
    s,t=x["acceptance"],y["acceptance"]
    z,w=x["tok_per_step"],y["tok_per_step"]
    parts=dict(turn_mix=(v-u)*(z+w)/2)
    if s is None or t is None:
      parts["unsplit_within"]=(w-z)*(u+v)/2
    else:
      parts.update(offers=(e-d)*(s+t)*(u+v)/4,acceptance=(t-s)*(d+e)*(u+v)/4,
                   accounting=((w-e*t)-(z-d*s))*(u+v)/2)
    rows.append(dict(turn=x["i"],step_shares=[u,v],yield_delta=w-z,contributions=parts))
  totals={k:math.fsum(r["contributions"].get(k,0) for r in rows)
          for k in sorted(set().union(*(r["contributions"] for r in rows)))}
  if not math.isclose(math.fsum(totals.values()),b["tok_per_step"]-a["tok_per_step"],abs_tol=YIELD_ATOL):
    raise ValueError("yield bridge mismatch")
  def standardized(turns):
    weights=[sum(r["step_shares"])/2 for r in rows]
    def avg(k): return math.fsum(w*t[k] for w,t in zip(weights,turns,strict=True))
    ms=avg("ms_per_step")
    return dict(ms_per_step=ms,tok_per_step=avg("tok_per_step"),tok_s=1000*avg("tok_per_step")/ms)
  def common(left,right):
    return dict(a=left,b=right,at_b_time_a_yield=1000*left["tok_per_step"]/right["ms_per_step"],
              extra_ms_beyond_time_parity=right["ms_per_step"]-1000*left["tok_per_step"]/right["tok_s"])
  return dict(shared_step_mix=common(standardized(p),standardized(q)),
              fixed_mix_inferred_steps=common(standardized(list(map(_inferred_steps,p))),standardized(list(map(_inferred_steps,q)))),turns=rows,tokens_per_step=totals,replay_tok_s_at_a_cost={k:v*1000/a["ms_per_step"] for k,v in totals.items()},
              scope="B minus A accounting. Changing offer lengths can change acceptance and step time. No policy forecast.")


def draft_request_text(session,turns,model):
  """Byte-BPE substring screen only. No rendering, current reply or hidden reasoning."""
  if model!="gpt2": raise ValueError("request substring audit needs GPT2 byte encoding")
  from boltbeam.collectors.session_ab import read_session
  doc,digest=read_session(session["path"],"recorded")
  if digest["sha256"]!=session["sha256"]: raise ValueError("recording digest mismatch")
  visible=set(range(33,127))|set(range(161,173))|set(range(174,256))
  remap={x:256+i for i,x in enumerate(sorted(set(range(256))-visible))}
  wanted={t["i"] for t in turns}
  result={}
  for t in doc["turns"]:
    i=t["i"]
    if i not in wanted: continue
    req=t["request"]
    if i in result or ("sha256" in req and sha256(req["body"].encode()).hexdigest()!=req["sha256"]): raise ValueError("ambiguous request or digest mismatch")
    texts=[]
    for item in json.loads(req["body"])["input"]:
      kind=item["type"]
      if kind=="message": texts.extend(x["text"] for x in item["content"] if x["type"] in ("input_text","output_text"))
      elif kind=="function_call_output": texts.append(item["output"])
      elif kind=="function_call": texts.append(item["arguments"])
      elif kind!="reasoning": raise ValueError("unsupported request item "+kind)
    if not texts or not all(isinstance(x,str) for x in texts): raise ValueError("missing request text")
    result[i]=[s.encode().decode("latin1").translate(remap) for s in texts]
  if set(result)!=wanted: raise ValueError("missing request turn")
  return result


def _request_trie(tokens,allowed,different,reverse=False):
  trie={}
  for idx,token in enumerate(tokens):
    if not token or idx in allowed or idx in different: continue
    node=trie
    for c in (reversed(token) if reverse else token): node=node.setdefault(c,{})
    node.setdefault(None,[]).append(idx)
  return trie

def request_row_ranks(texts,tokens,allowed,different,*,trie=None):
  """Rank every eligible byte-string match before looking at any proposal."""
  if trie is None: trie=_request_trie(tokens,allowed,different)
  freq,last=Counter(),{}
  for part,text in enumerate(texts):
    for start in range(len(text)):
      node=trie
      for end in range(start,len(text)):
        node=node.get(text[end])
        if not node: break
        for idx in node.get(None,()):
          freq[idx]+=1
          last[idx]=(part,end)
  def ranks(order): return {idx:i+1 for i,idx in enumerate(sorted(freq,key=order,reverse=True))}
  return dict(recent=ranks(lambda i:(last[i],len(tokens[i]),-i)),frequent=ranks(lambda i:(freq[i],last[i],-i)))


def _recent_rows(texts,trie,limit):
  """Newest end position first, longest match first at a tie, then ascending row ID."""
  if limit<0: raise ValueError("negative shortlist capacity")
  picked={}
  examined=0
  if limit:
    for text in reversed(texts):
      for end in range(len(text)-1,-1,-1):
        examined+=1
        node=trie
        matches=[]
        for j in range(end,-1,-1):
          node=node.get(text[j])
          if not node: break
          if None in node: matches.append(node[None])
        for ids in reversed(matches):
          for i in ids:
            picked[i]=None
            if len(picked)==limit: return list(picked),examined
  return list(picked),examined


def _request_scan(requests,tokens,allowed,different,limit,rankings):
  import time
  start=time.perf_counter_ns()
  trie=_request_trie(tokens,allowed,different,reverse=True)
  setup=(time.perf_counter_ns()-start)/1e6
  rows={}
  previous=()
  for i,texts in requests.items():
    expected=list(rankings[i]["recent"])[:limit]
    samples=[]
    for _ in range(5):
      start=time.perf_counter_ns()
      selected,examined=_recent_rows(texts,trie,limit)
      samples.append((time.perf_counter_ns()-start)/1e6)
      if selected!=expected: raise ValueError(f"turn {i}: recent row order differs from exhaustive ranking")
    incremental=[]
    for _ in range(5):
      start=time.perf_counter_ns()
      actual,extra,cached=_append_recent(texts,trie,limit,previous)
      incremental.append((time.perf_counter_ns()-start)/1e6)
      if actual!=expected: raise ValueError(f"turn {i}: incremental selector differs from exhaustive ranking")
    previous=(texts,actual)
    rows[i]=dict(end_positions=examined,input_bytes=sum(map(len,texts)),selected=len(selected),
                 prefix_reused=cached,incremental_end_positions=extra,incremental_ms=statistics.median(incremental),incremental_samples_ms=incremental,
                 median_ms=statistics.median(samples),samples_ms=samples)
  return dict(setup_ms=setup,by_turn=rows,scope="CPU Python selector on byte-encoded inputs. Index built once. Parsing, encoding and device upload excluded.")


def _append_recent(texts,trie,limit,previous):
  """An older row outside the previous top K cannot enter it by appending text."""
  if not previous or texts[:len(previous[0])]!=previous[0]:
    return (*_recent_rows(texts,trie,limit),False)
  old,rows=previous
  new,examined=_recent_rows(texts[len(old):],trie,limit)
  return list(dict.fromkeys(new+rows))[:limit],examined,True


def selector_budget(report,session,power,turns,selector):
  """Subtract measured selector overhead from a historical comparison, with no change to either schedule."""
  if report["session"]!=session or report["power_w"]!=power or not report["blocks"]:
    raise ValueError("selector comparison needs same session and power")
  rule=tb.decode_row(report["engines"][0])
  if not rule: raise ValueError("missing selector decode rule")
  blocks=[]
  for block in report["blocks"]:
    costs=[]
    if [t["i"] for t in block["turns"]]!=[t["i"] for t in turns]: raise ValueError("selector turn mismatch")
    for t,src in zip(block["turns"],turns,strict=True):
      a,b=t["a"],t["b"]
      if (not t["same_reply"] or t["prompt_tokens"]!=[src["prompt_tokens"]]*2 or a["tokens"]!=src["predicted_n"]-rule.get("tokens_from_prompt",0)
          or a["steps"]!=tb.decode_steps(src["predicted_n"],src["draft_accepted"],rule)): raise ValueError("selector baseline mismatch")
      slack=_step_slack(a,b)
      if "unknown" in slack: raise ValueError(slack["unknown"])
      cpu=selector["by_turn"][src["i"]]["incremental_ms"]
      base_ms=a["steps"]*a["ms_per_step"]
      total_ms=b["steps"]*b["ms_per_step"]+cpu
      costs.append(dict(turn=t["i"],tokens=a["tokens"],base_ms=base_ms,scenario_ms=total_ms,
                        remaining_ms=slack["time_saved_ms"]-cpu,delta_tok_s=1000*a["tokens"]*(1/total_ms-1/base_ms)))
    tokens=sum(r["tokens"] for r in costs)
    blocks.append(dict(block=block["block"],turns=costs,delta_tok_s=1000*tokens*(
      1/sum(r["scenario_ms"] for r in costs)-1/sum(r["base_ms"] for r in costs))))
  return dict(blocks=blocks,scope="Replay sensitivity, unchanged short schedule plus serial CPU selection. Excludes setup, parsing, encoding, upload and added rows. No acceptance credit.")


def draft_trim(lines,turns,cycle,feedback=None,programs=None):
  """Fixed histories only. No extension of censored proposals or extrapolated width prices."""
  timeline=cycle["passes"]["timeline"]
  prices={x["rows"]:x["wall_ms"] for x in cycle["passes"]["widths"]}
  if not prices or any(not math.isfinite(m) or m<=0 for m in prices.values()): raise ValueError("invalid width prices")
  rows=defaultdict(list)
  for line in lines:
    if "BB_DRAFT_CONF " in line:
      fields=line.split("BB_DRAFT_CONF ",1)[1].split()
    elif "BB_DRAFT_CUM " in line:
      fields=line.split("BB_DRAFT_CUM ",1)[1].split()
      if int(fields[3])!=0: continue
      fields=[fields[0],"0","0","0"]
    else: continue
    pos,n,sent,accepted=map(int,fields[:4])
    matches=[t["i"] for t in turns if t["prompt_tokens"]<=pos<t["prompt_tokens"]+t["predicted_n"]]
    if not matches: continue
    conf=list(map(float,fields[4:4+n]))
    if len(matches)!=1 or len(conf)!=n or not 0<=accepted<=sent<=n or any(not 0<=p<=1 for p in conf):
      raise ValueError("invalid draft confidence window")
    group=rows[matches[0]]
    if group and pos!=group[-1][0]+group[-1][2]+1: raise ValueError("noncontiguous draft positions")
    group.append((pos,sent,accepted,conf))
  for t in turns:
    group=rows[t["i"]]
    if (len(group),sum(r[1] for r in group),sum(r[2] for r in group))!=(t["predicted_n"]-1-t["draft_accepted"],t["draft_n"],t["draft_accepted"]):
      raise ValueError(f"turn {t['i']} draft confidence counters disagree")
  aligned=[k for k,g in rows.items() if [r[1]+1 for r in g]==[x["width"] for x in timeline]]
  if len(aligned)!=1 or len(rows)<2: raise ValueError("need one matching width sequence and training turns")
  test=rows[aligned[0]]
  train=[r for k,g in rows.items() if k!=aligned[0] for r in g if r[1]+1 in prices]
  if not train: raise ValueError("no priced training rows")
  edges=[w for w in prices if w+1 in prices]
  if not edges: raise ValueError("no adjacent width prices")
  edge=max(sorted(edges),key=lambda w:prices[w+1]-prices[w])
  def score(group,threshold=None,oracle=False,edge_rule=False):
    crossing=0.
    ms=tokens=changed=0
    for _,sent,accepted,conf in group:
      k=sent
      if oracle:
        k=min((j for j in range(sent+1) if j+1 in prices),key=lambda j:(-min(accepted,j),prices[j+1],-j))
      elif edge_rule:
        if sent>=edge and prices[edge]<prices[sent+1] and math.prod(conf[:edge])<threshold: k=edge-1
      elif threshold is not None:
        for j in range(sent):
          if j+1 in prices and conf[j]<threshold and prices[j+1]<prices[sent+1]:
            k=j
            break
      if k+1<=edge<sent+1: crossing+=prices[sent+1]-prices[k+1]
      changed+=k!=sent
      ms+=prices[k+1]
      tokens+=1+min(k,accepted)
    return dict(crossing_ms=crossing,steps=len(group),changed=changed,tokens=tokens,priced_ms=ms,priced_tok_s=tokens*1000/ms)
  grid={0.,*(p for _,s,_,c in train for p in c[:s])}
  threshold=max(sorted(grid),key=lambda p:score(train,p)["priced_tok_s"])
  def fit_edge(sample):
    points=sorted({1.,*(math.prod(c[:edge]) for _,s,_,c in sample if s>=edge)})
    cuts={0.,*((a+b)/2 for a,b in zip(points,points[1:]) if b-a>2e-6*edge)}
    return max(sorted(cuts),key=lambda p:score(sample,p,edge_rule=True)["priced_tok_s"])
  cut=fit_edge(train)
  active=[w for w,v in prices.items() if w>edge and v>prices[edge]]
  policy=None
  if edge>=2 and cut>0 and sorted(active)==list(range(edge+1,max(prices)+1)):
    policy=f"{edge},{max(prices)},{min(r[0] for r in test)},{max(r[0] for r in test)},{cut:.17g}"
  sensitivity=width_sensitivity(timeline,edge,test,feedback,policy,cycle.get("lineage"),scorer_prices(cycle,programs) if programs else None) if feedback else None
  folds=[]
  for i,group in rows.items():
    fit=[r for j,g in rows.items() if j!=i for r in g if r[1]+1 in prices]
    priced=[r for r in group if r[1]+1 in prices]
    if not fit or not priced: raise ValueError("empty priced fold")
    cutoff=fit_edge(fit)
    if feedback:
      target=sensitivity.get("scenarios",{}).get("target",{}).get("prices_ms")
      if not target: raise ValueError("missing steady width price")
    folds.append(dict(turn=i,threshold=cutoff,excluded=len(group)-len(priced),baseline=score(priced),trim=score(priced,cutoff,edge_rule=True)))
    if feedback: folds[-1]["target_cost"]=held_out_lengths(fit,priced,target,edge,cutoff)
    if feedback and policy:
      folds[-1]["guarded"]=guarded_edge(fit,priced,target,edge)
  transfer=f"{edge},{max(prices)},{cut:.17g}" if policy else None
  return dict(pooled_target=pool_length_folds(folds) if feedback else None,transfer=transfer,width_sensitivity=sensitivity,adaptive=price_feedback(feedback,policy,test,prices) if feedback else None,diagnostic_edge=policy,folds=folds,matched_turn=aligned[0],training_steps=len(train),unpriced_training_steps=sum(map(len,rows.values()))-len(test)-len(train),
              width_edge=edge,edge_threshold=cut,edge_held_out=score(test,cut,edge_rule=True),
              threshold=threshold,served=score(test),held_out=score(test,threshold),same_yield_oracle=score(test,oracle=True),
              scope="Traced width means on fixed histories. Training uses other turns and shared width prices. No causal speed credit.")


def price_feedback(text,policy,test,prices):
  """Price the adaptive C++ replay, bracketing an unobserved request cap."""
  lines=text.splitlines()
  if not policy or [x for x in lines if x.startswith("edge-policy ")]!=["edge-policy "+policy]:
    raise ValueError("adaptive policy mismatch")
  status=[x for x in lines if x.startswith("adaptive identifiable=")]
  records=[list(map(int,x.split()[1:])) for x in lines if x.startswith("edge-row ")]
  if len(status)!=1 or not status[0].startswith("adaptive identifiable=1 ") or len(records)!=len(test):
    raise ValueError("incomplete adaptive history")
  times=[0.,0.]
  tokens=0
  changes=[]
  for (pos,sent,accepted,_),(p,s,k,a,uncertain) in zip(test,records):
    if (pos,sent,accepted)!=(p,s,a) or k<accepted or (k>sent and accepted==sent) or uncertain!=int(k>sent):
      raise ValueError("adaptive history diverged")
    possible=range(sent,k+1) if uncertain else [k]
    if any(j+1 not in prices for j in possible): raise ValueError("unpriced adaptive width")
    values=[prices[j+1] for j in possible]
    times[0]+=min(values)
    times[1]+=max(values)
    tokens+=1+accepted
    if k!=sent: changes.append(dict(position=p,sent=s,proposed=k,accepted=a,unknown_cap=bool(uncertain)))
  return dict(tokens=tokens,priced_ms=times,priced_tok_s=[1000*tokens/ms for ms in reversed(times)],changes=changes)


def width_sensitivity(timeline,edge,test,feedback,policy,lineage=None,scorer=None):
  """Freeze unrelated host and draft costs; reprice only comparable target work."""
  bins=defaultdict(list)
  for r in timeline:
    if r["position"]==1: continue
    roles=r["roles_ms"]
    if abs(math.fsum(roles.values())-r["ms"])>1e-6: raise ValueError("width role partition mismatch")
    bins[r["width"]].append(roles)
  widths={s+1 for _,s,_,_ in test}
  if not widths<=bins.keys() or not {edge,edge+1}<=bins.keys():
    return {"unknown":"missing steady width"}
  keys=set().union(*(r.keys() for v in bins.values() for r in v))
  means={w:{k:statistics.mean(r.get(k,0) for r in v) for k in sorted(keys)} for w,v in bins.items()}
  split={k:means[edge+1][k]-means[edge][k] for k in sorted(keys)}
  def target(k):
    return not k.startswith("idle/") and k not in ("drafter","program wait","[exposed copies]")
  scenarios={}
  for name,keep in (("steady",lambda k:True),("target",target),("attention_experts",lambda k:k in ("attention","expert matmuls"))):
    work={w:sum(x for k,x in row.items() if keep(k)) for w,row in means.items()}
    base=sum(r["ms"] for r in timeline)
    fixed=(base-sum(work[s+1] for _,s,_,_ in test))/len(test)
    if fixed<0 and name=="steady": fixed=0
    prices={w:x+fixed for w,x in work.items()}
    if min(prices.values())<=0: raise ValueError("invalid steady price")
    scored=price_feedback(feedback,policy,test,prices)
    sent_ms=sum(prices[s+1] for _,s,_,_ in test)
    before=1000*scored["tokens"]/sent_ms
    if name=="target" and scorer:
      for basis,benefit in scorer.items():
        adjusted={w:x-benefit[w] for w,x in prices.items()}
        if min(adjusted.values())<=0: raise ValueError("scorer exceeds step")
        after=price_feedback(feedback,policy,test,adjusted)
        only=1000*scored["tokens"]/sum(adjusted[s+1] for _,s,_,_ in test)
        scenarios["combined_"+basis]=dict(scorer_only_delta_tok_s=only-before,
            delta_tok_s=[v-before for v in after["priced_tok_s"]],
            scorer_ms_after_trim=[v-u for u,v in zip(after["priced_ms"],scored["priced_ms"])], scorer_ms_before_trim=sum(benefit[s+1] for _,s,_,_ in test),
            gap_ms=adjusted[edge+1]-adjusted[edge])
    scenarios[name]=dict(prices_ms=prices,gap_ms=work[edge+1]-work[edge],baseline_ms=sent_ms,
                         delta_tok_s=[v-before for v in scored["priced_tok_s"]])
  return dict(launch_changes=width_launch_changes(lineage,timeline,edge),samples={w:len(v) for w,v in bins.items()},steady_edge_ms=split,scenarios=scenarios)


def width_launch_changes(lineage,timeline,edge):
  """Attribute target costs with physical grids. Includes first visit, unlike steady sensitivity."""
  if not lineage: return {"unknown":"need launch lineage"}
  counts=Counter(x["width"] for x in timeline)
  widths=(edge,edge+1)
  if not all(counts[w] for w in widths): return {"unknown":"missing width"}
  cost=defaultdict(Counter)
  grids=defaultdict(set)
  roles=("attention","expert matmuls")
  for r in lineage:
    w=r["ending_width"]
    if r["submit"]!="target" or w not in widths: continue
    symbol,_,grid=r["launch"].partition("|")
    for role in roles:
      if role not in r["roles"]: continue
      key=role,symbol
      cost[key][w]+=r["exclusive_ns"]*r["roles"][role]/sum(r["roles"].values())/counts[w]/1e3
      grids[key,w].add(grid)
  for w in widths:
    for role in roles:
      expected=sum(x["roles_ms"].get(role,0) for x in timeline if x["width"]==w)*1000/counts[w]
      if abs(expected-sum(c[w] for (k,_),c in cost.items() if k==role))>0.01:
        return {"unknown":f"{role} width {w} launch attribution mismatch"}
  rows=[dict(role=k[0],symbol=k[1],grids=[sorted(grids[k,w]) for w in widths],
             us_per_step=[c[w] for w in widths],delta_us=c[edge+1]-c[edge]) for k,c in cost.items()]
  return sorted(rows,key=lambda r:-abs(r["delta_us"]))


def scorer_prices(cycle,programs):
  """Transfer captured per-launch estimates to bound graphs once per physical width."""
  prices={k:{} for k in ("minimum","median")}
  visits=Counter(r["width"] for r in cycle["passes"]["timeline"])
  launches=Counter()
  for r in cycle["lineage"]:
    if r["submit"]=="target" and r.get("node") and r.get("rule"):
      launches[r["ending_width"],int(r["node"].rsplit(":",1)[1]),r["rule"].split()[0]]+=r["count"]
  for p in programs:
    w=p["width"]
    if not cycle.get("recording_sha256") or p["recording_sha256"]!=cycle["recording_sha256"]:
      raise ValueError("wrong scorer graph recording")
    if w in prices["median"] or w not in visits: raise ValueError("unexpected scorer width")
    graphs={g["sig"]:{} for g in p["graphs"]}
    for b in p["pooled_schedules"]["bindings"]:
      sites=graphs[b["graph"]]
      if b["score"] in sites: raise ValueError("duplicate scorer site")
      choice,=[r for r in b["choices"] if not r["range_available"]]
      lo,mid=(choice[k+"_saved_us"] for k in prices)
      if choice["shape"][0]!=w or not choice["cases"] or not 0<=lo<=mid or not math.isfinite(mid):
        raise ValueError("invalid scorer evidence")
      idx=b["score"]
      if not 0<=idx<len(p["launches"]): raise ValueError("invalid scorer site")
      node=p["launches"][idx]
      if launches[w,node["node"],node["op"]]!=visits[w]: raise ValueError("missing or repeated physical scorer node")
      sites[idx]=(lo,mid)
    values={tuple(sum(x[i] for x in sites.values())/1000 for i in range(2)) for sites in graphs.values()}
    if len(values)!=1 or not all(graphs.values()) or len({tuple(sorted(v)) for v in graphs.values()})!=1:
      raise ValueError("scorer launch coverage mismatch")
    for k,x in zip(prices,values.pop()): prices[k][w]=x
  if prices["median"].keys()!=visits.keys(): raise ValueError("missing scorer width")
  return prices


# Reuse the calibrated stopping solver from e658acaf:boltbeam/workflow/draft_cutoff.py.
def calibrate(ws):
  """a(p) as an engine table [p upper bound, rate, drafts]: P(draft j accepted | drafts before it accepted, its p), over every
  offered draft that was reached, pool-adjacent-violators so the rate never falls as p rises (no bin edge is chosen by hand)."""
  agg={}
  for w in ws:
    for j in range(min(w["sent"],w["acc"]+1)):
      a=agg.setdefault(w["p"][j],[0,0])
      a[0]+=w["acc"]>j
      a[1]+=1
  if not agg: raise ValueError("no offered draft to calibrate on")
  bl=[]
  for x in sorted(agg):
    bl.append([x,x,*agg[x]])
    while len(bl)>1 and bl[-2][2]*bl[-1][3]>=bl[-1][2]*bl[-2][3]:
      b=bl.pop()
      bl[-1][1:]=[b[1],bl[-1][2]+b[2],bl[-1][3]+b[3]]
  return [[float(f"{(a[1]+b[0])/2:.6g}") if b else 1.0,a[2]/a[3],a[3]] for a,b in zip(bl,bl[1:]+[None])]


def rate(table,v,delta=0.): return min(1.,next((r for u,r,_ in table if v<u),table[-1][1])+delta)


def cum(table,w,delta=0.):
  """q_k, k = 1..len(p): the chance the first k drafts are all accepted (a(p) + delta, capped at 1)."""
  return list(itertools.accumulate((rate(table,v,delta) for v in w["p"]),lambda x,y:x*y))


def choose(q,lengths,price,lam,cap):
  fit=[n for n in lengths if n<=min(cap,len(q))]
  return max(fit,key=lambda n:(sum(q[:n])-lam*price[n+1],-n)) if fit else cap


def solve(ws,table,lengths,price,delta=0.):
  """(lam, drafts a window): Dinkelbach on the model's expected tokens, from lam = 0 (longest) to the fixed point."""
  qs,lam=[cum(table,w,delta) for w in ws],0.
  for _ in range(200):
    ns=[choose(q,lengths,price,lam,w["sent"]) for q,w in zip(qs,ws)]
    new=sum(1+sum(q[:n]) for q,n in zip(qs,ns))/sum(price[n+1] for n in ns)
    if abs(new-lam)<1e-12: break
    lam=new
  return lam,ns


def _position_caps(fit,prices,evaluate):
  """One fixed cap by position survival. Never infer outcomes beyond an offered prefix."""
  slots=[]

  for j in range(1,max(s for _,s,_,_ in fit)+1):
    reached=sum(s>=j and a>=j-1 for _,s,a,_ in fit)
    accepted=sum(a>=j for _,_,a,_ in fit)
    if not reached: break
    offered=sum(s>=j for _,s,_,_ in fit)
    slots.append(dict(position=j,offered=offered,reached=reached,accepted=accepted,survival=accepted/offered))
  # Price the train mix after clipping each offer, rather than billing every step at the cap.
  grid=[]
  for width in sorted(prices):
    if width-1>len(slots): continue
    chosen=Counter(min(width-1,s) for _,s,_,_ in fit)
    ms=sum(count*prices[k+1] for k,count in chosen.items())
    # Exact clipped prefixes on train. Offers are selective, so multiplying marginal rates biases long prefixes.
    tokens=len(fit)+sum(r["accepted"] for r in slots[:width-1])
    grid.append(dict(cap=width-1,expected_tok_ms=tokens/ms))
  if not grid or max(prices)-1>len(slots):
    return dict(slots=slots,grid=grid,unknown="training turns lack reached positions for all priced widths")
  best=max(grid,key=lambda x:x["expected_tok_ms"])
  return dict(slots=slots,grid=grid,**best,held_out=evaluate(lambda s,p:min(s,best["cap"])))


def held_out_lengths(fit,priced,prices,edge,cut):
  train=[dict(sent=s,acc=a,p=p[:s]) for _,s,a,p in fit]
  table=calibrate(train)
  lengths=sorted(w-1 for w in prices)
  lam,_=solve(train,table,lengths,prices)
  bounds=[min(r[0] for r in priced),max(r[0] for r in priced)]
  fields=[*bounds,lam,len(prices),*(v for w in sorted(prices) for v in (w,prices[w])),*(v for u,r,_ in table for v in (u,r))]
  offline_rule="v1,"+",".join(map(str,fields))
  def evaluate(policy):
    ms=tokens=changed=lost=0
    for _,s,a,p in priced:
      k=policy(s,p[:s])
      if not 0<=k<=s: raise ValueError("unobserved proposal")
      changed+=int(k!=s)
      lost+=max(0,a-k)
      tokens+=1+min(a,k)
      ms+=prices[k+1]
    return dict(changed=changed,lost=lost,tokens=tokens,ms=ms,priced_tok_s=tokens*1000/ms)
  return dict(offline_rule=offline_rule,training_bins=len(table),training_tok_ms=lam,
              by_position=_position_caps(fit,prices,evaluate),
              served=evaluate(lambda s,p:s),
              edge=evaluate(lambda s,p:edge-1 if s>=edge and prices[edge]<prices[s+1] and math.prod(p[:edge])<cut else s),
              adjacent=evaluate(lambda s,p:edge-1 if s==edge and prices[edge]<prices[s+1] and math.prod(p)<cut else s),
              calibrated=evaluate(lambda s,p:choose(cum(table,dict(p=p)),lengths,prices,lam,s)))


def guarded_edge(train,test,prices,edge):
  """Fit only on train. Price a shorter verification if no training success crosses the cut."""
  if edge<2 or edge not in prices or not all(w in prices and prices[w]>prices[edge] for w in range(edge+1,max(prices)+1)):
    return dict(unknown="no monotonic price boundary")
  points=[(math.prod(p[:edge]),a>=edge) for _,s,a,p in train if s>=edge]
  positive=min((q for q,yes in points if yes),default=None)
  if positive is None: return dict(unknown="no successful training crossing")
  below=max((q for q,_ in points if q<positive-2e-6*edge),default=None)
  if below is None: return dict(unknown="no separable training prefix")
  cut=(below+positive)/2
  outcome=held_out_lengths(train,test,prices,edge,cut)
  return dict(width=edge,max_width=max(prices),cut=cut,policy=f"{edge},{max(prices)},{cut:.17g}",
              support=sum(q<cut for q,_ in points),served=outcome["served"],trim=outcome["edge"])


def price_band_policy(trim,turns,live,adjacent=False):
  """Apply a measured width boundary only in its priced live-session depth band."""
  if not trim.get("transfer"): raise ValueError("no transferable width boundary")
  edge,last,cut=trim["transfer"].split(",")
  if adjacent: last=str(int(edge)+1)
  ctx=live["context"]
  bands=[(r["lo"],ctx if r["hi"] is None else r["hi"]) for r in live["bands"]]
  if not bands or bands[0][0]!=0 or bands[-1][1]!=ctx or any(a>=b for a,b in bands) or any(x[1]!=y[0] for x,y in zip(bands,bands[1:])):
    raise ValueError("invalid price bands")
  matches=[(lo,hi) for lo,hi in bands if turns and all(lo<=t["prompt_tokens"] and t["prompt_tokens"]+t["predicted_n"]<=hi for t in turns)]
  if len(matches)!=1: raise ValueError("draft sample crosses price bands")
  lo,hi=matches[0]
  return f"{edge},{last},{lo},{hi-1},{cut}"


def pool_length_folds(folds):
  """Same priced steps in every arm. Charge lost yield before allowing any extra selector cost."""
  steps=sum(f["baseline"]["steps"] for f in folds)
  if not steps: raise ValueError("empty priced sample")
  rows=[f["target_cost"] for f in folds]
  def total(key):
    picks=[r[key] for r in rows]
    tokens=sum(p["tokens"] for p in picks)
    ms=sum(p["ms"] for p in picks)
    return dict(tokens=tokens,ms=ms,priced_tok_s=1000*tokens/ms,changed=sum(p["changed"] for p in picks))
  base=total("served")
  result=dict(steps=steps,excluded=sum(f["excluded"] for f in folds),served=base)
  for key in ("edge","adjacent","calibrated"):
    row=total(key)
    budget=base["ms"]*row["tokens"]/base["tokens"]-row["ms"]
    result[key]=dict(**row,delta_tok_s=row["priced_tok_s"]-base["priced_tok_s"],
        lost_tokens=base["tokens"]-row["tokens"],break_even_overhead_us_step=1000*budget/steps,
        slower_turns=[f["turn"] for f,r in zip(folds,rows) if r[key]["tokens"]*r["served"]["ms"]<r["served"]["tokens"]*r[key]["ms"]])
  return result
