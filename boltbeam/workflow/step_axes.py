"""The step's axes beside its kernel classes (session map record key `axes`, per window; docs/session-map.md "Step axes"),
and a prediction for a candidate configuration from a measured base (boltbeam.step_predict.v1).

    widths     a verify pass's width (tokens in the batch) from the engine's width row (data/step_axes.json: a kernel that
               runs one grid row per token). rows_by_role: the same reading for every pass, verify, draft and catch-up
               apart (U: no launch of the width row in the pass), passes a step, share and busy ms a pass per width. Per width: verifies, share, busy ms a verify (the union of its launches),
               launches a verify, each kernel-list entry's launches a verify, and the share of verify-to-verify width changes.
    coverage   per entry, the share of each width's verifies it fired in. The own width is the one where the most entries
               fire. At a width where fewer fire, their cost a step (estimate) = (time a verify of the kernels launched more
               often there than at the own width: the engine's own kernels in the entries' place) - (theirs plus the
               missing entries' at the own width), scaled by that width's busy/summed ratio, x its verifies a step.
    passes     draft, catch-up and verify passes a step (time_budget.pass_roles) and busy ms a pass. A step is the engine's
               decode step (tokens - accepted); a turn's first forward runs before its first counted step, so passes in the
               window over steps reads a little above the per-step count on short turns.
    churn      the vendor's CUDA-graph churn calls (instantiate, destroy, capture, update, launches outside a replay) a step
               and their traced call ms a step: counted, never timed untraced here.
    slots      from a server log (engine row `log`): graph slots lost (width, MiB) and the last graphs-reused count.
    predict    base (a map's axes + a measured untraced step) and a change described as data (width mix, the widths its
               entries cover, passes, graph reuse) -> ms a step and tok/s, each term measured / derived / estimate /
               unknown. An unknown term makes the step unknown (with an "at least" bound only when every unknown term
               can only add time).
Engine-blind: an engine or vendor is a key into data/step_axes.json; nothing here names a kernel, model or GPU."""
from __future__ import annotations

import bisect, collections, json, pathlib, re
from typing import Any

from boltbeam.collectors import time_budget as tb
from boltbeam.collectors.time_budget import step_axes_row as engine_row
from boltbeam.workflow.context_audit import derived, measured, unknown

ROWS = json.loads((pathlib.Path(__file__).resolve().parents[1] / "data" / "step_axes.json").read_text())
SCHEMA = "boltbeam.step_predict.v1"
BASE_SCHEMA = "boltbeam.step_base.v1"
GROWS = 0.5  # launches a verify: a fixed graph launches a kernel a whole number of times a verify, so a change of one launch clears half of one


def estimate(value:Any, formula:str, test:str, **kw) -> dict[str, Any]:
  return {"value": value, "label": "estimate", "formula": formula, "test": test, **kw}


def width_of(names_grids:list[tuple[str, Any]], row:dict[str, Any] | None) -> int | None:
  """A pass's width (the width row's grid_axes [per-head, 2-D]): the most common per-head value above 1 when a launch has one,
  else the smallest 2-D value (a one-token per-head norm reads its heads there) (None: no row or no launch)."""
  if not row:
    return None
  pat, (h, r) = re.compile(row["kernel"]), row["grid_axes"]
  gs = [gr for n, gr in names_grids if gr and pat.search(n)]
  hy = [gr[h] for gr in gs if gr[h] > 1]
  return collections.Counter(hy).most_common(1)[0][0] if hy else min((gr[r] for gr in gs), default=None)


def window(tl:tb.Timeline, wins:list[tuple[int, int]], roles:list[str], passes:list[int], steps:int, gen:list[tuple[re.Pattern, str]],
           engine:str | list[str] | None, vendor:str | None) -> dict[str, Any]:
  """One traced window's axes (see the module). wins: its decode windows; roles, passes: time_budget.pass_roles of tl.kernels;
  gen: (pattern, entry id) of the installed kernel list's launches."""
  wrow, src = engine_row(engine).get("width"), f"{pathlib.Path(tl.source).name}: decode windows, {steps} steps, traced"
  if not steps or not tl.kernels:
    return {"refused": "no decode step in the window"}
  st = sorted(wins)
  starts = [a for a, _ in st]
  inside = lambda s: (i := bisect.bisect_right(starts, s) - 1) >= 0 and s < st[i][1]  # noqa: E731
  by: dict[int, list[int]] = collections.defaultdict(list)
  for j, k in enumerate(tl.kernels):
    if inside(k[0]):
      by[passes[j]].append(j)
  ent = {}
  pas = {r: {"n": 0, "busy": 0.0} for r in ("verify", "draft", "catch-up")}
  mix: dict[str, dict[str, list]] = {r: {} for r in pas}   # rows a pass (the width row's reading) per role: verify, draft and catch-up apart
  W: dict[int, dict[str, Any]] = {}
  seq = []
  for p in sorted(by):
    js, role = by[p], roles[by[p][0]]
    busy = tb.length(tb.union((tl.kernels[j][0], tl.kernels[j][1]) for j in js)) / 1e6
    pas[role]["n"] += 1
    pas[role]["busy"] += busy
    w = width_of([(tl.kernels[j][2], tl.grids[j] if tl.grids else None) for j in js], wrow)
    rw = mix[role].setdefault("U" if w is None else str(w), [0, 0.0])
    rw[0], rw[1] = rw[0] + 1, rw[1] + busy
    if role != "verify" or w is None:
      continue
    seq.append(w)
    x = W.setdefault(w, {"n": 0, "busy": 0.0, "sum": 0.0, "launches": 0, "names": collections.Counter(), "ns": collections.Counter(), "fired": collections.Counter(),
                         "entry_launches": collections.Counter()})
    x["n"] += 1
    x["busy"] += busy
    x["launches"] += len(js)
    seen = set()
    for j in js:
      s, e, name, _ = tl.kernels[j]
      x["sum"] += (e - s) / 1e6
      if (m := ent.get(name, False)) is False:
        m = ent[name] = next((i for r, i in gen if r.search(name)), None)
      if m:
        x["entry_launches"][m] += 1
        seen.add(m)
      x["names"][m or name] += 1
      x["ns"][m or name] += e - s
    x["fired"].update(seen)
  nv = sum(x["n"] for x in W.values())
  out = {"source": src, "steps": steps, "widths": {}, "coverage": [], "coverage_cost_ms": None,"verify_widths":seq,
         "passes": {r: {"a_step": measured(v["n"] / steps, src), "busy_ms": measured(v["busy"] / v["n"], src) if v["n"] else unknown("a pass of this kind in the window")}
                    for r, v in pas.items()},
         "rows_by_role": {r: {w: {"a_step": measured(n / steps, src), "share": measured(n / sum(x[0] for x in m.values()), src), "busy_ms": measured(b / n, src)}
                              for w, (n, b) in sorted(m.items(), key=lambda kv: (kv[0] == "U", int(kv[0]) if kv[0] != "U" else 0))} for r, m in mix.items()},
         "width_changes": derived(sum(a != b for a, b in zip(seq, seq[1:])) / max(1, len(seq) - 1), "verifies whose width differs from the previous verify's, a verify", "widths in pass order"),
         "churn": churn(tl, st, steps, vendor)}
  if not W:
    out["widths_refused"] = "no width row for the engine, or its kernel never ran in a verify pass" if wrow else "the engine has no width row (data/step_axes.json)"
    return out
  own = max(W, key=lambda w: (len(W[w]["fired"]), W[w]["n"]))
  for w, x in sorted(W.items()):
    out["widths"][str(w)] = {"verifies": measured(x["n"] / steps, src), "share": measured(x["n"] / nv, src), "busy_ms": measured(x["busy"] / x["n"], src),
                             "launches": measured(x["launches"] / x["n"], src), "entries": {m: c / x["n"] for m, c in sorted(x["entry_launches"].items())},
                             "covered": set(W[own]["fired"]) <= set(x["fired"])}
  for m in sorted({m for x in W.values() for m in x["fired"]}):
    fired = {str(w): x["fired"][m] / x["n"] for w, x in sorted(W.items())}
    out["coverage"].append({"entry": m, "fired_share": fired, "widths": [w for w, s in fired.items() if s > 0]})
  costs, o = {}, W[own]
  for w, x in sorted(W.items()):
    if w == own or out["widths"][str(w)]["covered"]:
      continue
    rate = lambda c, n: c["names"][n] / c["n"]  # noqa: E731
    moved = [n for n in set(x["names"]) | set(o["names"]) if n not in o["fired"] and n not in x["fired"] and abs(rate(x, n) - rate(o, n)) > GROWS]
    grow = [n for n in moved if rate(x, n) > rate(o, n)]
    gone = [m for m in o["fired"] if m not in x["fired"]]
    stock = sum(x["ns"][n] for n in moved) / x["n"] / 1e6
    there = (sum(o["ns"][n] for n in moved) + sum(o["ns"][m] for m in gone)) / o["n"] / 1e6
    per = (stock - there) * x["busy"] / x["sum"] if x["sum"] else 0.0
    costs[str(w)] = estimate(per, "(launch time a verify of the kernels whose launch count differs from the own width's) - (theirs + the missing entries' at "
                             "the own width), x this width's busy / summed launch time; an engine that picks other kernels by width counts that change too (an upper side)", f"the entries generated for width {w}: a region timer per entry, then a traced window",
                             per_verify_ms=per, ms_a_step=per * x["n"] / steps, own_width=own, missing=sorted(gone), in_place=sorted(grow)[:8])
  out["coverage_cost_ms"] = {"own_width": own, "widths": costs, "ms_a_step": estimate(sum(c["ms_a_step"] for c in costs.values()), "sum over widths of the cost a step",
                                                                                     "the entries generated for every width the window ran")}
  return out


def churn(tl:tb.Timeline, wins:list[tuple[int, int]], steps:int, vendor:str | None) -> dict[str, Any]:
  """The vendor's graph churn calls started in the windows: count and traced call ms a step per kind."""
  rows = ((ROWS["vendors"].get(vendor or "") or {}).get("churn") or {})
  if not rows:
    return {"refused": f"no churn rows for vendor {vendor} (data/step_axes.json)"}
  cs, pats, acc = [c[0] for c in tl.calls], {k: re.compile(p) for k, p in rows.items()}, collections.defaultdict(lambda: [0, 0.0])
  for a, b in wins:
    for s, e, n in tl.calls[bisect.bisect_left(cs, a):bisect.bisect_left(cs, b)]:
      for k, p in pats.items():
        if p.search(n):
          acc[k][0] += 1
          acc[k][1] += (e - s) / 1e6
  src = f"{pathlib.Path(tl.source).name}: host API calls in the decode windows, traced (call time is inflated by the tracer)"
  return {k: {"a_step": measured(acc[k][0] / steps, src), "traced_ms": measured(acc[k][1] / steps, src)} for k in rows}


def slots(text:str, engine:str | list[str] | None) -> dict[str, Any]:
  """A server log's graph-slot lines (engine row `log`): slots lost (width, MiB at the failed allocation) and the last
  cumulative graphs-reused count."""
  row = engine_row(engine).get("log") or {}
  if not row.get("slot_lost") or not row.get("graphs_reused"):   # a log row may hold other lines only (Basalt: done, engine_request)
    return {"refused": "the engine has no graph-slot log rows (data/step_axes.json log.slot_lost / graphs_reused)"}
  lost = {int(m["width"]): float(m["mib"]) for m in re.finditer(row["slot_lost"], text)}
  reused = [int(m["n"]) for m in re.finditer(row["graphs_reused"], text)]
  return {"lost": [{"width": w, "mib": mib} for w, mib in sorted(lost.items())], "graphs_reused": reused[-1] if reused else None}


def entry_widths(manifest:dict[str, Any] | None, engine:str | list[str] | None) -> dict[str, int | None]:
  """Each kernel-list entry's width from its match key (engine row token_axis on its first op): None when the key does
  not fix it (no row for the op, or an open dimension)."""
  ax, out = engine_row(engine).get("token_axis") or {}, {}
  for e in (manifest or {}).get("entries") or []:
    op = (e.get("match") or {}).get("ops", [{}])[0]
    path = ax.get(op.get("op"), ax.get("default"))
    try:
      v = op[path[0]]
      for i in path[1:]:
        v = v[i] if i < len(v) else 1
    except (KeyError, IndexError, TypeError):
      v = None
    out[e["id"]] = v if isinstance(v, int) and v > 0 else None
  return out


# --- predict ------------------------------------------------------------------------------------------------------

def base_from_map(rec:dict[str, Any], step_ms:dict[str, Any], tokens_per_step:dict[str, Any], rebuild_ms:dict[str, Any] | None = None,
                  not_reused:dict[str, Any] | None = None) -> dict[str, Any]:
  """A prediction base from a session map record: its windows' axes weighted by the session's steps nearest each window
  (record session.bands), plus the measured untraced step, tokens a step and the graph-rebuild cost a change pays."""
  band = {w: b["decode_steps"]["value"] for w, b in rec["session"]["bands"].items()}
  ax = [(x["window"], x["axes"]) for x in rec["windows"] if (x.get("axes") or {}).get("widths")]
  if not ax:
    raise ValueError("the map has no window with verify widths (axes): re-run session-map on this code with the engine's width row")
  tot = sum(band[w] for w, _ in ax)
  mean = lambda get: sum(band[w] * get(a) for w, a in ax) / tot  # noqa: E731
  src = f"session map {rec.get('name') or ''}: windows {', '.join(w for w, _ in ax)} weighted by the session's steps nearest each"
  widths = {}
  for k in sorted({k for _, a in ax for k in a["widths"]}, key=int):
    have = [(w, a["widths"][k]) for w, a in ax if k in a["widths"]]
    t = sum(band[w] for w, _ in have)
    cc = [(w, ((a.get("coverage_cost_ms") or {}).get("widths") or {}).get(k)) for w, a in ax if k in a["widths"]]
    widths[k] = {"busy_ms": derived(sum(band[w] * x["busy_ms"]["value"] for w, x in have) / t, "busy ms a verify, mean over windows by session steps", src),
                 "share": sum(band[w] * x["share"]["value"] for w, x in have) / tot, "covered": all(x["covered"] for _, x in have),
                 **({"coverage_cost_ms": estimate(sum(band[w] * c["per_verify_ms"] for w, c in cc) / t, cc[0][1]["formula"], cc[0][1]["test"])} if all(c for _, c in cc) else {})}
  ch = lambda k: mean(lambda a: a["churn"][k]["a_step"]["value"]) if all(k in a["churn"] for _, a in ax) else None  # noqa: E731
  return {"schema": BASE_SCHEMA, "source": src, "step_ms": step_ms, "tokens_per_step": tokens_per_step,
          "verifies_a_step": derived(mean(lambda a: sum(x["verifies"]["value"] for x in a["widths"].values())), "verify passes with a width a step", src), "widths": widths,
          "passes": {r: {"a_step": derived(mean(lambda a: a["passes"][r]["a_step"]["value"]), "passes a step", src), "busy_ms": per_pass(ax, band, r, src)} for r in ("draft", "catch-up")},
          "graph": {"rebuild_ms": rebuild_ms or unknown("host ms of one graph rebuild with the GPU idle (host marks around build + alloc)"),
                    "not_reused_share": not_reused or unknown("1 - graphs reused / decode steps (the server log)"),
                    "instantiate_a_step": derived(ch("instantiate"), "graph instantiates a step (traced count)", src) if ch("instantiate") is not None else unknown("a traced window")}}


def per_pass(ax:list[tuple[str, dict[str, Any]]], band:dict[str, float], role:str, src:str) -> dict[str, Any]:
  """Busy ms a pass over the windows that ran one, each weighted by its passes in the session (band steps x passes a step)."""
  have = [(band[w] * a["passes"][role]["a_step"]["value"], a["passes"][role]["busy_ms"]["value"]) for w, a in ax if a["passes"][role]["busy_ms"]["value"] is not None]
  n = sum(k for k, _ in have)
  return derived(sum(k * v for k, v in have) / n, "busy ms a pass, mean over windows by their passes", src) if n else unknown(f"a {role} pass in a traced window")


def weakest(*xs:Any) -> str:
  """The term's label from its inputs': derived when every input is measured or derived, else estimate."""
  return "derived" if all((x.get("label") if isinstance(x, dict) else "derived") in ("measured", "derived") for x in xs) else "estimate"


def _v(x:Any) -> float | None:
  return x.get("value") if isinstance(x, dict) else x


def _term(name:str, value:float | None, label:str, how:str, sign:str = "any", test:str | None = None) -> dict[str, Any]:
  return {"term": name, "ms": value, "label": label if value is not None else "unknown", "how": how, "sign": sign, **({"test": test} if value is None else {})}


def verify_term(base:dict[str, Any], change:dict[str, Any]) -> dict[str, Any]:
  """(verifies a step x the change's width mix x each width's ms a verify) - the base's. A width's ms: a measured row of
  the same coverage (the change's own rows first); a covered width with only an uncovered row: that row less its coverage
  cost (estimate); else unknown."""
  rows = {**base["widths"], **((change.get("rows") or {}).get("widths") or {})}
  cover = {str(w) for w in change.get("entry_widths") or []}
  mix = {str(k): _v(v) for k, v in (change.get("width_mix") or {}).items()}
  labels = {weakest(*(change.get("width_mix") or {}).values(), change.get("width_mix_label") or {"label": "measured"}, change.get("verifies_a_step"))}
  if not mix:
    return _term("verify widths", None, "unknown", "the change gives no width mix", test="the candidate's width mix (a draft-acceptance count)")
  s = sum(mix.values())
  have, missing = 0.0, []
  for w, p in mix.items():
    r = rows.get(w)
    if r and r["covered"] == (w in cover):
      have += p / s * _v(r["busy_ms"])
      labels.add(weakest(r["busy_ms"]))
    elif r and w in cover and _v(r.get("coverage_cost_ms")) is not None:
      have += p / s * (_v(r["busy_ms"]) - _v(r["coverage_cost_ms"]))
      labels.add("estimate")
    else:
      missing.append(w)
  vs = _v(change.get("verifies_a_step")) if _v(change.get("verifies_a_step")) is not None else _v(base["verifies_a_step"])
  now = _v(base["verifies_a_step"]) * sum(r["share"] * _v(r["busy_ms"]) for r in base["widths"].values())
  how = f"verifies a step x sum of mix x ms a verify, less the base's {now:.3f}; entries cover widths {sorted(cover) or 'none'}"
  if missing:
    return _term("verify widths", None, "unknown", how + f"; no row for width {', '.join(missing)} ({sum(mix[w] for w in missing) / s:.0%} of verifies) "
                 f"at the change's coverage", test=f"busy ms a verify at width {', '.join(missing)} with the change's kernel list (a count-only traced window, "
                 "or a pinned-width profile of 20 decodes)")
  lab = "estimate" if "estimate" in labels else "derived"
  return _term("verify widths", vs * have - now, lab, how)


def pass_term(base:dict[str, Any], change:dict[str, Any], role:str) -> dict[str, Any]:
  """(the change's passes a step - the base's) x busy ms a pass (the change's own row, else the base's)."""
  c = ((change.get("passes") or {}).get(role)) or {}
  b = base["passes"][role]
  if _v(c.get("a_step")) is None:
    return _term(f"{role} passes", None, "unknown", f"the change gives no {role} passes a step", test=f"{role} passes a step on the candidate (an acceptance count or a traced window)")
  ms = c["busy_ms"] if "busy_ms" in c else b["busy_ms"]
  if _v(ms) is None or _v(b["busy_ms"]) is None:
    return _term(f"{role} passes", None, "unknown", f"no busy ms a {role} pass", test=f"a traced window with {role} passes")
  lab = weakest(c["a_step"], ms, b["a_step"], b["busy_ms"]) if "busy_ms" in c else "estimate"
  return _term(f"{role} passes", _v(c["a_step"]) * _v(ms) - _v(b["a_step"]) * _v(b["busy_ms"]), lab,
               f"({_v(c['a_step']):.3f} x {_v(ms):.3f}) - ({_v(b['a_step']):.3f} x {_v(b['busy_ms']):.3f}) ms" + ("; busy a pass taken from the base (it holds if the pass does not change)" if "busy_ms" not in c else ""))


def rebuild_term(base:dict[str, Any], change:dict[str, Any]) -> dict[str, Any]:
  """(graphs not reused a step, change - base) x one rebuild's host ms. The change's share: given (a server log), else
  the width-change share without slots, else with slots the lost widths' mix x (1 - their mix); slots with unknown loss:
  unknown, at least 0."""
  g, bg = change.get("graph") or {}, base["graph"]
  ms, b0 = _v(bg.get("rebuild_ms")), _v(bg.get("not_reused_share"))
  mix = {str(k): _v(v) for k, v in (change.get("width_mix") or {}).items()}
  mix = {k: v / sum(mix.values()) for k, v in mix.items()} if mix else {}
  vs = _v(change.get("verifies_a_step")) if _v(change.get("verifies_a_step")) is not None else _v(base["verifies_a_step"])
  if _v(g.get("not_reused_share")) is not None:
    share, how = _v(g["not_reused_share"]), "the change's graphs not reused (measured)"
  elif not g.get("slots"):
    wc = _v(g.get("width_changes"))
    share, how = None if wc is None else wc * vs, "width changes a verify x verifies a step: one graph for every width"
  elif g["slots"].get("lost") is None:
    share, how = None, "slots per width, how many fit in memory unknown"
  else:
    lost = [str(w) for w in g["slots"]["lost"]]
    share, how = sum(mix.get(w, 0.0) * (1 - mix.get(w, 0.0)) for w in lost) * vs + (b0 or 0.0), f"slots per width, widths {lost or 'none'} lost: their mix x (1 - mix) x verifies a step, + the base's"
  if share is None or ms is None or b0 is None:
    up = (g.get("slots") or {}).get("lost", 0) is None or (share is not None and b0 is not None and share >= b0)  # slots can only lose widths: never fewer rebuilds than the base
    return _term("graph rebuilds", None, "unknown", how, ">=0" if up else "any", "graphs reused on the candidate (server log) and one rebuild's host ms")
  return _term("graph rebuilds", (share - b0) * ms, "derived" if "measured" in how else "estimate", f"({share:.3f} - {b0:.3f}) x {ms:.2f} ms: {how}")


def churn_term(base:dict[str, Any], change:dict[str, Any]) -> dict[str, Any]:
  """(CUDA graph instantiates a step, change - base) x one instantiate's untraced ms (with its destroy and capture)."""
  g, bg = change.get("graph") or {}, base["graph"]
  n, b0 = _v(g.get("instantiate_a_step")), _v(bg.get("instantiate_a_step"))
  ms = _v(g["instantiate_ms"]) if "instantiate_ms" in g else _v(bg.get("instantiate_ms"))
  if None in (n, b0, ms):
    wc = _v(g.get("width_changes"))  # one graph for every width: each width change re-instantiates, so at least width changes a step
    low = n if n is not None else wc if not g.get("slots") and wc is not None else None
    sign = "any" if low is None or b0 is None else ">=0" if low >= b0 else "any"
    return _term("graph churn", None, "unknown", f"instantiates a step {n if n is not None else 'U'} vs base {b0:.3f}" if b0 is not None else "instantiates a step",
                 sign, "an untraced count of graph executables built a step on the candidate (the engine's graph statistics) and one instantiate + destroy + capture's untraced ms")
  return _term("graph churn", (n - b0) * ms, "estimate", f"({n:.3f} - {b0:.3f}) x {ms:.3f} ms")


def predict(base:dict[str, Any], change:dict[str, Any]) -> dict[str, Any]:
  """ms a step and tok/s for the change (see the module)."""
  terms = [verify_term(base, change), pass_term(base, change, "draft"), pass_term(base, change, "catch-up"), rebuild_term(base, change), churn_term(base, change)]
  typed = [{**_term(x["term"], _v(x["ms"]), x.get("label", "estimate"), x.get("how", "given by the change"), x.get("sign", "any"), x.get("test")),
            "cites": x.get("cites"), "untested": not cited(x.get("cites"))} for x in change.get("terms") or []]
  terms += typed
  b, tok = _v(base["step_ms"]), _v(change.get("tokens_per_step"))
  known = b + sum(t["ms"] for t in terms if t["ms"] is not None)
  unk = [t for t in terms if t["ms"] is None]
  bound = bool(unk) and all(t["sign"] == ">=0" for t in unk)
  step = None if unk else known
  held = [t["term"] for t in typed if t["untested"]]   # gate 12: a typed term with no search/expected key or measured row gives no tok/s
  tok_ok = tok is not None and not held
  return {"schema": SCHEMA, "name": change.get("name"), "base_ms": base["step_ms"], "tokens_per_step": tok, "terms": terms,
          "step_ms": step, "tok_s": tok / step * 1e3 if step is not None and tok_ok else None, "known_ms": known,
          "at_least_ms": known if bound else None, "at_most_tok_s": tok / known * 1e3 if bound and tok_ok else None,
          "verdict": ("predicted" if step is not None else "unknown: " + "; ".join(t["term"] for t in unk)) + ("" if tok is not None else "; tok/s unknown: the change gives no tokens a step")
          + (f"; tok/s withheld: untested typed term {', '.join(held)} (cite a search/expected key or a measured realization row)" if held else "")}


def cited(c:Any) -> bool:
  """A typed term's citation holds: a realization row id in data/realization.json `rows`, or a search/expected key with
  calibrating rows (E)."""
  from boltbeam.search import expected as ex
  if isinstance(c, str):
    return any(r["id"] == c for r in ex.record().get("rows") or [])
  return isinstance(c, dict) and ex.factor(c)["label"] == "E"


def check(pred:dict[str, Any], low:float, high:float) -> str:
  """A prediction against a measured interval (ms a step): inside, outside, or for an unknown its bound's agreement."""
  if pred["step_ms"] is not None:
    return "inside" if low <= pred["step_ms"] <= high else "outside"
  if pred["at_least_ms"] is not None:
    return "bound holds" if pred["at_least_ms"] <= high else "bound refuted"
  return "unknown"


def lines(pred:dict[str, Any]) -> list[str]:
  f = lambda x: "U" if x is None else f"{x:+.3f}"  # noqa: E731
  out = [f"step predict {pred['name'] or ''}: base {_v(pred['base_ms']):.3f} ms a step ({pred['base_ms'].get('source') or pred['base_ms'].get('label')}), "
         f"{'U' if pred['tokens_per_step'] is None else format(pred['tokens_per_step'], '.3f')} tokens a step"]
  out += [f"  {t['term']:<16} {f(t['ms'])} ms {t['label'][0].upper()}{' untested' if t.get('untested') else ''}  {t['how']}" + (f"  test: {t['test']}" if t.get("test") else "")
          for t in pred["terms"]]
  if pred["step_ms"] is not None:
    out.append(f"  = {pred['step_ms']:.3f} ms a step, {'U' if pred['tok_s'] is None else format(pred['tok_s'], '.1f')} tok/s"
               + (f" ({pred['verdict'].split('; ', 1)[1]})" if "withheld" in pred["verdict"] else ""))
  else:
    out.append(f"  = {pred['verdict']}" + (f"; at least {pred['at_least_ms']:.3f} ms a step (at most {'U' if pred['at_most_tok_s'] is None else format(pred['at_most_tok_s'], '.1f')} tok/s)" if pred["at_least_ms"] is not None else
                                          f"; known terms sum to {pred['known_ms']:.3f} ms, no bound (an unknown term can go either way)"))
  return out
