"""The session map: for a traced session, per kernel class and phase, one decode step's and one prefill turn's time now,
the floor, the reference ceiling, the gap in session seconds and whether the search can express the class
(boltbeam.session_map.v1; docs/session-map.md).

    captures    nsys sqlite exports, each a window of the session's turns (the driver tagged them), read once.
    turns       the session record's (collectors/replay.llama_turns): each turn's span on the host clock and the engine's
                own prompt and decode times place its prefill and decode windows (time_budget.turn_windows).
    decode      the kernel ledger over each window's decode windows joined (kernel_ledger.read with turns): its steps,
                rows, joins, bytes and coverage; rows roll up into classes (data/kernel_registry.json). Host idle per step
                is every gap in the decode windows, attributed by the call in flight (time_budget.attribute_gaps).
    prefill     each turn's prefill window: launches and copies in start order, each counting what it adds to the union
                (first-started wins); the target's launches on the stream with the most, the draft head's on the others
                (the engine's prefill_phase row); passes = the target's launches of its most launched attention kernel /
                the header's attention layers (a pass runs each attention layer once).
    floor       decode: the ledger's limits (bytes / measured bandwidth; derived, or estimated for experts and attention);
                a row with no bytes adds 0 (a lower bound), so that class's gap is an upper bound (gap_known false). Prefill (an estimate): per pass, the larger of the class's header bytes read
                once / bandwidth and its work (2 x K x N x tokens, experts at experts_used) / the measured matrix rate;
                a class that reads no weight (NO_WEIGHTS) 0, a lower bound; attention, indexer, recurrent unknown.
    reference   a measured row only (--reference: another engine's trace of the session, a microbench): its time, or a
                measured rate (GB/s) on the class's bytes. Anything else is unknown, with its test.
    gap         (now - floor) x the session's steps (decode) or turns (prefill), each turn at the nearest window by depth;
                reachable = (now - reference) the same way, never below 0.
    express     per class, the ledger's coverage (search_can_propose by row, time-weighted), its largest missing pieces,
                and the kernels an installed manifest already puts in place (generated).
    coverage    unattributed = the time in the classes data/kernel_registry.json lists as unattributed; the record fails when
                it is above UNATTRIBUTED_MAX_PCT of the step (the design's refuting line).
    axes        per window (workflow/step_axes.py): verify widths (mix, busy ms a verify, each kernel-list entry's launches a
                verify and the cost of the entries not firing at a width), draft and catch-up passes a step, CUDA graph
                churn calls a step; with a server log the graph slots lost. Critical path: per class and window the
                ledger's critical_path_ms summed (what removing the class's launches could save, an upper bound).
    audit       the per-role decode audit (record key `audit`; docs/session-map.md "The audit"): per class and window,
                the phases summed, now against a floor that counts a byte-less row's launch floor (and --floors' cited
                bytes); exposed copies and host idle as rows; the depth slope (z standard errors); shape flags whose
                thresholds are this machine's (compute units, the capture's best achieved bandwidth, one graph launch);
                the stock proof against --previous; the queue ranked by search/expected: min(gap, cp) x the factor of
                measured rows of the class's measured binding, kind of change and rung (data/realization.json `rows`),
                U (last) without one; never a factor borrowed from another key (playbook gate 12).

Engine-blind: an engine is a key into data rows; nothing here names one, a model or a GPU.
Labels: measured (source), derived (formula, inputs), estimate (formula, test), unknown (test, no value)."""
from __future__ import annotations
from boltbeam.math.numerics import INTERVAL_ATOL, PARTITION_ATOL

import bisect, os, collections, itertools, json, math, pathlib, re, statistics
from typing import Any

from boltbeam import formats
from boltbeam.core.requirements import reject_if
from boltbeam.core.policy import value
from boltbeam.collectors import replay, time_budget as tb
from boltbeam.core.canonical import sha256_file, sha256_hex, sha256_json
from boltbeam.search import expected as ex
from boltbeam.workflow import generator_coverage as gc, kernel_keys as kk, kernel_ledger as kl, step_axes, step_identity
from boltbeam.workflow.context_audit import depth_cuts, derived, measured, unknown
from boltbeam.core.refused import Refused, owner_import, owner_rows, owner_rows_sha256   # owner tooling (exp only), refused by name where absent


SCHEMA = "boltbeam.session_map.v1"
UNATTRIBUTED_MAX_PCT = 5.0  # the machine-search design's S0 refuting line (2026-11-18): above it the map does not cover the step
DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
GATES = ("join coverage: every main-file matrix joined", "draft passes against the counters", "every model pass closed by an output layer")  # the ledger checks the map's exit code holds to
NO_WEIGHTS = ("small", "sampling", "expert_routing", "kv_write", "sparse_select")  # prefill classes that read no weight: floor 0, a lower bound
estimate = kl.estimate
AUDIT = json.loads((DATA / "realization.json").read_text())  # the audit's levers, measured realization and call words
Z = AUDIT["z"]
LETTER = {"measured": "M", "derived": "D", "estimate": "E", "unknown": "U"}


def table() -> dict[str, Any]:
  """data/kernel_registry.json, checked: every class a row names is listed (fail closed)."""
  t = owner_rows(DATA / "kernel_registry.json")
  named = [*t["matmul"].values(), *t["families"].values(), *t["unattributed"], t["unseen"]["family_class"],
           *(r["class"] for e in t["engines"].values() for r in e.get("class_rows") or [])]
  if bad := [c for c in named if c not in t["classes"]]:
    raise ValueError(f"data/kernel_registry.json: a row names a class the table does not list: {bad[0]}")
  return t


def unattributed(t:dict[str, Any], cls:str) -> bool:
  """Whether the class's time has no floor under it: a class the table lists as unattributed, or an unseen kernel's own
  row (data/kernel_registry.json `unseen`): the 5% backstop counts both."""
  return cls in t["unattributed"] or cls.startswith(t["unseen"]["prefix"])


def engine_rows(t:dict[str, Any], engine:str | list[str], target:str | None = None) -> tuple[list[tuple[re.Pattern, str, str]], dict[str, Any]]:
  """The engine's class rows along its `also` chain (kernel_registry.json), each (regex, class, what it reads: the kernel's
  name, or with `key` its launch key, symbol<template>|b<block>|g<grid>; a row with `targets` only on those chips), and its
  prefill_phase row."""
  rows, phase = [], {}
  for _, e in tb.registry_engines(t, engine):
    rows += [(re.compile(r.get("key") or r["pattern"]), r["class"], "key" if "key" in r else "name") for r in e.get("class_rows") or []
             if "targets" not in r or target in r["targets"]]
    phase = phase or e.get("prefill_phase") or {}
  return rows, phase


def engine_row(t:dict[str, Any], engine:str | list[str], name:str) -> dict[str, Any] | None:
  """An engine's own kernel_classes row `name` (output_head_by_rows, busy), the first along its `also` chain."""
  return next((e[name] for _, e in tb.registry_engines(t, engine) if e.get(name) is not None), None)


def class_of(t:dict[str, Any], rows:list[tuple[re.Pattern, str, str]], name:str, family:str, op:str | None, fmts:list[str] | None, head:bool,
             joined:bool = True, key:str | None = None) -> str:
  """A launch's class (the module; data/kernel_registry.json note). fmts: the format families of the tensors a join tied it
  to (None: none); joined False: no join was tried (a prefill), so a dense matmul is the unsplit class. key: the launch key
  (kernel_keys), for the rows that read it (none: those rows are skipped)."""
  if head:
    return "output_head"
  if hit := next((c for p, c, f in rows if (s := key if f == "key" else name) and p.search(s)), None):
    return hit
  if op == "expert_matmul" or family == "expert_mmq":
    return t["matmul"]["expert_matmul"]
  if op == "matmul" or (family == "dense_gemm" and not joined):
    return t["matmul"]["unsplit"] if not joined else t["matmul"]["unjoined"] if not fmts else t["matmul"]["float" if all(f == "float" for f in fmts) else "quantized"]
  return t["families"].get(family, "other")


# --- decode -------------------------------------------------------------------------------------------------------

def _host_windows(tl, wins):
  ks = sorted((s, e, n, st) for s, e, n, st in tl.kernels)
  ops = sorted([(s, e) for s, e, *_ in ks] + [(c["start_ns"], c["end_ns"]) for c in tl.copies])
  calls = sorted(tl.calls)
  kst, ost, cst = [k[0] for k in ks], [o[0] for o in ops], [c[0] for c in calls]
  longest = max((e - s for s, e, _ in calls), default=0)  # a call in flight at a window's start began at most this long before it
  for a, b in wins:
    au = [x for x in tb.union(ops[bisect.bisect_left(ost, a):bisect.bisect_left(ost, b)]) if x[1] > a and x[0] < b]
    cl = [c for c in calls[bisect.bisect_left(cst, a - longest):bisect.bisect_left(cst, b)] if c[1] > a]
    yield a, b, au, cl, ks[bisect.bisect_left(kst, a):bisect.bisect_left(kst, b)]


def host_idle(tl:tb.Timeline, wins:list[tuple[int, int]], steps:int, roles:dict[str, Any] | None = None) -> dict[str, Any]:
  """Idle per decode step over the decode windows: every gap between GPU operations (kernels and copies) attributed by the
  call in flight (time_budget.attribute_gaps, the decode cause rows); API calls per step by name. roles (pass_roles of
  tl.kernels, see round_trips): the same idle keyed by the host round trip it sits in (time_budget.transitions)."""
  rows, cpu, _ = tb.causes(decode=True)
  by_cause, api, idle, pairs = collections.Counter(), collections.Counter(), 0.0, collections.Counter()
  for a, b, au, cl, kernels in _host_windows(tl, wins):
    gaps = ([(a, au[0][0])] if au and au[0][0] > a else []) + tb.idle_gaps(au)
    api.update(c[2] for c in cl if c[0] >= a)
    for g in tb.attribute_gaps(gaps, cl, kernels, rows, cpu):
      idle += (g["end_ns"] - g["start_ns"]) / 1e6
      by_cause.update({c: ns / 1e6 for c, ns in g["causes"].items()})
      pairs[(g["before"], g["after"])] += (g["end_ns"] - g["start_ns"]) / 1e6
  src = f"{pathlib.Path(tl.source).name}: decode windows, {steps} steps, traced"
  return {"idle_ms": measured(idle / steps, src), "by_cause_ms": {c: measured(v / steps, src) for c, v in by_cause.most_common()},
          "api_calls_a_step": {n: measured(v / steps, src) for n, v in api.most_common(8)},
          "pairs_ms": [[a, b, v / steps] for (a, b), v in pairs.most_common(10)],
          "round_trips": roles if not roles or "refused" in roles else
                         tb.transitions(tl, wins, *roles["roles"], steps, re.compile(tb._table("gap_causes.json")["host_waits"]["call"]))}


def round_trips(tl:tb.Timeline, wins:list[tuple[int, int]], shapes:list[dict[str, Any]], vocab:int | None, engine:str | list[str],
                vendor:str | None, cols:int, apart:list[bool] | None = None) -> dict[str, Any]:
  """{"roles": each launch's pass role and number (time_budget.pass_roles)} in the decode windows: the model's forwards
  from the ledger's cut at output-layer launches (kernel_ledger.cut, per window; launches after a window's last output
  layer are no model forward's), the passes at the idle gaps that hold an input copy; or {"refused": why}. apart
  (time_budget.backend_split, aligned with tl.kernels): launches on the draft's backend are never a verify's."""
  if not vocab or not tl.grids:
    return {"refused": "no vocabulary in the header" if not vocab else "the export has no launch grids"}
  rule = tb.forward_rule()
  fams = tb.launch_families(tl.kernels, tb.families_for(engine, vendor, decode=True))
  index = tb.shape_index((k[2] for k in tl.kernels), shapes)
  fams = [index[n].get("family", f) for (_, _, n, _), f in zip(tl.kernels, fams)]
  ups = sorted(c["start_ns"] for c in tl.copies if c["kind"] == rule["input_copy"])
  main, heads, begins = [False] * len(tl.kernels), set(), tb.draft_begins([k[2] for k in tl.kernels], engine)
  order = sorted(range(len(tl.kernels)), key=lambda j: tl.kernels[j][:2])
  st = [tl.kernels[j][0] for j in order]
  for a, b in wins:
    idx = order[bisect.bisect_left(st, a):bisect.bisect_left(st, b)]
    ks = [(*tl.kernels[j][:3], tl.grids[j], tl.kernels[j][3]) for j in idx]
    c = kl.cut(ks, [fams[j] for j in idx], shapes, vocab, set(rule["layer_families"]), ups, step_axes.engine_row(engine).get("width"), cols,
               begins and [begins[j] for j in idx], apart and [apart[j] for j in idx])
    if "refused" in c:
      return {"refused": f"window {a}-{b} ns: {c['refused']}"}
    hs = tb.output_layers([(n, g) for _, _, n, g, _ in ks], shapes, vocab)
    heads |= {idx[i] for i in hs}
    for i, j in enumerate(idx):
      main[j] = i <= hs[-1] and c["seg"][i] in c["main"]
  return {"roles": tb.pass_roles(tl.kernels, main, heads, ups, begins, apart)}


LIMITS = ("floor", "floor_low", "bytes_only", "bandwidth", "launch_bytes", "launch_count", "compute")


def role_times(tl:tb.Timeline, wins:list[tuple[int, int]], roles:list[str]) -> dict[tuple, dict[str, float]]:
  """Per (kernel, grid), its launch ns in the decode windows by pass role (pass_roles: verify, draft, catch-up)."""
  acc: dict[tuple, dict[str, float]] = collections.defaultdict(lambda: dict.fromkeys(("verify", "draft", "catch-up"), 0.0))
  ws = sorted(wins)
  st = [a for a, _ in ws]
  for (s, e, n, _), g, role in zip(tl.kernels, tl.grids or [], roles):
    if (i := bisect.bisect_right(st, s) - 1) >= 0 and s < ws[i][1]:
      acc[(n, tuple(g))][role] += e - s
  return dict(acc)


def phase_shares(led:dict[str, Any], times:dict[tuple, dict[str, float]]) -> dict[tuple, dict[str, float]]:
  """Per ledger (phase, kernel, grid), the shares of its figures that go to each phase by the trace's pass roles: a draft
  row's catch-up share (the ledger's cut counts a catch-up pass in its draft phase); a verify row whose (kernel, grid) the
  ledger puts in no draft row: its draft and catch-up shares (launches on the draft's own backend, which a ledger cut
  without the backend split counts in the verify; G6). Any other row stays whole."""
  drafts = {(r["kernel"], tuple(r["grid"])) for r in led["byte_limited"] + led["bound_unknown"] if r["phase"] == "draft"}
  out = {}
  for r in led["byte_limited"] + led["bound_unknown"]:
    key, v = (r["kernel"], tuple(r["grid"])), times.get((r["kernel"], tuple(r["grid"])))
    if not v:
      continue
    if r["phase"] == "draft" and v["catch-up"]:
      out[("draft", *key)] = {"draft": v["draft"] / (v["draft"] + v["catch-up"]), "catch-up": v["catch-up"] / (v["draft"] + v["catch-up"])}
    elif r["phase"] == "verify" and key not in drafts and (v["draft"] or v["catch-up"]):
      tot = sum(v.values())
      out[("verify", *key)] = {q: x / tot for q, x in v.items() if x}
  return out


def identities(x:dict[str, Any]) -> list[tuple[str | None, str | None, float, float, dict[str, Any]]]:
  """A ledger row's launches by (demangled name, block), each with its share of the row's exclusive time (else of its
  launches), its share of the row's launches and its own measured figures (summed ms, mean duration, launches a step);
  one unnamed whole share without them (an extract, an older export)."""
  ids = x.get("identities") or []
  tt, tl = sum(i["time_ms"]["value"] for i in ids), sum(i["launches"]["value"] for i in ids)
  if not ids or not tl:
    return [(None, None, 1.0, 1.0, {})]
  return [(i["demangled"], i["block"], i["time_ms"]["value"] / tt if tt > 0 else i["launches"]["value"] / tl, i["launches"]["value"] / tl, i) for i in ids]


def decode_classes(led:dict[str, Any], t:dict[str, Any], rows:list[tuple[re.Pattern, str]], depth:str, manifest:list[dict[str, Any]],
                   split:dict[tuple, dict[str, float]] | None = None, keys:dict[str, Any] | None = None, head_by_rows:bool = False,
                   roof=None) -> dict[tuple, dict[str, Any]]:
  """The ledger's rows at one depth rolled into (phase, class): launches, time, floor (bytes / bandwidth), the ledger's
  limits (kernel_ledger.launch_limits) summed with the floor ms each binding limit holds, bytes per format by the search's
  status for the row's op, the rows with no bytes, coverage and the installed kernels. split (phase_shares): {(phase,
  kernel, grid): {phase: share}}, each share of the row (every figure scaled) that phase's row. A row is split by its launches' identities (kernel
  keys: template and block), each share scaling every figure; keys: {rules, index} of workflow/kernel_keys. A launch no
  family row knows is its own class unseen:<key> (data/kernel_registry.json `unseen`), never lumped with others.
  head_by_rows (the engine's output_head_by_rows row): a launch whose output rows are the vocabulary's is the output head
  though no join tied it; else only a join to the header's head makes one."""
  out: dict[tuple, dict[str, Any]] = {}
  gen = {r["re"]: r["manifest"] for r in tb.shape_rows(None, None, manifest)}
  for r in led["byte_limited"] + led["bound_unknown"]:
    if not (x := r["depths"].get(depth)):
      continue
    serves = r["serves"] if isinstance(r["serves"], dict) else {}
    fmts = [(formats.row(s["format"]) or {}).get("family") for s in serves.get("tensors", [])] or None
    if dynamic:=r.get("dynamic_products",{}).get(depth): fmts=["float"]
    head = "lm_head" in serves.get("role", []) or (head_by_rows and r.get("output_layer", False))
    fr = (split or {}).get((r["phase"], r["kernel"], tuple(r["grid"]))) or {r["phase"]: 1.0}
    ids = identities(x)
    for dm, block, share, lshare, own in ids:
      ident = {**kernel_ident(r["kernel"], dm, block, r["grid"], keys), "row_shared": len(ids) > 1,
               "own": {q: (own.get(q) or {}).get("value") for q in ("summed_ms", "us_mean", "per_step")}, "shapes": r.get("shapes") or [],
               "unit": (r.get("unit") or {}).get("tag", ""), "layer": (r.get("unit") or {}).get("layer"),
               **{q: v for q in ("serves_columns", "columns_why", "kv_formats", "observed_columns") if (v := (r.get("unit") or {}).get(q))}, "joined": None if r["op"] not in kl.MATMUL else not r.get("unjoined", {}).get(depth),
               "unjoined": r.get("unjoined", {}).get(depth), "bound": x["bytes"].get("bound"), "by_count": r.get("join_by_count", {}).get(depth),
               "reads": [[s["class"], s["count"]] for s in serves.get("tensors", [])] if r["op"] not in kl.MATMUL else []}
      if dynamic: ident["dynamic_product"]=dynamic
      if own.get("dispatch"): ident["dispatch"] = own["dispatch"]
      c0 = class_of(t, rows, r["kernel"], r["family"], None if r["op"].startswith("none") else r["op"], fmts and ["float" if f == "float" else "q" for f in fmts], head, key=ident["key"])
      c = t["unseen"]["prefix"] + ident["key"] if c0 == t["unseen"]["family_class"] and r["family"] == "other" else c0
      if roof and ident["origin"]["origin"]=="generated":
        model=operand_roofline(ident["origin"],roof,head,r["grid"])
        ident["model"]=model
        c=model["class"]
      for phase, w, lw in ((ph, f * share, f * lshare) for ph, f in fr.items()):
        if w <= 0 and lw <= 0:
          continue
        add_row(out.setdefault((phase, c), {"phase": phase, "class": c, "launches": 0.0, "now_ms": 0.0, "floor_ms": 0.0, "floor_labels": set(), "bytes": 0.0,
                                            "no_bytes_ms": 0.0, "propose_ms": 0.0, "missing": collections.Counter(), "generated": set(), "rows": 0,
                                            "launch_floor_ms": 0.0, "kernels": [], "cp_ms": 0.0, "cp_known": True, "limits": dict.fromkeys(LIMITS, 0.0),
                                            "binding": collections.Counter(), "fmt_bytes": collections.defaultdict(lambda: ["", 0.0]), "sd": 0.0}),
                r, x, w, serves, phase, next((v for p, v in gen.items() if p.search(r["kernel"])), None), {**ident, "class": c}, lw)
  return out


def origin_keys(manifest:dict[str, Any] | None, engine:str | list[str], vendor:str | None, server_log:str | None) -> dict[str, Any]:
  """The origin rules and rule 0's index: the manifest's entries, cross-checked against the entries the server log says the
  engine loaded (collectors/session_ab.kernel_load); without a log, origin comes from the manifest file alone (said)."""
  from boltbeam.collectors.session_ab import kernel_load
  rs = kk.rules(engine, vendor)
  ids = [e["id"] for e in (manifest or {}).get("entries") or []]
  said = kernel_load(server_log, tb.engine_keys(engine)[-1]) if server_log is not None and manifest else None
  loaded = None if said is None else [i for i in ids if i in said["loaded"]]
  why = ("no kernel list" if not manifest else f"the kernel list's file ({len(ids)} entries; no --server-log: not checked against what the engine loaded)" if said is None
         else f"the kernel list cross-checked against the server log: {len(loaded)} of {len(ids)} entries loaded" +
         (f"; not loaded, so no kernel of this run: {', '.join(i for i in ids if i not in loaded)}" if len(loaded) < len(ids) else ""))
  return {"rules": rs, "index": kk.manifest_index(manifest, rs["op_prefix"], loaded), "source": why}


def effective_dispatch(index,log):
  """Account for the engine's logged launch overrides after verifying the signed request."""
  pattern=r"GGML_CUDA_EXT_PDL: (\S+) launch (\d+) requested=([01]) effective=([01]) reason=(\w+)"
  overrides={}
  for entry,stage,req,active,why in re.findall(pattern,log):
    key=entry,int(stage)
    pair=bool(int(req)),bool(int(active)),why
    if overrides.setdefault(key,pair)!=pair: raise ValueError(f"{entry} stage {stage}: inconsistent PDL log")
  for sym,item in index.items():
    m=item["math"]
    if "pdl" not in m: continue
    modes=set()
    for name in item.get("entries") or [item["entry"]]:
      req,active,why=overrides.get((name,m["ordinal"]),(m["pdl"],m["pdl"],"declared"))
      if m["pdl"]!=req: raise ValueError(f"{sym}: PDL request disagrees with signed manifest")
      modes.add(active)
    if len(modes)>1:
      del m["pdl"]
    else:
      m["requested_pdl"]=m["pdl"]
      m["pdl"]=modes.pop()


def kv_order(source, marked):
  """Only transfer prefix order across identical requests, build, payload, drafts and replies."""
  from boltbeam.workflow.session_compare import runs_of
  from boltbeam.collectors.session_ab import log_of
  def one(path):
    rows=runs_of("kv="+path)
    if len(rows)!=1: raise ValueError("KV order requires one run per recording")
    return rows[0][2]
  a,b=one(source),one(marked)
  reject_if(not b["valid"] or a["files"]!=b["files"] or a["binary"]["sha256"]!=b["binary"]["sha256"], "KV order requires identical signed payload and engine")
  def replies(r):
    return [[t[f] for f in ("i","prompt_tokens","predicted_n","draft_n","draft_accepted","sha256")] for t in r["turns"]]
  if replies(a)!=replies(b) or not all(t["sha256"] for t in b["turns"]): raise ValueError("KV order: request, draft schedule or reply mismatch")
  log=log_of(b["folder"],b).read_text(errors="replace")
  tasks={}
  for line in log.splitlines():
    if hit:=re.search(r"task (\d+) \| new prompt, .*task.n_tokens = (\d+)",line):
      tasks[hit[1]]=(int(hit[2]),[])
    if hit:=re.search(r"task (\d+) \| accepted +(\d+)/ *(\d+) draft tokens$",line):
      tasks[hit[1]][1].append((int(hit[2]),int(hit[3])))
  turns=b["turns"]
  observed=list(tasks.values())
  signature=[(n,sum(x for x,_ in pairs),sum(y for _,y in pairs)) for n,pairs in observed]
  wanted=[(t["prompt_tokens"],t["draft_accepted"],t["draft_n"]) for t in turns]
  hits=[i for i in range(len(observed)-len(turns)+1) if signature[i:i+len(turns)]==wanted]
  if len(hits)!=1: raise ValueError("KV order: accepted token log missing or ambiguous")
  return {t["i"]:observed[hits[0]+i][1] for i,t in enumerate(turns)}


def valid_prefixes(turns, widths, decode_row, *, measured_widths=None):
  """Bounds on active KV cells per verification, by width. No assumed order of the accepted drafts."""
  pending=collections.deque(widths)
  # The opening forward determines the first time boundary and advances KV, but contributes no timed work.
  reject_if(measured_widths is not None and list(widths[1:])!=list(measured_widths), "signed step widths diverge from the ledger cut")
  by_width=collections.defaultdict(list)
  for index,t in enumerate(turns):
    n=tb.decode_steps(t["tokens"],t["accepted"],decode_row)
    exact=t.get("ordered_accepts")
    # A fully accepted terminal draft can consume the stop without emitting a bonus token.
    # Require all actual widths to match the independent ledger and ordered log below.
    if measured_widths is not None and exact and len(exact)==n+1 and exact[-1][0]==exact[-1][1]: n+=1
    if not 0<=n<=len(pending): raise ValueError(f"turn {t['i']}: missing verify widths")
    seq=[pending.popleft() for _ in range(n)]
    proposals=sum(seq)-n
    reject_if(not 0<=t["accepted"]<=proposals or any(w<1 for w in seq), f"turn {t['i']}: verify widths disagree with accepts")
    before=committed=0
    if exact is not None:
      if [y for _,y in exact]!=[w-1 for w in seq if w>1] or sum(x for x,_ in exact)!=t["accepted"] or any(not 0<=x<=y for x,y in exact):
        raise ValueError(f"turn {t['i']}: marked prefix order disagrees with trace")
      accepted=iter(x for x,_ in exact)
    for j,w in enumerate(seq):
      base=t["depth"]+j+w
      # At most the remaining proposals can account for the yet-unassigned accepts.
      lo=base+max(0,t["accepted"]-(proposals-before))
      hi=base+min(before,t["accepted"])
      if exact is not None:
        lo=hi=base+committed
        if w>1: committed+=next(accepted)
      if measured_widths is None or index or j: by_width[w].append((lo,hi))
      before+=w-1
  if pending: raise ValueError("verify widths left over after recorded turns")
  return {w:[statistics.fmean(x) for x in zip(*pairs)] for w,pairs in by_width.items()}


def price_operands(model, launches, busy_ms):
  """Per-launch service limits versus GPU duration. Exclusive time is separately reduced by overlap."""
  out=dict(model,launches_step=launches,now_ms=busy_ms,floor_ms=None,gap_ms=None,binding=None)
  if model.get("missing"): return out
  limits={k:v*launches for k,v in model["limits_ms_launch"].items()}
  bind=max(limits,key=limits.get)
  floor=limits[bind]
  if not launches or not busy_ms or floor>busy_ms:
    return dict(out,missing=f"model error: {bind} {floor:g} ms above or missing measured service {busy_ms:g}",limits_ms=limits)
  return dict(out,floor_ms=floor,gap_ms=busy_ms-floor,binding=bind,limits_ms=limits)


def sampler_bias(arm,log):
  """Recorded greedy replay: one bias per EOG token. Reject user overrides or ambiguous model logs."""
  if not arm or not log or not arm.get("command"): return None
  policy=arm.get("reasoning",{})
  req=policy.get("request",{})
  if not replay.REQUEST.get("ignore_eos") or set(req)-{"reasoning_effort"} or policy.get("words")!=replay.request_words(req.get("reasoning_effort")): return None
  if any(a.split("=")[0] in ("--ignore-eos","--logit-bias","-l") for a in arm["command"]): return None
  if any("LOGIT_BIAS" in k or "IGNORE_EOS" in k for k in arm.get("switches",{})): return None
  tokens=re.findall(r"common_init_\w*: added (.+?) logit bias = -inf\s*$",log,re.M)
  if tokens and len(set(tokens))==len(tokens): return len(tokens)


def _cycle_roles() -> dict[str, Any]:
  """data/cycle_roles.json: the owner's cycle, idle and comparison analyses' rows (owner data, exp only); absent, a named refusal."""
  if not (DATA / "cycle_roles.json").exists():
    raise Refused("data/cycle_roles.json (the cycle and idle analyses): owner-only tool, not in this build")
  return json.loads((DATA / "cycle_roles.json").read_text())


def operand_layout(model):
  return kk.operand_layout(model.get("family"))


def operand_roofline(origin, chip, head=False, grid=(), *, traffic_only=False, selected=None, observed_distinct=None):
  """Compulsory math traffic. Buffer capacity checks the contract and never prices a scratch allocation."""
  m=origin["math"]
  op,fam,facts=m["op"],m["family"],m.get("facts",{})
  layout=operand_layout(m)
  cls=layout.get("class", "attention" if "q_axes" in layout else "expert_routing" if op in ("logits","select") else
                 ("output_head" if head else "dense_quant") if op in ("products","quantize") else "kv_write" if op=="prep_kv" else "small")
  result={"family":fam,"class":cls,"op":op}
  def refuse(why): return dict(result,missing=f"{fam}/{op}: {why}")
  # Invert the signed launch expression only when the grid unambiguously encodes one row count.
  rows=next((n for d,n in zip(m.get("grid") or [],grid) if d=={"ne":[0,-1,1],"div":1}),None)
  band=facts.get("runtime_rows")
  if band and band[0]==band[1]: rows=band[0]
  if origin.get("shape_variants") and op in ("mix","mix_norm","norm"):
    options=[]
    for variant in origin["shape_variants"].values():
      low,high=variant["rows"]
      tensors=variant["shapes"]
      if not grid: continue
      d=variant["grid"]
      if list(grid[1:])!=d[1:] or (d[0]!={"ne":[0,-1,1],"div":1} and d[0]!=grid[0]): continue
      if not low<=grid[0]<=high: continue
      rows=grid[0]
      t=tensors[0]
      if not t["ne_min"][1]<=rows<=t["ne_max"][1]: continue
      option=[dict(type=a["type"],ne=[rows if v==-1 else v for v in a["ne"]]) if a and a.get("ne") else a for a in tensors]
      if option not in options: options.append(option)
    if len(options)==1: m=dict(m,shapes=options[0])
  if not m.get("shapes"): return refuse("selector needed for divergent operand shapes")
  if not m.get("arguments"): return refuse("operand bindings")
  if "pdl" not in m: return refuse("launch mode")
  args=[(a["role"],a["access"],t) for a,t in zip(m["arguments"],m["shapes"],strict=True) if a["access"] in ("read","write")]
  read={role:t for role,mode,t in args if mode=="read"}
  def width(t):
    typ=t["type"]
    b=formats.elem_bytes(typ.upper())
    if not b: raise ValueError(f"{fam}/{op}: missing element size {typ}")
    return b
  def demand(t,n):
    if not n or n<0: raise ValueError(f"{fam}/{op}: nonpositive work")
    if "bytes" in t: cap=t["bytes"]
    else:
      extent=[x if x>0 else (t.get("ne_max") or [0]*4)[i] for i,x in enumerate(t["ne"])]
      cap=math.prod(extent)*width(t)
    if cap and n>cap: raise ValueError(f"{fam}/{op}: {n} required bytes exceed bound {cap}")
    return n
  def product(t): return demand(t,math.prod(t["ne"])*width(t))
  def groups_for(k,T,E):
    if selected is not None and observed_distinct is not None: raise ValueError("ambiguous route evidence")
    if selected is not None and (selected["width"],selected["top_k"],selected["n_expert"])!=(T,k,E):
      raise ValueError(f"{fam}/{op}: inconsistent selection geometry")
    n=selected["distinct"] if selected is not None else observed_distinct
    if n is None and selected is None: return k if T==1 else None
    if type(n) is not int or not k<=n<=min(E,k*T): raise ValueError(f"{fam}/{op}: inconsistent selection geometry")
    return n
  if op=="products":
    K,T=facts["shape"]["K"],facts["shape"]["T"]
    segments=facts["segments"]
    weights=[read[name] for name in facts["weights"]]
    if len(segments)!=len(weights): return refuse("projection segment to weight correspondence")
    matrix=sum(demand(t,K*s["rows"]*width(t)) for t,s in zip(weights,segments))
    out=next(t for _,a,t in args if a=="write")
    rows=sum(s["rows"] for s in segments)
    # Packed Q8_1 activations use a 32-element block with float16 scale and sum.
    vecs=len({s["x"] for s in segments})
    packed=formats.elem_bytes("Q8_1")
    if not packed: return refuse("Q8_1 activation block")
    rd=matrix+K*T*vecs*packed
    wr=demand(out,rows*T*width(out))
    ops,path=2*K*rows*T,"int8"
    result.update(matrix_bytes=matrix,rows=rows,columns=T)
  elif op=="indexed_max":
    logits=read["logits"]
    cols,rows=logits["ne"][:2]
    rd=product(logits)
    wr=product(next(t for _,a,t in args if a=="write"))
    bias=0
    if "bias_ids" in read:
      bias=chip.get("sampler_bias")
      if not bias: return refuse("recorded sampler bias count")
      for name in ("bias_ids","bias_values"):
        t=read[name]
        if not ((t.get("ne_min") or t["ne"])[0]<=bias<=(t.get("ne_max") or t["ne"])[0]): return refuse("bias count outside bound")
        rd+=demand(t,bias*width(t))
    ops,path=rows*(cols-1+bias),"fp32_fma"
    result.update(bias_count=bias,columns=cols,rows=rows)
  elif op=="logits":
    K,T=read["x"]["ne"][:2]
    E=read["gate"]["ne"][1]
    rd=product(read["gate"])+product(read["x"])
    wr=E*T*width(read["x"])
    layout=facts.get("layout",{})
    if layout.get("activation_out","none")!="none":
      if layout["activation_out"]!="f16_pair16" or layout.get("activation_place")!="after_plan":
        return refuse("activation packing")
      plan=next(t for role,mode,t in args if role=="plan" and mode=="write")
      demand(plan,4*layout["x_offset"]+K*T*2)
      wr+=K*T*2
    ops,path=2*K*E*T,"fp32_fma"
  elif op=="quantize":
    x=read["x"]
    size=math.prod(x["ne"])
    rd=product(x)
    wr=demand(next(t for _,a,t in args if a=="write"),size*formats.elem_bytes("Q8_1"))
    ops,path=size,"fp32_fma"
  elif op in ("mix","mix_norm","norm"):
    if not rows: return refuse("runtime row count")
    output=next(t for _,a,t in args if a=="write")
    vec=next((t for name,t in read.items() if name.startswith(("state","norm"))),None)
    if not vec: return refuse("normalization vector")
    dim=vec["ne"][0]
    streams=output["ne"][2]
    states=sum(name.startswith("state") for name in read)
    rd=sum(demand(t,dim*rows*streams*4) if name=="blend" else
           demand(t,dim*rows*width(t)) if name.startswith("state") else product(t) for name,t in read.items())
    wr=demand(output,output["ne"][0]*rows*streams*width(output))
    ops,path=dim*rows*(max(0,states-1)*2+int(op!="mix")*streams*3),"fp32_fma"
  elif op in ("down","up") and layout.get("matrix")=="controller":
    if not rows: return refuse("runtime rows of tiled controller")
    weights=[]
    for a in m["arguments"]:
      if a["role"].startswith(("down","gain","forget")):
        t=read[a["role"]]
        plane=a.get("binding",{}).get("weight_planes")
        if plane not in (None,"bf16_words"): return refuse("controller weight plane format")
        weights.append(dict(t,type="bf16") if plane else t)
    streams=facts["parameters"]["streams"]
    dest=read["dest"]
    copies=streams if facts["parameters"]["dest_own"] else 1
    rd=sum(map(product,weights))+rows*dest["ne"][0]*(copies+streams)*width(dest)
    if op=="down": wr=demand(args[0][2],rows*sum(t["ne"][1] for t in weights)*4)
    else:
      rd+=demand(read["hidden"],rows*streams*weights[0]["ne"][0]*4)
      wr=demand(args[0][2],rows*streams*dest["ne"][0]*4)
    ops,path=2*rows*sum(math.prod(t["ne"]) for t in weights),"fp32_fma"
  elif op=="select" and layout.get("selection")=="plan":
    layout,s=facts["layout"],facts["shape"]
    E,k,T=s["E"],s["k"],s["T"]
    pairs=k*T
    write={name:t for name,mode,t in args if mode=="write"}
    rd=demand(read["logits"],E*T*4)+(product(read["bias"]) if s["bias"] else 0)
    def writes(groups):
      # k*T IDs, weights, token and destination indices. Group count, two sentinels, start and expert per group.
      n=demand(write["plan"],4*(4*pairs+3+2*groups))
      if layout["read_ahead"]:
        n+=demand(write["read_ahead"],4*min(layout["read_ahead"],groups))+demand(write["read_ahead_count"],4)
      if layout["zero_ints"]: n+=demand(write["zero"],4*layout["zero_ints"])
      return n
    groups=groups_for(k,T,E)
    if groups is None:
      result.update(read_bytes=rd,distinct_bounds=[k,min(E,pairs)],write_bytes_bounds=[writes(k),writes(min(E,pairs))])
      return refuse("distinct selected experts for this launch")
    wr=writes(groups)
    result.update(distinct=groups)
    ops,path=T*(E-1+k),"fp32_fma"
  elif op in ("gate_up","down"):
    if cls!="expert_matmul": return refuse("missing expert operand layout")
    if not facts.get("routed_shape"): return refuse("routing ID shape")
    k,T=facts["routed_shape"][:2]
    weight=read["experts_"+op]
    K,N,E=weight["ne"][:3]
    pairs=k*T
    def expert_reads(groups):
      # Count, starts including sentinel, group IDs and one index per pair. Only selected matrices and scale words.
      return (demand(read["experts_plan"],4*(2+2*groups+pairs))+
              demand(read["experts_"+op+"_scale"],groups*4)+demand(weight,groups*K*N*width(weight))+
              demand(read["experts_xh" if op=="gate_up" else "hidden"],(K*T if op=="gate_up" else pairs*K)*2))
    wr=demand(next(t for _,a,t in args if a=="write"),pairs*(N if op=="gate_up" else N*4))
    groups=groups_for(k,T,E)
    if groups is None:
      result.update(distinct_bounds=[k,min(E,pairs)],matrix_bytes_per_expert=K*N*width(weight),
                    read_bytes_bounds=[expert_reads(k),expert_reads(min(E,pairs))],write_bytes=wr)
      return refuse("distinct selected experts for this launch")
    matrix=demand(weight,groups*K*N*width(weight))
    result.update(matrix_bytes=matrix,distinct=groups,reused_pairs=pairs-groups,
                  logical_reuse_bytes=(pairs-groups)*K*N*width(weight))
    rd=expert_reads(groups)
    ops,path=2*K*N*k*T,"fp16"
  elif op in ("finish","weighted_sum_conv_residual","conv_residual_mix","conv_residual_mix_norm","prep_kv"):
    prefix="experts_" if op=="finish" else ""
    past=read[prefix+"past"]
    dim=past["ne"][1]
    taps=read.get(prefix+"taps") or read["k_conv"]
    kernel=taps["ne"][0]
    if kernel!=past["ne"][0]+1: return refuse("history length disagrees with convolution taps")
    finish=op in ("finish","weighted_sum_conv_residual")
    if finish: k,rows=read["experts_w" if prefix else "weights"]["ne"][:2]
    elif op!="prep_kv": rows=read["current"]["ne"][1]
    if not rows: return refuse("runtime rows")
    retained=min(rows,facts.get("parameters",{}).get("kw",rows))
    rd=wr=0
    for role,mode,t in args:
      if role=="rows": size=dim*k*rows*4
      elif role==prefix+"slots": size=(kernel-1)*dim*retained*width(t)
      elif role==prefix+"past": size=(kernel-1)*dim*width(t)
      elif role==prefix+"taps" or role in ("k_conv","v_conv"): size=kernel*t["ne"][1]*width(t)
      elif role in ("k_cache","v_cache","projection","output","k_index","v_index","positions"):
        size=math.prod(rows if v==-1 else v for v in t["ne"])*width(t)
      else: size=product(t)
      if mode=="write": wr+=demand(t,size)
      else: rd+=demand(t,size)
    ops,path=dim*rows*(2*kernel+(2*k if finish else 0)),"fp32_fma"
  elif op=="gather":
    out=next(t for _,a,t in args if a=="write")
    wr=product(out)
    sources=[t for name,t in read.items() if name.startswith("state")]
    if len(sources)!=out["ne"][1]: return refuse("history plane count")
    rd=width(read["index"])+sum(demand(t,out["ne"][0]*width(t)) for t in sources)
    ops,path=0,"fp32_fma"
  elif op in ("conv","conv_norm"):
    # Dynamic convolution reads only one side of the tap bank. The same pointer may appear twice.
    cv=facts["conv"]["conv"]
    T,E,G,K=(cv[key] for key in ("T","E","G","taps"))
    rd=demand(read["dyn"],T*G*K*width(read["dyn"]))+demand(read["base"],E*K*width(read["base"]))
    rd+=sum(product(t) for name,t in read.items() if name not in ("dyn","base"))
    wr=product(next(t for _,a,t in args if a=="write"))
    ops,path=2*E*sum(min(i+1,K) for i in range(T)),"fp32_fma"
  elif op=="select" and layout.get("selection")=="indices":
    out=next(t for _,a,t in args if a=="write")
    k,T=out["ne"][:2]
    E=read["bias"]["ne"][0]
    rd=product(read["bias"])+demand(read["logits"],T*E*4)
    wr=product(out)
    ops,path=T*(E-1+k),"fp32_fma"
  elif op==layout.get("partial"):
    p=m.get("partials")
    if not p: return refuse("split producer geometry")
    count=p["columns"]*p["heads"]
    dim,parts=p["dim"],p["parts"]
    elements=count*dim
    partial=demand(read["part_o"],elements*parts*4)+demand(read["part_ml"],count*parts*8)
    gate=demand(read["gate"],elements*width(read["gate"])) if "gate" in read else 0
    rd=partial+gate
    wr=product(next(t for _,a,t in args if a=="write"))
    # Core PV and denominator reductions. Exponentials and fused epilogues are outside this FLOP lower bound.
    ops,path=count*((dim+1)*(2*parts if op=="combine" else 3*(parts-1))+dim),"fp32_fma"
    result.update(partial_bytes=partial,parts=parts,columns=p["columns"])
  elif traffic_only and (op in ("depth_mix","clip_rotate","gate_rotate_quantize","route_counts") or
                         (op=="short_conv" and set(read)=={"cur","past","weights"}) or
                         (op=="chain" and facts.get("ops")==["GGML_OP_CONCAT","GGML_OP_RMS_NORM"])):
    # All source elements of these stages are consumed. Report reads only; no scheduling or FLOP claim.
    if any(min(t["ne"])<=0 for t in read.values()): return refuse("missing captured input geometry")
    return dict(result,read_bytes=sum(map(product,read.values())),scope="compulsory source reads")
  elif op=="tile":
    if "q_axes" not in layout: return refuse("attention query layout")
    dim,cols,heads=(read["q"]["ne"][i] for i in (0,*layout["q_axes"]))
    swa=None if traffic_only else chip[layout["window"]] if "window" in layout else chip["swa"] if "bin" in read else None
    if traffic_only:
      span=chip.get("capture_span")
      if not span or span["columns"]!=cols: return refuse("valid KV cells from captured mask or positions")
      cells,pairs,swa=span["cells"],span["pairs"],span.get("window")
      result.update(prefix_source=span["source"],scope="Q, valid K and V only")
    elif not swa:
      if "pos" not in read or cols not in chip.get("prefix",{}): return refuse("valid KV tokens per decode step")
      bounds=chip["prefix"][cols]
      stride=sum(t["ne"][0]*t["ne"][2]*width(t) for t in (read["k"],read["v"]))
      result.update(valid_kv_bounds=bounds,kv_bytes_bounds=[v*stride for v in bounds],columns=cols)
      if bounds[0]!=bounds[1]: return refuse("per-step accepted prefix order for full attention")
      result["prefix_source"]="verified ordered requests or degenerate interval"
      cells=bounds[0]
      pairs=cols*cells-cols*(cols-1)/2
    elif chip["tokens"]<swa: return refuse("valid KV tokens per decode step")
    else:
      cells=swa+cols-1
      pairs=cols*swa
    result.update(valid_kv=cells,window=swa)
    kv=sum(demand(t,t["ne"][0]*cells*t["ne"][2]*width(t)) for t in (read["k"],read["v"]))
    rd=kv+product(read["q"])
    wr=cols*heads*dim*4
    ops,path=4*dim*heads*pairs,"fp16"
  else: return refuse("logical read/write and operation counts")
  if traffic_only: return dict(result,read_bytes=rd,write_bytes=wr,ops=ops,path=path)
  return service_limits(dict(result,effective_pdl=m["pdl"],read_bytes=rd,write_bytes=wr,ops=ops,path=path),chip)


def service_limits(result,chip):
  rd,wr,ops,path=(result[k] for k in ("read_bytes","write_bytes","ops","path"))
  launch=chip["pdl_dispatch_us" if result["effective_pdl"] else "graph_dispatch_us"]
  limits={"bandwidth":(rd+wr)/(chip["bandwidth_gbs"]*1e6),"compute":ops/(chip["matrix_tflops"][path]*1e9),"launch":launch/1000}
  if "partial_bytes" in result:
    # Producer-consumer scratch is compulsory at the cache interface, not necessarily at DRAM.
    limits["bandwidth"]=(rd+wr-result["partial_bytes"])/(chip["bandwidth_gbs"]*1e6)
    limits["L2"]=(rd+wr)/(chip["l2_gbs"]*1e6)
  return dict(result,dispatch_us=launch,limits_ms_launch=limits)


def sample_costs(priced,report):
  """Scale captured launches by each matching trace's frequency. Never transfer timings across KV depths."""
  bw=priced["measured_chip"]["bandwidth_gbs"]
  reject_if(report["target"]!=priced["target"] or report["measured_bandwidth"]["value_gbs"]!=bw, "counter target or measured bandwidth differs")
  out=[]
  for p in report["profiles"]:
    m=p.get("math",{})
    if m.get("missing") or m.get("op") not in ("products","tile"): continue
    s=p["sample"]
    us=s.get("duration_us")
    if not us or us<=0 or not math.isfinite(us): raise ValueError(f"{p['symbol']}: invalid counter duration")
    traffic=p["metrics"]["dram_bytes"]["mean"]
    if not math.isfinite(traffic) or traffic<0: raise ValueError("invalid DRAM counter")
    service=traffic/(bw*1000)
    required=(m["read_bytes"]+m["write_bytes"])/(bw*1000)
    if required>us: raise ValueError(f"{p['symbol']}: sample floor exceeds duration")
    for w in priced["windows"]:
      for r in w["kernels"]:
        if r["symbol"]!=p["symbol"] or r["grid"]!=p["grid"]: continue
        origin=r["origin"]
        if origin["sha256"]!=p["sha256"]: continue
        if origin["entry"]!=p["entry"]: continue
        roof=r["roofline"]
        if roof["family"]!=p["family"] or roof["op"]!=m["op"]: raise ValueError("profile math identity differs")
        n=roof["launches_step"]
        same=(m.get("valid_kv")==roof.get("valid_kv") and m["read_bytes"]==roof["read_bytes"] and m["write_bytes"]==roof["write_bytes"])
        out.append(dict(symbol=p["symbol"],entry=p["entry"],window=w["window"],phase=r["phase"],launches_step=n,
          trace_kv=roof.get("valid_kv"),sample_kv=m.get("valid_kv"),same_operands=same,
          trace_now_us=1000*roof["now_ms"],trace_gap_us=1000*roof["gap_ms"],sample=p["sample"],
          sample_at_trace_frequency_us=dict(total=us*n,logical_service=required*n,traffic_delta=(service-required)*n,
              rate_residual=(us-service)*n),stalls_pct={k:v["mean"] for k,v in p["metrics"].items() if k.startswith("stall_")},
          counters=p["counters"]))
  if not out: raise ValueError("no profiled launch matches by entry, binary, symbol and grid")
  return dict(rows=out,scope="Isolated counters at recorded launch frequency. Signed traffic delta includes cache effects. No causal or session speed claim.")


def step_account(w):
  """Only the exclusive timeline adds to wall time. Do not sum service gaps as elapsed savings."""
  generated=sum(g.get("service_ms",g["now_ms"]) for g in w["family_roofline"].values())
  other=sum(r["busy_ms"] for r in w["kernels"] if not r.get("roofline"))
  exclusive=sum(r["ms_step"] for r in w["kernels"])
  overlap=generated+other-exclusive
  copies,idle,wall=(w[k]["value"] for k in ("exposed_copies_ms","host_idle_ms","step_ms"))
  if overlap < -1e-6 or abs(exclusive+copies+idle-wall)>1e-6 or abs(sum(r["busy_ms"] for r in w["kernels"])-generated-other)>1e-6:
    raise ValueError(f"{w['window']}: kernel service / elapsed time mismatch")
  return dict(family_service=generated,other_service=other,overlap=overlap,exclusive=exclusive,
              exposed_copies=copies,idle=idle,traced=wall,untraced=(w.get("untraced_step_ms") or {}).get("value"))


def launch_mix_terms(model,steps):
  """Resolve one common frequency measure for sample and chip ceilings."""
  parts=model.get("distinct_terms") or model.get("width_terms") or [model]
  mix=[(p,p["launches"]/steps if "launches" in p else p["launches_step"]) for p in parts]
  if not math.isclose(sum(n for _,n in mix),model["launches_step"]): raise ValueError("incomplete service mixture")
  return mix


def step_floor(w):
  """Shared-resource bound on priced work. Different compute paths and launch latency can overlap."""
  limits=collections.Counter()
  for row in w["kernels"]:
    m=row.get("roofline")
    if not m: continue
    if m.get("missing"): raise ValueError(m["missing"])
    for part,n in launch_mix_terms(m,w.get("decode_steps",{}).get("value")):
      for kind,cost in part["limits_ms_launch"].items():
        if kind=="launch": limits[kind]=max(limits[kind],cost)
        else: limits["compute:"+part["path"] if kind=="compute" else kind]+=cost*n
  binding=max(limits,key=limits.get)
  baseline=(w.get("untraced_step_ms") or {}).get("value")
  floor=limits[binding]
  if baseline is not None and floor>baseline: raise ValueError("model error: step bound exceeds untraced time")
  return dict(resources_ms=dict(limits),binding=binding,floor_ms=floor,
              gap_ms=None if baseline is None else baseline-floor,
              scope="generated work only, logical traffic at measured chip rates, excludes unpriced work and host")


def captured_forecast(w, arms, detectable_us, hours):
  """First pair predicts the reverse-order repeat. Never substitute another width or credit a session win."""
  a,b,c,d=arms
  p=a["captured"]["provenance"]
  reject_if(not all(p[k] for k in ("build","sha256","captured_list_sha256")) or not pathlib.Path(p["file"]).name.startswith(a["entry"]+"."), "baseline entry does not own this capture")
  for x,y in zip(arms,(d,c,b,a)):
    exact=x["identity"]["exact"]
    provenance=dict(x["captured"]["provenance"])
    # Replacement reports additionally name the original entry and list path. Keep both content hashes mandatory.
    if x["entry"]!=a["entry"]:
      reject_if(provenance.pop("captured_for",None)!=a["entry"] or not provenance.pop("captured_list",None), "replacement is not bound to the baseline capture")
    if (x["schema"]!="boltbeam.region_time.v1" or x["entry"]!=y["entry"] or provenance!=p
        or x["engine"]!=a["engine"] or x["copies"]!=a["copies"] or not exact or not all(v is True for v in exact.values())):
      raise ValueError("need exact ABBA on the same captured inputs")
  rows=[r for r in w["kernels"] if r["origin"].get("entry")==a["entry"]]
  if len(rows)!=1 or a["entry"]==b["entry"]: raise ValueError("need one priced baseline launch and a different schedule")
  row,=rows
  family=row["roofline"]["family"]
  gap=w["family_roofline"][family]["gap_ms"]*1000
  def delta(x,y,state):
    times=[r[state+"_median_us"]["kernel"] for r in (x,y)]
    if not all(math.isfinite(t) and t>0 for t in times): raise ValueError("invalid screen duration")
    return (times[0]-times[1])*row["launches_step"]
  first,repeat=({k:delta(x,y,k) for k in ("cold","warm")} for x,y in ((a,b),(d,c)))
  conservative=min(*first.values(),*repeat.values())
  if not all(math.isfinite(x) and x>0 for x in (detectable_us,hours)): raise ValueError("need positive sensitivity and hours")
  if w["family_roofline"][family].get("rankable",True) and conservative>gap: raise ValueError("model error: screen saving above family gap")
  action="reject" if conservative<=0 else "unvalidated"
  return dict(base=a["entry"],candidate=b["entry"],window=w["window"],family=family,gap_us=gap,
              first_pair_us=first,repeat_us=repeat,repeat_error_us={k:repeat[k]-first[k] for k in first},
              lower_observed_us=conservative,session_prediction_us=None,
              action=action,ci_half_width_us=detectable_us,hours=hours,predicted_us_hour=None,
              observed_us_hour=conservative/hours,scope="same capture repeat only, service us/step; no session forecast")


def expert_cost(rows, chip, selected):
  """Price one invocation. Repeated top-k IDs reuse matrices, not arithmetic or per-pair outputs."""
  parts={}
  for r in rows:
    m=operand_roofline(r["origin"],chip,grid=r["grid"],selected=selected)
    if m.get("missing"): raise ValueError(m["missing"])
    op=m["op"]
    if op in parts or operand_layout(m).get("matrix")!="routed": raise ValueError("ambiguous expert stages")
    parts[op]=m
  if set(parts)!={"gate_up","down","finish"}: raise ValueError("incomplete expert invocation")
  matrices={"experts_"+k:parts[k]["matrix_bytes"] for k in ("gate_up","down")}
  if matrices!=selected["matrix_bytes"]: raise ValueError("expert matrix bytes disagree with captured selection")
  pairs=selected["width"]*selected["top_k"]
  return dict(selection=selected,pairs=pairs,reused_pairs=pairs-selected["distinct"],weight_bytes=sum(matrices.values()),
              logical_reuse_bytes=sum(parts[k]["logical_reuse_bytes"] for k in ("gate_up","down")),
              service_us=sum(max(m["limits_ms_launch"].values()) for m in parts.values())*1000,
              stages=parts)


def expert_transfer(w,chip,build,manifest,arms):
  """Back-test constant efficiency across different routes of one width. Never promote this to a timing verdict."""
  import hashlib, struct
  from boltbeam.workflow import routing
  read_capture = owner_import("boltbeam.search.region_time", "read_capture")
  a,b,c,d=arms
  key=a["entry"]
  if key==b["entry"] or key!=d["entry"] or b["entry"]!=c["entry"]: raise ValueError("need matching expert schedules AB/BA")
  rows=[r for r in w["kernels"] if r["origin"].get("entry")==key]
  rates={r["launches_step"] for r in rows}
  if len(rates)!=1 or not all(math.isfinite(t) and t>0 for t in rates): raise ValueError("inconsistent expert stage frequency")
  calls,=rates
  entries={e["id"]:e for e in manifest["entries"]}
  route,=[r for r in routing.route_rows(manifest).values() if r["expert"]==key]
  layout=entries[route["entry"]]["evidence"]["math"]["facts"]["layout"]
  def read(base,alt):
    p=base["captured"]["provenance"]
    q=dict(alt["captured"]["provenance"])
    if q.pop("captured_for",None)!=key or not q.get("captured_list"): raise ValueError("unbound expert replacement")
    path=pathlib.Path(q.pop("captured_list"))
    if q!=p or p["build"]!=build or p["engine_check_worst"]!=0: raise ValueError("expert capture or build mismatch")
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=p["captured_list_sha256"]: raise ValueError("expert list changed")
    signed=json.loads(raw)
    entry,=[e for e in signed["entries"] if e["id"]==key]
    hashes=sorted(r["origin"]["sha256"] for r in rows)
    for e in (entry,entries[key]):
      if sorted(l["kernel"]["sha256"] for l in e["launches"])!=hashes: raise ValueError("expert map differs from list")
    cap=read_capture(pathlib.Path(p["file"]),entry,path,manifest_schema=signed["schema"],original_input_layout=True)
    if cap["provenance"]["sha256"]!=p["sha256"]: raise ValueError("expert capture changed")
    try: selection=routing.selected_experts(entries[key],cap,layout)
    except struct.error as exc: raise ValueError("invalid routing IDs or plan length") from exc
    return dict(expert_cost(rows,chip,selection),capture=p["sha256"],label=p["label"])
  for x in arms:
    i=x["identity"]
    if (x["schema"]!="boltbeam.region_time.v1" or any(x[k]!=a[k] for k in ("engine","copies","repeats","candidate"))
        or not i["exact"] or i["exact"].keys()!=i["differ"].keys() or any(v is not True for v in i["exact"].values())
        or any(i["differ"].values()) or i["words_compared"]<=0):
      raise ValueError("need comparable exact expert timings")
  reject_if(a["captured"]["provenance"]["captured_list_sha256"]!=d["captured"]["provenance"]["captured_list_sha256"], "different expert lists")
  source,target=read(a,b),read(d,c)
  reject_if(source["capture"]==target["capture"] or source["selection"]["source_sha256"]==target["selection"]["source_sha256"], "need independent expert routing inputs")
  return dict(base=key,candidate=b["entry"],window=w["window"],calls_step=calls,source=source,target=target,
              validation=expert_predictions(source["service_us"],target["service_us"],calls,arms),
              rankable=False,scope="retrospective service model only; no session timing or measured cache traffic")


def expert_predictions(before,after,calls,arms):
  result={}
  for state in ("cold","warm"):
    x,y,v,u=[r[state+"_median_us"]["kernel"] for r in arms]
    if not all(math.isfinite(t) and t>0 for t in (x,y,v,u,before,after,calls)): raise ValueError("invalid expert duration")
    if min(x,y)<before or min(u,v)<after: raise ValueError("expert service bound exceeds measured time")
    def sample(base,alt):
      return dict(base_us=base,alt_us=alt,saved_ms_step=(base-alt)*calls/1000)
    ratio=after/before
    result[state]=dict(width_only=sample(x,y),route_adjusted=sample(x*ratio,y*ratio),measured=sample(u,v))
  return result


def expert_errors(rows):
  """Equal weight per transfer. Runtime prediction and gain prediction are separate questions."""
  from boltbeam.search.gemm_calibration import _spearman
  seen={(r["window"],r["base"],r["candidate"],r["source"]["capture"],r["target"]["capture"]) for r in rows}
  if not seen or len(seen)!=len(rows): raise ValueError("missing or duplicate expert transfer")
  def errors(state,model):
    pairs=[(r["validation"][state][model],r["validation"][state]["measured"]) for r in rows]
    out={k:statistics.mean(abs(p[k]-m[k]) for p,m in pairs) for k in ("base_us","alt_us","saved_ms_step")}
    out["direction_matches"]=sum(p["saved_ms_step"]*m["saved_ms_step"]>0 for p,m in pairs)
    x,y=zip(*((p["saved_ms_step"],m["saved_ms_step"]) for p,m in pairs))
    out["rho"]=_spearman(x,y) if len(x)>1 and len(set(x))==len(set(y))==len(x) else None
    out["zero_gain_mae_ms_step"]=statistics.mean(map(abs,y))
    out["beats_zero_gain"]=out["saved_ms_step"]<out["zero_gain_mae_ms_step"]
    return out
  return dict(transfers=len(rows),mae={s:{k:errors(s,k) for k in ("width_only","route_adjusted")} for s in ("cold","warm")},
              rankable=False,reason="shared service scaling cannot predict a schedule reversal")


def forecast_audit(screens, forecast):
  """Back-test one registered baseline per prediction. Never mix session results with captured timings."""
  from boltbeam.search.gemm_calibration import _spearman
  rows=[]
  for item in forecast["rows"]:
    matches=[s for s in screens if s["base"]==item["symbol"] and s["window"]==forecast["window"]]
    if len(matches)!=1: raise ValueError("need one matched forecast screen per symbol")
    s,=matches
    prediction=item["proxy_saved_ms"]*1000
    reject_if(not math.isfinite(prediction) or any(r["base"]==s["base"] for r in rows), "duplicate or invalid forecast")
    rows.append(dict(base=s["base"],candidate=s["candidate"],predicted_us=prediction,
      measured_us={k:(s["first_pair_us"][k]+s["repeat_us"][k])/2 for k in ("cold","warm")}))
  x=[r["predicted_us"] for r in rows]
  if len(x)<2 or len(set(x))!=len(x): raise ValueError("need distinct predictions for rank audit")
  def summarize(y):
    return dict(rho=_spearman(x,y) if len(set(y))==len(y) else None,
                matched_direction=sum(a*b>0 for a,b in zip(x,y)),observed_us=sum(y))
  return dict(scope="proxy order on one capture mix only",rows=rows,predicted_us=sum(x),
              ranking={k:summarize([r["measured_us"][k] for r in rows]) for k in ("cold","warm")})


def reprice(cache,chip):
  """Use a verified map as the parsed operand cache. Only hardware rates may change."""
  reject_if(cache.get("schema")!=SCHEMA or not cache.get("ok") or not cache.get("measured_chip") or not cache.get("windows"), "need a passing operand map with measured chip facts")
  out=[]
  for w in cache["windows"]:
    rows=[]
    routing=w.get("routing",{})
    for r in w["kernels"]:
      old=r.get("roofline")
      if not old:
        if r.get("origin",{}).get("origin")=="generated": raise ValueError("missing cached generated operands")
        continue
      if old.get("missing"): raise ValueError(f"{r['symbol']}: incomplete operand cache")
      if "distinct_terms" in old:
        if not routing.get("receipt") or not routing.get("distinct"): raise ValueError("missing stored routing receipt")
        price={k:v for k,v in old.items() if k not in ("distinct_terms","binding_contributions_ms")}
      elif "width_terms" in old:
        price=dict(old,missing="runtime rows of tiled controller")
        del price["width_terms"]
      else:
        price=price_operands(service_limits(old,chip),old["launches_step"],old["now_ms"])
      rows.append(dict(r,roofline=price))
    price_controller_rows(rows,chip)
    if routing.get("distinct"):
      counts={k:{int(i):n for i,n in mix.items()} for k,mix in routing["distinct"].items()}
      price_routed_rows(rows,chip,counts,w["decode_steps"]["value"])
    for r in rows:
      if r["roofline"].get("missing"): raise ValueError(f"{r['symbol']}: {r['roofline']['missing']}")
    families=family_roofline(rows)
    prior=w["family_roofline"]
    reject_if(not families or families.keys()!=prior.keys() or any(v["rows"]!=prior[k]["rows"] for k,v in families.items()), "cached row coverage differs")
    if all("service_ms" not in g for g in prior.values()): check=family_roofline(rows,legacy=True)
    elif all("floor_basis" not in g for g in prior.values()): check=family_roofline([dict(r) for r in rows],old_cache=True)
    else: check=families
    if all(chip[k]==cache["measured_chip"][k] for k in chip) and check!=prior:
      raise ValueError(f"{w['window']}: identical chip inputs must reproduce cached family totals")
    out.append(dict(window=w["window"],depth=w["depth"],routing=routing,family_roofline=families,kernels=rows))
    if "step_ms" in w:
      out[-1]["step_account_ms"]=step_account(w)
      out[-1]["coverage"]=price_coverage(w,rows)
      out[-1]["step_floor"]=step_floor(dict(w,kernels=rows))
      if w.get("decode_identity"): out[-1]["throughput_sensitivity"]=throughput_sensitivity(w,families)
  ordered=sorted(out,key=lambda r:r["depth"])
  for prior,current in zip(ordered,ordered[1:]):
    a,b=(row.get("throughput_sensitivity",{}).get("identity") for row in (prior,current))
    if a and b:
      current["decode_change"]=dict(against=prior["window"],scope="descriptive, different requests",
                                    **step_identity.split(a,b))
  return dict(target=cache["target"],measured_chip=chip,windows=out,scope="decode operand floors on fixed trace and routing")


def extend_depth(cache, extra):
  """Test one additional depth against an admitted series. Never combine their session averages."""
  if not cache["ok"] or not cache["config"]["binary_sha256"] or any(cache[k]!=extra[k] for k in
      ("schema","engine","vendor","target","config","k","measured_chip","origin_source")):
    raise ValueError("different depth calibration or engine")
  single,=extra["windows"]
  check=kv_scaling([single])
  failed=[c for c in extra["checks"] if c.get("gate") and not c["ok"]]
  reject_if(extra["ok"] or failed!=[check] or single["window"] in {w["window"] for w in cache["windows"]}, "need one new depth with only the singleton scaling refusal")
  windows=cache["windows"]+[single]
  combined=kv_scaling(windows)
  if not combined["ok"]: raise ValueError("combined KV scaling failed")
  return dict(cache,windows=windows),combined


def kv_scaling(windows):
  """Compare bytes and service per launch, so a changing launch count cannot explain the trend."""
  samples=[]
  for w in sorted(windows,key=lambda w:w["depth"]):
    rows=[k["roofline"] for k in w["kernels"] if (k.get("roofline") or {}).get("kv_bytes_bounds")]
    n=sum(r["launches_step"] for r in rows)
    if not n: continue
    bounds=[sum(r["kv_bytes_bounds"][j]*r["launches_step"] for r in rows)/n for j in (0,1)]
    samples.append(dict(window=w["window"],depth=w["depth"],kv_bytes_launch=bounds,us_launch=sum(r["now_ms"] for r in rows)*1000/n))
  ok=len(samples)==len(windows)>1 and all(a["kv_bytes_launch"][1]<b["kv_bytes_launch"][0] and a["us_launch"]<b["us_launch"]
                                           for a,b in zip(samples,samples[1:]))
  return dict(check="valid full-attention KV bytes and service increase with depth",gate=True,ok=ok,samples=samples,
              why="non-overlapping required byte intervals and increasing GPU time per launch in every adjacent band")


def routed_window(tl,turns,wins,routes,observations=None,launch_slice=None):
  """Pair every selector to its consumer in signed launch order, then take the decode subset."""
  consumers={row["consumer"]:symbol for symbol,row in routes.items()}
  if len(consumers)!=len(routes) or set(consumers)&routes.keys(): raise ValueError("ambiguous router symbols")
  events=[]
  st=[win["decode"][0] for win in wins]
  position=0
  for s,_,name,_ in tl.kernels:
    ix=bisect.bisect_right(st,s)-1
    inside=ix>=0 and s<wins[ix]["decode"][1]
    measured=inside and (launch_slice is None or launch_slice[0]<=position<launch_slice[1])
    if name in routes or name in consumers: events.append((s,name,measured))
    position+=int(inside)
  if launch_slice and position<launch_slice[1]: raise ValueError("ledger extends beyond trace")
  counts=collections.Counter()
  groups=collections.defaultdict(collections.Counter)
  for t,win in zip(turns,wins,strict=True):
    start,end=tb.span_from_monotonic(tl,*t["span_ns"])
    i=t["i"]
    stream=observations.get(i,[]) if observations is not None else None
    idx=0
    pending=None
    for stamp,name,inside in events:
      if not start<=stamp<end: continue
      if name in consumers:
        if pending!=(consumers[name],inside): raise ValueError(f"turn {i}: unmatched expert launch {name}")
        pending=None
        continue
      if pending: raise ValueError(f"turn {i}: selector without consumer")
      pending=(name,inside)
      row=routes[name]
      if stream is not None and (idx>=len(stream) or stream[idx][0]!=row["entry"]):
        raise ValueError(f"turn {i}: routing replay diverges at dispatch {idx}, expected {row['entry']}")
      if inside:
        counts[row["entry"]]+=1
        if stream is not None:
          for key in (row["entry"],row["expert"]): groups[key][stream[idx][1]]+=1
      idx+=1
    if pending or not idx or (stream is not None and len(stream)!=idx): raise ValueError(f"turn {i}: incomplete routing stream")
  if not counts: raise ValueError("no signed decode routing launches")
  return dict(dispatches=dict(counts),distinct={key:dict(v) for key,v in groups.items()})


def price_routed_rows(rows,chip,counts,steps):
  """Choose the limiting resource per actual distinct count before weighting by its frequency."""
  for row in rows:
    old=row.get("roofline") or {}
    if old.get("op") not in operand_layout(old).get("distinct_ops",()): continue
    origin=row["origin"]
    key=origin["entry"]
    mix=counts.get(key,{})
    if not mix or not math.isclose(sum(mix.values()),old["launches_step"]*steps):
      raise ValueError(f"{key}: route observations differ from ledger launches")
    terms=[]
    costs=collections.Counter()
    for groups,num in sorted(mix.items()):
      part=operand_roofline(origin,chip,grid=row["grid"],observed_distinct=groups)
      if part.get("missing"): raise ValueError(part["missing"])
      limits=part["limits_ms_launch"]
      binding=max(limits,key=limits.get)
      costs[binding]+=limits[binding]*(num/steps)
      terms.append(dict(part,launches=num))
    floor=sum(costs.values())
    if floor>old["now_ms"]:
      old.update(missing=f"model error: {key} routed mixture exceeds measured service",floor_ms=None,gap_ms=None,binding=None)
      continue
    old.pop("missing",None)
    old.update(floor_ms=floor,gap_ms=old["now_ms"]-floor,binding=max(costs,key=costs.get),distinct_terms=terms,
               binding_contributions_ms=dict(costs))


def price_controller_rows(rows,chip):
  """A tiled up launch can represent multiple widths. Use its paired down grids within the same entry and phase."""
  counts=collections.defaultdict(collections.Counter)
  pending=[]
  for row in rows:
    r=row.get("roofline") or {}
    if operand_layout(r).get("matrix")!="controller" or not row["origin"].get("entry"): continue
    key=row["phase"],row["origin"]["entry"]
    if r["op"]=="down":
      for expr,n in zip(row["origin"]["math"]["grid"],row["grid"],strict=True):
        if expr=={"ne":[0,-1,1],"div":1}: counts[key][n]+=r["launches_step"]
    elif r["op"]=="up" and r.get("missing","").endswith("runtime rows of tiled controller"):
      pending.append((key,row))
  for key,row in pending:
    mix=counts[key]
    old=row["roofline"]
    total=old["launches_step"]
    if not total or not math.isclose(sum(mix.values()),total): continue
    m=row["origin"]["math"]
    lo,hi=m["facts"]["runtime_rows"]
    if min(mix)<lo or max(mix)>hi: continue
    limits=collections.Counter()
    terms=[]
    for n,freq in mix.items():
      facts=dict(m["facts"],runtime_rows=[n,n])
      part=operand_roofline(dict(math=dict(m,facts=facts)),chip,grid=row["grid"])
      if part.get("missing"): break
      terms.append(dict(part,width=n,launches_step=freq))
      bound=max(part["limits_ms_launch"],key=part["limits_ms_launch"].get)
      limits[bound]+=freq*part["limits_ms_launch"][bound]
    else:
      floor=sum(limits.values())
      if floor>old["now_ms"]:
        old.update(missing="model error: controller mixture exceeds measured service")
        continue
      old.pop("missing")
      old.update(floor_ms=floor,gap_ms=old["now_ms"]-floor,binding=max(limits,key=limits.get),width_terms=terms)


def trace_sensitivity(record,arm,window,plain,name,engine,folders=None):
  """Same-engine server clocks. Never allocate this difference to individual traced passes."""
  from boltbeam.workflow.session_ab import attribution_runs,untraced_runs
  base=attribution_runs(record,arm)
  reject_if(len(base)!=1 or not base[0].get("attribution"),"need one traced attribution arm")
  def signature(d,a):
    meta=d["inputs"]
    cfg=next((r for r in meta["arms"] if r["name"]==a["name"]),{})
    return (d["power_cap_w"],meta["session"]["sha256"],meta["engine"],meta["cache_state"],meta["history"],
            meta["server_argv"],meta["server_env"],cfg["flags"],cfg["env"],a["binary"]["sha256"],a["switches"])
  def prefix(a):
    return [tuple(t[k] for k in ("i","cache_n","prompt_n","predicted_n","draft_n","draft_accepted","sha256"))+(t.get("decode_steps"),)
            for t in a["turns"]]
  traced=base[0]
  ids=[t["i"] for t in traced["turns"] if t.get("win")==window]
  controls=untraced_runs(plain,name)
  for run in controls:
    fields="power session engine cache_state history server_argv server_env flags env binary switches".split()
    bad=[k for k,x,y in zip(fields,signature(record,traced),signature(plain,run),strict=True) if x!=y or x is None]
    reject_if(bad,"trace and plain differ or lack "+", ".join(bad))
    reject_if(prefix(traced)!=prefix(run),"trace and plain turn identity or draft totals differ")
  runs=[replay.llama_turns(r["turns"]) for r in (traced,*controls)]
  obs,*refs=window_identity(ids,runs,engine)
  reject_if(not obs or not all(refs),"no matched timed decode steps")
  host=[]
  if folders and _adapter_row(engine,"request_log"):
    from boltbeam.collectors.session_ab import log_of
    for folder,r in zip([folders[0]]+[folders[1]]*len(controls),(traced,*controls)):
      try: text=log_of(folder,r).read_text(errors="replace")
      except (OSError,KeyError,ValueError): text=""
      host.append([dict(turn=t["i"],**_request_counters(text,t,engine)) for t in r["turns"] if t["i"] in ids])
  return dict(host_traced_then_controls=host,turns=ids,depths=[t["depth"] for t in runs[0] if t["i"] in ids],traced_ms_step=obs["ms_per_step"],
              untraced=refs,extra_ms_step=[obs["ms_per_step"]-r["ms_per_step"] for r in refs],
              scope="Whole window only. Matching replies and draft totals do not prove identical per-step widths.")


def window_identity(turn_ids,runs,engine):
  """Exactly the turns timed in this window, including the same first-token convention."""
  result=[]
  for run in runs:
    subset=[t for t in run if t["i"] in turn_ids]
    if sorted(t["i"] for t in subset)!=sorted(turn_ids) or len(set(turn_ids))!=len(turn_ids):
      raise ValueError(f"missing or duplicate decode turns for window {turn_ids}")
    result.append(step_identity.identity(subset,engine))
  return result


def bind_window_timings(cache,runs):
  """Restore per-window yields only from timing records that reproduce the original map."""
  reject_if(not runs or [step_identity.identity(r,cache["engine"]) for r in runs]!=cache["identity"], "untraced decode totals differ from cached map")
  for w in cache["windows"]:
    local=window_identity(w["turns"],runs,cache["engine"])
    if not all(local) or [x["ms_per_step"] for x in local]!=w["untraced_runs_ms"] or w.get("decode_identity",local)!=local:
      raise ValueError(f"{w['window']}: untraced window differs from cached map")
    w["decode_identity"]=local


def throughput_sensitivity(w,families):
  """One exclusive gap at a time. Only credit intervals actually accounted for."""
  ids=w["decode_identity"]
  if not w["untraced_runs_ms"] or not ids or not all(ids): return {"unknown":"matched untraced decode runs required"}
  reject_if(len(ids)!=len(w["untraced_runs_ms"]) or any(x["ms_per_step"]!=ms for x,ms in zip(ids,w["untraced_runs_ms"])), "window decode identity disagrees with timing")
  x=ids[0]
  if any(y["excluded"] or (y["tokens"],y["steps"])!=(x["tokens"],x["steps"]) for y in ids): return {"unknown":"different token or step counts across window runs, or excluded turns"}
  n=w["decode_steps"]["value"]
  if n<=0 or (n>x["steps"] and w.get("verified_forwards")!=n+1) or x["steps"]!=w["counted_steps"]: return {"unknown":"unmatched traced step count"}
  ms=statistics.median(w["untraced_runs_ms"])*x["steps"]
  base=1000*x["tokens"]/ms
  rows={}
  for name,g in families.items():
    gap=g.get("rank_gap_ms")
    if gap is None or not 0<=gap*n<ms:
      rows[name]={"unknown":"missing or invalid exclusive gap"}
      continue
    rate=1000*x["tokens"]/(ms-gap*n)
    rows[name]=dict(gap_ms=gap,tok_s=rate,delta_tok_s=rate-base)
  same_draft=all(y.get("drafted_per_step")==x.get("drafted_per_step") for y in ids)
  identity=dict(ms_per_step=ms/x["steps"],tok_per_step=x["tokens"]/x["steps"],tok_s=base,
                acceptance=x.get("acceptance") if same_draft else None,
                drafted_per_step=x.get("drafted_per_step") if same_draft else None)
  return dict(tok_s_now=base,intervals=n,steps=x["steps"],tokens=x["tokens"],families=rows,identity=identity,
              assumption="one family at a time, fully exposed exclusive gap, fixed acceptance, never additive")


def family_roofline(rows,*,legacy=False,old_cache=False):
  """Attribute service bounds at the observed exclusive share for ranking. Keep physical step limits independent."""
  groups={}
  for row in rows:
    m=row.get("roofline")
    if not m: continue
    g=groups.setdefault(m["family"],dict(now_ms=0.,floor_ms=0.,gap_ms=0.,binding_ms=collections.Counter(),missing=set(),rows=0))
    g["rows"]+=1
    now=m["now_ms"] if legacy else row["ms_step"]
    share=1.
    if not (legacy or old_cache):
      g["floor_basis"]="fixed observed exclusive share per row"
      busy=row.get("busy_ms")
      if busy is not None:
        if busy!=m["now_ms"] or not 0<=now<=busy+1e-12 or busy<0:
          raise ValueError(f"{row.get('symbol')}: inconsistent measured service and exclusive time")
        if busy: share=now/busy
      if not m.get("missing") and not 0<=m["floor_ms"]<=m["now_ms"]+1e-12:
        raise ValueError(f"{row.get('symbol')}: physical floor exceeds measured service or is invalid")
      row["exclusive_floor_ms"]=None if m.get("missing") else share*m["floor_ms"]
      g["service_floor_ms"]=g.get("service_floor_ms",0.)+(0. if m.get("missing") else m["floor_ms"])
    if not legacy:
      g["service_ms"]=g.get("service_ms",0.)+m["now_ms"]
      conflicts=g.setdefault("floor_conflicts",[])
      row["exclusive_gap_ms"]=None if m.get("missing") or now<share*m["floor_ms"] else now-share*m["floor_ms"]
      if not m.get("missing") and now+1e-12<share*m["floor_ms"]:
        conflicts.append(dict(symbol=row["symbol"],phase=row["phase"],excess_ms=share*m["floor_ms"]-now))
    g["now_ms"]+=now
    if m.get("missing"):
      g["missing"].add(m["missing"])
    else:
      g["floor_ms"]+=share*m["floor_ms"]
      g["gap_ms"]+=m["gap_ms"] if legacy else now-share*m["floor_ms"]
      terms=m.get("binding_contributions_ms") or {m["binding"]:m["floor_ms"]}
      g["binding_ms"].update({k:share*v for k,v in terms.items()})
  for g in groups.values():
    g["missing"]=sorted(g["missing"])
    if g["missing"]: g.update(floor_ms=None,gap_ms=None,binding=None)
    else: g["binding"]=max(g["binding_ms"],key=g["binding_ms"].get)
    if not legacy:
      if g["missing"] and not old_cache: g["service_floor_ms"]=None
      g["rankable"]=not g["missing"] and not g["floor_conflicts"]
      g["rank_gap_ms"]=g["gap_ms"] if g["rankable"] else None
  return groups if legacy else dict(sorted(groups.items(),key=lambda x:-(x[1]["gap_ms"] or 0)))


def kernel_ident(symbol:str, demangled:str | None, block:str | None, grid:list[int], keys:dict[str, Any] | None) -> dict[str, Any]:
  """A launch's key, template, block, origin and compute families (workflow/kernel_keys)."""
  tpl = kk.template_of(demangled, symbol)
  rs, index = (keys or {}).get("rules"), (keys or {}).get("index") or {}
  return {"key": kk.key(symbol, tpl, block, grid), "template": tpl, "block": block or kk.UNKNOWN,
          "origin": kk.origin_of(symbol, demangled, index, rs) if rs else {"origin": kk.UNKNOWN, "by": "no rules given"},
          "families": kk.families_of(symbol, demangled, index, rs) if rs else []}


def kernel_rows(cls:dict[tuple, dict[str, Any]]) -> list[dict[str, Any]]:
  """The window's per-kernel rows (one a key and phase), largest first: key, origin, compute families, class, phase, launches
  a step, us a launch (exclusive), ms a step (exclusive), the key's own summed duration a step (busy_ms) and mean duration
  a launch (us_mean), its launches a step (min, median, max), bytes a launch and formats. The ledger row a key sits in is
  one unit (kernel_ledger.groups: the name, grid and what the key's template states: format, rows per block, columns), so
  its formats are the key's own; where one row holds several keys of one unit (row_shared: other blocks or fusion flags),
  bytes a launch are the unit's mean. shapes: the joined tensors' K x N with their launches a forward (header tensors x
  applications); unjoined: why a matmul key joined no tensor."""
  out = []
  for g in cls.values():
    for k in g["kernels"]:
      n, own = k["launches"], k.get("own") or {}
      out.append({"key": k["key"], "symbol": k["kernel"], "template": k["template"], "block": k["block"], "grid": list(k["grid"]), "origin": k["origin"],
                  "families": k["families"], "class": k["class"], "phase": k["phase"], "launches_step": n, "us_launch": k["ms"] / n * 1e3 if n else None,
                  "ms_step": k["ms"], "busy_ms": own["us_mean"] * n / 1e3 if own.get("us_mean") is not None else None, "us_mean": own.get("us_mean"),
                  **({"roofline":k["model"]} if k.get("model") else {}),
                  **({"dynamic_product":k["dynamic_product"]} if k.get("dynamic_product") else {}),
                  "per_step": own.get("per_step"), "bytes_launch": k["bytes"] / n if n and k["bytes"] is not None else None, "formats": k["formats"],
                  "row_shared": k["row_shared"], "floor_ms": k["row_floor_ms"], "cp_ms": k["cp_ms"], "unit": k.get("unit", ""), "shapes": k.get("shapes") or [], "layer": k.get("layer"),
                  "joined": k.get("joined"), **({"unjoined": k["unjoined"]} if k.get("unjoined") else {}),
                  **{q: k[q] for q in ("reads", "by_count", "bound", "serves_columns", "columns_why", "kv_formats", "observed_columns", "dispatch") if k.get(q)}})
  return sorted(out, key=lambda r: -r["ms_step"])


def add_row(g:dict[str, Any], r:dict[str, Any], x:dict[str, Any], w:float, serves:dict[str, Any], phase:str, gen:str | None,
            ident:dict[str, Any] | None = None, lw:float | None = None) -> None:
  """One ledger row's figures into its (phase, class) roll-up: launches and bytes x lw (the key's share of the row's
  launches), time-derived figures x w (its share of the row's time); lw defaults to w."""
  lw = w if lw is None else lw
  ms, lim, lims = x["time_ms"]["value"] * w, x["limit_ms"], x.get("limits") or {}
  if model:=(ident or {}).get("model"):
    n=x["launches"]["value"]*lw
    busy=(ident["own"].get("us_mean") or 0)*n/1000
    ident["model"]=price_operands(model,n,busy)
  g["launches"] += x["launches"]["value"] * lw
  g["now_ms"] += ms
  g["rows"] += 1
  cp = (x.get("critical_path_ms") or {}).get("value")
  g["cp_ms"] += (cp or 0.0) * w
  g["cp_known"] &= cp is not None
  g["sd"] = None if g["sd"] is None or x["time_ms"].get("step_sd") is None else g["sd"] + x["time_ms"]["step_sd"] * w
  sc = lambda v: None if v is None else v * w  # noqa: E731
  g["kernels"].append({"kernel": r["kernel"], "grid": r["grid"], "phase": phase, "launches": x["launches"]["value"] * lw, "ms": ms, "step_sd": sc(x["time_ms"].get("step_sd")),
                       "limit_ms": sc(lim["value"]), "label": lim["label"], "floor_ms": sc(x["floor_ms"]["value"]),
                       "launch_bytes_ms": sc((lims.get("launch_bytes_ms") or {}).get("value")), "row_floor_ms": sc((lims.get("floor_ms") or {}).get("value") or 0.0), "binding": (lims.get("floor_ms") or {}).get("binding"),
                       "structure_ms": sc((lims.get("structure_ms") or {}).get("value")),
                       "cp_ms": sc(cp), "bytes": None if x["bytes"]["value"] is None else x["bytes"]["value"] * lw, "formats": sorted({s["format"] for s in serves.get("tensors", [])}), **(ident or {})})
  for q in LIMITS:
    g["limits"][q] += ((lims.get(q + "_ms") or {}).get("value") or 0.0) * w
  if (b := (lims.get("floor_ms") or {}).get("binding")):
    g["binding"][b] += lims["floor_ms"]["value"] * w
    g["launch_part_ms"] = g.get("launch_part_ms", 0.0) + (lims["floor_ms"].get("launch_part_ms") or 0.0) * w
    for q, v in lims["floor_ms"].get("refuted") or []:
      g.setdefault("refuted", collections.Counter())[q] += v * w
  if lim["value"] is None:
    g["no_bytes_ms"] += ms
    g["launch_floor_ms"] += (x["floor_ms"]["value"] or 0.0) * w
  else:
    g["floor_ms"] += lim["value"] * w
    g["bytes"] += x["bytes"]["value"] * lw
    g["floor_labels"].add(lim["label"])
    tw = sum(s.get("bytes") or 0 for s in serves.get("tensors", []))
    for s in serves.get("tensors", []) if tw and r["op"] in kl.MATMUL else []:  # the row's bytes by its tensors' formats
      f = g["fmt_bytes"][s["format"]]
      f[0], f[1] = formats.status("search", s["format"], op=r["op"])[0], f[1] + x["bytes"]["value"] * w * (s.get("bytes") or 0) / tw
  cov = x["coverage"]
  g["propose_ms"] += ms if cov["search_can_propose"] else 0.0
  for m in cov["missing"]:
    g["missing"][m] += ms
  g.setdefault("by", collections.Counter())[cov.get("by") or "tables"] += ms
  if cov.get("disagree"):
    g.setdefault("disagree", collections.Counter())[cov["disagree"]] += ms
  if gen:
    g["generated"].add(gen)


# --- prefill ------------------------------------------------------------------------------------------------------

def prefill_turns(tl:tb.Timeline, wins:list[tuple[int, int]], t:dict[str, Any], rows:list[tuple[re.Pattern, str]], phase_row:dict[str, Any],
                  shapes:list[dict[str, Any]], fams_rules:list, vocab:int | None, layers:int | None, apart:list[bool] | None = None) -> dict[str, Any]:
  """Per prefill turn (mean over the window's turns): ms per (phase, class), exclusive with copies in the walk (their busy
  time is the row `copies`), and the target's passes (its most launched attention kernel / the attention layers). The
  draft's launches: with apart (time_budget.backend_split, aligned with tl.kernels; the engine's prefill_phase row says
  the draft runs in its own context) those on the draft's backend; without it (an export with no graph facts) those on
  another trace stream than the window's most used (said in `split`: a captured graph runs on its own streams, so this
  marks a target's graph launches as the draft's). per_turn: each turn's window ms, kernel union and idle ms by part."""
  ks = sorted((s, e, n, st, g, j) for j, ((s, e, n, st), g) in enumerate(zip(tl.kernels, tl.grids or [(0, 0, 0)] * len(tl.kernels))))
  cs = sorted((c["start_ns"], c["end_ns"], c.get("bytes") or 0, c["kind"], c.get("stream")) for c in tl.copies)
  kst, cst = [k[0] for k in ks], [c[0] for c in cs]
  acc, passes, per_turn = collections.Counter(), 0.0, []
  grids = collections.Counter()
  draft_apart = phase_row.get("draft") in ("other_backends", "other_streams")
  for a, b in wins:
    kk, cc = ks[bisect.bisect_left(kst, a):bisect.bisect_left(kst, b)], cs[bisect.bisect_left(cst, a):bisect.bisect_left(cst, b)]
    main = collections.Counter(k[3] for k in kk).most_common(1)[0][0] if kk else None
    fams = tb.launch_families([k[:4] for k in kk], fams_rules)
    heads = set(tb.output_layers([(k[2], k[4]) for k in kk], shapes, vocab)) if vocab else set()
    ops = sorted([(k[0], k[1], i, "k") for i, k in enumerate(kk)] + [(c[0], c[1], i, "c") for i, c in enumerate(cc)])
    names: list[tuple[str, str] | None] = [None] * len(kk)
    index = tb.shape_index((k[2] for k in kk), shapes)
    cur, turn = a, collections.Counter()
    for s, e, i, kind in ops:
      add = max(0, min(e, b) - max(s, cur)) / 1e6
      cur = max(cur, e)
      if kind == "c":
        acc[("copies", "copies")] += add
        turn["copies"] += add
        continue
      name, stream, j = kk[i][2], kk[i][3], kk[i][5]
      sr = index[name]
      c = class_of(t, rows, name, sr.get("family", fams[i]), sr.get("op"), None, i in heads, joined=False)
      off = apart[j] if apart is not None else stream != main
      names[i] = ("draft" if draft_apart and off else "target", c)
      acc[names[i]] += add
      grids[(*names[i], math.prod(kk[i][4]))] += 1
      turn[names[i][0]] += add
    att = collections.Counter(k[2] for k, c in zip(kk, names) if c == ("target", "attention"))
    passes += att.most_common(1)[0][1] / layers if att and layers else 0
    busy = sum(turn.values())
    per_turn.append({"window_ms": (b - a) / 1e6, "busy_ms": busy, "idle_ms": max(0.0, (b - a) / 1e6 - busy), **{q: v for q, v in turn.items()},
                     "attention_kernel": att.most_common(1)[0][0] if att else None})   # the pass marker ttft_view splits the prefill by
  n = max(1, len(wins))
  split = "the draft's own backend (submit streams: a graph's kernels by its launching call's stream)" if apart is not None else \
          "trace streams other than the window's most used (no graph facts in the export: a target graph's launches count as the draft's)"
  return {"ms": {k: v / n for k, v in acc.items()}, "passes": passes / n if layers else None, "split": split if draft_apart else "none (the engine's prefill_phase row names no draft split)",
          "grids": [{"phase":ph, "class":cls, "blocks":blocks or None, "launches_turn":count/n} for (ph,cls,blocks), count in grids.items()],
          "per_turn": per_turn}


def _backend_intervals(windows, turns):
  # A single predicted token comes from prefill. Its nominal decode timer
  # can be nonzero even though there was no decode launch.
  phase="prefill" if turns and all(t.get("tokens")==1 for t in turns) else "decode"
  return [w[phase] for w in windows]


def backends_of(tl:tb.Timeline, tw:list[dict[str, Any]], shapes:list[dict[str, Any]], vocab:int | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
  """A capture's submit streams and backend split over its turns' decode windows (else prefill), the draft's backend
  being the busiest other stream that launches an output layer (time_budget.backend_split)."""
  sub = tb.submit_streams(tl)
  if "refused" in sub:
    return sub, None
  ws = [y for y in tb.turn_windows(tl, tw) if y]
  heads = set(tb.output_layers(list(zip((k[2] for k in tl.kernels), tl.grids)), shapes, vocab)) if vocab and tl.grids else set()
  return sub, tb.backend_split(tl, sub["kernels"], _backend_intervals(ws,tw), heads)


def prefill_view(pf:dict[str, Any]) -> dict[str, Any]:
  """A window's prefill views as the record keeps them (JSON: ms keyed "phase/class"): split, per-turn rows, host idle."""
  return {**{q: v for q, v in pf.items() if q != "ms"}, "ms": {f"{ph}/{c}": v for (ph, c), v in pf["ms"].items()},
          "label": "measured: traced ms a turn (exclusive, copies in the walk), the prefill windows of the traced turns"}


def prefill_window(tl:tb.Timeline, tw:list[dict[str, Any]], w:str, t:dict[str, Any], rows:list, phase_row:dict[str, Any], shapes:list,
                   fams_rules:list, vocab:int | None, layers:int | None, occ:dict[str, Any], split:tuple, server_log:str | None = None,
                   engine:str | list[str] = "") -> dict[str, Any]:
  """A window's prefill views with no decode cut (a refused ledger): backends, the split, per-turn rows, host idle, waves,
  the time to first token (ttft_view)."""
  placed = [(x, y) for x, y in zip(tw, tb.turn_windows(tl, tw)) if y]
  sub, bk = split
  pf = prefill_turns(tl, [y["prefill"] for _, y in placed], t, rows, phase_row, shapes, fams_rules, vocab, layers, bk["apart"] if bk else None)
  for row, (x, _) in zip(pf["per_turn"], placed):
    row.update({"turn": x["i"], "depth": x["depth"], "prompt_n": x["prompt_n"], "prompt_ms": x["prompt_ms"]})
  pf["host"] = prefill_host(tl, [y["prefill"] for _, y in placed])
  return {"window": w, "prefill_view": prefill_view(pf), "waves": {"prefill": waves(tl, [y["prefill"] for _, y in placed], occ, max(1, len(placed)), "turn")},
          "ttft_view": ttft_view(tl, tw, tb.turn_windows(tl, tw), bk["apart"] if bk else None, pf["per_turn"], layers, server_log, engine),
          "backends": {"target": str(bk["target"]), "draft": str(bk["draft"]), "busy_ms": bk["busy_ms"], "by": sub["by"], "disagree": sub["disagree"]} if bk else {"refused": sub["refused"]}}


def prefill_host(tl:tb.Timeline, wins:list[tuple[int, int]]) -> dict[str, Any]:
  """Host idle in the prefill windows a turn: every gap between GPU operations, attributed by the call in flight
  (time_budget.attribute_gaps with the prefill cause rows, as host_idle does for decode)."""
  if not wins:
    return {"refused": "no prefill window in the trace"}
  rows, cpu, _ = tb.causes(decode=False)
  by_cause, idle, lead = collections.Counter(), 0.0, 0.0
  for a, b, au, cl, kernels in _host_windows(tl, wins):
    first = [(a, au[0][0])] if au and au[0][0] > a else [(a, b)] if not au else []
    lead += sum(y - x for x, y in first) / 1e6
    tail = [(au[-1][1], b)] if au and au[-1][1] < b else []
    for g in tb.attribute_gaps(first + tb.idle_gaps(au) + tail, cl, kernels, rows, cpu):
      idle += (g["end_ns"] - g["start_ns"]) / 1e6
      by_cause.update({c: ns / 1e6 for c, ns in g["causes"].items()})
  n, src = len(wins), f"{pathlib.Path(tl.source).name}: prefill windows, {len(wins)} turns, traced"
  return {"idle_ms": measured(idle / n, src), "before_first_op_ms": measured(lead / n, src),
          "by_cause_ms": {c: measured(v / n, src) for c, v in by_cause.most_common()}}


def after_prefill(tl:tb.Timeline, wins:list[dict[str, tuple[int, int]]], roles:list[str], passes:list[int], n:int) -> dict[str, Any]:
  """Each turn's first n verify passes after its prefill against the rest of its decode: ms a step (verify start to the
  next verify's start; the first from the decode window's start), GPU busy and idle ms a step, both measured over the
  traced turns. A step here is a verify-to-verify interval (the engine's step: one verify each)."""
  order = sorted(range(len(tl.kernels)), key=lambda j: tl.kernels[j][:2])
  st = [tl.kernels[j][0] for j in order]
  ops = sorted([(s, e) for s, e, *_ in tl.kernels] + [(c["start_ns"], c["end_ns"]) for c in tl.copies])
  ost = [o[0] for o in ops]
  acc = {q: {"steps": 0, "ms": 0.0, "busy": 0.0} for q in ("first", "rest")}
  for w in wins:
    a, b = w["decode"]
    idx = order[bisect.bisect_left(st, a):bisect.bisect_left(st, b)]
    vs, seen = [], set()
    for j in idx:
      if roles[j] == "verify" and passes[j] not in seen:
        seen.add(passes[j])
        vs.append(tl.kernels[j][0])
    bounds = [a] + vs[1:] + [b]
    for k, (x, y) in enumerate(zip(bounds, bounds[1:])):
      u = tb.union(ops[bisect.bisect_left(ost, x):bisect.bisect_left(ost, y)])
      q = acc["first" if k < n else "rest"]
      q["steps"] += 1
      q["ms"] += (y - x) / 1e6
      q["busy"] += sum(min(e, y) - max(s, x) for s, e in u if e > x and s < y) / 1e6
  src = f"{pathlib.Path(tl.source).name}: decode windows of {len(wins)} turns, verify-to-verify, traced"
  return {"n": n, **{q: {"steps": v["steps"], "ms_step": measured(v["ms"] / v["steps"], src) if v["steps"] else unknown("a step in this part of the turns"),
                         "busy_ms": measured(v["busy"] / v["steps"], src) if v["steps"] else unknown("a step"),
                         "idle_ms": measured((v["ms"] - v["busy"]) / v["steps"], src) if v["steps"] else unknown("a step")} for q, v in acc.items()}}


# --- time to first token ------------------------------------------------------------------------------------------

TTFT_PHASES = ("host before the first GPU call", "GPU setup before the prompt timer", "prefill (the engine's prompt timer)",
               "after prefill to the first text")   # contiguous on the trace's clock, in this order: they sum to the TTFT
TTFT_SOURCE = ("the client's clock (session-ab: last request byte to the first streamed text, span_ns on the host monotonic clock) "
               "placed on the trace by its monotonic origin; the prompt timer is the engine's prompt_ms window (time_budget.turn_windows)")


def _adapter_row(engine:str | list[str], key:str) -> dict[str, Any] | None:
  """The first of the engine's keys whose data/engine_adapters.json row has `key`."""
  rows = owner_rows(DATA / "engine_adapters.json")["engines"]
  return next((r[key] for e in tb.engine_keys(engine) if key in (r := rows.get(e) or {})), None)


def request_log(text:str | None, engine:str | list[str], tokens:int | None, row:dict[str, Any] | None = None) -> dict[str, Any]:
  """One request's own server lines (the adapter's request_log row): each mark's time on the log's clock and the span
  between consecutive marks found, the request's block found by its prompt token count (the row's `turn` line, whose
  named group `tokens` must equal the turn's prompt_tokens on exactly one line). {refused: why} when the adapter has no
  row, there is no log, or no single block matches. The log's clock has no common origin with the trace: only spans."""
  row = row if row is not None else _adapter_row(engine, "request_log")
  if not row:
    return {"refused": f"{'/'.join(tb.engine_keys(engine))}: the engine's adapter reads no request lines (data/engine_adapters.json request_log), "
                       "so the host time before the first GPU call stays one span"}
  if text is None:
    return {"refused": "no server log (--server-log, or the record's logs/ folder)"}
  if tokens is None:
    return {"refused": "the turn has no prompt_tokens (the request's block in the log is found by them)"}
  stamp, turn = re.compile(row["stamp"]), re.compile(row["turn"])
  ls = [(sum(float(m[g] or 0) * s for g, s in (("min", 6e7), ("s", 1e6), ("ms", 1e3), ("us", 1.0))), ln) for ln in text.splitlines() if (m := stamp.match(ln))]
  heads = [i for i, (_, ln) in enumerate(ls) if turn.search(ln)]
  hits = [i for i in heads if int(turn.search(ls[i][1])["tokens"]) == tokens]
  if len(hits) != 1:
    return {"refused": f"{len(hits)} request blocks in the log hold {tokens} prompt tokens (one is needed)"}
  h = hits[0]
  lo = max((i for i in heads if i < h), default=-1)
  marks = []
  for m in row["marks"]:
    rx = re.compile(m["line"])
    i = next((i for i in range(h, lo, -1) if rx.search(ls[i][1])), None)
    if i is not None:
      marks.append({"name": m["name"], "means": m["means"], "us": ls[i][0]})
  spans = [{"what": f"{a['name']} -> {b['name']}", "means": b["means"], "ms": (b["us"] - a["us"]) / 1e3} for a, b in zip(marks, marks[1:])]
  return {"marks": [x["name"] for x in marks], "missing": [m["name"] for m in row["marks"] if m["name"] not in {x["name"] for x in marks}],
          "spans": spans, "ms": sum(s["ms"] for s in spans), "where": row["where"]}


def _busy(tl:tb.Timeline, a:int, b:int, apart:list[bool] | None) -> dict[str, float]:
  """[a, b) of a trace split exclusively, ms: target and draft kernels (apart: the draft's backend, aligned with
  tl.kernels; none: all target), copies, and host idle (no GPU operation running)."""
  ops = sorted([(s, e, "draft" if apart is not None and apart[j] else "target") for j, (s, e, _, _) in enumerate(tl.kernels) if e > a and s < b] +
               [(c["start_ns"], c["end_ns"], "copies") for c in tl.copies if c["end_ns"] > a and c["start_ns"] < b])
  out, cur = collections.Counter({"target": 0.0, "draft": 0.0, "copies": 0.0}), a
  for s, e, q in ops:
    add = max(0, min(e, b) - max(s, cur))
    out[q] += add / 1e6
    cur = max(cur, min(e, b))
  out["host idle"] = (b - a) / 1e6 - sum(out.values())
  return dict(out)


PASS_SPACING = 8  # a jump in the attention kernel's launch spacing past this x its median marks a new pass (no header layer count)


def _passes(tl:tb.Timeline, a:int, b:int, name:str | None, layers:int | None) -> list[int]:
  """The prefill window's pass starts after its first: a pass launches the target's attention kernel once a layer, so
  every `layers` launches of `name` close one (with no layer count, a jump in their spacing: PASS_SPACING); the next starts at the longest GPU-idle gap before its first launch (the
  host building it), else at that launch."""
  if not name: return []
  st = sorted(s for s, e, n, _ in tl.kernels if n == name and a <= s < b)
  if layers:
    groups = [st[i:i + layers] for i in range(0, len(st), layers)]
  else:   # no layer count in the header: a pass ends where the launch spacing jumps past PASS_SPACING x its median (the host between passes)
    d = [y - x for x, y in zip(st, st[1:])]
    m = statistics.median(d) if d else 0
    groups, cur = [], st[:1]
    for x, dx in zip(st[1:], d):
      if m and dx > PASS_SPACING * m:
        groups.append(cur)
        cur = []
      cur.append(x)
    groups += [cur] if cur else []
  ops = tb.union([(s, e) for s, e, *_ in tl.kernels if e > a and s < b] + [(c["start_ns"], c["end_ns"]) for c in tl.copies if c["end_ns"] > a and c["start_ns"] < b])
  cuts = []
  for prev, nxt in zip(groups, groups[1:]):
    lo, hi = prev[-1], nxt[0]
    gaps = [(y - x, x) for x, y in tb.idle_gaps([u for u in ops if u[1] >= lo and u[0] <= hi]) if x >= lo and y <= hi]
    cuts.append(max(gaps)[1] if gaps else hi)
  return cuts


def ttft_turn(tl:tb.Timeline, x:dict[str, Any], y:dict[str, tuple[int, int]], apart:list[bool] | None, att:str | None, layers:int | None,
              log:dict[str, Any]) -> dict[str, Any]:
  """One traced turn's time to first token on the trace's clock, every ms in a phase (TTFT_PHASES): t_sent (the
  client's last request byte), the first GPU API call after it, the prompt timer's start and end (the engine's
  prompt_ms window), t_first (the first streamed text). A boundary out of order is clamped to its neighbours, so the
  phases still sum to the TTFT; unattributed_ms is TTFT less their sum (0 unless a clamp cut the turn short)."""
  s0 = tb.span_from_monotonic(tl, *x["span_ns"])[0]
  sent = s0 + int((x.get("send_ms") or 0.0) * 1e6)
  first = sent + int(x["ttft_ms"] * 1e6)
  c0 = next((s for s, _, _ in tl.calls if s >= sent), first)
  p0, p1 = y["prefill"]
  bs = [sent]
  for v in (min(c0, p0), p0, p1, first):
    bs.append(min(max(v, bs[-1]), first))
  phases = []
  for name, (a, b) in zip(TTFT_PHASES, zip(bs, bs[1:])):
    ph = {"phase": name, "ms": (b - a) / 1e6, "split": _busy(tl, a, b, apart) if b > a else {}}
    if name == TTFT_PHASES[0]:
      ph["log"] = log
      if "refused" not in log:   # the log's spans inside it; the rest has no common clock between the log and the trace
        ph["parts"] = [{"what": s["what"], "means": s["means"], "ms": s["ms"]} for s in log["spans"]] + \
                      [{"what": "rest", "means": "before the first log mark and after the last one until the first GPU call (no common clock between the log and the trace)",
                        "ms": ph["ms"] - log["ms"]}]
    if name == TTFT_PHASES[2] and b > a:
      cuts = [c for c in _passes(tl, a, b, att, layers) if a < c < b]
      ph["passes"] = [{"pass": i + 1, "ms": (q - p) / 1e6, **_busy(tl, p, q, apart)} for i, (p, q) in enumerate(zip([a, *cuts], [*cuts, b]))] if cuts or att else []
    if name == TTFT_PHASES[3] and b > a:
      last = max((min(e, b) for s, e, *_ in tl.kernels if a <= s < b), default=a)
      ph["after_last_gpu_op_ms"] = (b - last) / 1e6
    phases.append(ph)
  return {"turn": x["i"], "ttft_ms": x["ttft_ms"], "send_ms": x.get("send_ms"), "phases": phases,
          "unattributed_ms": x["ttft_ms"] - sum(p["ms"] for p in phases)}


def ttft_view(tl:tb.Timeline, tw:list[dict[str, Any]], wins:list[dict[str, tuple[int, int]] | None], apart:list[bool] | None,
              per_turn:list[dict[str, Any]], layers:int | None, server_log:str | None, engine:str | list[str]) -> dict[str, Any]:
  """A window's traced turns from the request to the first text (ttft_turn), and their mean by phase. per_turn: the
  prefill view's rows of the same placed turns (their attention kernel marks the passes)."""
  placed = [(x, y) for x, y in zip(tw, wins) if y]
  if not placed:
    return {"refused": "no traced turn placed on the trace"}
  if tl.monotonic_origin_ns is None or any(x.get("ttft_ms") is None for x, _ in placed):
    return {"refused": "the trace has no monotonic origin, or a turn has no client TTFT (session-ab's ttft_ms)"}
  rows = [ttft_turn(tl, x, y, apart, (r or {}).get("attention_kernel"), layers, request_log(server_log, engine, x.get("prompt_tokens")))
          for (x, y), r in zip(placed, [*per_turn, *[None] * len(placed)])]
  n = len(rows)
  mean = {p: sum(r["phases"][i]["ms"] for r in rows) / n for i, p in enumerate(TTFT_PHASES)}
  return {"turns": rows, "ms": mean, "ttft_ms": sum(r["ttft_ms"] for r in rows) / n, "unattributed_ms": sum(r["unattributed_ms"] for r in rows) / n,
          "source": TTFT_SOURCE, "label": "measured: client clock and trace, the traced turns"}


def exec_split(ks:list[tuple[int, int, str, Any]]) -> list[int]:
  """Each launch's executing ns: its duration less its wait on the launches ahead of it on its own trace stream. A
  stream runs its launches in order, so a launch that starts before the stream's earlier launches have ended (a
  dependent launch started early) waits until they end: waiting = the part of [start, end) before the latest end among
  them, executing = the rest; over one stream the executing ns sum to that stream's union. Launches of different
  trace streams at one instant both execute (a CUDA graph's branches, another backend's queue). A bound: work a
  launch does ahead of its wait instruction, or with none, counts as waiting; the kernel's machine code settles it."""
  out, last = [0] * len(ks), {}
  for j in sorted(range(len(ks)), key=lambda j: ks[j][:2]):
    s, e, _, q = ks[j]
    m = last.get(q, s)
    out[j], last[q] = max(0, e - max(s, m)), max(e, m)
  return out


def kernel_list(tl:tb.Timeline, turns:list[dict[str, Any]], engine:str | list[str], vendor:str | None) -> dict[str, Any]:
  """Every kernel name in a capture's traced turns, per part (decode, prefill): launches and busy ms a turn, its family
  and class by the engine's rows as they stand (needs no rows: a name none takes is `other`), largest first; and the
  turns' decode tokens and accepted drafts, so a once-a-pass kernel's launches can be held to them. For an engine
  with no rows yet, or to check a new one's (the map's --list-kernels). exec_ms_turn: its executing ms (exec_split)."""
  t, (rows, _) = table(), engine_rows(table(), engine)
  wins = [w for w in tb.turn_windows(tl, turns) if w]
  sub = tb.submit_streams(tl)   # each part split by submit stream (the target's, each other queue, unresolved) when the export has the graph facts
  bk = tb.backend_split(tl, sub["kernels"], _backend_intervals(wins,turns)) if "refused" not in sub else None
  who = [None if not bk else " unresolved" if q is None else " target" if q == bk["target"] else f" queue {q}" for q in sub.get("kernels") or [None] * len(tl.kernels)]
  ks = sorted(zip(tl.kernels, tl.grids or [None] * len(tl.kernels), who, exec_split(tl.kernels)))
  fams = tb.launch_families([k[0] for k in ks], tb.families_for(engine, vendor))
  st, acc = [k[0][0] for k in ks], collections.defaultdict(lambda: [0, 0.0, "", 0.0])
  for w in wins:
    for part, (a, b) in w.items():
      for i in range(bisect.bisect_left(st, a), bisect.bisect_left(st, b)):
        (s, e, nm, _), g, off, x = ks[i]
        r = acc[(part + (off or ""), nm, tuple(g) if g else None)]
        r[0], r[1], r[2], r[3] = r[0] + 1, r[1] + (e - s) / 1e6, fams[i], r[3] + x / 1e6
  n = max(1, len(wins))
  return {"turns": len(wins), "tokens": sum(x["tokens"] for x in turns) / n, "accepted": sum(x["accepted"] for x in turns) / n,
          "rows": sorted(({"part": p, "name": nm, "grid_x": gx[0] if gx else None, "grid": list(gx) if gx else None, "launches_turn": c / n, "ms_turn": ms / n, "family": f,
                           "class": class_of(t, rows, nm, f, None, None, False, joined=False), "exec_ms_turn": x / n}
                          for (p, nm, gx), (c, ms, f, x) in acc.items()),
                         key=lambda r: (r["part"], -r["ms_turn"]))}


OVERLAP_COLUMNS = ("pairs", "early", "early_ms", "gaps", "gap_ms", "underfilled", "unit_idle_ms")


def cycle_overlap(tl:tb.Timeline, idx:list[int], sub:list[Any], roles, units:int | None, acc:dict[str, list[float]], tot:collections.Counter) -> None:
  """One decode window's launches (idx) added to the cycle view's overlap record. tot: summed durations = the union
  (kernels_ms) + same_stream (a launch running while an earlier launch of its own submit stream runs: an early start,
  its wait on that launch included) + cross_stream (launches of different submit streams at once). acc, by the role of
  the later launch, for each launch and the launch ahead of it in the same launching call (one CUDA graph launch):
  [pairs, early starts, early ms (start to the earlier launch's end), gaps, gap ms (the earlier launch's end to its
  start: the GPU ran neither), launches on fewer blocks than the device has units, unit-idle ms]. Unit-idle ms: a
  launch's exclusive time x (1 - min(1, blocks / units)): no block of it sat on that share of the units, so the sum
  bounds from above what running independent launches side by side could take off the union (durations held)."""
  ks, grids, cor = tl.kernels, tl.grids, tl.kernel_correlations
  by:dict[Any, list[int]] = {}
  for j in sorted(idx, key=lambda j: ks[j][0]): by.setdefault(sub[j], []).append(j)
  each = [tb.length(tb.union((ks[j][0], ks[j][1]) for j in js)) for js in by.values()]
  al, summed = tb.length(tb.union((ks[j][0], ks[j][1]) for j in idx)), sum(ks[j][1] - ks[j][0] for j in idx)
  tot.update({"summed_ms": summed / 1e6, "same_stream_ms": (summed - sum(each)) / 1e6, "cross_stream_ms": (sum(each) - al) / 1e6})
  own, _ = tb.kernel_families([ks[j] for j in idx], [], [str(j) for j in idx])
  for js in by.values():
    for p, j in zip([None, *js], js):
      pair = p is not None and bool(cor) and cor[p] == cor[j]
      d = ks[j][0] - ks[p][1] if pair else 0
      blocks = math.prod(grids[j]) if units and grids and grids[j] else None
      for r, v in (rs := roles(j)).items():
        sh, q = v / sum(rs.values()), acc.setdefault(r, [0.0] * 7)
        if pair: q[0] += sh
        if d < 0: q[1] += sh; q[2] += sh * min(-d, ks[j][1] - ks[j][0]) / 1e6
        if d > 0: q[3] += sh; q[4] += sh * d / 1e6
        if blocks is not None and blocks < units: q[5] += sh; q[6] += sh * own.get(str(j), 0) * (1 - blocks / units) / 1e6


def stream_overlap(tl:tb.Timeline, idx:list[int], xs:list[int], sub:list[Any], roles, streams:dict[Any, list[Any]], pairs:collections.Counter, tot:collections.Counter) -> None:
  """One window's launches (idx) added to the per-trace-stream record: what executed at once with what. A launch
  executes over [end - executing ns, end) (exec_split: its wait on its own trace stream taken off), so one trace stream
  has at most one launch executing at an instant; two or more streams executing at one instant run side by side (a
  CUDA graph's branches, another queue). streams: trace stream -> [launches, executing ns, Counter(role: ns),
  Counter(submit stream)]; pairs: (stream a, role a, stream b, role b), a < b -> ns both executed (a role's share of a
  launch splits it), and over the streams ("role", role, role) and ("kernel", name, name) unordered (a CUDA graph's
  executor spreads one branch over many trace streams, so the stream pairs alone do not name the branches); tot: at_once_ns (instants with two or more streams executing), extra_ns (sum of (streams - 1) x
  duration: executing less GPU busy)."""
  ks, ev = tl.kernels, []
  for j in idx:
    q, rs = ks[j][3], roles(j)
    st = streams.setdefault(q, [0, 0, collections.Counter(), collections.Counter()])
    st[0] += 1; st[1] += xs[j]; st[3][sub[j]] += 1
    for r, v in rs.items(): st[2][r] += xs[j] * v / sum(rs.values())
    if xs[j] > 0: ev += [(ks[j][1] - xs[j], 1, j), (ks[j][1], 0, j)]
  live:dict[Any, int] = {}
  last = None
  for t, start, j in sorted(ev):   # an end before a start at one instant: one stream's launches touch, never overlap
    if last is not None and t > last and len(live) > 1:
      d, on = t - last, sorted(live.items(), key=lambda x: str(x[0]))
      tot["at_once_ns"] += d; tot["extra_ns"] += d * (len(on) - 1)
      for a in range(len(on)):
        for b in range(a + 1, len(on)):
          (qa, ja), (qb, jb) = on[a], on[b]
          ra, rb = roles(ja), roles(jb)
          for x, u in ra.items():
            for y, w in rb.items():
              f = d * u / sum(ra.values()) * w / sum(rb.values())
              pairs[(qa, x, qb, y)] += f; pairs[("role",) + tuple(sorted((x, y)))] += f
          pairs[("kernel",) + tuple(sorted((ks[ja][2], ks[jb][2])))] += d
    last, q = t, ks[j][3]
    if start: live[q] = j
    elif live.get(q) == j: del live[q]


def _launch_key(symbol, grid, target):
  return f"{'target' if target else 'side'} {symbol}|g{'x'.join(map(str, grid)) if grid else 'U'}"


def ninfer_turn(tl, usage, log):
  """A single traced DFlash2 completion, prompt pick to final verify pick, physical widths only."""
  tokens, prompt = usage['completion_tokens'], usage['prompt_tokens']
  matches = re.findall(rf'req#\d+ done .*?prompt {prompt:,} \| output {tokens:,} \| .*?dflash2 accepted ([\d,]+)/', log)
  if len(matches) != 1: raise ValueError('expected one matching NInfer DFlash2 completion in --server-log')
  accepted = int(matches[0].replace(',', ''))
  mark = _cycle_roles()['passes']['ninfer']
  picks = sorted((k[1], grid[mark['axis']]) for k, grid in zip(tl.kernels, tl.grids or [])
                 if grid and re.search(mark['key'], _launch_key(k[2], grid, True)))
  steps = tokens - accepted - 1
  if steps <= 0 or len(picks) != steps + 1 or picks[0][1] != 1:
    raise ValueError(f'NInfer expected a prompt pick then {steps} verify picks, got {len(picks)} total')
  start, end = picks[0][0], picks[-1][0]
  if tl.monotonic_origin_ns is None: raise ValueError('missing trace clock origin')
  return dict(pick_window=True, tokens=tokens, accepted=accepted, steps=steps, prompt_n=0, prompt_ms=0,
              span_ns=[tl.monotonic_origin_ns + t for t in (start, end)], decode_ms=(end-start)/1e6)



def _prompt_chunks(tl,turn,a,b,active,bound,rec,intervals,roles,copies):
  """Partition by target evaluations, leaving host setup, inter-chunk gaps and tail visible."""
  widths={v["key"]:v.get("target_columns") for v in rec["variants"]}
  chunks=[]
  for j in sorted((i for i in active if i in bound),key=lambda i:tl.kernels[i][0]):
    variant=bound[j][0].rsplit(":",1)[0]
    graph=tl.kernel_graphs[j]
    key=(variant,graph,tl.kernel_correlations[j] if graph is not None else None)
    s,e=tl.kernels[j][:2]
    if not chunks or chunks[-1][0]!=key: chunks.append([key,s,e,widths.get(variant)])
    else: chunks[-1][2]=max(chunks[-1][2],e)
  def unknown(reason): return [dict(turn=turn.get("i"),unknown=reason,ms=(b-a)/1e6)]
  if not chunks or any(type(n)!=int or n<=0 for _,_,_,n in chunks): return unknown("missing target graph width")
  if sum(c[-1] for c in chunks)!=turn["prompt_n"]: return unknown("evaluation rows differ from prompt_n")
  segments=[]
  cache=turn.get("cache_n")
  last=a
  for i,((variant,_,_),s,e,n) in enumerate(chunks,1):
    if s<last or e>b or s>=e: return unknown("overlapping or clipped prompt evaluations")
    if s>last: segments.append((s,dict(part="between" if i>1 else "setup")))
    segments.append((e,dict(part="chunk",ordinal=i,variant=variant,new_rows=n,cache_before=cache)))
    if cache is not None: cache+=n
    last=e
  if last<b: segments.append((b,dict(part="tail")))
  bins=_pass_ownership(a,b,[(e,i) for i,(e,_) in enumerate(segments)],sorted(intervals),roles,collections.defaultdict(collections.Counter),exposed_ns=copies)
  return [dict(turn=turn.get("i"),**meta,ms=(end-start)/1e6,roles_ms={k:v/1e6 for k,v in costs.items()})
          for start,(end,meta),costs in zip([a]+[e for e,_ in segments[:-1]],segments,bins,strict=True)]
def _node_role_rules(data,engine):
  rules=[r for e in tb.engine_keys(engine) for r in data.get("nodes",{}).get(e,[])]
  other=next((r["else"] for r in rules if "else" in r),"unmapped")
  shared=[(re.compile(r["key"]),r["role"]) for e in tb.engine_keys(engine) for r in data.get("shared",{}).get(e,[]) if "role" in r and "with" not in r]
  memo={}
  def resolve(key,symbol,label=""):
    for pattern,role in shared:
      if pattern.search(label): return role
    for field,value in (("kernel",symbol),("key",key)):
      if (field,value) not in memo:
        memo[field,value]=next((r["role"] for r in rules if field in r and re.search(r[field],value)),None)
      if memo[field,value]: return memo[field,value]
    return other
  return resolve


def _prefix_nodes(side,got,facts,rules):
  """Split recorded side programs only where both prefix and consumer are observed."""
  variants=collections.defaultdict(dict)
  for j in side:
    v,k=got[j]["node"].rsplit(":",1)
    variants[v][int(k)]=j
  out={}
  for v,nodes in variants.items():
    for rule in rules:
      start=[k for k,j in nodes.items() if got[j]["name"]==rule["start"]]
      end=[k for k,j in nodes.items() if any(x and (x.get("storage") or {}).get("name")==rule["input"]
           for x in facts[got[j]["facts"]]["src"])]
      if start==[min(nodes)] and end and min(end)>start[0]:
        out[v]=(start[0],min(end))
  return {j:(v,k==out[v][0]) for j in side for v,i in [got[j]["node"].rsplit(":",1)]
          if v in out and (k:=int(i))<out[v][1]}
def _cycle_bindings(tl,placed,phase,sub,target,rec,data,engine,headers):
  """Bind before aggregating. The same graph can use a grid for unrelated products."""
  reject_if("bindings" not in rec or target is None,"cycle attribution needs observer bindings and a target stream")
  seqs={(n,phase,actor):[j for j in tb.inside(tl.kernels,w) if (sub[j]==target)==(actor=="target")] for n,(_,w) in enumerate(placed) for actor in ("target","side")}
  got,facts,_=node_join(tl,seqs,rec)
  reject_if(not got or set(got)!={j for js in seqs.values() for j in js},"incomplete launch coverage")
  resolve=_node_role_rules(data,engine)
  files=collections.defaultdict(set)
  if headers and headers.get("main") and headers.get("draft"):
    for weight in observed_operands(dict(graph_nodes=facts,rows=[]),headers)["observed"]:
      for fid in weight["facts"]: files[fid].add(weight["file"])
  bound,side,keys={},{},{}
  signatures={}
  for j,row in got.items():
    if "node" not in row: raise ValueError(f"{phase} launch {j}: {row['why']}")
    node=row["node"]
    reject_if(signatures.setdefault(node,row["facts"])!=row["facts"],f"contradictory binding for {node}")
    if node not in keys:
      f=facts[row["facts"]]
      parts=[f,*f["fused"]]
      weights={s["storage"]["name"] for p in parts for s in p["src"] if s and s.get("storage") and s["storage"].get("name")}
      keys[node]=" ".join(["+".join(p["op"] for p in parts),row["name"],*sorted(weights)])
    key=keys[node]
    if sub[j]!=target:
      side[j]=(row["name"],facts[row["facts"]]["op"],"+".join(sorted(files[row["facts"]])) or "unknown")
      continue
    symbol=tl.kernels[j][2]
    label=_launch_key(symbol,tl.grids[j],True)
    role=resolve(key,symbol,label)
    bound[j]=(node,key,role)
  return bound,side,_prefix_nodes(side,got,facts,data.get("side_prefixes",[]))


def cycle_view(tl:tb.Timeline, turns:list[dict[str, Any]], engine:str | list[str], vendor:str | None, units:int | None = None, phase:str = "decode", *, lineage=False, server_log=None, recording=None, headers=None) -> dict[str, Any]:
  """One decode cycle (a verify step and everything up to the next) of a capture's traced turns, for any engine, from
  the trace and the turns' own step counts alone (the map's --list-kernels; needs no model header). A cycle: wall ms,
  tokens, launches, GPU busy (the kernels' union) by role, exposed copies, GPU idle by what the host was doing
  (time_budget.budget over the decode window, every gap attributed), the API calls by name (count, summed ms over all
  threads: a call may run while the GPU is busy), the copies by kind and memory (rows, bytes) and the sync calls.
  Roles: the engine's rows in data/cycle_roles.json, first match on `<target|side> name|g<grid>` (side: any
  submit stream but the target's); a row's `roles` shares split its time by launch count (one kernel and grid computing
  several tensors of one shape); a row's `with` regex keeps it for traces that launch a matching kernel; no row: `unmapped: name`. Exclusive ms: an overlapped instant goes to the launch that
  started last (time_budget.kernel_families); busy ms: the launches' summed duration.
  phase "prefill": the same view over each traced turn's prefill window (the engine's prompt timer, time_budget.turn_windows),
  a turn in place of a cycle, roles from data/cycle_roles.json `prefill_engines` (prompt kernels and grids differ from
  decode's), no verify passes."""
  if phase not in ("decode", "prefill"): raise ValueError(f"phase {phase!r}: decode or prefill")
  pre = phase == "prefill"
  data = _cycle_roles()
  roles_t = data["prefill_engines" if pre else "engines"]
  rr = [(re.compile(r["key"]), r.get("roles") or {r["role"]: 1}, r.get("with"),r.get("basis"), r.get("with_graph")) for k in tb.engine_keys(engine) for r in data.get("shared",{}).get(k,[]) + (roles_t.get(k) or [])]
  qual = next((data["passes"][k] for k in tb.engine_keys(engine) if k in data.get("passes", {})), None)   # its qualified names (both phases)
  mark = None if pre else qual   # the launch that ends a verify pass and states its rows
  wins = tb.turn_windows(tl, turns)
  placed = [(x, w[phase]) for x, w in zip(turns, wins) if w and (not pre or x.get("prompt_n", 0) > 0)]
  if pre:
    if not placed: return {"refused": "no traced turn with prompt tokens placed on the trace", "phase": phase}
    if not roles_t.get(tb.engine_keys(engine)[-1]): return {"refused": f"data/cycle_roles.json prefill_engines has no rows for {tb.engine_keys(engine)[-1]}", "phase": phase}
    steps = len(placed)
  else:
    row = tb.decode_row(engine)
    steps = sum(x.get("steps") or tb.decode_steps(x["tokens"], x["accepted"], row) for x, _ in placed)
  if not placed or steps <= 0:
    return {"refused": "no traced turn with decode steps placed on the trace"}
  sub = tb.submit_streams(tl)
  bk = tb.backend_split(tl, sub["kernels"], [w for _, w in placed]) if "refused" not in sub else None
  grids = tl.grids or [None] * len(tl.kernels)
  memo:dict[tuple, dict[str, float]] = {}
  def key_of(j:int) -> str:
    key = _launch_key(tl.kernels[j][2], grids[j], not bk or sub["kernels"][j] == bk["target"])
    return key+" @identity "+tl.idents[j][0] if qual and tl.kernels[j][2] in qual.get("qualified",()) and tl.idents and tl.idents[j][0] else key
  evidence, ownership, unresolved = {}, collections.Counter(), collections.Counter()
  bound,side,side_ns={},{},collections.Counter()
  prefix_ns=collections.Counter(); prefix_n=collections.Counter()
  if recording is not None:
    if not bk or "target" not in bk: raise ValueError("cannot resolve target backend")
    bound,side,prefix=_cycle_bindings(tl,placed,phase,sub["kernels"],bk["target"],recording,data,engine,headers)
  binding_roles=set(data.get("comparison_binding_roles",()))
  def leaf_key(j):
    return key_of(j)+(" @operand "+bound[j][1] if j in bound and bound[j][2] in binding_roles else "")
  def cache_id(j):
    return (bound[j][0],key_of(j),graph_of(j)) if j in bound else (key_of(j),graph_of(j))
  def roles(j:int) -> dict[str, float]:
    if j in bound:
      node,operation,role=bound[j]
      evidence[cache_id(j)]=(operation,"node" if role!="unmapped" else "unmapped")
      return {role:1}
    key, graph = key_of(j), graph_of(j)
    cache_key = (key, graph)
    if cache_key not in memo:
      pattern, result, basis = next(((p.pattern,r,b) for p,r,b,graphs in rr if p.search(key) and (graphs is None or graph in graphs)), (None,{f"unmapped: {tl.kernels[j][2]}": 1},"unmapped"))
      memo[cache_key] = result
      evidence[cache_key] = (pattern, basis or ("queue only" if pattern in ("^target ", "^side ") else "split estimate" if len(result)>1 else "pattern"))
    return memo[cache_key]
  seen = {key_of(j) for j, k in enumerate(tl.kernels) if any(a <= k[0] < b for _, (a, b) in placed)}   # a row's `with`: it holds only in a trace that launches that kernel (one grid, another tensor at another verify width)
  graph_of = lambda j: tl.kernel_graphs[j] if tl.kernel_graphs else None
  def matching_graphs(pattern):
    return {graph_of(j) for j,k in enumerate(tl.kernels) if graph_of(j) and any(a<=k[0]<b for _,(a,b) in placed) and re.search(pattern,key_of(j))}
  rr = [(p,r,b,matching_graphs(g) if g else None) for p,r,w,b,g in rr if not w or any(re.search(w,k) for k in seen)]
  crows, cpu, _ = tb.causes(decode=not pre)
  cause = lambda n: next((c for p, c in crows if p.search(n)), cpu)  # noqa: E731
  tot, idle, acc, calls, copies, lap = collections.Counter(), collections.Counter(), {}, {}, {}, {}
  xs, wide, tail = exec_split(tl.kernels), {}, 0   # wide: rows of a pass -> [passes, wall ns, busy ns, launches, {role: executing ns}]
  within = collections.defaultdict(collections.Counter)
  streams:dict[Any, list[Any]] = {}
  spairs, sat = collections.Counter(), collections.Counter()
  ssites:dict[str, Any] = {}; glaunch:list[tuple[int, int]] = []   # sync_sites, summed over the windows; each graph launch call's (graph kernels started in the window, call ns)
  units_ms:list[list[float]] = []   # each verify pass's [rows, wall ms] in trace order (prefill: each turn's [prompt tokens, wall ms]): step_verdict's noise
  sub_lab = [None if "refused" in sub else "unresolved" if q is None else "target" if not bk or q == bk["target"] else f"queue {q}"
             for q in (sub.get("kernels") or [None] * len(tl.kernels))]
  paths = collections.defaultdict(lambda: [0,0,0,[]])
  ledger = collections.defaultdict(collections.Counter)
  pass_rows = []
  splits = []
  cut = mark and mark.get("phase_cut")
  if cut: phase_busy = _phase_spans(tl)
  prompt_segments=[]
  for ordinal, (turn_x, (a, b)) in enumerate(placed, 1):
    idx = [j for j, k in enumerate(tl.kernels) if a <= k[0] < b]
    cycle_overlap(tl, idx, sub["kernels"] if "refused" not in sub else [None] * len(tl.kernels), roles, units, lap, tot)
    stream_overlap(tl, idx, xs, sub_lab, roles, streams, spairs, sat)
    active = tb.inside(tl.kernels, (a,b))
    labs = [json.dumps(roles(j), sort_keys=True) for j in active]
    launches = [(max(a,s),min(b,e),name,stream) for s,e,name,stream in (tl.kernels[j] for j in active)]
    intervals = [] if lineage and (not pre or bound) else None
    ex, _ = tb.kernel_families(launches, [], list(zip(labs, active)), intervals=intervals)
    ends = sorted((tl.kernels[j][1], grids[j][mark["axis"]]) for j in idx if mark and grids[j] and re.search(mark["key"], key_of(j)))
    if mark and mark.get("width_from"):
      ends = _witness_widths(ends, [(tl.kernels[j][1], grids[j][mark["axis"]]) for j in idx
                                     if grids[j] and re.search(mark["width_from"], key_of(j))])
      if not ends: return {"refused": "missing or ambiguous pass width from " + mark["width_from"]}
    seg:list[list[int]] = [[] for _ in ends]
    executed = 0
    for lab, j, (start,end,*_) in zip(labs, active, launches):
      began = int(tl.kernels[j][0] >= a)
      duration = max(0, end - max(start, tl.kernels[j][1] - xs[j]))
      executed += duration
      ns, basis = ex.get((lab, j), 0), evidence[cache_id(j)][1]
      ownership[basis] += ns
      if j in side: side_ns[side[j]]+=ns
      if j in side and j in prefix:
        v,first=prefix[j]; prefix_ns[v]+=ns; prefix_n[v]+=int(first and began)
      if basis not in ("pattern","node"): unresolved[basis,tl.kernels[j][2]] += ns
      blocks, threads = math.prod(grids[j]) if grids[j] else None, math.prod(tl.idents[j][1]) if tl.idents else None
      if (i := bisect.bisect_right(ends, (start, math.inf))) < len(ends):
        if began: seg[i].append(j)
      else: tail += began * bool(ends)
      if lineage:
        graph = graph_of(j)
        width = ends[i][1] if i < len(ends) else None
        identity = tuple(tl.idents[j]) if tl.idents else None
        path = (ordinal, width, sub_lab[j], graph, lab, key_of(j), identity, cache_id(j))
        leaf = paths[path]
        leaf[0] += began
        leaf[1] += ns
        leaf[2] += duration
        if began: leaf[3].append(tl.kernels[j][1] - tl.kernels[j][0])   # the launch's own span, for the median a launch
      for r, sh in (rs := roles(j)).items():
        q, f = acc.setdefault(r, [0.0] * 8), sh / sum(rs.values())
        q[0] += ns * f / 1e6; q[1] += began * f; q[2] += (end - start) * f / 1e6; q[3] += duration * f / 1e6
        if not began: continue
        q[4] += f * (blocks or 0); q[5] += f * (threads or 0); q[6] += f * min(1.0, blocks / units) if blocks and units else 0.0; q[7] += f * (blocks is not None)
    if pre: units_ms.append([turn_x.get("prompt_n", 0), (b - a) / 1e6])
    for i, js in enumerate(seg):
      if lineage: stream_overlap(tl, js, xs, sub_lab, roles, {}, within[ends[i][1]], collections.Counter())
      units_ms.append([ends[i][1], (ends[i][0] - (ends[i - 1][0] if i else a)) / 1e6])
      w = wide.setdefault(ends[i][1], [0, 0, 0, 0, collections.Counter()])
      w[0] += 1; w[1] += ends[i][0] - (ends[i - 1][0] if i else a); w[2] += tb.length(tb.union((tl.kernels[j][0], tl.kernels[j][1]) for j in js)); w[3] += len(js)
      for j in js:
        for r, sh in (rs := roles(j)).items(): w[4][r] += xs[j] * sh / sum(rs.values())
    if not pre and not turn_x.get("pick_window"): sync_sites(tl, a, b, idx, roles, cause, ssites)
    tot["exec_ms"] += executed / 1e6
    bud = tb.budget(tb.Timeline(tl.kernels, tl.copies, tl.calls, tl.monotonic_origin_ns, tl.source), span=(a, b), span_is_window=True, gap_ms=0.0,
                    decode=not pre, engine=engine, vendor=vendor, idle_spans=intervals)
    if intervals is not None and pre:
      prompt_segments.extend(_prompt_chunks(tl,turn_x,a,b,active,bound,recording,intervals,roles,round(bud["exposed_copy_ms"]*1e6)))
    elif intervals is not None:
      leaves=[collections.Counter() for _ in ends]
      submit=[collections.Counter() for _ in ends]
      fences=[collections.Counter() for _ in ends]
      edges=_pass_edges(a,ends,sorted(intervals),tl.copies,key_of,submit,_launch_intervals(tl),fences)
      bins = _pass_ownership(a,b,ends,sorted(intervals),roles,ledger,leaves=leaves,launch=leaf_key,exposed_ns=round(bud["exposed_copy_ms"]*1e6))
      starts=_graph_offsets(tl,active,roles)
      concurrency=_pass_concurrency(a,ends,launches,active,tl.copies,leaf_key)
      handoffs=_handoffs(tl,active,starts,roles,a,b,server_log)
      ordered=sorted(intervals)
      if cut: splits.append(_phase_rows(tl,idx,key_of,ends,cut,phase_busy,b,ordered,roles,mark.get("anchor"),mark.get("span_markers",data.get("span_markers",{}))))
      for pos, ((_,width), costs) in enumerate(zip(ends,bins),1):
        events=[(tl.kernels[j][1],key_of(j)) for j in seg[pos-1]]
        spans=_anchor_spans(events,mark.get("anchor"),mark.get("span_markers",data.get("span_markers",{})))
        windows=_span_windows([(tl.kernels[j][0],tl.kernels[j][1],leaf_key(j)+(" @role "+" @role ".join(roles(j)) if len(roles(j))==1 else "")) for j in seg[pos-1]],mark.get("anchor"),spans,data.get("span_windows",{}))
        inside,inner_keys=[],[]
        outside=_outside(events,mark,ordered,roles,key_of,ends[pos-2][0] if pos>1 else a,ends[pos-1][0],inside,inner_keys)
        pass_rows.append(dict(_grid_keys=[(leaf_key(j),tl.kernels[j][1]-tl.kernels[j][0]) for j in seg[pos-1] if tl.kernels[j][0]>=(ends[pos-2][0] if pos>1 else a)],_inside=inside,_inner_keys=inner_keys,_outside=outside,_windows=windows,_spans=spans,_concurrent=concurrency[pos-1],_edges=edges[pos-1],_submit=submit[pos-1],_fences=fences[pos-1],_leaves=leaves[pos-1],turn=ordinal,position=pos,width=width,ms=math.fsum(costs.values())/1e6,roles_ms={k:v/1e6 for k,v in costs.items()}))
        offsets={}
        for j in seg[pos-1]:
          if j in starts:
            for role in starts[j][1]: offsets[role]=min(offsets.get(role,(math.inf,)),(tl.kernels[j][0],starts[j][0]))
        pass_rows[-1]["first_role_graph_offset_ms"]={k:v[1] for k,v in offsets.items()}
        if handoffs: pass_rows[-1]["handoffs"]=[handoffs[j] for j in seg[pos-1] if j in handoffs]
    tot.update({"wall_ms": (b - a) / 1e6, "kernels_ms": bud["kernels_ms"], "exposed_copy_ms": bud["exposed_copy_ms"], "idle_ms": bud["idle_ms"], "launches": len(idx)})
    idle.update({c["cause"]: c["ms"] for c in bud["gaps"]["by_cause"]})
    if not pre and len(tl.call_correlations) == len(tl.calls) and len(tl.kernel_correlations) == len(tl.kernels): per = collections.Counter(tl.kernel_correlations[j] for j in idx); glaunch += [(per[c], e - s) for (s, e, n), c in zip(tl.calls, tl.call_correlations) if a <= s < b and cause(n) == "graph_launch" and per[c]]   # a window's last launch may count fewer nodes (kernels by start)
    for s, e, n in tl.calls:
      if a <= s < b:
        q = calls.setdefault(n, [0, 0.0]); q[0] += 1; q[1] += (e - s) / 1e6
    for c in tl.copies:
      if a <= c["start_ns"] < b:
        q = copies.setdefault((c["kind"], c["memory"], c.get("dst_memory")), [0, 0]); q[0] += 1; q[1] += int(c.get("bytes") or 0)
  n = steps
  rows_w = [{"rows": k, "passes": w[0], "wall_ms": w[1] / w[0] / 1e6, "busy_ms": w[2] / w[0] / 1e6, "exec_ms": sum(w[4].values()) / w[0] / 1e6, "launches": w[3] / w[0],
             "roles": {r: v / w[0] / 1e6 for r, v in w[4].items()}} for k, w in sorted(wide.items())]
  for r in rows_w if lineage else ():
    r["wall_ownership_ms"] = {k:v/r["passes"]/1e6 for k,v in ledger[r["rows"]].items()}
    reject_if(round(math.fsum(ledger[r["rows"]].values())) != wide[r["rows"]][1], "verify pass wall mismatch")
    r["within_pass_pairs"] = {" / ".join(key[1:]):v/r["passes"]/1e6 for key,v in within[r["rows"]].items() if key[0]=="role"}
  def fit(get) -> list[float] | None:   # value = fixed + a row x rows, least squares over the widths weighted by their passes; None with one width
    sw = sum(w["passes"] for w in rows_w)
    mx, my = sum(w["rows"] * w["passes"] for w in rows_w) / sw, sum(get(w) * w["passes"] for w in rows_w) / sw
    if not (sxx := sum(w["passes"] * (w["rows"] - mx) ** 2 for w in rows_w)): return None
    slope = sum(w["passes"] * (w["rows"] - mx) * (get(w) - my) for w in rows_w) / sxx
    return [my - slope * mx, slope]
  passes = {"refused": "a prefill has no verify passes"} if pre else {"refused": "data/cycle_roles.json passes has no row for this engine (the launch that ends a verify pass, and its grid axis that states the pass's rows)"} if not mark else \
           {"refused": f"no decode launch matches the engine's pass row {mark['key']!r}"} if not rows_w else \
           {"key": mark["key"], "axis": mark["axis"], "passes": sum(w["passes"] for w in rows_w), "rows_pass": sum(w["rows"] * w["passes"] for w in rows_w) / sum(w["passes"] for w in rows_w),
            "after_last": tail, "widths": rows_w,
            **({"timeline":[{k:v for k,v in x.items() if k not in ("_grid_keys","_leaves","_edges","_submit","_fences","_concurrent","_spans","_windows","_outside","_inside","_inner_keys")} for x in pass_rows],"host_handoff":_handoff_summary(pass_rows),"by_visit":_pass_visits(pass_rows),"anchor_widths":_anchor_widths(pass_rows),**({"phase_split":_phase_split(splits)} if splits else {}),"after_last_total_ms":{k:v/1e6 for k,v in ledger[None].items()}} if lineage else {}),
            "fit": {k: fit(lambda w, k=k: w[k]) for k in ("wall_ms", "busy_ms", "exec_ms")} | {"roles": {r: fit(lambda w, r=r: w["roles"].get(r, 0.0)) for r in sorted({r for w in rows_w for r in w["roles"]})}}}
  reject_if(sum(ownership.values()) != round(tot["kernels_ms"]*1e6), "cycle role accounting differs from the GPU union")
  return {"host_requests":[_request_counters(server_log,t,engine) for t,_ in placed] if not pre else [],**({"prompt_segments":prompt_segments} if prompt_segments else {}),**({"recording_sha256":recording["source"]["recording_sha256"],"bound_target_launches":len(bound),"bound_side_launches":len(side),"prefix_exclusive_ms_per_cycle":sum(prefix_ns.values())/n/1e6,"prefix_by_graph":{v:dict(starts=prefix_n[v],exclusive_ms=ns/1e6) for v,ns in prefix_ns.items()},"side_operand_ms":{f:sum(v for (_,_,k),v in side_ns.items() if k==f)/n/1e6 for f in sorted({k for _,_,k in side_ns})},"side_nodes":[dict(name=name,op=op,operand=f,ms=v/n/1e6) for (name,op,f),v in side_ns.most_common()]} if recording is not None else {}), "phase": phase, "turns": len(placed), "cycles": n, "tokens_cycle": sum(x["prompt_n" if pre else "tokens"] for x, _ in placed) / n, **{k: v / n for k, v in tot.items()},
          **({"lineage": (lineage_rows:=[dict(turn=t, ending_width=w, submit=q, graph=g, roles=json.loads(r), launch=l, identity=h, rule=evidence[c][0], basis=evidence[c][1], **({"node":c[0]} if len(c)==3 else {}),
                                count=v[0], exclusive_ns=v[1], executing_ns=v[2], **({"median_ns": statistics.median(v[3])} if v[3] else {})) for (t,w,q,g,r,l,h,c),v in paths.items()]), **({"selection_span":selection_span(lineage_rows,n,tot["wall_ms"]/n,sum(x["tokens"] for x,_ in placed)/n)} if not pre and recording is not None else {})} if lineage else {}),
          "role_review": [dict(basis=b, symbol=s, ms=v/n/1e6) for (b,s),v in unresolved.most_common() if v],
          "role_basis_ms": {k:v / n / 1e6 for k,v in ownership.items()}, "idle_by_cause": {c: v / n for c, v in idle.most_common()}, "passes": passes,
          "units": {"kind": "turn" if pre else "pass", "rows_ms": units_ms},
          "roles": sorted(({"role": r, "ms": v[0] / n, "launches": v[1] / n, "busy_ms": v[2] / n, "exec_ms": v[3] / n, "wait_ms": (v[2] - v[3]) / n,
                            "blocks": v[4] / v[7] if v[7] else None, "threads": v[5] / v[1] if tl.idents and v[1] else None, "unit_share": v[6] / v[7] if units and v[7] else None}
                           for r, v in acc.items()), key=lambda r: -r["ms"]),
          "calls": sorted(({"name": c, "cause": cause(c), "calls": v[0] / n, "ms": v[1] / n} for c, v in calls.items()), key=lambda r: -r["ms"]),
          "copies": sorted(({"kind": k, "memory": m, "dst_memory": d, "copies": v[0] / n, "bytes": v[1] / n} for (k, m, d), v in copies.items()), key=lambda r: -r["bytes"]),
          "overlap": {"units": units, "roles": sorted(({"role": r, **{k: x / n for k, x in zip(OVERLAP_COLUMNS, v)}} for r, v in lap.items()), key=lambda r: -r["unit_idle_ms"] - r["gap_ms"])},
          "streams": {"at_once_ms": sat["at_once_ns"] / n / 1e6, "extra_ms": sat["extra_ns"] / n / 1e6,
                      "streams": sorted(({"stream": q, "submit": dict(v[3].most_common()), "launches": v[0] / n, "exec_ms": v[1] / n / 1e6,
                                          "roles": {r: x / n / 1e6 for r, x in v[2].most_common()}} for q, v in streams.items()), key=lambda s: -s["exec_ms"]),
                      "pairs": [{"stream_a": k[0], "role_a": k[1], "stream_b": k[2], "role_b": k[3], "ms": v / n / 1e6} for k, v in spairs.most_common() if len(k) == 4],
                      **{f"{w}_pairs": [{"a": k[1], "b": k[2], "ms": v / n / 1e6} for k, v in spairs.most_common() if k[0] == w] for w in ("role", "kernel")}},
          "graph_launches": graph_launch_fit(glaunch, n),
          "sync_sites": None if pre or not ssites.get("sites") else {"sites": ssites["sites"]},
          "role_rows": len(rr), "backend": "by submit stream" if bk else "unsplit (the export has no graph facts): every launch reads as target"}


def role_weights(main:dict[str, Any], draft:dict[str, Any] | None) -> dict[str, Any]:
  """The weight bytes a decode role reads, from a run's own model header tables (record_inputs: {meta, tensors: [name,
  dims, type id]}, or an adapter's `weights` [name, dims, bytes, format, section] where a file stores tensors outside
  its GGUF table). Roles: data/cycle_roles.json `weights`, the first row whose key finds `<section>:<name>` (a GGUF's
  section is `gguf`, a draft file's `draft`). read `pass`: the whole tensor once a pass (a lower bound: once whatever
  the rows); `row`: the routed share (expert_used_count of expert_count) for each verify row (an upper bound: rows that
  pick the same expert read it once); no read: stored, not read as a matrix (the why says). A header that lacks a fact
  a row needs (a type's block layout, the expert counts) refuses by name."""
  rows, lay = _cycle_roles()["weights"], formats.layouts()
  def listed(h:dict[str, Any], sec:str) -> list[list[Any]]:
    if h.get("weights"): return h["weights"]
    if h.get("weights_refused"): raise ValueError(h["weights_refused"])
    if bad := sorted({t for _, _, t in h["tensors"] if t not in lay}): raise ValueError(f"no block layout for GGML type {bad} (data/formats.json)")
    return [[n, list(d), math.prod(d) * lay[t][1] // lay[t][0], formats.header_type(t), sec] for n, d, t in h["tensors"]]
  kv = main["meta"]
  arch = kv.get("general.architecture")
  used, count, blocks, nextn = (kv.get(f"{arch}.{k}") for k in ("expert_used_count", "expert_count", "block_count", "nextn_predict_layers"))
  acc:dict[str, dict[str, Any]] = {}
  for n, _, b, fmt, sec in listed(main, "gguf") + (listed(draft, "draft") if draft else []):
    r = next(r for r in rows if "else" in r or re.search(r["key"], f"{sec}:{n}"))
    role, read = r.get("role") or r.get("else"), r.get("read", "pass")
    if (m := re.match(r"blk\.(\d+)\.", n)) and sec == "gguf" and nextn and blocks and int(m.group(1)) >= blocks - nextn:
      role, read = f"not read: a draft layer of the main file ({arch}.nextn_predict_layers)", None
    elif read is None: role = "not read: " + r["why"]
    if read == "row" and not (used and count): raise ValueError(f"the header states no {arch}.expert_used_count / expert_count for {n}")
    q = acc.setdefault(role, {"role": role, "tensors": 0, "pass_bytes": 0, "row_bytes": 0, "stored_bytes": 0, "formats": collections.Counter()})
    q["tensors"] += 1; q["stored_bytes"] += b; q["formats"][fmt] += b
    q["pass_bytes" if read == "pass" else "row_bytes"] += b if read == "pass" else b * used // count if read == "row" else 0
  return {"roles": sorted(acc.values(), key=lambda q: -(q["pass_bytes"] + q["row_bytes"])), "expert_used": used, "expert_count": count}


def weight_lines(got:dict[str, Any], wts:dict[str, Any], gbs:float) -> list[str]:
  """role_weights beside a cycle view's executing ms: MB a pass, MB a verify row, the formats, and the GB/s the role's
  executing ms imply at the cycle's mean rows, against the chip's measured memory bandwidth."""
  rows_pass = got["passes"].get("rows_pass")
  ms = {r["role"]: r["exec_ms"] for r in got["roles"]}
  out = [f"  weight bytes by role (the run's model headers; a pass reads `pass` once and `row` for each verify row at most: {wts['expert_used']} of {wts['expert_count']} experts a row); "
         f"role, tensors, MB a pass, MB a row, MB at {'the mean ' + format(rows_pass, '.3f') if rows_pass else 'unknown'} rows, implied GB/s over its executing ms (chip {gbs:.1f} GB/s measured), formats by MB:"]
  for q in wts["roles"]:
    at = q["pass_bytes"] + q["row_bytes"] * rows_pass if rows_pass else None
    rate = "-" if at is None or not ms.get(q["role"]) else f"{at / 1e9 / (ms[q['role']] / 1e3):.1f}"
    out.append(f"    {q['role']}\t{q['tensors']}\t{q['pass_bytes'] / 1e6:.2f}\t{q['row_bytes'] / 1e6:.2f}\t{'-' if at is None else format(at / 1e6, '.2f')}\t{rate}\t"
               + ", ".join(f"{f} {b / 1e6:.2f}" for f, b in q["formats"].most_common()))
  return out


def graph_launch_fit(gl:list[tuple[int, int]], n:int) -> dict[str, Any] | None:
  """Graph launch calls of the traced windows: calls a cycle, graph kernels (nodes run) a launch, and call us = a + b a node
  (least squares over the calls; None with one node count). nsys --cuda-graph-trace=node times every node of a launch, so the traced
  call and its idle grow with nodes (the untraced call: the host-function timer); graph_launch idle is not comparable across node counts."""
  if not gl: return None
  mx, my = statistics.fmean(x for x, _ in gl), statistics.fmean(y for _, y in gl)
  b = sum((x - mx) * (y - my) for x, y in gl) / sxx if (sxx := sum((x - mx) ** 2 for x, _ in gl)) else None
  return {"calls": len(gl) / n, "nodes": mx, "cycle_nodes": mx * len(gl) / n, "call_us": my / 1e3, "fit_us": None if b is None else [(my - b * mx) / 1e3, b / 1e3]}


def sync_sites(tl:tb.Timeline, a:int, b:int, idx:list[int], roles, cause, acc:dict[str, Any]) -> None:
  """Each sync call of a decode window by site (call, thread, stream, role of the last launch to end before it returned, the thread's next launching call): calls, ms blocked,
  GPU idle inside, idle and host ms from the return to that launch, GPU idle from the waited work's end to the next GPU work. Not additive across rows. Sums into acc."""
  if not idx: return
  ks, by_end = sorted((tl.kernels[j][0], tl.kernels[j][1]) for j in idx), sorted((tl.kernels[j][1], j) for j in idx)
  au, cr = tb.union(ks), tb.causes(decode=True)[:2]
  idle_in = lambda x, y: (y - x) - tb.meet(au, [[x, y]]) if y > x else 0  # noqa: E731
  thr, stm = ((l if len(l) == len(tl.calls) else [None] * len(tl.calls)) for l in (tl.call_threads, tl.call_streams))
  names, sites = acc.setdefault("threads", {}), acc.setdefault("sites", {})
  per_thr:dict[Any, list[int]] = {}
  for i in (i for i, c in enumerate(tl.calls) if a <= c[0] < b): per_thr.setdefault(thr[i], []).append(i)
  for t, li in per_thr.items():
    lab = names.setdefault(t, f"thread {len(names) + 1}"); tcs = [tl.calls[x] for x in li]
    for pos, i in enumerate(li):
      s, e, n = tl.calls[i]
      if cause(n) != "sync": continue
      k = bisect.bisect_right(by_end, (e, math.inf)) - 1
      before = max(roles(by_end[k][1]).items(), key=lambda kv: kv[1])[0] if k >= 0 else "none"
      nx = next((c for c in map(tl.calls.__getitem__, li[pos + 1:]) if cause(c[2]) in ("graph_launch", "launch")), (b, b, "none"))
      q = sites.setdefault(json.dumps([n, lab, stm[i], before, nx[2]]), [0] * 6 + [collections.Counter()])
      q[0] += 1; q[1] += e - s; q[2] += idle_in(s, e); q[3] += idle_in(e, nx[0]); q[4] += max(0, nx[0] - e)
      if k >= 0 and (m := bisect.bisect_left(ks, (e,))) < len(ks) and ks[m][0] > by_end[k][0]: g = (by_end[k][0], ks[m][0]); q[5] += idle_in(*g); q[6].update(tb.attribute_gaps([g], tcs, [], *cr)[0]["causes"])  # waited work's end -> GPU's next work, by the call in flight


def sync_site_lines(got:dict[str, Any]) -> list[str]:
  if not (ss := got.get("sync_sites")): return []
  n = got["cycles"]
  out = ["  sync calls by site, a cycle (site: call, host thread, stream, role of the last launch to end before it returned, the thread's next launching call; "
         "no call stacks in the trace): calls, ms blocked, GPU idle ms inside the call, GPU idle ms from its return to that next launch call, host ms to it, "
         "GPU idle ms from the waited work's end to the next GPU work (rows are not additive: consecutive syncs share the interval after them), that interval by this thread's call in flight:"]
  for k, q in sorted(ss["sites"].items(), key=lambda kv: -(kv[1][2] + kv[1][3])):
    out.append("    " + "\t".join(map(str, json.loads(k))) + f"\t{q[0] / n:.2f}\t{q[1] / n / 1e6:.3f}\t{q[2] / n / 1e6:.3f}\t{q[3] / n / 1e6:.3f}\t{q[4] / n / 1e6:.3f}\t{q[5] / n / 1e6:.3f}\t" + ", ".join(f"{c} {v / n / 1e6:.3f}" for c, v in collections.Counter(q[6]).most_common()))
  return out


def cycle_lines(w:str, got:dict[str, Any]) -> list[str]:
  """cycle_view's record as text: the cycle line, idle by cause, roles, calls and copies, each a cycle (a prefill record:
  each a traced turn's prefill window)."""
  if got.get("phase") == "prefill":
    return [x.replace("decode cycle", "prefill turn").replace(" a cycle", " a turn").replace(" cycles;", " prefill windows;") for x in _cycle_lines(w, got)]
  return _cycle_lines(w, got)


def _cycle_lines(w:str, got:dict[str, Any]) -> list[str]:
  if "refused" in got:
    return [f"decode cycle, window {w}: refused: {got['refused']}"]
  sync = sum(c["calls"] for c in got["calls"] if c["cause"] == "sync")
  out = [f"decode cycle, window {w} ({got['turns']} turns, {got['cycles']} cycles; traced; roles by {got['role_rows']} role rows, backend {got['backend']}): "
         f"{got['wall_ms']:.3f} ms a cycle, {got['tokens_cycle']:.3f} tokens a cycle = GPU busy {got['kernels_ms']:.3f} + exposed copies {got['exposed_copy_ms']:.3f} + "
         f"GPU idle {got['idle_ms']:.3f}; {got['launches']:.1f} launches, {sum(c['copies'] for c in got['copies']):.2f} copies "
         f"({sum(c['bytes'] for c in got['copies']):.0f} bytes), {sync:.2f} sync calls a cycle",
         "  GPU idle a cycle by the call in flight: " + ", ".join(f"{c} {v:.3f}" for c, v in got["idle_by_cause"].items()),
         "  exclusive GPU ms a cycle by evidence (pattern does not establish tensor identity) " + ", ".join(f"{k} {v:.4f}" for k,v in got.get("role_basis_ms",{}).items()),
         *(f"  review {r['basis']} {r['symbol']} {r['ms']:.6f} ms a cycle" for r in got.get("role_review",[])),
         *([] if not (g := got.get("graph_launches")) else [f"  graph launch calls (traced): {g['calls']:.2f} a cycle, {g['nodes']:.0f} graph kernels a launch, call {g['call_us']:.1f} us"
            + (f" = {g['fit_us'][0]:.1f} + {g['fit_us'][1]:.4f} us a node" if g["fit_us"] else "") + "; nsys times each graph node, so graph_launch idle grows with nodes "
            "and is not comparable across builds or engines whose nodes a launch differ (the untraced call: the host-function timer)"]),
         "  role, exclusive ms a cycle (overlap to the launch started last), launches a cycle, busy ms a cycle (summed durations), executing ms, waiting ms "
         "(a launch's time before the launches ahead of it on its own stream ended), blocks a launch, threads a block, share of the device's units a launch covers:"]
  num = lambda v, d: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
  out += [f"    {r['role']}\t{r['ms']:.3f}\t{r['launches']:.2f}\t{r['busy_ms']:.3f}\t{r['exec_ms']:.3f}\t{r['wait_ms']:.3f}\t{num(r['blocks'], 1)}\t{num(r['threads'], 1)}\t{num(r['unit_share'], 3)}" for r in got["roles"]]
  out.append(f"  executing ms a cycle {got['exec_ms']:.3f} = GPU busy {got['kernels_ms']:.3f} + launches of different streams executing at once {got['exec_ms'] - got['kernels_ms']:.3f}; "
             f"waiting {got['summed_ms'] - got['exec_ms']:.3f}")
  if "refused" in (p := got["passes"]): out.append(f"  verify rows a pass: refused: {p['refused']}")
  else:
    names = sorted(p["fit"]["roles"], key=lambda r: -sum(w["roles"].get(r, 0.0) * w["passes"] for w in p["widths"]))
    out.append(f"  verify rows a pass (grid axis {p['axis']} of {p['key']}): mean {p['rows_pass']:.3f} over {p['passes']} passes; a pass = the launches from the pass ahead's end to its own "
               f"({p['after_last']} launches after a turn's last pass left out). rows, passes, then a pass: wall ms, GPU busy ms, launches, executing ms; executing ms by role (" + ", ".join(names) + "):")
    out += [f"    {w['rows']}\t{w['passes']}\t{w['wall_ms']:.3f}\t{w['busy_ms']:.3f}\t{w['launches']:.1f}\t{w['exec_ms']:.3f}\t" + "\t".join(f"{w['roles'].get(r, 0.0):.3f}" for r in names) for w in p["widths"]]
    two = lambda v: "one width: no fit" if v is None else f"{v[0]:.3f} + {v[1]:.4f} a row"  # noqa: E731
    out.append("  fit over the widths (least squares, weighted by passes): ms a pass = fixed + a row: " + ", ".join(f"{k} {two(p['fit'][k])}" for k in ("wall_ms", "busy_ms", "exec_ms")))
    out += [f"    {r}\t{two(p['fit']['roles'][r])}" for r in names]
  o, u = got["overlap"], got["overlap"]["units"]
  out.append(f"  overlap a cycle: summed durations {got['summed_ms']:.3f} = GPU busy {got['kernels_ms']:.3f} + same submit stream {got['same_stream_ms']:.3f} (a launch started before "
             f"the one ahead of it ended: early start, its wait included) + across submit streams {got['cross_stream_ms']:.3f}; summed / busy {got['summed_ms'] / max(got['kernels_ms'], 1e-12):.2f}")
  out.append("  role of the later launch; within one launching call: pairs, early starts, early ms, gaps, gap ms (GPU ran neither); " +
             (f"launches on fewer than {u} blocks, unit-idle ms (exclusive ms x share of the {u} units with no block: upper bound for side-by-side runs), all a cycle:" if u else "no --target: no unit columns:"))
  out += [f"    {r['role']}\t{r['pairs']:.2f}\t{r['early']:.2f}\t{r['early_ms']:.3f}\t{r['gaps']:.2f}\t{r['gap_ms']:.3f}" + (f"\t{r['underfilled']:.2f}\t{r['unit_idle_ms']:.3f}" if u else "") for r in o["roles"]]
  out.append("    total\t" + "\t".join(f"{sum(r[k] for r in o['roles']):.{2 if k in ('pairs', 'early', 'gaps', 'underfilled') else 3}f}" for k in OVERLAP_COLUMNS[:7 if u else 5]))
  s = got["streams"]
  out.append(f"  trace streams a cycle (a launch executes from the end of its wait on its own trace stream to its end; a CUDA graph's branches run on trace streams of their own): "
             f"two or more streams executing {s['at_once_ms']:.3f} ms, executing beyond GPU busy {s['extra_ms']:.3f}; stream, submit streams (launches), launches, executing ms, roles by executing ms:")
  out += [f"    {q['stream']}\t" + ",".join(f"{k} {v}" for k, v in q["submit"].items()) + f"\t{q['launches']:.2f}\t{q['exec_ms']:.3f}\t"
          + ", ".join(f"{r} {v:.3f}" for r, v in list(q["roles"].items())[:6]) for q in s["streams"]]
  if s["pairs"]:
    for w, top in (("role", 20), ("kernel", 30)):
      out.append(f"  executing at once, a cycle, any two trace streams: {w} a, {w} b, ms both executed (largest {top}):")
      out += [f"    {p['a']}\t{p['b']}\t{p['ms']:.3f}" for p in s[f"{w}_pairs"][:top]]
    out.append("  executing at once, a cycle: stream a, role a, stream b, role b, ms both executed (largest 30):")
    out += [f"    {p['stream_a']}\t{p['role_a']}\t{p['stream_b']}\t{p['role_b']}\t{p['ms']:.3f}" for p in s["pairs"][:30]]
  out.append("  API calls a cycle (every thread; summed ms, also while the GPU is busy): name, cause, calls, ms:")
  out += [f"    {c['name']}\t{c['cause']}\t{c['calls']:.2f}\t{c['ms']:.3f}" for c in got["calls"]]
  out += sync_site_lines(got)
  out.append("  copies a cycle: kind, source memory, destination memory, copies, bytes:")
  return out + [f"    {c['kind']}\t{c['memory']}\t{c['dst_memory']}\t{c['copies']:.2f}\t{c['bytes']:.0f}" for c in got["copies"]]



def copy_view(tl:tb.Timeline, turns:list[dict[str, Any]], phase:str, kind:str, ubatch:int | None, top:int) -> dict[str, Any]:
  """One copy kind's copies over each traced turn's phase window (the windows cycle_view reads), by size class: the
  power-of-two class of a copy's bytes [2^k, 2^(k+1)). Per class, a turn: copies, bytes, share of the kind's bytes,
  busy ms (the class's copies' union), distinct sizes, smallest and largest, the step (the greatest common divisor of
  its distinct sizes: a size that grows by whole rows), and the bytes in each quarter of the window by start time (a
  class that grows with depth carries more in the late quarters). Per ubatch: the class's copies and bytes over the
  turn's ubatches, ceil(prompt_n / ubatch) (prefill only; ubatch: the engine's prompt chunk the run used). Also the
  `top` exact sizes by bytes. A turn the trace cannot place, or a prefill with no ubatch, refuses by name."""
  if phase not in ("decode", "prefill"): raise ValueError(f"phase {phase!r}: decode or prefill")
  pre = phase == "prefill"
  placed = [(x, w[phase]) for x, w in zip(turns, tb.turn_windows(tl, turns)) if w and (not pre or x.get("prompt_n", 0) > 0)]
  if not placed: return {"refused": f"no traced turn{' with prompt tokens' if pre else ''} placed on the trace", "phase": phase}
  if pre and not ubatch: return {"refused": "a prefill copy view needs the run's ubatch (the engine's prompt chunk)", "phase": phase}
  n, ubs = len(placed), sum(math.ceil(x["prompt_n"] / ubatch) for x, _ in placed) if pre else None
  acc:dict[int, dict[str, Any]] = {}
  sizes:collections.Counter = collections.Counter()
  for _, (a, b) in placed:
    for c in (c for c in tl.copies if c["kind"] == kind and a <= c["start_ns"] < b):
      nb = int(c.get("bytes") or 0)
      q = acc.setdefault(nb.bit_length() - 1, {"copies": 0, "bytes": 0, "sizes": set(), "spans": [], "quarters": [0, 0, 0, 0]})
      q["copies"] += 1; q["bytes"] += nb; q["sizes"].add(nb); q["spans"].append((c["start_ns"], c["end_ns"]))
      q["quarters"][min(3, (c["start_ns"] - a) * 4 // max(b - a, 1))] += nb
      sizes[nb] += 1
  total = sum(q["bytes"] for q in acc.values())
  classes = [{"lo": 1 << k if k >= 0 else 0, "hi": 1 << (k + 1), "copies": q["copies"] / n, "bytes": q["bytes"] / n, "share": q["bytes"] / total if total else 0.0,
              "busy_ms": tb.length(tb.union(q["spans"])) / 1e6 / n, "sizes": len(q["sizes"]), "min": min(q["sizes"]), "max": max(q["sizes"]),
              "step": math.gcd(*q["sizes"]) if len(q["sizes"]) > 1 else None, "quarters": [v / n for v in q["quarters"]],
              "copies_ubatch": q["copies"] / ubs if ubs else None, "bytes_ubatch": q["bytes"] / ubs if ubs else None}
             for k, q in sorted(acc.items(), key=lambda kq: -kq[1]["bytes"])]
  return {"phase": phase, "kind": kind, "turns": n, "ubatch": ubatch if pre else None, "ubatches": ubs / n if ubs else None,
          "copies": sum(sizes.values()) / n, "bytes": total / n, "classes": classes,
          "sizes": [{"bytes": s, "copies": c / n, "total": s * c / n} for s, c in sorted(sizes.items(), key=lambda sc: -sc[0] * sc[1])[:top]]}


def product_join(tl:tb.Timeline, turns:list[dict[str, Any]], program:dict[str, Any], engine:str) -> dict[str, Any]:
  """Each matrix-product launch of each traced turn's prefill window named by the graph node it ran: per evaluation
  of the prompt graph (consecutive graph replays, or eager launches, until they hold the program's product count), the target's
  product launches in start order zipped to the launch program's product nodes in execution order
  (the generator's launch program record of the same build at the chunk's width). The families: data/cycle_roles.json `products`
  (a node's weight type -> the kernels that compute it, the launches that only finish one, such as a split reduce, left
  out; `identity`: the demangled name, such as the weight type a template carries). An evaluation whose count differs
  refuses (named, unjoined), as does a program with no product. Per tensor (blk.<n> folded): launches, ms, median us a launch, and the rate against
  the shape's operations, 2 x K x N a row times the turn's rows."""
  rows = _cycle_roles().get("products", {}).get(tb.engine_keys(engine)[-1])
  if not rows: return {"refused": f"data/cycle_roles.json products has no rows for {tb.engine_keys(engine)[-1]}"}
  fams = [(r["weight_types"], re.compile(r["kernels"]), re.compile(r["skip"]) if r.get("skip") else None, re.compile(r["identity"]) if r.get("identity") else None) for r in rows]
  nodes = [l for l in program.get("launches") or [] if l["op"] in ("MUL_MAT", "MUL_MAT_ID") and l["src"] and l["src"][0][0].startswith("l:")]
  if not (wins := [(x, w["prefill"]) for x, w in zip(turns, tb.turn_windows(tl, turns)) if w and x.get("prompt_n", 0) > 0]): return {"refused": "no traced turn with prompt tokens placed on the trace"}
  if "refused" in (sub := tb.submit_streams(tl)): return {"refused": sub["refused"]}
  if "target" not in (bk := tb.backend_split(tl, sub["kernels"], [w for _, w in wins])): return {"refused": "cannot resolve the target backend"}
  out:dict[str, dict[str, Any]] = {}; refused:list[str] = []; absent:list[str] = []; joined = evals = 0
  for weights, kern, skip, ident in fams:
    want = [l for l in nodes if l["src"][0][2] in weights]
    if not want: absent.append("/".join(weights)); continue   # a model without that product (a dense one has no f32 router) still joins the others
    for x, (a, b) in wins:
      idx = sorted((j for j, (s0, e0, name, *_) in enumerate(tl.kernels) if a <= s0 < b and sub["kernels"][j] == bk["target"] and kern.search(name) and not (skip and skip.search(name))
                    and not (ident and tl.idents and not ident.search(tl.idents[j][0]))),
                   key=lambda j: tl.kernels[j][0])
      evs:list[list[int]] = []  # consecutive graph replays (llama.cpp splits a pass over several) until they hold the program's count; an eager launch alone
      for j in idx:
        key = (tl.kernel_graphs[j], tl.kernel_correlations[j]) if tl.kernel_graphs and tl.kernel_graphs[j] is not None else None
        if evs and len(evs[-1][1]) < len(want) or evs and key is not None and evs[-1][0] == key: evs[-1][1].append(j); evs[-1][0] = key
        else: evs.append([key, [j]])
      loose = any(key is None and len(g) != len(want) for key, g in evs)   # eager launches are cut by count alone: one missing shifts every later evaluation, so none is joined
      for k, (key, g) in enumerate(evs):
        evals += 1
        if len(g) != len(want) or loose and key is None or (ns := len({tl.kernels[j][3] for j in g if len(tl.kernels[j]) > 3})) > 1:  # on several streams start order is not the program's
          refused.append(f"turn {x.get('i')}, {'/'.join(weights)} evaluation {k + 1}: " + (f"{len(g)} product launches against the program's {len(want)}" if len(g) != len(want) else "eager launches of a turn that do not divide into evaluations" if loose and key is None else f"product launches on {ns} streams"))
          continue
        joined += 1
        for j, node in zip(g, want):
          name = re.sub(r"^l:(blk\.\d+\.)?", "", node["src"][0][0])
          r = out.setdefault(name, {"tensor": name, "weight_type": node["src"][0][2], "k": node["src"][0][3][0], "n": node["ne"][0], "launches": 0, "ns": [], "kernels": collections.Counter(), "rows": 0})
          r["launches"] += 1; r["ns"].append(tl.kernels[j][1] - tl.kernels[j][0]); r["kernels"][tl.kernels[j][2]] += 1
      share = sum(len(g) == len(want) and not (loose and key is None) for key, g in evs) / len(evs) if evs else 0.0   # the turn's rows the joined evaluations hold (all, when none refused)
      for l in want:   # a node's own rows over the program's widest: the head runs on output rows only, an expert product on rows x experts
        if (name := re.sub(r"^l:(blk\.\d+\.)?", "", l["src"][0][0])) in out: out[name]["rows"] += x["prompt_n"] * share * l["ne"][1] / max(n["ne"][1] for n in nodes)
  if len(absent) == len(fams): return {"refused": f"the program has no product node of weight type {', '.join(absent)}"}
  table = [{**{k: v for k, v in r.items() if k not in ("ns", "kernels")}, "ms": (ms := sum(r["ns"]) / 1e6), "median_us": statistics.median(r["ns"]) / 1e3, "mean_us": ms * 1e3 / r["launches"],
            "tops": 2.0 * r["k"] * r["n"] * r["rows"] / ms / 1e9 if ms else None, "kernels": dict(r["kernels"])} for r in out.values()]
  return {"turns": len(wins), "evaluations": evals, "joined": joined, "refused_evaluations": refused, "absent": absent,
          "tensors": sorted(table, key=lambda r: -r["ms"]), "program_products": len(nodes)}


def product_lines(w:str, got:dict[str, Any]) -> list[str]:
  """product_join's record as text: a row per tensor."""
  if "refused" in got: return [f"products, window {w}: refused: {got['refused']}"]
  out = [f"products, window {w}: {got['joined']} of {got['evaluations']} graph evaluations joined to the program's product nodes"
         + (f"; refused: {'; '.join(got['refused_evaluations'][:4])}" if got["refused_evaluations"] else "") + "".join(f"; no {a} product node in the program" for a in got["absent"]),
         "  tensor, weight type, K x N, launches, ms, median us a launch, mean us, TOPS (2 K N a row x the joined rows), kernels:"]
  for r in got["tensors"]:
    out.append(f"    {r['tensor']}\t{r['weight_type']}\t{r['k']}x{r['n']}\t{r['launches']}\t{r['ms']:.1f}\t{r['median_us']:.1f}\t{r['mean_us']:.1f}\t"
               + ("-" if r["tops"] is None else f"{r['tops']:.0f}") + "\t" + ", ".join(f"{k} {v}" for k, v in sorted(r["kernels"].items(), key=lambda kv: -kv[1])))
  return out


def run_ubatch(command:list[str], engine:str) -> int:
  """The prompt chunk a run's server command used: the engine's ubatch knob row (data/engine_knobs.json, its name and
  aliases) as the command sets it, else the row's own default. An engine with no such row refuses by name."""
  from boltbeam.workflow import tune
  row = next((k for k in tune.knobs(engine) if k["name"] == "-ub"), None)
  if row is None: raise ValueError(f"data/engine_knobs.json has no -ub (prompt chunk) row for {engine}")
  if engine=="llama.cpp":
    from boltbeam.collectors.llama_server_prefill import chunk_limits
    return chunk_limits(command)["effective"]
  flags = [row["name"], *row.get("aliases", [])]
  for i, x in enumerate(command):
    if x in flags and i + 1 < len(command): return int(command[i + 1])
    if (f := next((f for f in flags if x.startswith(f + "=")), None)): return int(x[len(f) + 1:])
  return int(row["default"])


def copy_lines(w:str, got:dict[str, Any]) -> list[str]:
  """copy_view's record as text: the totals, a row per size class, the top exact sizes."""
  if "refused" in got: return [f"copies, window {w}: refused: {got['refused']}"]
  pre = got["phase"] == "prefill"
  unit = "a turn" if pre else "a traced turn's decode"
  out = [f"{got['kind']} copies, window {w} ({got['turns']} turns, {got['phase']} window" + (f"; {got['ubatches']:.0f} ubatches a turn of {got['ubatch']} tokens" if pre else "") +
         f"): {got['copies']:.0f} copies, {got['bytes']:.0f} bytes {unit}",
         f"  size class [lo, hi) bytes, copies {unit}, bytes {unit}, share of bytes, busy ms {unit}, distinct sizes, smallest, largest, step (gcd of the sizes), "
         + ("copies a ubatch, bytes a ubatch, " if pre else "") + "bytes in the window's quarters by start time (1st/2nd/3rd/4th):"]
  for r in got["classes"]:
    out.append(f"    [{r['lo']}, {r['hi']})\t{r['copies']:.0f}\t{r['bytes']:.0f}\t{r['share']:.3f}\t{r['busy_ms']:.3f}\t{r['sizes']}\t{r['min']}\t{r['max']}\t{'-' if r['step'] is None else r['step']}\t"
               + (f"{r['copies_ubatch']:.3f}\t{r['bytes_ubatch']:.0f}\t" if pre else "") + "/".join(f"{v:.0f}" for v in r["quarters"]))
  out.append(f"  largest exact sizes by bytes {unit}: bytes a copy, copies, bytes:")
  return out + [f"    {s['bytes']}\t{s['copies']:.0f}\t{s['total']:.0f}" for s in got["sizes"]]


def node_join(tl:tb.Timeline, seqs:dict[tuple, list[int]], rec:dict[str, Any]) -> tuple[dict[int, dict[str, Any]], dict[str, Any], dict[str, Any]]:
  """Each launch of each sequence (a turn's part on one backend: kernel indexes) joined to the graph node it ran
  (adapters/graph_facts_llama_cpp.align over rec, a region-record recording: recorded_groups + the graph_ops rows).
  Observer recordings bind executable nodes to capture leads and eager API calls to whole host spans.
  Without a witness, ordered alignment refuses graphs whose node and start order disagree.
  Returns per kernel index {node, facts, name} or {refused, why}, the node facts by id and a summary."""
  gf = owner_import("boltbeam.adapters.graph_facts_llama_cpp")
  k = len(tl.kernels)
  reject_if(len(tl.kernel_correlations) != k or len(tl.kernel_graphs) != k or len(tl.kernel_graph_nodes) != k,
            "the node join needs every launch's correlation id, CUDA graph id and graph node id (CUPTI correlationId, graphId, graphNodeId)")
  reject_if(any(tl.kernel_correlations[i] is None or tl.kernel_graphs[i] is not None and tl.kernel_graph_nodes[i] is None for xs in seqs.values() for i in xs),
            "the node join needs every launch's correlation id and every graphed launch's graph node id (a null in the export)")
  ids:dict[tuple, str] = {}
  got, facts, counts = {}, {}, collections.Counter()
  conflicts = collections.Counter()
  direct = {}
  if "bindings" in rec:
    reject_if("executable" in rec.get("failed", []), "unidentified graph executable or update")
    groups = collections.defaultdict(list)
    for a, v in enumerate(rec["variants"]):
      for gid in v["graphs"]:
        for t, g in enumerate(v["groups"]): groups[gid,g["lead"]].append((a,t))
    sources = {}
    for pid, src, dst, update in rec["execs"]:
      sources[pid,dst] = None if update or (pid,dst) in sources else src
    for b in rec["bindings"]:
      for node, lead, *shape in b["nodes"]:
        key = b["pid"], node >> 32, node & 0xffffffff
        reject_if(key in direct, f"duplicate CUDA observer key {key}")
        direct[key] = (groups[b["gid"], lead], shape)
    reject_if(not all(len(x) == k for x in (tl.kernel_pids, tl.grids, tl.idents)), "CUDA observer needs PID, grid and block")
    eager = {}
    if rec.get("eager"):
      reject_if(tl.monotonic_origin_ns is None, "eager binding needs host clock origin")
      spans = collections.defaultdict(list)
      for pid, tid, gid, lead, start, end in rec["eager"]:
        spans[pid,tid].append((start,end,gid,lead))
      for events in spans.values():
        events.sort()
        reject_if(any(a[1] > b[0] for a,b in zip(events,events[1:])), "overlapping host operation spans")
      for (s,e,_), thread, cid in zip(tl.calls, tl.call_threads, tl.call_correlations, strict=True):
        if thread is None or cid is None: continue
        pid = (thread >> 24) & 0xffffff
        events = spans[pid, thread & 0xffffff]
        j = bisect.bisect_left(events, (s + tl.monotonic_origin_ns + 1,)) - 1
        if j >= 0 and e + tl.monotonic_origin_ns <= events[j][1]:
          key = pid,cid
          eager[key] = [] if key in eager else groups[events[j][2:]]
  def witnessed(i):
    pid, graph, node = tl.kernel_pids[i], tl.kernel_graphs[i], tl.kernel_graph_nodes[i]
    if graph is None:
      matches = eager.get((pid,tl.kernel_correlations[i]), [])
      if len(matches) == 1: return {"node":matches[0]}
      return {"refused":"host_span", "why":"launch lacks a unique same-thread operation span"}
    if node >> 32 != graph: return {"refused":"graph", "why":"inconsistent graph id"}
    key = pid, sources.get((pid,graph)), node & 0xffffffff
    matches, shape = direct.get(key, ([], []))
    if not shape: return {"refused": "unobserved", "why": "no same-process capture node"}
    if shape != [*tl.grids[i], *tl.idents[i][1]]: return {"refused": "shape", "why": "capture grid or block changed"}
    if len(matches) != 1: return {"refused": "binding", "why": "capture lacks a unique recorded operation"}
    return {"node": matches[0]}
  for key, idx in seqs.items():
    idx = sorted(idx, key=lambda i: (tl.kernel_correlations[i], -1 if tl.kernel_graphs[i] is None else tl.kernel_graph_nodes[i], tl.kernels[i][0]))
    segs:list[list[int]] = []
    for i in idx:
      if segs and tl.kernel_correlations[segs[-1][-1]] == tl.kernel_correlations[i]: segs[-1].append(i)
      else: segs.append([i])
    pieces:list[list[list[int]]] = [[]]
    if "bindings" in rec: pieces = [segs]
    for sg in ([] if "bindings" in rec else segs):
      inversions = [(a,b) for a,b in zip(sg, sg[1:]) if tl.kernels[a][0] > tl.kernels[b][0]]
      if inversions:
        a,b = inversions[0]
        conflicts[(*map(str,key[1:]), str(tl.kernel_graphs[a]), len(sg), len(inversions), tl.kernels[a][2], tl.kernels[b][2], tl.kernels[a][3] == tl.kernels[b][3])] += 1
        for i in sg: got[i] = {"refused": "order", "why": "a CUDA graph launch whose graph node order and start order disagree: its launch order is not stated"}
        pieces.append([])
      else: pieces[-1].append(sg)
    for pc in pieces:
      flat = [i for sg in pc for i in sg]
      starts = list(itertools.accumulate([0] + [len(sg) for sg in pc[:-1]]))
      rows = map(witnessed, flat) if "bindings" in rec else gf.align(rec["variants"], rec["rows"], [tl.kernels[i][2] for i in flat], starts)
      for i, r in zip(flat, rows, strict=True):
        if "node" in r or "nodes" in r:   # one recorded node, or the same node of several recorded graphs (facts merged)
          per = [r["node"]] if "node" in r else r["nodes"]
          fs = []
          for a, t in per:
            v = rec["variants"][a]; g = v["groups"][t]
            fs.append({**v["facts"][g["lead"]], "fused": [v["facts"][j] for j in g["nodes"][1:]]})
          f = fs[0] if len(fs) == 1 else gf.merged(fs)
          fid = ids.setdefault(tuple(per), sha256_json(f)[:16])
          facts[fid] = f
          v, g = rec["variants"][per[0][0]], rec["variants"][per[0][0]]["groups"][per[0][1]]
          r = {"node": "/".join(rec["variants"][a]["key"] for a, _ in per) + f":{g['lead']}", "facts": fid, "name": v["names"][g["lead"]]}
        got[i] = r
    for i in idx: counts[(*map(str, key[1:]), got[i].get("refused", "joined"))] += 1
  return got, facts, {"launches": [{"part": a, "backend": b, "outcome": o, "launches": c} for (a, b, o), c in sorted(counts.items())],
                      "order_conflicts": [dict(part=p, backend=q, graph=g, launches=n, inversions=d, first=[a,b], same_stream=s, occurrences=c)
                                          for (p,q,g,n,d,a,b,s),c in sorted(conflicts.items())]}


PROGRAM_JOIN = "boltbeam.program_join.v1"


def list_schedule(dur:list[int], share:list[float], preds:list[list[int]]) -> tuple[list[int], list[int]]:
  """Tasks in the given (topological) order, each started at the earliest time after its predecessors end at which
  its share of the device is free for its whole duration (durations held, total share <= 1). Returns starts, ends."""
  n, ts, us = len(dur), [0], [0.0]   # us[i]: the share in use on [ts[i], ts[i + 1]); the last segment is open and empty
  start, end = [0] * n, [0] * n
  def cut(x:int) -> int:
    i = bisect.bisect_left(ts, x)
    if i == len(ts) or ts[i] != x: ts.insert(i, x); us.insert(i, us[i - 1])
    return i
  for k in range(n):
    t, d, s = max((end[p] for p in preds[k]), default=0), dur[k], min(1.0, share[k])
    while d > 0:
      j, bad = bisect.bisect_right(ts, t) - 1, None
      while j < len(ts) and ts[j] < t + d:
        if us[j] + s > 1 + 1e-9: bad = j
        j += 1
      if bad is None: break
      t = ts[bad + 1]
    start[k], end[k] = t, t + d
    if d > 0:
      a, b = cut(t), cut(t + d)
      for j in range(a, b): us[j] += s
  return start, end


def _bind_views(program,rec,keep,rep,units):
  """Preserve graph-specific evidence. An enclosing unit's elapsed time belongs to the unit once."""
  if not any(g.get("packed_views") for g in program["graphs"]): return
  digest=program.get("recording_sha256")
  reject_if(not digest or digest!=rec.get("source",{}).get("recording_sha256"),"packed views need the same recording hash")
  active={u["launch"]:u for u in units}
  for graph in program["graphs"]:
    variants=[v for v in keep if graph["sig"] in v["sigs"]]
    reject_if(not variants or "packed_views" not in graph,"packed view graph missing from join")
    seen=set()
    for view in graph["packed_views"]:
      for k,slot in view["readers"]:
        reject_if(not 0<=k<len(rep) or slot<0 or (k,slot) in seen,"invalid or duplicate packed reader")
        seen.add((k,slot))
        if rep[k] not in active: continue
        node=program["launches"][k]["node"]
        for v in variants:
          src=v["facts"].get(node,{}).get("src",[])
          reject_if(slot>=len(src) or not src[slot] or src[slot]["type"]!=view["format"] or
                    src[slot]["nb"]!=view["strides"],f"packed reader {k}:{slot} disagrees with observer")
        active[rep[k]].setdefault("packed_inputs",[]).append(dict(graph=graph["sig"],member=k,slot=slot,
          **{key:value for key,value in view.items() if key!="readers"}))
def program_join(tl:tb.Timeline, turns:list[dict[str, Any]], rec:dict[str, Any], program:dict[str, Any], units:int, chip:dict[str, Any], engine:str = "llama.cpp", phase:str = "decode", *, target=None) -> dict[str, Any]:
  """Join one phase to program units. See docs/session-map.md for assumptions behind chain and schedule estimates."""
  gf = owner_import("boltbeam.adapters.graph_facts_llama_cpp")
  reject_if(program.get("schema") != gf.PROGRAM, f"not a launch program ({gf.PROGRAM}): {program.get('schema')!r}")
  sigs = {g["sig"] for g in program["graphs"]}
  keep = [v for v in rec["variants"] if sigs & set(v.get("sigs") or [])]
  reject_if(not keep, "the recording stores no graph of the program (no graph sig in common)")
  rows = program["launches"]
  at = {r["node"]: k for k, r in enumerate(rows)}
  rep, name_of = list(range(len(rows))), {}
  reject_if(any(v["groups"] != keep[0]["groups"] for v in keep[1:]), "program graphs disagree on fusion boundaries")
  for v in keep:
    for g in v["groups"]:
      reject_if(g["lead"] not in at, f"the recording's node {g['lead']} ({g['ops'][0]}) is not a launch of the program")
      name_of.setdefault(at[g["lead"]], v["names"].get(g["lead"]) or "")
      for j in g["nodes"]:
        if j in at: rep[at[j]] = at[g["lead"]]
  data = _cycle_roles()
  fences = {r["role"] for k in tb.engine_keys(engine) for r in data.get("shared",{}).get(k,[]) if r.get("fence")}
  members = collections.defaultdict(list)
  for k, r in enumerate(rep): members[r].append(k)
  def key_of(u:int) -> str:
    return " ".join(["+".join(rows[k]["op"] for k in members[u]), name_of.get(u, ""), *sorted({s[0][2:] for k in members[u] for s in rows[k]["src"] if s and s[0].startswith("l:")})])
  resolve=_node_role_rules(data,engine)
  wins = [w for w in tb.turn_windows(tl, turns) if w]
  sub = tb.submit_streams(tl)
  reject_if(not wins or "refused" in sub, "the program join needs traced turns placed on the trace and the export's graph ids and call streams")
  queue_id = tb.backend_split(tl, sub["kernels"], _backend_intervals(wins,turns))["target"]
  seqs = {(n, phase, "target"): [j for j, k in enumerate(tl.kernels) if a <= k[0] < b and sub["kernels"][j] == queue_id] for n, (a, b) in enumerate(w[phase] for w in wins)}
  observed = "bindings" in rec
  got, _, summary = node_join(tl, seqs, rec if observed else {**rec, "variants": keep})
  selected = {v["key"] for v in keep}
  # Resolve the full recording before restricting to a program. Other widths are accounted separately.
  outside = collections.Counter()
  busy = tb.union([(s,e) for s,e,*_ in tl.kernels] + [(c["start_ns"],c["end_ns"]) for c in tl.copies])
  idle_before = {b:b-a for a,b in tb.idle_gaps(busy)}
  acc = collections.defaultdict(lambda: [0, 0, 0, 0, 0.0, collections.Counter(), collections.Counter()])   # unit: launches, exclusive ns, busy ns, gap ns, exclusive ns x SM share, ns by role, ns x (1 - share) by role
  out_role = collections.defaultdict(collections.Counter)
  native = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
  footprints=collections.defaultdict(collections.Counter)
  executed=collections.defaultdict(set)
  intervals = collections.defaultdict(lambda:collections.defaultdict(list))
  wait_spans=collections.defaultdict(list)
  indexed_trace=collections.defaultdict(list)
  snapshot_groups=_state_snapshots(rows,rep)
  snapshots={u for group in snapshot_groups.values() for u in group}
  snap_indices=set()
  evals, sizes, unjoined, grids, cor = 0, [], [0, 0], tl.grids or [None] * len(tl.kernels), tl.kernel_correlations
  for idx in seqs.values():
    own, _ = tb.kernel_families([tl.kernels[j] for j in idx], [], [str(j) for j in idx])
    by_start = sorted(idx, key=lambda j: tl.kernels[j][0])
    gap = {j: idle_before.get(tl.kernels[j][0], 0) for p,j in zip(by_start,by_start[1:]) if cor[p] == cor[j] and tl.kernels[p][0] < tl.kernels[j][0]}
    last = None
    for j in sorted(idx, key=lambda i: (cor[i], -1 if tl.kernel_graphs[i] is None else tl.kernel_graph_nodes[i], tl.kernels[i][0])):
      ns = own.get(str(j), 0)
      if "node" not in got[j]:
        unjoined[0] += 1; unjoined[1] += ns
        continue
      variant, lead_id = got[j]["node"].rsplit(":", 1)
      if observed and variant not in selected:
        outside[variant] += 1
        continue
      k = rep[at[int(lead_id)]]
      if k in snapshots: snap_indices.add(j)
      cur = (tl.kernel_pids[j], cor[j], tl.kernel_graphs[j]) if observed and tl.kernel_graphs[j] is not None else None
      if cur and rec.get("dependencies"): executed[cur[0],cur[2]].add((tl.kernel_graph_nodes[j] & 0xffffffff,k))
      if last is None or (cur != last[0] if cur or last[0] else k < last[1]): evals += 1; sizes.append(0)
      last, q, sizes[-1] = (cur,k), acc[k], sizes[-1] + 1
      sh = min(1.0, math.prod(grids[j]) / units) if grids[j] else 1.0
      q[0] += 1; q[1] += ns; q[2] += tl.kernels[j][1] - tl.kernels[j][0]; q[3] += gap.get(j, 0); q[4] += ns * sh
      start,end,symbol,stream = tl.kernels[j]
      intervals[k][evals].append((start,end))
      native[k][symbol,tuple(grids[j] or ()),stream].update(count=1,exclusive_ns=ns,busy_ns=end-start)
      if target and tl.resources and tl.idents: footprints[k][(tuple(tl.idents[j][1] or ()),*tl.resources[j])]+=1
      key = _launch_key(symbol,grids[j],True)
      o = out_role[r := resolve(key_of(k),symbol,key)]
      if program.get("indexed_windows"): indexed_trace[k,evals].append((start,end,r,stream))
      if r=="program wait": wait_spans[k,evals].append((start,end))
      q[5][r] += ns; q[6][r] += ns * (1 - sh); o["launches"] += 1; o["unit_idle_ms"] += ns * (1 - sh) / 1e6; o["gap_ms"] += gap.get(j, 0) / 1e6
      if sh < 1: o["small"] += 1; o["small_share_sum"] += sh
  if not evals:   # name what stopped the alignment: the most frequent reasons, and the graph size a run under other settings would differ in
    why = collections.Counter(r["why"].split("; the closest, ")[-1] for r in got.values() if "why" in r).most_common(3)
    reject_if(True, f"no launch joined a launch of the program (its graphs: {sorted({g['n_nodes'] for g in program['graphs']})} nodes at width {program['width']}); " + json.dumps(summary["launches"]) +
              "; most frequent stops: " + " | ".join(f"{c} launches: {w[:160]}" for w, c in why) +
              ". A run whose step graph has another node count (the server log's `nodes of the last decode window's graph`) or another verify width needs a recording made under its own settings")
  for o in out_role.values():
    for k in o: o[k] /= evals
  roles = {u: {r: ns / q[1] for r, ns in q[5].items()} if q[1] else {resolve(key_of(u), ""): 1.0} for u, q in acc.items()}
  us = sorted(members)
  pos = {u: i for i, u in enumerate(us)}
  ms = [acc[u][1] / evals / 1e6 if u in acc else 0.0 for u in us]
  def preds(fields:tuple[str, ...]) -> list[list[int]]:
    return [sorted({pos[rep[p]] for k in members[u] for f in fields for p in rows[k].get(f) or [] if rep[p] != u}) for u in us]
  reads, both = preds(("reads",)), preds(("reads", "after"))
  def chain(pr,omit=()): return _chain_wall(ms,pr,omit)
  cp, on = chain(reads)
  cp_all, _ = chain(both)
  for i, u in enumerate(us):
    for r, f in roles.get(u, {}).items():
      out_role[r]["ms"] += ms[i] * f; out_role[r]["on_chain_ms" if i in on else "off_chain_ms"] += ms[i] * f
  # widen
  live = [i for i, u in enumerate(us) if u in acc]
  projections = collections.defaultdict(list)
  for u in us:
    if u in acc and (parts:=tuple(rows[k]["projection"] for k in members[u] if "projection" in rows[k])):
      projections[sha256_json(parts)].append((u,parts))
  effects = {u: [dict(node=rows[k]["node"], slot=s, target=rows[k]["src"][s][:2]) for k in members[u] for s in rows[k].get("write_src",())] for u in us}
  writes = {u:[rows[k]["into"] for k in members[u] if rows[k].get("into",[""])[0].startswith("l:")] for u in us}
  movable = {i for i in live if not writes[us[i]] and not effects[us[i]] and fences.isdisjoint(acc[us[i]][5])}
  runs:list[list[int]] = []
  for p, i in zip([None, *live], live):
    if p in movable and i in movable and p in reads[i]: runs[-1].append(i)
    else: runs.append([i])
  readers = collections.defaultdict(set)
  for i, pr in enumerate(reads):
    for p in pr: readers[p].add(i)
  disp, bw, shapes = chip["graph_dispatch_us"] / 1e3, chip["bandwidth_gbs"], {}
  outs = {p for k, r in enumerate(rows) for p in r.get("reads") or [] if rep[p] != rep[k]}   # program launches whose value another unit reads
  def via(k):
    size=formats.elem_bytes(rows[k]["type"].upper())
    return size*math.prod(rows[k]["ne"]) if size is not None else None
  for run in (r for r in runs if len(r) > 1):
    inside, n_l = set(run), [acc[us[i]][0] / evals for i in run]
    gaps = [acc[us[i]][3] / evals / 1e6 for i in run[1:]]
    d_ms, g_ms = (sum(n_l) - 1) * disp, sum(gaps)
    launch = max(d_ms, g_ms)
    w = [n_l[0] - 1, *n_l[1:]]
    inter, unpriced = [0.0] * len(run), 0
    for x, i in enumerate(run[:-1]):
      for k in members[us[i]] if readers[i] <= inside else []:
        if k in outs and (b := via(k)) is not None: inter[x] += 2 * b / (bw * 1e6)
        elif k in outs: unpriced += 1
    idle = [(acc[us[i]][1] - acc[us[i]][4]) / evals / 1e6 for i in run]
    for x, i in enumerate(run):
      for r, f in roles[us[i]].items():
        o = out_role[r]
        o["widen_launch_ms"] += launch * w[x] / max(sum(w), 1e-12) * f; o["widen_intermediate_ms"] += inter[x] * f; o["widen_idle_ms"] += acc[us[i]][6][r] / evals / 1e6
    sig = " > ".join(re.sub(r"\d+", "N", key_of(us[i])).strip() for i in run)
    s = shapes.setdefault(sig, {"windows": 0, "first_launch": us[run[0]], "first_node": rows[us[run[0]]]["node"], "members": len(run), "launches": 0.0, "ms": 0.0,
                                "launch_ms": 0.0, "dispatch_ms": 0.0, "gap_ms": 0.0, "intermediate_ms": 0.0, "idle_ms": 0.0, "unpriced_values": 0, "roles": collections.Counter()})
    s["windows"] += 1; s["launches"] += sum(n_l); s["ms"] += sum(ms[i] for i in run); s["launch_ms"] += launch; s["dispatch_ms"] += d_ms; s["gap_ms"] += g_ms
    s["intermediate_ms"] += sum(inter); s["idle_ms"] += sum(idle); s["unpriced_values"] += unpriced
    for i in run:
      for r, f in roles[us[i]].items(): s["roles"][r] += ms[i] * f
  for s in shapes.values(): s["roles"] = dict(s["roles"]); s["widen_ms"] = s["launch_ms"] + s["intermediate_ms"] + s["idle_ms"]
  # side by side
  dur = [round(x * 1e6) for x in ms]
  share = [acc[u][4] / acc[u][1] if u in acc and acc[u][1] else 1.0 for u in us]
  lead = [max(roles[u], key=roles[u].get) if u in acc else "unmapped" for u in us]
  serial, area, side = sum(dur) / 1e6, sum(d * s for d, s in zip(dur, share)) / 1e6, {}
  for label, pr, c in (("reuse_edges_kept", both, cp_all), ("value_edges_only", reads, cp)):
    st, en = list_schedule(dur, share, pr)
    excl, _ = tb.kernel_families([(a, b, "", None) for a, b in zip(st, en)], [], lead)
    by = collections.Counter()
    for i, r in enumerate(lead): by[r] += dur[i]
    side[label] = {"makespan_ms": max(en, default=0) / 1e6, "schedule_ms": serial - max(en, default=0) / 1e6, "chain_ms": c, "bound_ms": serial - max(c, area),
                   "roles": {r: (by[r] - excl.get(r, 0)) / 1e6 for r in by}}
    for r in by: out_role[r]["side_" + label + "_ms"] = side[label]["roles"][r]
  role_rows = []
  for r, o in out_role.items():
    widen = o["widen_launch_ms"] + o["widen_intermediate_ms"] + o["widen_idle_ms"]
    role_rows.append({"role": r, **{k: o[k] for k in ("ms", "launches", "on_chain_ms", "off_chain_ms", "small", "unit_idle_ms", "gap_ms", "widen_launch_ms", "widen_intermediate_ms", "widen_idle_ms")},
                      "small_share": o["small_share_sum"] / o["small"] if o["small"] else None, "widen_ms": widen,
                      "side_ms": o["side_reuse_edges_kept_ms"], "side_value_edges_only_ms": o["side_value_edges_only_ms"]})
  sibling_groups = owner_import("boltbeam.search.work_queue", "sibling_groups")
  siblings=[]
  for sig,groups in sibling_groups(rows,us,reads,movable,dependencies=both).items():
    ids={i for _,group,_,_ in groups for i in group}
    overlap = _pair_overlap(groups,us,intervals,evals)
    siblings.append(dict(signature=sig, pair_span=overlap, relation="shared_input" if groups[0][0] is None else "common_consumer", touched_ms=sum(ms[i] for i in ids),
      zero_cost_chain_ms=cp-chain(reads,ids)[0],zero_cost_with_reuse_ms=cp_all-chain(both,ids)[0],
      groups=[dict(consumer=us[c] if c is not None else None,members=[us[i] for i in group],shared=[name,offset],
                   other_readers=sorted({us[j] for i in group for j in readers[i]-{c}})) for c,group,name,offset in groups]))
  empty=_empty_units(program,members)
  rejoins=_rejoins(us,reads,both,live,movable,readers,intervals,evals,empty)
  report={"schema": PROGRAM_JOIN, "siblings": siblings, "rejoins": rejoins, "input_lifetimes":_input_lifetimes(program["graphs"],rep,us,both,live), "phase": phase, "recording_sha256": rec.get("source",{}).get("recording_sha256") if observed else None, "width": program["width"], "program_launches": len(rows), "units": len(us), "launching_units": len(live), "evaluations": evals,
          "launches_evaluation": [min(sizes), statistics.mean(sizes), max(sizes)], "join": summary["launches"],
          "program_variants": sorted(selected), "outside_program_launches": dict(outside),
          "unjoined": {"launches": unjoined[0] / evals, "ms": unjoined[1] / evals / 1e6}, "device_units": units,
          "chip": {"graph_dispatch_us": chip["graph_dispatch_us"], "bandwidth_gbs": bw}, "ms": serial, "block_share_ms": area,
          "chain": {"value_ms": cp, "with_reuse_ms": cp_all, "units_on": len(on), "launching_units_on": sum(1 for i in on if us[i] in acc)},
          "widen": {"windows": sum(s["windows"] for s in shapes.values()), **{k: sum(s[k] for s in shapes.values()) for k in ("launches", "ms", "launch_ms", "dispatch_ms", "gap_ms", "intermediate_ms", "idle_ms", "widen_ms")},
                    "shapes": sorted(({"shape": k, **s} for k, s in shapes.items()), key=lambda s: -s["widen_ms"])},
          "side_by_side": side, "roles": sorted(role_rows, key=lambda r: -r["widen_ms"]),
          "projection_groups": [dict(parts=items[0][1],finish=_finish_summary(items,rejoins),launches=[u for u,_ in items],unit_ms=math.fsum(acc[u][1] for u,_ in items)/evals/1e6) for items in projections.values()],
          "unit_rows": [{"launch": u, "node": rows[u]["node"], "key": key_of(u), "reads": [us[x] for x in reads[i]], "after": [us[x] for x in both[i] if x not in reads[i]], "idle_before_ms": acc[u][3] / evals / 1e6, "ms": ms[i], "launches": acc[u][0] / evals, "share": share[i], "on_chain": i in on, "roles": roles[u],
            "fence": i not in movable, "leaf_writes": writes[u], "implicit_writes": effects[u], "native": [dict(symbol=s,grid=g,stream=t,launches=a["count"]/evals,ms=a["exclusive_ns"]/evals/1e6,busy_ms=a["busy_ns"]/evals/1e6) for (s,g,t),a in native[u].items()]} for i, u in enumerate(us) if u in acc]}
  if program.get("indexed_windows"): report["indexed_schedule"]=_indexed_schedule(program,rep,indexed_trace,evals)
  _bind_views(program,rec,keep,rep,report["unit_rows"])
  report["input_branches"]=_input_branches(report["input_lifetimes"],us,reads,both,movable,ms)
  if isinstance(report["input_branches"],list):
    for branch in report["input_branches"]:
      branch["exposure"]=_branch_exposure(branch,us,both,intervals,wait_spans,evals)
  report["rejoin_groups"]=_rejoin_groups(rejoins,key_of)
  report["write_windows"]=_write_windows(us,both,report["unit_rows"],empty)
  report["boundaries"]=_unit_boundaries(report["unit_rows"],members,{us[i]:[us[j] for j in js] for i,js in readers.items()},outs,via,bw,disp)
  if target: report["state_edges"]=_state_edges(report["unit_rows"],rows,footprints,evals,occupancy(target),rep,pos,both)
  if target and executed:
    edges=report["state_edges"]
    edges["incoming"]=_edge_paths(rec,executed,edges.get("pairs",[]),report["unit_rows"])
    edges["release_window"]=_release_window(edges.get("pairs",[]),intervals,evals)
  if snapshots:
    ids={pos[u] for u in snapshots}
    report["state_snapshots"]=dict(groups=snapshot_groups,**_state_wall(tl,snap_indices,evals),
        zero_value_ms=cp-chain(reads,ids)[0],zero_reuse_ms=cp_all-chain(both,ids)[0],
        scope="Gather units sharing roots with an updated input. Alone excludes concurrent kernels and copies. Dependency paths omit stream serialization. No speed credit.")
  if program.get("ring_profile"): report["schedule_effect"]=_schedule_effect(report,program,pos,ms,reads,both)
  return report


def program_join_lines(w:str, got:dict[str, Any], top:int = 30) -> list[str]:
  """program_join's record as text: the join, the chain, the role table ranked by the widen bound, the window shapes."""
  c, wd, sd = got["chain"], got["widen"], got["side_by_side"]
  out = [f"launch program x trace, window {w}: width {got['width']}, {got['program_launches']} program launches in {got['units']} units ({got['launching_units']} launch), "
         f"{got['evaluations']} evaluations ({got['launches_evaluation'][0]}..{got['launches_evaluation'][2]} launches each, mean {got['launches_evaluation'][1]:.1f}); "
         f"unjoined {got['unjoined']['launches']:.1f} launches {got['unjoined']['ms']:.3f} ms an evaluation; all ms below: exclusive, mean an evaluation",
         f"  joined {got['ms']:.3f} ms; x SM share (blocks / {got['device_units']}) {got['block_share_ms']:.3f} ms; longest value chain {c['value_ms']:.3f} ms "
         f"({c['launching_units_on']} launching units), with buffer-reuse edges {c['with_reuse_ms']:.3f} ms",
         f"  widen (bound): {wd['windows']} windows over {wd['launches']:.1f} launches, {wd['ms']:.3f} ms: launch {wd['launch_ms']:.3f} (dispatch {wd['dispatch_ms']:.3f} at "
         f"{got['chip']['graph_dispatch_us']:.4f} us a removed launch | measured gaps {wd['gap_ms']:.3f}; the larger a window) + intermediate {wd['intermediate_ms']:.4f} + idle {wd['idle_ms']:.3f} = {wd['widen_ms']:.3f}"]
  out += [f"  side by side, {k.replace('_', ' ')}: schedule saves {v['schedule_ms']:.3f} (makespan {v['makespan_ms']:.3f}); bound {v['bound_ms']:.3f} = joined - max(chain {v['chain_ms']:.3f}, block share {got['block_share_ms']:.3f})" for k, v in sd.items()]
  out.append("  role (ranked by widen): ms, launches, on chain ms, off chain ms, launches under one wave, their mean SM share, unit-idle ms | widen: launch, intermediate, idle, total | side by side: reuse edges kept, value edges only")
  out += [f"    {r['role']}\t{r['ms']:.3f}\t{r['launches']:.1f}\t{r['on_chain_ms']:.3f}\t{r['off_chain_ms']:.3f}\t{r['small']:.1f}\t" + ("-" if r["small_share"] is None else f"{r['small_share']:.3f}") +
          f"\t{r['unit_idle_ms']:.3f}\t|\t{r['widen_launch_ms']:.3f}\t{r['widen_intermediate_ms']:.4f}\t{r['widen_idle_ms']:.3f}\t{r['widen_ms']:.3f}\t|\t{r['side_ms']:.3f}\t{r['side_value_edges_only_ms']:.3f}" for r in got["roles"]]
  out.append(f"  window shapes (first {top} by bound): windows, members, launches, ms, launch, idle, total, first program launch, shape:")
  return out + [f"    {s['windows']}\t{s['members']}\t{s['launches']:.1f}\t{s['ms']:.3f}\t{s['launch_ms']:.3f}\t{s['idle_ms']:.3f}\t{s['widen_ms']:.3f}\t{s['first_launch']}\t{s['shape']}" for s in wd["shapes"][:top]]


def kernel_identity_inventory(tl:tb.Timeline, turns:list[dict[str, Any]], *, startup=False, recording:dict[str, Any] | None = None) -> dict[str, Any]:
  """Lossless observed launch identities; busy time is summed, never exclusive or a dependency/acceptance proof.
  recording (session-map --recording): each launch joined to its graph node (node_join); rows gain nodes / node_refused."""
  reject_if(len(tl.idents) != len(tl.kernels) or len(tl.grids) != len(tl.kernels), "full identities require demangled names, blocks and grids aligned with every kernel")
  def shape(x, *, cluster=False):
    return (isinstance(x, (tuple, list)) and len(x) == 3 and all(type(v) is int for v in x) and
            (all(v > 0 for v in x) or (cluster and not any(x))))
  for ident, grid in zip(tl.idents, tl.grids):
    reject_if(not isinstance(ident, (tuple, list)) or len(ident) != 2 or not isinstance(ident[0], str) or not ident[0].strip() or not shape(ident[1]) or not shape(grid), "full identities require a nonempty demangled name and positive integer block/grid dimensions")
  wins = ([{"startup": (-math.inf, math.inf)}] if tl.kernels and not turns else []) if startup else [w for w in tb.turn_windows(tl, turns) if w]
  reject_if(not wins, "full identities require traced turns placed on the trace")
  sub = {"refused": "startup"} if startup else tb.submit_streams(tl)
  bk = tb.backend_split(tl, sub["kernels"], _backend_intervals(wins,turns)) if "refused" not in sub else None
  who = [None if not bk else "unresolved" if q is None else "target" if q == bk["target"] else f"queue {q}"
         for q in sub.get("kernels") or [None] * len(tl.kernels)]
  reject_if(len(who) != len(tl.kernels), "full identities require backend labels aligned with every kernel")
  clusters = tl.clusters or [None] * len(tl.kernels)
  if len(clusters) != len(tl.kernels) or any(
      c is not None and not shape(c, cluster=True) for c in clusters):
    raise ValueError("full identities require valid cluster dimensions aligned with every kernel")
  attrs = tl.kernel_launch_attributes or [None] * len(tl.kernels)
  reject_if(len(attrs) != len(tl.kernels), "full identities require launch attributes aligned with every kernel")
  ks = sorted(zip(tl.kernels, tl.grids, tl.idents, who, clusters, attrs, range(len(tl.kernels))), key=lambda x: x[0][0])
  attributed = collections.defaultdict(collections.Counter)
  starts, acc = [x[0][0] for x in ks], collections.defaultdict(lambda: [0, 0])
  seqs, keyed = collections.defaultdict(list), []
  for n_w, w in enumerate(wins):
    for part, (a, b) in w.items():
      for i in range(bisect.bisect_left(starts, a), bisect.bisect_left(starts, b)):
        (s, e, nm, _), grid, (full, block), backend, cluster, attr, at = ks[i]
        seqs[(n_w, part, backend)].append(at)
        reject_if(type(s) is not int or type(e) is not int or e < s, "full identities require integer nonnegative launch durations")
        key = (part, backend, nm, full, tuple(block), tuple(grid), tuple(cluster) if cluster is not None else None)
        row = acc[key]
        keyed.append((key, at))
        if attr is not None and any(v is not None for v in attr):
          attributed[key][tuple(attr)] += 1
        row[0], row[1] = row[0] + 1, row[1] + e - s
  rows = [{"part": p, "backend": backend, "name": nm, "demangled": full, "template": kk.template_of(full, nm),
           "block": list(block), "grid": list(grid), **({"cluster": list(cl)} if cl is not None else {}),
           "launches": c, "busy_ns": ns,
           "launches_turn": None if startup else c / len(wins), "ms_turn": None if startup else ns / 1e6 / len(wins)}
          for (p, backend, nm, full, block, grid, cl), (c, ns) in acc.items()]
  for key, row in zip(acc, rows, strict=True):
    if configurations := attributed.get(key):
      row["cupti_launch_attributes"] = [
        {**dict(zip(tb.CUPTI_LAUNCH_ATTRIBUTES.values(), values, strict=True)), "launches": count}
        for values, count in configurations.items()
      ]
  joined = {}
  if recording is not None:
    reject_if(startup, "the node join reads traced turns, not startup")
    got, facts, summary = node_join(tl, seqs, recording)
    own, _ = tb.kernel_families([tl.kernels[i] for _,i in keyed], [], [str(i) for _,i in keyed])
    cost = collections.defaultdict(collections.Counter)
    per = collections.defaultdict(collections.Counter)
    exposure = collections.defaultdict(collections.Counter)
    for key, at in keyed:
      method = got[at].get("refused") or ("captured" if "bindings" in recording and tl.kernel_graphs[at] is not None else "host" if "bindings" in recording else "aligned")
      group = cost[key[0],key[1],method]
      group["launches"] += 1
      group["exclusive_ns"] += own.get(str(at), 0)

      r = got[at]
      binding = ("node", r["node"], r["facts"], r["name"]) if "node" in r else ("refused", r["refused"], r["why"], None)
      per[key][binding] += 1
      exposure[key][binding] += own.get(str(at), 0)
    for key, row in zip(acc, rows, strict=True):
      row["exclusive_ns"] = sum(exposure[key].values())
      c = per[key]
      row["nodes"] = [{"node": n, "facts": f, "name": nm, "launches": v, "exclusive_ns": exposure[key][k,n,f,nm]} for (k, n, f, nm), v in sorted(c.items(), key=lambda x: (-x[1], str(x[0]))) if k == "node"]
      row["node_refused"] = [{"refused": n, "why": f, "launches": v, "exclusive_ns": exposure[key][k,n,f,None]} for (k, n, f, _), v in sorted(c.items(), key=lambda x: (-x[1], str(x[0]))) if k == "refused"]
    summary["attribution"] = [dict(part=p,backend=b,method=m,**c) for (p,b,m),c in cost.items()]
    joined = {"graph_nodes": facts, "node_join": {**recording["source"], **summary}}
  return {**joined, "turns": 0 if startup else len(wins), "launches": sum(x["launches"] for x in rows), "busy_ns": sum(x["busy_ns"] for x in rows),
          "rows": sorted(rows, key=lambda x: (x["part"], -x["busy_ns"], x["demangled"], x["block"], x["grid"], x.get("cluster", []), x["backend"] or ""))}


def prefill_floor(cls:str, header:list[dict[str, Any]], passes:float, tokens:float, experts_used:int | None, target:dict[str, Any]) -> dict[str, Any]:
  """A matmul class's floor for one prefill turn: per pass the larger of its header bytes read once / bandwidth and its work
  / the measured matrix rate (int8 for a quantized format, bf16 for a float one); the head runs once a turn. Else unknown."""
  pick = {"expert_matmul": lambda x: x["experts"] > 0, "output_head": lambda x: x["role"] == "lm_head",
          "dense": lambda x: not x["experts"] and x["role"] != "lm_head" and x["n"] > 1}
  bw, rates = target.get("memory_bandwidth_gbs"), target.get("matrix_tflops") or {}
  rate = lambda f: rates.get("bf16" if (formats.row(f) or {}).get("family") == "float" else "int8")  # noqa: E731  (quantized formats run int8 MMA)
  cells = [x for x in header if pick[cls](x)] if cls in pick else []
  if not cells or not bw or passes is None or (cls == "expert_matmul" and not experts_used) or not all(rate(x["format"]) for x in cells):
    return unknown(f"the bytes and work of class {cls} at a prefill pass (its tensors, the passes, the target's matrix rates)")
  n = 1 if cls == "output_head" else passes
  t_bytes = sum(x["bytes"] for x in cells) / (bw * 1e9) * 1e3 * n
  t_work = sum(2 * x["k"] * x["n"] * x["count"] * (experts_used if x["experts"] else 1) / (rate(x["format"]) * 1e12) for x in cells) * 1e3 * (1 if cls == "output_head" else tokens)
  return estimate(max(t_bytes, t_work), "max(header bytes / bandwidth x passes, 2 x K x N x tokens / the measured matrix rate: bf16 for a float format, "
                  "int8 for a quantized one)", "every expert reached each pass (a routing profile's reach at the pass's tokens) and the rate the "
                  "engine's kernel runs a format at", inputs={"bytes_ms": t_bytes, "work_ms": t_work, "passes": n, "tokens": tokens})


def layer_count(table:dict[str, Any], name:str) -> int | None:
  """A layer count by data/min_memory.json's tensor-name pattern for it under the header's architecture."""
  from boltbeam.workflow.min_memory import block
  pat = (block((table or {}).get("meta"), (table or {}).get("tensors")) or {}).get("counts", {}).get(name)
  return sum(1 for n, *_ in table["tensors"] if re.search(pat, n)) if pat else None


# --- waves per launch (docs/session-map.md "Waves per launch") -------------------------------------------------------
# Resident blocks a SM by NVIDIA's occupancy calculator's three limits (cuda_occupancy.h: warps, registers, shared memory;
# default carveout, partitioned caching off; block-barrier and virtual-resource limits not modelled: an upper bound, so
# waves are a lower bound), from the chip registry's rows (data/targets.json fact_sources: hardware_scan, occupancy_scan,
# sm_architecture). Waves = blocks / (blocks a SM x SMs); idle share = 1 - waves / ceil(waves) (an estimate).
TAIL_FILL = 0.5  # the flag's line: a last wave under half the slots (display only; idle_share carries the measure)
OCCUPANCY = {"hardware_scan": ("sm_count", "warp_size", "max_threads_per_block", "shared_mem_per_sm_bytes"),
             "occupancy_scan": ("max_threads_per_sm", "max_blocks_per_sm", "registers_per_sm", "registers_per_block", "reserved_shared_mem_per_block_bytes",
                                "max_registers_per_thread"),
             "sm_architecture": ("sm_subpartitions", "register_allocation_unit", "shared_memory_allocation_unit")}


def occupancy(target_id:str | None) -> dict[str, Any]:
  """The chip registry's occupancy facts for the target, flat; or {"refused": every missing one, named by its row}."""
  from boltbeam.target.targets import target_capability
  src = target_capability(target_id or "", "fact_sources") or {}
  out = {k: (src.get(row) or {}).get(k) for row, ks in OCCUPANCY.items() for k in ks}
  miss = [f"{row}.{k}" for row, ks in OCCUPANCY.items() for k in ks if out[k] is None]
  return {"refused": f"missing occupancy facts in data/targets.json {target_id} fact_sources: " + ", ".join(miss)} if miss else out


def blocks_per_sm(threads:int, regs:int, smem:int, f:dict[str, Any], *, footprint=None) -> tuple[int, str]:
  """Resident blocks a SM and the binding limit (cuda_occupancy.h's three limits, default carveout, partitioned caching off)."""
  a = d = f
  warps = math.ceil(threads / d["warp_size"])
  if threads > d["max_threads_per_block"] or not warps:
    return 0, "threads"
  lim = {"blocks": d["max_blocks_per_sm"], "warps": d["max_threads_per_sm"] // d["warp_size"] // warps}
  per_warp = math.ceil(regs * d["warp_size"] / a["register_allocation_unit"]) * a["register_allocation_unit"]
  if per_warp:
    sp = a["sm_subpartitions"]
    fits = per_warp * math.ceil(warps / sp) * sp <= d["registers_per_block"] and per_warp * warps <= d["registers_per_block"] and regs <= a["max_registers_per_thread"]
    lim["registers"] = (d["registers_per_sm"] // sp // per_warp) * sp // warps if fits else 0
  used = smem + d["reserved_shared_mem_per_block_bytes"]
  alloc = math.ceil(used / a["shared_memory_allocation_unit"]) * a["shared_memory_allocation_unit"]
  if alloc:
    lim["shared_memory"] = d["shared_mem_per_sm_bytes"] // alloc
  if footprint is not None: footprint.update(warps=warps,registers=warps*per_warp,shared_bytes=alloc,blocks=1)
  bind = min(lim, key=lambda k: lim[k])
  return lim[bind], bind


def waves(tl:tb.Timeline, wins:list[tuple[int, int]], f:dict[str, Any], n:int, unit:str) -> dict[str, Any]:
  """Per launch shape (name, grid, block, registers, shared memory) in the windows: launches and ms a unit (n units: decode
  steps or prefill turns), blocks/SM and its binding limit, waves, the last wave's fill, idle share and flags; largest
  ms first. Refused when the facts are, or the trace has no resource columns."""
  if "refused" in f:
    return {"refused": f["refused"]}
  if not n:
    return {"refused": f"no {unit} in the windows"}
  if miss := [w for w, ok in (("launch grids", tl.grids), ("block sizes (demangledName, blockX)", tl.idents),
                                 ("registers a thread", tl.resources and any(r[0] is not None for r in tl.resources))) if not ok]:
    return {"refused": "missing occupancy facts: the trace's " + ", ".join(miss) + " (CUPTI kernel rows of an nsys sqlite export)"}
  st = sorted(wins)
  starts = [a for a, _ in st]
  acc: dict[tuple, list[float]] = collections.defaultdict(lambda: [0, 0.0])
  for (s, e, name, _), g, (_, blk), (regs, ss, ds) in zip(tl.kernels, tl.grids, tl.idents, tl.resources):
    if (i := bisect.bisect_right(starts, s) - 1) >= 0 and s < st[i][1]:
      x = acc[(name, tuple(g), tuple(blk), regs, None if ss is None or ds is None else ss + ds)]
      x[0] += 1
      x[1] += (e - s) / 1e6
  sms, rows, lost = f["sm_count"], [], 0.0
  for (name, g, blk, regs, smem), (k, ms) in acc.items():
    blocks, threads = math.prod(g), math.prod(blk)
    if regs is None or smem is None:   # a missing fact refuses the row, named
      rows.append({"name": name, "grid": list(g), "block": list(blk), "launches": k / n, "ms": ms / n, "blocks_per_sm": None,
                   "refused": "the trace gives no " + ("registers a thread" if regs is None else "shared memory a block") + " for this launch"})
      continue
    bps, bind = blocks_per_sm(threads, regs, smem, f)
    if not bps:
      rows.append({"name": name, "grid": list(g), "block": list(blk), "registers": regs, "shared_bytes": smem, "launches": k / n, "ms": ms / n,
                   "blocks_per_sm": 0, "binding": bind, "refused": "the launch does not fit a SM by these facts: a fact is wrong"})
      continue
    w = blocks / (bps * sms)
    full = math.ceil(w)
    fill = w - (full - 1)
    idle = 1 - w / full
    lost += ms / n * idle if w >= 1 else 0.0   # under one wave the launch is latency bound: its empty SMs are no wave loss
    rows.append({"name": name, "grid": list(g), "block": list(blk), "registers": regs, "shared_bytes": smem, "launches": k / n, "ms": ms / n,
                 "blocks_per_sm": bps, "binding": bind, "waves": w, "last_wave_fill": fill, "idle_share": idle,
                 "flag": "under" if w < 1 else "tail" if fill < TAIL_FILL else ""})
  rows.sort(key=lambda r: -r["ms"])
  return {"unit": unit, "sms": sms, "rows": rows,
          "idle_ms": {"value": lost, "label": "estimate", "formula": "sum over launch shapes of at least one wave of ms x (1 - waves / ceil(waves))",
                      "test": "the flagged launches re-gridded to whole waves and timed (region-time)"},
          "bound": "blocks/SM an upper bound (block-barrier and virtual-resource limits not modelled): waves a lower bound"}


def wave_lines(w:str, part:str, x:dict[str, Any] | None, top:int = 8) -> list[str]:
  if not x: return []
  if "refused" in x:
    return [f"  {w} {part} waves: refused: {x['refused']}"]
  tail, under = ([r for r in x["rows"] if r.get("flag") == f] for f in ("tail", "under"))
  out = [f"  {w} {part} waves ({x['sms']} SMs; {x['bound']}): the tail waves' empty share {x['idle_ms']['value']:.3f} ms a {x['unit']} E; "
         f"{len(tail)} tail, {len(under)} under one wave ({sum(r['ms'] for r in under):.3f} ms a {x['unit']}) of {len(x['rows'])} launch shapes; the tail ones by ms:"]
  for r in tail[:top]:
    out.append(f"    {r['flag']:5s} {r['name'][:48]} grid {'x'.join(map(str, r['grid']))} block {'x'.join(map(str, r['block']))} regs {r['registers']} smem {r['shared_bytes']}: "
               f"{r['blocks_per_sm']}/SM ({r['binding']}), {r['waves']:.2f} waves, last {r['last_wave_fill']:.2f}, {r['ms']:.3f} ms a {x['unit']} x {r['launches']:.1f}")
  return out


# --- the map ------------------------------------------------------------------------------------------------------

def bands(turns:list[dict[str, Any]], depths:dict[str, float], row:dict[str, Any] | None) -> dict[str, dict[str, float]]:
  """Each turn at the window nearest its depth: the session's decode steps and prefill turns per window."""
  out = {w: {"steps": 0, "turns": 0} for w in depths}
  for x in turns:
    w = min(depths, key=lambda k: abs(depths[k] - x["depth"]))
    out[w]["steps"] += tb.decode_steps(x["tokens"], x["accepted"], row)
    out[w]["turns"] += 1
  return out


def session_map(captures:list[dict[str, Any]], turns:list[dict[str, Any]], *, main:dict[str, Any], draft:dict[str, Any] | None, engine:str | list[str],
                vendor:str | None, target:dict[str, Any], k:int, kv_type:str | None = None, selection:int | None = None,
                manifest:dict[str, Any] | None = None, routing:dict[str, Any] | None = None, untraced:list[list[dict[str, Any]]] | None = None,
                reference:list[dict[str, Any]] | None = None, traced_runs:list[list[dict[str, Any]]] | None = None,
                draft_selection:int | None = None, previous:dict[str, Any] | None = None, floors:list[dict[str, Any]] | None = None,
                h2d_gbs:float | None = None, first:bool = False, name:str | None = None, lowering:Any = None, server_log:str | None = None,
                summary:str | None = None, tok_step:float | None = None, require_independent:bool = False, since:dict[str, Any] | None = None,
                answers:dict[str, Any] | None = None, after_n:int | None = None, math_roofline:bool = False, sampler_arm=None, route_session=None, recording=None) -> dict[str, Any]:
  """The record. captures: [{path, window, tl?}] (tl: a Timeline already read); turns: the traced record's
  (replay.llama_turns), tagged by window; untraced: the same session's untraced runs (each a list of turns): the
  untraced step per window and the session's steps. reference: [{part (decode or prefill), phase, classes (one, several, or ["*"]), ms or gbs, source,
  window?}] measured rows (ms a step, or a turn). draft_selection: the KV cells the draft's attention reads when it is sparse
  too. The audit's inputs (the module's audit lines): previous, an earlier map record of the same plan (the stock proof);
  floors, [{class, bytes, depth?, source}] bytes a class reads that the header does not give (scaled by depth when `depth`
  names the depth they were counted at); h2d_gbs, the GPU's measured host-to-device copy rate; first, rank with no
  previous record (the plan's first audit, said); name, this record's name for a later proof. server_log: the traced
  run's server log text (graph slots lost, graphs reused; step_axes.slots). summary: the engine's summary_groups row that
  merges classes for display (checked); tok_step: tokens a step for tok/s beside the run's own (step_identity);
  require_independent: a window with no server decode times fails (its step cut has no independent check). since: a previous
  map record: the diff of kernel keys (workflow/kernel_keys.since), its new keys gated at z standard errors of each step.
  answers: the generator's answers on the run's recorded windows (boltbeam.generator_answers.v1, the region stage's
  answers.json): each row's can_express is the generator's, the tables' kept beside it (workflow/generator_coverage).
  Waves per launch read the chip registry's occupancy rows (occupancy); a missing one refuses them, named.
  after_n: the first verify steps of each turn after its prefill, against the rest (after_prefill)."""
  t, eng = table(), tb.engine_keys(engine)[-1]
  rows, phase_row = engine_rows(t, engine, target.get("id"))
  mrows = kl.manifest_rows(manifest,engine,main)
  keys = origin_keys(manifest, engine, vendor, server_log)
  roof=None
  routes=None
  if math_roofline:
    from boltbeam.target.targets import measured_roofline
    from boltbeam.workflow.routing import route_rows
    if manifest and any("routed_shape" in (((e.get("evidence") or {}).get("math") or {}).get("facts") or {}) for e in manifest["entries"]):
      routes=route_rows(manifest)
    if route_session and not routes: raise ValueError("missing route metadata")
    if not keys["index"]: raise ValueError("math roofline requires a generated manifest")
    for sym,item in keys["index"].items():
      if not (item.get("math") or {}).get("shapes") and not item.get("shape_variants"): raise ValueError(f"{sym}: missing operand shapes")
    roof=measured_roofline(target["id"])
    roof["sampler_bias"]=sampler_bias(sampler_arm,server_log)
    if not server_log: raise ValueError("math roofline needs the effective dispatch log")
    effective_dispatch(keys["index"],server_log)
  shapes = tb.shape_rows(engine, target.get("id"), mrows)
  row_d = tb.decode_row(engine)
  vocab = kl.vocab_of(main)
  used, layers = kl.fact(main, "experts_used"), layer_count(main, "attention_layers")
  header = kl.cells(main, "main")
  windows, caps, tls, splits = {}, [], {}, {}
  for c in captures:
    w = c["window"]
    tw = [x for x in turns if x["window"] == w]
    if not tw:
      return {"schema": SCHEMA, "refused": f"window {w}: the session record tags no turn with it"}
    tl = c.get("tl") or tb.timeline_from_nsys(c["path"])
    tls[w] = tl
    depth = round(statistics.fmean(x["depth"] for x in tw))
    windows[w] = {"turns": [x["i"] for x in tw], "depth": depth, "steps": sum(tb.decode_steps(x["tokens"], x["accepted"], row_d) for x in tw),
                  "tokens": sum(x["prompt_n"] for x in tw) / len(tw)}
    splits[w] = backends_of(tl, tw, shapes, vocab)   # one split a capture: the ledger's cut and the map's roles read the same
    caps.append({"cap": kl.read(c["path"], tw, "decode", tl=tl, split=splits[w][1]), "depth": depth, "window": w})
  caps.sort(key=lambda c: c["depth"])
  for w, info in windows.items():
    selected=untraced or [[x for x in turns if x["window"]==w]]
    info["identity"]=window_identity(info["turns"],selected,engine)
    if untraced and not all(info["identity"]): raise ValueError(f"{w}: no timed decode steps")
    per=[x["ms_per_step"] for x in info["identity"]] if untraced else []
    info["untraced_runs_ms"] = per
    info["untraced_step_ms"] = measured(statistics.median(per), f"median of {len(per)} untraced runs, turns {info['turns']}") if per else \
      unknown("the same turns untraced (--untraced): the trace's overhead")
  leds = {}  # one ledger a window: its rankings hold every row of that window (a ledger over several depths ranks the deepest's)
  for c in caps:
    c["step_slice"]={}
    if recording:
      reject_if(len(caps)!=1, "direct dispatch attribution needs one trace and its own recording")
      attach_dispatch(c["cap"],tls[c["window"]],recording,main,draft)
    leds[c["window"]] = led = kl.ledger([{"cap": c["cap"], "depth": c["depth"], "step_slice":c["step_slice"], "untraced_ms": windows[c["window"]]["untraced_step_ms"]["value"]}], main=main, draft=draft,
                                        engine=engine, vendor=vendor, target=target, k=k, kv_type=kv_type, selection={q: v for q, v in (("verify", selection), ("draft", draft_selection)) if v} or None, manifest=manifest,
                                        routing=routing, lowering=lowering)
    gc.apply(led, answers, led.get("columns") or {}, eng)   # can_express: the generator's answer (answers), else the tables', said "not asked"
    if led.get("refused"):   # the decode views stop here; the prefill views need no decode cut
      return {"schema": SCHEMA, "refused": f"kernel ledger, window {c['window']}: {led['refused']}",
              "prefill_only": [prefill_window(tls[x["window"]], [y for y in turns if y["window"] == x["window"]], x["window"], t, rows, phase_row, shapes,
                                              tb.families_for(engine, vendor), vocab, layers, occupancy(target.get("id")), splits[x["window"]], server_log, engine)
                               for x in caps],
              "prefill_by_turn": prefill_by_turn(untraced or traced_runs or [turns])}
  run_turns = untraced or traced_runs or [turns]  # each run once: several traced records are several runs, never one
  depths = {w: windows[w]["depth"] for w in windows}
  per_run = [bands(r, depths, row_d) for r in run_turns]
  band = {w: {q: statistics.median(b[w][q] for b in per_run) for q in ("steps", "turns")} for w in windows}
  fams_rules = tb.families_for(engine, vendor)
  ids = [step_identity.identity(r, engine) for r in run_turns]  # tok/s = tok/step / ms/step, each run (untraced when given)
  tps = statistics.median(x["tok_per_step"] for x in ids if x) if any(ids) else None
  groups_d = summary_groups(engine, summary)
  occ = occupancy(target.get("id"))
  out_windows, aud, rcs = [], [], {}
  for c in caps:
    w, d = c["window"], str(c["depth"])
    tot = leds[w]["depths"][0]
    step = tot["totals"]["step_ms"]["value"]
    tw = [x for x in turns if x["window"] == w]
    wins = [x for x in tb.turn_windows(tls[w], tw) if x]
    dw = [x["decode"] for x in wins]
    sub, bk = splits[w]   # the backend (an engine context's queue) of each launch: drafter vs target by context, not trace stream
    apart = bk["apart"] if bk and bk["draft"] is not None else None
    rt = round_trips(tls[w], dw, shapes, vocab, engine, vendor, k + 1, apart)
    axes = step_axes.window(tls[w], dw, *rt["roles"], windows[w]["steps"], [(r["re"], r["manifest"]) for r in shapes if r.get("manifest")], engine, vendor) \
      if "roles" in rt else {"refused": rt["refused"]}
    # the ledger counts a catch-up pass in its draft phase: each draft row split by its launches' pass roles
    cls = decode_classes(leds[w], t, rows, d, mrows, phase_shares(leds[w], role_times(tls[w], dw, rt["roles"][0])) if "roles" in rt else None, keys,
                         engine_row(t, engine, "output_head_by_rows") is not None,
                         dict(roof,depth=c["depth"],swa=kl.fact(main,"window"),draft_swa=kl.fact(draft,"window"),
                              tokens=min(x["depth"] for x in tw),vocab=vocab,
                              prefix=valid_prefixes(tw,axes.get("verify_widths",[]),row_d,measured_widths=c["step_slice"]["widths"])) if roof else None)
    host = host_idle(tls[w], dw, windows[w]["steps"], rt)
    un = windows[w]["untraced_step_ms"]["value"]
    host["idle_untraced_ms"] = estimate(host["idle_ms"]["value"] - (step - un), "traced idle - (traced step - untraced step): assumes the trace's overhead is all host "
                                        "time (unproven: the traced run is slow outside its windows too, reconcile's injection)", "a graph-level trace of the window "
                                        "(nsys --cuda-graph-trace=graph): the overhead's split between kernel rows and host") if un is not None else unknown("the untraced step (--untraced)")
    pf = prefill_turns(tls[w], [x["prefill"] for x in wins], t, rows, phase_row, shapes, fams_rules, vocab, layers, bk["apart"] if bk else None)
    placed = [x for x, ok in zip(tw, tb.turn_windows(tls[w], tw)) if ok]
    for row, x in zip(pf["per_turn"], placed):
      row.update({"turn": x["i"], "depth": x["depth"], "prompt_n": x["prompt_n"], "prompt_ms": x["prompt_ms"]})
    pf["host"] = prefill_host(tls[w], [x["prefill"] for x in wins])
    backends = {"target": str(bk["target"]), "draft": str(bk["draft"]), "busy_ms": bk["busy_ms"], "by": sub["by"], "disagree": sub["disagree"],
                "source": "submit streams (time_budget.submit_streams): eager work by its stream, a graph's by its launching call's"} if bk else {"refused": sub["refused"]}
    after = None if after_n is None else after_prefill(tls[w], wins, *rt["roles"], after_n) if "roles" in rt else {"refused": rt["refused"]}
    ttft = ttft_view(tls[w], tw, tb.turn_windows(tls[w], tw), bk["apart"] if bk else None, pf["per_turn"], layers, server_log, engine)
    wave = {"decode": waves(tls[w], dw, occ, windows[w]["steps"], "step"), "prefill": waves(tls[w], [x["prefill"] for x in wins], occ, len(wins), "turn")}
    out_windows.append({"window": w, "depth": c["depth"], "turns": windows[w]["turns"], "decode_steps": measured(tot["steps"]["value"], tot["source"]),
                        "step_ms": tot["totals"]["step_ms"], "untraced_step_ms": windows[w]["untraced_step_ms"], "kernels_ms": tot["totals"]["union_ms"],
                        "host": host, "axes": axes, "classes": cls, "prefill": pf, "prefill_tokens": windows[w]["tokens"], "checks": tot["checks"],
                        "counted_steps": windows[w]["steps"], "untraced_runs_ms": windows[w]["untraced_runs_ms"], "class_rows": class_rows(cls), "kernels": kernel_rows(cls),
                        "launch_cost_us": tot.get("launch_cost_us"), "host_idle_ms": tot["totals"]["host_idle_ms"], "exposed_copies_ms": tot["totals"]["exposed_copies_ms"],
                        "backends": backends, "after_prefill": after, "waves": wave, "ttft_view": ttft})
    if recording: out_windows[-1]["dispatch"] = tot["dispatch"]
    aud.append(audit_window(out_windows[-1], leds[w], tls[w], [x["decode"] for x in wins], target=target, vendor=vendor, h2d_gbs=h2d_gbs, floors=floors or [],
                           counted=windows[w]["steps"]))
    # Full ordered logs independently account for terminal verifies with no bonus token.
    if roof and all("ordered_accepts" in t for t in tw) and 1 not in axes["verify_widths"]:
      out_windows[-1]["verified_forwards"]=sum(len(t["ordered_accepts"]) for t in tw)
    local_ids=out_windows[-1]["decode_identity"]=windows[w]["identity"]
    local_yield=statistics.median(x["tok_per_step"] for x in local_ids) if all(local_ids) else None
    rcs[w] = out_windows[-1]["reconcile"] = reconcile(out_windows[-1], aud[-1], untraced or [], turns, row_d, groups_d, tok_step or local_yield, k,
                                                         (step_axes.ROWS["vendors"].get(vendor or "") or {}).get("overhead_split_test"))
  out = finish(out_windows, band, t, target, header, used, reference or [], eng, vendor, k)
  out["prefill_by_turn"] = prefill_by_turn(run_turns)
  out["generator_answers"] = gc.header(answers)   # the answers this map read: generator, revision, target, not_reusable
  out["audit"] = audit(sorted(aud, key=lambda a: a["depth"]), out["session"], windows, previous, first, rcs)
  out["name"] = name
  if roof:
    out["measured_chip"]=roof
    out["checks"].append(kv_scaling(out["windows"]))
    for window in out["windows"]:
      price_controller_rows(window["kernels"],roof)
      if routes:
        key=window["window"]
        tw=[x for x in turns if x["window"]==key]
        cut=next(c["step_slice"] for c in caps if c["window"]==key)
        window["routing"]=routed_window(tls[key],tw,tb.turn_windows(tls[key],tw),routes,route_session["turns"] if route_session else None,cut["launches"])
        for r in window["kernels"]:
          model=r.get("roofline") or {}
          if operand_layout(model).get("selection")=="plan" and model["op"]=="select":
            if not math.isclose(window["routing"]["dispatches"].get(r["origin"]["entry"],0),model["launches_step"]*window["decode_steps"]["value"]):
              raise ValueError(f"{key}: router selection count differs from ledger for {r['symbol']}")
        if route_session:
          window["routing"]["receipt"]=route_session["receipt"]
          price_routed_rows(window["kernels"],roof,window["routing"]["distinct"],window["decode_steps"]["value"])
      window["family_roofline"]=family_roofline(window["kernels"])
      window["throughput_sensitivity"]=throughput_sensitivity(window,window["family_roofline"])
      window["launch_cost_us"]=dict(value=roof["graph_dispatch_us"],pdl=roof["pdl_dispatch_us"],source="measured_chip")
      invalid=[k["symbol"] for k in window["kernels"] if k.get("roofline",{}).get("missing")]
      out["checks"].append(dict(check=f"window {window['window']}: generated operand floors",ok=not invalid,
                                gate=True,why=f"{len(invalid)} missing or invalid, see kernels[].roofline",symbols=invalid))
  out["identity"] = ids
  out["checks"] += [c for w, rc in rcs.items() for c in reconcile_checks(w, rc, require_independent)]
  out["ok"] = gate_ok(out["checks"])
  out["floor"] = session_floor(rcs, band, k, tps, tok_step)
  if server_log is not None:
    out["slots"] = step_axes.slots(server_log, engine)
  out["origin_source"] = keys["source"]
  out["busy_note"] = (engine_row(t, engine, "busy") or {}).get("why")   # an engine whose launches overlap: busy beside exclusive (busy_lines)
  if since is not None:
    out["since"] = kk.since(since, out)
    out["checks"].append(since_check(out))
    out["ok"] = gate_ok(out["checks"])
  return out


def prefill_by_turn(runs:list[list[dict[str, Any]]]) -> dict[str, Any]:
  """Every turn's prefill against its depth, from the engine's own timings (prompt_ms, prompt_n; median over the runs):
  ms, tokens and us a prompt token, by turn in order; and the least-squares slope of us a token on depth (k tokens)."""
  by: dict[Any, list[dict[str, Any]]] = collections.defaultdict(list)
  for r in runs:
    for x in r:
      by[x["i"]].append(x)
  rows = []
  for i, xs in sorted(by.items(), key=lambda kv: kv[0]):
    ms, n = statistics.median(x["prompt_ms"] for x in xs), statistics.median(x["prompt_n"] for x in xs)
    rows.append({"turn": i, "depth": statistics.median(x["depth"] for x in xs), "prompt_n": n, "prompt_ms": ms, "us_token": ms * 1e3 / n if n else None, "runs": len(xs)})
  pts = [(r["depth"] / 1e3, r["us_token"]) for r in rows if r["us_token"] is not None]
  slope = None
  if len(pts) > 2 and (vx := statistics.pvariance([x for x, _ in pts])) > 0:
    mx, my = statistics.fmean(x for x, _ in pts), statistics.fmean(y for _, y in pts)
    slope = derived(sum((x - mx) * (y - my) for x, y in pts) / len(pts) / vx, "least-squares slope of us a prompt token on depth (k tokens)", "every turn's engine timings")
  return {"source": "the engine's own prompt timings (the session records' turns, median over runs)", "rows": rows, "us_token_per_ktok": slope}


def since_check(rec:dict[str, Any]) -> dict[str, Any]:
  """New kernel keys against the previous map: per window their ms a step within z standard errors of the step. Gated
  only when both maps hold the same windows at the same depths (another depth launches other kernels: the KV stream
  pages deeper); a generated key (a kernel the loaded list installs) is expected, listed and never gated."""
  d = rec["since"]
  if d.get("refused"):
    return {"check": "new kernels since the previous map", "gate": True, "ok": False, "why": d["refused"]}
  gen = [x for x in d["new"] if x["origin"] == "generated"]
  new, bad, parts = {x["key"] for x in d["new"] if x["origin"] != "generated"}, [], []
  for x in rec["windows"]:
    ms = sum(k["ms_step"] for k in x["kernels"] if k["key"] in new)
    st = x["step_ms"]
    n = st.get("n") or x["decode_steps"]["value"]
    b = Z * st["step_sd"] / math.sqrt(n) if st.get("step_sd") is not None and n > 1 else None
    parts.append(f"{x['window']} {ms:.3f} ms against " + ("U" if b is None else f"{b:.3f}"))
    bad += [x["window"]] if ms and (b is None or ms > b) else []
  same = d["windows"]["same"]
  why = (f"{len(new)} new keys not generated, {Z:g} SE of each window's step: " + "; ".join(parts) +
         (f"; {len(gen)} generated keys new (installed by the kernel list: expected, not gated): " + ", ".join(x["key"] for x in gen) if gen else ""))
  if not same:
    why = f"not gated: the windows differ ({d['windows']['previous']} against {d['windows']['current']}; other depths launch other kernels); " + why
  return {"check": "new kernels since the previous map", "gate": same, "ok": not bad, "why": why}


def session_floor(rcs:dict[str, dict[str, Any]], band:dict[str, dict[str, float]], k:int, tps:float | None, tok_step:float | None) -> dict[str, Any]:
  """The whole-step floors weighted over the windows by the session's steps nearest each, with tok/s at the run's tok/step
  (step_identity over its turns) and at --tok-step; a fixed tok/step holds at a fixed K only."""
  wt = {w: band[w]["steps"] for w in rcs}
  tot = sum(wt.values()) or 1
  mean = lambda f: sum(wt[w] * f(rc) for w, rc in rcs.items()) / tot  # noqa: E731
  s = {q: mean(lambda rc: rc["whole"][q]) for q in ("bytes_only_ms", "floor_low_ms", "floor_ms", "now_ms")}
  s["traced_ms"] = mean(lambda rc: rc["step_ms"])
  s["overhead_ms"] = mean(lambda rc: rc["untraced"]["trace_overhead_ms"]) if all(rc["untraced"] for rc in rcs.values()) else None
  return {"session": s, "tok_per_step": tps, "tok_step_given": tok_step, "k": k, "weights": wt,
          "note": f"tok/s = tok/step / ms a step; the run's tok/step holds at its K ({k}) only: a floor that cheapens the draft passes can move the best K"}


def finish(wins:list[dict[str, Any]], band:dict[str, dict[str, float]], t:dict[str, Any], target:dict[str, Any],
           header:list[dict[str, Any]], used:int | None, reference:list[dict[str, Any]], eng:str, vendor:str | None, k:int) -> dict[str, Any]:
  """Rows per (phase, class) with each window's figures, session seconds over the bands, the non-kernel rows and checks."""
  steps_s = sum(b["steps"] for b in band.values())
  turns_s = sum(b["turns"] for b in band.values())
  ref = lambda part, ph, c, w: next((r for r in reference if r["part"] == part and r["phase"] == ph and r["classes"] == [c] and r.get("window") in (None, w)), None)  # noqa: E731
  decode, prefill, checks = {}, {}, []
  for x in wins:
    w, st = x["window"], band[x["window"]]
    for key, g in x["classes"].items():
      row = decode.setdefault(key, {"phase": key[0], "class": key[1], "windows": {}, "gap_s": 0.0, "gap_known": True, "reachable_s": 0.0, "reachable_known": True})
      fl = g["limits"]["floor"]  # the reconciliation's floor (max of the unrefuted limits): one floor per class in the record
      row["gap_known"] &= bool(g["binding"])  # a row with no limit at all floors at 0: the gap is then an upper bound
      lab = "derived" if g["floor_labels"] <= {"derived"} and not g["no_bytes_ms"] and math.isclose(fl, g["floor_ms"]) else "estimate"
      floor = {"value": fl, "label": lab, "binding": g["binding"].most_common(1)[0][0] if g["binding"] else None, "bytes_only_ms": g["limits"]["bytes_only"],
               **({"formula": "sum of the ledger's limits (bytes / bandwidth)", "inputs": ["ledger rows"]} if lab == "derived" else
                  {"formula": "sum over the rows of the max of their unrefuted limits (kernel_ledger.launch_limits)", "test": "the row run alone at its limit (a region timer)"})}
      rv = reference_of(ref("decode", key[0], key[1], w), g["bytes"] if not g["no_bytes_ms"] else None)
      cp = estimate(g["cp_ms"], "the ledger rows' critical_path_ms summed (sum of single-removal ceilings: an upper bound)", "the candidate's own trace (span-saving)") \
        if g["cp_known"] else unknown("launch call times for every row (an nsys export with the runtime API rows)")
      row["windows"][w] = {"launches": measured(g["launches"], "the ledger"), "now_ms": measured(g["now_ms"], "the ledger: exclusive, traced"), "floor_ms": floor, "critical_path_ms": cp,
                           "reference_ms": rv, "can_express": express(g), "generated": sorted(g["generated"])}
      row["gap_s"] += (g["now_ms"] - fl) * st["steps"] / 1e3  # the audit queue's definition: (now - floor) x the band's steps
      if rv["value"] is None:
        row["reachable_known"] = False
      else:
        row["reachable_s"] += max(0.0, g["now_ms"] - rv["value"]) * st["steps"] / 1e3
    for (ph, c), ms in x["prefill"]["ms"].items():
      row = prefill.setdefault((ph, c), {"phase": ph, "class": c, "windows": {}, "gap_s": 0.0, "gap_known": True, "reachable_s": 0.0, "reachable_known": True})
      fl = prefill_floor(c, header, x["prefill"]["passes"], x["prefill_tokens"], used, target) if ph == "target" else unknown("the draft head's prefill bytes (its header's join)")
      if fl["value"] is None and c in NO_WEIGHTS:
        fl = estimate(0.0, "no weight bytes: 0 (a lower bound)", "the bytes these kernels read and write (the engine's graph)")
      rv = reference_of(ref("prefill", ph, c, w), None)
      row["windows"][w] = {"now_ms": measured(ms, "prefill windows: exclusive, traced, ms a turn"), "floor_ms": fl, "reference_ms": rv}
      grids = [g for g in x["prefill"].get("grids", []) if (g["phase"],g["class"]) == (ph,c)]
      if grids:
        row["windows"][w]["launches"] = measured(sum(g["launches_turn"] for g in grids), "prefill kernel starts per traced turn")
      if fl["value"] is None:
        row["gap_known"] = False
      else:
        row["gap_s"] += (ms - fl["value"]) * st["turns"] / 1e3
      if rv["value"] is None:
        row["reachable_known"] = False
      else:
        row["reachable_s"] += max(0.0, ms - rv["value"]) * st["turns"] / 1e3
    step = x["step_ms"]["value"]
    loose = sum(g["now_ms"] for (_, c), g in x["classes"].items() if unattributed(t, c))
    sds = [g["sd"] for (_, c), g in x["classes"].items() if unattributed(t, c)]
    se3 = Z * sum(sds) / math.sqrt(x["decode_steps"]["value"]) if None not in sds and x["decode_steps"]["value"] > 1 else None
    checks.append({"check": f"window {w}: unattributed share of the step", "gate": True, "ok": 100 * loose / step <= UNATTRIBUTED_MAX_PCT, "pct": 100 * loose / step,
                   "why": f"{loose:.3f} of {step:.3f} ms a step in {', '.join(t['unattributed'])}, {t['unseen']['prefix']}* ({100 * loose / step:.1f}%, at most {UNATTRIBUTED_MAX_PCT:g}%, the design's S0 "
                          f"line; derived beside it, {Z:g} SE of those rows' per-step sd: " + ("unknown" if se3 is None else f"{se3:.3f} ms") + ")"})
    checks.append(unseen_check(w, x, t))
    checks += [{**c, "check": f"window {w}: {c['check']}"} for c in x["checks"]]
  # prefill classes are kept per window (the expression column is the decode's when the class runs in both)
  key_s = lambda r: -(r["gap_s"])  # noqa: E731
  out = {"schema": SCHEMA, "engine": eng, "vendor": vendor, "target": target.get("id"), "k": k,
         "session": {"decode_steps": derived(steps_s, "the session's decode steps (tokens - tokens_from_prompt - accepted), median over its runs", "turns"),
                     "turns": derived(turns_s, "the session's turns", "turns"),
                     "bands": {w: {"decode_steps": derived(b["steps"], "steps of the turns nearest this window by depth", "turns"),
                                   "turns": derived(b["turns"], "turns nearest this window by depth", "turns")} for w, b in band.items()}},
         "windows": [{q: v for q, v in x.items() if q not in ("classes", "prefill", "checks")} | {"prefill_view": prefill_view(x["prefill"]), "prefill_passes": derived(x["prefill"]["passes"], "the target's launches of its most launched attention kernel a turn / the header's attention layers", "launches"),
                                                                                                  "prefill_tokens": measured(x["prefill_tokens"], "the record's prompt_n")} for x in wins],
         "decode": sorted(decode.values(), key=key_s), "prefill": sorted(prefill.values(), key=key_s),
         "reference_groups": groups(reference, {"decode": decode, "prefill": prefill}, band), "checks": checks}
  out["ok"] = gate_ok(checks)
  return out


def header_id(table:dict[str, Any] | None) -> str | None:
  """A model header's identity: sha256 of its tensors (name, dims, type) in order; None without one."""
  return sha256_json([list(t) for t in table["tensors"]]) if table and table.get("tensors") else None


def record_inputs(record:dict[str, Any], arm:str | None, folder:pathlib.Path, engine:str | list[str], want:dict[str, bool]) -> dict[str, Any]:
  """What a traced run's own record already says, for the inputs the user did not give (want: {model, draft, manifest,
  server_log}: True where the flag is missing): the header tables its server read (the engine adapter's run_headers: the
  model and draft files of its command), the kernel list its switches named (the arm's `kernels`: exactly one), and its
  server log (collectors/session_ab.log_of). {main, draft, manifest, server_log, said: [...], missing: {flag: why}}."""
  from boltbeam.collectors.session_ab import log_of
  from boltbeam.workflow import session_ab as sab, tune
  eng = tb.engine_keys(engine)[-1]
  runs = sab.attribution_runs(record, arm) if arm else []
  a = runs[0] if runs else None
  argv = (a or {}).get("command") or (record.get("inputs") or {}).get("server_argv") or []
  env = {**((record.get("inputs") or {}).get("server_env") or {}), **((a or {}).get("switches") or {})}
  program = ((a or record).get("binary") or {}).get("path")
  out:dict[str, Any] = {"main": None, "draft": None, "manifest": None, "server_log": None, "said": [], "missing": {}}
  if want.get("model") or want.get("draft"):
    ad = tune.adapter(eng) if eng in tune.table()["engines"] else None
    hdr = (replay.REPLAY_ENGINES.get(eng) or {}).get("headers")   # a server engine's own model-file reader (argv only)
    rh = getattr(ad, "run_headers", None) or (hdr and (lambda a, _e, _p: hdr(a)))
    if not rh:
      out["missing"]["--model"] = f"{eng} has no adapter that reads a run's model files (run_headers): give --model (and --draft) as header tables"
    elif not argv:
      out["missing"]["--model"] = "the record states no server command: give --model (and --draft)"
    else:
      try:
        got = rh(list(argv), env, program)   # the knob table's adapter, else the replay engine's header reader
      except Exception as exc:  # noqa: BLE001  a moved model file, an unreadable build: said, never a traceback
        out["missing"]["--model"] = out["unread"] = f"the run's model files could not be read ({type(exc).__name__}: {exc}): give --model (and --draft)"
        return out
      out["said"] += [w for w in got["said"] if (w.startswith("main") and want.get("model")) or (w.startswith("draft") and want.get("draft"))]
      out["main"], out["draft"] = got["main"] if want.get("model") else None, got["draft"] if want.get("draft") else None
      if want.get("model") and got["main"] is None:
        out["missing"]["--model"] = "the run's command names no model file: give --model"
  if want.get("manifest") and a is not None:
    lists = sorted((a.get("kernels") or {}).keys())
    want_sha = (a.get("files") or {}).get(lists[0]) if len(lists) == 1 else None
    if len(lists) == 1 and pathlib.Path(lists[0]).is_file() and want_sha and replay._sha256(pathlib.Path(lists[0])) != want_sha:
      out["missing"]["--manifest"] = f"the arm's kernel list {lists[0]} changed since the run (sha256 not the record's): give the list it ran with --manifest"
    elif len(lists) == 1 and pathlib.Path(lists[0]).is_file():
      out["manifest"] = lists[0]
      out["said"].append(f"kernel list: {lists[0]} (the arm's switches named it" + (", sha256 the record's)" if want_sha else "; the record holds no sha256 of it)"))
    elif len(lists) > 1:
      out["missing"]["--manifest"] = f"the arm's switches named {len(lists)} kernel lists: give the one the map joins with --manifest"
    elif lists:
      out["missing"]["--manifest"] = f"the arm's kernel list {lists[0]} is no longer on disk: give --manifest"
  if want.get("server_log") and a is not None and (log := log_of(folder, a)).is_file():
    out["server_log"] = str(log)
    out["said"].append(f"server log: {log}")
  return out


def config(sessions:list[tuple[dict[str, Any] | None, str | None]], engine:str | list[str], main:dict[str, Any] | None, draft:dict[str, Any] | None,
           k:int) -> dict[str, Any]:
  """What the map was made of, for a later reader to hold its inputs to (coverage-scan's config check): the traced
  build of every --session record (its binary version, collectors/replay.build_metadata, and the binary's sha256), the
  model file the server loaded and the header's identity, and the draft setting (k, the draft header's identity).
  A record that states no build, or records whose builds differ, leave build and binary_sha256 None and say why
  (`build_unverified`): a reader never takes an unknown build as a match."""
  seen, models, programs = [], [], []
  for session, arm in sessions:
    a = next((x for x in (session or {}).get("arms") or [] if x.get("name") == arm), None) if arm else None
    binary = (a or session or {}).get("binary") or {}
    argv = (a or {}).get("command") or ((session or {}).get("inputs") or {}).get("server_argv") or []
    seen.append((replay.build_metadata(tb.engine_keys(engine)[-1], binary.get("version")) or None, binary.get("sha256")))
    models.append(replay.model_of(list(argv)))
    programs.append(binary.get("path"))
  out = {"build": None, "binary_sha256": None, "model": pathlib.Path(models[0]).name if models and models[0] else None,
         "header_sha256": header_id(main), "draft": {"k": k, "header_sha256": header_id(draft)},
         "program": programs[0] if programs and len(set(programs)) == 1 else None,   # where the build is (its record, its source): never a key
         "model_path": models[0] if models and len(set(models)) == 1 else None}     # where the header is read again (coverage-scan): never a key
  if not seen or any(b is None or sha is None for b, sha in seen):
    return {**out, "build_unverified": "a --session record states no build (no binary version or sha256)"}
  if len({json.dumps(x, sort_keys=True) for x in seen}) > 1:
    return {**out, "build_unverified": f"the --session records' builds differ: {sorted({str(b.get('build')) for b, _ in seen})}", "builds": [b for b, _ in seen]}
  return {**out, "build": seen[0][0], "binary_sha256": seen[0][1]}


def unseen_check(w:str, x:dict[str, Any], t:dict[str, Any]) -> dict[str, Any]:
  """The kernels no family row knows (unseen:<key> rows): ok while their time a step is within z standard errors of the
  step (derived from the window's own step spread), so a new kernel above the noise fails the map; each named with ms."""
  un = sorted(((c, g["now_ms"]) for (_, c), g in x["classes"].items() if c.startswith(t["unseen"]["prefix"])), key=lambda u: -u[1])
  st = x["step_ms"]
  n = st.get("n") or x["decode_steps"]["value"]
  se = st["step_sd"] / math.sqrt(n) if st.get("step_sd") is not None and n > 1 else None
  ms = sum(v for _, v in un)
  bound = None if se is None else Z * se
  return {"check": f"window {w}: kernels no family row knows (unseen)", "gate": True, "ok": not un or (bound is not None and ms <= bound), "ms": ms,
          "why": (f"{len(un)} unseen, {ms:.3f} ms a step against {Z:g} SE of the step " + ("unknown" if bound is None else f"{bound:.3f} ms") + ": " +
                  "; ".join(f"{c.removeprefix(t['unseen']['prefix'])} {v:.3f}" for c, v in un)) if un else "every launch matches a family row"}


def groups(reference:list[dict[str, Any]], parts:dict[str, dict[tuple, dict[str, Any]]], band:dict[str, dict[str, float]]) -> list[dict[str, Any]]:
  """A reference row measured over several classes of a phase ("*": all of them; another engine splits its time its own
  way): per window the classes' summed time against it, and the reachable seconds over the bands."""
  out = []
  for r in (r for r in reference if r["classes"] != [r["classes"][0]] or r["classes"] == ["*"]):
    rows = [x for (ph, c), x in parts[r["part"]].items() if ph == r["phase"] and (r["classes"] == ["*"] or c in r["classes"])]
    g = {"part": r["part"], "phase": r["phase"], "classes": r["classes"], "windows": {}, "reachable_s": 0.0}
    for w, b in band.items():
      if r.get("window") not in (None, w) or not (cells := [x["windows"][w] for x in rows if w in x["windows"]]):
        continue
      now = sum(c["now_ms"]["value"] for c in cells)
      rv = measured(r["ms"], r["source"]) if r.get("ms") is not None else unknown("a time for the group (a rate needs the classes' bytes)")
      g["windows"][w] = {"now_ms": derived(now, "sum of the classes' time", r["classes"]), "reference_ms": rv}
      if rv["value"] is not None:
        g["reachable_s"] += max(0.0, now - rv["value"]) * b["steps" if r["part"] == "decode" else "turns"] / 1e3
    out.append(g)
  return out


def reference_of(r:dict[str, Any] | None, by:float | None) -> dict[str, Any]:
  """A --reference row as the class's reference: its measured time, or its measured rate on the class's bytes (derived)."""
  if r and r.get("ms") is not None:
    return measured(r["ms"], r["source"])
  if r and r.get("gbs") and by:
    return derived(by / (r["gbs"] * 1e6), "class bytes / a measured rate", {"gbs": r["gbs"], "source": r["source"]})
  return unknown("a measured row of this class on its shapes: another engine's trace of the session, or a microbench (--reference)")


def express(g:dict[str, Any]) -> dict[str, Any]:
  """Whether the search can express the class: yes (every row), partial (some), no (none), with the largest missing pieces;
  for matmuls the share of the class's bytes per format the search supports, has pending a check, or refuses (for its op)."""
  share = g["propose_ms"] / g["now_ms"] if g["now_ms"] else 0.0
  fb, tot = g.get("fmt_bytes") or {}, sum(b for _, b in (g.get("fmt_bytes") or {}).values())
  by = collections.Counter({k if k in ("supported", "pending") else "refused": 0.0 for k, _ in fb.values()})
  for k, b in fb.values():
    by[k if k in ("supported", "pending") else "refused"] += b / tot
  ans = "yes" if share >= 0.999 else "no" if share <= 0.001 else "partial"
  if ans != "no" and by["pending"]:   # a pending route is a plan (no kernel compiled, checked or timed): never "yes"
    ans = "partial" if by["supported"] else "plan only (pending)"
  return {"answer": ans, "share": share,
          "missing": [m for m, _ in g["missing"].most_common(3)], "generated": sorted(g["generated"]),
          "by": [b for b, _ in (g.get("by") or collections.Counter()).most_common()], "disagree": [d for d, _ in (g.get("disagree") or collections.Counter()).most_common(2)],
          **({"bytes_share": dict(by), "by_format": {f: {"status": k, "share": b / tot} for f, (k, b) in sorted(fb.items(), key=lambda x: -x[1][1])}} if tot else {})}


# --- the audit ----------------------------------------------------------------------------------------------------

def _calls(tl:tb.Timeline, wins:list[tuple[int, int]], word:str) -> tuple[int, float]:
  """Host API calls whose name holds `word`, started inside the windows: count and summed ms."""
  st = [c[0] for c in tl.calls]
  hit = [c for a, b in wins for c in tl.calls[bisect.bisect_left(st, a):bisect.bisect_left(st, b)] if word in c[2]]
  return len(hit), sum(e - s for s, e, _ in hit) / 1e6


def _h2d_bytes(tl:tb.Timeline, wins:list[tuple[int, int]]) -> int:
  return sum(c["bytes"] or 0 for c in tl.copies if c["kind"] == "HtoD" and any(a <= c["start_ns"] < b for a, b in wins))


def audit_window(x:dict[str, Any], led:dict[str, Any], tl:tb.Timeline, wins:list[tuple[int, int]], *, target:dict[str, Any], vendor:str | None,
                 h2d_gbs:float | None, floors:list[dict[str, Any]], counted:int) -> dict[str, Any]:
  """One window: per class now / floor / se and its phases, the copies and host rows, and the shape flags."""
  d = led["depths"][0]
  n, bw = d["steps"]["value"], target.get("memory_bandwidth_gbs")
  classes: dict[str, dict[str, Any]] = {}
  for (phase, cls), g in x["classes"].items():
    c = classes.setdefault(cls, {"now_ms": 0.0, "floor_ms": 0.0, "floor_low_ms": 0.0, "bytes_only_ms": 0.0, "launches": 0.0, "sd": 0.0, "label": "derived", "phases": {},
                                 "binding": collections.Counter(), "kernels": []})
    c["now_ms"] += g["now_ms"]
    c["floor_ms"] += g["limits"]["floor"]  # max of the row's limits, summed over its rows (kernel_ledger.launch_limits)
    c["floor_low_ms"] += g["limits"]["floor_low"]
    c["bytes_only_ms"] += g["limits"]["bytes_only"]
    c["binding"].update(g["binding"])
    c["launches"] += g["launches"]
    c["phases"][phase] = g["now_ms"]
    c["sd"] = None if c["sd"] is None or any(k["step_sd"] is None for k in g["kernels"]) else c["sd"] + sum(k["step_sd"] for k in g["kernels"])
    if g["no_bytes_ms"] or not g["floor_labels"] <= {"derived"} or (g["limits"]["floor"] > g["floor_ms"] and not math.isclose(g["limits"]["floor"], g["floor_ms"])):
      c["label"] = "estimate"
    c["kernels"] += [{**k, "phase": phase} for k in g["kernels"]]
    c.setdefault("missing", collections.Counter()).update(g["missing"])   # the coverage's words (kind: what), ms each: the queue prints them
    c.setdefault("disagree", collections.Counter()).update(g.get("disagree") or {})
  for f in floors:
    if (c := classes.get(f["class"])) and bw:
      by = f["bytes"] * (x["depth"] / f["depth"] if f.get("depth") else 1.0)
      if (ms := by / (bw * 1e9) * 1e3) > c["floor_ms"]:
        c.update(floor_ms=ms, label="estimate", floor_source=f"{by / 1e6:.1f} MB / {bw} GB/s: {f['source']}")
  for c in classes.values():  # the rows' per-step sds summed: rows of one step co-vary (clocks, heat), so the sum is the safe side
    sd = c.pop("sd")
    c["se_ms"] = sd / math.sqrt(n) if sd is not None and n > 1 else None
    c["binding"] = c["binding"].most_common(1)[0][0] if c["binding"] else None
  host = x["host"]
  idle_t, idle_u = host["idle_ms"]["value"], host["idle_untraced_ms"]["value"]  # a step of the counters' (`counted` steps)
  launches, launch_ms = _calls(tl, wins, AUDIT["calls"].get(vendor or "", {}).get("graph_launch", "\0"))
  exposed = d["totals"]["exposed_copies_ms"]["value"]  # copy time with no kernel, in the ledger's steps (measured)
  h2d = _h2d_bytes(tl, wins) / n
  cf = h2d / (h2d_gbs * 1e9) * 1e3 if h2d_gbs else 0.0
  classes["exposed_copies"] = {"now_ms": exposed, "floor_ms": cf, "floor_low_ms": cf, "bytes_only_ms": cf, "label": "derived" if h2d_gbs else "unknown", "se_ms": None,
                               "h2d_bytes": h2d, "phases": {}, "kernels": [], "binding": "h2d bandwidth (host-to-device only)" if h2d_gbs else "unknown"}
  one = launch_ms / launches if launches else 0.0  # one graph launch call: the least a host round trip costs (traced)
  serial = sum(r["gaps"] for r in (host.get("round_trips") or {}).get("rows") or [] if not r["transition"].startswith("inside "))
  classes["host"] = {"now_ms": idle_u if idle_u is not None else idle_t, "now_label": "estimate" if idle_u is not None else "measured",
                     "floor_ms": one * max(1.0, serial), "floor_low_ms": one, "bytes_only_ms": one, "label": "estimate" if launches else "unknown", "se_ms": None, "phases": {},
                     "kernels": [], "one_round_trip_ms": one, "serial_round_trips": serial, "binding": "host",
                     "floor_formula": "round trips a step between passes (traced) x one graph launch call", "traced_ms": idle_t,
                     "by_cause_ms": {k: v["value"] for k, v in host["by_cause_ms"].items()}}
  for c in classes.values():
    c["gap_ms"] = c["now_ms"] - c["floor_ms"]
  return {"window": x["window"], "depth": x["depth"], "steps": n, "step_ms": d["totals"]["step_ms"]["value"],
          "compute_units": target.get("compute_units"),
          "untraced_step_ms": x["untraced_step_ms"]["value"], "launch_floor_us": d["launch_floor_us"]["value"], "classes": classes,
          "flags": flags(classes, host, tl, wins, n, target, vendor)}


def flags(classes:dict[str, dict[str, Any]], host:dict[str, Any], tl:tb.Timeline, wins:list[tuple[int, int]], n:int, target:dict[str, Any],
          vendor:str | None) -> list[dict[str, Any]]:
  """The shape flags of one window (see the module), each with its class and its ms a step."""
  sms, bw, out = target.get("compute_units"), target.get("memory_bandwidth_gbs"), []
  rows = [(cls, k) for cls, c in classes.items() for k in c["kernels"]]
  se = lambda k: (k["step_sd"] or 0.0) / math.sqrt(n)  # noqa: E731
  for cls, k in rows:
    blocks = math.prod(k["grid"])
    if sms and blocks < sms and k["ms"] - (k["floor_ms"] or 0.0) > Z * se(k):
      out.append({"flag": "grid", "class": cls, "phase": k["phase"], "kernel": k["kernel"], "grid": k["grid"], "ms": k["ms"] * (1 - blocks / sms), "time_ms": k["ms"],
                  "why": f"{blocks} blocks on {sms} compute units: {1 - blocks / sms:.0%} of the GPU idle while it runs"})
  for cls, k in [(cls, k) for cls, k in rows if k["limit_ms"] and k.get("launch_bytes_ms") and k["ms"] > Z * se(k)] if bw else []:
    if k["ms"] - k["launch_bytes_ms"] > Z * se(k):  # against the t0 + bytes / bandwidth fit at the group's own bytes a launch
      mb = k["limit_ms"] * bw / k["launches"] if k["launches"] else 0.0  # ms x GB/s = MB
      out.append({"flag": "bandwidth", "class": cls, "phase": k["phase"], "kernel": k["kernel"], "grid": k["grid"], "ms": k["ms"] - k["launch_bytes_ms"], "time_ms": k["ms"],
                  "why": f"{'at least ' if k.get('bound') == 'lower' else ''}{bw * k['limit_ms'] / k['ms']:.0f} GB/s ({k['label']} bytes"
                         f"{', a lower bound' if k.get('bound') == 'lower' else ''}, {mb:.1f} MB a launch) against {bw * k['limit_ms'] / k['launch_bytes_ms']:.0f} GB/s "
                         "from t0 + bytes / bandwidth at its own bytes a launch"})
  for cls, k in [(cls, k) for cls, k in rows if k.get("structure_ms")] if bw else []:   # a copy only another kernel reads: its bytes said, kept out of the floor
    out.append({"flag": "structure", "class": cls, "phase": k["phase"], "kernel": k["kernel"], "grid": k["grid"], "ms": k["ms"] - (k["floor_ms"] or 0.0), "time_ms": k["ms"],
                "why": f"{k['structure_ms'] * bw / k['launches'] if k['launches'] else 0.0:.1f} MB a launch ({k['structure_ms']:.3f} ms at bandwidth) a copy only the next kernel reads: "
                       "structure bytes, kept out of the floor (a consumer reading the source format needs none)"})
  one = classes["host"]["one_round_trip_ms"]
  for a, b, ms in host.get("pairs_ms") or []:
    if one and ms > one:
      out.append({"flag": "host gap", "class": "host", "kernel": f"{a} -> {b}", "ms": ms, "why": f"{ms:.3f} ms a step of idle between them, above one graph launch ({one:.3f})"})
  words = AUDIT["calls"].get(vendor or "", {})
  for what, cause in (("reinstantiate", None), ("sync", "sync")):  # a sync's call time is waiting: its cost is the idle it leaves
    if words.get(what) and (got := _calls(tl, wins, words[what]))[0]:
      ms = classes["host"]["by_cause_ms"].get(cause, 0.0) if cause else got[1] / n
      out.append({"flag": what, "class": "host", "kernel": words[what], "ms": ms, "per_step": got[0] / n,
                  "why": f"{got[0] / n:.2f} calls a step; {ms:.3f} ms a step of {'idle in them (traced)' if cause else 'call time'}"})
  return sorted(out, key=lambda f: -f["ms"])  # ms: what the shape costs a step (idle compute units' share, time over the reach, idle)


# --- the reconciliation -----------------------------------------------------------------------------------------------

def class_rows(cls:dict[tuple, dict[str, Any]]) -> list[dict[str, Any]]:
  """The window's (phase, class) kernel rows as the record keeps them (the reconciliation's input)."""
  return [{"phase": g["phase"], "class": g["class"], "now_ms": g["now_ms"], "launches": g["launches"], "floor_ms": g["limits"]["floor"], "floor_low_ms": g["limits"]["floor_low"],
           "bytes_only_ms": g["limits"]["bytes_only"], "binding": g["binding"].most_common(1)[0][0] if g["binding"] else None, "launch_part_ms": g.get("launch_part_ms", 0.0),
           "cp_ms": g["cp_ms"] if g["cp_known"] else None, "step_sd_ms": g["sd"], "refuted": [[q, v] for q, v in (g.get("refuted") or {}).items()],
           "kernels": [{"key": k["key"], "kernel": k["kernel"], "grid": list(k["grid"]), "ms": k["ms"], "floor_ms": k["row_floor_ms"], "cp_ms": k["cp_ms"], "binding": k.get("binding")} for k in g["kernels"]]}  # expected()'s scope
          for g in sorted(cls.values(), key=lambda g: -g["now_ms"])]


def summary_groups(engine:str | list[str], name:str | None) -> list[dict[str, Any]]:
  """The engine's named display merge (data/kernel_registry.json summary_groups), checked: each class known and in one group."""
  if not name: return []
  t = table()
  gs = next((e["summary_groups"][name] for k in tb.engine_keys(engine) if name in ((e := t["engines"].get(k) or {}).get("summary_groups") or {})), None)
  if gs is None:
    raise ValueError(f"no summary_groups row {name} for {engine} (data/kernel_registry.json)")
  cs = [c for g in gs for c in g["classes"]]
  if bad := [c for c in cs if cs.count(c) > 1 or c not in [*t["classes"], "exposed_copies", "host"]]:
    raise ValueError(f"summary_groups {name}: class {bad[0]} is unknown or in two groups")
  return gs


def injection(turns:list[dict[str, Any]], runs:list[list[dict[str, Any]]], row_d:dict[str, Any] | None) -> dict[str, Any]:
  """The traced run's turns outside every capture window against the same turns untraced, ms a step: the trace's cost where
  nothing was captured (the injection, attached the whole run), so a window's overhead is not capture cost alone."""
  out = [t for t in turns if not t.get("window")]
  ids = {t["i"] for t in out}
  per = lambda ts: sum(t["decode_ms"] for t in ts) / max(1, sum(tb.decode_steps(t["tokens"], t["accepted"], row_d) for t in ts))  # noqa: E731
  us = [per([t for t in r if t["i"] in ids]) for r in runs if any(t["i"] in ids for t in r)]
  if not out or not us:
    return unknown("traced turns outside the capture windows and the same turns untraced (--untraced)")
  return derived(per(out) - statistics.median(us), "the traced run's outside-window turns' ms a step - the same turns untraced (median of runs)",
                 {"traced_ms": per(out), "untraced_ms": statistics.median(us), "turns": len(out), "runs": len(us)})


def server_check(x:dict[str, Any], turns:list[dict[str, Any]], row_d:dict[str, Any] | None, k:int, se:float | None) -> dict[str, Any]:
  """The independent check of the step cut: the window's traced turns' server-reported decode ms / their decode steps
  (time_budget.decode_steps; a request that stops inside a step reads up to k steps low, so the server's ms a step lies in
  [D / (S + k x turns), D / S]) against the ledger's mean step wall, within z SE of the step. None without server times."""
  tw = [t for t in turns if t["i"] in set(x["turns"]) and t.get("window") == x["window"]]
  d, st = sum(t["decode_ms"] for t in tw), sum(tb.decode_steps(t["tokens"], t["accepted"], row_d) for t in tw)
  if not d or st < 1:
    return {"value": None, "label": "unknown", "test": "the window's traced turns with the server's decode times (llama-server timings)"}
  lo, hi, step = d / (st + k * len(tw)), d / st, x["step_ms"]["value"]
  b = None if se is None else Z * se
  ok = b is not None and lo - b <= step <= hi + b
  return measured(d / st, f"the server's decode ms / decode steps over turns {[t['i'] for t in tw]}") | {"range_ms": [lo, hi], "ledger_ms": step, "bound_ms": b, "ok": ok, "turns": len(tw), "steps": st}


def reconcile(x:dict[str, Any], aud:dict[str, Any], untraced_runs:list[list[dict[str, Any]]], turns:list[dict[str, Any]], row_d:dict[str, Any] | None,
              groups:list[dict[str, Any]] | None = None, tok_step:float | None = None, k:int = 0, split_test:str | None = None) -> dict[str, Any]:
  """One window's budget, every row: every (phase, class) kernel row, the exposed copies and host idle by the pass before
  each gap (time_budget.transitions; gaps with no pass on one side: outside passes). The rows sum to the step by a roll-up
  identity (kernel rows = the measured kernel union; copies + host = the ledger's idle), gated at float tolerance: a
  dropped or invented row breaks it. The independent check is server_check (the step cut against the server's own times).
  Floors per row: max of its unrefuted limits; saving min(now - floor, cp), an estimate (untested); the host's is an upper
  bound (traced idle; the trace's overhead split unknown). Untraced: information only (overhead, injection)."""
  st, n = x["step_ms"], x["step_ms"].get("n") or x["decode_steps"]["value"]
  step, sd = st["value"], st.get("step_sd")
  se = sd / math.sqrt(n) if sd is not None and n > 1 else None
  ac = aud["classes"]
  ec = ac["exposed_copies"]
  rows = [{**r, "label": "E"} for r in x["class_rows"]] + [{"phase": "-", "class": "exposed_copies", "now_ms": ec["now_ms"], "floor_ms": ec["floor_ms"], "floor_low_ms": ec["floor_low_ms"],
                                                            "bytes_only_ms": ec["bytes_only_ms"], "binding": ec.get("binding") or "unknown", "cp_ms": None, "label": "U", "covers": False}]
  h, side, trips = ac["host"], collections.Counter(), collections.Counter()
  for r in (x["host"].get("round_trips") or {}).get("rows") or []:
    a = r["transition"].removeprefix("inside ").split(" -> ")[0]
    side[a] += r["ms"]
    trips[a] += 0.0 if r["transition"].startswith("inside ") else r["gaps"]
  win = h["traced_ms"]  # the windows' idle a counted step: its round trips' shares split the ledger steps' host idle
  side["outside passes"] = win - sum(side.values())
  one, tot, host = h["one_round_trip_ms"], sum(trips.values()), x["host_idle_ms"]["value"]
  for a, ms in side.items():
    z = one * trips[a] if tot else one * (a == "outside passes")
    rows.append({"phase": a, "class": "host", "now_ms": host * ms / win if win else host * (a == "outside passes"), "floor_ms": z, "floor_low_ms": z / tot if tot else z,
                 "bytes_only_ms": z / tot if tot else z, "binding": "host", "cp_ms": None, "label": "<=", "upper": True})
  for r in rows:
    r["saving_ms"] = None if r.get("covers") is False else max(0.0, r["now_ms"] - r["floor_ms"] if r["cp_ms"] is None else min(r["now_ms"] - r["floor_ms"], r["cp_ms"]))
  total = sum(r["now_ms"] for r in rows)
  un, runs = x["untraced_step_ms"]["value"], x.get("untraced_runs_ms") or []
  unt = None
  if un is not None:
    sp = statistics.stdev(runs) if len(runs) > 1 else None
    err = math.sqrt(se ** 2 + sp ** 2 / len(runs)) if sp is not None and se is not None else None  # the median of m runs: sd / sqrt(m)
    unt = {"untraced_ms": un, "runs": len(runs), "trace_overhead_ms": step - un, "error_ms": err, "injection_ms": injection(turns, untraced_runs, row_d),
           "split": unknown(f"where the overhead lands, kernel rows or host: {split_test or 'a graph-level trace of the window'}")}
  bind = collections.Counter()
  for r in rows:
    bind[r["binding"] or "unknown"] += r["floor_ms"]
  now = un if un is not None else step
  tps = lambda ms: tok_step / ms * 1e3 if tok_step and ms else None  # noqa: E731
  whole = {"bytes_only_ms": sum(r["bytes_only_ms"] for r in rows), "floor_low_ms": sum(r["floor_low_ms"] for r in rows), "floor_ms": sum(r["floor_ms"] for r in rows),
           "binding_ms": dict(bind.most_common()), "now_ms": now, "tok_per_step": tok_step, "tok_s_now": tps(now)}
  whole |= {"tok_s_floor_low": tps(whole["floor_low_ms"]), "tok_s_floor": tps(whole["floor_ms"]), "tok_s_bytes_only": tps(whole["bytes_only_ms"])}
  rc = {"rows": rows, "sum_ms": total, "step_ms": step, "step_se_ms": se, "steps": n, "residual_ms": step - total, "untraced": unt, "whole": whole,
        "independent": server_check(x, turns, row_d, k, se)}
  rc["summary"] = summarize(rows, groups)
  return rc


def summarize(rows:list[dict[str, Any]], groups:list[dict[str, Any]] | None) -> list[dict[str, Any]]:
  """Display rows: one a class, its phases summed (each phase's ms kept); a summary group merges its classes. Each
  reconciliation row lands in exactly one (reconcile_checks). A saving is an estimate (E, untested); a host saving an upper
  bound (<=); none when a row's floor does not cover its now (U). expected: search/expected's range for the row's class (U
  for a merged or host row)."""
  of, out = {c: g["name"] for g in groups or [] for c in g["classes"]}, {}
  for r in rows:
    s = out.setdefault(of.get(r["class"], r["class"]), {"name": of.get(r["class"], r["class"]), "keys": [], "phases": collections.Counter(), "now_ms": 0.0, "floor_ms": 0.0,
                                                        "saving_ms": 0.0, "cp_ms": 0.0, "cp_known": True, "binding": collections.Counter(), "labels": set()})
    s["keys"].append([r["phase"], r["class"]])
    s["phases"][r["phase"]] += r["now_ms"]
    s["binding"][r["binding"] or "unknown"] += r["floor_ms"]
    s["cp_known"] &= r["cp_ms"] is not None
    s["labels"].add(r["label"])
    for q in ("now_ms", "floor_ms", "launch_part_ms"):
      s[q] = s.get(q, 0.0) + (r.get(q) or 0.0)
    s["saving_ms"] = None if s["saving_ms"] is None or r["saving_ms"] is None else s["saving_ms"] + r["saving_ms"]
    s["cp_ms"] += r["cp_ms"] or 0.0
  for s in out.values():
    s["binding"], s["phases"] = s["binding"].most_common(1)[0][0], dict(s["phases"])
    s["label"] = "U" if s["saving_ms"] is None else "<=" if "<=" in s["labels"] else "E"
    s["labels"] = sorted(s["labels"])
    one = {k[1] for k in s["keys"]}
    c = next(iter(one))
    s["expected"] = ex.for_rows(c, [r for r in rows if r["class"] == c]) if len(one) == 1 and "<=" not in s["labels"] \
      else [{"label": "U", "why": "an upper bound (host)" if "<=" in s["labels"] else "a merged row holds several classes"}]
  return sorted(out.values(), key=lambda s: -s["now_ms"])


def reconcile_checks(w:str, rc:dict[str, Any], require_independent:bool = False) -> list[dict[str, Any]]:
  """The gates on a window's reconciliation: rows = step (the roll-up identity, at float tolerance); the summary holds every
  row once; the step cut against the server's own decode times (independent, z SE; gated when there are server times,
  or always under require_independent); limits the measured time refutes, named (not a gate)."""
  res = rc["residual_ms"]
  have, keys = sorted((r["phase"], r["class"]) for r in rc["rows"]), sorted(tuple(k) for s in rc["summary"] for k in s["keys"])
  gone, twice = sorted(set(have) - set(keys)), sorted({k for k in keys if keys.count(k) > 1})
  ssum = sum(s["now_ms"] for s in rc["summary"])
  ind = rc["independent"]
  out = [{"check": f"window {w}: reconciliation: rows = step (identity)", "gate": True, "ok": math.isclose(rc["sum_ms"], rc["step_ms"]),
          "why": f"{len(rc['rows'])} rows {rc['sum_ms']:.6f} against the step {rc['step_ms']:.6f} ms: {res:+.2e} (a roll-up identity: kernel rows = the kernel union, "
                 "copies + host = the ledger's idle; held at float tolerance, so a dropped or invented row fails)"},
         {"check": f"window {w}: the summary holds every row once", "gate": True, "ok": not gone and not twice and keys == have and math.isclose(ssum, rc["sum_ms"]),
          "why": f"{len(rc['summary'])} summary rows of {len(have)}, {ssum:.3f} ms" + (f"; missing {gone}" if gone else "") + (f"; twice {twice}" if twice else "")},
         {"check": f"window {w}: step cut against the server's decode times (independent)", "gate": ind["value"] is not None or require_independent,
          "ok": bool(ind.get("ok")),
          "why": "no independent check: " + ind["test"] if ind["value"] is None else
                 f"ledger {ind['ledger_ms']:.3f} ms a step against the server's {ind['value']:.3f} ({ind['range_ms'][0]:.3f}-{ind['range_ms'][1]:.3f} with up to k steps a "
                 f"request uncounted; {ind['turns']} turns, {ind['steps']} steps), bound {Z:g} SE " + ("unknown" if ind["bound_ms"] is None else f"{ind['bound_ms']:.3f}")}]
  ref = [f"{r['phase'][0]} {r['class']} {k} {v:.3f}" for r in rc["rows"] for k, v in r.get("refuted") or []]
  out.append({"check": f"window {w}: limits the measured time refutes (dropped from the floor)", "gate": False, "ok": not ref,
              "why": "; ".join(ref) if ref else "every limit at or under its row's time (z SE)"})
  return out


def gate_ok(checks:list[dict[str, Any]]) -> bool:
  return all(c["ok"] for c in checks if c.get("gate", c["check"].split(": ", 1)[-1] in GATES))


def slopes(ws:list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
  """Per class, the deepest window less the shallowest: grows, flat, or unknown (no spread)."""
  a, b = ws[0], ws[-1]
  out = {}
  for cls in set(a["classes"]) & set(b["classes"]) if len(ws) > 1 and b["depth"] > a["depth"] else ():
    x, y = a["classes"][cls], b["classes"][cls]
    delta = y["now_ms"] - x["now_ms"]
    se = math.hypot(x["se_ms"], y["se_ms"]) if x["se_ms"] is not None and y["se_ms"] is not None else None
    out[cls] = {"delta_ms": delta, "per_100k_ms": delta / (b["depth"] - a["depth"]) * 1e5, "se_ms": se,
                "trend": "unknown" if se is None else "grows" if delta > Z * se else "shrinks" if delta < -Z * se else "flat"}
  return out


def layer(k:dict[str, Any]) -> str:
  """An attention launch's layer type as the rows print it (kernel_ledger.layers_of): its own row and slope per type."""
  return f" [{k['layer']}]" if k.get("layer") else ""


def kernel_slopes(cells:dict[str, dict[str, Any]], ends:list[str], s:dict[str, Any] | None) -> list[dict[str, Any]]:
  """Per kernel name and layer type of a class (a grid moves with depth, so keys do not line up across windows): ms a step per window and
  deepest less shallowest, for the kernels whose change is above the class slope's own bound (Z x its se), largest first."""
  ms = {n: {w: sum(k["ms"] for k in c.get("kernels") or [] if k["kernel"] + layer(k) == n) for w, c in cells.items()} for n in sorted({k["kernel"] + layer(k) for c in cells.values() for k in c.get("kernels") or []})}
  rows = [{"kernel": n, "ms": m, "delta_ms": m.get(ends[1], 0.0) - m.get(ends[0], 0.0)} for n, m in ms.items()]
  return sorted((r for r in rows if s and s["se_ms"] is not None and abs(r["delta_ms"]) > Z * s["se_ms"]), key=lambda r: -abs(r["delta_ms"]))


def run_spread(info:dict[str, Any]) -> float | None:
  """The untraced runs' step spread as a share (pooled over windows with two runs or more), None without."""
  vs = [statistics.variance(p) / statistics.fmean(p) ** 2 for p in (w.get("untraced_runs_ms") or [] for w in info.values()) if len(p) > 1]
  return math.sqrt(statistics.fmean(vs)) if vs else None


def proof(ws:list[dict[str, Any]], slope:dict[str, dict[str, Any]], spread:float | None, previous:dict[str, Any] | None) -> dict[str, Any]:
  """The stock proof (see the module): ok, and per flat class its difference and tolerance; ok None when it cannot be judged."""
  if previous is None:
    return {"ok": None, "why": "no previous audit named (--previous), or its record has no audit part: the depth-flat classes have nothing to match"}
  if not slope:
    return {"ok": None, "why": "one depth: no slope tells which classes are flat (trace two depths)"}
  flat = [c for c, s in slope.items() if s["trend"] == "flat"]
  sp = [s for s in (spread, previous.get("run_spread")) if s is not None]
  if not sp:
    return {"ok": None, "why": "no run-to-run spread in either audit (--untraced with two runs or more): the tolerance cannot be derived"}
  rows = []
  for x in ws:
    pw = min(previous["windows"], key=lambda p: abs(p["depth"] - x["depth"]))
    for c in flat:
      a, b = x["classes"].get(c), pw["classes"].get(c)
      if not a or not b or a["se_ms"] is None or b["se_ms"] is None:
        continue
      tol = Z * math.sqrt(a["se_ms"] ** 2 + b["se_ms"] ** 2 + sum(s ** 2 for s in (sp * 2)[:2]) * ((a["now_ms"] + b["now_ms"]) / 2) ** 2)
      rows.append({"class": c, "window": x["window"], "previous_window": pw["window"], "now_ms": a["now_ms"], "previous_ms": b["now_ms"],
                   "delta_ms": a["now_ms"] - b["now_ms"], "tolerance_ms": tol, "ok": abs(a["now_ms"] - b["now_ms"]) <= tol})
  bad = [r for r in rows if not r["ok"]]
  why = "; ".join(f"{r['class']} {r['window']} {r['now_ms']:.3f} vs {r['previous_ms']:.3f} ({r['previous_window']}), {r['delta_ms']:+.3f} beyond {r['tolerance_ms']:.3f}" for r in bad)
  return {"ok": bool(rows) and not bad, "previous": previous.get("name"), "rows": rows, "run_spread": sp,
          "why": why or (f"{len(rows)} flat class cells within tolerance" if rows else "no flat class in both audits")}


def session_expected(cls:str, cells:dict[str, Any], rcs:dict[str, dict[str, Any]], band:dict[str, float]) -> list[dict[str, Any]]:
  """search/expected per window (ms a step, the reconciliation's class rows: the binding's scope), summed x each window's
  steps into session s; U when any window is U (a floor that does not cover its now among them)."""
  per = {w: ex.for_rows(cls, [r for r in (rcs.get(w) or {}).get("rows") or [] if r["class"] == cls]) if c["label"] != "unknown" and rcs.get(w) else
         [{"label": "U", "why": "the floor does not cover the row" if c["label"] == "unknown" else "no reconciliation"}] for w, c in cells.items()}
  if us := [e for es in per.values() for e in es if e["label"] == "U"]:
    return us[:1]
  return [{**e, **{q: sum(per[w][i][q] * band[w] for w in per) / 1e3 for q in ("lo", "hi", "gap")}} for i, e in enumerate(next(iter(per.values())))]


def audit(ws:list[dict[str, Any]], session:dict[str, Any], info:dict[str, Any], previous:dict[str, Any] | None, first:bool,
          rcs:dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
  """The audit part of the record: windows (classes, copies, host, flags), slopes, the stock proof and the queue ranked by
  the expected saving (search/expected; session s: each window's now, floor and cp, the reconciliation's, x its steps)."""
  band = {w: b["decode_steps"]["value"] for w, b in session["bands"].items()}
  slope, spread = slopes(ws), run_spread(info)
  pr = proof(ws, slope, spread, (previous or {}).get("audit") and {**previous["audit"], "name": previous.get("name")})
  queue = []
  for cls in sorted({c for w in ws for c in w["classes"]}):
    cells = {w["window"]: w["classes"][cls] for w in ws if cls in w["classes"]}
    gap_s = sum(c["gap_ms"] * band[w] for w, c in cells.items()) / 1e3
    exp = session_expected(cls, cells, rcs or {}, band)
    miss, dis = collections.Counter(), collections.Counter()
    for c in cells.values():
      miss.update(c.pop("missing", None) or {})
      dis.update(c.pop("disagree", None) or {})
    queue.append({"target": cls, "gap_s": gap_s, "expected": exp, "score_s": max((e["hi"] for e in exp if e["label"] == "E"), default=None),
                  "can_express": {"missing": [m for m, _ in miss.most_common(2)], "disagree": [d for d, _ in dis.most_common(1)]},
                  "slope": slope.get(cls), "slope_kernels": kernel_slopes(cells, [ws[0]["window"], ws[-1]["window"]], slope.get(cls)), "flags": [f for w in ws for f in w["flags"] if f["class"] == cls][:5],
                  "windows": {w: {"now_ms": c["now_ms"], "floor_ms": c["floor_ms"], "gap_ms": c["gap_ms"],
                                  "label": "E" if c.get("now_label") == "estimate" and c["label"] == "derived" else LETTER[c["label"]]} for w, c in cells.items()},
                  "labels": {"gap_s": "derived: sum over windows of (now - floor) x the band's steps", "expected": "estimate (E) or unknown (U): search/expected",
                             "score_s": "estimate: the upper end of the expected range, session s (the sort key; U last)"}})
  queue.sort(key=lambda q: (q["score_s"] is None, -(q["score_s"] or 0.0), -q["gap_s"]))
  ranked = pr["ok"] is True or (previous is None and first)
  for i, q in enumerate([q for q in queue if ranked and (q["score_s"] or 0) > 0], 1):
    q["rank"] = i
  for w in ws:
    for c in w["classes"].values():
      c.pop("kernels", None)
  return {"windows": ws, "slopes": slope, "run_spread": spread, "stock_proof": pr, "ranked": bool(ranked),
          "refused_ranking": None if ranked else f"not ranked: stock proof {'failed' if pr['ok'] is False else 'not judged'}: {pr['why']}" + ("" if previous else " (or --first)"),
          "queue": queue}


def kernel_lines(rec:dict[str, Any], wd:dict[str, Any], full:bool) -> list[str]:
  """Per window: the unseen kernels (always, first), the unattributed kernels by key, and with full every per-kernel row."""
  t, out = table(), [wd["origins"].format(source=rec["origin_source"])] if rec.get("origin_source") else []
  f3 = lambda v: "U" if v is None else f"{v:.3f}"  # noqa: E731
  row = lambda k: (f"  {k['ms_step']:.3f} {k['launches_step']:.2f} {f3(k['us_launch'])} {'U' if k['bytes_launch'] is None else ('~' if k['row_shared'] else '') + format(k['bytes_launch'], '.0f')} "  # noqa: E731
                   f"{k['origin']['origin']}{':' + str(k['origin'].get('module') or k['origin'].get('library') or k['origin'].get('entry')) if k['origin']['origin'] not in ('stock', kk.UNKNOWN) else ''} "
                   f"{','.join(k['families']) or 'U'} {k['class'].split(':')[0] if k['class'].startswith(t['unseen']['prefix']) else k['class']} {k['phase']} {k['key']}{layer(k)}")
  for x in rec["windows"]:
    ks = x.get("kernels") or []
    if un := [k for k in ks if k["class"].startswith(t["unseen"]["prefix"])]:
      out += [wd["unseen"].format(w=x["window"], n=len(un), ms=sum(k["ms_step"] for k in un))] + [row(k) for k in un]
    if ua := [k for k in ks if unattributed(t, k["class"])]:
      out += [wd["unattributed_kernels"].format(w=x["window"], ms=sum(k["ms_step"] for k in ua))] + [row(k) for k in ua]
    if rd := [k for k in ks if k.get("reads")]:   # non-matmul kernels joined to the header's tensors (kernel_ledger tensor_read rows)
      out += [wd["tensor_reads"].format(w=x["window"])] + [f"  {k['phase']} {k['key']} {k['launches_step']:.2f}: " + " + ".join(f"{c} {n}" for c, n in k["reads"])
                                                         + (wd["by_count"].format(cells=", ".join(k["by_count"])) if k.get("by_count") else "") for k in rd]
    if full and ks:
      tot = sum(k["ms_step"] for k in ks) or 1.0
      share = collections.Counter()
      for k in ks:
        share[k["origin"]["origin"]] += k["ms_step"] / tot
      out += [wd["kernels_cols"].format(w=x["window"], n=len(ks), origins=", ".join(f"{o} {v:.1%}" for o, v in share.most_common()))] + [row(k) for k in ks]
  return out


def kernel_list_lines(w:str, got:dict[str, Any]) -> list[str]:
  """kernel_list's rows, one a part and name: launches a turn, busy ms a turn, family, class, name."""
  out = [f"kernels, window {w} ({got['turns']} turns; a turn: {got['tokens']:.1f} decode tokens, {got['accepted']:.1f} drafts accepted): part, launches a turn, "
         "busy ms a turn (not exclusive), family, class by the engine's rows as they stand, name|g<grid x y z>"]
  tot = collections.Counter()
  for r in got["rows"]:
    tot[r["part"]] += r["ms_turn"]
  out.append("  busy ms a turn by part (not exclusive): " + ", ".join(f"{p} {v:.3f}" for p, v in sorted(tot.items())) + "; after the name: executing ms a turn (its wait on its own stream taken off)")
  return out + [f"  {r['part']} {r['launches_turn']:.2f} {r['ms_turn']:.3f} {r['family']} {r['class']} {r['name']}|g{'x'.join(map(str, r['grid'])) if r.get('grid') else 'U'}"
                f" {r['exec_ms_turn']:.3f}" for r in got["rows"]]


def busy_lines(rec:dict[str, Any]) -> list[str]:
  """For an engine whose kernels overlap (its kernel_classes `busy` row): per window and class, exclusive ms a step (the
  class table's: an overlapped instant goes to the launch that started first) beside busy (the class's own launches'
  summed duration); busy - exclusive is the time it ran under another launch."""
  if not rec.get("busy_note"): return []
  out = [f"exclusive / busy ms a step by class (the class table uses exclusive): {rec['busy_note']}"]
  for x in rec["windows"]:
    acc: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    for k in x.get("kernels") or []:
      acc[k["class"]][0] += k["ms_step"]
      acc[k["class"]][1] += k["busy_ms"] or 0.0
    out.append(f"  {x['window']}: " + "; ".join(f"{c} {e:.3f}/{b:.3f}" for c, (e, b) in sorted(acc.items(), key=lambda q: -q[1][1])))
  return out


def lines(rec:dict[str, Any], top:int = 14, kernels:bool = False) -> list[str]:
  """The tables: the unseen and unattributed kernels by key (every per-kernel row with kernels), the reconciled budget
  (every row), decode classes (per window ms: now / floor / reference; session s of gap; express), prefill, the audit, the
  kernel keys since a previous map, checks. top limits the shape flags only, never a class."""
  from boltbeam.report import plain
  wd = plain.words()["session_map"]
  if rec.get("refused"):
    return [wd["refused"].format(why=rec["refused"])] + [y for x in rec.get("prefill_only") or [] for y in view_lines(x)] + prefill_turn_lines(rec.get("prefill_by_turn"))
  v = lambda f: "U" if f is None or f.get("value") is None else f"{f['value']:.2f}"  # noqa: E731
  ws = [x["window"] for x in rec["windows"]]
  out = [wd["head"].format(engine=rec["engine"], target=rec["target"], steps=rec["session"]["decode_steps"]["value"], turns=rec["session"]["turns"]["value"],
                           windows=", ".join(f"{x['window']} {x['depth'] / 1e3:.0f}k" for x in rec["windows"]))]
  out += ["decode identity " + step_identity.line(f"run {i}", x) for i, x in enumerate(rec.get("identity") or [], 1)]
  out.append(rec.get("generator_answers") or gc.header(None))
  out += kernel_lines(rec, wd, kernels)
  for w in rec["windows"]:
    if evidence := w.get("dispatch"):
      out.append(f"  ledger slice {evidence['launches']} witnessed launches. Matrices observed at group inputs {evidence['matrix_counts']}")
      out.append(f"  stream accounting {evidence['concurrency']}")
      for conflict in evidence["limit_conflicts"]:
        out.append("  floor check "+str({k:v for k,v in conflict.items() if k!="facts"}))
  for x in rec["windows"]:
    h = x["host"]
    out.append(wd["window"].format(w=x["window"], step=v(x["step_ms"]), untraced=v(x["untraced_step_ms"]), kernels=v(x["kernels_ms"]), idle=v(h["idle_ms"]),
                                   idle_u=v(h["idle_untraced_ms"]), causes=" ".join(f"{c} {m['value']:.2f}" for c, m in list(h["by_cause_ms"].items())[:6]),
                                   passes=v(x["prefill_passes"]), tokens=v(x["prefill_tokens"])))
    if (rt := h.get("round_trips") or {}).get("refused"):
      out.append(wd["round_trips_refused"].format(w=x["window"], why=rt["refused"]))
    elif rt.get("rows"):
      out.append(wd["round_trips"].format(w=x["window"], blocked=rt["host_blocked_ms"],
                                          rows="; ".join(f"{r['transition']} {r['ms']:.3f} ({r['gaps']:.2f} gaps, blocked {r['blocked_ms']:.3f})" for r in rt["rows"][:8])))
    out += axes_lines(x["window"], x.get("axes") or {}, wd)
    out += view_lines(x)
  out += reconcile_lines(rec, wd)
  if sl := rec.get("slots"):
    out.append(wd["slots"].format(lost=", ".join(f"width {s['width']} ({s['mib']:.1f} MiB)" for s in sl.get("lost") or []) or "none", reused=sl.get("graphs_reused"))
               if "refused" not in sl else wd["axes_refused"].format(w="slots", why=sl["refused"]))
  out.append(wd["decode_cols"].format(windows=" | ".join(ws)))
  for r in rec["decode"]:
    cells = " | ".join(f"{v(c['now_ms'])}/{v(c['floor_ms'])}/{v(c['reference_ms'])} cp {v(c.get('critical_path_ms'))}" for c in (r["windows"].get(w, {}) for w in ws) if c) or "-"
    ex = r["windows"][ws[-1]]["can_express"] if ws[-1] in r["windows"] else next(iter(r["windows"].values()))["can_express"]
    share = " (bytes: " + ", ".join(f"{k} {v:.0%}" for k, v in ex["bytes_share"].items()) + ")" if ex.get("bytes_share") else ""
    out.append(f"  {r['phase'][0]} {wd['classes'].get(r['class'], r['class']):<34} {cells}  gap {'' if r['gap_known'] else '<='}{r['gap_s']:.1f} s  reach {r['reachable_s']:.1f}{'' if r['reachable_known'] else '+U'} s  "
               f"{ex['answer']}{gc.by_words(ex.get('by'))}{share}{(': ' + '; '.join(ex['missing'][:2])) if ex['missing'] else ''}{(' [' + ','.join(ex['generated']) + ']') if ex['generated'] else ''}")
    out += [f"      disagree: {d}" for d in ex.get("disagree") or []]
  out += busy_lines(rec)
  out.append(wd["prefill_cols"].format(windows=" | ".join(ws)))
  for r in rec["prefill"]:
    cells = " | ".join(f"{v(c['now_ms'])}/{v(c['floor_ms'])}/{v(c['reference_ms'])}" for c in (r["windows"].get(w, {}) for w in ws) if c) or "-"
    out.append(f"  {r['phase'][0]} {wd['classes'].get(r['class'], r['class']):<34} {cells}  gap {r['gap_s']:.1f}{'' if r['gap_known'] else '+U'} s  "
               f"reach {r['reachable_s']:.1f}{'' if r['reachable_known'] else '+U'} s")
  out += prefill_turn_lines(rec.get("prefill_by_turn"))
  for g in rec.get("reference_groups") or []:
    cells = " | ".join(f"{v(c['now_ms'])}/{v(c['reference_ms'])}" for c in (g["windows"].get(w, {}) for w in ws) if c) or "-"
    out.append(wd["group"].format(part=g["part"], phase=g["phase"], classes="+".join(g["classes"]), cells=cells, reach=g["reachable_s"]))
  return out + audit_lines(rec.get("audit"), wd, top) + (kk.since_lines(rec["since"]) if "since" in rec else []) + \
    [f"{'ok' if c['ok'] else 'FAIL'} {c['check']}: {c['why']}" for c in rec["checks"]]


def view_lines(x:dict[str, Any]) -> list[str]:
  """One window's backend split, rows a pass by role, prefill split and host idle, the steps after prefill and waves."""
  w, out = x["window"], []
  f = lambda m: "U" if m is None or m.get("value") is None else f"{m['value']:.3f}"  # noqa: E731
  b = x.get("backends") or {}
  if b.get("refused"):
    out.append(f"  {w} backends: refused: {b['refused']} (draft vs target by trace stream)")
  elif b:
    out.append(f"  {w} backends (submit streams; target = most kernel time, draft = the busiest other one computing an output layer): target {b['target']}, draft {b.get('draft')}; busy ms " + ", ".join(f"{q} {v:.1f}" for q, v in list(b["busy_ms"].items())[:4]) +
               f"; launches by {', '.join(f'{k} {v}' for k, v in b['by'].items())}; graph launches whose calls before and after disagree {b['disagree']}")
  ax = x.get("axes") or {}
  for role, m in (ax.get("rows_by_role") or {}).items():
    if m:
      out.append(f"  {w} rows a {role} pass: " + "; ".join(f"T{k} {v['a_step']['value']:.3f}/step ({v['share']['value']:.0%}) {f(v['busy_ms'])} ms" for k, v in m.items()))
  pf = x.get("prefill_view") or {}
  if pf.get("split"):
    tot = collections.Counter()
    for k, v in pf["ms"].items():
      tot[k.split("/")[0]] += v
    out.append(f"  {w} prefill a turn: " + ", ".join(f"{ph} {v:.1f} ms" for ph, v in tot.most_common()) + f" (draft = {pf['split']})")
  if (h := pf.get("host")) and "refused" not in h:
    out.append(f"  {w} prefill host idle {f(h['idle_ms'])} ms a turn (before the first GPU op {f(h['before_first_op_ms'])}): " +
               " ".join(f"{c} {m['value']:.2f}" for c, m in list(h["by_cause_ms"].items())[:6]))
  for r in pf.get("per_turn") or []:
    out.append(f"    turn {r.get('turn')} depth {r.get('depth', 0) / 1e3:.1f}k prompt {r.get('prompt_n')}: window {r['window_ms']:.1f} ms, target {r.get('target', 0.0):.1f}, "
               f"draft {r.get('draft', 0.0):.1f}, copies {r.get('copies', 0.0):.1f}, idle {r['idle_ms']:.1f}")
  if (a := x.get("after_prefill")) and "refused" not in a:
    out.append(f"  {w} first {a['n']} steps after prefill vs the rest (verify to verify): ms a step {f(a['first']['ms_step'])} vs {f(a['rest']['ms_step'])}, "
               f"idle {f(a['first']['idle_ms'])} vs {f(a['rest']['idle_ms'])} ({a['first']['steps']} / {a['rest']['steps']} steps)")
  elif a:
    out.append(f"  {w} steps after prefill: refused: {a['refused']}")
  for part, v in (x.get("waves") or {}).items():
    out += wave_lines(w, part, v)
  return out + ttft_lines(w, x.get("ttft_view"))


def ttft_lines(w:str, tv:dict[str, Any] | None) -> list[str]:
  """The time to first token of a window's traced turns: each turn's phases (they sum to its TTFT), their splits."""
  if not tv: return []
  if tv.get("refused"):
    return [f"  {w} time to first token: refused: {tv['refused']}"]
  sp = lambda d: ", ".join(f"{q} {v:.1f}" for q, v in d.items())  # noqa: E731
  out = [f"  {w} time to first token, mean of {len(tv['turns'])} traced turn(s) ({tv['source']}): TTFT {tv['ttft_ms']:.1f} ms = " +
         " + ".join(f"{p} {v:.1f}" for p, v in tv["ms"].items()) + f"; unattributed {tv['unattributed_ms']:.3f} ms"]
  for r in tv["turns"]:
    out.append(f"    turn {r['turn']}: TTFT {r['ttft_ms']:.1f} ms (client send {r['send_ms'] or 0:.2f} ms before it), unattributed {r['unattributed_ms']:.3f}")
    for ph in r["phases"]:
      out.append(f"      {ph['phase']} {ph['ms']:.1f} ms: {sp(ph['split'])}" + (f"; after the last GPU op {ph['after_last_gpu_op_ms']:.1f}" if "after_last_gpu_op_ms" in ph else ""))
      if "log" in ph:
        out.append("        server log: " + ("; ".join(f"{q['what']} {q['ms']:.1f} ({q['means']})" for q in ph["parts"]) if "parts" in ph else f"refused: {ph['log']['refused']}"))
      for q in ph.get("passes") or []:
        out.append(f"        pass {q['pass']} {q['ms']:.1f} ms: " + sp({k: v for k, v in q.items() if k not in ("pass", "ms")}))
  return out


def prefill_turn_lines(pt:dict[str, Any] | None) -> list[str]:
  """Prefill against depth, every turn (the engine's own timings)."""
  if not pt or not pt["rows"]: return []
  sl = pt["us_token_per_ktok"]
  out = [f"prefill by turn ({pt['source']}): us a prompt token against depth, slope " + ("U" if not sl else f"{sl['value']:.3f} us a token per k tokens of depth")]
  out += ["  " + "; ".join(f"t{r['turn']} {r['depth'] / 1e3:.0f}k {r['prompt_n']:.0f} tok {r['prompt_ms']:.0f} ms" + ("" if r["us_token"] is None else f" {r['us_token']:.0f} us/tok")
                           for r in pt["rows"][i:i + 6]) for i in range(0, len(pt["rows"]), 6)]
  return out


def budget_cell(s:dict[str, Any] | None) -> str:
  """One window's cell of a summary row: now/floor, the binding (a factor's own, measured, else the floor's), cp, the gap
  (untested) and the expected range of the binding's scope (the rest of the class U)."""
  if s is None:
    return "-"
  sv = "U" if s["saving_ms"] is None else f"{'<=' if s['label'] == '<=' else ''}{s['saving_ms']:.3f} {'U' if s['label'] == '<=' else s['label']} untested"
  sv += "".join(" exp U" if e["label"] == "U" else f" exp {e['lo']:.3f}-{e['hi']:.3f} E of {e['gap']:.3f}{' + rest U' if e.get('rest') else ''}" for e in s["expected"])
  bind = next((f"{e['binding']} (measured)" for e in s["expected"] if e["label"] == "E"), f"{s['binding']} (floor's)")   # never the floor's beside another's factor
  lp, rest = f"{(p := s.get('launch_part_ms') or 0.0):.3f}", f"{s['floor_ms'] - p:.3f}"   # the floor's launch-count terms at the cell's printed precision
  bind += "" if not float(lp) else " [floor launch count only, bytes U]" if not float(rest) else f" [floor {lp} launch count + {rest} other]"
  return f"{s['now_ms']:.3f}/{s['floor_ms']:.3f} {bind} cp {'U' if not s['cp_known'] else format(s['cp_ms'], '.3f')} gap {sv}"


def reconcile_lines(rec:dict[str, Any], wd:dict[str, Any]) -> list[str]:
  """The reconciled budget: one line a summary row with each window's now/floor binding cp gap and expected (ms, no tok/s), then per window
  its reconciliation, untraced and floor lines, and the session's floor line."""
  ws = [x for x in rec["windows"] if x.get("reconcile")]
  if not ws: return []
  f3 = lambda v: "U" if v is None else f"{v:.3f}"  # noqa: E731
  ts = lambda v: "U" if v is None else f"{v:.1f}"  # noqa: E731
  names = list(dict.fromkeys(s["name"] for x in ws for s in x["reconcile"]["summary"]))
  grp = {s["name"]: s for s in ws[0]["reconcile"]["summary"]}
  merged = [n for n in names if n in grp and len({k[1] for k in grp[n]["keys"]}) > 1]
  out = [wd["reconcile_cols"].format(windows=" | ".join(x["window"] for x in ws), groups=f" (merged for display: {'; '.join(merged)})" if merged else "")]
  for n in names:
    cells = []
    for x in ws:
      cells.append(budget_cell(next((s for s in x["reconcile"]["summary"] if s["name"] == n), None)))
    ph = (grp.get(n) or {}).get("phases") or {}
    tag = " ".join(f"{p if n != 'host' or ' ' in p else 'after ' + p} {ms:.2f}" if n == "host" else f"{p[0]} {ms:.2f}" for p, ms in ph.items()) if len(ph) > 1 else ""
    out.append(f"  {(wd['reconcile_host'] if n == 'host' else wd['classes'].get(n, n))[:40]:<40} {' | '.join(cells)}" + (f"  [{tag}]" if tag else ""))
  for x in ws:
    rc, w = x["reconcile"], x["window"]
    part = lambda c: sum(r["now_ms"] for r in rc["rows"] if r["class"] == c or (c == "kernels" and r["class"] not in ("host", "exposed_copies")))  # noqa: E731
    ind = rc["independent"]
    out.append(wd["reconcile"].format(w=w, total=rc["sum_ms"], kernels=part("kernels"), copies=part("exposed_copies"), host=part("host"), step=rc["step_ms"],
                                      res=rc["residual_ms"], state="ok" if math.isclose(rc["sum_ms"], rc["step_ms"]) else "FAIL"))
    out.append(wd["independent"].format(w=w, why="no independent check: " + ind["test"]) if ind["value"] is None else
               wd["independent_ok"].format(w=w, ledger=ind["ledger_ms"], server=ind["value"], lo=ind["range_ms"][0], hi=ind["range_ms"][1], turns=ind["turns"],
                                           bound=f3(ind["bound_ms"]), state="ok" if ind["ok"] else "FAIL"))
    if (u := rc["untraced"]):
      inj = u["injection_ms"]
      out.append(wd["untraced"].format(w=w, un=u["untraced_ms"], runs=u["runs"], over=u["trace_overhead_ms"], err=f3(u["error_ms"]),
                                       inj="U" if inj["value"] is None else f"{inj['value']:+.3f} ms ({inj['inputs']['turns']} turns)", test=u["split"]["test"]))
    h = rc["whole"]
    ref = [f"{r['phase'][0]} {r['class']} {q}" for r in rc["rows"] for q, _ in r.get("refuted") or []]
    mix = ", ".join(f"{b} {ms:.2f}" for b, ms in h["binding_ms"].items() if f"{ms:.2f}" != "0.00") + (f"; refuted limits dropped: {', '.join(ref)}" if ref else "")
    out.append(wd["floor"].format(w=w, x=h["bytes_only_ms"], y=h["floor_low_ms"], z=h["floor_ms"], mix=mix, t=rc["step_ms"], u=f3(u["untraced_ms"] if u else None),
                                  o=f3(u["trace_overhead_ms"] if u else None), tn=ts(h["tok_s_now"]), ty=ts(h["tok_s_floor"]), tz=ts(h["tok_s_floor_low"]),
                                  tx=ts(h["tok_s_bytes_only"]), tps=f3(h["tok_per_step"]), given=""))
  if (fl := rec.get("floor")):
    s, tp = fl["session"], [(f"{q:.3f}", q) for q in (fl["tok_per_step"], fl["tok_step_given"]) if q]
    for i, (lab, q) in enumerate(tp or [("U", None)]):
      t = lambda ms: ts(q / ms * 1e3 if q and ms else None)  # noqa: E731
      out.append(wd["floor"].format(w="session" if not i else "session (--tok-step)", x=s["bytes_only_ms"], y=s["floor_low_ms"], z=s["floor_ms"], mix="modeled session mix using all turns and nearest-window times",
                                    t=s["traced_ms"], u=f3(s["now_ms"]) if s["overhead_ms"] is not None else "U", o=f3(s["overhead_ms"]), tn=t(s["now_ms"]),
                                    ty=t(s["floor_ms"]), tz=t(s["floor_low_ms"]), tx=t(s["bytes_only_ms"]), tps=lab, given=""))
    out.append(wd["floor_note"].format(note=fl["note"]))
  return out


def axes_lines(w:str, ax:dict[str, Any], wd:dict[str, Any]) -> list[str]:
  """One window's step axes: widths (share, busy ms a verify, entries fired), the coverage cost, passes and churn a step."""
  if not ax: return []
  if ax.get("refused") or ax.get("widths_refused"):
    return [wd["axes_refused"].format(w=w, why=ax.get("refused") or ax["widths_refused"])]
  ws = ax["widths"]
  out = [wd["axes_widths"].format(w=w, rows="; ".join(f"T{k} {x['share']['value']:.3f} {x['busy_ms']['value']:.3f} ms{'' if x['covered'] else ' (entries off)'}" for k, x in ws.items()),
                                  changes=ax["width_changes"]["value"])]
  if (cc := ax.get("coverage_cost_ms")) and cc["widths"]:
    out.append(wd["axes_cost"].format(w=w, own=cc["own_width"], total=cc["ms_a_step"]["value"],
                                      rows="; ".join(f"T{k} {c['per_verify_ms']:.3f} a verify = {c['ms_a_step']:.3f}" for k, c in cc["widths"].items())))
  p, ch = ax["passes"], ax["churn"]
  out.append(wd["axes_passes"].format(w=w, rows="; ".join(f"{r} {x['a_step']['value']:.3f} x {'U' if x['busy_ms']['value'] is None else format(x['busy_ms']['value'], '.3f')} ms" for r, x in p.items()),
                                      churn="; ".join(f"{k} {x['a_step']['value']:.3f} ({x['traced_ms']['value']:.3f} ms)" for k, x in ch.items()) if "refused" not in ch else ch["refused"]))
  return out


def audit_lines(a:dict[str, Any] | None, wd:dict[str, Any], top:int) -> list[str]:
  """The audit: per target and window now / floor / gap (label), session s of gap, slope, lever x factor = score; the
  flags; the stock proof; the ranking's state."""
  if not a: return []
  ws = [w["window"] for w in a["windows"]]
  out = [wd["audit_cols"].format(windows=" | ".join(ws))]
  for q in a["queue"]:
    cells = " | ".join(f"{c['now_ms']:.2f}/{c['floor_ms']:.3f}/{c['gap_ms']:.2f} {c['label']}" for c in (q["windows"].get(w) for w in ws) if c)
    s = q["slope"]
    slope = f"{s['delta_ms']:+.2f} {s['trend']}" if s else "-"  # one quote level: Python 3.11 (the floor) rejects reused quotes
    out.append(f"  {q.get('rank') or '-':>2} {wd['classes'].get(q['target'], q['target'])[:40]:<40} {cells}  gap {q['gap_s']:.1f} s  "
               f"slope {slope}  {'; '.join(ex.words(e, 's') for e in q['expected'])}")
    out += ["       by depth: {} {} ({:+.2f})".format(k["kernel"], " | ".join(f"{k['ms'][w]:.2f}" if w in k["ms"] else "-" for w in ws), k["delta_ms"]) for k in q.get("slope_kernels", [])[:3]]
    ce = q.get("can_express") or {}
    out += [f"       missing: {'; '.join(ce['missing'])}"] if ce.get("missing") else []
    out += [f"       disagree: {d}" for d in ce.get("disagree") or []]
  out.append(wd["flags"])
  out += [f"  {w['window']} {f['flag']:<13} {f['class']:<14} {f['kernel'][:44]} {f.get('grid') or ''} {f['ms']:.3f} ms: {f['why']}" for w in a["windows"] for f in w["flags"][:top]]  # top: flags only
  pr = a["stock_proof"]
  return out + [wd["proof"].format(state="ok" if pr["ok"] else "FAIL" if pr["ok"] is False else "not judged", why=pr["why"]), a["refused_ranking"] or wd["ranked"]]


def window_mix(session_map:dict[str, Any], src:str) -> list[dict[str, Any]]:
  """The map's decode window mix for the layout table: per window its steps, verify rows a step by width, passes a step;
  a field the window lacks is refused by name."""
  out = []
  for w in session_map.get("windows") or []:
    ax, where = w.get("axes") or {}, f"{src}: window {w.get('window')}"
    if miss := [k for k in ("steps", "source", "widths", "passes") if not ax.get(k)]:
      raise ValueError(f"{where} has no axes.{', axes.'.join(miss)}: a traced session-map record states them")
    def val(x:dict[str, Any] | None, name:str) -> Any:
      if (x or {}).get("value") is None:
        raise ValueError(f"{where}: {name} has no value")
      return x["value"]
    out.append({"window": w.get("window"), "depth": w.get("depth"), "turns": w.get("turns"), "steps": ax["steps"], "label": "measured", "source": ax["source"],
                "verify": {str(k): {"per_step": val(v.get("verifies"), f"width {k} verifies"), "share": val(v.get("share"), f"width {k} share")}
                           for k, v in sorted(ax["widths"].items(), key=lambda x: int(x[0]))},
                "passes_per_step": {k: val(v.get("a_step"), f"passes.{k}") for k, v in ax["passes"].items()}})
  if not out:
    raise ValueError(f"{src}: no windows (not a session-map record?)")
  return out


# --- two maps compared (session-map --compare A B) ------------------------------------------------------------------

COMPARE_SCHEMA = "boltbeam.session_map_compare.v1"


def _val(x:Any) -> float | None:
  return x.get("value") if isinstance(x, dict) else x if isinstance(x, (int, float)) else None


def _lab(x:Any, default:str = "measured") -> str:
  return x.get("label", default) if isinstance(x, dict) else default


RANK = ("measured", "derived", "estimate", "unknown")   # weakest last: a row's label is the weaker of its two readings'


def compare_rows(w:dict[str, Any]) -> dict[str, tuple[str, float | None, str]]:
  """One record window's comparable figures, {key: (part, value, label)}: the step; ms a step by pass role (passes a step
  x busy ms a pass); host idle a step and by round trip; the waves' empty last-wave ms (an estimate) and tail shapes; the
  prefill views (ms a turn by phase and class, host idle a turn); the steps after prefill. A record that lacks a part
  has no keys for it."""
  if "cycle" in w:
    c = w["cycle"]
    result = {k: ("cycle", c[k], "derived") for k in ("wall_ms","kernels_ms","idle_ms","exposed_copy_ms","tokens_cycle","launches") if k in c}
    result.update({f"{r['role']} {k}": (k, r[k], "derived") for r in c["roles"] for k in ("ms","exec_ms","wait_ms","launches") if k in r})
    return result
  out: dict[str, tuple[str, float | None, str]] = {"step ms": ("step", _val(w.get("step_ms")), _lab(w.get("step_ms")))}
  for role, x in ((w.get("axes") or {}).get("passes") or {}).items():
    if _val(x.get("a_step")) is not None and _val(x.get("busy_ms")) is not None:
      out[f"{role} passes, ms a step"] = ("role", _val(x["a_step"]) * _val(x["busy_ms"]), "derived")
  h = w.get("host") or {}
  out["host idle, ms a step"] = ("host", _val(h.get("idle_ms")), _lab(h.get("idle_ms")))
  for r in (h.get("round_trips") or {}).get("rows") or []:
    if r.get("transition") is not None:
      out[f"host idle {r['transition']}"] = ("host", r.get("ms"), "measured")
  for part, x in (w.get("waves") or {}).items():
    if isinstance(x, dict) and "refused" not in x:
      out[f"{part} waves, empty last-wave ms"] = ("waves", _val(x.get("idle_ms")), _lab(x.get("idle_ms"), "estimate"))
      out[f"{part} waves, tail shapes"] = ("waves", sum(r.get("flag") == "tail" for r in x.get("rows") or []), "derived")
  pv = w.get("prefill_view") or {}
  for k, v in (pv.get("ms") or {}).items():
    out[f"prefill {k}, ms a turn"] = ("prefill", v, "measured")
  if (ph := pv.get("host")) and "refused" not in ph:
    out["prefill host idle, ms a turn"] = ("prefill", _val(ph.get("idle_ms")), _lab(ph.get("idle_ms")))
  a = w.get("after_prefill") or {}
  for q in ("first", "rest"):
    if isinstance(a.get(q), dict):
      out[f"after prefill: {q} steps, ms a step"] = ("after prefill", _val(a[q].get("ms_step")), _lab(a[q].get("ms_step")))
  tv = w.get("ttft_view") or {}
  if tv.get("turns"):   # ms a turn, the traced turns' mean: the phases (they sum to the TTFT), then their splits
    n = len(tv["turns"])
    out["ttft, ms"] = ("ttft", tv["ttft_ms"], "measured")
    out |= {f"ttft {p}, ms": ("ttft", v, "measured") for p, v in tv["ms"].items()}
    out["ttft unattributed, ms"] = ("ttft", tv["unattributed_ms"], "measured")
    acc: dict[str, float] = collections.Counter()
    for r in tv["turns"]:
      for ph in r["phases"]:
        for q, v in ph["split"].items():
          acc[f"{ph['phase']}: {q}"] += v / n
        for q in ph.get("parts") or []:
          acc[f"{ph['phase']}: log {q['what']}"] += q["ms"] / n
        if "after_last_gpu_op_ms" in ph:
          acc[f"{ph['phase']}: after the last GPU op"] += ph["after_last_gpu_op_ms"] / n
    out |= {f"ttft {k}, ms": ("ttft split", v, "measured") for k, v in acc.items()}
  return out


CYCLE_RECORD = "boltbeam.cycle_record.v1"
STEP_VERDICT = "boltbeam.step_verdict.v1"


def cycle_record(session:str, arm:str | None, phase:str, engine:list[str], lists:list[str], windows:list[dict[str, Any]], binary:str | None = None) -> dict[str, Any]:
  """session-map --list-kernels --out: each traced window's cycle_view, with the arm, the kernel lists and the binary it ran."""
  return {"schema": CYCLE_RECORD, "session": session, "arm": arm, "phase": phase, "engine": engine, "lists": lists, "binary": binary, "windows": windows}


def _paired(a:list[list[float]], b:list[list[float]]) -> dict[str, Any]:
  """The B - A difference of mean unit wall ms and its standard error: paired unit by unit when both ran the same units
  (the same rows in the same order), else the means with the noise of the units about their rows value's mean; None
  with fewer than two units a side."""
  xa, xb = [m for _, m in a], [m for _, m in b]
  if len(xa) < 2 or len(xb) < 2:
    return {"delta_ms": (statistics.fmean(xb) - statistics.fmean(xa)) if xa and xb else None, "se_ms": None, "form": f"unmeasured noise ({len(xa)} and {len(xb)} units)"}
  if [r for r, _ in a] == [r for r, _ in b]:
    d = [y - x for x, y in zip(xa, xb)]
    return {"delta_ms": statistics.fmean(d), "se_ms": statistics.stdev(d) / math.sqrt(len(d)), "form": f"paired over {len(d)} units"}
  # different units (the drafts differed, so the widths did): the delta is the mean unit wall's (the step's cost), its noise
  # the units' scatter about their own rows value's mean in their own arm (a unit's wall rides on its rows: that is no noise)
  sq, k = 0.0, 0
  for arm in (a, b):
    g = collections.defaultdict(list)
    for r, m in arm: g[r].append(m)
    sq += sum((m - statistics.fmean(v)) ** 2 for v in g.values() for m in v); k += len(g)
  dof = len(a) + len(b) - k
  if dof < 1:
    return {"delta_ms": statistics.fmean(xb) - statistics.fmean(xa), "se_ms": None, "form": "unmeasured noise (every unit alone at its rows value)"}
  return {"delta_ms": statistics.fmean(xb) - statistics.fmean(xa), "se_ms": math.sqrt(sq / dof * (1 / len(a) + 1 / len(b))),
          "form": f"{len(a)} and {len(b)} units, noise within rows ({dof} degrees of freedom; the widths differ in order)"}


def step_verdict(a:dict[str, Any], b:dict[str, Any], names:list[str] | None = None, host:tuple[dict[str, Any], dict[str, Any]] | None = None) -> dict[str, Any]:
  """The step-level gate: a kernel list (B) against its base arm (A), two cycle records of the same traced windows. Per
  window it joins the reads a per-kernel check cannot see: wall ms a cycle, launches, GPU busy (the kernels' part) against
  GPU idle by the host call in flight, same-stream waiting and streams executing at once (the step-only part). The verdict
  judges the unit (verify pass; prefill: turn) wall ms, B - A, against policy step_gate_z standard errors of that
  difference (paired by unit when the units match, else within rows): loses (install refused), gains, no change; a window whose tokens a
  cycle differ is not the same work (refused: no step evidence); with no noise read (one unit a side: a prefill's one
  traced turn) a rise in the wall, the GPU busy or the step-only part refuses (one traced prompt's host idle moved 13 s
  between runs of one arm, so its wall alone can hide a kernel loss). host: two context-audit records (the host-function timer, untraced): their step ms and host ms, stated beside
  the verdict, not judged (one run each, no noise)."""
  names = names or ["A", "B"]
  for r, n in zip((a, b), names):
    if r.get("schema") != CYCLE_RECORD: raise ValueError(f"{n}: not a cycle record (session-map --list-kernels --out): {r.get('schema')!r}")
  if a["phase"] != b["phase"]: raise ValueError(f"phases differ: {a['phase']} and {b['phase']}")
  wa, wb = ({w["window"]: w for w in r["windows"]} for r in (a, b))
  if set(wa) != set(wb): raise ValueError(f"windows differ: {sorted(wa)} and {sorted(wb)}")
  if b.get("lists") == a.get("lists") and b.get("binary") == a.get("binary"):
    raise ValueError(f"{names[1]} runs the same kernel lists ({a.get('lists')}) and binary as {names[0]}: no candidate to gate")
  if a.get("engine") != b.get("engine"):
    raise ValueError(f"engines differ: {a.get('engine')} and {b.get('engine')}")
  z, floor_pct, rows = value("step_gate_z"), value("equal_speed_pct"), []
  for w in sorted(wa):
    x, y = wa[w]["cycle"], wb[w]["cycle"]
    if "refused" in x or "refused" in y:
      rows.append({"window": w, "verdict": "unread", "why": x.get("refused") or y.get("refused")}); continue
    d = lambda k: y.get(k, 0.0) - x.get(k, 0.0)   # noqa: E731
    wait = lambda c: sum(r["wait_ms"] for r in c["roles"])   # noqa: E731
    row = {"window": w, "unit": x["units"]["kind"], "cycles": [x["cycles"], y["cycles"]], "tokens_cycle": [x["tokens_cycle"], y["tokens_cycle"]],
           "wall_ms": [x["wall_ms"], y["wall_ms"]], "delta": {"wall_ms": d("wall_ms"), "launches": d("launches"), "busy_ms": d("kernels_ms"),
           "idle_ms": d("idle_ms"), "copies_ms": d("exposed_copy_ms"), "waiting_ms": wait(y) - wait(x), "at_once_ms": y["streams"]["at_once_ms"] - x["streams"]["at_once_ms"],
           "idle_by_cause": {c: y["idle_by_cause"].get(c, 0.0) - x["idle_by_cause"].get(c, 0.0) for c in sorted(set(x["idle_by_cause"]) | set(y["idle_by_cause"]))},
           "roles_busy_ms": {r: next((q["busy_ms"] for q in y["roles"] if q["role"] == r), 0.0) - next((q["busy_ms"] for q in x["roles"] if q["role"] == r), 0.0)
                             for r in sorted({q["role"] for q in x["roles"] + y["roles"]})}}}
    if (ga := x.get("graph_launches")) and (gb := y.get("graph_launches")) and abs(gb["cycle_nodes"] - ga["cycle_nodes"]) > 0.1 * min(ga["cycle_nodes"], gb["cycle_nodes"]):
      row["warning"] = f"graph nodes a cycle {ga['cycle_nodes']:.0f} vs {gb['cycle_nodes']:.0f} (launches {ga['calls']:.2f} vs {gb['calls']:.2f}): traced graph_launch idle carries nsys per-node tracing, judge the host side on the host-function timer"
    row["delta"]["step_only_ms"] = row["delta"]["idle_ms"] + row["delta"]["copies_ms"]   # wall = busy + exposed copies + idle: the part no kernel timer sees
    same = x["cycles"] == y["cycles"] and round(x["tokens_cycle"] * x["cycles"]) == round(y["tokens_cycle"] * y["cycles"])   # whole tokens and cycles: the same text
    t = _paired(x["units"]["rows_ms"], y["units"]["rows_ms"])
    zz = t["delta_ms"] / t["se_ms"] if t["se_ms"] else None
    row["test"] = t | {"z": zz, "z_gate": z}
    if not same:
      row["verdict"], row["why"] = "not_same_work", f"tokens a cycle {x['tokens_cycle']:.4f} vs {y['tokens_cycle']:.4f}, cycles {x['cycles']} vs {y['cycles']}: the text changed, no step evidence"
    elif not t["se_ms"]:   # no noise read (one unit a side, or no spread): nothing to judge a wall delta against, so a loss in either part refuses
      part = [k for k, v in (("wall", t["delta_ms"] or 0), ("GPU busy (the kernels)", row["delta"]["busy_ms"]), ("step only (idle + exposed copies)", row["delta"]["step_only_ms"])) if v > 0]
      row["verdict"] = "loses" if part else "no_loss_shown"
      row["why"] = f"{t['form']}: with no noise read a loss in any part refuses: {', '.join(part)} rose" if part else t["form"]
    else:
      # a loss (or gain) must clear the trace pair's own noise AND the equal-speed band: the SE is within this one trace pair
      # (a run-level offset, a clock step, is not in it), so a tiny significant delta is not a step change
      big = abs(t["delta_ms"]) > floor_pct / 100 * statistics.fmean(m for _, m in x["units"]["rows_ms"])
      row["verdict"] = "loses" if zz > z and big else "gains" if zz < -z and big else "no_change"
      row["why"] = f"{t['delta_ms']:+.4f} ms a {row['unit']} = {zz:+.2f} SE ({t['form']}; within-trace noise only), gate {z} SE and {floor_pct}% of the base unit"
    rows.append(row)
  refused = [r for r in rows if r["verdict"] in ("loses", "not_same_work", "unread")]
  out = {"schema": STEP_VERDICT, "names": names, "phase": a["phase"], "lists": [a.get("lists"), b.get("lists")], "windows": rows,
         "install": "refused" if refused or not rows else "allowed",
         "why": "; ".join(f"window {r['window']}: {r['verdict']} ({r.get('why')})" for r in refused) or "no window loses"}
  if host:
    sa, sb = (h["buckets"]["session"] for h in host)
    out["host_timer"] = {"step_ms": [sa["step_ms"], sb["step_ms"]], "tokens_per_step": [sa["tokens_per_step"], sb["tokens_per_step"]],
                         "delta_step_ms": sb["step_ms"] - sa["step_ms"], "judged": False, "why": "one untraced run a side: no noise read"}
  return out


def step_verdict_lines(got:dict[str, Any]) -> list[str]:
  a, b = got["names"]
  out = [f"step gate ({got['phase']}), {b} against {a}: install {got['install']}: {got['why']}"]
  for r in got["windows"]:
    if "delta" not in r:
      out.append(f"  window {r['window']}: {r['verdict']}: {r['why']}"); continue
    dd = r["delta"]
    per = "a turn" if got["phase"] == "prefill" else "a cycle"
    out.append(f"  window {r['window']}: {r['verdict']}: wall {r['wall_ms'][0]:.3f} -> {r['wall_ms'][1]:.3f} ms {per} ({dd['wall_ms']:+.3f}) at "
               f"{r['tokens_cycle'][0]:.3f} / {r['tokens_cycle'][1]:.3f} tokens {per}; {r['why']}")
    out.append(f"    kernels: busy {dd['busy_ms']:+.3f} ms, launches {dd['launches']:+.1f}; step only: idle {dd['idle_ms']:+.3f} + exposed copies {dd['copies_ms']:+.3f} = "
               f"{dd['step_only_ms']:+.3f} ms; same-stream waiting {dd['waiting_ms']:+.3f}; streams at once {dd['at_once_ms']:+.3f}")
    if r.get("warning"): out.append(f"    warning: {r['warning']}")
    out.append("    idle by call: " + ", ".join(f"{c} {v:+.3f}" for c, v in sorted(dd["idle_by_cause"].items(), key=lambda kv: -abs(kv[1])) if v))
    out.append("    busy by role: " + ", ".join(f"{c} {v:+.3f}" for c, v in sorted(dd["roles_busy_ms"].items(), key=lambda kv: -abs(kv[1])) if v))
  if h := got.get("host_timer"):
    out.append(f"  host timer (untraced, not judged): step {h['step_ms'][0]:.3f} -> {h['step_ms'][1]:.3f} ms ({h['delta_step_ms']:+.3f}), tokens a step "
               f"{h['tokens_per_step'][0]:.3f} / {h['tokens_per_step'][1]:.3f}")
  return out


def compare(a:dict[str, Any], b:dict[str, Any], names:list[str] | None = None) -> dict[str, Any]:
  """B against A (two session-map records): per window both hold (by name; a depth that differs is said), every
  comparable figure (compare_rows) and each decode class row's ms a step (phase/class), with B - A, ranked by |B - A|
  within each part (the parts' units differ: ms a step, ms a turn, counts). Each row keeps the weaker label of its two
  readings; a delta is the two readings' difference, no interval."""
  cycles = a.get("schema") == b.get("schema") == CYCLE_RECORD
  if cycles and (a.get("phase") != b.get("phase") or any("wall_ms" not in w.get("cycle", {}) for r in (a,b) for w in r["windows"])):
    return {"schema": COMPARE_SCHEMA, "refused": "need readable cycles in the same phase"}
  if not cycles and (a.get("schema") != SCHEMA or b.get("schema") != SCHEMA):
    return {"schema": COMPARE_SCHEMA, "refused": f"both files must be session-map records ({SCHEMA})"}
  wa, wb = {w["window"]: w for w in a.get("windows") or []}, {w["window"]: w for w in b.get("windows") or []}
  both = [w for w in wa if w in wb]
  if not both:
    return {"schema": COMPARE_SCHEMA, "refused": f"no window in both: A has {sorted(wa)}, B has {sorted(wb)}"}
  cls = lambda rec, w: {f"{r['phase']}/{r['class']}": (_val(r["windows"][w].get("now_ms")), _lab(r["windows"][w].get("now_ms")))  # noqa: E731
                        for r in rec.get("decode") or [] if w in (r.get("windows") or {})}
  out = []
  for w in both:
    ra, rb = compare_rows(wa[w]), compare_rows(wb[w])
    ca, cb = cls(a, w), cls(b, w)
    ra |= {k: ("class", *v) for k, v in ca.items()}
    rb |= {k: ("class", *v) for k, v in cb.items()}
    rows = []
    for k in dict.fromkeys([*ra, *rb]):
      x, y = ra.get(k) or (None, None, "unknown"), rb.get(k) or (None, None, "unknown")
      rows.append({"part": x[0] or y[0], "what": k, "a": x[1], "b": y[1], "label": max(x[2], y[2], key=RANK.index),
                   "delta": None if x[1] is None or y[1] is None else y[1] - x[1]})
    order = list(dict.fromkeys(r["part"] for r in rows))
    rows.sort(key=lambda r: (order.index(r["part"]), r["delta"] is None, -abs(r["delta"] or 0.0)))
    da, db = wa[w].get("depth"), wb[w].get("depth")
    out.append({"window": w, "depth": [da, db], "depth_differs": da != db, "rows": rows})
    if cycles:
      owners=[c.get("role_basis_ms",{}) for c in (wa[w]["cycle"],wb[w]["cycle"])]
      out[-1]["role_basis_ms"]=owners
      if any(not r or any(t>0 and k!="node" for k,t in r.items()) for r in owners):
        out[-1]["role_warning"]="Family ranking withheld: incomplete operation attribution. Deltas are diagnostic only."
    if cycles and a.get("phase")=="decode": out[-1]["width_contrast"] = _width_contrast(wa[w]["cycle"],wb[w]["cycle"])
  return {"schema": COMPARE_SCHEMA, "a": (names or ["A", "B"])[0], "b": (names or ["A", "B"])[1], "a_name": a.get("name"), "b_name": b.get("name"),
          "only_a": [w for w in wa if w not in wb], "only_b": [w for w in wb if w not in wa], "windows": out,
          "label": "traced B - A per cycle, diagnostic only, work and depth not matched" if cycles else "each row the weaker of its two readings' labels; B - A the two readings' difference, no interval"}


def compare_lines(got:dict[str, Any], top:int = 14) -> list[str]:
  """The comparison: per window, the rows ranked by |B - A| (top of them; the record holds all)."""
  if got.get("refused"):
    return [f"session-map --compare refused: {got['refused']}"]
  f = lambda v: "U" if v is None else f"{v:.3f}"  # noqa: E731
  out = [f"session-map --compare: B {got['b']} against A {got['a']} ({got['label']})" +
         (f"; only in A: {', '.join(got['only_a'])}" if got["only_a"] else "") + (f"; only in B: {', '.join(got['only_b'])}" if got["only_b"] else "")]
  for x in got["windows"]:
    out.append(f"window {x['window']} (depth A {x['depth'][0]}, B {x['depth'][1]}{'; THE DEPTHS DIFFER: other KV reads' if x['depth_differs'] else ''}): "
               "what, A, B, B - A, label; by part, the largest change first in each")
    if x.get("role_warning"): out.append("  "+x["role_warning"])
    if contrast:=x.get("width_contrast",{}).get("ms_per_pass"):
      out.append("  Common widths only, ms/pass B minus A. Role execution overlaps. Fixed mix | mix effect")
      out.extend(f"    {k}: {v['fixed_delta']:+.4f} | {v['mix_delta']:+.4f}" for k,v in contrast.items() if "fixed_delta" in v)
    for part in dict.fromkeys(r["part"] for r in x["rows"]):
      out += [f"  {r['part']:<13} {r['what'][:60]:<60} {f(r['a']):>9} {f(r['b']):>9} {f(r['delta']):>9} {LETTER.get(r['label'], 'U')}"
              for r in [r for r in x["rows"] if r["part"] == part][:top]]
  return out

def isolated_grid(tl, spans, units, steps):
  """Minimum idle SM-time in spans with just one GPU kernel. No credit for overlapped intervals."""
  if not units or not steps or not tl.grids or len(tl.grids)!=len(tl.kernels): raise ValueError("need launch grids, SM and step counts")
  # Resume charging a long kernel after nested launches finish.
  events=[]
  for i,(start,end,_,_) in enumerate(tl.kernels):
    if end<=start or any(x<=0 for x in tl.grids[i]): raise ValueError("invalid launch grid or duration")
    events.extend(((start,1,i),(end,0,i)))
  active=set()
  last=0
  idle=collections.Counter()
  for hi,opening,k in sorted(events):
    lo,last=last,hi
    only=next(iter(active)) if len(active)==1 else None
    (active.add if opening else active.remove)(k)
    if only is None or hi<=lo: continue
    name=tl.kernels[only][2]
    blocks=math.prod(tl.grids[only])
    for a,b in spans:
      dt=min(b,hi)-max(a,lo)
      if dt>0: idle[name]+=dt*max(0,units-blocks)/(units*steps*1e6)
  return idle


def trace_window(record, session, w):
  from boltbeam.workflow.session_ab import attribution_runs
  path,_,arm=session.partition("@")
  path=pathlib.Path(path)
  rec=json.loads(path.read_text())
  run,=attribution_runs(rec,arm)
  if run["binary"]["sha256"]!=record["config"]["binary_sha256"]: raise ValueError("waste trace binary differs")
  turns=replay.llama_turns(replay.arm_turns(run,path.parent,record["engine"]))
  tw=[t for t in turns if t["window"]==w["window"]]
  if [t["i"] for t in tw]!=w["turns"]: raise ValueError("waste trace turns differ")
  cap=path.parent/f"cap-{w['window']}.sqlite"
  tl=tb.timeline_from_nsys(cap)
  wins=tb.turn_windows(tl,tw)
  if not all(wins): raise ValueError("missing waste windows")
  return tl,tw,wins,sha256_file(cap)


def waste_events(record, session, w, units):
  tl,tw,wins,digest=trace_window(record,session,w)
  measured={}
  for phase in ("prefill","decode"):
    spans=[v[phase] for v in wins]
    observed={name for start,end,name,_ in tl.kernels if any(start<b and end>a for a,b in spans)}
    measured[phase]=dict.fromkeys(observed,0.)
    measured[phase].update(isolated_grid(tl,spans,units,w["decode_steps"]["value"]))
  return measured,digest


def family_waste(w, units, index, missing, events=None, *, pooled=False):
  """Exclusive decode ledger and separate prefill service ledger. Grid underfill is opportunity, never savings."""
  groups=collections.defaultdict(list)
  for r in w.get("kernels",[]):
    m=r.get("roofline") or {}
    if m:
      if not index.get(r["symbol"]) or index[r["symbol"]]["sha256"]!=r["origin"]["sha256"]:
        raise ValueError(f'{r["symbol"]}: waste manifest differs from traced kernel')
      groups[("decode","all" if pooled else r["phase"],m["family"])].append(r)
    elif pooled:
      groups[("decode","all","unpriced/"+r["symbol"])].append(r)
  unknown=set()
  for r in w.get("waves",{}).get("prefill",{}).get("rows",[]):
    name=r["name"]
    fam=index.get(name,{}).get("math",{}).get("family")
    if not fam:
      unknown.add(name)
      if not pooled: continue
      fam="unpriced/"+name
    groups[("prefill","prefill",fam)].append(r)
  rows=[]
  ownership=collections.defaultdict(set)
  for key,items in groups.items():
    for i in items: ownership[key[0],i.get("symbol") or i.get("name")].add(key)
  for (phase,role,family),items in sorted(groups.items()):
    decode=phase=="decode"
    scale=1 if decode else len(w["turns"])/w["decode_steps"]["value"]
    def duration(i): return i["ms_step"] if decode else i["ms"]*scale
    now=sum(map(duration,items))
    # At most one occupied SM per block. Other concurrent work can fill these slots.
    grid=None
    if units and all(i.get("grid") and all(x>0 for x in i["grid"]) for i in items):
      grid=sum(duration(i)*max(0,1-math.prod(i["grid"])/units) for i in items)
    priced=family_roofline(items).get(family,{}) if decode else {}
    names={i.get("symbol") or i.get("name") for i in items}
    cost=dict.fromkeys(missing)
    shared=any(len(ownership[phase,n])!=1 for n in names)
    unseen=names-events[phase].keys() if events is not None else set()
    if events is not None and not shared and not unseen:
      cost["W3"]=sum(events[phase][n] for n in names)
    join="session-map: match trace symbols "+str(sorted(unseen)) if unseen else "session-map: distinguish identical launch names by draft and catch-up pass"
    rows.append(dict(phase=phase,role=role,family=family,ms_step=now,
      time_basis="exclusive" if decode else "service amortized over decode steps",
      ms_turn=None if decode else now/scale,resource_binding=priced.get("binding"),
      floor_ms=priced.get("floor_ms"),rank_gap_ms=priced.get("rank_gap_ms"),
      floor_basis=priced.get("floor_basis"),service_floor_ms=priced.get("service_floor_ms"),
      waste_ms=cost,binding="unknown",binding_needs="session-map: comparable exclusive W1-W6 costs including overlap",
      grid_underfill_equivalent_ms=grid,
      missing_tools={k:(join if (shared or unseen) and k=="W3" else why)
                     for k,why in missing.items() if cost[k] is None or k=="W3"},
      W3_basis="lower bound, idle SM-ms divided by SM count, isolated spans only" if cost["W3"] is not None else None,
      launch_service_ms=sum(i["roofline"]["launches_step"]*i["roofline"]["dispatch_us"]/1000 for i in items)
        if decode and all((i.get("roofline") or {}).get("dispatch_us") is not None for i in items) else None))
  return rows,sorted(unknown)


def launch_states(manifest, inventory):
  """Match every ordinal before pooling symbols. Different requests sharing a name remain unresolved."""
  slots={(r["entry"],r["slot"]):r for r in inventory}
  if not slots or len(slots)!=len(inventory): raise ValueError("empty or duplicate launch inventory")
  states=collections.defaultdict(set)
  for e in manifest["entries"]:
    for n,l in enumerate(e.get("launches") or [e]):
      r=slots.pop((e["id"],n),None)
      k,c=l["kernel"],l["launch"]
      if (not r or r["symbol"]!=k["symbol"] or r["sha256"]!=k["sha256"] or
          r["pdl_requested"] is not c.get("pdl",False) or r["defaulted"] is not ("pdl" not in c)):
        raise ValueError(f"{e['id']}/{n}: launch inventory mismatch")
      mode="default" if r["defaulted"] else "requested" if r["pdl_requested"] else "off"
      s=r["sass_pdl"]
      states[k["symbol"]].add(mode+("_wait" if s["wait"] is not None else "")+("_trigger" if s["trigger"] is not None else ""))
  if slots: raise ValueError("extra launch inventory slots")
  return {k:next(iter(v)) if len(v)==1 else "ambiguous" for k,v in states.items()}


def launch_mix(w,states):
  out={}
  for k in w["kernels"]:
    m=k.get("roofline")
    if not m: continue
    state=states[k["symbol"]]
    row=out.setdefault(m["family"],{}).setdefault(state,dict(ms_step=0.,launches_step=0.))
    row["ms_step"]+=k["ms_step"]
    row["launches_step"]+=k["launches_step"]
  return out


def waste(paths,manifest=None,sessions=(),extra=None,inventory=None):
  """Class evidence for one window per profile band. A proxy cannot establish the binding cause."""
  axis_inventory = owner_import("boltbeam.workflow.hand_extract", "axis_inventory")
  SWITCHES = owner_import("boltbeam.search.dispatch", "SWITCHES")
  context = SWITCHES["replay"]["context"]
  cuts = depth_cuts(context)[:-1]
  if extra and len(paths)!=1: raise ValueError("additional depth requires a single series")
  if sessions and (not manifest or len(paths)+bool(extra)!=len(sessions)): raise ValueError("need manifest and one attribution session per map")
  bands, sources, issues, identity = {}, {}, [], None
  index=kk.manifest_index(manifest) if manifest else {}
  if inventory:
    if not manifest: raise ValueError("launch inventory requires manifest")
    raw_inventory=pathlib.Path(inventory).read_bytes()
    states=launch_states(manifest,json.loads(raw_inventory)["seed_launch_contract"])
  missing=dict(W1="trace-diff: per-launch ready and submission timestamps excluding dependency stalls",
    W2="session-map: producer/consumer byte-range intersections with measured transfer cost",
    W3="ncu-audit: active SM cycles joined to concurrent kernels, not grid capacity",
    W4="ncu-audit: reuse-distance tagged L2 misses paired with hot and cold service",
    W5="kernel-diff: dependency-free load stall cycles at each compiled wait",
    W6="kernel-diff: masked work executed and matched skip cost")
  supplemental,scaling=[],None
  for pos,path in enumerate([*paths,extra] if extra else paths):
    raw = pathlib.Path(path).read_bytes()
    rec = json.loads(raw)
    if rec["schema"] != SCHEMA or not rec.get("windows"):
      raise ValueError(f"{path}: expected a session-map with depth windows")
    config = rec.get("config") or {}
    key = {k:rec[k] for k in ("engine","target","k")} | {k:config.get(k) for k in ("binary_sha256","header_sha256","draft")}
    if identity and identity != key:
      raise ValueError(f"{path}: incompatible engine, target, binary, model or draft")
    identity = key
    if extra and pos:
      _,scaling=extend_depth(series,rec)
      if rec.get("refused"): raise ValueError("refused supplemental map")
    elif rec.get("refused") or not gate_ok(rec["checks"]):
      issues.append(f"{path}: map refused or ledger gate failed")
    if extra and not pos: series=rec
    sources[str(path)] = dict(sha256=sha256_hex(raw), config=config, checks=[c for c in rec["checks"] if not c.get("ok")])
    if (rec.get("ok") is not True and not scaling) or not key["binary_sha256"] or not key["header_sha256"]:
      issues.append(f"{path}: failed map or unverified build/model")
    audit = {a["window"]: a for a in (rec.get("audit") or {}).get("windows", [])}
    for w in rec["windows"]:
      name, depth = w["window"], w["depth"]
      if sum(item["window"] == name for item in rec["windows"]) != 1:
        raise ValueError(f"{path}: duplicate window label {name}")
      if not 0 <= depth <= context:
        raise ValueError(f"{path}: invalid depth {depth}")
      lo = cuts[bisect.bisect_right(cuts, depth)-1]
      if lo in bands and not scaling:
        raise ValueError(f"multiple windows for band starting at {lo}")
      turn_depths = [t["depth"] for t in w.get("prefill_view", {}).get("per_turn", [])]
      if any(d < lo or d > context or cuts[bisect.bisect_right(cuts, d)-1] != lo for d in turn_depths):
        raise ValueError(f"{path}@{name}: window crosses depth bands")
      detail = {(d["phase"], d["class"]): d for d in w.get("class_rows", [])}
      flags = audit.get(name, {}).get("flags", [])
      units = audit.get(name, {}).get("compute_units")
      pf = w.get("prefill_view", {})
      rows = []
      for part in ("decode", "prefill"):
        cells = [(r, r["windows"][name]) for r in rec[part] if name in r["windows"]]
        if not any(r["class"] != "copies" for r, _ in cells):
          issues.append(f"{path}@{name}: missing {part}")
        if len({(r["phase"],r["class"]) for r,_ in cells}) != len(cells):
          raise ValueError(f"{path}@{name}: duplicate {part} class and role")
        for r, c in cells:
          role, cls = r["phase"], r["class"]
          measured_ms = _val(c["now_ms"])
          if measured_ms is None or not math.isfinite(measured_ms) or measured_ms < 0:
            issues.append(f"{path}@{name}: invalid {part} {role} {cls} time")
          grid = [f for f in flags if part == "decode" and f["flag"] == "grid" and f["class"] == cls and f["phase"] == role]
          grids = [g for g in pf.get("grids", []) if part == "prefill" and g["phase"] == role and g["class"] == cls]
          floor = _val(c.get("floor_ms"))
          rows.append({"phase":part, "role":role, "class":cls, "unit":"ms/step" if part=="decode" else "ms/turn",
                       "raw":{k:c[k] for k in ("now_ms","floor_ms","critical_path_ms","launches") if k in c},
                       "now_minus_floor_ms":measured_ms-floor if floor is not None and measured_ms is not None else None,
                       "underfilled_launches_turn":sum(g["launches_turn"] for g in grids if g["blocks"] < units)
                         if units and grids and all(g["blocks"] for g in grids) else None,
                       "launch_floor_ms_estimate":detail.get((role,cls), {}).get("launch_part_ms") if part=="decode" else None,
                       "grid_idle_ms_estimate":sum(f["ms"] for f in grid) if grid else None, "grid_flags":grid,
                       "waste_ms":dict.fromkeys(missing), "binding":"unknown"})
      events,cap_sha=waste_events(rec,sessions[pos],w,units) if sessions else (None,None)
      family_rows,unknown=family_waste(w,units,index,missing,events) if manifest else ([],[])
      # A single launch name can serve more than one pass. Pool before joining the event ledger.
      totals=family_waste(w,units,index,missing,events,pooled=True)[0] if manifest else []
      if totals and not math.isclose(sum(r["ms_step"] for r in totals if r["phase"]=="decode"),sum(i["ms_step"] for i in w["kernels"])):
        raise ValueError(f"{name}: family ledger does not reconcile to decode kernels")
      result = dict(start=lo, depth=depth, turn_depths=turn_depths, source=str(path), window=name, rows=rows, launch_cost_us=w.get("launch_cost_us"),
                       family_rows=family_rows,family_totals=totals,trace_sha256=cap_sha,prefill_symbols_without_manifest_family=unknown,
                       step_ms=w.get("step_ms"), decode_steps=w.get("decode_steps"), turns=w.get("turns"), compute_units=units,
                       prefill_split=pf.get("split"), prefill_tokens=w.get("prefill_tokens"), untraced_step_ms=w.get("untraced_step_ms"))
      if inventory:
        result.update(decode_launch_mix=launch_mix(w,states),launch_inventory_sha256=sha256_hex(raw_inventory),
                      effective_runtime_pdl=None)
      if scaling: supplemental.append(result)
      else: bands[lo]=result
  absent = sorted(set(cuts)-bands.keys())
  axes=axis_inventory()
  by_term=collections.defaultdict(list)
  for family,group in axes["types"].items():
    for axis,label in group["labels"].items():
      for term in label["waste"]:
        by_term[term].append(dict(family=family,axis=axis,kind=label["kind"],bit_safe_proven=None))
  return dict(schema="boltbeam.session_waste.v1", provisional=bool(absent or issues or manifest), identity=identity, context=context, missing_tools=missing,
              recoverable_ms_known=False,causal_binding_known=False,supplemental=supplemental,kv_scaling=scaling,
              axis_inventory=axes,axes_by_term=by_term,registry_sha256=owner_rows_sha256(DATA / "kernel_registry.json"),
              guidance="Null terms remain unknown. Floor gaps, launch floors and grid estimates cannot establish savings. "
                       "Underfilled launches have fewer blocks than compute units. Family prefill ms_step amortizes over decode steps. See ms_turn for turn cost.",
              ok=not (absent or issues), sources=sources, missing_bands=absent, issues=issues, bands=[bands[k] for k in sorted(bands)])

def price_coverage(w,rows):
  """Keep every unpriced launch visible. A grid and an estimated byte count do not identify operand traffic."""
  missing=[]
  for r in w["kernels"]:
    if r.get("roofline"): continue
    if r.get("class")=="expert_matmul":
      need="session-map stock route binding: selected experts, matrix identity and reuse per launch"
    elif r.get("shapes") or "matmul" in r.get("class","") or r.get("class","").startswith("dense"):
      need="session-map stock operand binding: weight identity, dimensions, passes and compute path"
    else:
      need="session-map stock operand binding: valid extents, access modes and operation counts"
    missing.append(dict(symbol=r["symbol"],phase=r["phase"],key=r.get("key"),family=r.get("class"),
                        measured_ms=r["ms_step"],service_ms=r["busy_ms"],floor_ms=None,label="unknown",missing=need))
  conflicts=[]
  for r in rows:
    floor=r["roofline"]["floor_ms"]
    if floor>r["ms_step"]+1e-10:
      if floor>r["busy_ms"]+1e-10 or r["exclusive_floor_ms"]>r["ms_step"]+1e-10:
        raise ValueError(f"{r['symbol']}: unresolved physical floor")
      conflicts.append(dict(symbol=r["symbol"],service_ms=r["busy_ms"],exclusive_ms=r["ms_step"],
                            service_floor_ms=floor,attributed_floor_ms=r["exclusive_floor_ms"]))
  total=sum(r["measured_ms"] for r in missing)
  reject_if(abs(total+sum(r["ms_step"] for r in rows)-sum(r["ms_step"] for r in w["kernels"]))>1e-8, "missing time in price coverage")
  return dict(unpriced=missing,unpriced_ms=total,unpriced_symbols=len({r["symbol"] for r in missing}),
              resolved=conflicts,label="derived",assumption="hold observed exclusive share fixed for each service floor")


def ranked_queue(path, forecasts):
  """Rank families by potential within each window. Keep attribution tasks even without proposals."""
  he = owner_import("boltbeam.workflow.hand_extract")
  work = owner_import("boltbeam.search.work_queue")
  raw = pathlib.Path(path).read_bytes()
  digest, doc = sha256_hex(raw), json.loads(raw)
  if doc.get("schema")==COMPARE_SCHEMA:
    result=work.comparison_queue(doc,digest)
    if forecasts:
      rest=list(forecasts[1:])
      control=None
      if rest and json.loads(pathlib.Path(rest[0]).read_bytes()).get("schema")==COMPARE_SCHEMA:
        control=pathlib.Path(rest.pop(0))
      _transfer_sensitivity(result,doc,forecasts[0],rest)
      if control: result["work"]["width_control"]=_width_control(doc,control,result["work"]["scenario"])
    return result
  reject_if(doc.get("ok") is not True or doc.get("refused"), "need a passing map")
  windows = {w["window"]: w.get("throughput_sensitivity",{}).get("families",{}) for w in doc["windows"]}
  reject_if(not windows or len(windows)!=len(doc["windows"]), "empty or duplicate map windows")
  pending, errors, seen = [], collections.defaultdict(list), set()
  tasks, scans, budget, extracts = [], {}, None, {}
  programs = {}
  def positive(x): return type(x) in (int,float) and 0<x<math.inf
  for file in forecasts:
    try:
      row = json.loads(pathlib.Path(file).read_bytes())
      if row.get("schema")==PROGRAM_JOIN:
        work.program_edges(doc, row, programs)
        continue
      if row.get("schema")==he.SCHEMA:
        band = work.connect_extract(doc,row)
        reject_if(band in extracts, "duplicate extraction for window")
        extracts[band] = dict(extract_sha256=sha256_file(file),prefill_by_exposure=work.prefill_exposure(row))
        continue
      if row.get("schema")==work.cs.SCHEMA:
        band = row["map_window"]
        if band is None and len(windows)==1: band = next(iter(windows))
        reject_if(band not in windows or band in scans, "need one coverage-scan per window, specify --window")
        scans[band] = row
        continue
      if "budget_hours" in row:
        reject_if(budget is not None or row["map_sha256"]!=digest or len(windows)!=1, "need one budget on a single-window map")
        budget = row["budget_hours"]
        reject_if(not isinstance(budget,dict) or not budget or any(k not in ("cpu","gpu") or not positive(v) for k,v in budget.items()),"invalid budget")
        continue
      key = row["id"]
      reject_if(not isinstance(key,str) or not key or key in seen, "invalid or duplicate id")
      seen.add(key)
      if "verdict" in row:
        result = json.loads((pathlib.Path(file).parent / row["verdict"]).read_bytes())["depth_precision"]["decode_tok_s"]["delta"]
        reject_if(not all(type(x) in (int,float) and math.isfinite(x) for x in (row["gain_tok_s"],result["lo"],result["mean"],result["hi"])) or
                  not result["lo"] <= result["mean"] <= result["hi"], "invalid paired interval")
        errors[row["family"]].append(dict(id=key, measured_minus_forecast=result["mean"]-row["gain_tok_s"], verdict=row["verdict"],
                                          interval=result, candidate_hash=row.get("candidate_hash"), same_map=row.get("map_sha256")==digest, window=row.get("window"), change=row.get("change")))
        continue
      reject_if(row["map_sha256"]!=digest or not positive(row["hours"]), "stale map or invalid hours")
      events=row.get("events",[])
      reject_if(row.get("resource","gpu") not in ("cpu","gpu") or not isinstance(events,list) or not all(isinstance(e,str) and e for e in events), "invalid resource or events")
      if "task" in row:
        reject_if(not isinstance(row["task"],str) or not row["task"] or "gain_tok_s" in row, "a prerequisite cannot claim a gain")
        tasks.append(row)
        continue
      cap, gain = windows[row["window"]][row["family"]]["delta_tok_s"], row["gain_tok_s"]
      reject_if(not positive(cap) or not positive(gain) or gain>cap, "gain outside ceiling")
      pending.append(dict(row, ceiling_tok_s=cap, gain_per_hour=gain/row["hours"]))
    except (ValueError,KeyError,TypeError,OSError,AttributeError) as e: raise ValueError(f"{file}: {e}") from e
  reject_if(not scans and not any(windows.values()), "need throughput sensitivity or a matching coverage-scan")
  reject_if(extracts.keys()-scans.keys(),"extract requires a matching coverage scan")
  scans = {b:work.exposure(doc,s,digest) for b,s in scans.items()}
  for b,h in extracts.items(): scans[b].update(h)
  actions = work.plan(doc,pending,tasks,budget or {},scans,errors)
  priorities = {}
  for w in doc["windows"]:
    band = w["window"]
    bounds = dict(windows[band])
    if w.get("decode_identity") and w.get("untraced_runs_ms") and (idle := w.get("host_idle_ms")):
      bounds.update(throughput_sensitivity(w, {"idle (all traced, attribution first)": dict(rank_gap_ms=idle["value"])}).get("families",{}))
    priorities[band] = [dict(family=f, **bounds[f], forecasts=[r["id"] for r in pending if (r["window"],r["family"]) == (band,f)])
                        for f in sorted(bounds,key=lambda f: -bounds[f].get("delta_tok_s",math.inf))]
  return dict(map_sha256=digest, program_edges=programs, ceilings=windows, priorities=priorities, errors=dict(errors), coverage=scans, work=actions,
              queue=sorted(pending,key=lambda r:(-r["ceiling_tok_s"],-r["gain_per_hour"],r["id"])))


def observed_operands(window, headers):
  """Storage identity through recorded views. A fused group's operands need not all be read by its helpers."""
  tables = {k:headers[k] for k in ("main","draft") if headers.get(k)}
  reject_if("main" not in tables, "missing recorded model header")
  candidates = collections.defaultdict(list)
  matrices = {}
  for file, table in tables.items():
    names = {}
    kl.cells(table,file,names=names)
    matrices.update({(file,n):c for n,c in names.items()})
    for name, dims, typ in table["tensors"]:
      shape = tuple(dims)+(1,)*(4-len(dims))
      candidates[name,shape,formats.header_type(typ).lower()].append(file)
  problems, seen = collections.defaultdict(set), collections.defaultdict(set)
  for fid, group in window["graph_nodes"].items():
    for op in (group,*group["fused"]):
      for x in op["src"]:
        if not x or not (base := x.get("storage")): continue
        name = base.get("name")
        reject_if(not isinstance(name,str), f"{fid}: missing leaf identity")
        files = candidates.get((name,tuple(base["ne"]),base["type"].lower()),())
        if len(files)!=1:
          problems["ambiguous" if files else "no_exact_header_match"].add(name)
          continue
        seen[files[0],name].add(fid)
  phases = collections.defaultdict(set)
  for row in window["rows"]:
    for node in row["nodes"]: phases[node["facts"]].add(row["part"])
  coverage = collections.defaultdict(collections.Counter)
  for key, cls in matrices.items():
    row = coverage[key[0],cls]
    row["total"] += 1
    row["matched"] += int(key in seen)
    for phase in {p for fid in seen.get(key,()) for p in phases[fid]}: row[phase] += 1
  # Attribute graph context separately from each launch's operand files.
  sources=collections.defaultdict(set)
  for (file,name),ids in seen.items():
    for fid in ids: sources[fid].add(file)
  groups=collections.defaultdict(lambda:collections.defaultdict(int))
  for row in window["rows"]:
    for node in row["nodes"]:
      if "node" not in node: continue
      key=row["part"],row["backend"],node["node"].rsplit(":",1)[0]
      groups[key][tuple(sorted(sources[node["facts"]]))]+=node["exclusive_ns"]
  variants=[dict(part=p,backend=b,variant=v,files=sorted(set().union(*costs)),
                 members=[dict(files=list(files),exclusive_ns=ns) for files,ns in sorted(costs.items())])
            for (p,b,v),costs in sorted(groups.items())]
  return dict(variant_evidence=variants,headers={k:header_id(t) for k,t in tables.items()},
              counts={f:{k:sum(v[k] for (file,_),v in coverage.items() if file==f) for k in ("total","matched","decode","prefill")} for f in tables},
              matrix_classes=[dict(file=f,kind=c,**v) for (f,c),v in sorted(coverage.items())],
              observed=[dict(file=f,name=n,matrix=matrices.get((f,n)),facts=sorted(s)) for (f,n),s in sorted(seen.items())],
              unmatched={k:sorted(v) for k,v in problems.items()},
              unseen_matrices=[dict(file=f,name=n) for f,n in sorted(matrices.keys()-seen.keys())])


def attach_dispatch(cap,tl,recording,main,draft):
  """Use original trace indices even when launches tie or turns are spliced."""
  join_recording, dense_operands, activation_product = owner_import("boltbeam.adapters.graph_facts_llama_cpp", "join_recording", "dense_operands", "activation_product")
  from boltbeam.core.refused import Refused
  try: rec = join_recording(recording,leaf_names=True)
  except Refused as exc: raise ValueError(str(exc)) from exc
  reject_if("bindings" not in rec or "positions" not in cap,"need graph and host witnesses on the original trace")
  idx = cap["positions"]
  got, facts, _ = node_join(tl,{(0,"decode","all"):idx},rec)
  for i in idx:
    if "refused" in got[i]: raise ValueError(f"decode launch {i}: {got[i]['why']}")
  operands = observed_operands(dict(graph_nodes=facts,rows=[dict(part="decode",nodes=got.values())]),dict(main=main,draft=draft))
  links = collections.defaultdict(set)
  direct = {}
  for t in operands["observed"]:
    for fid in t["facts"]: links[fid].add((t["file"],t["name"],t["matrix"]))
  for fid,group in facts.items():
    if match := dense_operands(group,links[fid]): direct[fid] = match
    elif product := activation_product(group): direct[fid] = product
  cap["dispatch"] = dict(source=rec["source"],headers=operands["headers"],direct=direct,operations={k:[n["op"] for n in (v,*v["fused"])] for k,v in facts.items()},counts=operands["counts"],links=links,ids=[got[i]["facts"] for i in idx])


def _steady_wall(matched,groups):
  """Equal arm weight on shared warm width/visit cells. Exposure only."""
  cells=[m for m in matched if m["visit"] in ("repeat","return")]
  if not cells or not all(m[k].get("passes",0)>0 for m in cells for k in ("a","b")):
    return dict(unknown="missing matched warm visits or pass counts")
  counts=[[m[k]["passes"] for m in cells] for k in ("a","b")]
  totals=list(map(sum,counts))
  weights=[(x/totals[0]+y/totals[1])/2 for x,y in zip(*counts)]
  def arm(k):
    roles=collections.Counter()
    for m,w in zip(cells,weights):
      roles.update({r:t*w for r,t in m[k]["roles_ms"].items()})
    return dict(roles_ms=roles,wall_ms=math.fsum(m[k]["wall_ms"]*w for m,w in zip(cells,weights)))
  a,b=arm("a"),arm("b")
  result=_wall_partition(a,b,groups)
  for row in result["rows"]:
    row["cell_delta_ms"]=[math.fsum(m["b"]["roles_ms"].get(r,0)-m["a"]["roles_ms"].get(r,0) for r in row["members"]) for m in cells]
  leaves=[{(role,r["label"]):r for role,rows in m.get("signature_contrast",{}).items() for r in rows} for m in cells]
  result["leaf_delta_ms"]=[]
  for key in sorted(set().union(*leaves)):
    ds=[leaf.get(key,{}).get("delta_ms") for leaf in leaves]
    value=None if None in ds else math.fsum(w*d for w,d in zip(weights,ds))
    costs={}
    for i,side in enumerate(("a_ms","b_ms")):
      if all(key in leaf and leaf[key].get("signatures",[[],[]])[i] for leaf in leaves):
        costs[side]=math.fsum(w*leaf[key][side] for w,leaf in zip(weights,leaves))
    for side in ("a","b"):
      activity=[(m[side].get("leaf_activity") or {}).get(key[0],{}).get(key[1]) for m in cells]
      if all(activity):
        if all(v.get("blocks_per_pass") for v in activity): costs[side+"_blocks"]=math.fsum(w*v["blocks_per_pass"] for w,v in zip(weights,activity))
        for term in ("active_ms","concurrent_ms"):
          costs[side+"_"+term]=math.fsum(w*v[term] for w,v in zip(weights,activity))
    if "a_blocks" in costs and "b_blocks" in costs and value is not None: costs["grid_split"]=_grid_split(costs,value)
    result["leaf_delta_ms"].append(dict(role=key[0],label=key[1],delta_ms=value,cell_delta_ms=ds,**costs))
  result["leaf_union_ms"]={}
  for role in sorted({k[0] for k in set().union(*leaves)}):
    arms={}
    for side in ("a","b"):
      seq=[(m[side].get("leaf_activity") or {}).get(role,{}).get("__union__") for m in cells]
      if not all(seq): break
      costs={k:math.fsum(w*d.get(k,0) for w,d in zip(weights,seq)) for k in sorted(set().union(*seq))}
      if not math.isclose(math.fsum(v for k,v in costs.items() if k.startswith("with ")),costs["active_ms"],abs_tol=INTERVAL_ATOL):
        raise ValueError("concurrent partners must partition the active union")
      arms[side]=costs
    if len(arms)==2: result["leaf_union_ms"][role]=arms
  def endpoints(k):
    costs=collections.defaultdict(collections.Counter)
    for m,w in zip(cells,weights):
      if _boundary_totals(m[k]) is None: return dict(unknown="missing visit boundaries")
      for e in m[k]["boundaries"]:
        edge=tuple((e[t] or "unknown").split("|g",1)[0] for t in ("before","after"))
        costs[edge][e["kind"]]+=e["ms"]*w
    return sorted([dict(before=x,after=y,ms=math.fsum(v.values()),by_kind=dict(v))
                   for (x,y),v in costs.items()],key=lambda r:-r["ms"])
  result["boundary_endpoints"]={k:endpoints(k) for k in ("a","b")}
  if all(m[k].get("submit_ms") is not None for m in cells for k in ("a","b")):
    result["idle_submission_ms"]={}
    for k in ("a","b"):
      partition=collections.defaultdict(collections.Counter)
      for m,w in zip(cells,weights):
        for edge,parts in m[k]["submit_ms"].items():
          for part,cost in parts.items(): partition[edge][part]+=cost*w
      result["idle_submission_ms"][k]=dict(partition)
      if all(m[k].get("before_api_ms") is not None for m in cells):
        grouped=collections.Counter()
        for m,w in zip(cells,weights):
          for item in m[k]["before_api_ms"]:
            grouped[item["edge"],item["prev"],item["following"],item["kind"]]+=item["ms"]*w
        result.setdefault("before_api_ms",{})[k]=_fence_rows(grouped)
  result["region_wall"]=_region_wall(cells,weights)
  registry=_cycle_roles()
  external=registry.get("span_external_roles",{})
  result["whole_regions"]=_whole_regions(result["region_wall"],external)
  step_partition, boundary_partition = owner_import("boltbeam.search.work_queue", "step_partition", "boundary_partition")
  result["step_partition"]=step_partition(result["region_wall"],registry["step_partitions"],b["wall_ms"]-a["wall_ms"],external)
  result["boundary_partition"]=boundary_partition(result["boundary_endpoints"])
  return dict(result,passes=totals,delta_ms=b["wall_ms"]-a["wall_ms"],
              cells=[[m["width"],m["visit"],w] for m,w in zip(cells,weights)])
def _width_contrast(a,b):
  """Symmetric decomposition on shared support. Roles are execution time, potentially concurrent."""
  x,y = _width_index(a),_width_index(b)
  shared = sorted(x.keys() & y.keys())
  if not shared: return {"refused":"no common measured verify widths"}
  counts = [[arm[k]["passes"] for k in shared] for arm in (x,y)]
  weights = [[n/sum(ns) for n in ns] for ns in counts]
  pooled = [(p+q)/2 for p,q in zip(*weights)]
  mixes,details = zip(_launch_mix(a,x,shared,pooled),_launch_mix(b,y,shared,pooled))
  def values(r):
    return {**r["roles"], **{"wall/"+k:v for k,v in r.get("wall_ownership_ms",{}).items()}, **r.get("exclusive",{}), "execution_less_busy":r["exec_ms"]-r["busy_ms"], **{f:r[f] for f in ("wall_ms","busy_ms","exec_ms")}}
  table = [[values(arm[k]) for k in shared] for arm in (x,y)]
  registry = _cycle_roles()
  for arm,fields in zip(details,table):
    for width,row in zip(shared,fields):
      for role,patterns in registry.get("comparison_leaves",{}).items():
        for name,cost in arm.get(width,{}).get(role,{}).items():
          label=_leaf_label(patterns,name)
          if label!="remaining":
            key=f"signature/{role}/{label}"
            row[key]=row.get(key,0)+cost["executing_ms"]
  if all("within_pass_pairs" in arm[k] for arm in (x,y) for k in shared):
    keys = set().union(*(arm[k]["within_pass_pairs"] for arm in (x,y) for k in shared))
    for arm,fields in zip((x,y),table):
      for k,row in zip(shared,fields): row.update({"overlap/"+p:arm[k]["within_pass_pairs"].get(p,0.) for p in keys if all(role in arm[k]["roles"] for role in p.split(" / "))})
  rows = {}
  for key in sorted(set().union(*(r.keys() for arm in table for r in arm))):
    pairs = [[r.get(key) for r in arm] for arm in table]
    row = rows[key] = dict(a=pairs[0],b=pairs[1])
    if any(None in vs for vs in pairs):
      row["unknown"]="role absent at a shared width"
      continue

    delta = statistics.fmean(pairs[1],weights[1])-statistics.fmean(pairs[0],weights[0])
    left,right = (statistics.fmean(vs,pooled) for vs in pairs)
    row.update(a_fixed=left,b_fixed=right,fixed_delta=right-left,mix_delta=delta-(right-left),observed_delta=delta)
    if key.startswith("wall/"):
      role=key[5:]
      for tag,cycle,sign in (("a",a,-1),("b",b,1)):
        influence=_peak_effect(cycle,role,shared,pooled)
        if influence:
          row[tag+"_sensitivity"]={**influence,"fixed_delta_without_peak":right-left-sign*influence["effect_ms"]}
    suffix=row["fixed_delta_at_or_above"]=[0.]*len(shared)
    for i in reversed(range(len(shared))): suffix[i]=pooled[i]*(pairs[1][i]-pairs[0][i])+(suffix[i+1] if i+1<len(shared) else 0.)
  groups = registry["comparison_groups"]
  spans = [_visit_groups((c.get("passes") or {}).get("timeline",[])) for c in (a,b)]
  visits = [{(r["width"],r["visit"]):r for r in (c.get("passes") or {}).get("by_visit",[])} for c in (a,b)]
  matched = []
  for w,visit in sorted(visits[0].keys() & visits[1].keys()):
    left,right = (arm[w,visit] for arm in visits)
    p,q = left["roles_ms"],right["roles_ms"]
    delta = right["wall_ms"]-left["wall_ms"]
    common = {k:q[k]-p[k] for k in sorted(p.keys() & q.keys())}
    matched.append(dict(width=w,visit=visit,a=left,b=right,delta_ms=delta,shared_role_delta_ms=common,unmatched_delta_ms=delta-math.fsum(common.values())))
    matched[-1]["wall_partition"]=_wall_partition(left,right,groups)
    matched[-1]["signature_contrast"]=_leaf_contrast(left,right,registry.get("comparison_leaves",{}))
    xedges,yedges=map(_boundary_totals,(left,right))
    if xedges is not None and yedges is not None:
      matched[-1]["boundary_contrast"]=[dict(pair=k,a_ms=xedges[k],b_ms=yedges[k],delta_ms=yedges[k]-xedges[k])
                                      for k in sorted(xedges.keys()|yedges.keys())]
    samples = [s.get((w,visit),[]) for s in spans]
    if all(xs and len(xs)==r.get("passes") for xs,r in zip(samples,(left,right))):
      matched[-1].update(observed_spans=_span_contrast(samples,groups),host_handoff=[_handoff_summary(xs) for xs in samples])
  return dict(verify_only=_verify_contrast(a,b),handoff_pairs=_handoff_pairs(*[(c.get("passes") or {}).get("timeline",[]) for c in (a,b)]),steady_wall=_steady_wall(matched,groups),matched_visits=matched,wall_range_ms=[{w:[min(v),max(v)] for w in shared if (v:=[ms for k,ms in c.get("units",{}).get("rows_ms",[]) if k==w])} for c in (a,b)], widths=shared,passes=counts,weights=pooled,excluded=[{k:r["passes"] for k,r in arm.items() if k not in shared} for arm in (x,y)],
              launch_mix=list(mixes),launch_start_width=list(details),ms_per_pass=rows,basis="mean of normalized arm shares at shared widths, execution roles overlap, routes and depth uncontrolled")


def _graph_offsets(tl, active, roles):
  """Offset from the first observed kernel in the same graph submission, including earlier pass starts."""
  if not tl.kernel_graphs or not tl.kernel_correlations or not tl.kernel_pids: return {}
  first, offsets = {}, {}
  for j in sorted(active,key=lambda j:tl.kernels[j][0]):
    key=tl.kernel_pids[j],tl.kernel_correlations[j],tl.kernel_graphs[j]
    if None in key or not key[2]: continue
    start=tl.kernels[j][0]
    delay=(start-first.setdefault(key,start))/1e6
    offsets[j]=(delay,tuple(roles(j)))
  return offsets

def _pass_ownership(a, b, ends, intervals, roles, ledger, *, exposed_ns,leaves=None,launch=None):
  """Charge only the part inside each wall interval. Keep time beyond the final mark separate."""
  boundaries = [e for e,_ in ends]
  reject_if(not a < b or any(not a < e <= b for e in boundaries) or boundaries != sorted(set(boundaries)), "ambiguous verify boundaries")
  bins = [collections.Counter() for _ in range(len(ends)+1)]
  last = a
  for start,end,(cause,j) in intervals:
    reject_if(not last <= start < end <= b, "invalid exclusive interval")
    last = end
    i = bisect.bisect_right(boundaries,start)
    split = roles(j) if j is not None else {"idle/"+cause:1}
    while start < end:
      stop = min(end,boundaries[i]) if i<len(ends) else end
      for key,share in split.items():
        ns=(stop-start)*share/sum(split.values())
        bins[i][key]+=ns
        if leaves is not None and i<len(ends) and j is not None: leaves[i][key,launch(j)]+=ns
      start,i = stop,i+1
  for (end,width),parts in zip([*ends,(b,None)],bins):
    residual = end-a-math.fsum(parts.values())
    reject_if(round(residual) < 0, "kernel ownership exceeds pass")
    parts["[exposed copies]"] = max(0,residual)
    exposed_ns -= round(residual)
    ledger[width].update(parts)
    a = end
  reject_if(exposed_ns != 0, "pass copies disagree with the transfer union")
  return bins[:-1]


def _visit_groups(rows):
  """Within each recorded turn, separate first use of a width, consecutive repeats and returns to it."""
  seen, last, groups = set(), {}, collections.defaultdict(list)
  for x in rows:
    turn,w = x["turn"],x["width"]
    visit = "first" if (turn,w) not in seen else "repeat" if last[turn]==w else "return"
    seen.add((turn,w))
    last[turn] = w
    groups[w,visit].append(x)
  return groups

def _pass_visits(rows):
  groups = _visit_groups(rows)
  return [dict(width=w, visit=visit, passes=len(xs), wall_ms=statistics.mean(x["ms"] for x in xs),
               outside_ms=_outside_mean(xs),anchor_sequence=_anchor_sequence(xs),anchor_regions=_span_means(xs,True),anchor_spans=_span_means(xs),leaf_activity=_leaf_activity(xs),concurrent_ms=_visit_concurrency(xs),boundaries=_visit_edges(xs),submit_ms=_submit_mean(xs),before_api_ms=_fence_mean(xs),launch_wall_ms=_visit_leaves(xs),roles_ms={k:statistics.mean(x["roles_ms"].get(k,0) for x in xs) for k in sorted({k for x in xs for k in x["roles_ms"]})})
          for (w,visit),xs in sorted(groups.items())]


def _pair_overlap(groups,units,intervals,evals):
  """Pair spans include waits. Never match across graph evaluations or charge reused members twice."""
  if any(len(g)!=2 for _,g,_,_ in groups): return {"refused":"requires pairs"}
  overlap=union=0
  seen=set()
  for _,pair,_,_ in groups:
    if seen.intersection(pair): return {"refused":"members shared across pairs"}
    seen.update(pair)
    span=_branch_span([[i] for i in pair],units,intervals,evals)
    if span is None: return {"refused":"incomplete pair coverage"}
    overlap+=span[0]
    union+=span[1]
  return dict(overlap_ms=overlap/evals/1e6,union_ms=union/evals/1e6)


def _handoffs(tl,active,starts,roles,a,b,server_log=None):
  """Same-submission chronology. A following launch alone does not prove a data dependency."""
  waits=[j for j in active if "program wait" in roles(j) and tl.kernels[j][0]>=a]
  if not waits: return {}
  gathers=_gather_intervals(server_log,tl.monotonic_origin_ns)
  returns=collections.defaultdict(list)
  for (_,end,_),thread,cor in zip(tl.calls,tl.call_threads,tl.call_correlations):
    if thread is not None: returns[(thread>>24)&0xffffff,cor].append(end)
  transfers=collections.defaultdict(list)
  for ci,(c,corr) in enumerate(zip(tl.copies,tl.copy_correlations)):
    if c["kind"]=="HtoD" and a<=c["start_ns"]<b:
      transfers[c.get("pid"),corr].append((c,tl.copy_graphs[ci] if tl.copy_graphs else None))
  out={}
  for j in waits:
    s,e,_,stream=tl.kernels[j]
    row=out[j]=dict(wait_ms=(e-s)/1e6)
    if gathers:
      hits=[g for g in gathers if g[0]<e and g[1]>s]
      row["host_overlap_ms"]=tb.meet([[s,e]],tb.union(g[:2] for g in hits))/1e6
      if len(hits)==1:
        start,finish,hot,cold,n,miss=hits[0]
        row["host_read"]=dict(rows=n,first_page_absent=miss,resident_ms=hot/1e6,absent_ms=cold/1e6,
                              gather_ms=(finish-start)/1e6,lead_ms=(s-start)/1e6,tail_ms=(e-finish)/1e6)
    if j not in starts or e>b:
      row["unknown"]="missing graph submission or truncated wait"
      continue
    row["start_ms"]=starts[j][0]
    other=tb.union(tl.kernels[k][:2] for k in active if k!=j and tl.kernels[k][0]<e and tl.kernels[k][1]>s)
    row["wait_alone_ms"]=(e-s-tb.meet([[s,e]],other))/1e6
    pid,corr=tl.kernel_pids[j],tl.kernel_correlations[j]
    if len(returns[pid,corr])==1:
      ret,=returns[pid,corr]
      split=min(e,max(s,ret))
      row.update(return_lead_ms=(s-ret)/1e6,pre_return_alone_ms=(split-s-tb.meet([[s,split]],other))/1e6 if split>s else 0)
      row["post_return_alone_ms"]=row["wait_alone_ms"]-row["pre_return_alone_ms"]
    if "host_read" in row and len(returns[pid,corr])==1:
      ret,=returns[pid,corr]
      row["host_read"].update(launch_return_ms=(ret-s)/1e6,after_return_ms=(start-ret)/1e6)
    following=[k for k in starts if tl.kernels[k][0]>=e and tl.kernel_correlations[k]==corr and
               tl.kernel_pids[k]==pid and tl.kernel_graphs[k]==tl.kernel_graphs[j] and tl.kernels[k][3]==stream]
    if not following:
      row["unknown"]="no following kernel on graph stream"
      continue
    k=min(following,key=lambda i:tl.kernels[i][0])
    end=tl.kernels[k][0]
    row.update(next_roles=list(roles(k)),after_wait_ms=(end-e)/1e6)
    matches=[(c,node) for c,node in transfers[pid,corr] if e<=c["start_ns"]<c["end_ns"]<=end]
    if len(matches)!=1:
      row["unknown"]=f"expected one same-submission HtoD before next kernel, found {len(matches)}"
      continue
    (c,node),=matches
    row.update(copy_graph_node=node,same_stream=c["stream"]==stream)
    row.update(copy_ms=(c["end_ns"]-c["start_ns"])/1e6,copy_bytes=c["bytes"],
               tail_ms=(end-c["end_ns"])/1e6)
  return out


def _handoff_summary(rows):
  waits=[h for x in rows for h in x.get("handoffs",())]
  if not waits: return None
  matched=[h for h in waits if "copy_ms" in h]
  groups=collections.defaultdict(list)
  for h in waits:
    if r:=h.get("host_read"): groups[r["rows"],r["first_page_absent"]].append(dict(**r,wait_ms=h["wait_ms"]))
  def means(g):
    keys = set.intersection(*(set(x) for x in g)) if g else set()
    return {k:statistics.mean(x[k] for x in g) for k in sorted(keys) if k.endswith("_ms")}
  samples=[dict(rows=n,first_page_absent=m,windows=len(g),**means(g)) for (n,m),g in sorted(groups.items())]
  observed=[x for g in groups.values() for x in g]
  joined=[h for h in waits if "return_lead_ms" in h]
  return dict(passes=len(rows), waits=len(waits), matched=len(matched),overlapping_gathers=samples,
              submission=dict(joined=len(joined),mean=means(joined),before_wait=sum(h["return_lead_ms"]>=0 for h in joined)),
              overlapping_mean=dict(windows=len(observed),**means(observed)),
              wait_alone_ms_per_pass=math.fsum(h["wait_alone_ms"] for h in waits)/len(rows) if all("wait_alone_ms" in h for h in waits) else None,
              mean_upload_ms=statistics.mean(h["copy_ms"] for h in matched) if matched else None,
              mean_host_overlap_ms=statistics.mean(h["host_overlap_ms"] for h in waits) if all("host_overlap_ms" in h for h in waits) else None,
              scope="Chronology only. Wait alone excludes concurrent kernels, may overlap DMA. Unique HtoD in the submission before the next kernel on the wait stream. No buffer identity or causal speed credit.")


def _gather_intervals(log,origin):
  """Per-gather steady clock on Linux. Cache state refers to the first page only."""
  rows=[]
  for line in (log or "").splitlines():
    if not line.startswith("BB_GATHER "): continue
    start,end,hot,cold,n,miss=map(int,line.split()[1:])
    if origin is None or not (0<=miss<=n and n>0 and min(hot,cold)>=0 and 0<=hot+cold<=end-start and end>start):
      raise ValueError("BB_GATHER needs monotonic origin, bounded durations and valid row counts")
    rows.append((start-origin,end-origin,hot,cold,n,miss))
  return rows

def _ready_lead(p,q,units,both,intervals,evals,empty):
  """Busy on p after q's immediate predecessors finish and before q starts. Conservative for PDL."""
  deps=[units[i] for i in both[q[0]] if units[i] not in empty]
  if not deps or any(set(intervals.get(u,{}))!=set(range(1,evals+1)) for u in deps): return None
  ns=0
  for e in range(1,evals+1):
    ready=max(end for u in deps for _,end in intervals[u][e])
    start=min(t for t,_ in intervals[units[q[0]]][e])
    if ready<start:
      ns+=tb.meet(tb.union(s for i in p for s in intervals[units[i]][e]),[(ready,start)])
  return ns/evals/1e6
def _covered_joins(rows):
  """An inner join cannot advance its parent if the other path always finishes later."""
  covered=set()
  for parent in rows:
    if not parent.get("finish") or parent["external_readers"] or parent["reuse_crosses_paths"]: continue
    for path,finish in zip(parent["paths"],parent["finish"],strict=True):
      if finish["last"] or finish["tail_ms"]: continue
      members=set(path)
      for child in rows:
        if child["join"] in members and all(members.issuperset(p) for p in child["paths"]):
          covered.add(child["join"])
  return covered
def _rejoin_groups(rows,key_of):
  """Ideal additional simultaneous busy time, holding each path duration fixed. No speed credit."""
  groups=collections.defaultdict(list)
  covered=_covered_joins(rows)
  for row in rows:
    name=re.sub(r"([-_])[0-9]+$",r"\1N"," ".join(key_of(row["join"]).split()[:2]))
    groups[name].append(row)
  for_name=[]
  for name,items in groups.items():
    ids=[u for row in items for path in row["paths"] for u in path]
    result=dict(name=name,count=len(items))
    result["covered_by_parent"]=sum(r["join"] in covered for r in items)
    if any("refused" in row for row in items): result["unknown"]="incomplete branch coverage"
    elif len(set(ids))!=len(ids): result["unknown"]="shared path units"
    else:
      result["path_order"]=[dict(first_ms=math.fsum(r["first_ms"][i] for r in items),
                                      last=sum(r["finish"][i]["last"] for r in items),
                                      tail_ms=math.fsum(r["finish"][i]["tail_ms"] for r in items)) for i in range(2)]
      for k in ("overlap_ms","ideal_extra_overlap_ms"): result[k]=math.fsum(row[k] for row in items)
      if all("overlap_before_first_end_ms" in r for r in items):
        result["overlap_phase"]=[]
        for i in range(2):
          names=sorted({re.sub(r"([-_])[0-9]+$",r"\1N"," ".join(key_of(r["paths"][i][0]).split()[:2])) for r in items})
          early=math.fsum(r["overlap_before_first_end_ms"][i] for r in items)
          result["overlap_phase"].append(dict(first=names,through_first_ms=early,after_first_ms=result["overlap_ms"]-early))
      result["ready_lead_ms"]=[math.fsum(v) if None not in v else None for v in zip(*(r["ready_lead_ms"] for r in items))]
    for_name.append(result)
  return for_name

def _rejoins(units,reads,both,live,movable,readers,intervals,evals,empty=()):
  """Expose useful overlap at risk when fusing independent paths. Windows may nest."""
  branch_windows = owner_import("boltbeam.search.work_queue", "branch_windows")
  result=[]
  for join,forks,paths,ordered in branch_windows(reads,both,live):
    inside=set(paths[0]+paths[1])
    outside={r for i in inside for r in readers[i] if r!=join and r not in inside}
    row=dict(join=units[join],forks=[units[i] for i in forks],paths=[[units[i] for i in path] for path in paths],
             fences=sorted(units[i] for i in (inside|{join})-movable),
             external_readers=sorted(units[r] for r in outside),unobserved_readers=sorted(units[r] for r in outside.difference(live)),
             reuse_crosses_paths=ordered)
    result.append(row)
    span=_branch_span(paths,units,intervals,evals)
    if span is None or set(intervals.get(units[join],{}))!=set(range(1,evals+1)):
      row["refused"]="incomplete branch coverage"
    else: row.update(overlap_before_first_end_ms=span[5],first_ms=span[4],ideal_extra_overlap_ms=span[3]/evals/1e6,finish=span[2],overlap_ms=span[0]/evals/1e6,union_ms=span[1]/evals/1e6)
    if "refused" not in row:
      row["ready_lead_ms"]=[_ready_lead(p,q,units,both,intervals,evals,empty) for p,q in (paths,paths[::-1])]
  return result


def _branch_span(paths,units,intervals,evals):
  expected=set(range(1,evals+1))
  if any(set(intervals.get(units[i],{}))!=expected for path in paths for i in path): return None
  overlap=union=limit=0
  before_first_end=[0,0]
  first=[0,0]
  late=[[],[]]
  for e in expected:
    a,b=(tb.union(span for i in path for span in intervals[units[i]][e]) for path in paths)
    delta=a[-1][1]-b[-1][1]
    for i,(path,x,y) in enumerate(zip(paths,(a,b),(b,a))):
      stop=max(end for _,end in intervals[units[path[0]]][e])
      before_first_end[i]+=tb.meet([(s,min(t,stop)) for s,t in x if s<stop],y)
    for i,(x,y) in enumerate(((a,b),(b,a))): first[i]+=tb.length(x)-tb.meet(x,[(y[0][0],max(x[-1][1],y[-1][1]))])
    for times,d in zip(late,(delta,-delta)):
      if d>0: times.append(d)
    limit+=min(tb.length(a),tb.length(b))
    overlap+=tb.meet(a,b)
    union+=tb.length(tb.union(a+b))
  return overlap,union,[dict(last=len(x),tail_ms=sum(x)/evals/1e6) for x in late],limit-overlap,[v/evals/1e6 for v in first],[v/evals/1e6 for v in before_first_end]


def _empty_units(program,members):
  """Only invariant, single-node empty copies/gathers. Never waive effects or dependencies."""
  empty={}
  for u,group in members.items():
    r=program["launches"][u]
    ne=r.get("ne",[])
    if (len(group)==1 and r["op"] in ("CPY","GET_ROWS") and not r.get("write_src")
        and len(ne)==4 and all(type(n) is int and n>=0 for n in ne) and 0 in ne
        and "ne" not in program.get("varies",{}).get(str(u),[])):
      empty[u]=r["op"]
  return empty
def _write_windows(units,both,observed,empty):
  """Prior graph inputs and crossed fences for contiguous external writes. No motion permission."""
  by_id={r["launch"]:r for r in observed}
  groups=[]
  for i,u in enumerate(units):
    writes=by_id.get(u,{}).get("leaf_writes",[])
    if not writes: continue
    roots=sorted({w[0] for w in writes})
    if not groups or groups[-1][1]!=i or groups[-1][2]!=roots: groups.append([i,i,roots])
    groups[-1][1]=i+1
  out=[]
  for start,end,roots in groups:
    if end-start<2: continue
    prior=sorted({j for i in range(start,end) for j in both[i] if j<start})
    if not prior: continue
    crossed=units[prior[-1]+1:start]
    prior_ids=[units[j] for j in prior]
    out.append(dict(roots=roots,writers=units[start:end],prior=prior_ids,
      empty_unobserved=[u for u in [*prior_ids,*crossed] if u not in by_id and u in empty],
      unobserved=[u for u in [*prior_ids,*crossed] if u not in by_id and u not in empty],
      crossed_fences=[u for u in crossed if u in by_id and by_id[u]["fence"]],
      intervening_unit_ms=math.fsum(by_id[u]["ms"] for u in crossed if u in by_id),
      scope="Observed units between latest graph predecessor and first write. External events and aliases unproven. No motion or speed credit."))
  return out
def _input_lifetimes(graphs,rep,units,both,live):
  """Boundaries in the dependency order after grouping engine launches, not timestamps."""
  _ancestry = owner_import("boltbeam.search.work_queue", "_ancestry")
  ancestors=_ancestry(both)
  pos={u:i for i,u in enumerate(units)}
  def mapped(ids):
    reject_if(any(type(i) is not int or not 0<=i<len(rep) for i in ids),"invalid program input access")
    return {pos[rep[i]] for i in ids}
  out=[]
  for g in graphs:
    if "inputs" not in g: return {"unknown":"regenerate program with input use records"}
    for t in g["inputs"]:
      reads,writes=mapped(t["readers"]),mapped(t["writers"])
      users=reads|writes
      out.append(dict(graph=g["sig"],tensor=t["tensor"],name=t["name"],
        first=sorted(units[i] for i in users if not any(ancestors[i] & (1<<j) for j in users)),
        last=sorted(units[i] for i in users if not any(ancestors[j] & (1<<i) for j in users)),
        writes=sorted(units[i] for i in writes),unobserved=sorted(units[i] for i in users.difference(live))))
  return out


def _span_contrast(samples, groups):
  """Rank observed separations, never forecast savings. Sum within passes before taking extrema."""
  common = set.intersection(*({k for x in arm for k in x["roles_ms"]} for arm in samples))
  spans = {k:[k] for k in common}
  spans.update({k:v for k,v in groups.items() if set(v)<=common})
  rows = []
  for name,roles in sorted(spans.items()):
    a,b = [[math.fsum(x["roles_ms"].get(k,0) for k in roles) for x in arm] for arm in samples]
    rows.append(dict(span=name,members=roles,a_ms=[min(a),max(a)],b_ms=[min(b),max(b)],
                     mean_delta_ms=statistics.fmean(b)-statistics.fmean(a),min_b_minus_max_a_ms=min(b)-max(a)))
  return sorted(rows,key=lambda r:-r["min_b_minus_max_a_ms"])


def _finish_summary(items,rejoins):
  """Count only unambiguous single-launch branches. Tail is relative arrival, not speed credit."""
  ids={u for u,_ in items}
  hits=collections.defaultdict(list)
  for row in rejoins:
    for path,f in zip(row["paths"],row.get("finish",())):
      if len(path)==1 and path[0] in ids: hits[path[0]].append(f)
  clean=[fs[0] for fs in hits.values() if len(fs)==1]
  return dict(covered=len(clean),unknown=len(ids)-len(clean),last=sum(f["last"] for f in clean),
              tail_ms=math.fsum(f["tail_ms"] for f in clean))


def contrast_drill(comparison, candidate, report):
  """Use role groups for cross-engine leads and the candidate's whole-width program for investigation only."""
  band,width=report.get("window"),report.get("width")
  trace=next((w.get("trace") for w in candidate["windows"] if w["window"]==band),None)
  if not trace or trace!=report.get("trace") or report.get("schema")!=PROGRAM_JOIN or report.get("phase")!="decode":
    raise ValueError("need a decode program join from B's exact trace and window")
  if report["unjoined"]["launches"] or not report["evaluations"]: raise ValueError("incomplete program join")
  cycle=next(w.get("cycle",{}) for w in candidate["windows"] if w["window"]==band)
  if cycle.get("recording_sha256") and cycle["recording_sha256"]!=report.get("recording_sha256"):
    raise ValueError("program join and cycle have different observer recordings")
  window=next((w for w in comparison["windows"] if w["window"]==band),{})
  visits=[m for m in window.get("width_contrast",{}).get("matched_visits",[]) if m["width"]==width]
  if not visits: raise ValueError("no matched width visits")
  index={}
  for v in visits:
    spans=v.get("wall_partition",{}).get("rows",v.get("observed_spans",[]))
    selected=_region_members({k for s in spans for k in s["members"]},{s["span"]:s["members"] for s in spans if len(s["members"])>1})
    leads=[]
    for s in spans:
      members=s["members"]
      if s["span"] not in selected: continue
      name=s["span"]
      leads.append(name)
      if name in index: continue
      rows=[r for r in report["unit_rows"] if set(members).intersection(r["roles"])]
      ids={r["launch"] for r in rows}
      index[name]=dict(members=members,units=rows,
        projections=[g for g in report.get("projection_groups",[]) if ids.intersection(g["launches"])],
        rejoins=[j for j in report.get("rejoins",[]) if any(ids.intersection(p) for p in j["paths"])])
      if not rows: index[name]["unknown"]="no candidate program role match"
    v["drill_order"]=[s["span"] for s in sorted(spans,key=lambda s:-s["mean_delta_ms"])
                      if s["span"] in leads and not s["span"].startswith("unmapped") and s["mean_delta_ms"]>0]
    if reason:=window.get("role_warning"):
      v["diagnostic_order"]=v.pop("drill_order")
      v["drill_refused"]=reason
    if not spans: v["drill_refused"]="missing visit timelines"
  return dict(window=band,width=width,trace=trace,evaluations=report["evaluations"],by_span=index,
              scope="Visit deltas guide investigation. Candidate units cover the whole width, can overlap and are not savings.")


def _width_index(c):
  rows = (c.get("passes") or {}).get("widths") or []
  result = {r["rows"]:r for r in rows}
  reject_if(len(result)!=len(rows) or any(type(r["passes"]) is not int or r["passes"]<=0 for r in rows),"invalid width counts")
  exclusive = collections.defaultdict(collections.Counter)
  for event in c.get("lineage") or []:
    if (w:=event["ending_width"]) in result:
      roles = event["roles"]
      for role,f in roles.items(): exclusive[w]["exclusive/"+role] += event["exclusive_ns"]*f/sum(roles.values())/1e6/result[w]["passes"]
  for w,extra in exclusive.items(): result[w] = dict(result[w],exclusive=extra)
  return result


def _launch_mix(c,arm,shared,pooled):
  per_width = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(collections.Counter)))
  mix = collections.defaultdict(collections.Counter)
  scale = {w:p/arm[w]["passes"] for w,p in zip(shared,pooled)}
  for event in c.get("lineage") or []:
    if (w:=event["ending_width"]) not in scale or "launch" not in event: continue
    row = mix[event["launch"]]
    row["launches"] += scale[w]*event["count"]
    for kind in ("executing","exclusive"):
      cost = event[kind+"_ns"]/1e6
      row[kind+"_ms"] += scale[w]*cost
      for role,n in event["roles"].items():
        per_width[w][role][event["launch"]][kind+"_ms"] += cost*n/sum(event["roles"].values())/arm[w]["passes"]
  return dict(sorted(mix.items(),key=lambda r:-r[1]["executing_ms"])),per_width


def hierarchy(record):
  """Standalone workload to launch audit. Unknown edges remain explicit."""
  if record.get("schema")!=CYCLE_RECORD: raise ValueError("need a --list-kernels cycle record")
  groups=_cycle_roles()["comparison_groups"]
  windows=[]
  for w in record["windows"]:
    c=w["cycle"]
    widths=_width_index(c)
    total=sum(r["passes"] for r in widths.values())
    mix={k:r["passes"]/total for k,r in widths.items()}
    _,kernels=_launch_mix(c,widths,mix,mix.values())
    visits=[]
    for r in c.get("prompt_segments") or (c.get("passes") or {}).get("by_visit",[]):
      if "unknown" in r:
        visits.append(r)
        continue
      costs=r["roles_ms"]
      if (edges:=_boundary_totals(r)) is not None: r=dict(r,boundary_ms=dict(edges))
      available=_region_members(costs.keys(),groups)
      spans=[dict(span=k,members=v,ms=math.fsum(costs[i] for i in v)) for k,v in available.items()]
      visits.append(dict(**r,regions=sorted(spans,key=lambda s:-s["ms"])))
    windows.append(dict(window=w["window"],trace=w.get("trace"),wall_ms=c["wall_ms"],tokens_cycle=c.get("tokens_cycle"),
                        lineage=c.get("lineage"),width_mix=mix,visits=visits,launch_start_width=kernels,roles=c.get("roles"),
                        unknown=["program dependencies and persistent writes require a program join"]+
                          ([] if visits else ["no witnessed chunks" if record["phase"]=="prefill" else "no width visits"])+([] if kernels or record["phase"]=="prefill" else ["no width-linked launch lineage"])))
  return dict(engine=record.get("engine"),phase=record["phase"],windows=windows,
              scope="Prompt segments partition each request. Cache progression assumes sequential append." if record["phase"]=="prefill" else "Visit wall regions and whole-width launch costs have different denominators. Never add them.")


def _region_members(roles,groups):
  available={k:v for k,v in groups.items() if set(v)<=roles}
  idle=sorted(k for k in roles if k.startswith("idle/") or k=="[exposed copies]")
  if idle: available["idle and exposed copies"]=idle
  if sum(map(len,available.values()))!=len(set().union(*available.values())): raise ValueError("overlapping region groups")
  remaining=roles-set().union(*available.values())
  return {**available,**{k:[k] for k in sorted(remaining)}}


def _visit_leaves(rows):
  """Partition the exact same visit wall as the region table, including carry-in."""
  if not all("_leaves" in x for x in rows): return None
  totals=collections.defaultdict(collections.Counter)
  for x in rows:
    for (role,name),ns in x["_leaves"].items(): totals[role][name]+=ns
  return {role:{name:ns/(1e6*len(rows)) for name,ns in counts.most_common()} for role,counts in totals.items()}


def _leaf_label(patterns,name):
  labels=[k for k,p in patterns.items() if re.search(p,name)]
  if len(labels)>1: raise ValueError(f"{name}: overlapping leaf rules")
  return labels[0] if labels else "remaining"
def _leaf_contrast(left,right,rules):
  """Compare named launch signatures inside a parent. Leave unmatched work in the residual."""
  out={}
  for role,patterns in rules.items():
    arms=[(r.get("launch_wall_ms") or {}).get(role) for r in (left,right)]
    if not all(arms): continue
    parts=[]
    for r,arm in zip((left,right),arms):
      if not math.isclose(math.fsum(arm.values()),r["roles_ms"][role],abs_tol=INTERVAL_ATOL):
        raise ValueError(f"{role}: leaf time does not reconcile")
      rows=collections.defaultdict(dict)
      for name,ms in arm.items():
        rows[_leaf_label(patterns,name)][name]=ms
      parts.append(rows)
    out[role]=[]
    for name in sorted(parts[0].keys()|parts[1].keys()):
      a,b=(part.get(name,{}) for part in parts)
      x,y=math.fsum(a.values()),math.fsum(b.values())
      out[role].append(dict(label=name,a_ms=x,b_ms=y,delta_ms=y-x if a and b else None,signatures=[sorted(a),sorted(b)]))
  return out
def _wall_partition(left,right,groups):
  """Disjoint exclusive wall accounting. Absence means no charge under a label, not proven absence of work."""
  a,b=left["roles_ms"],right["roles_ms"]
  rows=[]
  for name,keys in _region_members(a.keys()|b.keys(),groups).items():
    x,y=(math.fsum(side.get(k,0) for k in keys) for side in (a,b))
    rows.append(dict(span=name,members=keys,a_ms=x,b_ms=y,mean_delta_ms=y-x,
                     only_a=sorted(set(keys)-b.keys()),only_b=sorted(set(keys)-a.keys()),member_delta_ms={k:b.get(k,0)-a.get(k,0) for k in keys}))
  residual=[arm["wall_ms"]-math.fsum(arm["roles_ms"].values()) for arm in (left,right)]
  if any(not math.isfinite(x) or x < -1e-8 for x in residual): raise ValueError("invalid visit wall partition")
  return dict(rows=sorted(rows,key=lambda x:-x["mean_delta_ms"]),residual_ms=residual,
              unexplained_delta_ms=residual[1]-residual[0])


def _pass_edges(start,ends,intervals,copies,launch,submit=None,api=None,fences=None):
  """Partition non-kernel wall by adjacent launches. Neighbours imply chronology only."""
  cuts=[e for e,_ in ends]
  out=[collections.Counter() for _ in cuts]
  if not cuts: return out
  dma=sorted((c["start_ns"],c["end_ns"],c["kind"],c["bytes"]) for c in copies
             if c["end_ns"]>start and c["start_ns"]<cuts[-1])
  before=None
  pending=[]
  d=0
  for s,e,(cause,j) in [*intervals,(cuts[-1],cuts[-1],(None,None))]:
    if s>start:
      while d<len(dma) and dma[d][1]<=start: d+=1
      k=d
      active=[]
      while k<len(dma) and dma[k][0]<s:
        if dma[k][1]>start: active.append(dma[k])
        k+=1
      label=" + ".join(sorted({f"{kind} {size}B" for _,_,kind,size in active})) or "unknown"
      pending.append((start,s,"copy/"+label))
    start=e
    if j is None and cause is not None:
      pending.append((s,e,"idle/"+cause))
      continue
    after=launch(j) if j is not None else None
    prev="kernel" if before else "unknown"
    transfers=[kind for _,_,kind in reversed(pending) if kind.startswith("copy/")]
    for lo,hi,kind in pending:
      if kind.startswith("copy/"): prev=transfers.pop()
      i=bisect.bisect_right(cuts,lo)
      while lo<hi and i<len(cuts):
        stop=min(hi,cuts[i])
        out[i][before,after,kind]+=stop-lo
        if submit is not None and kind.startswith("idle/"):
          pair=" -> ".join((x or "unknown").split()[0] for x in (before,after))
          call=api(j) if j is not None else None
          if call is None: submit[i][pair,"unknown"]+=stop-lo
          else:
            left,right=[min(stop,max(lo,t)) for t in call]
            submit[i][pair,"before_api"]+=left-lo
            if fences is not None and left>lo:
              following=transfers[-1] if transfers else "launch"
              fences[i][pair,prev,following,kind]+=left-lo
            submit[i][pair,"inside_api"]+=right-left
            submit[i][pair,"after_api"]+=stop-right
        lo,i=stop,i+1
    pending.clear()
    before=after
    if s>=cuts[-1]: break
  return out


def _boundary_totals(visit):
  """Neighbour submission classes, including unresolved edges at the sample limits."""
  if visit.get("boundaries") is None: return None
  totals=collections.Counter()
  for edge in visit["boundaries"]:
    pair=" -> ".join((edge[k] or "unknown").split()[0] for k in ("before","after"))
    totals[pair]+=edge["ms"]
  wall=math.fsum(v for k,v in visit["roles_ms"].items() if k.startswith("idle/") or k=="[exposed copies]")
  reject_if(not math.isclose(wall,math.fsum(totals.values()),abs_tol=INTERVAL_ATOL),"boundary totals differ from visit")
  return totals
def _visit_edges(rows):
  if not all("_edges" in r for r in rows): return None
  total=collections.Counter()
  for r in rows:
    total.update(r["_edges"])
    wall=math.fsum(v for k,v in r["roles_ms"].items() if k.startswith("idle/") or k=="[exposed copies]")
    reject_if(abs(wall*1e6-sum(r["_edges"].values()))>0.5,"non-kernel boundary wall mismatch")
  return [dict(before=a,after=b,kind=k,ms=n/(1e6*len(rows))) for (a,b,k),n in total.most_common()]


def _chain_wall(ms,pr,omit=()):
  best,back=[],[]
  for i,cost in enumerate(ms):
    if any(j<0 or j>=i for j in pr[i]): raise ValueError("non-topological launch dependencies")
    p=max(pr[i],key=best.__getitem__,default=None)
    best.append((0 if i in omit else cost)+(best[p] if p is not None else 0.0))
    back.append(p)
  i,on=max(range(len(ms)),key=best.__getitem__),set()
  while i is not None: on.add(i); i=back[i]
  return max(best),on


def _schedule_effect(join,program,pos,ms,reads,both):
  """Keep the measured graph, change only named launch costs and recompute the longest path."""
  ring=program["ring_profile"]
  pair=ring["profile"]
  base,test=pair["arms"]
  delta=(base["median_us"]-test["median_us"])/1000
  ids=set(ring["launches"])
  by_id={r["launch"]:r for r in join["unit_rows"]}
  if (not ids or len(ids)!=ring["matched_sites"] or not ids<=by_id.keys() or len(ring["launches"])!=len(ids)
      or not math.isfinite(delta) or join["unjoined"]["launches"] or join["width"]!=program["width"]):
    raise ValueError("incomplete or ambiguous schedule mapping")
  changed=ms.copy()
  for u in ids:
    r=by_id[u]
    native=r["native"]
    if (len(native)!=1 or r["launches"]!=1 or r["ms"]<=delta or not r["ms"]
        or not re.search(r"\b"+re.escape(native[0]["symbol"])+r"\b",base["kernel"])
        or tuple(native[0]["grid"])!=tuple(map(int,re.findall(r"\d+",base["grid"])))):
      raise ValueError(f"unmatched native launch or impossible saving at {u}")
    changed[pos[u]]-=delta
  result=dict(width=join["width"],sites=len(ids),per_site_us=delta*1000,serial_ms=delta*len(ids))
  for key,edges in (("value_ms",reads),("with_reuse_ms",both)):
    before=_chain_wall(ms,edges)[0]
    if not math.isclose(before,join["chain"][key]): raise ValueError("chain baseline not reproduced")
    result[key]=before-_chain_wall(changed,edges)[0]
  return result


def schedule_impact(audit,inputs,prefix=None):
  rows=[]
  for join in inputs:
    if join["schema"]!=PROGRAM_JOIN or join["phase"]!=audit["phase"] or join["phase"]!="decode":
      raise ValueError("expected decode program join")
    rows.append(dict(join["schedule_effect"]) if prefix is None else _prefix_room(join,prefix))
    if rows[-1]["width"]!=join["width"]: raise ValueError("stale width")
  wins=[w for w in audit["windows"] if all(w["trace"]==j["trace"] and w["window"]==j["window"] for j in inputs)]
  if len(wins)!=1 or not wins[0]["trace"] or len({r["width"] for r in rows})!=len(rows): raise ValueError("need one exact trace and distinct widths")
  w=wins[0]
  for r,j in zip(rows,inputs):
    count=sum(v["passes"] for v in w["visits"] if v["width"]==r["width"])
    if not count or count!=j["evaluations"]: raise ValueError("width visit count disagrees with join")
    r["share"]=w["width_mix"][r["width"]]
  metrics=("serial_ms","value_ms","with_reuse_ms") if prefix is None else ("capped_union_ms","transition_proxy_ms")
  weighted={k:math.fsum(r[k]*r["share"] for r in rows) for k in metrics}
  w["schedule_impact"]=dict(widths=rows,covered_share=math.fsum(r["share"] for r in rows),weighted=weighted,
      scope="Separate capture frequencies, equal time per old and new transition, full overlap, no contention. Sensitivity only." if prefix is not None else "Conditional isolated delta transfer, constant other unit costs. Unselected widths unchanged. Not measured step savings.")


def _state_snapshots(rows,rep):
  """Read through a row gather, then overwrite that same storage root. Aliasing is possible, not guaranteed."""
  groups=collections.defaultdict(set)
  for i,r in enumerate(rows):
    writes={r["src"][s][0] for s in r.get("write_src",())}
    if not writes: continue
    for s in r["src"]:
      if not s or not re.fullmatch("n[0-9]+",s[0]): continue
      k=int(s[0][1:])
      if rows[k]["op"]=="GET_ROWS" and rows[k]["src"][0][0] in writes:
        groups[rep[i]].add(rep[k])
  return {k:sorted(v) for k,v in groups.items()}


def _state_wall(tl,indices,evals):
  spans=tb.union(tl.kernels[j][:2] for j in indices)
  others=tb.union([k[:2] for j,k in enumerate(tl.kernels) if j not in indices]+[(c["start_ns"],c["end_ns"]) for c in tl.copies])
  scale=1e6*evals
  return dict(launches=len(indices)/evals,execution_ms=sum(tl.kernels[j][1]-tl.kernels[j][0] for j in indices)/scale,
              union_ms=tb.length(spans)/scale,alone_ms=(tb.length(spans)-tb.meet(spans,others))/scale)


def _pass_concurrency(a,ends,launches,active,copies,key_of):
  """Disjoint kernel and DMA sets, including carry-in. Overlap does not establish dependence."""
  bins=[collections.Counter() for _ in ends]
  if not ends: return bins
  events=[]
  def add(s,e,key):
    s,e=max(a,s),min(e,ends[-1][0])
    if s<e: events.extend(((s,1,key),(e,-1,key)))
  for j,(s,e,*_) in zip(active,launches,strict=True): add(s,e,key_of(j))
  for c in copies: add(c["start_ns"],c["end_ns"],"[DMA]")
  running=collections.Counter()
  i=0
  for t,delta,key in sorted(events+[(t,0,"") for t,_ in ends]):
    if t>a:
      bins[i][tuple(sorted(running.elements()))]+=t-a
      a=t
    if not delta: i+=1
    else:
      running[key]+=delta
      if not running[key]: del running[key]
  return bins


def _leaf_activity(rows):
  """Union per signature and time shared with a different launch. Not additive across signatures."""
  if not all("_concurrent" in x for x in rows): return None
  rules=_cycle_roles()["comparison_leaves"]
  memo={}
  costs=collections.defaultdict(collections.Counter)
  for x in rows:
    for keys,ns in x["_concurrent"].items():
      for key in keys:
        if key not in memo:
          memo[key]={(role,label) for role,patterns in rules.items() if (label:=_leaf_label(patterns,key))!="remaining"}
      hits=set().union(*(memo[key] for key in keys))
      for role in {r for r,_ in hits}:
        group=costs[role,"__union__"]
        group["active_ms"]+=ns
        if len(keys)>1: group["concurrent_ms"]+=ns
        members=[key.partition(" @operand ")[0].partition("|g")[0] for key in keys if all(r!=role for r,_ in memo[key])]
        group["with " + (" + ".join(sorted(members)) or "no outside launch")]+=ns
      for k in hits:
        costs[k]["active_ms"]+=ns
        if len(keys)>1: costs[k]["concurrent_ms"]+=ns
  out={}
  for (role,label),c in costs.items():
    out.setdefault(role,{})[label]={k:c[k]/len(rows)/1e6 for k in c.keys()|{"active_ms","concurrent_ms"}}
    if label!="__union__" and all("_grid_keys" in x for x in rows):
      groups=[[(k,ns) for k,ns in x["_grid_keys"] if (role,label) in memo.get(k,())] for x in rows]
      if all(len(g)==1 for g in groups) and sum(g[0][1] for g in groups)==c["active_ms"]:
        grids=[re.search(r"[|]g([0-9]+x[0-9]+x[0-9]+)$",g[0][0]) for g in groups]
        if all(grids): out[role][label]["blocks_per_pass"]=statistics.mean(math.prod(map(int,g[1].split("x"))) for g in grids)
  return out
def _visit_concurrency(rows):
  if not all("_concurrent" in x for x in rows): return None
  totals=collections.Counter()
  for x in rows:
    for keys,ns in x["_concurrent"].items(): totals[tuple(sorted(k.partition(" @operand ")[0] for k in keys))]+=ns
  reject_if(sum(totals.values())!=sum(round(x["ms"]*1e6) for x in rows),"concurrent sets disagree with visit wall")
  return [dict(active=keys,ms=ns/1e6/len(rows)) for keys,ns in totals.most_common()]


def _state_edges(units,rows,footprints,evals,f,rep,pos,both):
  """Necessary resource and data constraints only. A leaf's producer can be outside the recorded graph."""
  if "refused" in f: return f
  limits=dict(warps=f["max_threads_per_sm"]//f["warp_size"],registers=f["registers_per_sm"],
              shared_bytes=f["shared_mem_per_sm_bytes"],blocks=f["max_blocks_per_sm"])
  by_id={r["launch"]:r for r in units}
  _ancestry = owner_import("boltbeam.search.work_queue", "_ancestry")
  ancestors=_ancestry(both)
  signatures=collections.Counter()
  pairs=[]
  for row in units:
    if not row["implicit_writes"]: continue
    v=row["launch"]
    for u in row["reads"]:
      if u not in by_id or not by_id[u]["implicit_writes"]: continue
      edge=dict(producer=u,consumer=v,inputs={},origins={},cost=[])
      pairs.append(edge)
      slots=collections.defaultdict(list)
      for i,src in enumerate(rows[v].get("src",())):
        if not src: continue
        root=edge["inputs"][i]=src[0]
        if re.fullmatch(r"n[0-9]+",root) and int(root[1:])<len(rep):
          p=edge["origins"][i]=rep[int(root[1:])]
          group="producer" if p==u else "ancestor" if ancestors[pos[u]] & (1<<pos[p]) else "other"
        else: group="external"
        slots[group].append(i)
      edge["sources"]=dict(slots)
      edge["writes"]=rows[v].get("write_src",[])
      for k in (u,v):
        samples=footprints.get(k,{})
        if len(samples)!=1 or sum(samples.values())!=evals or len(by_id[k]["native"])!=1:
          edge["refused"]=f"launch {k}: need one invariant measured block shape per evaluation"; break
        blk,regs,ss,ds=next(iter(samples))
        cost={}
        if not blk or None in (regs,ss,ds) or not blocks_per_sm(math.prod(blk),regs,ss+ds,f,footprint=cost)[0]:
          edge["refused"]=f"launch {k}: missing or invalid block resources"; break
        edge["cost"].append(cost)
      else:
        edge["remaining"]={key:lim-sum(c[key] for c in edge["cost"]) for key,lim in limits.items()}
        edge["over_budget"]=[key for key,n in edge["remaining"].items() if n<0]
        signature=json.dumps([by_id[k]["native"][0]["symbol"] for k in (u,v)]+[slots,edge["writes"],edge["remaining"]],sort_keys=True)
        signatures[signature]+=1
  return dict(limits=limits,pairs=pairs,classified=[dict(count=n,shape=json.loads(s)) for s,n in signatures.items()],scope="One block each. Negative slack excludes same-SM overlap. Nonnegative slack proves neither scheduling nor input safety.")


def _edge_paths(rec,executed,pairs,units):
  """Only direct observed edges. Order-only and unknown ports never certify memory visibility."""
  graphs=collections.defaultdict(set)
  for p,src,dst,update in rec["execs"]:
    if not update and (p,dst) in executed: graphs[p,src].update(executed[p,dst])
  symbols={r["launch"]:r["native"][0]["symbol"] for r in units if len(r["native"])==1}
  inbound=collections.defaultdict(list)
  kinds={(0,0,0):"complete",(1,0,1):"programmatic",(2,0,1):"launch_order"}
  for record in rec["dependencies"]:
    for a,b,*ports in record["edges"]:
      reject_if(a>>32!=b>>32,"CUDA dependency crosses capture graphs")
      key=record["pid"],a>>32
      if key in graphs: inbound[key,b&0xffffffff].append((a&0xffffffff,kinds.get(tuple(ports),"unknown")))
  counts=collections.Counter()
  for key,seen in graphs.items():
    ids=collections.defaultdict(set)
    names={}
    for node,k in seen:
      reject_if(node in names,"ambiguous CUDA node ownership")
      ids[k].add(node); names[node]=symbols.get(k,"unknown")
    for pair in pairs:
      u,v=pair["producer"],pair["consumer"]
      if v not in ids: continue
      if len(ids[u])!=1 or len(ids[v])!=1:
        counts["ambiguous",(),()]+=1; continue
      a,b=next(iter(ids[u])),next(iter(ids[v]))
      direct=[port for n,port in inbound[key,b] if n==a]
      hops=[]; cursor=a
      pending={pair["origins"][i] for i in pair["sources"].get("other",[])}
      while pending:
        if len(inbound[key,cursor])!=1: break
        cursor,port=inbound[key,cursor][0]
        matches=[k for k in pending if ids[k]=={cursor}]
        if len(matches)!=1: break
        pending.remove(matches[0])
        hops.append((names.get(cursor,"unknown"),port))
      if pending: hops.append(("unresolved","unknown"))
      before=tuple(hops)
      sibling=[n for n,port in inbound[key,b] if n!=a and port=="complete"]
      owners=[k for k,ns in ids.items() if len(ns)==1 and ns.issubset(sibling)]
      if direct==["complete"] and not pending and len(owners)==len(sibling)==len(inbound[key,b])-1:
        pair.setdefault("retained",[]).append(sorted(set(owners)|{pair["origins"][i] for i in pair["sources"].get("other",[])}))
      else: pair.setdefault("retained",[]).append(None)
      others=tuple(sorted((names.get(n,"unknown"),port) for n,port in inbound[key,b] if n!=a))
      counts[direct[0] if len(direct)==1 else "unknown",before,others]+=1
  return [dict(edge=e,producer_in=p,other_consumer_in=o,count=n) for (e,p,o),n in counts.items()]


def _release_window(pairs,intervals,evals):
  """Room after sibling and prior inputs finish, capped by the whole consumer. Not a speed forecast."""
  if not pairs or not evals: return {"refused":"no state pairs or evaluations"}
  spans=collections.defaultdict(list)
  slots=positive=0
  for pair in pairs:
    u,v=pair["producer"],pair["consumer"]
    guards=pair.get("retained",[])
    if pair.get("refused") or pair.get("over_budget") or not guards or guards[0] is None or any(g!=guards[0] for g in guards):
      return {"refused":f"unresolved resource or dependency at {u}->{v}"}
    for e in range(1,evals+1):
      ids=[u,v,*guards[0]]
      if any(len(intervals.get(k,{}).get(e,()))!=1 for k in ids): return {"refused":f"missing or repeated member at {u}->{v}, evaluation {e}"}
      (a,b),(s,t),*prior=[intervals[k][e][0] for k in ids]
      if s<b or any(end>s for _,end in prior): return {"refused":f"trace contradicts completion at {u}->{v}, evaluation {e}"}
      ready=max([a]+[end for _,end in prior])
      if ready<b:
        positive+=1
        slots+=b-ready
        spans[e].append((max(ready,b-(t-s)),b))
  return dict(pairs=len(pairs),evaluations=evals,positive=positive,summed_room_ms=slots/evals/1e6,
              capped_union_ms=sum(tb.length(tb.union(x)) for x in spans.values())/evals/1e6,
              scope="Observed overlap window capped by entire consumer duration. Excludes trigger latency, dependencies outside graph and contention. No speed credit.")


def _prefix_room(join,prefix):
  w=join["width"]
  room=join["state_edges"]["release_window"]
  if "refused" in room or room["evaluations"]!=join["evaluations"]: raise ValueError("unresolved release window")
  groups=[g for g in prefix["groups"] if g["ne"][1]==w]
  if prefix["control"]!="rs_rep_n" or len({g["node"] for g in groups})!=1: raise ValueError("need one prefix source per width")
  for g in groups:
    if type(g["value"])!=int or g["value"]<0 or (g["previous_ne"] and g["value"]>g["previous_ne"][1]) or g["count"]!=len(g["captures"]) or g["count"]<1:
      raise ValueError("invalid retained prefix")
  n=sum(g["count"] for g in groups)
  if len({f for g in groups for f in g["captures"]})!=n: raise ValueError("duplicate prefix sample")
  fraction=math.fsum(g["count"]*g["value"]/(w+g["value"]) for g in groups)/n
  cap=room["capped_union_ms"]
  return dict(width=w,captures=n,build=prefix["build"],old_share=fraction,capped_union_ms=cap,transition_proxy_ms=cap*fraction)


def _unit_boundaries(units,members,readers,outs,via,bw,dispatch):
  """One pass over single-reader edges, including state fences. Never count state writes as eliminated."""
  by_id={r["launch"]:r for r in units}
  def symbols(r): return tuple(k["symbol"] for k in r["native"])
  groups=collections.defaultdict(list)
  for a in units:
    u=a["launch"]
    if len(readers.get(u,()))!=1 or a["leaf_writes"] or readers[u][0] not in by_id: continue
    b=by_id[readers[u][0]]
    if a["launches"]!=1 or not b["native"]: continue
    sizes=[via(k) for k in members[u] if k in outs]
    parents=tuple(sorted(symbols(by_id[k]) if k in by_id else ("unknown",) for k in a["reads"]))
    groups[parents,symbols(a),symbols(b),a["fence"],b["fence"]].append((u,b["launch"],sum(sizes) if sizes and None not in sizes else None))
  rows=[]
  for (parents,a,b,x,y),edges in groups.items():
    traffic=None if any(n is None for _,_,n in edges) else 2*sum(n for _,_,n in edges)
    rows.append(dict(parents=parents,producer=a,consumer=b,producer_ms=sum(by_id[i]["ms"] for i,_,_ in edges),fences=[x,y],sites=[[i,j] for i,j,_ in edges],count=len(edges),
                     logical_roundtrip_bytes=traffic,at_bandwidth_ms=None if traffic is None else traffic/(bw*1e6),
                     one_dispatch_ms=len(edges)*dispatch))
  return dict(edges=rows,scope="Single-reader logical output written and read once, one dispatch per site. No state writes removed. Neither observed DRAM traffic nor a savings forecast. Fences require a separate proof.")


def _anchor_spans(events, anchor, markers=None):
  """Partition one pass by completions. No claim about producer causality."""
  if not anchor: return []
  last, members, spans = None, [], []
  for end,name in sorted(events):
    if re.search(anchor,name):
      if last is not None:
        hits=[k for k,p in (markers or {}).items() for m in members if re.search(p,m)]
        spans.append((tuple(members),end-last,hits[0] if len(hits)==1 else "unresolved"))
      last,members=end,[]
    elif last is not None: members.append(name)
  return spans


def _span_means(xs, grouped=False):
  counts,elapsed=collections.Counter(),collections.Counter()
  launches=collections.Counter()
  for x in xs:
    for names,ns,group in x.get("_spans",()):
      launches[group if grouped else names] += len(names) + 1  # includes the closing read
      if grouped: names=group
      counts[names]+=1
      elapsed[names]+=ns
  return [{"region" if grouped else "completions":k,"count":counts[k],"per_pass":counts[k]/len(xs),"launches_per_pass":launches[k]/len(xs),"ms_per_pass":v/1e6/len(xs)} for k,v in elapsed.most_common()]


def _anchor_sequence(xs):
  spans=[x.get("_spans",[]) for x in xs]
  if not spans[0] or len({tuple(s[2] for s in row) for row in spans})!=1: return []
  pattern=re.compile(_cycle_roles()["span_side_work"])
  def parts(i,field):
    if any(len(x.get(field,()))!=len(spans[0]) for x in xs): return None
    rows=[x[field][i] for x in xs]
    return {k:statistics.mean(r.get(k,0) for r in rows)/1e6 for k in sorted(set().union(*rows))}
  return [dict(region=col[0][2],parts_ms=parts(i,"_inside"),symbols_ms=parts(i,"_inner_keys"),window=_window_mean([x["_windows"][i] for x in xs]) if all(x.get("_windows") for x in xs) else None,ms=statistics.mean(s[1] for s in col)/1e6,
               side_hits=sum(any(pattern.search(n) for n in s[0]) for s in col)) for i,col in enumerate(zip(*spans))]


def _region_wall(cells,weights):
  """Match every ordinal before pooling. Isolate slots with side work in either arm."""
  runs=[m[k].get("anchor_sequence",[]) for m in cells for k in ("a","b")]
  if not runs or not runs[0] or len({tuple(s["region"] for s in r) for r in runs})!=1:
    return dict(unknown="missing or inconsistent read sequence")
  labels=[s["region"]+(" + side work" if any(r[i]["side_hits"] for r in runs) else "") for i,s in enumerate(runs[0])]
  if any(s["region"]=="unresolved" for s in runs[0]): return dict(unknown="ambiguous span")
  def cost(k):
    t=collections.Counter()
    for m,w in zip(cells,weights):
      row=m[k]
      for label,s in zip(labels,row["anchor_sequence"]): t[label]+=w*s["ms"]
      rest=row["wall_ms"]-math.fsum(s["ms"] for s in row["anchor_sequence"])
      if rest < -1e-8: raise ValueError("anchor intervals exceed pass wall")
      t["outside anchors"]+=w*rest
    return t
  a,b=cost("a"),cost("b")
  result=[dict(region=k,count=labels.count(k),a_ms=a[k],b_ms=b[k],delta_ms=b[k]-a[k]) for k in a]
  for row in result:
    for field,dest in (("parts_ms","parts"),("symbols_ms","symbols")):
      if row["count"] and all(s.get(field) for r in runs for s in r):
        sides=[]
        for side in ("a","b"):
          acc=collections.Counter()
          for m,w in zip(cells,weights):
            for label,s in zip(labels,m[side]["anchor_sequence"]):
              if label!=row["region"]: continue
              if not math.isclose(math.fsum(s[field].values()),s["ms"],abs_tol=PARTITION_ATOL): raise ValueError("inside time mismatch")
              acc.update({k:w*v for k,v in s[field].items()})
          sides.append(acc)
        x,y=sides
        row[dest]=[{"role" if dest=="parts" else "symbol":r,"a_ms":x[r],"b_ms":y[r],"delta_ms":y[r]-x[r]} for r in sorted(x.keys()|y.keys(),key=lambda r:(x[r]-y[r],r))]
    arms=[[ (w,s.get("window")) for m,w in zip(cells,weights) for label,s in zip(labels,m[k]["anchor_sequence"]) if label==row["region"]] for k in ("a","b")]
    if all(arms) and all(v for arm in arms for w,v in arm):
      totals=[{p:math.fsum(w*v[p] for w,v in arm) for p in ("before","inside","after")} for arm in arms]
      row["window_ms"]={p:dict(a=x,b=totals[1][p],delta=totals[1][p]-x) for p,x in totals[0].items()}
      if all("both" in v for arm in arms for _,v in arm):
        row["product_ms"]={}
        for p in ("first_only","last_only","both","neither","pre_boundary"):
          x,y=(math.fsum(w*v[p] for w,v in arm) for arm in arms)
          row["product_ms"][p]=dict(a=x,b=y,delta=y-x)
        for k in ("a","b"):
          if not math.isclose(sum(v[k] for p,v in row["product_ms"].items() if p!="pre_boundary"),row["window_ms"]["inside"][k],abs_tol=INTERVAL_ATOL):
            raise ValueError("product intervals do not reconcile")
  if all(m[k].get("outside_ms") for m in cells for k in ("a","b")):
    parts=[]
    for side,total in zip(("a","b"),(a,b)):
      times=collections.Counter()
      for m,w in zip(cells,weights):
        times.update({r:v*w for r,v in m[side]["outside_ms"].items()})
      if not math.isclose(sum(times.values()),total["outside anchors"],abs_tol=PARTITION_ATOL): raise ValueError("outside time mismatch")
      parts.append(times)
    x,y=parts
    result[-1]["parts"]=[dict(role=r,a_ms=x[r],b_ms=y[r],delta_ms=y[r]-x[r]) for r in sorted(x.keys()|y.keys(),key=lambda r:(x[r]-y[r],r))]
  return result


def _outside(events,mark,ordered,roles,key_of,start,end,inside=None,inner_keys=None,*,interior_only=False):
  if not mark.get("anchor"): return None
  edges=[t for t,name in events if re.search(mark["anchor"],name)]
  if len(edges)<2 or not start<=min(edges)<=max(edges)<=end: return None
  totals=collections.Counter()
  def charge(l,h,by_key=False):
    part=collections.Counter()
    cursor=l
    i=max(0,bisect.bisect_right(ordered,l,key=lambda x:x[0])-1)
    while i<len(ordered) and ordered[i][0]<h:
      s,e,(cause,j)=ordered[i]
      i+=1
      ns=min(e,h)-max(s,l)
      if ns<=0: continue
      split={"idle/"+cause:1} if j is None else {key_of(j):1} if by_key else {"sampler":1} if re.search(mark["key"],key_of(j)) else roles(j)
      for k,v in split.items(): part[k]+=ns*v/sum(split.values())
      cursor+=ns
    if cursor>h: raise ValueError("overlapping outside intervals")
    part["copies"]+=h-cursor
    return part
  if inside is not None and edges==sorted(edges): inside.extend(charge(l,h) for l,h in zip(edges,edges[1:]))
  if inner_keys is not None and edges==sorted(edges): inner_keys.extend(charge(l,h,True) for l,h in zip(edges,edges[1:]))
  if interior_only: return
  for label,l,h in (("before",start,min(edges)),("after",max(edges),end)):
    totals.update({label+"/"+k:v for k,v in charge(l,h).items()})
  return totals


def _outside_mean(xs):
  t=collections.Counter()
  for x in xs:
    if x.get("_outside") is None: return {}
    t.update(x["_outside"])
  return {k:v/len(xs)/1e6 for k,v in t.items()}


def _request_counters(text,t,engine):
  """Difference consecutive server snapshots. Inclusive host scopes are not idle attribution."""
  pattern=(_adapter_row(engine,"request_log") or {}).get("eval_time")
  if not text or not pattern: return {"unknown":"no server log or eval pattern"}
  steps=r"host step: verifies (\d+), drafter output -> verify submit ([\d.]+) us .*?, submit ([\d.]+) us, sync ([\d.]+) us, catch-up submit ([\d.]+) us \((\d+) submits\); accept ([\d.]+) us, token output ([\d.]+) us \((\d+) verify results\)"
  split=r"host accept split: sample ([\d.]+) us, speculative accept ([\d.]+) us, memory ([\d.]+) us, early draft launch ([\d.]+) us \((\d+) verify results\)"
  rows=[]
  for line in text.splitlines():
    if m:=re.search(pattern,line):
      if m["prompt"]: rows.append([m["task"],int(m["tokens"]),None,None,None,None,None])
      elif rows and rows[-1][0]==m["task"]: rows[-1][2]=int(m["tokens"])
    if not rows: continue
    if m:=re.search(r"host early launch split: prompt copy ([\d.]+) us, draft launch ([\d.]+) us [(](\d+) early launches[)]",line):
      if rows[-1][6] is not None: return {"unknown":"duplicate early launch snapshot"}
      rows[-1][6]=list(map(float,m.groups()))
    for i,p in enumerate((steps,split),3):
      if m:=re.search(p,line):
        if rows[-1][i] is not None: return {"unknown":"duplicate host snapshot"}
        rows[-1][i]=list(map(float,m.groups()))
        if i==3 and (y:=re.search(r"yield wait ([\d.]+) us x ([\d.]+) a submit",line)):
          rows[-1][5]=tuple(map(float,y.groups()))
  hits=[i for i,r in enumerate(rows) if r[1:3]==[t.get("prompt_n"),t.get("predicted_n",t.get("tokens"))]]
  if len(hits)!=1 or not hits[0]: return {"unknown":"need unique request and previous snapshot"}
  a,b=rows[hits[0]-1:hits[0]+1]
  if any(not r[3] or not r[4] or r[3][-1]!=r[4][-1] for r in (a,b)): return {"unknown":"missing or inconsistent host counters"}
  out={"task":b[0],"inclusive_us":{}}
  if a[6] and b[6]:
    u,v=a[6][2],b[6][2]
    if v<u: return {"unknown":"early launch counters reset"}
    if v>u:
      out["early_count"]=int(v-u)
      out["early_rounding_us"]=.05*(v+u)/(v-u)
      for j,k in enumerate(("prompt_copy","draft_launch")):
        out["inclusive_us"][k]=(b[6][j]*v-a[6][j]*u)/(v-u)
  if a[5] and b[5] and b[3][5]>a[3][5]:
    def total(r,sign):
      us,rate=r[5]
      return r[3][5]*max(0,us+sign*.05)*max(0,rate+sign*.005)
    out["queue_us_per_submit"]=[(total(b,s)-total(a,-s))/(b[3][5]-a[3][5]) for s in (-1,0,1)]
  for key,i,names in (("verify",0,{"ready_to_submit":1}),("submit",5,{"submit":2,"sync":3,"catchup":4}),
                      ("result",8,{"accept":6,"output":7,"sample":9,"spec_accept":10,"memory":11,"early_launch":12})):
    u,v=a[3][i],b[3][i]
    if v<u: return {"unknown":"host counters reset"}
    out[key+"_count"]=int(v-u)
    if v>u:
      out[key+"_rounding_us"]=0.05*(v+u)/(v-u)
      for name,j in names.items():
        out["inclusive_us"][name]=((b[3]+b[4])[j]*v-(a[3]+a[4])[j]*u)/(v-u)
  return out


def _input_branches(inputs,units,reads,both,movable,ms):
  """Independent contiguous work after a read. Never move a fence or assume the external input is ready."""
  if isinstance(inputs,dict): return inputs
  result=[]
  for t in inputs:
    if len(t["first"])!=1 or t["writes"] or t["unobserved"]: continue
    i=units.index(t["first"][0])
    if i not in movable or reads[i]: continue
    branch={i}
    for j in range(i+1,len(units)):
      if j not in movable or not reads[j] or not set(reads[j])<=branch: break
      branch.add(j)
    if len(branch)<2: continue
    deps=set().union(*(both[j] for j in branch))-branch
    stop=next((j for j in range(max(branch)+1,len(units)) if branch.intersection(both[j])),None)
    if stop is None: continue
    result.append(dict(graph=t["graph"],input=t["name"],members=[units[j] for j in sorted(branch)],
      release_after=[units[j] for j in sorted(deps)],join_before=units[stop],
      prior_slots=[units[j] for j in range(max(deps,default=-1)+1,i) if j in movable],
      following_slots=[units[j] for j in range(max(branch)+1,stop) if j in movable],
      exclusive_ms=math.fsum(ms[j] for j in branch),
      unknown="external readiness, fence ordering, stream resources and realized overlap"))
  return result


def _branch_exposure(branch,units,deps,intervals,waits,n):
  """Optimistic cover by pulling independent work forward. Never credit already overlapped work."""
  i=units.index(branch["members"][0])
  if not i or not n: return {"refused":"no preceding group or evaluations"}
  prev=units[i-1]
  legal=set(range(i-1))
  slots=set()
  for k in branch["following_slots"]:
    j=units.index(k)
    if set(deps[j])<=legal:
      legal.add(j)
      slots.add(k)
  totals=collections.Counter()
  for e in range(1,n+1):
    span=waits.get((prev,e),())
    if len(span)!=1: return {"refused":f"ambiguous adjacent wait at evaluation {e}"}
    a,b=span[0]
    if b<=a or any(not intervals.get(k,{}).get(e) for k in slots.union(branch["members"])):
      return {"refused":f"incomplete timing at evaluation {e}"}
    if any(waits.get((k,e)) for k in slots): return {"refused":"nested wait"}
    other=[]; later=[]
    for k,rows in intervals.items():
      for x,y in rows.get(e,()):
        if k==prev and (x,y)==(a,b): continue
        if k in slots and x>=b: later.append((x,y))
        else: other.append((x,y))
    busy=tb.union(other)
    alone=b-a-tb.meet([(a,b)],busy)
    after=tb.union(later)
    free=tb.length(after)-tb.meet(after,busy)
    totals.update(wait=b-a,exposed=alone,following=free,cover=min(alone,free))
  return dict(evaluations=n,slots=sorted(slots),scope="Selected graph only. Adjacent wait association needs source confirmation. Optimistic, no speed credit.",
              **{k+"_ms":v/n/1e6 for k,v in totals.items()})


def _span_windows(events,anchor,spans,patterns):
  """Clip elapsed windows to completion boundaries. Includes concurrent work and gaps."""
  if not spans or not anchor or not patterns: return []
  edges=sorted(e for _,e,k in events if re.search(anchor,k))
  if len(edges)!=len(spans)+1: return []
  out=[]
  for lo,hi,(_,_,region) in zip(edges,edges[1:],spans):
    out.append(None)
    if region not in patterns: continue
    start,stop,*mode=patterns[region]
    if mode and (mode[:2]!=["completion","last"] or len(mode)>3): raise ValueError("unknown span boundary mode")
    hits=sorted((e,s,k) for s,e,k in events if lo<e<=hi)
    first=[e if mode else s for e,s,k in hits if re.search(start,k)]
    products=[x for x in hits if re.search(stop,x[2])]
    last=[x[0] for x in products]
    if mode:
      if len(first)!=1 or (len(mode)==3 and len(last)!=mode[2]): continue
      last=last[-1:]
    if first and len(last)==1 and max(lo,min(first))<last[0] and all(e<=last[0] for e,s,k in hits if re.search(start,k)):
      a,b=max(lo,min(first)),last[0]
      out[-1]=dict(before=(a-lo)/1e6,inside=(b-a)/1e6,after=(hi-b)/1e6)

      if mode and len(mode)==3 and mode[2]==2:
        (e1,s1,_),(e2,s2,_)=products
        first_ns=max(0,e1-max(a,s1))
        second_ns=b-max(a,s2)
        both=max(0,e1-max(a,s1,s2))
        neither=b-a-first_ns-second_ns+both
        out[-1].update(first_only=(first_ns-both)/1e6,last_only=(second_ns-both)/1e6,
                       both=both/1e6,neither=neither/1e6,
                       pre_boundary=sum(max(0,min(e,a)-s) for e,s,_ in products)/1e6)
  return out


def _window_mean(rows):
  if rows and all(rows): return {k:statistics.fmean(x[k] for x in rows) for k in rows[0]}


def _whole_regions(rows,bindings):
  """Return disjoint wall accounting including work relocated across the anchor boundary."""
  if not isinstance(rows,list): return {"unknown":"no matched regions"}
  outer=[r for r in rows if r["region"]=="outside anchors"]
  if len(outer)!=1 or not outer[0].get("parts"): return {"unknown":"outside split unavailable"}
  out=[]
  assigned=set()
  for region,roles in bindings.items():
    if assigned.intersection(roles): raise ValueError("outside role assigned twice")
    assigned.update(roles)
    inside=[r for r in rows if r["region"] in (region,region+" + side work")]
    if not inside: continue
    outside=[r for r in outer[0]["parts"] if r["role"].partition("/")[2] in roles]
    if not outside:
      out.append(dict(region=region,unknown="outside role not observed"))
      continue
    a,b=[math.fsum(r[k] for r in inside+outside) for k in ("a_ms","b_ms")]
    out.append(dict(region=region,a_ms=a,b_ms=b,delta_ms=b-a,
                    external_delta_ms=math.fsum(r["delta_ms"] for r in outside),
                    locations=[r["role"] for r in outside],
                    scope="Includes side positions and outside role charges. Alternative grouping, not additive to region wall."))
  return out


def _handoff_pairs(left, right):
  """Pair waits independently of host sampling, which misses already finished reads."""
  def index(rows):
    out={}
    for row in rows:
      key=tuple(row.get(k) for k in ("turn","position","width"))
      if None in key: continue
      hs=row.get("handoffs",[])
      out[key]=dict(hs[0],pass_ms=row.get("ms")) if key not in out and len(hs)==1 and "wait_alone_ms" in hs[0] else None
    return out
  a,b=map(index,(left,right))
  pairs=[(a[k],b[k]) for k in sorted(a.keys() & b.keys()) if a[k] and b[k]]
  if not pairs: return None
  def means(xs,keys):
    return {k:[statistics.mean(h[i][k] for h in xs) for i in (0,1)] for k in keys} if xs else {}
  reads=[(x["host_read"],y["host_read"]) for x,y in pairs if "host_read" in x and "host_read" in y]
  same=[r for r in reads if all(r[0][k]==r[1][k] for k in ("rows","first_page_absent"))]
  whole=means(pairs,["pass_ms"]) if all(h["pass_ms"] is not None for p in pairs for h in p) else {}
  return dict(pairs=len(pairs),**whole,**means(pairs,["wait_alone_ms"]),both_observed=len(reads),same_counts=len(same),
              observed=means(same,["lead_ms","gather_ms","absent_ms","resident_ms","tail_ms"]),
              scope="A,B by turn, position and width. Check reply identity separately. Equal page counts need not mean equal pages. Host observations require overlap in both arms.")


def _grid_split(c,delta):
  """One grid per pass. Normalize by B cost per block, without assuming equal work per block."""
  a,b=c["a_active_ms"],c["b_active_ms"]
  scaled=b*c["a_blocks"]/c["b_blocks"]
  return dict(count_ms=b-scaled,rate_ms=scaled-a,allocation_ms=delta-(b-a),
              basis="B active time at A grid size. Check equal tile semantics before interpreting.")


def _indexed_schedule(program,rep,trace,evals):
  """Observed launch chronology only. Do not turn timing into a device dependency proof."""
  sites=[]
  for w in program["indexed_windows"]:
    site={"consumer":w["consumer"]}
    sites.append(site)
    if w.get("refused") or w.get("buffer_checks")!=len(program["graphs"]):
      site["refused"]=w.get("refused") or "missing graph checks"
      continue
    src,gate,other,act,down=[rep[j] for j in (w["index_producer"],*w["products"],w["activation"],w["consumer"])]
    if not gate==other==act or len({src,gate,down})!=3:
      site["refused"]="expected fused product pair and distinct selector and consumer"
      continue
    leads=[]
    for n in range(1,evals+1):
      seq=[x for j in (src,gate,down) for x in sorted(trace.get((j,n),()))]
      if [x[2] for x in seq]!=["router/top-k","activation quantize","expert matmuls","activation quantize","expert matmuls"]:
        site["refused"]="unexpected physical launch sequence"
        break
      if len({x[3] for x in seq})!=1 or seq[0][3] is None or seq!=sorted(seq):
        site["refused"]="stream or start order differs"
        break
      router,_,up,q,d=seq
      leads.append((d[0]-router[1],max(0,q[1]-d[0]),max(0,up[1]-d[0]),max(0,q[1]-up[0])))
    else:
      site.update(samples=len(leads),min_selector_lead_us=min(v[0] for v in leads)/1e3)
      for i,k in enumerate(("quant_tail_ms","product_tail_ms","earlier_release_span_ms"),1):
        site[k]=statistics.mean(v[i] for v in leads)/1e6
  totals={k:math.fsum(s[k] for s in sites) for k in ("quant_tail_ms","product_tail_ms","earlier_release_span_ms")} if all("samples" in s for s in sites) else None
  return dict(sites=sites,complete=sum("samples" in s for s in sites),sum_per_pass=totals,
              scope="Observed intervals, overlapping and non-additive. No proof of ordering, scratch safety or useful work.")


def _transfer_sensitivity(result,doc,path,joins=()):
  """Price independent counterfactuals. No forecast or verdict is created."""
  raw=pathlib.Path(path).read_bytes()
  replay=json.loads(raw)
  reject_if(not isinstance(replay,dict) or not replay.get("blocks") or len(replay.get("sources",[]))!=2,
            "need step-identity --compare-steps replay")
  target=json.loads(pathlib.Path(doc["b"]).read_bytes())
  trace=json.loads(pathlib.Path(target["session"]).read_bytes())
  inputs=trace["inputs"]
  matches=[k for k,e,s in zip(("a","b"),replay["engines"],replay["sources"])
           if e in target["engine"] and s.rpartition("@")[2]==target["arm"]]
  reject_if(len(matches)!=1 or not replay.get("session") or inputs["session"]["sha256"]!=replay["session"] or
            not replay.get("power_w") or trace.get("power_cap_w")!=replay["power_w"] or inputs.get("power_cap_w") not in (None,replay["power_w"]) or target["phase"]!="decode",
            "need one matching decode engine, arm, session and power cap")
  runs=[r[matches[0]] for r in replay["blocks"]]
  from boltbeam.workflow.step_identity import workload_key
  from boltbeam.workflow.session_ab import attribution_runs
  traces=[a for a in attribution_runs(trace,target["arm"]) if a.get("attribution")]
  reject_if(not traces,"missing trace attribution arm")
  for a in traces:
    reject_if(a.get("gate",{}).get("power_limit_w")!=replay["power_w"] or a.get("power_limit_end_w")!=replay["power_w"],"trace power cap unverified")
    keys=[workload_key(t) for t in a["turns"]]
    reject_if(not keys or None in keys or any(r.get("workload_keys")!=keys for r in runs),
              "trace/replay reply or draft counts differ or missing; regenerate --compare-steps")
  t,n=runs[0]["tokens"],runs[0]["steps"]
  reject_if(t<=0 or n<=0 or any(r["excluded"] or (r["tokens"],r["steps"])!=(t,n) or not 0<r["ms_per_step"]<math.inf for r in runs),
            "need stable replay counts with no exclusions")
  ms=statistics.median(r["ms_per_step"] for r in runs)
  base=1000*t/n/ms
  def price(row,gap):
    if gap is not None and 0<gap<ms:
      rate=1000*t/n/(ms-gap)
      row["conditional_replay"]=dict(tok_s=rate,delta_tok_s=rate-base)
  rules=_cycle_roles()["transfer_questions"]
  work=result["work"]
  peer="b" if matches[0]=="a" else "a"
  def parity(block):
    own,ref=block[matches[0]],block[peer]
    target_time=1000*own["tok_per_step"]/ref["tok_s"]
    return dict(reference_tok_s=ref["tok_s"],at_reference_time_tok_s=1000*own["tok_per_step"]/ref["ms_per_step"],
                required_ms_step=target_time,extra_ms_beyond_time_parity=ref["ms_per_step"]-target_time,
                step_residuals=ref.get("step_residuals",[]))
  if all(peer in block for block in replay["blocks"]):
    work["replay_parity"]=[parity(block) for block in replay["blocks"]]
  work["scenario"]=dict(sha256=sha256_hex(raw),arm=target["arm"],ms_step=ms,tokens_step=t/n,tok_s=base,
    assumption="Apply each traced difference alone to every replay step at fixed yield. Window mix can differ. Never additive or a forecast.")
  for w in doc["windows"]:
    leaves=w["width_contrast"]["steady_wall"].get("leaf_delta_ms",[])
    partition=w["width_contrast"]["steady_wall"].get("step_partition")
    if partition and "ranked" in partition and "replay_parity" in work:
      work.setdefault("parity_budget",{})[w["window"]]=_parity_budget(partition,replay["blocks"],matches[0],peer)
      work.setdefault("category_targets",{})[w["window"]]=_category_targets(partition,ms,t/n)
    for q in work["investigation"][w["window"]]:
      price(q,q["difference_ms"])
      for edge in q.get("same_cost_by_transition",[]):
        price(edge,edge["delta_ms"])
        split=w["width_contrast"]["steady_wall"].get("idle_submission_ms")
        if split:
          edge["chronology"]=_price_submission(split,edge)
          price(edge["chronology"],edge["chronology"]["idle_delta_ms"])
          spans=w["width_contrast"]["steady_wall"].get("before_api_ms",{}).get("b",[])
          if spans:
            stages=edge["chronology"]["our_pre_submit"]=[dict(x) for x in spans if x["edge"]==edge["owner"]]
            reject_if(abs(sum(x["ms"] for x in stages)-split["b"].get(edge["owner"],{}).get("before_api",0))>1e-8,"pre-submit span mismatch")
            for x in stages: price(x,x["ms"])
      rule=rules.get(q["owner"],{})
      missing=[p for p in q.get("components",[]) if p["role"].startswith("unbound ")]
      if missing:
        q["missing_bindings"]={side:math.fsum(p[side] for p in missing) for side in ("a_ms","b_ms")}
        q["action"]="bind matrix inputs to the matching graph before attributing the region gap to an operation"
      q["fix_to_test"]=rule.get("test","Identify the owner of unmatched launches before proposing a change")
      if missing: q["deferred_hypothesis"]=q.pop("fix_to_test")
      for leaf in leaves:
        if leaf["role"]==rule.get("role"):
          item={k:leaf.get(k) for k in ("label","a_ms","b_ms","delta_ms")}
          price(item,item["delta_ms"])
          q.setdefault("operation_context",[]).append(item)
          if leaf.get("a_ms") is None and leaf.get("delta_ms") is None and leaf.get("b_ms"):
            sensitivity={}
            price(sensitivity,leaf["b_ms"])
            if sensitivity:
              item["remove_all_at_zero_cost"]=sensitivity["conditional_replay"]
  if joins:
    branch_exposure = owner_import("boltbeam.search.work_queue", "branch_exposure")
    reports=[json.loads(pathlib.Path(j).read_bytes()) for j in joins]
    capture=reports.pop() if reports and "arms" in reports[-1] else None
    for report in reports:
      keys={r["launch"]:r["key"] for r in report["unit_rows"]}
      report["rejoin_groups"]=_rejoin_groups(report["rejoins"],keys.__getitem__)
    work["branch_exposure"]=branch_exposure(target,reports)
    bindings={}
    traffic=work["indexed_traffic"]=[]
    for r in reports:
      if r.get("indexed_schedule"):
        registry={}
        traffic.append(dict(window=r["window"],**indexed_traffic_from_join(r,registry if capture else None)))
        bindings[r["width"]]=registry
    if capture:
      work["route_reuse"]=_route_reuse(pathlib.Path(joins[-1]),capture,target,bindings,traffic)
      reuse=work["route_reuse"]
      reuse["replay_basis"]=dict(ms_per_step=ms,tokens_per_step=t/n)
      for key in ("logical_repeat_ms","optimistic_saving_ms"):
        scenario={}
        price(scenario,reuse[key])
        reuse[key+"_scenario"]=scenario
      gaps=[q["difference_ms"] for q in work["investigation"][target["windows"][0]["window"]] if q["owner"]=="experts"]
      if len(gaps)==1 and reuse["exclusive_ms"]>gaps[0]:
        reuse["family_gap_ms"]=gaps[0]
        reuse["match_family_gap_gbs"]=reuse["unique_mb"]/(reuse["exclusive_ms"]-gaps[0])
    for rows in work["branch_exposure"].values():
      for item in rows:
        if item.get("direct_step_gain_ms")==0:
          item["conditional_replay"]=dict(tok_s=base,delta_tok_s=0.0)
          continue
        price(item,item.get("ideal_extra_overlap_ms"))
        initial={}
        price(initial,item.get("initial_overlap_budget_ms"))
        if initial: item["initial_overlap_replay"]=initial["conditional_replay"]


def indexed_traffic_from_join(report,bindings=None):
  indexed_traffic = owner_import("boltbeam.search.work_queue", "indexed_traffic")
  return indexed_traffic(json.loads(pathlib.Path(report["program"]).read_bytes()),report,bindings)


def _route_reuse(path,capture,target,bindings,traffic):
  import struct
  from boltbeam.workflow.routing import distinct
  trace=json.loads(pathlib.Path(target["session"]).read_bytes())
  ref,=[a for a in trace["arms"] if a["name"]==target["arm"]]
  arm,=capture["arms"]
  def identity(a):
    return a["binary"]["sha256"],[[r[k] for k in ("i","prompt_tokens","sha256","draft_n","draft_accepted")] for r in a["turns"]]
  reject_if(trace["inputs"]["session"]["sha256"]!=capture["inputs"]["session"]["sha256"] or identity(arm)!=identity(ref),
            "route session, binary or turn mismatch")
  window,=target["windows"]
  seq=[p["width"] for p in window["cycle"]["passes"]["timeline"]]
  reject_if(not seq or set(seq)!=set(bindings) or len(traffic)!=len(bindings) or
            any(r["window"]!=window["window"] for r in traffic),"route width coverage mismatch")
  root,=(path.parent/"captures").glob("*/turn-*")
  reject_if(root.name!=f'turn-{arm["turns"][-1]["i"]}',"wrong capture turn")
  rows={r["width"]:r for r in traffic}
  seen=set()
  visits={}
  prefix={}
  files=list(root.glob("node.*.json"))
  names=set(bindings[seq[0]])
  reject_if(not names or any(set(b)!=names for b in bindings.values()),"inconsistent layer coverage")
  offset,rem=divmod(len(files),len(names))
  offset-=len(seq)
  reject_if(rem or offset not in (0,1),"unexpected route count")
  for f in root.glob("node.*.json"):
    c=json.loads(f.read_bytes())
    name,i=c["name"],c["ordinal"]
    t=c["src"][0]["ne"][1]
    if offset and i==0:
      reject_if(name not in names or name in prefix or c["label"]!=root.name,"unexpected leading route")
      prefix[name]=t
      continue
    i-=offset
    reject_if(i<0 or t not in bindings or name not in bindings[t] or (i,name) in seen or
              visits.setdefault(i,t)!=t or c["label"]!=root.name,"unexpected route visit")
    seen.add((i,name))
    p,k,e,size=bindings[t][name]
    out=c["out"]
    params=struct.pack("<16i",*c["op_params"]).hex().rstrip("0")
    reject_if(c["op"]!=p["op"] or params!=p["params"].rstrip("0") or c["src"][1]["name"]!=p["src"][1][0][2:] or
              c["src"][1]["ne"][1]!=e or out["type"]!="i32" or out["ne"]!=p["ne"] or out["nb"][0]!=4 or
              out["view_offs"] or out["file"]!=f.stem+".out.bin","route layout mismatch")
    raw=(root/out["file"]).read_bytes()
    reject_if(len(raw)!=out["bytes"] or len(raw)!=4*p["ne"][0],"truncated routing plane")
    pairs=struct.unpack_from(f"<{k*t}i",raw)
    unique=distinct(pairs,k,t,e)
    count=len(unique)
    if i<len(seq):
      r=rows[t]
      histogram=r.setdefault("group_sizes",[0]*t)
      for expert in unique: histogram[pairs.count(expert)-1]+=1
      # One channel block spans the same selected rank across tokens.
      by_rank=collections.Counter((j%k,x) for j,x in enumerate(pairs))
      rank_hist=r.setdefault("rank_group_sizes",[0]*t)
      for n in by_rank.values(): rank_hist[n-1]+=1
      rank_groups=len(by_rank)
      r["same_rank_bytes"]=r.get("same_rank_bytes",0)+(k*t-rank_groups)*size
      r["cross_rank_bytes"]=r.get("cross_rank_bytes",0)+(rank_groups-count)*size
      for key,value in dict(calls=1,pairs=k*t,unique=count,unique_bytes=count*size).items():
        r[key]=r.get(key,0)+value
  reject_if(sorted(visits)!=list(range(len(visits))) or len(visits)!=len(seq) or len(prefix)!=offset*len(names) or
            [visits[i] for i in range(len(seq))]!=seq or len(seen)!=sum(len(bindings[t]) for t in visits.values()),
            "incomplete route coverage or width order mismatch")
  for t,r in rows.items():
    r["distinct_per_call"]=r["unique"]/r["calls"]
    r["repeat_fraction"]=1-r["unique"]/r["pairs"]
    r["logical_repeat_ms"]=(r["all_pairs_bytes"]-r["unique_bytes"]/seq.count(t))/(1e6*r["bandwidth_gbs"])
    for scope in ("same_rank","cross_rank"):
      r[scope+"_ms"]=r[scope+"_bytes"]/(seq.count(t)*1e6*r["bandwidth_gbs"])
    r["unique_mb"]=r["unique_bytes"]/seq.count(t)/1e6
    r["break_even_gbs"]=r["unique_mb"]/r["exclusive_ms"]
    r["optimistic_saving_ms"]=min(r["logical_repeat_ms"],max(0,r["exclusive_ms"]-r["unique_mb"]/r["bandwidth_gbs"]))
    r["scope"]="Logical weight bytes only. Actual cache and DRAM traffic unknown."
  agg={key:statistics.mean(rows[t][key] for t in seq) for key in ("unique_mb","exclusive_ms","optimistic_saving_ms","same_rank_ms","cross_rank_ms")}
  return dict(**agg,break_even_gbs=agg["unique_mb"]/agg["exclusive_ms"],source=str(path),visits=len(visits),matched_steps=len(seq),excluded_prefix=prefix,
              captures=len(seen),logical_repeat_ms=statistics.mean(rows[t]["logical_repeat_ms"] for t in seq),
              scope="Sensitivity only if repeated bytes cost full DRAM service. Check actual traffic before building.")


def _launch_intervals(tl):
  calls=collections.defaultdict(list)
  for (s,e,_),thread,corr in zip(tl.calls,tl.call_threads,tl.call_correlations):
    if thread is not None and corr: calls[(thread>>24)&0xffffff,corr].append((s,e))
  def resolve(j):
    if j>=min(len(tl.kernel_pids),len(tl.kernel_correlations)): return None
    hits=calls.get((tl.kernel_pids[j],tl.kernel_correlations[j]),())
    if len(hits)==1 and hits[0][0]<=tl.kernels[j][0]: return hits[0]
  return resolve


def _submit_mean(rows):
  if not all("_submit" in row for row in rows): return None
  out=collections.defaultdict(collections.Counter)
  for row in rows:
    idle=sum(v for k,v in row["roles_ms"].items() if k.startswith("idle/"))
    reject_if(abs(idle*1e6-sum(row["_submit"].values()))>0.5,"launch split differs from idle time")
    for (edge,part),ns in row["_submit"].items(): out[edge][part]+=ns/(len(rows)*1e6)
  return dict(out)


def _price_submission(split,edge):
  """Net signed phases before assigning any opportunity. Negative offsets matter."""
  parts=[]
  for side in ("a","b"):
    phases=split[side].get(edge["owner"],{})
    total=sum(phases.values())
    idle=sum(p[side+"_ms"] for p in edge["parts"] if p["role"].startswith("idle/"))
    reject_if(abs(total-idle)>1e-8,"submission phases differ from transition idle")
    parts.append(phases)
  a,b=parts
  delta={k:b.get(k,0)-a.get(k,0) for k in sorted(set(a)|set(b))}
  return dict(delta_ms=delta,idle_delta_ms=sum(delta.values()),other_delta_ms=edge["delta_ms"]-sum(delta.values()),
              scope="Next launch API chronology. Copies separate. No proof of input readiness or recoverable time.")


def _fence_rows(cost):
  return [dict(edge=edge,prev=a,following=b,kind=kind,ms=value) for (edge,a,b,kind),value in cost.most_common()]


def _fence_mean(rows):
  if not all("_fences" in r for r in rows): return None
  out=collections.Counter()
  for r in rows:
    expected=sum(ns for (_,phase),ns in r["_submit"].items() if phase=="before_api")
    reject_if(expected!=sum(r["_fences"].values()),"copy chronology differs from pre-submit idle")
    out.update(r["_fences"])
  return _fence_rows(collections.Counter({k:ns/(1e6*len(rows)) for k,ns in out.items()}))


def _parity_budget(partition,blocks,ours,peer):
  """A counterfactual reconciliation. Do not sum isolated throughput scenarios."""
  ranked=partition["ranked"]
  delta=math.fsum(r["delta_ms"] for r in ranked)
  reject_if(len({r["owner"] for r in ranked})!=len(ranked) or not math.isclose(delta,partition["delta_ms"],abs_tol=PARTITION_ATOL),
            "exclusive parity budget does not reconcile")
  def budget(basis):
    own,ref=basis[ours],basis[peer]
    ms,y=own["ms_per_step"],own["tok_per_step"]
    ref_ms,rate=ref["ms_per_step"],ref["tok_s"]
    reject_if(not all(0<x<math.inf for x in (ms,y,ref_ms,rate)) or ms<=delta,"invalid replay budget")
    need=ms-1000*y/rate
    remain=ms
    steps=[]
    for r in ranked:
      remain-=r["delta_ms"]
      reject_if(remain<=0,"exclusive scenario exceeds step")
      steps.append(dict(owner=r["owner"],remaining_ms_step=remain,tok_s=1000*y/remain,
                        remaining_to_parity_ms=remain-1000*y/rate,required_yield=rate*remain/1000))
    return dict(reference_tok_s=rate,base_tok_s=1000*y/ms,needed_ms=need,
                traced_difference_ms=delta,step_residual_ms=ms-ref_ms-delta,
                yield_residual_ms=ref_ms-1000*y/rate,steps=steps)
  return dict(scope="Replace exclusive traced charges in order, including offsets. One trace applied to replay. Residual includes workload and instrumentation differences. No forecast.",
              blocks=[dict(pooled=budget(b),shared=budget(b["yield_bridge"]["shared_step_mix"]) if b.get("yield_bridge",{}).get("shared_step_mix") else None) for b in blocks])


def _width_control(doc,path,scenario):
  """Difference of exclusive gaps. Changing width can also change graph paths and replies."""
  raw=path.read_bytes()
  control=json.loads(raw)
  def identity(c):
    engines=[]
    signatures=[]
    for k in ("a","b"):
      m=json.loads(pathlib.Path(c[k]).read_bytes())
      inputs=json.loads(pathlib.Path(m["session"]).read_bytes())["inputs"]
      engines.append(m["engine"])
      signatures.append([inputs["session"]["sha256"],inputs["power_cap_w"],inputs["history"],
                         inputs["turns"],inputs["trace_windows"]])
      reject_if(m["phase"]!="decode" or not all(signatures[-1]),"incomplete width control inputs")
    reject_if(signatures[0]!=signatures[1] or engines[0]==engines[1],"ambiguous width control arms")
    return engines,signatures[0]
  signature=identity(doc)
  reject_if(signature!=identity(control),"width control engine, recording, power or turns differ")
  def windows(c):
    rows={w["window"]:w["width_contrast"] for w in c["windows"]}
    reject_if(not rows or len(rows)!=len(c["windows"]) or set(rows)-set(signature[1][-1]),"invalid control windows")
    return rows
  main,one=windows(doc),windows(control)
  reject_if(main.keys()!=one.keys(),"different width control windows")
  return dict(control_sha256=sha256_hex(raw),inputs=signature,
              scope="Width-one gap plus incremental gap at wider widths. Different replies and graph paths possible. Sensitivities at fixed replay yield, not causal savings.",
              windows={k:_split_width_gap(v,one[k],scenario) for k,v in main.items()})


def _split_width_gap(wide,single,scenario):
  reject_if(single["widths"]!=[1] or not wide["widths"] or min(wide["widths"])<=1,"need single versus wider passes")
  def parts(w):
    p=w["steady_wall"]["step_partition"]
    rows={r["owner"]:r["delta_ms"] for r in p["ranked"]}
    reject_if(len(rows)!=len(p["ranked"]) or not rows or not math.isclose(math.fsum(rows.values()),p["delta_ms"],abs_tol=PARTITION_ATOL),
              "width partition does not reconcile")
    return rows
  full,base=parts(wide),parts(single)
  reject_if(full.keys()!=base.keys(),"width control owner missing")
  ms=scenario["ms_step"]
  def row(owner,a,b):
    delta=b-a
    reject_if(not (0<ms-delta<math.inf),"invalid width control time")
    return dict(owner=owner,single_ms=a,wide_ms=b,increment_ms=delta,
                conditional_increment_removed_tok_s=1000*scenario["tokens_step"]/(ms-delta))
  ranked=sorted([row(k,base[k],v) for k,v in full.items()],key=lambda x:-x["increment_ms"])
  return dict(ranked=ranked,total=row("all",math.fsum(base.values()),math.fsum(full.values())))


def _category_targets(partition,ms,y):
  """Reconcile both sides separately, preserving negative deltas and the replay residual."""
  rows=partition["ranked"]
  reject_if(not rows or len({x["owner"] for x in rows})!=len(rows) or
            not (0<ms<math.inf and 0<y<math.inf),"invalid category targets")
  out=[]
  for x in rows:
    a,b=x["a_ms"],x["b_ms"]
    gap=b-a
    reject_if(not (0<=a<math.inf and 0<=b<math.inf and ms>gap)
              or not math.isclose(gap,x["delta_ms"],abs_tol=PARTITION_ATOL),"inconsistent category times")
    out.append(dict(owner=x["owner"],reference_ms=a,current_ms=b,gap_ms=gap,
                    at_or_below_reference=b<=a,conditional_replay_delta_tok_s=1000*y*(1/(ms-gap)-1/ms)))
  gap=math.fsum(x["gap_ms"] for x in out)
  reject_if(ms<=gap or not math.isclose(gap,partition["delta_ms"],abs_tol=PARTITION_ATOL),"category sum does not reconcile")
  return dict(rows=out,at_or_below_reference=sum(x["at_or_below_reference"] for x in out),
              count=len(out),net_gap_ms=gap,replay_minus_trace_ms=ms-math.fsum(x["current_ms"] for x in out),
              at_reference_cost_replay_tok_s=1000*y/(ms-gap),
              scope="Exclusive traced costs. Fixed replay yield and residual. A lower point estimate alone does not prove a win.")


def fixed_input_profile(text):
  """Arm-wide host work only. Never charge it as exposed GPU idle."""
  result=[]
  for line in text.splitlines():
    if "fixed-input-profile " not in line: continue
    parts=line.split("fixed-input-profile ",1)[1].split()
    width=None
    if len(parts)==11 and parts[-1].startswith("width="):
      width=int(parts.pop()[6:])
      if width<=0: raise ValueError("invalid fixed-input-profile width")
    if len(parts)!=10 or parts[1] not in ("inject","draft","target") or (parts[1]=="target" and width is None):
      raise ValueError("invalid fixed-input-profile fields")
    size,count,pending,*times=map(int,parts[2:])
    if min(size,count)<=0 or pending>count or min(pending,*times)<0:
      raise ValueError("invalid fixed-input-profile counts")
    names=("event_wait","bind","fill","restore","enqueue_and_record")
    result.append(dict(width=width,engine=parts[0],phase=parts[1],upload_bytes=size,windows=count,
                       windows_with_pending_event=pending,host_us_per_window=dict(zip(names,(v/count for v in times))),
                       total_host_us=sum(times)))
  return result


def host_preludes(text):
  """Read context shutdown summaries. Slow windows include buffer growth; never add those times."""
  import re
  rows=[]
  for section in text.split("llama_context host decode: windows ")[1:]:
    if "host decode prelude split:" not in section: continue
    count=re.match(r"(\d+)\s",section)
    growth=re.search(r"windows above 1 ms (\d+) \(([\d.]+) ms in all\); output buffer growths (\d+) \(([\d.]+) ms in all, incl. their sync\), dft prelude fast ([01])",section)
    split=re.search(r"host decode prelude split: windows at or below 1 ms (\d+), us a window: batch init ([\d.]+), scheduler reserve ([\d.]+), memory update ([\d.]+), memory init_batch ([\d.]+), output reserve \+ sampler begin ([\d.]+); windows above 1 ms (\d+)",section)
    if not count or not growth or not split or int(split[1])+int(split[7])!=int(count[1]) or split[7]!=growth[1]:
      raise ValueError("inconsistent prelude window accounting")
    ctx=re.search(r"fixed graph \(([^)]+)\): \d+ fixed windows",section)
    names=("batch","scheduler","update","init_batch","output")
    rows.append(dict(context=ctx[1] if ctx else None,fast=bool(int(growth[5])),routine_windows=int(split[1]),
                     routine_us_per_window=dict(zip(names,map(float,split.groups()[1:6]))),
                     slow_windows=int(split[7]),slow_ms=float(growth[2]),growths=int(growth[3]),growth_ms=float(growth[4])))
  return dict(contexts=rows,total_growth_ms=round(sum(r["growth_ms"] for r in rows),3)) if rows else None


def selection_span(rows,cycles=None,wall=None,yield_per_step=None):
  """Group an entire verify record by physical graph, even when ARGMAX ends a pass."""
  by=collections.defaultdict(list)
  for r in rows:
    if r["submit"]!="target" or not r.get("node") or not r.get("rule"): continue
    g,_,node=r["node"].rpartition(":")
    if node.isdigit(): by[r["turn"],r["graph"],g].append((int(node),r))
  out=[]
  for (turn,graph,g),items in by.items():
    tail={i for i,r in items if r["rule"]=="CONCAT verify_picks"}
    if not tail: continue
    head={i for i,r in items if r["rule"].startswith("MUL_MAT result_output ")}
    if len(tail)!=1 or len(head)!=1 or max(head)>=min(tail):
      return {"unknown":"ambiguous verify projection or record"}
    selected=[(i,r) for i,r in items if max(head)<i<=min(tail)]
    widths=set()
    counts=collections.Counter()
    cost=collections.Counter()
    for i,r in selected:
      op=r["rule"].split()[0]
      if op=="ARGMAX":
        grid=re.search(r"\|g(\d+)x1x1$",r["launch"])
        if grid: widths.add(int(grid[1]))
      counts[i]+=r["count"]
      cost[op]+=r["exclusive_ns"]
    if len(widths)!=1 or "ARGMAX" not in cost or len(set(counts.values()))!=1 or min(counts.values())<=0:
      return {"unknown":f"selection width or launch multiplicity in graph {g} turn {turn}"}
    out.append(dict(turn=turn,graph=graph,recording=g,width=widths.pop(),visits=min(counts.values()),
                    launches=len(counts),exclusive_ns=dict(cost)))
  if not out: return None
  n=sum(r["visits"] for r in out)
  def prices(group):
    visits=sum(r["visits"] for r in group)
    ops=collections.Counter()
    for r in group: ops.update(r["exclusive_ns"])
    return dict(visits=visits,ms_per_visit=sum(ops.values())/visits/1e6,
                op_us_per_visit={k:v/visits/1000 for k,v in ops.most_common()})
  report=dict(**prices(out),rows=out,by_width={w:prices([r for r in out if r["width"]==w]) for w in sorted({r["width"] for r in out})})
  if cycles is not None:
    if cycles!=n: report["unknown"]="selection visits differ from cycles"
    elif wall>report["ms_per_visit"] and yield_per_step>0:
      report["traced_zero_cost_delta_tok_s"]=1000*yield_per_step*(1/(wall-report["ms_per_visit"])-1/wall)
  return report


def _peak_effect(cycle,role,widths,weights):
  """Largest single-visit leverage at frozen width mix. Never drop a sample in the map."""
  groups=collections.defaultdict(list)
  for r in cycle["passes"].get("timeline",[]):
    groups[r["width"]].append((r["roles_ms"].get(role,0),r))
  effects=[]
  for w,weight in zip(widths,weights,strict=True):
    samples=groups[w]
    if len(samples)<2: return None
    peak,r=max(samples,key=lambda p:p[0])
    shift=weight*(peak-statistics.fmean(v for v,_ in samples))/(len(samples)-1)
    effects.append(dict(width=w,position=r["position"],turn=r.get("turn"),peak_ms=peak,effect_ms=shift))
  return max(effects,key=lambda item:item["effect_ms"])


def _anchor_widths(passes):
  """Widths pooled over all visits. Boundary includes before first and after last read."""
  widths = collections.defaultdict(list)
  for row in passes:
    if not row["_spans"]: return []
    widths[row["width"]].append(row)
  out = []
  for width,xs in sorted(widths.items()):
    regions = _span_means(xs, True)
    wall = statistics.mean(x["ms"] for x in xs)
    out.append(dict(width=width, passes=len(xs), wall_ms=wall, regions=regions,
                    boundary_ms=wall-math.fsum(r["ms_per_pass"] for r in regions)))
  return out


def _witness_widths(picks, witnesses):
  """A head may not expose a width. Require agreement within every pass, including the tail."""
  ends = [t for t,_ in picks]
  widths = [set() for _ in ends]
  for end,width in witnesses:
    i = bisect.bisect_left(ends,end)
    if i == len(ends): return []
    widths[i].add(width)
  return [(e,max(ws)) for e,ws in zip(ends,widths)] if all(len(ws)==1 or (len(ws)==2 and 1 in ws and os.environ.get("BB_WITNESS_MERGE_W1")=="1") for ws in widths) else []   # opt-in (xplant-1222): a headless one-row pass shares the next pass's segment


def _phase_spans(tl):
  kernel = tb.union(x[:2] for x in tl.kernels)
  return kernel, tb.union(kernel + [[x["start_ns"],x["end_ns"]] for x in tl.copies])


def _phase_rows(tl, idx, key_of, ends, cut, spans, stop, ordered=None, roles=None, anchor=None, markers_by_span=None):
  """Complete consecutive result pairs only. Verify and draft streams can change between passes."""
  events = [(tl.kernels[i][0],tl.kernels[i][1],key_of(i),tl.kernels[i][3]) for i in idx]
  markers = {k:[i for i,x in enumerate(events) if re.search(pattern,x[2])] for k,pattern in cut.items()}
  results = [i for i in markers["result"] if events[i][1] <= stop]
  if len(results)<2: return "need consecutive draft results"
  kernel, active = spans
  def between(seq,lo,hi,key=None):
    return seq[bisect.bisect_left(seq,lo,key=key):bisect.bisect_left(seq,hi,key=key)]
  def overlap(spans,x,y):
    lo = bisect.bisect_right(spans,x,key=lambda interval:interval[1])
    hi = bisect.bisect_left(spans,y,key=lambda interval:interval[0])
    return tb.meet(spans[lo:hi],[[x,y]])
  rows = []
  for k,(i,j) in enumerate(zip(results,results[1:])):
    a,b = events[i][1],events[j][1]
    if b<=a: return f"draft result {k+1}: unordered completion"
    witnesses = between(markers["witness"], results[k-1]+1 if k else 0, i)
    if len(witnesses)!=1 or events[witnesses[0]][3]!=events[i][3]: return f"draft result {k+1}: ambiguous selector"
    picks = between(ends,a+1,b,lambda pair:pair[0])
    if len(picks)!=1 and os.environ.get("BB_WITNESS_MERGE_W1")!="1": return f"draft result {k+1}: expected one verify pick, got {len(picks)}"
    if len(picks)!=1: continue   # opt-in BB_WITNESS_MERGE_W1: the interval is left out
    (pick,width), = picks
    start = between(markers["verify"],a,pick,lambda z:events[z][0])
    if "first_read" in markers:
      read = next(iter(between(markers["first_read"],a,pick,lambda z:events[z][0])),None)
      start = [z for z in start if read is not None and z==read-1 and events[z][3]==events[read][3]]
    if len(start)!=1: return f"draft result {k+1}: ambiguous verify start"
    verify = events[start[0]][0]
    times = {}
    for label,x,y in (("handoff",a,verify),("verify",verify,pick),("commit_draft",pick,b)):
      busy = overlap(kernel,x,y)
      used = overlap(active,x,y)
      times[label] = dict(wall_ms=y-x,busy_ms=busy,copy_ms=used-busy,idle_ms=y-x-used)
    parts = {}
    if ordered is not None:
      lo=bisect.bisect_right(ordered,verify,key=lambda r:r[1])
      hi=bisect.bisect_left(ordered,pick,key=lambda r:r[0])
      clips=[(max(l,verify),min(r,pick),owner) for l,r,owner in ordered[lo:hi]]
      parts, = _pass_ownership(verify,pick,[(pick,width)],clips,roles,collections.defaultdict(collections.Counter),exposed_ns=times["verify"]["copy_ms"])
    completions=sorted((e,n) for _,e,n,_ in events[start[0]:j] if verify<e<=pick)
    region=_anchor_spans(completions,anchor,markers_by_span)
    if region and ordered is not None:
      keys=[]
      _outside(completions,{"anchor":anchor},clips,roles,key_of,verify,pick,inner_keys=keys,interior_only=True)
      reject_if(len(keys)!=len(region),"verify span alignment")
      region=[(*r,k) for r,k in zip(region,keys)]
    rows.append((width,b-a,times,parts,region))
  return rows


def _phase_split(splits):
  for seq in splits:
    if isinstance(seq,str): return {"refused":seq}
  rows = [row for seq in splits for row in seq]
  def summary(width=None):
    cell = [(wall,t,p,r) for w,wall,t,p,r in rows if width is None or width==w]
    denom = len(cell)*1e6
    phases = {phase:{key:sum(t[phase][key] for _,t,_,_ in cell)/denom for key in values}
              for phase,values in cell[0][1].items()}
    wall = sum(n for n,_,_,_ in cell)/denom
    reject_if(not math.isclose(sum(p["busy_ms"]+p["copy_ms"]+p["idle_ms"] for p in phases.values()),wall), "phase span mismatch")
    costs=collections.Counter()
    for _,_,parts,_ in cell: costs.update(parts)
    if costs: reject_if(not math.isclose(sum(costs.values())/denom,phases["verify"]["wall_ms"]), "verify attribution mismatch")
    regions=_verify_spans([r for _,_,_,r in cell])
    return dict(width=width,passes=len(cell),wall_ms=wall,phases=phases,verify_regions=regions,verify_roles_ms={k:v/denom for k,v in costs.items()})
  return {"scope":"Complete draft-result to draft-result intervals only, physical width of intervening verify. Handoff ends at verify start. Verify ends at target pick. Commit and draft end at next draft result. Idle excludes kernel and copy unions. Gaps do not prove host causality.",
          "all":summary(),"by_width":[summary(w) for w in sorted({w for w,_,_,_,_ in rows})]}


def audit_requests(turns, usage=None, log=""):
  """Keep request timers distinct from pick-to-pick spans and rounded server summaries."""
  if usage:
    depth,n = usage["prompt_tokens"],usage["completion_tokens"]
    lines = [s for s in log.splitlines() if f"prompt {depth:,} | output {n:,} |" in s and " done " in s]
    def seconds(key):
      m = re.search(rf"\b{key} ([\d.]+)\s*(ms|s)\b", lines[0]) if len(lines)==1 else None
      return float(m[1])/(1000 if m[2]=="ms" else 1) if m else None
    return dict(prompt_tokens=[depth], output_tokens=n, prefill_s=None, ttft_s=seconds("TTFT"),total_s=seconds("total"),
                decode_s=turns[0]["decode_ms"]/1000,source="prompt pick to final verify pick; server total and TTFT rounded, prefill end unavailable")
  def seconds(k):
    if all(t.get(k) is not None for t in turns): return sum(t[k] for t in turns)/1000
  return dict(prompt_tokens=[t.get("prompt_tokens") if t.get("prompt_tokens") is not None else
              t["cache_n"]+t["prompt_n"] if "cache_n" in t and "prompt_n" in t else None for t in turns],
              output_tokens=sum(t.get("tokens",0) for t in turns),prefill_s=seconds("prompt_ms"),
              ttft_s=seconds("ttft_ms"),decode_s=seconds("decode_ms"),source="server request timers; TTFT from client if available")


def verify_audit(records, models, gbs, source, target=None):
  """Compare complete anchored passes. Never substitute a neighbouring width."""
  from pathlib import Path
  verify_region_floors = owner_import("boltbeam.search.region_cost", "verify_region_floors")
  if len(records)!=2 or len(models)!=2 or not source.strip(): raise ValueError("two traces, two models and a bandwidth source required")
  sides, table = [], {}
  from boltbeam.search.target_fact_keys import read_launch_facts, target_row
  dispatch=read_launch_facts(target_row(target)[1],["dispatch_us"])["dispatch_us"] if target else None
  for side,r,model in zip("AB",records,models):
    if r.get("schema")!=CYCLE_RECORD or r["phase"]!="decode" or len(r["windows"])!=1:
      raise ValueError(f"{side}: need one decode window from --list-kernels")
    with Path(model).expanduser().open("rb") as f: magic=f.read(8)
    if not (magic==b"NINFER\0\3" if "ninfer" in r["engine"] else magic.startswith(b"GGUF")):
      raise ValueError(f"{side}: engine and model format disagree")
    win=r["windows"][0]
    p=win["cycle"]["passes"]
    split=p.get("phase_split",{})
    if not split.get("all"): raise ValueError(side+": "+split.get("refused","missing phase split, regenerate cycle record"))
    rows=p["anchor_widths"]
    widths=[x["width"] for x in rows]
    if not widths or len(set(widths))!=len(rows) or sum(x["passes"] for x in rows)!=p["passes"]:
      raise ValueError(side+": incomplete anchored width coverage")
    floors=verify_region_floors(model,widths,gbs)
    sides.append(dict(side=side,engine=r["engine"],arm=r["arm"],trace=win["trace"],session=r["session"],model=model,
                      requests=win["requests"],cycle=split,width_mix={x["width"]:x["passes"] for x in rows}))
    for x in rows:
      w=x["width"]
      floor=floors[str(w)]
      if {z["region"] for z in x["regions"]}!={"attention","experts","recurrent"} or len(x["regions"])!=3:
        if os.environ.get("BB_WITNESS_MERGE_W1")=="1": print(f"BB_WITNESS_MERGE_W1: {side} width {w}: incomplete layer attribution, left out"); continue
        raise ValueError(f"{side} width {w}: incomplete layer attribution")
      for z in x["regions"]:
        kind=z["region"]
        weights,hc=floor[kind],floor["hc"]
        count=z["per_pass"]
        if count!=weights["sites"] or count<=0 or z["count"]!=x["passes"]*count:
          raise ValueError(f"{side} width {w}: {kind} model/trace site mismatch")
        cell=dict(stretch_us=z["ms_per_pass"]*1000/count,launches=z["launches_per_pass"]/count,
                  unique_bytes_min=weights["unique_bytes_min"]+hc["unique_bytes_min"],
                  floor_us=weights["floor_us"]+hc["floor_us"],unknown=weights["unknown"]+hc["unknown"])
        if "unique_weight_bytes_max" in weights: cell["unique_weight_bytes_max"]=weights["unique_weight_bytes_max"]+hc["unique_bytes_min"]
        if dispatch is not None: cell["serial_dispatch_us"]=cell["launches"]*dispatch
        table.setdefault((w,kind),{})[side]=cell
  return dict(scope="Structural only. Per layer including closing HC. Weight floor assumes one full read, minimum routing union. Missing widths unobserved. No speed verdict.",
              target=target,graph_dispatch_us=dispatch,dispatch_scope="Graph serial equivalent only. Overlaps work. Do not add to wall time.",
              bandwidth_gbs=gbs,source=source,sides=sides,rows=[dict(width=w,region=k,A=v.get("A"),B=v.get("B")) for (w,k),v in sorted(table.items())])


def verify_audit_lines(report):
  yield report["scope"]
  for side in report["sides"]:
    yield f"{side['side']} {side['engine']} requests {side['requests']} passes {side['width_mix']}"
    for name,p in side["cycle"]["all"]["phases"].items():
      yield name+" "+" ".join(f"{k}={v:.4f}" for k,v in p.items())
  yield "width region | A then B: stretch_us launches unique_bytes_min floor_us"
  for row in report["rows"]:
    yield f"{row['width']} {row['region']} | "+" | ".join(
        f"{x['stretch_us']:.2f} {x['launches']:.2f} {x['unique_bytes_min']} {x['floor_us']:.2f}" if x else "unobserved"
        for x in (row["A"],row["B"]))


def _verify_contrast(a,b):
  """Exclusive ownership at the same width. Absent labels are unassigned, not eliminated work."""
  x,y=({r["width"]:r for r in (c.get("passes") or {}).get("phase_split",{}).get("by_width",[])} for c in (a,b))
  rows=[]
  for width in sorted(x.keys() & y.keys()):
    pair=x[width],y[width]
    p,q=(r.get("verify_roles_ms") for r in pair)
    if not p or not q: return {"refused":"regenerate both records with verify ownership"}
    wall=[r["phases"]["verify"]["wall_ms"] for r in pair]
    for roles,ms in zip((p,q),wall):
      reject_if(not math.isclose(math.fsum(roles.values()),ms),"verify role sum disagrees with wall")
    items=[dict(role=k,a_ms=p.get(k),b_ms=q.get(k),gap_ms=p.get(k,0)-q.get(k,0)) for k in p.keys()|q.keys()]
    groups=[{v["region"]:v for v in r.get("verify_regions",[])} for r in pair]
    spans=[]
    if groups[0] and groups[0].keys()==groups[1].keys() and "unresolved" not in groups[0] and all(groups[0][k]["per_pass"]==groups[1][k]["per_pass"] for k in groups[0]):
      for k in sorted(groups[0]):
        left,right=(g[k] for g in groups)
        spans.append(dict(region=k,a_ms=left["ms_per_pass"],b_ms=right["ms_per_pass"],gap_ms=left["ms_per_pass"]-right["ms_per_pass"],launches=[left["launches_per_pass"],right["launches_per_pass"]]))
        if all("first_ms" in g[k] for g in groups):
          for part in ("first_ms","remaining_ms"):
            u,v=(math.fsum(g[k][part].values()) for g in groups)
            spans[-1][part]=dict(a=u,b=v,gap=u-v)
      tail=[t-math.fsum(v["ms_per_pass"] for v in g.values()) for t,g in zip(wall,groups)]
      reject_if(min(tail)<-1e-9,"verify regions exceed wall")
      spans.append(dict(region="outside anchors",a_ms=tail[0],b_ms=tail[1],gap_ms=tail[0]-tail[1]))
    rows.append(dict(width=width,passes=[r["passes"] for r in pair],wall_ms=wall,gap_ms=wall[0]-wall[1],
                     regions=spans,roles=sorted(items,key=lambda r:(-r["gap_ms"],r["role"]))))
  if not rows: return {"refused":"no shared complete verify widths"}
  return dict(scope="A minus B. Traced verify wall only. Null means no separate attribution. Fused work may change labels. No speed credit.",rows=rows)


def _verify_spans(samples):
  if not all(samples): return []
  groups=_span_means([dict(_spans=[r[:3] for r in sample]) for sample in samples],True)
  if any(len(r)!=4 for sample in samples for r in sample): return groups
  totals=collections.defaultdict(collections.Counter)
  for sample in samples:
    seen=set()
    for _,ns,kind,keys in sample:
      reject_if(sum(keys.values())!=ns,"incomplete span attribution")
      totals[kind,kind not in seen].update(keys)
      seen.add(kind)
  for g in groups:
    for first,key in [(True,"first_ms"),(False,"remaining_ms")]:
      g[key]={k:v/len(samples)/1e6 for k,v in totals[g["region"],first].most_common() if v}
  return groups
