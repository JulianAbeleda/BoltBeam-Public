"""NCU commands: collect any target command under ncu, import a raw export, and audit ours vs a reference."""
from __future__ import annotations

import json
import pathlib
import shlex
import sys

from boltbeam.cli._common import _write
from boltbeam.core.refused import owner_import   # owner tooling (exp only), refused by name where absent


def cmd_ncu_collect(args) -> int:
  from boltbeam.profiler.ncu_counters import collect
  asked = [m.strip() for m in (args.metrics or "").split(",") if m.strip()]; metrics = [m.rstrip("?") for m in asked]   # NAME? optional
  if args.metrics is not None and not metrics: raise SystemExit("ncu-collect: --metrics names no counter")
  if args.kernel_name_base and not args.kernel_name: raise SystemExit("ncu-collect: --kernel-name-base needs --kernel-name")
  env = dict(kv.split("=", 1) for kv in args.env or [])
  target = args.target[1:] if args.target and args.target[0] == "--" else args.target
  plan=None
  if args.sample_family and not args.family_plan: raise SystemExit("--sample-family requires --family-plan")
  if args.family_plan:
    from boltbeam.profiler.ncu_audit import sample_filter
    if args.allow_replay or args.kernel_name or args.source_counters or args.launch_skip is not None or args.launch_count is not None or args.replay_mode=="kernel":
      raise SystemExit("ncu-collect --family-plan owns filters and requires application replay")
    plan=json.loads(pathlib.Path(args.family_plan).read_text())
    if args.sample_family: plan["sample_families"]=args.sample_family
    try: args.kernel_name=sample_filter(plan,target)
    except ValueError as e: raise SystemExit(f"ncu-collect --family-plan: {e}") from e
    args.kernel_name_base,args.launch_count,args.replay_mode,args.from_start="function",1,"application",True
    if not metrics: metrics=["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]
  cap = {"user_mem_max" if args.no_sudo else "sudo_mem_max": args.mem_max}   # --no-sudo keeps the cap: a user scope
  if args.dry_run:   # CPU only: the plan, the passes and the time a prior run measured, the problems; nothing profiled
    from boltbeam.policy.list_gate import result
    from boltbeam.profiler.ncu_counters import dry_run
    priors = [*(args.prior or []), *([args.out] if args.out and pathlib.Path(args.out).is_file() else [])]
    doc = dry_run(target, out=args.report, ncu=args.ncu, **{"sudo_mem_max": None, **cap}, allow_replay=args.allow_replay, replay_mode=args.replay_mode,
                  env=env, nvtx=args.nvtx, kernel_name=args.kernel_name, launch_skip=args.launch_skip, launch_count=args.launch_count,
                  kernel_name_base=args.kernel_name_base, from_start=args.from_start, metrics=metrics, source_counters=args.source_counters, priors=priors,per_config=bool(plan), cache_control=args.cache_control)
    print(json.dumps(doc, indent=1))
    print(result("; ".join(doc["problems"]) or None), flush=True)
    return 0 if doc["ok"] else 2
  import time
  t0 = time.monotonic()
  try:
    doc = collect(target, out=args.report, side=args.side, ncu=args.ncu, **{"sudo_mem_max": None, **cap}, allow_replay=args.allow_replay, replay_mode=args.replay_mode,
                  env=env, nvtx=args.nvtx, kernel_name=args.kernel_name, launch_skip=args.launch_skip, launch_count=args.launch_count,
                  kernel_name_base=args.kernel_name_base, from_start=args.from_start, metrics=metrics, source_counters=args.source_counters,per_config=bool(plan), cache_control=args.cache_control)
  except ValueError as e:
    raise SystemExit(f"ncu-collect: {e} (--replay-mode application, --allow-replay)")
  from boltbeam.profiler.ncu_counters import passes_said   # what a later --dry-run reads: the passes ncu said and the run's wall time
  log = pathlib.Path(args.report).with_suffix(".stdout.log")
  doc.setdefault("provenance", {}).update({"wall_s": round(time.monotonic() - t0, 1), "passes": passes_said(log.read_text(errors="replace")) if log.is_file() else None})
  if plan: doc["provenance"]["family_plan"]=plan
  _write(doc, args.out)
  return 1 if set(doc.get("provenance", {}).get("missing_metrics") or ()) - {m[:-1] for m in asked if m.endswith("?")} else 0


def cmd_ncu_import(args) -> int:
  from boltbeam.profiler.ncu_counters import import_raw_csv
  stdout = pathlib.Path(args.target_stdout).read_text() if args.target_stdout else None
  _write(import_raw_csv(pathlib.Path(args.csv).read_text(), side=args.side, target_stdout=stdout, source_report=args.csv), args.out)
  return 0


def cmd_ncu_audit(args) -> int:
  from boltbeam.profiler.ncu_audit import audit, census_from_sass, markdown
  from boltbeam.search.gemm_strategy import GemmLowering, GemmMachine
  from boltbeam.profiler.ncu_store import resolve
  try: args.counters = args.counters and [resolve(p) for p in args.counters]   # store:KEY, an ncu-store record
  except ValueError as e: raise SystemExit(f"ncu-audit --counters: {e}")
  target_cmd = args.target_cmd[1:] if args.target_cmd and args.target_cmd[0] == "--" else args.target_cmd
  if getattr(args,"profile_math",None) and not args.profile_loads:
    raise SystemExit("--profile-math requires --profile-loads")
  if args.profile_loads:
    from boltbeam.profiler.ncu_audit import profile_loads, sample_families
    if bool(args.sample_from)!=bool(args.sample_session) or bool(args.sample_from)==bool(args.counters) or not args.target or any((args.pair,args.collect,args.dims_from,args.lowering,args.source,args.extract,
        args.weights,args.sass,args.census,args.captured,args.markdown,target_cmd)):
      raise SystemExit("ncu-audit --profile-loads SIGNED_MANIFEST --target CHIP --counters JSON... (captured region-time only)")
    try:
      doc=(sample_families(args.profile_loads,args.sample_from,args.sample_session,args.target,getattr(args,"profile_math",None)) if args.sample_from
           else profile_loads(args.profile_loads,args.counters,args.target,getattr(args,"profile_math",None)))
    except (OSError, KeyError, ValueError, TypeError, IndexError) as e: raise SystemExit(f"ncu-audit --profile-loads: {e}") from e
    _write(doc,args.out)
    return 2 if doc["missing_families"] or doc.get("unchecked_families") else 0
  if args.pair:   # any two kernels by name: no GEMM shape; --target names kernel-diff's counter rows
    from boltbeam.profiler.ncu_audit import kernel_diff, kernel_diff_rows, pair, pair_lines, window_facts
    if args.pair.count("=") != 1 or args.dims_from or args.sass or args.census or args.lowering:
      raise SystemExit("ncu-audit --pair REFERENCE=OURS: two name parts, and none of the GEMM audit's options (--dims-from, --lowering, --sass, --census)")
    if target_cmd and not args.collect: raise SystemExit(f"ncu-audit --pair: a target command ({shlex.join(target_cmd)[:80]}) is read only with --collect")
    if bool(args.collect) == bool(args.counters) or bool(args.collect) != bool(target_cmd) or (args.collect and (args.source or not args.target)):
      raise SystemExit("ncu-audit --pair: --counters FILE.. (collected already), or --collect DIR --target CHIP -- TARGET (both arms collected here; not with --source)")
    parts = args.pair.split("=")
    try:
      rows = kernel_diff_rows(args.target) if args.target else None
      if args.collect:   # both arms on the same target command, one after the other: sections + SourceCounters + the chip's counter rows
        counters, args.source = _collect_pair(args, parts, target_cmd, rows), [str(pathlib.Path(args.collect) / f"{s}.source.csv") for s in ("reference", "ours")]
      else:
        counters = [json.loads(pathlib.Path(p).read_text()) for p in args.counters]
      doc = pair(counters, *parts, per_side=bool(args.collect))   # collected here: each side from its own collection
      mem = None
      if args.source:   # per SASS line: where each kernel's warp-stall samples sit and what each line waits on, and its global loads
        from boltbeam.profiler.importers.ncu_source import line_diff, memory_lines, stall_lines
        texts = [pathlib.Path(p).read_text() for p in args.source]
        own = (lambda i: ([texts[i]], [args.source[i]])) if args.collect else (lambda i: (texts, args.source))   # noqa: E731
        doc["stall_lines"] = {side: _one_source(*own(i), part, args.lines, stall_lines) for i, (side, part) in enumerate(zip(("reference", "ours"), parts))}
        if rows:
          u = rows["line_classes"]["uniform_sectors_per_request"]
          got = {side: _one_source(*own(i), part, 0, lambda t, p, _: memory_lines(t, p, u, pdl=rows["pdl"])) for i, (side, part) in enumerate(zip(("reference", "ours"), parts))}
          mem = {**line_diff(got["reference"], got["ours"]), "sources": {k: v.pop("source") for k, v in got.items()}}
      if rows:
        captured = args.captured or next((target_cmd[i + 1] for i, a in enumerate(target_cmd[:-1]) if a == "--captured"), None)
        again = shlex.join([sys.executable, "-m", "boltbeam.cli", "ncu-audit", "--pair", args.pair, "--collect", "<DIR>", "--target", args.target, "--kernel-name-base", args.kernel_name_base,
                            *(["--no-sudo"] if args.no_sudo else []), "--mem-max", args.mem_max, *(["--launch-skip", str(args.launch_skip)] if args.launch_skip is not None else []),
                            "--launch-count", str(max(args.launch_count or 0, rows["significance"]["min_launches"])), "--", *(target_cmd or ["<the target>"])])
        pdl = None
        if args.source:   # each side's PDL protocol in its SASS order (the source export holds the code)
          from boltbeam.profiler.importers.ncu_source import source_pdl
          pick = lambda i, part: [x for t in own(i)[0] for x in [_try(lambda: source_pdl(t, part, rows["pdl"]))] if x]   # noqa: E731
          pdl = {side: (got[0] if len(got := pick(i, part)) == 1 else None) for i, (side, part) in enumerate(zip(("reference", "ours"), parts))}
        if args.extract and not args.weights:   # both kernels' weight formats from a session-map --extract record (hand + --generated)
          record_weights = owner_import("boltbeam.workflow.hand_extract", "record_weights")
          try: args.weights = record_weights(json.loads(pathlib.Path(args.extract).read_text()), doc["reference"].get("kernel") or "", doc["ours"].get("kernel") or "")
          except ValueError as e: doc["weights_from_extract"] = str(e)   # a kernel with no weights (or no record): the class is not read, the reason kept
        if args.weights and args.weights.count("=") != 1: raise ValueError("--weights REF=OURS: two data/formats.json row names")
        doc["kernel_diff"] = kernel_diff(doc, rows, mem, window_facts(captured, rows) if captured else None, again, pdl, tuple(args.weights.split("=")) if args.weights else None)
    except ValueError as e: raise SystemExit(f"ncu-audit --pair REFERENCE=OURS: {e}")
    except RuntimeError as e: raise SystemExit(f"ncu-audit --pair --collect: {e}")
    if args.out: print("\n".join(pair_lines(doc)))
    _write(doc, args.out)
    return 0
  if args.source or args.collect or target_cmd: raise SystemExit("ncu-audit --source / --collect / a target command: with --pair REFERENCE=OURS")
  counters = [json.loads(pathlib.Path(p).read_text()) for p in args.counters or ()]
  if not args.dims_from or not args.target: raise SystemExit("ncu-audit: --dims-from and --target (a GEMM audit), or --pair REFERENCE=OURS")
  timings = json.loads(pathlib.Path(args.dims_from).read_text())
  timings = timings["rows"] if isinstance(timings, dict) else timings
  dims = {r["role"]: (r["n"], r["k"]) for r in timings}
  census = {}
  for spec in args.sass or []:
    prefix, path = spec.split("=", 1)
    census[prefix] = census_from_sass(pathlib.Path(path).read_text())
  for path in args.census or []:
    census.update(json.loads(pathlib.Path(path).read_text()))
  lowering = GemmLowering.from_json(json.loads(pathlib.Path(args.lowering).read_text())) if args.lowering else None
  doc = audit(counters, dims, machine=GemmMachine.from_target(args.target), lowering=lowering,
              gemm_rows_per_token=args.gemm_rows_per_token, census=census)
  if args.markdown: pathlib.Path(args.markdown).write_text(markdown(doc))
  _write(doc, args.out)
  return 0


def _collect_pair(args, parts, target_cmd, rows):
  """Both arms of --pair under ncu-collect, one after the other, on the same target command ({side} in an argument becomes
  reference / ours): each filtered to its kernel by its name part, the same launches skipped and counted, with the
  sections, SourceCounters and the chip's kernel_diff counters in one record a side (DIR/SIDE.json, .source.csv)."""
  import re
  from boltbeam.profiler.ncu_counters import collect
  out, docs = pathlib.Path(args.collect), []
  for side, part in zip(("reference", "ours"), parts):
    doc = collect([a.replace("{side}", side) for a in target_cmd], out=out / side, side=side, ncu=args.ncu, sudo_mem_max=None if args.no_sudo else args.mem_max,
                  user_mem_max=args.mem_max if args.no_sudo else None, kernel_name=f"regex:{re.escape(part)}", kernel_name_base=args.kernel_name_base,
                  launch_skip=args.launch_skip, launch_count=args.launch_count, from_start=True, allow_replay=True,
                  metrics=[d["metric"] for d in rows["metrics"]], source_counters=True, with_sections=True)
    _write(doc, str(out / f"{side}.json"))
    docs.append(doc)
  return docs


def _try(fn):
  try: return fn()
  except ValueError: return None


def _one_source(texts, paths, part, top, stall_lines):
  """The stall-lines table of the kernel `part` names, from the one source export that holds it."""
  got = []
  for text, path in zip(texts, paths):
    try: got.append({**stall_lines(text, part, top), "source": str(path)})
    except ValueError as e:
      if not str(e).startswith("no launch"): raise
  if len(got) != 1: raise ValueError(f"{part!r}: {'no' if not got else len(got)} source exports hold it ({', '.join(map(str, paths))}): one --source a kernel")
  return got[0]


def cmd_ncu_sites(args) -> int:
  from boltbeam.profiler import stall_sites
  from boltbeam.profiler.importers import ncu_source
  from boltbeam.profiler.ncu_counters import export_raw_csv
  from boltbeam.profiler.ncu_store import resolve
  try: args.report = args.report and resolve(args.report, "report")   # store:KEY, an ncu-store record's report
  except ValueError as e: raise SystemExit(f"ncu-sites: {e}")
  if bool(args.report) == bool(args.source_csv or args.raw_csv) or bool(args.source_csv) != bool(args.raw_csv):
    raise SystemExit("ncu-sites: a report (exported here), or --source-csv and --raw-csv (exported already)")
  src = ncu_source.export_source_csv(args.report, ncu=args.ncu) if args.report else pathlib.Path(args.source_csv).read_text()
  raw = export_raw_csv(args.report, ncu=args.ncu) if args.report else pathlib.Path(args.raw_csv).read_text()
  try:
    doc = ncu_source.record(src, raw, args.kernel, args.site or [], source=str(args.report or args.source_csv))
  except ValueError as e:
    raise SystemExit(f"ncu-sites: {e}")
  if args.out:
    print("\n".join(stall_sites.lines(doc)))
  _write(doc, args.out)
  return 0


def cmd_ncu_store(args) -> int:
  from boltbeam.profiler import ncu_store as ns
  store = ns.Store(args.store)
  if args.program and not args.pair: raise SystemExit("--program needs show --pair")
  if args.warp_ring and (args.action!="show" or not args.group): raise SystemExit("--warp-ring needs show --group")
  if args.pair and (args.action!="show" or args.pending or args.group): raise SystemExit("--pair needs show without --group or --pending")
  try:
    if args.action == "request":
      if not (args.replay and args.capture and args.kernel and args.bundle): raise ValueError("request: --replay, --capture, --kernel and --bundle")
      req = ns.make_request(replay=args.replay, capture=args.capture, kernel=args.kernel, bundle=args.bundle, target=args.target, env=dict(kv.split("=", 1) for kv in args.env or []),
                            cache_control=args.cache_control, repeat=args.repeat, by=args.by, cache=store.cache, ncu=args.ncu)
      got = store.add(req)
      print(got, req["key"], f"(no GPU time) store:{req['key']} = {store.record(req['key'])}" if got == "STORED" else "(answered by the next ncu-store serve, in a gpu_run --class profile job)")
      return 0
    if args.action == "serve":
      doc = ns.serve(store, mem_max=args.mem_max, ncu=args.ncu, dry_run=args.dry_run, selected=args.group)
      store.save_cache()
      for g in doc["groups"]: print(f"group {g['group']}: {len(g['keys'])} requests, kernels {g['kernel']}, {len(g['metrics'])} counters{' + sections' if g['sections'] else ''}{' + SourceCounters' if g['source_counters'] else ''}: {' '.join(g['command'])}")
      for g in doc["groups"]: g.get("log") and print(f"group {g['group']}: {json.dumps(g['log'])}")
      for d in doc["served"]: print(f"STORED {d['key']}: {d['rows']} launches (group {d['group']}, {d['wall_s']} s)")
      if not doc["groups"]: print("nothing pending")
      return 2 if not args.dry_run and any(g["log"].get("refused") or g["log"].get("not_stored") for g in doc["groups"]) else 0
    if args.pair:
      print("\n".join(json.dumps(ns.compare_pair(store,*pair,program=json.loads(pathlib.Path(args.program).read_text()) if args.program else None)) for pair in args.pair))
      return 0
    print("\n".join(ns.show_lines(store, args.pending,args.group,args.warp_ring)) or ("nothing pending" if args.pending else f"nothing stored in {store.root}"))
    return 0
  except (ValueError, OSError, RuntimeError, KeyError, TypeError, IndexError) as e: raise SystemExit(f"ncu-store {args.action}: {e}")


def register(sub) -> None:
  from boltbeam.profiler.ncu_counters import MEM_MAX
  p = sub.add_parser("ncu-sites", help="where a kernel's stalls sit: per code site (prologue, loop, epilogue, named PC ranges) its share of ncu's warp-stall samples and "
                     "its ceiling (share x the kernel's time), the most a fix of that site can save; read it before ranking a site fix")
  p.add_argument("report", nargs="?", default=None, help="an ncu report collected with --section SourceCounters, or store:KEY (an ncu-store record of bundle sites or kernel_diff)")
  p.add_argument("--kernel", required=True, help="the kernel's name as ncu shows it")
  p.add_argument("--site", action="append", help="a named PC range the fix touches, NAME=LO-HI (stl_ldl=0xcc0-0xfc0), offsets from the kernel's first instruction (repeatable)")
  p.add_argument("--source-csv", default=None, help="instead of a report: its source page (ncu --import R --page source --csv --print-source sass)")
  p.add_argument("--raw-csv", default=None, help="instead of a report: its raw page (ncu --import R --page raw --csv), for the launches' durations")
  p.add_argument("--ncu", default="ncu"); p.add_argument("--out", default=None, help="write the record here (boltbeam.stall_sites.v1)")
  p.set_defaults(fn=cmd_ncu_sites)

  p = sub.add_parser("ncu-collect", help="profile a target command under ncu (memory-capped scope: sudo, or the user's with --no-sudo), export and import its kernel counters")
  p.add_argument("--report", required=True, help="ncu -o report prefix")
  p.add_argument("--family-plan",help="ncu-audit --sample-from plan. One result per launch configuration, application replay. Validate actual symbol coverage with --profile-loads.")
  p.add_argument("--sample-family",action="append",help="Restrict collection to this family in --family-plan (repeatable). Coverage is still checked against the entire signed list.")
  p.add_argument("--side", required=True, choices=("ours", "reference"))
  p.add_argument("--ncu", default="ncu")
  p.add_argument("--mem-max", default=MEM_MAX, help="host memory cap of ncu, the target and what it starts (a systemd scope; a server the target moves to a scope of its own, session-ab --wrap, has that scope's cap)")
  p.add_argument("--no-sudo", action="store_true", help="no root: the capped scope is the user's (systemd-run --user), no swap, never looser than a cap the caller runs under")
  p.add_argument("--allow-replay", action="store_true", help="with --from-start: let ncu replay kernels in place (a target that leaves the card room)")
  p.add_argument("--cache-control", choices=("all", "none"), default="all", help="ncu --cache-control: all (default) flushes the caches before each profiled launch; none keeps what earlier launches left in L2 (a launch's reuse of data the launch before it wrote)")
  p.add_argument("--replay-mode", choices=("kernel", "application"), default=None, help="application: the target relaunched for each pass (deterministic targets; an engine that fills the card); {pass} in the target's arguments becomes the pass number (a run folder a pass: session-ab --out needs it)")
  p.add_argument("--nvtx", action="store_true", help="label launches by NVTX push/pop range 'role/M'")
  p.add_argument("--env", action="append", help="KEY=VALUE for the target (repeatable)")
  p.add_argument("--kernel-name", default=None, help="profile only the launches of this kernel (ncu --kernel-name: a name, or regex:EXPR)")
  p.add_argument("--kernel-name-base", choices=("function", "demangled", "mangled"), default=None,
                 help="what --kernel-name matches: one template instantiation needs mangled or demangled (ncu default: function)")
  p.add_argument("--from-start", action="store_true", help="profile from the first launch: for a target that never calls cudaProfilerStart (an engine server)")
  p.add_argument("--metrics", default=None, help="comma-separated counters instead of the sections: a set one pass holds needs no kernel replay; one the chip lacks exits 1, unless written NAME? (optional: named in missing_metrics, the run kept)")
  p.add_argument("--launch-skip", type=int, default=None, help="skip this many matching launches first: reach a depth of a long session (counted across processes, not per server)")
  p.add_argument("--launch-count", type=int, default=None, help="profile this many matching launches (across processes)")
  p.add_argument("--out", default=None)
  p.add_argument("--dry-run", action="store_true", help="CPU only, then exit: the ncu command, the replay mode, the passes and the time a prior run "
                 "of the same counters measured (--prior, or a record at --out; else unknown), each pass's target ({pass} numbered under application "
                 "replay), the session-ab target's --out and its own --dry-run, and a RESULT line; nothing is profiled")
  p.add_argument("--source-counters", action="store_true", help="add ncu's SourceCounters section (warp-state PC sampling per SASS line) to the sections or --metrics; "
                 "its source page is written to REPORT.source.csv (ncu-audit --pair --source; ncu-sites --source-csv)")
  p.add_argument("--prior", action="append", help="with --dry-run: an earlier ncu-collect record (its --out JSON) to take the passes and time from (repeatable)")
  p.add_argument("target", nargs="...", help="-- the target command; it labels launches with NVTX 'role/M' ranges or 'SHAPE role M kernels' stdout lines")
  p.set_defaults(fn=cmd_ncu_collect)
  p = sub.add_parser("ncu-store", help="one ncu pass for every agent's kernel requests on captured nodes (llama-node-replay under ncu, seconds a kernel), into a store "
                     "keyed by build, capture, switches, kernel and counter bundle: request (STORED: answered with no GPU time), serve (inside one gpu_run --class profile job), show")
  p.add_argument("action", choices=("request", "serve", "show"))
  p.add_argument("--store", default=None, help="the store folder (default $BOLTBEAM_NCU_STORE, else the machine's own data/box.json where present; neither: refused)")
  p.add_argument("--replay", help="request: the build's bin/llama-node-replay (the build: it and the libraries beside it, hashed)")
  p.add_argument("--capture", help="request: a node capture (node.NAME.cK.json; session-ab --capture-turns with GGML_CUDA_EXT_KERNELS_CAPTURE_NODES in the arm)")
  p.add_argument("--kernel", help="request: a regex on the kernel's name (ncu --kernel-name regex:)")
  p.add_argument("--bundle", help="request: a counter bundle of counter_registry.json ncu_bundles (memory, stalls, sites, kernel_diff)")
  p.add_argument("--env", action="append", help="request: KEY=VALUE for the replay, an arm's switch (repeatable; a file value is keyed by its bytes)")
  p.add_argument("--cache-control", choices=("all", "none"), default="all", help="request: ncu --cache-control")
  p.add_argument("--repeat", type=int, default=3, help="request: node runs a replay (every launch profiled)")
  p.add_argument("--target", default="nvidia_sm120"); p.add_argument("--by", default=None, help="request: who asked (an agent's name)")
  p.add_argument("--mem-max", default="8G", help="serve: ncu-collect --mem-max (the user's scope)"); p.add_argument("--ncu", default="ncu")
  p.add_argument("--dry-run", action="store_true", help="serve: the groups and their commands, nothing profiled")
  p.add_argument("--pending", action="store_true", help="show: the requests not yet served")
  p.add_argument("--warp-ring",type=int,nargs=3,metavar=("ROWS","CHUNK","SLOTS"),help="show --group: equal-budget alternatives for a staged activation and per-warp weight ring")
  p.add_argument("--group", action="append", help="group ID from serve --dry-run (repeatable). Restrict serve to those groups, or show their launch limits.")
  p.add_argument("--program",help="show --pair: compare weight and per-block activation demand to measured L2 reads for a matching staged projection program")
  p.add_argument("--pair", nargs=2, action="append", metavar=("BASE","TEST"), help="show: compare two stored single-kernel keys on the same capture and cache regime")
  p.set_defaults(fn=cmd_ncu_store)
  p = sub.add_parser("ncu-import", help="import an 'ncu --page raw --csv' export into boltbeam.ncu_kernel_counters.v1")
  p.add_argument("csv"); p.add_argument("--side", required=True, choices=("ours", "reference"))
  p.add_argument("--target-stdout", help="the target's stdout with 'SHAPE role M kernels' lines (when there is no NVTX)")
  p.add_argument("--out", default=None); p.set_defaults(fn=cmd_ncu_import)
  p = sub.add_parser("ncu-audit", help="ours vs reference per shape: kernel facts, roofline, the gap by known limiter + UNEXPLAINED, research queue")
  p.add_argument("--profile-loads", metavar="SIGNED_MANIFEST", help="profiled reads by family from --counters of captured region-time; missing families exit 2")
  p.add_argument("--profile-math",metavar="MANIFEST",help="compare logical operand bytes for the same captured launch to issued load sectors")
  p.add_argument("--sample-from",help="with --profile-loads, plan dispatch sampling from one signed session-ab and its log")
  p.add_argument("--sample-session",help="write the original prefix and independent cold requests, or the full witness for an archived CHECK. --profile-math previews direct reads from verified spans.")
  p.add_argument("--counters", action="append", default=None, help="ncu counters JSON, or store:KEY (an ncu-store record) (ours and reference; repeatable); with --pair, or --collect instead")
  p.add_argument("--extract", default=None, help="with --pair and --target: a session-map --extract record (with --generated): --weights from the two kernels' records")
  p.add_argument("--weights", default=None, help="with --pair and --target: REF=OURS weight formats (data/formats.json rows) for kernel-diff's weight_format_wider class")
  p.add_argument("--dims-from", help="JSON rows with role, n, k (e.g. the kernel audit's vllm_gemm.json)")
  p.add_argument("--pair", help="REFERENCE=OURS parts of two kernel names: any two kernels side by side (time, executed instructions by opcode, stalls), ours - reference ranked (the lines with --out, else the record alone); "
                 "with --target, kernel-diff: the chip's absolute memory counters ranked by tier then ratio, each side's extra loop-body global loads (--source), the window's KV "
                 "and mask facts (--captured), and the causes they show with their generator terms (data/counter_registry.json kernel_diff); a missing fact named with its command")
  p.add_argument("--source", action="append", help="with --pair: an ncu-collect --source-counters source page (REPORT.source.csv) holding one of the two kernels (repeatable): "
                 "per SASS line its warp-stall samples, reasons and the producer a scoreboard stall waits on; short_sb split shared memory / MUFU / other")
  p.add_argument("--lines", type=int, default=20, help="with --source: the top lines a kernel (default 20)")
  p.add_argument("--collect", default=None, help="with --pair and --target, then -- TARGET: kernel-diff in one step: both arms profiled here on the same target command, "
                 "one ncu-collect each (sections + SourceCounters + the chip's data/counter_registry.json kernel_diff counters; from the start, kernel replay: a small "
                 "target such as region-time, not an engine that fills the card) into this folder; {side} in a target argument becomes reference / ours")
  p.add_argument("--captured", default=None, help="with --pair --target: a capture of the window (session-ab --capture-turns) for its KV bytes and mask live fraction "
                 "(default: the target's own --captured)")
  p.add_argument("--launch-skip", type=int, default=None, help="with --collect: matching launches skipped first, each arm (past its warm-up)")
  p.add_argument("--launch-count", type=int, default=None, help="with --collect: matching launches profiled, each arm")
  p.add_argument("--kernel-name-base", choices=("function", "demangled", "mangled"), default="function", help="with --collect: what the name parts match (ncu's --kernel-name-base)")
  p.add_argument("--mem-max", default=MEM_MAX, help="with --collect: ncu-collect --mem-max")
  p.add_argument("--no-sudo", action="store_true", help="with --collect: ncu-collect --no-sudo")
  p.add_argument("--ncu", default="ncu")
  p.add_argument("target_cmd", nargs="...", help="with --collect: -- the target command both arms run under ncu")
  p.add_argument("--lowering", help="boltbeam.gemm_lowering_facts.v1 (roofline + rows bucket)")
  p.add_argument("--target", help="the chip (data/targets.json id): a GEMM audit's machine, or --pair's kernel_diff counter rows")
  p.add_argument("--gemm-rows-per-token", type=int, default=2)
  p.add_argument("--sass", action="append", help="KERNEL_PREFIX=path.sass static opcode census (repeatable)")
  p.add_argument("--census", action="append", help="JSON {kernel_prefix: {OPCODE: count}} (repeatable)")
  p.add_argument("--markdown"); p.add_argument("--out", default=None); p.set_defaults(fn=cmd_ncu_audit)
