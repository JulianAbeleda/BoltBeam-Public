from __future__ import annotations

import json, pathlib, sys, statistics, subprocess, re
from boltbeam.core.refused import Refused

from boltbeam.cli._common import _write, _fail, _load_json, _run_manifest_defaults, _write_report, _report_output_args, _compare_report
from boltbeam.target.targets import get_target, need_target_id
from boltbeam.collectors import time_budget as tb
from boltbeam.collectors.engine_families import provider_name
from boltbeam.core.refused import owner_import, owner_rows, owner_rows_sha256   # owner tooling (exp only), refused by name where absent

def load(path): return _load_json(path) if path else None

def _record_command(p, fn):
  p.add_argument("--out", help="write the record here (JSON)")
  p.set_defaults(fn=fn)

def _save_report(path, report, **options):
  if path: pathlib.Path(path).write_text(json.dumps(report, indent=1, **options) + "\n")


def _register_trace_imports(sub) -> None:
  p = sub.add_parser("schedule-trace", help="ingest a scheduler trace -> diagnose occupancy_starved/materialization/fused_ok + fix")
  p.add_argument("trace", help="schedule trace JSON from tinygrad extra/qk_schedule_trace.py")
  p.add_argument("--peak-gbs", type=float, required=True, help="the traced GPU's peak bandwidth, GB/s")
  p.add_argument("--out", default=None); p.set_defaults(fn=cmd_schedule_trace)

  p = sub.add_parser("import-hw-trace", help="convert a provider/backend kernel CSV into boltbeam.hw_trace.v1")
  p.add_argument("csv", help="kernel stats/trace CSV from a BoltBeam-supported backend adapter")
  p.add_argument("--provider", required=True, choices=["llama", "arkey"], type=provider_name, help="runtime provider that produced the trace")
  _trace_import_args(p, "prefill", "provider/boltbeam")
  p.add_argument("--backend-id", default="amd_kernel_csv",
                 help="private backend adapter id used for this import; backend counter names are normalized before output")
  p.add_argument("--peak-gbs", type=float, default=None, help="HBM peak GB/s used by downstream roofline analysis; defaults to the target's")
  p.add_argument("--llama-bench-json", default=None, help="optional llama-bench -o json output for wall elapsed/tok/s")
  p.add_argument("--tinygrad-trace-json", default=None, help="optional tinygrad timing JSON for wall elapsed/tok/s normalization")
  p.add_argument("--weight-inventory", default=None, help="optional weight_inventory.json for estimated physical bytes")
  p.add_argument("--backend-json", default=None, help="optional backend JSON with transfer/allocation data")
  p.add_argument("--memory-copy-csv", default=None, help="optional backend memory-copy stats/trace CSV")
  p.add_argument("--backend-counter-csv", help="optional backend counter CSV; output counters use BoltBeam-normalized names")
  p.add_argument("--out", default=None, help="write hardware trace JSON here instead of stdout")
  p.add_argument("--timing-out", help="write raw-normalized timing trace JSON here; defaults next to --out as timing_trace.json")
  p.set_defaults(fn=cmd_import_hw_trace)

  p = sub.add_parser("import-ncu", help="convert an Nsight Compute CSV into boltbeam.hw_trace.v1")
  p.add_argument("csv", help="CSV exported by NVIDIA Nsight Compute")
  _trace_import_args(p, "decode", "nvidia/ncu", target_help=" (no chip is assumed)")
  p.add_argument("--out", default=None, help="write hardware trace JSON here instead of stdout")
  p.set_defaults(fn=cmd_import_ncu)



def cmd_schedule_trace(args) -> int:
  from boltbeam.trace.schedule_trace import ingest_schedule_trace
  _write(ingest_schedule_trace(_load_json(args.trace), peak_gbs=args.peak_gbs), args.out)
  return 0

def _trace_import_args(p, workload, provider_id, *, target_help=""):
  p.add_argument("--run", default=None, help="optional run directory; fills model/target/workload and defaults --out to hw_trace.json")
  p.add_argument("--model-id", default=None, help="BoltBeam model id for the trace; required unless --run supplies it")
  p.add_argument("--target-id", default=None, help="target id for the trace; required unless --run supplies one" + target_help)
  p.add_argument("--workload", choices=["decode", "prefill"], help=f"workload represented by the trace; defaults to run workload or {workload}")
  p.add_argument("--context", type=int, default=None, help="prompt/context tokens represented by this trace")
  p.add_argument("--provider-id", default=None, help=f"provider id to stamp in the trace; defaults to {provider_id}")





def cmd_import_hw_trace(args) -> int:
  from boltbeam.artifacts.llama_rocprof import timing_trace_from_rocprof_csv
  from boltbeam.artifacts.tinygrad_rocprof import timing_trace_from_tinygrad_rocprof_csv
  from boltbeam.trace.hw_trace import timing_trace_to_hw_trace
  def convert(csv, **options):
    provider = args.provider_id
    if provider is None:
      provider = "llama.cpp/boltbeam" if args.provider == "llama" else "tinygrad/boltbeam"
    options.update(provider_id=provider, peak_gbs=args.peak_gbs, weight_inventory=args.weight_inventory, memory_copy_csv=args.memory_copy_csv)
    if args.provider == "llama":
      timing = timing_trace_from_rocprof_csv(csv, **options, llama_bench_json=args.llama_bench_json, rocprof_json=args.backend_json)
    elif args.provider == "arkey":
      timing = timing_trace_from_tinygrad_rocprof_csv(csv, **options, tinygrad_trace_json=args.tinygrad_trace_json)
    else:
      raise ValueError(f"unknown provider {args.provider!r}")
    return timing_trace_to_hw_trace(timing, backend_counter_csv=args.backend_counter_csv, backend_id=args.backend_id, provider_id=provider)
  return _import_trace(args, "import-hw-trace", "prefill", convert)




def cmd_import_ncu(args) -> int:
  from boltbeam.profiler.importers.ncu import import_profiler_ncu_csv
  return _import_trace(args, "import-ncu", "decode", import_profiler_ncu_csv, provider_id=args.provider_id or "nvidia/ncu")


def _import_trace(args, command, workload, read, **options):
  run, out = _run_manifest_defaults(args, "hw_trace.json")
  if not (model := args.model_id or run.get("model_id")):
    return _fail(f"{command}: --model-id is required unless --run supplies one")
  try:
    target = need_target_id(args.target_id or run.get("target_id"), command)
    trace = read(args.csv, model_id=model, target_id=target, workload=args.workload or run.get("workload") or workload, context=args.context, **options)
  except (FileNotFoundError, KeyError, ValueError) as exc:
    return _fail(str(exc) if str(exc).startswith(command + ":") else f"{command}: {exc}")
  _write(trace, out)
  return 0

def _register_collect_hw_trace(sub) -> None:
  p = sub.add_parser("collect-hw-trace", help="run a BoltBeam provider trace collector and emit boltbeam.hw_trace.v1")
  p.add_argument("--provider", required=True, choices=["llama", "arkey"], type=provider_name, help="runtime provider to trace")
  p.add_argument("--run", default=None, help="optional run directory; fills model/target/workload and defaults --out to hw_trace.json")
  p.add_argument("--model", default=None, help="GGUF model path; required unless --run supplies one")
  p.add_argument("--model-id", default=None)
  p.add_argument("--target-id", default=None)
  p.add_argument("--workload", default=None, choices=["decode", "prefill"])
  p.add_argument("--context", type=int, default=512)
  p.add_argument("--max-context", type=int, default=4608)
  p.add_argument("--out", default=None, help="write hardware trace JSON here instead of stdout")
  p.add_argument("--timing-out", help="write raw-normalized timing trace JSON here; defaults next to --out")
  p.add_argument("--trace-dir", default=None, help="directory for raw backend outputs")
  p.add_argument("--prefix", default=None)
  p.add_argument("--llama-bench", default="llama-bench")
  p.add_argument("--tinygrad-root", help="tinygrad checkout (default: TINYGRAD_ROOT or recognized sibling)")
  p.add_argument("--python", default=".venv/bin/python")
  p.add_argument("--backend-tool", help="optional collector executable override; defaults to the resolved capability tool")
  p.add_argument("--sampler", help="collector id; default is resolved from provider + target capabilities")
  p.add_argument("--xcrun", default="xcrun", help="Apple developer-tool launcher for metal-system-trace")
  p.add_argument("--trace-time-limit", type=int, default=120)
  p.add_argument("--reuse-capture", action="store_true", help="normalize an existing complete backend capture without launching the runtime")
  p.add_argument("--backend-id", default="amd_kernel_csv")
  p.add_argument("--backend-counter-csv", default=None)
  p.add_argument("--weight-inventory", default=None)
  p.add_argument("--prefill-chunked", default="1")
  p.add_argument("--prefill-K", dest="prefill_k", type=int, help="optional bounded authority burst count")
  p.add_argument("--prefill-warmups", dest="prefill_warmups", type=int, default=None)
  p.add_argument("--prefill-rounds", dest="prefill_rounds", type=int, default=None)
  p.add_argument("--prefill-start-positions", dest="prefill_start_positions", default=None)
  p.add_argument("--prefill-whole-lengths", dest="prefill_whole_lengths", default=None)
  p.add_argument("--provider-id", default=None)
  p.add_argument("--peak-gbs", type=float, default=None, help="defaults to the target's registry bandwidth")
  p.add_argument("--env", action="append", default=[], help="extra provider env override KEY=VALUE")
  p.add_argument("--gpu-health", default="warn", choices=["off", "warn", "fail"],
                 help="check for missing render nodes, D-state GPU tasks, and stale GPU fd holders around collection")
  p.set_defaults(fn=cmd_collect_hw_trace)



def cmd_collect_hw_trace(args) -> int:
  from boltbeam.collectors.hw_trace import collect_hw_trace
  if args.run and args.out is None:
    from boltbeam.artifacts.run_io import run_dir
    args.out = str(run_dir(args.run) / "hw_trace.json")
  try:
    timing, trace, out, timing_out = collect_hw_trace(args)
  except (FileNotFoundError, KeyError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
    return _fail(f"collect-hw-trace: {exc}")
  _write(timing, str(timing_out))
  _write(trace, str(out))
  return 0

def _register_trace_reports(sub) -> None:
  from boltbeam.collectors.metal_native import add_arguments
  p = sub.add_parser("metal-measure", help="measure a run on this Mac's GPU with BoltBeam's own Metal kernels: "
                                           "probe_evidence.json and timing_trace.json, no Xcode needed")
  add_arguments(p)
  p.set_defaults(fn=cmd_metal_measure)

  p = sub.add_parser("metal-bandwidth", help="measure this Mac GPU's read-only memory speed, the number the speed limit needs")
  p.add_argument("--runs", type=int, default=1, help="whole runs of the read and matrix probes; the uncertainty is their spread at the best shape")
  p.set_defaults(fn=cmd_metal_bandwidth)

  p = sub.add_parser("compare-hw-trace", help="compare two boltbeam.hw_trace.v1 files, including timing and normalized counters")
  _comparison_args(p, "boltbeam.hw_trace.v1")
  _report_output_args(p, "comparison", "optional timing markdown report path")
  p.set_defaults(fn=cmd_compare_hw_trace)

  p = sub.add_parser("compare-substrate", help="compare hot packed-prefill GEMM substrate rows against a baseline trace")
  _comparison_args(p, "boltbeam.timing_trace.v1/hw_trace.v1")
  p.add_argument("--min-candidate-pct", type=float, default=3.0,
                 help="minimum candidate step percentage for a packed GEMM row to appear in the hot table")
  _report_output_args(p, "substrate comparison")
  p.set_defaults(fn=cmd_compare_substrate)

  p = sub.add_parser("profiler-report", help="model-aware profiler report over hw_trace: top kernels, speed-of-light, roofline, causal verdict, missing evidence")
  p.add_argument("trace", help="boltbeam.hw_trace.v1 JSON")
  p.add_argument("--target-id", default=None, help="override target id (else from trace)")
  p.add_argument("--top", type=int, default=5, help="number of hot kernels to detail")
  p.add_argument("--baseline", default=None, help="optional baseline hw_trace.v1 for more-work-vs-lost-efficiency")
  p.add_argument("--roofline-input", help="optional current-model JSON with measured/raw_ceiling/practical_ceiling/metric and bases")
  p.add_argument("--tiered-roofline", help="optional route-aware roofline-theoretical --throughput JSON for operand/cache-tier reporting")
  _report_output_args(p, "report")
  p.set_defaults(fn=cmd_profiler_report)

  p = sub.add_parser("prefill-role-trace", help="extract one prefill role and require memory/VALU/MFMA counter coverage")
  p.add_argument("trace", help="BoltBeam timing/hw trace JSON")
  p.add_argument("--role", required=True, help="role to isolate, e.g. ffn_gate_up")
  p.add_argument("--quant", default=None, help="quant to isolate, e.g. Q4_K")
  p.add_argument("--shape", default=None, help="optional M,N,K shape, e.g. 512,17408,5120")
  p.add_argument("--weight-inventory", help="optional weight inventory used for exact bytes and llama grid-to-role matching")
  p.add_argument("--rows-per-grid-x", type=int, default=4, help="llama mul_mat_q role mapping: output rows per grid_x entry")
  _report_output_args(p, "role trace", "optional markdown role trace")
  p.set_defaults(fn=cmd_prefill_role_trace)




def cmd_metal_bandwidth(args) -> int:
  from boltbeam.collectors.metal_bandwidth import run_cli
  return run_cli(args)


def cmd_metal_measure(args) -> int:
  from boltbeam.collectors.metal_native import run_cli
  return run_cli(args)


def _comparison_args(p, trace_schema):
  p.add_argument("--baseline", required=True, help=f"baseline {trace_schema} JSON, usually llama.cpp")
  p.add_argument("--candidate", required=True, help=f"candidate {trace_schema} JSON, usually tinygrad")
  p.add_argument("--context", type=int, default=None, help="context length to compare; defaults to the candidate's first context")





def cmd_compare_hw_trace(args) -> int:
  from boltbeam.trace.hw_trace import command_buffer_compare_markdown, compare_hw_traces
  from boltbeam.trace.timing_compare import compare_markdown
  def markdown(report):
    return compare_markdown(report["timing_compare"]) + "\n" + command_buffer_compare_markdown(report)
  return _compare_report(args, "compare-hw-trace", compare_hw_traces, markdown)




def cmd_compare_substrate(args) -> int:
  from boltbeam.trace.substrate_compare import compare_substrate, substrate_markdown
  return _compare_report(args, "compare-substrate", compare_substrate, substrate_markdown,
                         min_candidate_pct=args.min_candidate_pct)




def cmd_profiler_report(args) -> int:
  from boltbeam.profiler.report import profiler_report, profiler_report_markdown
  try:
    baseline = _load_json(args.baseline) if args.baseline else None
    report = profiler_report(_load_json(args.trace), target_id=args.target_id, top=args.top, baseline=baseline,
                             roofline_input=_load_json(args.roofline_input) if args.roofline_input else None,
                             tiered_roofline=_load_json(args.tiered_roofline) if args.tiered_roofline else None)
  except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
    return _fail(f"profiler-report: {exc}")
  return _write_report(args, report, profiler_report_markdown)




def cmd_prefill_role_trace(args) -> int:
  from boltbeam.experiment.prefill_role_trace import prefill_role_trace_markdown, prefill_role_trace_report
  try:
    report = prefill_role_trace_report(_load_json(args.trace), role=args.role, quant=args.quant, shape=args.shape,
                                       weight_inventory=args.weight_inventory, rows_per_grid_x=args.rows_per_grid_x)
  except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
    return _fail(f"prefill-role-trace: {exc}")
  return _write_report(args, report, prefill_role_trace_markdown)


def _register_time_budget(sub) -> None:
  p = sub.add_parser("time-budget", help="Break down request time by kernel family, copy, GPU idle cause and host work from NSys SQLite.")
  p.add_argument("trace", help="an nsys capture's sqlite export (capture.sqlite)")
  p.add_argument("--wall-ms", type=float, default=None, help="the client's wall time for the request (default: from --driver, else unknown)")
  p.add_argument("--driver", help="Prefill JSON line or MTP driver output file providing request span, wall time and decode counts.")
  p.add_argument("--session", help="Instead of --driver, use the traced RECORD@ARM attribution turns tagged with --window.")
  p.add_argument("--window", default=None, help="with --session: the capture window the trace is (the record tags its turns with it)")
  p.add_argument("--k", type=int, default=None, help="with --session: the draft count the run asked (--spec-draft-n-max); required when its turns drafted")
  p.add_argument("--request", type=int, default=None, help="with --driver: which timed request (default: the median wall; a decode: the median tok/s)")
  p.add_argument("--untraced", help="Matching driver output without profiling, using the same prompt, depth and k to measure overhead.")
  p.add_argument("--model", default=None, help="a decode: the model file or folder, for the weight bytes a verify forward reads")
  p.add_argument("--draft", default=None, help="a decode: the MTP draft head's GGUF, for the weight bytes a draft pass reads")
  p.add_argument("--spans-from-trace", action="store_true", help="Infer missing spans from client durations and final GPU work.")
  p.add_argument("--prompt-from-counts", action="store_true", help="Infer missing first-token mark using the shortest prefix consistent with decode counts.")
  p.add_argument("--target", default=None, help="a decode: the GPU's target id (data/targets.json), for its measured read rate")
  p.add_argument("--engine", action="append", required=True, help="kernel family rows to read (data/kernel_registry.json engines: a fork, then its root), in order; repeatable")
  p.add_argument("--vendor", default="nvidia", help="the GPU vendor's rows (target/vendors.py; nsys traces are nvidia)")
  p.add_argument("--gap-ms", type=float, default=None, help="a prefill: attribute idle gaps at least this long one by one (default time_budget.GAP_MS, a named constant); a decode attributes every gap")
  p.add_argument("--step-marker", help="decode-only trace: one exact short kernel name executed once per step")
  p.add_argument("--compare-map", nargs=4, metavar=("LAUNCH_FIT","BAND","REFERENCE_LOG","TRACE_LOG"),help="compare isolated step trace against session-map, using unprofiled REF receipt")
  p.add_argument("--pair-family", action="append", nargs=2, metavar=("TRACE_FAMILY","MAP_MEMBERS"),help="comma-separated exclusive map rows, stock_q8 names the stock aggregate")
  p.add_argument("--control-pair", action="append", nargs=2, metavar=("ENABLED_LOG","DISABLED_LOG"),help="ordered replay control pairs, with width and step confounders reported")
  p.add_argument("--logical-read",nargs=3,action="append",metavar=("FULL_REGEX","MIN_BYTES","MAX_BYTES"),help="Logical byte bounds per launch over summed trace durations, by symbol")
  p.add_argument("--width-witness",help="one regex capture group for branch width between step markers")
  p.add_argument("--launch-requests",nargs=2,metavar=("MANIFEST","SYMBOL_REGEX"),help="audit manifest PDL requests, not effective launch flags")
  _record_command(p, cmd_time_budget)


def cmd_time_budget(args) -> int:
  compare = getattr(args,"compare_map",None)
  controls = getattr(args,"control_pair",None) or []
  witness,requests=getattr(args,"width_witness",None),getattr(args,"launch_requests",None)
  reads=getattr(args,"logical_read",None)
  if (controls or witness is not None or requests or reads) and not compare: return _fail("comparison options require --compare-map")
  if bool(compare)!=bool(getattr(args,"pair_family",None)) or (compare and not args.step_marker): return _fail("comparison requires --step-marker, --compare-map and --pair-family")
  if getattr(args, "step_marker", None) is not None and (not args.step_marker.strip() or args.driver or args.session or args.window or args.untraced):
    return _fail("--step-marker requires an isolated decode trace without driver, window, session or untraced arguments")
  from boltbeam.report.plain import time_budget_words
  if len(missing := tb.unknown_engines(args.engine)) == len(args.engine):  # a fork without rows of its own reads its root's
    return _fail(f"BoltBeam has no kernel family rows for {', '.join(missing)}; engines it has rows for: {', '.join(tb.engine_names())}")
  kw = dict(engine=args.engine, vendor=args.vendor, **({"gap_ms": args.gap_ms} if args.gap_ms is not None else {}),
            what=f"from {pathlib.Path(args.trace).name}")
  from boltbeam.collectors.engine_common import json_lines  # a profiler's own lines may sit among the driver's
  lines = json_lines(pathlib.Path(args.driver).read_text()) if args.driver else []
  if args.session:
    from boltbeam.workflow.session_ab import attribution_runs
    from boltbeam.collectors.replay import flag_value
    from boltbeam.workflow import tune
    runs = attribution_runs(json.loads(pathlib.Path(args.session.partition("@")[0]).read_text()), args.session.partition("@")[2])
    asked = flag_value(list(runs[0].get("command") or []), (((tune.table()["engines"].get(tb.engine_keys(args.engine)[-1]) or {}).get("draft") or {}).get("count") or "",)) if runs else None
    if asked is not None and args.k is not None and str(args.k) != asked:
      return _fail(f"time-budget: --k {args.k} is not the run's own draft count (its command: {asked})")
    args.k, args.prompt_from_counts = int(asked) if asked is not None else args.k, True  # a session-ab turn's first text is no token mark: the counts place the prompt
    try:
      from boltbeam.collectors.session_ab import run_model_drafted
      model = run_model_drafted(runs[0], pathlib.Path(args.session.partition("@")[0]).parent, tb.engine_keys(args.engine)[-1]) if runs and args.window else {}
    except ValueError as exc:
      return _fail(f"time-budget: {exc}")
    rows = tb.session_rows(runs[0]["turns"], args.window, args.k or 0, model) if runs and args.window else []
    if not rows or (args.k is None and any(r["spec"]["draft_tokens"] for r in rows)):
      return _fail("time-budget: --session RECORD@ARM needs a traced run of that arm, --window naming its turns, and --k when they drafted")
    return _decode_time_budget(args, rows, [], kw)
  if rows := [r for r in lines if (r.get("span_ns") or args.spans_from_trace) and "spec" in r and r.get("decode_tok_s")]:
    return _decode_time_budget(args, rows, lines, kw)
  if args.driver:
    line = json.loads(pathlib.Path(args.driver).read_text().strip().splitlines()[-1])
    walls = line.get("wall_samples_ms") or []
    i = args.request if args.request is not None else (walls.index(statistics.median_low(walls)) if walls else 0)
    rec = tb.request_budget(args.trace, line, i, **kw)
    if rec is None:
      return _fail("the driver line has no request span for that request, or the trace no clock origin: pass --wall-ms instead")
  else:
    tl = tb.timeline_from_nsys(args.trace)
    if marker := getattr(args,"step_marker",None):
      kw.update(decode=True); kw.setdefault("gap_ms",0)
    rec = tb.budget(tl, wall_ms=args.wall_ms, **kw)
    if marker:
      count = sum(k[2] == marker for k in tl.kernels)
      if not count or not rec.get("sums"): return _fail("missing step marker or unreconciled budget")
      if compare:
        from collections import Counter
        src,band,log,traced = compare
        from boltbeam.core.canonical import sha256_file
        try:
          base = json.loads(pathlib.Path(src).read_text())[band]
          def receipt(path):
            rows = (json.loads(s[4:]) for s in pathlib.Path(path).read_text().splitlines() if s.startswith("REF "))
            r, = (v for v in rows if v["r"]>0)
            tb.check_histogram(r)
            return r
          ref, tr = receipt(log),receipt(traced)
          if any(ref[k]!=tr[k] for k in ("n","steps","tokens","widths","first_eos")): return _fail("reference trace and replay differ")
          if ref["steps"]!=count: return _fail("reference step counts differ")
          counts = Counter(tb.launch_families(tl.kernels,tb.families_for(args.engine,args.vendor,decode=True)))
          cmp = tb.compare_steps(base,rec,counts,count,ref["ms_step"],args.pair_family)
          if reads: cmp["logical_reads"]=dict(scope="Supplied logical payload over summed launch durations including overlap and waits. No DRAM counters.",symbols=tb.logical_reads(tl.kernels,reads,count))
          if witness is not None: cmp["width_intervals"]=tb.width_intervals(tl.kernels,marker,witness,ref["widths"])
          if requests:
            path=pathlib.Path(requests[0])
            cmp["launch_requests"]=dict(tb.launch_requests(json.loads(path.read_bytes())["entries"],requests[1]),source=str(path),sha256=sha256_file(path))
          cmp["controls"]=[tb.compare_control(receipt(on),receipt(off),ref["n"],on,off) for on,off in controls]
          rec["comparison"] = dict(cmp,inputs={p:sha256_file(pathlib.Path(p)) for p in (src,log,traced,args.trace,*(path for pair in controls for path in pair))},band=band,reference=ref,base_replay=base["replay"])
        except (KeyError,ValueError,TypeError,OSError,re.error) as e: return _fail(f"invalid comparison or repeated family: {e}")
      print(json.dumps(dict(marker=marker, steps=count, launches=len(tl.kernels), launches_step=len(tl.kernels)/count,
            ms_step={**{r["family"]:r["ms"]/count for r in rec["families"]},
                     **{k:rec[k]/count for k in ("window_ms","exposed_copy_ms","idle_ms","kernels_ms")}})))
  _save_report(args.out, rec)
  got = time_budget_words(rec)
  print(got["line"])
  for l in got["lines"]: print("  " + l)
  from boltbeam.report.plain import budget_unfit, words
  unknown_row = words()["time_budget"]["rows"]["host"] if budget_unfit(rec) else None
  print("| part | ms |\n|---|---|")
  for label, v in got["rows"]:
    print(f"| {label} | {'unknown' if v is None and label == unknown_row else '-' if v is None else f'{round(v, 1) + 0.0:,.1f}'} |")
  return 0


def _decode_time_budget(args, rows:list[dict], lines:list[dict], kw:dict) -> int:
  """time-budget of one decode request of an MTP driver's output (rows: its decode rows; lines: every JSON line, the
  engine's among them): its steps, what bounds them, the capture overhead."""
  from boltbeam.collectors.engine_common import json_lines
  from boltbeam.report.plain import time_budget_decode_words, time_budget_words, words
  speeds = [r["decode_tok_s"] for r in rows]
  i = args.request if args.request is not None else speeds.index(statistics.median_low(speeds))
  if not 0 <= i < len(rows):
    return _fail(f"the driver output has {len(rows)} decode requests; --request {i} is not one of them")
  row = rows[i]
  try:
    block = _block_row(args, int(row.get("k") or 0))
    read = _decode_read(args, row, lines, block)
  except (Refused, ValueError, OSError) as exc:
    return _fail(f"time-budget: {exc}")
  overhead = _decode_overhead(row, rows, json_lines(pathlib.Path(args.untraced).read_text()) if args.untraced else None)
  kw = {k: v for k, v in kw.items() if k != "gap_ms"}  # a decode attributes every gap
  more = {}
  if args.model:  # the output row in f32: a read of whole rows is a result, other reads are layers handed to the host
    from boltbeam.profile.loaders import profile_from_model
    more["output_row_bytes"] = 4 * (profile_from_model(args.model).vocab_size or 0) or None
  if args.spans_from_trace:
    tl = tb.timeline_from_nsys(args.trace)
    more = {"tl": tl, "trace_span": tb.spans_from_trace(tl, [r["wall_s"] * 1e3 for r in rows])[i]}
  rec = tb.request_decode_budget(args.trace, row, read=read, overhead=overhead, input_rows=_input_rows(args, int(row.get("k") or 0)),
                                 prompt_from_counts=args.prompt_from_counts, engine_row=block, **more,
                                 **{**kw, "what": f"one decode request ({row.get('prompt')}, {row.get('depth')}, k={row.get('k')}), from {pathlib.Path(args.trace).name}"})
  if rec is None:
    return _fail("the trace has no clock origin (TARGET_INFO_SESSION_START_TIME): the request's span cannot be placed in it")
  _save_report(args.out, rec)
  if args.session and args.model:
    print("  " + words()["time_budget"]["decode"]["why"]["session_no_bound"])
  if not rec["decode"].get("refused"):  # a refused cut prints no shares
    print(time_budget_words(rec)["line"])
  for line in time_budget_decode_words(rec):
    print("  " + line)
  return 0


def _block_row(args, k:int) -> dict | None:
  """The decode row for a block draft head (kernel_ledger.draft_row: its header states the engine row's block_draft meta,
  one pass drafts a block), from --draft, else the --session record's own draft file; None for any other head."""
  from boltbeam.workflow import kernel_ledger as kl, session_map as sm
  from boltbeam.workflow.offload import header_table
  path, _, arm = (args.session or "").partition("@")
  got = sm.record_inputs(json.loads(pathlib.Path(path).read_text()), arm, pathlib.Path(path).parent, args.engine, {"draft": True}) if args.session and not args.draft else {}
  if got.get("unread"):
    raise ValueError(f"the run's draft file was not read: {got['unread']}")
  head = header_table(args.draft) if args.draft else got.get("draft")
  row = kl.draft_row(tb.decode_row(args.engine) or {}, head, k) if head and k else {}
  return row if row.get("block") else None


def _decode_read(args, row:dict, lines:list[dict], block:dict | None = None) -> dict | None:
  """What bounds a step: the weight bytes a verify of the engine's own tokens per verify (1 + draft tokens / verify steps,
  through the model's saved routing profile when there is one) and a draft pass read, at the GPU's measured read rate.
  Where the weights went, as the engine's row says to read it: its weight buffers in the driver's engine line for this
  k (residency_ok); an engine whose row reads none gives the bound with residency "not checked". {"refused": key}
  when it is read and not every weight is on the GPU, or cannot be read; None without --model and --target."""
  if not (args.model and args.target): return None
  from boltbeam.profile.loaders import profile_from_model
  from boltbeam.roofline import forward_read as fr, routing_profile
  spec = row.get("spec") or {}
  if spec.get("draft_tokens") and not spec.get("drafts"): return {"refused": "no_drafts_counter"}
  if block: return {"refused": "block_pass_bytes"}
  rule = (tb.decode_row(args.engine) or {}).get("residency")
  checked = "not checked: BoltBeam does not read where this engine put its weights"
  if rule:
    eng = next((l["engine"] for l in lines if isinstance(l.get("engine"), dict) and l["engine"].get("k") == row.get("k")), None)
    if eng is None: return {"refused": "no_engine_line"}
    got = residency_ok(eng.get("residency") or {}, rule["host_buffers"], _host_table_bytes(args.model),
                       _host_table_bytes(args.draft) if args.draft else 0.0, bool(row.get("k")))
    if got is not True: return {"refused": got}
    checked = "read: the target model's and the draft head's weight buffers hold no weight in host memory beyond their host input tables"
  w = 1.0 + spec["draft_tokens"] / spec["drafts"] if spec.get("drafts") else 1.0
  found = routing_profile.find(args.model)
  v = fr.verify_bytes(profile_from_model(args.model).to_json(), w, found["layers"] if found else None)
  d = fr.draft_bytes(args.draft) if args.draft else None
  return {**fr.measured_read(args.target), "verify_bytes": v["bytes"], "verify_tokens": w, "draft_bytes": d and d["bytes"],
          "how": v["how"] + ("; " + d["how"] if d else ""), "residency": checked}


def residency_ok(r:dict, host:str, target_tables:float, draft_tables:float = 0.0, draft:bool = False) -> bool | str:
  """True when the weight buffers the driver read (residency) put nothing in host memory but each model's host input
  tables: per model (the target, and with a draft head its own), the MiB of every host-memory buffer (host: the engine
  row's pattern) at most its tables' bytes, within the print's own rounding (rounding_mib). Else the refusal's key."""
  import re
  if not r.get("target") or (draft and not r.get("draft")): return "residency_not_read"
  for part, tables in (("target", target_tables), ("draft", draft_tables)):
    held = sum(v for n, v in (r.get(part) or {}).items() if re.search(host, n))
    if (held - (r.get("rounding_mib") or {}).get(part, 0.0)) * 2**20 > tables:
      return "not_all_on_gpu"
  return True


def _host_table_bytes(model:str) -> float:
  """The bytes of the model file's host input tables (workflow/recommend.HOST_ONLY), as stored."""
  if not str(model).endswith(".gguf"): return 0.0
  import math
  from boltbeam.profile.gguf import read_gguf_split
  from boltbeam.profile.weight_ledger import _physical_bytes
  from boltbeam.workflow.recommend import HOST_ONLY
  return float(sum(_physical_bytes(math.prod(d), t, tensor_name=n) for n, d, t, _ in read_gguf_split(model)[1] if n.split(".")[0] in HOST_ONLY))


def _input_rows(args, k:int) -> dict[str, int]:
  """The per-token uploads a copy is matched against (time_budget.input_copies): each host input table of the model
  file (workflow/recommend.HOST_ONLY), its row's bytes on the way in (its elements x the engine row's
  host_rows_element_bytes), and with a draft head (k > 0) and an engine row that uploads one, the draft context's hidden
  row (the model's embedding_length x the same bytes). {} when the engine keeps no host table or no GGUF was given."""
  row = tb.decode_row(args.engine) or {}
  per = row.get("host_rows_element_bytes")
  if not (per and args.model and str(args.model).endswith(".gguf")): return {}
  from boltbeam.profile.gguf import read_gguf_split
  from boltbeam.workflow.recommend import HOST_ONLY
  kv, tensors, _ = read_gguf_split(args.model)
  out = {n.split(".")[0]: int(dims[0]) * per for n, dims, _, _ in tensors if n.split(".")[0] in HOST_ONLY and len(dims) == 2}
  if k and row.get("draft_hidden_rows") and (width := kv.get(f"{kv.get('general.architecture')}.embedding_length")):
    out["draft_hidden"] = int(width) * per
  return out


def _decode_overhead(row:dict, traced:list[dict], untraced:list[dict] | None) -> dict:
  """The capture's overhead: every prompt at this request's draft count and depth, traced against untraced (the
  engine's own decode tok/s, paired by prompt); the median pair's said in replay_overhead's words, every pair kept."""
  from boltbeam.collectors.replay_overhead import overhead_words
  if untraced is None: return {"pct": None, "words": None, "why": "no_untraced"}
  same = lambda r: (r.get("k"), r.get("depth")) == (row.get("k"), row.get("depth")) and r.get("decode_tok_s")  # noqa: E731
  base = {r.get("prompt"): r["decode_tok_s"] for r in untraced if same(r)}
  pairs = {r["prompt"]: 100.0 * (base[r["prompt"]] / r["decode_tok_s"] - 1) for r in traced if same(r) and r.get("prompt") in base}
  if not pairs: return {"pct": None, "words": None, "why": "untraced_no_row"}
  pct = statistics.median(pairs.values())
  return {"pct": pct, "words": overhead_words(pct, f"the untraced run (median of {len(pairs)} prompts)"), "pairs": pairs,
          "range": [min(pairs.values()), max(pairs.values())], "k": row.get("k"), "depth": row.get("depth"),
          "how": "the engine's own decode tok/s per prompt at this draft count and depth, traced against untraced"}


def cmd_context_audit(args) -> int:
  from boltbeam.workflow import context_audit as ca
  from boltbeam.workflow.diff import DiffRefused
  path = pathlib.Path(args.record)
  if (row := tb.decode_row(args.engine)) is None:
    return _fail(f"BoltBeam has no decode row for {', '.join(args.engine)} (data/kernel_registry.json): the step rule comes from it")
  try:
    out = ca.audit({"source": path.name, **json.loads(path.read_text())}, engine=args.engine[-1], row=row, base=path.parent)
  except (Refused, DiffRefused) as exc:
    return _fail(f"context-audit: {exc}")
  except (KeyError, TypeError, ValueError, AttributeError) as exc:  # a record that lacks or mistypes a field: said, never a traceback
    return _fail(f"context-audit: the record is malformed ({type(exc).__name__}: {exc}); docs/context-audit.md lists its fields")
  _save_report(args.out, out)
  print("\n".join(ca.lines(out)))
  return 0 if out["ok"] else 1


LOWERING_HELP = "gemm-space's lowering facts (boltbeam.gemm_lowering_facts.v1): whether it admits a float row's shape"


def _lowering(path:str | None):
  """The lowering facts kernel-ledger and session-map hand the ledger (kernel_ledger.coverage), or None."""
  from boltbeam.search.gemm_strategy import GemmLowering
  return GemmLowering.from_json(json.loads(pathlib.Path(path).read_text())) if path else None


def cmd_kernel_ledger(args) -> int:
  from boltbeam.roofline import limit
  from boltbeam.workflow import kernel_ledger as kl
  paths = [c.partition("@")[0] for c in args.capture] + [p for p in (args.model, args.draft, args.lowering, args.session, args.manifest, args.routing, *(args.counters or [])) if p]
  if missing := [p for p in paths if not pathlib.Path(p).is_file()]:
    return _fail(f"kernel-ledger: no such file: {', '.join(missing)}")
  if bad := tb.unknown_engines(args.engine):
    return _fail(f"kernel-ledger: data/kernel_registry.json has no rows for {', '.join(bad)}: the steps and the join come from them")
  if (target := next((t for t in limit.targets()["targets"] if t["id"] == args.target), None)) is None:
    return _fail(f"kernel-ledger: no target {args.target} (python -m boltbeam.workflow.screen targets lists them)")
  if not kl.shape_rows(args.engine, args.target):
    return _fail(f"kernel-ledger: {', '.join(args.engine)} has no shapes rows (data/kernel_registry.json): no output layer to cut steps by, no join")
  if len(args.untraced_ms or []) not in (0, len(args.capture)) or len(args.counters or []) not in (0, len(args.capture)):
    return _fail("kernel-ledger: give --untraced-ms and --counters once per capture, in the captures' order, or not at all")
  if bool(args.session) != bool(args.window) or (args.window and len(args.window) != len(args.capture)):
    return _fail("kernel-ledger: give --session with one --window per capture (the window its turns are tagged with), or neither")
  low = _lowering(args.lowering)
  from boltbeam.collectors import replay
  turns = replay.llama_turns(load(args.session)["turns"]) if args.session else None
  caps = []
  for i, (p, _, d) in enumerate(c.partition("@") for c in args.capture):
    tw = [t for t in turns if t["window"] == args.window[i]] if turns else None
    if turns and not tw:
      return _fail(f"kernel-ledger: the session record tags no turn with window {args.window[i]}")
    caps.append({"cap": kl.read(p, tw), "depth": int(d) if d else round(sum(t["depth"] for t in tw) / len(tw)) if tw else None,
                 "untraced_ms": (args.untraced_ms or [None] * len(args.capture))[i], "counters": load((args.counters or [None] * len(args.capture))[i])})
  out = kl.ledger(caps, main=load(args.model), draft=load(args.draft), engine=args.engine, vendor=args.vendor, target=target, k=args.k, kv_type=args.kv_type,
                  selection={"verify": args.selection} if args.selection else None, lowering=low, manifest=load(args.manifest), routing=load(args.routing))
  _save_report(args.out, out, default=list)
  print("\n".join(kl.lines(out, args.top)))
  return 0 if out.get("ok") else 1


def _saved_h2d() -> float | None:
  """This machine's saved pinned host-to-device rate when the copy probe holds one GPU (target/host.only_h2d), else None."""
  from boltbeam.target import host
  return ((host.only_h2d() or {}).get("h2d_gbs") or {}).get("pinned")


def _print_fresh(path, doc):
  text = json.dumps(doc, indent=1) + "\n"
  if path:
    with pathlib.Path(path).open("x") as out: out.write(text)
  print(text, end="")


def cmd_session_map(args) -> int:
  if pool:=getattr(args,"prompt_pool",None):
    from boltbeam.collectors.llama_server_prefill import prompt_pool
    from boltbeam.core.refused import Refused as PoolRefused
    try: _print_fresh(args.out,prompt_pool(_load_json(pathlib.Path(pool[0])),*pool[1:]))
    except (ValueError,OSError,TypeError,KeyError,PoolRefused) as exc: return _fail(f"session-map --prompt-pool: {exc}")
    return 0
  impacts=getattr(args,"schedule_impact",None) or []
  prefix=getattr(args,"prefix_control",None)
  if prefix and not impacts: return _fail("--prefix-control requires --schedule-impact")
  if impacts and not args.hierarchy: return _fail("--schedule-impact requires --hierarchy")
  if source:=getattr(args,"hierarchy",None):
    from boltbeam.workflow.session_map import hierarchy
    from boltbeam.core.refused import Refused as HierarchyRefusal
    if args.compare or args.program: return _fail("--hierarchy reads one independent cycle record")
    try:
      from boltbeam.workflow.session_map import schedule_impact
      read=lambda path: json.loads(pathlib.Path(path).read_text())
      audit=hierarchy(read(source))
      if impacts: schedule_impact(audit,[read(j) for j in impacts],read(prefix) if prefix else None)
      _print_fresh(args.out,audit)
    except (ValueError,OSError,KeyError,TypeError,HierarchyRefusal) as exc: return _fail(f"session-map hierarchy: {exc}")
    return 0
  marks=getattr(args,"host_turnarounds",None)
  if marks:
    from boltbeam.workflow.step_map import host_turnarounds
    try: host_turnarounds(marks[0],[int(t) for t in marks[1:]])
    except (ValueError,OSError,KeyError) as exc: return _fail(f"session-map --host-turnarounds: {exc}")
    return 0
  stock=getattr(args,"stock_count",None)
  if stock and not args.width_roofline: return _fail("--stock-count requires --width-roofline")
  spec,pair=getattr(args,"launch_fit",None),getattr(args,"host_envelope",None)
  dest=getattr(args,"launch_table",None)
  rates=getattr(args,"attention_rates",None)
  if rates and not spec:return _fail("--attention-rates requires --launch-fit")
  probes=getattr(args,"read_probes",None)
  budget=getattr(args,"pack_budget",None)
  readers=getattr(args,"pack_readers",None)
  if readers and not (budget and args.manifest and args.pack_check is not None):return _fail("--pack-readers requires --manifest --pack-check --pack-budget")
  train=getattr(args,"pack_train",None)
  if train and not (budget and args.route_session):return _fail("--pack-train needs --pack-budget and --route-session")
  audit=getattr(args,"pack_check",None)
  if audit is not None and not budget: return _fail("--pack-check needs --pack-budget")
  if budget and not probes: return _fail("--pack-budget needs --read-probes")
  if probes and not (spec and args.out): return _fail("read probes need --launch-fit and --out")
  if not spec and (getattr(args,"launch_check",None) or dest or getattr(args,"collapse_to",None) is not None or getattr(args,"headroom_gain",None)): return _fail("need --launch-fit")
  if spec or pair:
    launch_fit, tables, check_fit = owner_import("boltbeam.workflow.launch_cost", "launch_fit", "tables", "check_fit")
    from boltbeam.workflow.step_map import host_envelope
    if args.width_roofline: return _fail("select one step report")
    if dest and args.out and (pathlib.Path(args.out).exists() or pathlib.Path(dest).resolve()==pathlib.Path(args.out).resolve()): return _fail("need distinct fresh output paths")
    try:
      host=host_envelope(*pair) if pair else None
      if spec: doc,water=map(load,spec)
      report=launch_fit(doc,water,args.collapse_to,args.headroom_gain,host) if spec else host
      if args.launch_check: check_fit(report,load(args.launch_check))
      if rates:
        attention_rates = owner_import("boltbeam.workflow.launch_cost", "attention_rates")
        attention_rates(doc,report,map(load,rates))
      if probes:
        sensitivity, pack_budget = owner_import("boltbeam.search.read_probe", "sensitivity", "pack_budget")
        sensitivity(doc,report,probes)
        if budget:
          routes=None
          if getattr(args,"route_session",None):
            from boltbeam.workflow.routing import device_plan_session
            if not args.manifest or len(args.session or [])!=1: raise ValueError("pack routes require one signed session and manifest")
            manifest=load(args.manifest)
            from functools import cache
            @cache
            def sample(source,diag):
              traffic={}
              receipt=device_plan_session(source,diag,manifest,traffic=traffic)["receipt"]
              return traffic,receipt
            routes=(*sample(args.session[0],args.route_session),(*sample(*train[:2]),int(train[2])) if train else None)
          pack_budget(report,load(budget[0]),budget[1],audit is not None,audit or (),routes)
          if readers:
            bind_readers = owner_import("boltbeam.search.read_probe", "bind_readers")
            bind_readers(report,args.manifest,readers)
      if dest:
        with pathlib.Path(dest).open("x") as f: print("\n".join(tables(report)),file=f)
      _print_fresh(args.out,report)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,ZeroDivisionError) as e: return _fail(f"step report: {e}")
    return 0
  if queue:=getattr(args,"ranked_queue",None):
    from boltbeam.workflow.session_map import ranked_queue
    try: _print_fresh(args.out,ranked_queue(queue[0],queue[1:]))
    except (OSError,ValueError,TypeError,KeyError,AttributeError) as e: return _fail(f"ranked queue: {e}")
    return 0
  if getattr(args,"work_ledger",None):
    wl = owner_import("boltbeam.roofline.work_ledger")
    if getattr(args,"sites",None) or getattr(args,"site_query",None): return _fail("session-map --work-ledger reads maps only: give --sites / --site-query in a call of their own")
    from boltbeam.target import targets as chips
    try:
      if not args.model_layout or not args.target: raise ValueError("need --model-layout and --target")
      recs=wl.ledger([_load_json(pathlib.Path(p)) for p in args.work_ledger],[_load_json(pathlib.Path(p)) for p in args.model_layout],vars(chips.get_target(args.target)),rows=args.chunk_rows,depths=args.depths,tiles=wl.read_tiles(args.attn_tiles),proposals=wl.read_what_if(args.what_if) if args.what_if else None)
      if args.out:
        with pathlib.Path(args.out).open("x") as f: json.dump(recs,f,indent=1)
      print("\n".join(wl.report(recs,every=args.ledger_launches)))
      return 0
    except (OSError,ValueError,KeyError,TypeError) as e: return _fail(f"work ledger: {e}")
  if path:=getattr(args,"width_roofline",None):
    from boltbeam.workflow.step_map import width_roofline, width_mix, tile_repeats
    try:
      if not args.out: raise ValueError("need --out")
      doc=json.loads(pathlib.Path(path).read_bytes())
      view=width_roofline(doc)
      if stock:
        from boltbeam.workflow.step_map import clean_stock
        clean_stock(doc,view,args.stock_count)
      if args.width_mix:
        view["mix"]=width_mix(view,json.loads(pathlib.Path(args.width_mix).read_bytes()))
      if args.tile_repeats:
        view["tiles"]=tile_repeats(view,*args.tile_repeats)
      with pathlib.Path(args.out).open("x") as f: json.dump(view,f,indent=1)
      return 0
    except (OSError,ValueError,KeyError,TypeError) as e: return _fail(f"width roofline: {e}")
  for key in ("workload_reads","step_map","expert_transfer","screen_abba"):
    if getattr(args,key,None) and not args.reprice: return _fail(f"--{key.replace('_','-')} requires --reprice")
  if getattr(args,"add_depth",None) and not (args.reprice or args.waste): return _fail("--add-depth requires --reprice or --waste")
  if getattr(args,"forecast_audit",None) and not args.reprice: return _fail("--forecast-audit requires --reprice and matched screens")
  from boltbeam.collectors import replay
  from boltbeam.roofline import limit
  from boltbeam.workflow import session_map as sm
  if getattr(args,"reprice",None):
    from boltbeam.target.targets import measured_roofline
    from boltbeam.core.canonical import sha256_file
    try:
      if args.capture or args.session or args.route_session or args.kv_session or args.manifest or args.extract or args.waste or not args.out:
        raise ValueError("--reprice reads just one existing map and requires --out")
      path=pathlib.Path(args.reprice)
      cache=_load_json(path)
      if args.target and args.target!=cache["target"]: raise ValueError("cached target differs")
      records=[cache]
      step_runs=[]
      if getattr(args,"add_depth",None):
        extra=pathlib.Path(args.add_depth)
        records.append(_load_json(extra))
      if args.untraced:
        from boltbeam.workflow.session_ab import untraced_runs
        timings=[]
        for spec in args.untraced:
          file,_,arm=spec.partition("@")
          if not arm: raise ValueError("cached untraced timing requires session-ab @arm")
          for run in untraced_runs(_load_json(pathlib.Path(file)),arm):
            if not cache["config"]["binary_sha256"] or run["binary"]["sha256"]!=cache["config"]["binary_sha256"]:
              raise ValueError("untraced engine differs from cached map")
            timings.append(replay.llama_turns(replay.arm_turns(run,pathlib.Path(file).parent,cache["engine"])))
            if getattr(args,"step_map",None): step_runs.append(dict(run,normalized=timings[-1]))
        for record in records:
          n=len(record["identity"])
          sm.bind_window_timings(record,timings[:n])
          timings=timings[n:]
        if timings: raise ValueError("extra untraced runs after matching all maps")
      if len(records)>1: cache,scaling=sm.extend_depth(*records)
      chip=measured_roofline(cache["target"])
      if override:=getattr(args,"bandwidth",None):
        gbs=float(override[0])
        if not 0<gbs<float("inf") or not override[1].strip(): raise ValueError("need measured bandwidth and source")
        chip["bandwidth_gbs"]=gbs
        src=chip["sources"]["memory_bandwidth_gbs"]
        chip["sources"]["memory_bandwidth_gbs"]=dict(kind="measurement",scope=src["scope"],value_gbs=gbs,method=override[1])
      result=sm.reprice(cache,chip)
      if getattr(args,"workload_reads",None):
        from boltbeam.workflow.step_map import calibrate
        calibrate(result,cache,args.workload_reads)
      if getattr(args,"step_map",None):
        from boltbeam.workflow.step_map import attach
        attach(result,records,args.step_map,args.engine,args.out,step_runs)
      if args.untraced:
        result["timing_sources"]=[dict(spec=s,sha256=sha256_file(pathlib.Path(s.partition("@")[0]))) for s in args.untraced]
      if getattr(args,"add_depth",None): result.update(kv_scaling=scaling,extra_depth=dict(path=str(extra),sha256=sha256_file(extra)))
      for window,facts,*paths in getattr(args,"expert_transfer",None) or []:
        w,=[w for w in result["windows"] if w["window"]==window]
        row=sm.expert_transfer(w,result["measured_chip"],cache["config"]["build"]["build"],_load_json(pathlib.Path(facts)),
                               [_load_json(pathlib.Path(p)) for p in paths])
        result.setdefault("expert_transfers",[]).append(dict(row,files=paths,facts_sha256=sha256_file(pathlib.Path(facts))))
      if "expert_transfers" in result: result["expert_audit"]=sm.expert_errors(result["expert_transfers"])
      for window,precision,hours,*paths in getattr(args,"screen_abba",None) or []:
        w,=[w for w in result["windows"] if w["window"]==window]
        if len({pathlib.Path(p).resolve() for p in paths})!=4: raise ValueError("need four distinct screen files")
        plan=_load_json(pathlib.Path(precision))["depth_precision"]["planning"]
        half=plan.get("projected_half_width_95_ms_step")
        if not half: raise ValueError("recompute depth precision with the engine step rule and a valid pair budget")
        row=sm.captured_forecast(w,[_load_json(pathlib.Path(p)) for p in paths],1000*half,float(hours))
        result.setdefault("screens",[]).append(dict(row,files=paths,precision_sha256=sha256_file(pathlib.Path(precision))))
      if getattr(args,"forecast_audit",None):
        forecast=pathlib.Path(args.forecast_audit)
        result["forecast_audit"]=dict(sm.forecast_audit(result.get("screens",[]),_load_json(forecast)),sha256=sha256_file(forecast))
      if getattr(args,"counters",None):
        if len(args.counters)!=1: raise ValueError("--reprice expects one ncu-audit --profile-loads report")
        counters=pathlib.Path(args.counters[0])
        result["samples"]=dict(sm.sample_costs(result,_load_json(counters)),sha256=sha256_file(counters))
      result["source"]=dict(path=str(path),sha256=sha256_file(path))
      if getattr(args,"step_map",None):
        from boltbeam.workflow.step_map import scoreboard
        table=scoreboard(result)
        with pathlib.Path(args.out).open("x") as f: json.dump(result,f,allow_nan=False)
        print(table)
        return 0
      _print_fresh(args.out,result)
      return 0
    except (KeyError,OSError,TypeError,ValueError) as exc: return _fail(f"session-map --reprice: {exc}")
  if getattr(args, "waste", None):
    if args.capture or args.compare or args.extract or args.sass_census or args.list_kernels or args.refresh_native_stages:
      return _fail("session-map --waste reads map records only")
    try:
      got = sm.waste(args.waste,_load_json(pathlib.Path(args.manifest)) if args.manifest else None,args.session or (),getattr(args,"add_depth",None),args.launch_inventory)
      _print_fresh(args.out, got)
      return 0 if got["ok"] else 1
    except (KeyError, OSError, ValueError, TypeError, AttributeError) as exc:
      return _fail(f"session-map --waste: {exc}")
  if getattr(args, "reference_inventory", None) and not (args.extract and args.binary and args.generated and not getattr(args,"refresh_native_stages",None)):
    return _fail("--reference-inventory requires --extract, --binary and --generated")
  if getattr(args,"refresh_native_stages",None) or getattr(args,"native_proof",None):
    ns = owner_import("boltbeam.workflow.native_stages")
    if not (args.refresh_native_stages and args.native_proof and args.extract and args.out and args.window and len(args.session or [])==1) or (
        args.capture or args.compare or args.sass_census or args.load_census or args.list_kernels or args.for_generator):
      return _fail("session-map --refresh-native-stages needs --extract, --session, --window, --native-proof and a fresh --out folder")
    try:
      print(ns.refresh(args.refresh_native_stages,pathlib.Path(args.extract),pathlib.Path(args.session[0]),args.window,args.native_proof,pathlib.Path(args.out)),end="")
    except (ValueError,KeyError,TypeError,IndexError,OSError,ns.sqlite3.Error,ns.subprocess.CalledProcessError) as exc:
      return _fail(f"session-map --refresh-native-stages: {exc}")
    return 0
  if getattr(args, "launch_abi", None) and not args.recipe_abi: return _fail("--launch-abi requires --recipe-abi")
  if (getattr(args, "recipe_build", None) or getattr(args, "recipe_abi", None)) and not (args.extract and args.recipe_build and args.recipe_abi):
    return _fail("session-map: give --recipe-build and --recipe-abi together with --extract")
  if getattr(args, "site_query", None) and not getattr(args, "sites", None): return _fail("session-map --site-query reads --sites FILE")
  if getattr(args, "sites", None) and not args.extract: return _fail("session-map --sites reads a recording or a site map: give no captures or other views") if args.capture or args.compare or args.list_kernels else _session_map_sites(args)
  if getattr(args, "recording", None) and not ((args.extract and getattr(args, "sites", None)) or (args.list_kernels and not args.copies and not args.compare) or getattr(args, "program", None) or (args.capture and not args.list_kernels and not args.compare)): return _fail("session-map --recording joins --list-kernels launches to graph nodes")
  if args.copies and (not args.list_kernels or args.full_identities or args.program or args.weights):
    return _fail("session-map --copies is a --list-kernels view: give it without --full-identities, --program or --weights")
  if args.full_identities and (not args.list_kernels or args.compare):
    return _fail("session-map --full-identities requires --list-kernels without --compare")
  if getattr(args, "sass_census", None): return _session_map_sass_census(args)
  if getattr(args, "sass_profile", None) or getattr(args, "sass_prewait", False) or getattr(args, "sass_abi", False):
    return _fail("session-map --sass-profile, --sass-prewait and --sass-abi require --sass-census")
  if getattr(args, "load_census", None) and not args.extract: return _fail("session-map --load-census requires --extract")
  if args.extract: return _session_map_extract(args)
  if getattr(args,"audit_models",None) and (not args.compare or not args.bandwidth or args.step_gate or args.host_audit or args.program): return _fail("--audit-models needs --compare and --bandwidth, without other comparisons")
  if (args.step_gate or args.host_audit) and not args.compare: return _fail("session-map --step-gate / --host-audit read two cycle records: give --compare A B")
  if args.compare:   # two records of earlier maps: B against A, nothing else read
    if args.capture or args.session:
      return _fail("session-map --compare reads two map records only: give no captures or --session with it")
    if missing := [p for p in args.compare if not pathlib.Path(p).is_file()]:
      return _fail(f"session-map --compare: no such file: {', '.join(missing)}")
    records = [json.loads(pathlib.Path(p).read_text()) for p in args.compare]
    if getattr(args,"audit_models",None):
      try: got = sm.verify_audit(records,args.audit_models,float(args.bandwidth[0]),args.bandwidth[1],args.target)
      except (ValueError,KeyError,TypeError,OSError) as exc: return _fail(f"session-map --audit-models: {exc}")
      _save_report(args.out,got)
      print("\n".join(sm.verify_audit_lines(got)))
      return 0
    if args.step_gate or args.host_audit:   # the step-level gate: two cycle records (--list-kernels --out), B the kernel list, A its base arm
      if not args.step_gate: return _fail("session-map --host-audit goes with --step-gate")
      try:
        host = tuple(json.loads(pathlib.Path(p).read_text()) for p in args.host_audit) if args.host_audit else None
        got = sm.step_verdict(*records, names=args.compare, host=host)
      except (ValueError, KeyError, OSError) as exc:
        return _fail(f"session-map --step-gate: {exc}")
      _save_report(args.out, got)
      print("\n".join(sm.step_verdict_lines(got)))
      return 0 if got["install"] == "allowed" else 1
    from boltbeam.profiler.importers.sass_schedule import COMPILED_CENSUS_SCHEMA, compare_censuses
    if any(record.get("schema") == COMPILED_CENSUS_SCHEMA for record in records):
      try:
        got = compare_censuses(*records)
        _print_fresh(args.out, got)
        return 0
      except (ValueError, OSError, KeyError, TypeError) as exc:
        return _fail(f"session-map compiled movement: {exc}")
    got = sm.compare(*records, names=args.compare)
    if args.program and "refused" not in got:
      try: got["drill"]=sm.contrast_drill(got,records[1],json.loads(pathlib.Path(args.program).read_text()))
      except (ValueError,KeyError,TypeError,OSError) as exc: return _fail(f"session-map compare program: {exc}")
    _save_report(args.out, got)
    print("\n".join(sm.compare_lines(got, args.top)))
    return 0 if "refused" not in got else 1
  if not (args.capture and args.session and args.engine and args.target and args.k is not None):
    return _fail("session-map: give the captures (PATH@WINDOW), --session, --engine, --target and --k (or --compare A B)")
  caps = [c.partition("@") for c in args.capture]
  paths = [p for p, _, _ in caps] + [p.partition("@")[0] for p in (*args.session, args.model, args.draft, args.lowering, args.manifest, args.routing, args.reference, args.previous,
                                                                    args.floors, args.server_log, args.since, args.generator_answers, *(args.untraced or [])) if p]
  if missing := [p for p in paths if not pathlib.Path(p).is_file()]:
    return _fail(f"session-map: no such file: {', '.join(missing)}")
  from boltbeam.workflow import generator_coverage as gc
  if args.generator_answers:   # the answers must be this map's: its engine, its target and arch
    from boltbeam.target.targets import canonical_target, target_capability
    rec = json.loads(pathlib.Path(args.generator_answers).read_text())
    if why := gc.refusal(rec, list(args.engine), canonical_target(args.target), target_capability(args.target, "compiler_arch")):
      return _fail(f"session-map: {args.generator_answers}: {why}")
  if bad := [p for p, _, w in caps if not w]:
    return _fail(f"session-map: give each capture as PATH@WINDOW (the window the session record tags its turns with): {', '.join(bad)}")
  if args.list_kernels:   # every kernel name a window's turns launch, by the rows as they stand: works for an engine with none yet
    from boltbeam.workflow.session_ab import attribution_runs
    path, _, arm = args.session[0].partition("@")
    d = json.loads(pathlib.Path(path).read_text())
    eng = tb.engine_keys(args.engine)[-1]
    receipt = eng == "ninfer" and "usage" in d and not arm
    if receipt and (not args.server_log or args.phase != "decode" or len(caps) != 1 or args.full_identities or args.program or args.weights or args.copies): return _fail("NInfer completion requires one --list-kernels decode trace and --server-log")
    turns = [] if receipt else [x for a in (attribution_runs(d, arm)[:1] if arm else [d])
             for x in replay.llama_turns(replay.arm_turns(a, pathlib.Path(path).parent, eng) if arm else a["turns"])]
    if args.full_identities:
      try:
        join_recording = owner_import("boltbeam.adapters.graph_facts_llama_cpp", "join_recording")
        from boltbeam.core.refused import Refused
        try: rec = join_recording(args.recording, leaf_names=args.weights) if args.recording else None
        except Refused as exc: raise ValueError(f"--recording {args.recording}: {exc}") from exc
        got = {"schema": "boltbeam.kernel_identity_inventory.v1", "diagnostic": True, "valid": False,
               "note": "Launch inventory. Node attribution splits the union of included launches, without a dependency or acceptance proof.",
               "windows": [{"window": w, **sm.kernel_identity_inventory(tb.timeline_from_nsys(p), [x for x in turns if x["window"] == w], recording=rec)} for p, _, w in caps]}
        if args.weights:
          if not rec or "bindings" not in rec: return _fail("--full-identities --weights needs --recording with direct witnesses")
          hd = sm.record_inputs(d, arm or None, pathlib.Path(path).parent, args.engine, {"model": True, "draft": True})
          for window in got["windows"]: window["operands"] = sm.observed_operands(window,hd)
        from_session, summarize = owner_import("boltbeam.workflow.hand_census", "from_session", "summarize")
        if arm and d.get("traces") and {w for _, _, w in caps} == set(d["traces"]) and all(
            pathlib.Path(p).resolve() == pathlib.Path(d["traces"][w]["path"]).resolve() for p, _, w in caps):
          got["hand_kernels"] = from_session(d, pathlib.Path(path).parent, catalog_engine=None if args.engine[0] == eng else args.engine[0])
        else:
          got["hand_kernels"] = summarize(got["windows"], args.engine[0])
        _print_fresh(args.out, got)
      except (ValueError, OSError) as exc:
        return _fail(f"session-map full identities: {exc}")
    else:
      if args.out and pathlib.Path(args.out).exists(): return _fail(f"session-map --list-kernels --out {args.out}: the file is there (fresh path only)")
      cyc = []
      for p, _, w in caps:
        tl, tw = tb.timeline_from_nsys(p), [x for x in turns if x["window"] == w]
        if receipt:
          try: tw = [sm.ninfer_turn(tl, d["usage"], pathlib.Path(args.server_log).read_text(errors="replace"))]
          except (ValueError, KeyError) as exc: return _fail(f"session-map: {exc}")
        if args.program:   # the launch program's launches joined to this trace's durations; the dependency-aware widen / side-by-side bounds
          join_recording = owner_import("boltbeam.adapters.graph_facts_llama_cpp", "join_recording")
          from boltbeam.core.refused import Refused
          from boltbeam.target.targets import measured_roofline
          if not args.recording or not args.target: return _fail("session-map: --program needs --list-kernels --recording REC --target T")
          try:
            got = sm.program_join(tl, tw, join_recording(args.recording), json.loads(pathlib.Path(args.program).read_text()), get_target(args.target).compute_units, measured_roofline(args.target), eng, args.phase, target=args.target)
            if args.out:
              with pathlib.Path(args.out).open("x") as fh: fh.write(json.dumps({"window": w, "trace": str(p), "program": args.program, "recording": args.recording, **got}, indent=1) + "\n")
          except (ValueError, OSError, Refused) as exc: return _fail(f"session-map --program: {exc}")
          print("\n".join(sm.program_join_lines(w, got)))
          continue
        if getattr(args, "products", None):   # the product launches named by the launch program's nodes
          if args.phase != "prefill": return _fail("session-map --products reads a prefill window: give --phase prefill")
          try: got = sm.product_join(tl, tw, json.loads(pathlib.Path(args.products).read_text()), eng)
          except (ValueError, OSError, KeyError) as exc: return _fail(f"session-map --products: {exc}")
          if args.out:
            with pathlib.Path(args.out).open("x") as fh: fh.write(json.dumps({"window": w, "trace": str(p), "program": args.products, **got}, indent=1) + "\n")
          print("\n".join(sm.product_lines(w, got)))
          if "refused" in got: return 1
          continue
        if args.copies:   # one copy kind by size class and a ubatch over the phase window
          try:
            ub = sm.run_ubatch(attribution_runs(d, arm)[0]["command"] if arm else d.get("command") or [], eng) if args.phase == "prefill" else None
          except (ValueError, IndexError, KeyError) as exc: return _fail(f"session-map --copies: {exc}")
          got = sm.copy_view(tl, tw, args.phase, args.copies, ub, args.top)
          if args.out:
            with pathlib.Path(args.out).open("x") as fh: fh.write(json.dumps({"window": w, "trace": str(p), **got}, indent=1) + "\n")
          print("\n".join(sm.copy_lines(w, got)))
          if "refused" in got: return 1
          continue
        log=args.server_log or sm.record_inputs(d,arm or None,pathlib.Path(path).parent,args.engine,{"server_log":True})["server_log"]
        if getattr(args,"idle_audit",False):   # which host action each idle gap of the decode waits on (roofline/work_ledger)
          wl = owner_import("boltbeam.roofline.work_ledger")
          try:
            placed=[(x,w["decode"]) for x,w in zip(tw,tb.turn_windows(tl,tw)) if w]; wins=[w for _,w in placed]
            if not wins: return _fail("session-map --idle-audit: no decode window of these turns is on the trace")
            steps=sum(x.get("steps") or tb.decode_steps(x["tokens"],x["accepted"],tb.decode_row(args.engine)) for x,_ in placed)   # of the placed turns only, as cycle_view
            text=pathlib.Path(log).read_text(errors="replace") if log else ""
            got=wl.idle_audit(tl,wins,steps,wl.role_of(tl,args.engine,wins),wl.mark_scopes(text,json.loads(wl.DATA.read_text())["idle"]),tl.monotonic_origin_ns or 0)
          except (ValueError,KeyError,TypeError,OSError) as exc: return _fail(f"session-map --idle-audit: {exc}")
          if args.out:
            with pathlib.Path(args.out).open("x") as fh: json.dump({"window":w,"trace":str(p),**got},fh,indent=1)
          print("\n".join(wl.idle_lines(got,args.top)))
          continue
        join_recording = owner_import("boltbeam.adapters.graph_facts_llama_cpp", "join_recording")
        from boltbeam.core.refused import Refused
        try:
          rec=join_recording(args.recording,leaf_names=True) if getattr(args,"recording",None) else None
          hd=sm.record_inputs(d,arm or None,pathlib.Path(path).parent,args.engine,{"model":True,"draft":True}) if rec or args.weights else None
          got = sm.cycle_view(tl, tw, args.engine, args.vendor, get_target(args.target).compute_units if args.target else None, phase=args.phase, lineage=bool(args.out), server_log=pathlib.Path(log).read_text(errors="replace") if log else None, recording=rec,headers=hd)
          if args.untraced and args.phase=="decode" and arm:
            got["trace_sensitivity"]=[sm.trace_sensitivity(d,arm,w,_load_json(pathlib.Path(src)),label,args.engine,(pathlib.Path(path).parent,pathlib.Path(src).parent))
                                      for src,_,label in (u.partition("@") for u in args.untraced)]
        except (ValueError, OSError, Refused, KeyError, TypeError) as exc: return _fail(f"session-map cycle: {exc}")
        if receipt: got["scope"] = "Prompt pick to final verify pick. Physical grid widths. No per-call sync site expansion for polled events."
        text = sm.cycle_lines(w, got)
        if args.weights and args.phase == "prefill": return _fail("session-map: --weights prices decode passes; it has no prefill form yet")
        if args.weights and "refused" not in got:   # the weight bytes each role reads, from the run's own model files
          from boltbeam.target.targets import measured_roofline
          if hd["main"] is None: return _fail(f"session-map --weights: {hd['missing'].get('--model')}")
          if vocab:=hd["main"].get("draft_vocabulary"):
            got["draft_vocabulary"] = vocab
            text.append(f"  draft vocabulary section (storage only): {vocab}")
          try: text += sm.weight_lines(got, sm.role_weights(hd["main"], hd["draft"]), measured_roofline(args.target)["bandwidth_gbs"])
          except (ValueError, KeyError) as exc: return _fail(f"session-map --weights: {exc}")
        print("\n".join(text + sm.kernel_list_lines(w, sm.kernel_list(tl, tw, args.engine, args.vendor))))
        cyc.append({"window": w, "trace": str(p), "cycle": got})
        if args.phase=="prefill" and eng=="llama.cpp":
          from boltbeam.collectors.llama_server_prefill import chunk_limits
          cmd=attribution_runs(d,arm)[0].get("command") if arm else d.get("command")
          if cmd:
            try: limits=chunk_limits(cmd)
            except ValueError as exc: return _fail(f"session-map: {exc}")
            cyc[-1]["chunk_limits"]=limits
            print("prompt chunk upper bound:",limits,"logical batch limits requested microbatch" if limits["clamped"] else "")
        if tw: cyc[-1]["requests"] = sm.audit_requests(tw,d["usage"] if receipt else None,pathlib.Path(args.server_log).read_text(errors="replace") if receipt else "")
      if args.out and cyc:   # the cycle record a step gate reads (session-map --compare A B --step-gate)
        from boltbeam.policy import list_gate
        lists = list_gate.named(d["inputs"]["engine"], {**(d["inputs"].get("server_env") or {}), **(next((x for x in d.get("arms", []) if x.get("name") == arm), {}).get("switches") or {})}) \
                if arm and d.get("inputs") else []
        binary = ((next((x for x in d.get("arms", []) if x.get("name") == arm), {}).get("binary") or {}).get("sha256")) if arm else None
        pathlib.Path(args.out).write_text(json.dumps(sm.cycle_record(path, arm or None, args.phase, list(args.engine), list(lists), cyc, binary), indent=1) + "\n")
    return 0
  if bad := tb.unknown_engines(args.engine):
    return _fail(f"session-map: data/kernel_registry.json has no rows for {', '.join(bad)}")
  if (target := next((t for t in limit.targets()["targets"] if t["id"] == args.target), None)) is None:
    return _fail(f"session-map: no target {args.target} (data/targets.json lists them)")
  target = {**target, "compute_units": get_target(args.target).compute_units}  # SMs / CUs: the audit's grid flag
  if args.bandwidth:  # the run's own measured bandwidth (a power cap, a clock step), cited
    target |= {"memory_bandwidth_gbs": float(args.bandwidth[0]), "bandwidth_source": f"--bandwidth: {args.bandwidth[1]}"}

  def runs(spec:str, split:bool = False) -> list[list[dict]]:  # a driver record (its turns), or session-ab's record @ an arm (each valid run of it)
    path, _, arm = spec.partition("@")
    d = load(path)
    if arm:
      from boltbeam.collectors.session_ab import run_model_drafted
      from boltbeam.workflow.session_ab import attribution_runs, untraced_runs
      eng = tb.engine_keys(args.engine)[-1]
      out = [(replay.llama_turns(replay.arm_turns(a, pathlib.Path(path).parent, eng)),
              run_model_drafted(a, pathlib.Path(path).parent, eng) if split else {})
             for a in (attribution_runs(d,arm)[:1] if split else untraced_runs(d,arm))]
      return [[{**x, "model_drafted": m[x["i"]]} if m else x for x in ts] for ts, m in out]
    return [replay.llama_turns(d["turns"])]
  try:
    recs = [r for x in args.session for r in runs(x, True)[:1]]
    if len(recs) < len(args.session):
      return _fail("session-map: a --session names no valid or attribution (traced) run")
    spec, _, arm0 = args.session[0].partition("@")   # what the traced run's own record says, for each input not given
    want = {"model": not args.model, "draft": not args.draft, "manifest": not args.manifest, "server_log": not args.server_log}
    got = sm.record_inputs(load(spec), arm0 or None, pathlib.Path(spec).parent, args.engine, want) if any(want.values()) else {"said": [], "missing": {}}
    if not args.model and got.get("main") is None:
      return _fail(f"session-map: {got['missing'].get('--model') or 'no model header: give --model'}")
    if not args.manifest and got["missing"].get("--manifest"): return _fail(f"session-map: {got['missing']['--manifest']}")
    for line in got["said"]:
      print(f"session-map: from the record: {line}", file=sys.stderr)
    main_h, draft_h = load(args.model) if args.model else got["main"], load(args.draft) if args.draft else got.get("draft")
    args.manifest, args.server_log = args.manifest or got.get("manifest"), args.server_log or got.get("server_log")
    tags = [{t["window"] for t in r if t["window"]} for r in recs]
    if dup := sorted(set.intersection(*tags) if len(tags) > 1 else set()):
      return _fail(f"session-map: window {', '.join(dup)} is tagged in more than one --session record: a window names one traced run's turns")
    turns = [t for r in recs for t in r]
    route_session=None
    if args.route_session:
      from boltbeam.workflow.routing import device_plan_session
      if not args.kv_session or not args.manifest or len(args.session)!=1 or not args.math_roofline:
        raise ValueError("--route-session requires --math-roofline, --manifest, --kv-session and one signed session")
      route_session=device_plan_session(args.session[0],args.route_session,load(args.manifest))
    if args.kv_session:
      if len(args.session)!=1 or not args.math_roofline: raise ValueError("--kv-session requires --math-roofline and one traced session")
      prefixes=sm.kv_order(args.session[0],args.kv_session)
      turns=[dict(t,ordered_accepts=prefixes[t["i"]]) for t in turns]
    from boltbeam.workflow.session_ab import attribution_runs
    untraced = [r for u in args.untraced or [] for r in runs(u)]
    out = sm.session_map([{"path": p, "window": w} for p, _, w in caps], turns, main=main_h, draft=draft_h, engine=args.engine,
                         vendor=args.vendor, target=target, k=args.k, kv_type=args.kv_type, selection=args.selection, manifest=load(args.manifest), routing=load(args.routing),
                         lowering=_lowering(args.lowering), untraced=untraced or None, traced_runs=recs, reference=(load(args.reference) or {}).get("rows") if args.reference else None,
                         draft_selection=args.draft_selection, previous=load(args.previous), floors=(load(args.floors) or {}).get("rows"), first=args.first,
                         h2d_gbs=args.h2d_gbs or _saved_h2d(), name=args.name or (pathlib.Path(args.out).stem if args.out else None),
                         server_log=pathlib.Path(args.server_log).read_text(errors="replace") if args.server_log else None, summary=args.summary_groups, tok_step=args.tok_step,
                         require_independent=args.require_independent, since=load(args.since), answers=load(args.generator_answers),
                         recording=getattr(args,"recording",None), after_n=args.after_prefill, math_roofline=args.math_roofline,route_session=route_session,
                         sampler_arm=attribution_runs(load(spec),arm0)[0] if args.math_roofline and len(args.session)==1 and arm0 and got.get("server_log") else None)
  except (KeyError, ValueError) as exc:
    return _fail(f"session-map: {type(exc).__name__}: {exc}")
  out["config"] = sm.config([(load(x.partition("@")[0]), x.partition("@")[2] or None) for x in args.session], args.engine, main_h, draft_h, args.k)
  out["inputs_from_record"] = got["said"]
  first_record = load(args.session[0].partition("@")[0])
  if "hand_kernels" in first_record:
    out["hand_kernels"] = first_record["hand_kernels"]

  _save_report(args.out, out, default=sorted)
  print("\n".join(sm.lines(out, args.top, args.kernels)))
  return 0 if out.get("ok") else 1


def cmd_span_saving(args) -> int:
  from boltbeam.search import span_saving as ss
  if not pathlib.Path(args.capture).is_file(): return _fail(f"span-saving: no such file: {args.capture}")
  if (args.candidate_us is None) != (args.candidate_source is None) or (args.per_step is not None and args.candidate_us is None):
    return _fail("span-saving: --candidate-us takes --candidate-source (the bench file, or what the estimate is), and --per-step needs both")
  tl = tb.timeline_from_nsys(args.capture)
  from boltbeam.collectors.critical_path import ready_of
  if tl.kernels and set(ready := ready_of(tl)) == {None}:   # a launch with no runtime call (a driver-API launch) is said in the record
    return _fail("span-saving: the export has no launch call for any kernel (export the runtime API rows): a host wait inside a run cannot be told")
  s = ss.summary(ss.spans(tl.kernels, tl.grids, args.run, ready=ready, copies=[(c["start_ns"], c["end_ns"]) for c in tl.copies]), pathlib.Path(args.capture).name)
  rec = {"schema": ss.SCHEMA, "source": pathlib.Path(args.capture).name, "run": args.run, "spans": s}
  if args.stock_for:  # the candidate and PASS:SHAPE the run stands for, written into the record
    rec |= dict(zip(("candidate", "at"), args.stock_for))
  if args.candidate_us is not None and s.get("occurrences"):
    rec["prediction"] = ss.predict(s, args.candidate_us, args.candidate_source, args.per_step, "estimate" if args.candidate_estimate else "measured")
  _save_report(args.out, rec)
  print("\n".join(ss.lines(rec)))
  return 0 if s.get("occurrences") else 1





def _session_map_sass_census(args) -> int:
  """Narrow CPU-only compiled slice; no model or implicit specialization/profile selection."""
  he = owner_import("boltbeam.workflow.hand_extract")
  mixed = args.load_census or args.session or args.extract or args.capture or args.compare or args.list_kernels or args.generated or args.measured_launches or args.base_binary or args.for_generator or args.source_tree or args.source_base
  if not args.binary or not args.sass_profile or not args.out or mixed:
    return _fail("session-map --sass-census requires --binary, --sass-profile and fresh --out; no extract/capture/launch/source options")
  try:
    target = pathlib.Path(args.out)
    if target.exists() or not target.parent.is_dir(): raise ValueError("census output must be fresh in an existing folder")
    options = {name: True for name in ("prewait", "abi") if getattr(args, f"sass_{name}", False)}
    doc = he.compiled_load_census(pathlib.Path(args.binary), args.sass_census, args.sass_profile, **options)
    with target.open("x") as f: f.write(json.dumps(doc, indent=1) + "\n")
  except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
    return _fail(f"session-map --sass-census: {exc}")
  print(f"compiled SASS census: {doc['symbol']} / {doc['profile']}: {target}; static sites only")
  return 0


def _session_map_extract(args) -> int:
  """session-map --extract: one record of facts per hand kernel the inventory shows launching, typed by the data rows."""
  from boltbeam.core.canonical import sha256_file, sha256_hex, sha256_json
  he = owner_import("boltbeam.workflow.hand_extract")
  if args.capture or args.compare or args.list_kernels:
    return _fail("session-map --extract reads an identity inventory: give no captures, --compare or --list-kernels with it")
  if not (args.source_tree and args.source_base and args.out and args.engine and len(args.engine) == 1):
    return _fail("session-map --extract needs --source-tree (the engine tree), --source-base (the upstream commit it forks: a kernel is hand "
                 "when its definition is new or changed since then), one --engine (its data/kernel_registry.json rows type the kernels) and --out")
  if args.base_binary and not args.binary:
    return _fail("session-map --extract: --base-binary compares against --binary: give both")
  if args.measured_launches and not args.generated:
    return _fail("session-map --extract: --measured-launches requires the originating --generated manifest")
  if missing := [p for p in (args.extract, args.source_tree, args.binary, args.base_binary, *(args.counters or []),
                              *(args.generated or []), *(args.measured_launches or []), *(args.load_census or [])) if p and not pathlib.Path(p).exists()]:
    return _fail(f"session-map --extract: no such file: {', '.join(missing)}")
  abi = getattr(args, "recipe_abi", None)
  launch_abi = getattr(args, "launch_abi", None)
  outs = [pathlib.Path(p) for p in (args.out, args.for_generator, abi, launch_abi, getattr(args, "sites", None)) if p]
  if existing := [str(p) for p in outs if p.exists()]:
    return _fail(f"session-map --extract: output exists (never overwritten): {', '.join(existing)}")
  if len({p.resolve() for p in outs}) != len(outs) or (bad := [str(p) for p in outs if not p.parent.is_dir()]):
    return _fail(f"session-map --extract: outputs must be distinct files in existing folders{': no folder for ' + ', '.join(bad) if len({p.resolve() for p in outs}) == len(outs) else ''}")
  try:
    registry = owner_rows(he.DATA / "kernel_registry.json")
    types, rows = he.expand_types(registry["hand_kernel_types"]), he.type_rows(args.engine[0], registry)
    idx = he.SourceIndex(pathlib.Path(args.source_tree), args.source_base, types["node_labels"])
    usage = he.resource_usage(pathlib.Path(args.binary)) if args.binary else None
    counter_inputs = {p: pathlib.Path(p).read_bytes() for p in args.counters or []}
    counters = he.counter_facts([(p, json.loads(data)) for p, data in counter_inputs.items()])
    inventory = json.loads(pathlib.Path(args.extract).read_text())
    ex = he.extract(inventory, args.window, idx, rows, types, usage, counters)
    if abi:
      recipe_abi = owner_import("boltbeam.workflow.recipe_abi")
      ex["recipes"], ex["recipe_inputs"] = recipe_abi.extract(registry["recipe_abi"], ex["kernels"], args.source_tree, args.recipe_build)
      for k in ex["kernels"]:
        if "typed_inputs" in k: k["formats"] = he._formats(k, types)
      if launch_abi:
        ex["launch_abi"], more = recipe_abi.launch_facts(registry, ex["recipes"], ex["kernels"], args.source_tree, args.recipe_build)
        ex["recipe_inputs"].update(more)
    extra = {p: pathlib.Path(p).read_bytes() for p in getattr(args,"reference_inventory",None) or []}
    if args.generated:
      refs = he.secondary_records(extra, ex["kernels"], idx, rows, types, usage)
      families = {e.get("evidence",{}).get("family") for m in args.generated for e in json.loads(pathlib.Path(m).read_bytes())["entries"]}
      types = dict(types, reference_roles=[r for r in types["reference_roles"] if "indexed_tile" not in r or r["family"] in families])
      ex["references"] = refs + he.reference_records(inventory, args.window, usage, types, ex["kernels"] + refs)
    if args.binary:
      if args.load_census: he.attach_sass(ex, pathlib.Path(args.binary), pathlib.Path(args.base_binary) if args.base_binary else None, addressed=True)
      else: he.attach_sass(ex, pathlib.Path(args.binary), pathlib.Path(args.base_binary) if args.base_binary else None)
    session = getattr(args,"reference_session",None)
    env = None
    if session:
      info = json.loads(pathlib.Path(session).read_bytes())["inputs"]
      arm, = [a for a in info["arms"] if a["name"] == "B"]
      if not args.binary or pathlib.Path(arm["binary"]).parent.resolve() != pathlib.Path(args.binary).parent.resolve():
        raise ValueError("reference session baseline and compiled library need the same engine directory")
      env = {**info["server_env"], **arm["env"]}
    if args.generated:
      ex["generated"] = [g for m in args.generated for g in he.generated_records(pathlib.Path(m), ex["kernels"] + ex["references"], types, rows=rows, source=idx.text, env=env, observations=(ex["graph_nodes"],idx.head()) if ex.get("graph_nodes") else None, **({"addressed": True} if args.load_census else {}))]
      ex["summary"]["generated_records"] = len(ex["generated"])
      for g in ex["generated"]:
        if g["cubin_sha256"] != sha256_file(g["cubin"]): raise ValueError(f"generated cubin SHA mismatch for {g['entry']}")
      ex["summary"]["unpaired_entries"] = sorted({g["entry"] for g in ex["generated"] if not g["hand_ids"]})
    if args.measured_launches: he.attach_launch_measurements(ex, args.measured_launches, args.generated, idx.head())
    census_inputs = he.attach_load_census(ex, [pathlib.Path(p) for p in args.load_census], pathlib.Path(args.binary) if args.binary else None) if args.load_census else {}
    census_inputs.update({p: sha256_hex(data) for p, data in (counter_inputs | extra).items()})
  except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
    return _fail(f"session-map --extract: {exc}")
  ex = {"schema": ex.pop("schema"), "inputs": {"inventory": args.extract, "window": args.window, "source_tree": args.source_tree, "source_head": idx.head(),
        "source_base": args.source_base, "engine": args.engine[0], "binary": args.binary, "counters": args.counters or [], "generated": args.generated or [], **({"load_census": args.load_census} if args.load_census else {}),
        "sha256": {**{p: sha256_file(p) for p in (args.extract, args.binary, args.base_binary, session, *(args.generated or [])) if p}, **census_inputs},
        "type_map": "data/kernel_registry.json", "registry_sha256": owner_rows_sha256(he.DATA / "kernel_registry.json")}, **ex}
  root = pathlib.Path(args.generator_root) if args.generator_root else None
  if root and not root.is_dir(): return _fail(f"session-map --extract: --generator-root {root} is not a folder")
  if root: he.link_provider(ex, root)
  rec_facts, ses = None, args.session or []
  if args.layout or ses:   # the generator records: from the model, the server argv and the identity
    if not args.for_generator or len(ses) > 1: return _fail("session-map --extract: --layout / one --session PATH@ARM fill the records of --for-generator")
    try: rec_facts = he.record_facts(args.layout, (ses or [None])[0], ex)
    except (OSError, ValueError, KeyError, TypeError) as exc: return _fail(f"session-map --extract: {exc}")
  ex.pop("_sass_ops", None)
  try: ax = he.for_generator(ex, types, args.out, he.generator_flags(root, types) if root else None, rec_facts) if args.for_generator else None
  except (KeyError, TypeError, ValueError) as exc: return _fail(f"session-map --extract --for-generator: {exc}")
  if ax is not None: ex["axes_sha256"] = sha256_json(ax["kernels"])
  with pathlib.Path(args.out).open("xb") as f:
    f.write(raw := (json.dumps(ex, indent=1) + "\n").encode())
  if abi:
    with pathlib.Path(abi).open("x") as f:
      json.dump({"schema":"boltbeam.kernel_abi.v1", "extract_sha256":sha256_hex(raw), "recipes":ex["recipes"]}, f, indent=1)
  if launch_abi:
    with pathlib.Path(launch_abi).open("x") as f:
      json.dump({"schema":"boltbeam.kernel_launches.v1", "extract_sha256":sha256_hex(raw),
                 "registry_sha256":ex["inputs"]["registry_sha256"], "launch_abi":ex["launch_abi"]}, f, indent=1)
  if ax is not None:
    ax.update(extract=str(pathlib.Path(args.out).resolve()), extract_sha256=sha256_hex(raw))
    with pathlib.Path(args.for_generator).open("x") as f: f.write(json.dumps(ax, indent=1) + "\n")
  print("\n".join(he.lines(ex, ax)))
  return _session_map_sites(args, ex) if getattr(args, "sites", None) else 0


def _session_map_sites(args, ex=None) -> int:
  """session-map --sites FILE: the site map (workflow/site_map.py). With --recording REC and one --engine it is derived
  from the recording and written fresh; with --extract it is written in the same run, from --recording or the recording
  the inventory's node join names, with that join's launches on the sites; alone, FILE is read. Then each --site-query."""
  st = owner_import("boltbeam.workflow.site_map")
  path, rec = pathlib.Path(args.sites), getattr(args, "recording", None) or ((ex or {}).get("node_join") or {}).get("recording")
  try:
    if rec:
      if not args.engine or len(args.engine) != 1: return _fail("session-map --sites: one --engine names the recording's reader (data/cycle_roles.json sites)")
      doc = st.build(args.engine[0], rec)
      if ex is not None: st.attach_kernels(doc, ex)
      with path.open("x") as f: f.write(st.dump(doc))
      print(f"site map {path}: {len(doc['graphs'])} graphs, {sum(g['nodes'] for g in doc['graphs'])} sites ({doc['schema']}, {doc['recording']})")
    elif ex is not None: return _fail("session-map --extract --sites: the inventory names no recording (list it with --recording) and none was given")
    else: doc = json.loads(path.read_text())
    for words in getattr(args, "site_query", None) or []:
      print("\n".join(st.query(doc, words)[1]))
  except (Refused, OSError, KeyError, TypeError, ValueError, IndexError, re.error) as exc: return _fail(f"session-map --sites: {exc}")
  return 0


def _register_session_map(sub) -> None:
  p = sub.add_parser("session-map", help="Per-class decode and prefill ledger. Exit 1 for failed counts or >5% unattributed. See docs/session-map.md.")
  p = _OwnerFlags(p, SESSION_MAP_OWNER_FLAGS)   # the owner's analyses: listed only where their tooling is present
  p.add_argument("--prompt-pool",nargs=3,metavar=("SESSION","ARM","STEP"),help="Cold QSA score geometry for original, direct and KV-aligned pool padding")
  p.add_argument("--host-turnarounds",nargs="+",metavar=("SESSION_AB","TURN"),help="Host self time by scope between a pass's result and the next launch (LLAMA_HOST_MARKS=1 logs)")
  p.add_argument("--host-envelope",nargs=3,metavar=("TRACED","PLAIN","TURN"),help="Matched decode fixed-program CPU scopes only")
  p.add_argument("--reprice",help="Reprice a passing parsed session-map using its stored operands and measured route selections")
  p.add_argument("--ranked-queue",nargs="+",metavar="FILE",help="Passing map plus forecasts, tasks, witnessed --program joins or coverage scans. Family ceilings and feasible work per resource hour.")
  p.add_argument("--launch-fit",nargs=2,metavar=("MAP","WATERFALL"))
  p.add_argument("--read-probes",action="append",nargs="+",metavar="COUNTERS_OR_PRIMER",help="Weight paired counters or packed counters + optional primer receipt by verify calls")
  p.add_argument("--pack-budget",nargs=2,metavar=("SESSION","GGUF"),help="Estimate partial packed gate residency from one replay and a looped GGUF")
  p.add_argument("--pack-train",nargs=3,metavar=("SIGNED","DIAGNOSTIC","TURN"),help="Freeze hot expert selection from an earlier route sample and score on complete later turns")
  p.add_argument("--pack-readers",help="Bind mixed diagnostic readers to the original signed --manifest and packed selection")
  p.add_argument("--pack-check",nargs="*",metavar="PACKET",help="Round-trip each eligible GGUF tensor on CPU and bind captured packet hashes to layers, optionally index archived weight files")
  p.add_argument("--launch-table",help="Fresh Markdown path for --launch-fit")
  p.add_argument("--launch-check",help="Require exact agreement with a prior launch fit")
  p.add_argument("--collapse-to",type=int,help="Remaining launches for proportional sensitivity")
  p.add_argument("--headroom-gain",type=float,action="append",default=[],help="Required step saving for a replay tok/s increase")
  p.add_argument("--attention-rates",nargs="+",help="NCU read profiles, one per attention kernel, for fixed-yield sensitivity only")
  p.add_argument("--width-roofline",metavar="MAP",help="Split recorded exclusive step times by family at both bandwidth ceilings")
  p.add_argument("--work-ledger",nargs="+",metavar="MAP",help="Per model part: needed work at the limit, extra work, slower than the limit, waiting, unexplained. Reads --list-kernels --phase prefill records of any engine with rows in data/cycle_roles.json work")
  p.add_argument("--attn-tiles",nargs="+",default=[],metavar="ARM=COUNTS",help="With --work-ledger: an arm's attention tile counts (boltbeam.attn_tiles.v1 JSON lines, one a launch) price its attention launches on the tiles visited. ARM=COUNTS#RUN_ID picks a run of the file, ARM=COUNTS#RUN_ID@REQUEST,... the requests the trace holds")
  p.add_argument("--what-if",metavar="ROWS",help="With --work-ledger: proposals as data rows (boltbeam.ledger_whatif.v1: launches removed, bytes / operations moved into a host launch), each priced at the host's measured share, beside the ceiling at the limit")
  p.add_argument("--ledger-launches",action="store_true",help="With --work-ledger: every launch by part, its time at the limit and over it by kind, none left out")
  p.add_argument("--idle-audit",action="store_true",help="With --list-kernels on a decode trace: each idle gap's kind, the host pieces inside it (CUDA calls on the launching thread, host mark scopes from the server log, the rest), their class and each change's predicted saving (cycle_roles.json idle)")
  p.add_argument("--depths",nargs="+",type=int,default=[],help="With --work-ledger on decode records: tokens in the cache, one a map")
  p.add_argument("--chunk-rows",type=int,help="With --work-ledger on prompt records: the tokens of one prompt chunk (the engine's batch)")
  p.add_argument("--model-layout",nargs="+",metavar="LAYOUT",help="With --work-ledger: inspect --gguf-layout JSON of the model, then of the draft")
  p.add_argument("--stock-count",nargs=2,action="append",metavar=("COUNT_DIR","TRACE_DIR"),help="With --width-roofline, price clean intervals from matching stock routes and host gaps")
  p.add_argument("--width-mix",metavar="COUNTS",help="Reweight the common width rows on A and B recorded decode counts")
  p.add_argument("--tile-repeats",nargs=3,metavar=("HISTORY_TSV","REPEAT_PREFIX","SIGNED_LIST"),help="With --width-roofline, compare exact captured schedules across two bench rounds")
  p.add_argument("--step-map",action="append",metavar="TRACE@ARM",help="With --reprice, one trace session per input map for exclusive decode costs")
  p.add_argument("--workload-reads",nargs="+",metavar="NCU",help="With --reprice, compare streaming floors to the best physical read rate in these profiles")
  p.add_argument("--add-depth",help="Check a single supplementary depth against the cached series for --reprice or --waste")
  p.add_argument("--forecast-audit",help="Audit a prior window's proxy savings against matched capture repeats with rank correlation")
  p.add_argument("--expert-transfer",action="append",nargs=6,metavar=("BAND","MATH_LIST","BASE","ALT","OTHER_ALT","OTHER_BASE"),
                 help="With --reprice, audit expert weight reuse on two distinct saved routing inputs at one width")
  p.add_argument("--screen-abba",nargs=7,action="append",metavar=("WINDOW","PRECISION","HOURS","A1","B1","B2","A2"),
                 help="With --reprice, compare a matched captured-input prediction to its reverse repeat")
  p.add_argument("--math-roofline",action="store_true",help="Require signed operand shapes and measured hardware ceilings for each generated decode launch")
  p.add_argument("--kv-session",help="Matching session-ab record@arm with per-step acceptance enabled to determine valid KV lengths")
  p.add_argument("--route-session",help="Archive device CHECK session with measured router plans. Join by turn and signed launch order.")
  p.add_argument("capture", nargs="*", help="an nsys sqlite export as PATH@WINDOW: the window the session record tags its turns with")
  p.add_argument("--waste", nargs="+", metavar="MAP", help="Class waste evidence by phase and depth band from saved maps. Use a fresh --out")
  p.add_argument("--launch-inventory",help="Join compiled reference slots to --waste decode times. Diagnostic only.")
  p.add_argument("--audit-models",nargs=2,metavar=("MODEL_A","MODEL_B"),help="--compare A B: program structure by physical verify width. Give matching weight files and --bandwidth GBS SOURCE.")
  p.add_argument("--step-gate", action="store_true", help="with --compare A B: two cycle records (--list-kernels --out), B a kernel list's arm, A its base: the step-level verdict (wall, launches, busy, idle by call, waiting, streams at once; loss judged against the pass-to-pass noise, policy step_gate_z). Exit 1 = install refused")
  p.add_argument("--host-audit", nargs=2, metavar=("A", "B"), help="with --step-gate: the two arms' context-audit records (host-function timer), stated beside the verdict")
  p.add_argument("--hierarchy",metavar="CYCLE",help="audit a single --list-kernels record by visit, region and launch")
  p.add_argument("--schedule-impact",action="append",metavar="JOIN",help="--hierarchy: project a profiled schedule through a joined graph, once per changed width")
  p.add_argument("--prefix-control",help="with --schedule-impact: price previous-row work using a separate rs_rep_n capture distribution by width")
  p.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None, help="two map records (--out of two runs): B against A per window, by role, class, host idle by phase, waves and prefill views, ranked by the delta; reads only the two files (no capture, no --session)")
  p.add_argument("--after-prefill", type=int, default=8, help="the first N verify steps of each turn after its prefill, shown against the rest of the turn")
  p.add_argument("--session", action="append", help="Traced driver record or session_ab.json@ARM. Repeat for disjoint windows.")
  p.add_argument("--model", default=None, help="Main model header JSON. Defaults to the first session's GGUF header.")
  p.add_argument("--draft", default=None, help="Draft header JSON. Defaults to the recorded draft with shared output head removed when applicable.")
  p.add_argument("--lowering", default=None, help=LOWERING_HELP + " (the map's can_express for float rows)")
  p.add_argument("--engine", action="append", help="the engine's rows (data/kernel_registry.json): a fork, then its root")
  p.add_argument("--vendor", default=None, help="the GPU vendor's family rows (nvidia, amd)")
  p.add_argument("--target", help="the chip (data/targets.json): its measured bandwidth, matrix rates and shapes facts")
  p.add_argument("--k", type=int, help="draft tokens a step (0 without a draft)")
  p.add_argument("--kv-type", default=None, help="the KV cache's format (Q8_0, F16, ...)")
  p.add_argument("--selection", type=int, default=None, help="the KV cells a verify attention launch reads when the engine runs sparse attention")
  p.add_argument("--manifest", default=None, help="Manifest used for launch joins. Defaults to the single list named by the traced arm.")
  p.add_argument("--routing", default=None, help="Measured routing profile for expert bytes per verify (boltbeam routing).")
  p.add_argument("--untraced", action="append", help="Matching untraced driver record or PATH@ARM. With --reprice give original PATH@ARM runs in map order, then added depth, for family tok/s sensitivity.")
  p.add_argument("--reference", default=None, help="measured reference rows (JSON {rows: [{part (decode, prefill), phase, classes (or [\"*\"]), ms or gbs, source, window?}]})")
  p.add_argument("--draft-selection", type=int, default=None, help="the KV cells a draft attention launch reads, when the draft's attention is sparse too")
  p.add_argument("--previous", default=None, help="Prior map for stock checks. Ranking requires stable classes to agree within tolerance.")
  p.add_argument("--first", action="store_true", help="rank with no --previous (this plan's first audit; the record says so)")
  p.add_argument("--generator-answers", default=None, help="Generator answers.json for recorded windows. Missing answers stay unasked.")
  p.add_argument("--floors", default=None, help="Additional bytes by class, scaled by optional depth. JSON rows contain class, bytes, source and optional depth.")
  p.add_argument("--h2d-gbs", type=float, default=None, help="Measured host-to-device GB/s. Defaults to the saved single-GPU probe.")
  p.add_argument("--name", default=None, help="this record's name, for a later --previous")
  p.add_argument("--server-log", default=None, help="Graph loss and reuse log. Defaults to the traced session arm's log.")
  p.add_argument("--summary-groups", default=None, help="Display disjoint kernel_registry summary groups with their step total.")
  p.add_argument("--bandwidth", nargs=2, default=None, metavar=("GBS", "SOURCE"), help="Measured bandwidth at this run's clock or power cap and its source, overriding target bandwidth.")
  p.add_argument("--require-independent", action="store_true", help="Exit 1 if a window lacks server decode timing to check its step cut.")
  p.add_argument("--tok-step", type=float, default=None, help="tokens a step for tok/s beside the run's own (its turns' step_identity)")
  p.add_argument("--top", type=int, default=14, help="shape flags shown per window (every class is always shown; the record holds all); with --compare, rows shown per part")
  p.add_argument("--kernels", action="store_true", help="print every per-kernel row (key, origin, compute families, class, phase, ms a step); the record always holds them")
  p.add_argument("--extract", default=None, metavar="INVENTORY", help="Full-identity inventory to extract hand kernels, templates, launch details, resources and counters.")
  p.add_argument("--load-census", action="append", help="with --extract: opt-in compiled SASS census receipt; exact binary/cubin, raw symbol, profile and addressed-code digests must bind; otherwise fact stays absent with reason")
  p.add_argument("--refresh-native-stages",type=pathlib.Path,help="transfer audited projection annotations to matching source, SASS, launch and capture evidence")
  p.add_argument("--native-proof",type=pathlib.Path,help="fresh native weight capture proof for --refresh-native-stages")
  p.add_argument("--sass-census", metavar="SYMBOL", help="CPU-only static load/dependency/arithmetic sites for one exact compiled symbol; requires --binary, --sass-profile and fresh --out")
  p.add_argument("--sass-profile", help="exact cuobjdump architecture profile for --sass-census (no implicit profile selection)")
  p.add_argument("--sass-prewait", action="store_true", help="with --sass-census: prove straight-line wait prefix load arguments from the cubin ABI")
  p.add_argument("--sass-abi", action="store_true", help="with --sass-census: list ELF parameter extents and direct bank-0 load offsets without a safety verdict")
  p.add_argument("--source-tree", default=None, help="with --extract: the engine's source tree (a git checkout)")
  p.add_argument("--source-base", default=None, help="with --extract: the upstream commit the tree forks; definitions new or changed since it are hand")
  p.add_argument("--window", default=None, help="with --extract: the inventory window to read (when it has several)")
  p.add_argument("--binary", default=None, help="with --extract: the engine library (libggml-cuda.so): registers, stack, local, shared by cuobjdump")
  p.add_argument("--reference-inventory", action="append", help="additional single-window inventory for compiled reference matching only")
  p.add_argument("--reference-session", help="session-ab result with baseline B environment for conditional reference dispatch")
  p.add_argument("--generated", action="append", default=None, help="With --extract, a manifest to match generated kernels to hand IDs for rung 1. Repeatable.")
  p.add_argument("--launch-abi", help="project engine ABI layouts for stock and port launch rules")
  p.add_argument("--recipe-build", help="engine build whose compile_commands.json supplies ABI flags")
  p.add_argument("--recipe-abi", help="project compiler-checked recipe layouts with the extract digest")
  p.add_argument("--generator-root", default=None, help="with --for-generator: the generator's checkout; each present axis's flag is checked against its template module's source")
  p.add_argument("--base-binary", default=None, help="with --extract and --binary: the upstream build's library: sass_origin new / changed / same beside the source diff")
  p.add_argument("--counters", action="append", default=None, help="with --extract: kernel-diff records, repeatable. With --reprice: one ncu-audit --profile-loads report with math")
  p.add_argument("--measured-launches", action="append", help="with --extract and --generated: a paired, capture-bound device launch timing receipt (repeatable)")
  p.add_argument("--for-generator", default=None, help="with --extract: also write each kernel's starting axes for its template (boltbeam.hand_kernel_axes.v1)")
  p.add_argument("--layout", default=None, help="with --extract --for-generator: the model's inspect --gguf-layout JSON; each kernel gets its generator record (boltbeam.kernel_record.v1) from it, --session PATH@ARM (the server argv) and its identity")
  p.add_argument("--sites", default=None, metavar="FILE", help="the site map (boltbeam.site_map.v1): one record a graph node of a recording, what it writes, reads and which launch took it. With --recording REC --engine E: derived and written fresh; with --extract: written by the same run; alone: read. See docs/session-map.md")
  p.add_argument("--site-query", action="append", nargs="+", metavar="Q", help="with --sites, repeatable: [GRAPH] buffers [REGEX] | [GRAPH] passes FAMILY [REGION] | [GRAPH] move NODE BEFORE | graphs | gaps | facts FAMILY")
  p.add_argument("--recording", default=None, help="with --list-kernels: observer recording for per-launch target roles, or with --full-identities: a region-record folder (spy.jsonl) of the same build and server line; each launch is joined to the graph node it ran (op, src/dst types, ne, nb, node index); ambiguity or a count mismatch refuses by name")
  p.add_argument("--program", default=None, help="with --list-kernels --recording REC --target T: a generator launch program (program-wN.json); its launches joined to the trace's durations: ms on the longest value chain per role, SM share of each launch under one wave, and the dependency-aware bounds for widening (chained launches merged) and side-by-side runs; --out writes the record (fresh)")
  p.add_argument("--weights", action="store_true", help="with --list-kernels --target T: the weight bytes each decode role reads a pass and a verify row, from the run's own model files (the session record's server command), and the GB/s its executing ms imply")
  p.add_argument("--full-identities", action="store_true", help="with --list-kernels: lossless observed demangled/block/grid inventory JSON; --out must be fresh; diagnostic only")
  p.add_argument("--list-kernels", action="store_true", help="Show launches and busy ms per turn by phase, family and class. Engine rows optional.")
  p.add_argument("--products", default=None, metavar="PROGRAM", help="with --list-kernels --phase prefill: each matrix-product launch named by its graph node, joined in launch order to a generator launch program (program-wN.json) a graph evaluation; per tensor launches, ms, median us and TOPS (workflow/session_map.product_join); an evaluation whose count differs refuses by name")
  p.add_argument("--copies", nargs="?", const="HtoD", default=None, choices=("HtoD", "DtoH", "DtoD", "PtoP"), help="with --list-kernels: one copy kind (default HtoD; --top exact sizes listed) over the --phase window by power-of-two size class: copies, bytes, busy ms, distinct sizes, the step between them, bytes by quarter of the window, a ubatch (prefill: the run's -ub); the largest exact sizes; --out writes the record (fresh)")
  p.add_argument("--phase", choices=("decode", "prefill"), default="decode", help="with --list-kernels: the role view over the decode cycle (default) or each traced turn's prefill window (roles from data/cycle_roles.json prefill_engines)")
  p.add_argument("--since", default=None, help="Earlier map for key changes and ms per step. Exit 1 when new keys exceed z standard errors.")
  _record_command(p, cmd_session_map)


def cmd_step_predict(args) -> int:
  from boltbeam.workflow import step_axes as sa
  if missing := [p for p in (args.base, args.change) if not pathlib.Path(p).is_file()]:
    return _fail(f"step-predict: no such file: {', '.join(missing)}")
  base, change = (json.loads(pathlib.Path(p).read_text()) for p in (args.base, args.change))
  try:
    from boltbeam.workflow.session_map import SCHEMA as MAP_SCHEMA
    if base.get("schema") == MAP_SCHEMA:
      if args.step_ms is None or args.tokens_per_step is None or not args.step_source:
        return _fail("step-predict: a session map as the base takes --step-ms, --tokens-per-step and --step-source (the measured untraced step)")
      src = {"label": "measured", "source": args.step_source}
      g = lambda v, why: {"value": v, **src} if v is not None else {"value": None, "label": "unknown", "test": why}  # noqa: E731
      base = sa.base_from_map(base, {"value": args.step_ms, **src}, {"value": args.tokens_per_step, **src}, g(args.rebuild_ms, "one graph rebuild's host ms"),
                              g(args.not_reused, "1 - graphs reused / decode steps"))
    elif base.get("schema") != sa.BASE_SCHEMA:
      return _fail("step-predict: --base is a session map record (boltbeam.session_map.v1) or a step base (boltbeam.step_base.v1)")
    out = sa.predict(base, change)
  except (KeyError, ValueError, TypeError) as exc:
    return _fail(f"step-predict: {type(exc).__name__}: {exc}")
  _save_report(args.out, {**out, "base": base, "change": change})
  print("\n".join(sa.lines(out)))
  return 0


def _register_step_reports(sub) -> None:
  p = sub.add_parser("step-predict", help="Predict ms per step and tok/s from measured baselines. Any unknown term makes the total unknown.")
  p.add_argument("--base", required=True, help="a session map record (with --step-ms etc.) or a step base (boltbeam.step_base.v1)")
  p.add_argument("--change", required=True, help="the candidate as data (boltbeam.step_change.v1): width_mix, entry_widths, passes, graph, rows, terms")
  p.add_argument("--step-ms", type=float, default=None, help="the base's measured untraced ms a step")
  p.add_argument("--tokens-per-step", type=float, default=None, help="the base's measured tokens a step")
  p.add_argument("--step-source", default=None, help="where the step and tokens were measured (run folder, arm)")
  p.add_argument("--rebuild-ms", type=float, default=None, help="one graph rebuild's measured host ms (unknown without)")
  p.add_argument("--not-reused", type=float, default=None, help="the base's graphs not reused a step, measured (server log)")
  _record_command(p, cmd_step_predict)

  p = sub.add_parser("step-identity", help="Split decode speed changes into tokens per step and step time, with draft and acceptance counts.")
  p.add_argument("--host-counters",action="store_true",help="Read per-request host counter differences for untraced replay arms")
  p.add_argument("--region-sensitivity",nargs=3,metavar=("COMPARE","WINDOW","TURN"),help="Conditional B minus A time transfer to untraced replay, TURN number or all")
  p.add_argument("run", nargs="+", help="NAME=PATH: a server log, a driver record (.json), or session-ab's record as PATH@ARM (each valid block)")
  p.add_argument("--engine", action="append", required=True, help="the engine's rows: log lines (data/step_axes.json), the tokens its prompt pass makes (kernel_registry.json decode)")
  p.add_argument("--window-log", default=None, help="an engine's own per-window draft log (Basalt --draft-log): rows, tokens and ms a window by rows, acceptance by draft position; read alone")
  p.add_argument("--turns", action="store_true", help="include turns; with --clean-yield show accepted prefix count bounds by position from server counters")
  p.add_argument("--clean-yield",type=int,metavar="MIN_DEPTH",help="Counts and tokens/step before and after repeat filtering per valid session block")
  p.add_argument("--shadow-long-order",type=int,help="score recorded proposals using this minimum suffix match for union")
  p.add_argument("--draft-options",action="store_true",help="Prompt-index and reduced-vocabulary diagnostics on held-out targets")
  p.add_argument("--compare-steps",action="store_true",help="Split two session replay arms by native engine counters at matched blocks and turns")
  p.add_argument("--draft-id-pack",help="Audit accepted prefixes against the first tier of this draft vocabulary pack on count-only logs")
  p.add_argument("--draft-request-coverage",action="store_true",help="Upper bound from byte strings in preceding request text only, without retokenization")
  p.add_argument("--draft-request-cap",type=int,help="Total static and request rows for the offline prefix test")
  p.add_argument("--draft-request-price",help="Matched --compare-steps report, full then short, to debit CPU selection only")
  p.add_argument("--draft-trim-map",help="Price shorter observed drafts against a single traced decode window with matching widths")
  p.add_argument("--draft-price-bands",help="Scope draft price policy to the matching session-live band")
  p.add_argument("--draft-feedback",help="Adaptive test-draft-cum replay for --draft-trim-map")
  p.add_argument("--draft-scorer-program",action="append",help="Width program with captured pooled scorer prices, repeat per width")
  p.add_argument("--draft-row-header",help="Emit a diagnostic static row map rendered by the generator after the draft ID audit")
  p.add_argument("--draft-row-control",action="store_true",help="Emit the full domain through the same gather, for an identity control")
  p.add_argument("--draft-vocab-prefix",type=int,help="Limit frequency counts to first N available prompt tokens")
  p.add_argument("--draft-refresh-rows",type=int,help="Also replay a bounded prompt vocabulary extended through each verified anchor")
  p.add_argument("--draft-prior-rows",action="store_true",help="Fill spare rows by earlier candidate frequency within one chronological recording")
  p.add_argument("--draft-prior-export",help="New directory for frozen prior and mandatory token IDs")
  p.add_argument("--draft-prior-through",type=int,help="Last recording turn allowed to update prior candidate counts")
  p.add_argument("--draft-reserve",nargs=2,metavar=("SESSION","BUILD"),help="Reserve the existing vocab-subset always IDs before prior fill")
  p.add_argument("--pair-prices",help="clean step JSONL with turn, band, width prices and measured mean step ms for held-out selector comparison")
  p.add_argument("--logit-vectors",nargs=2,metavar=("LEFT","RIGHT"),help="Compare complete target logit vectors of two replay logs up to the first token flip")
  p.add_argument("--prefix-hashes",action="store_true",help="Compare full target logit fingerprints through the first flip on two count-only PATH@ARM records")
  p.add_argument("--stopping-gate",action="store_true",help="Free-running reply quality only, never authorizes timing")
  p.add_argument("--compare-tool-calls",action="store_true",help="Compare structured calls locally without exporting arguments")
  p.add_argument("--visible-excerpts",action="store_true",help="Include only explicitly marked model text for local review")
  p.add_argument("--loop-sweep",action="store_true",help="Exact consecutive spans by section from signed and observed session records")
  p.add_argument("--stop-prices",help="Width price JSONL for count-only stop arms or shadow replay")
  p.add_argument("--stop-clock",metavar="COUNTS",help="B-only monotonic step samples and reprice an existing stop count report")
  p.add_argument("--stop-reference",nargs=3,metavar=("SIGNED","SHADOW","B"),help="Reprice aligned fixed turns using signed-matched shadow widths")
  p.add_argument("--stop-replay",action="store_true",help="Conserve reply tokens in a recorded lattice replay")
  p.add_argument("--stop-mixer",action="store_true",help="Test odds estimators with whole turns held out")
  p.add_argument("--verify-margins",metavar="POSITIONS_JSONL",help="Compare signed and diagnostic PATH@ARM; write verified draft rows and depth summary")
  p.add_argument("--loop-proof",action="store_true",help="Count-only reference and guarded PATH@ARM comparison with per-fire evidence")
  p.add_argument("--known-repeat",action="append",default=[],help="Known repeat label:arm:turn, excluded only from nonloop controls")
  p.add_argument("--teacher-export",help="Write signed reply IDs after OFF equivalence checks")
  p.add_argument("--teacher-gate",metavar="TEACHER",help="Compare forced policy and width control session records")
  p.add_argument("--teacher-policy-run",help="Bind a forced yielding policy and its controls to the timed guarded arms")
  p.add_argument("--teacher-coverage",metavar="SHORT_SESSION",help="Append separate unscored recorded calls after the signed prefix for full graph coverage")
  _record_command(p, cmd_step_identity)

  p = sub.add_parser("span-saving", help="what one candidate kernel replacing a run of stock launches saves in the model: the run's measured wall "
                     "(PDL overlap counted once, idle gaps in) minus the candidate's time, beside the summed-time projection (boltbeam.span_saving.v1); exits 1 when the run never occurs")
  p.add_argument("capture", help="an nsys sqlite export")
  p.add_argument("--run", action="append", required=True, help="one launch of the run, in order: a regular expression searched in kernel names (anchor it with ^...$), NAME@gridX to key the grid; repeatable")
  p.add_argument("--candidate-us", type=float, default=None, help="the candidate's in-model time a copy, us (its bench, back-to-back copies in one graph)")
  p.add_argument("--candidate-source", default=None, help="where the candidate's time comes from (a run folder file, or the model that estimates it)")
  p.add_argument("--candidate-estimate", action="store_true", help="the candidate's time is an estimate (a model's figure), not a bench measurement")
  p.add_argument("--per-step", type=float, default=None, help="occurrences a decode step (or a turn): gives the saving a step")
  p.add_argument("--stock-for", nargs=2, default=None, metavar=("HASH", "PASS:SHAPE"), help="the candidate (its hash) whose stock side this run is, and its pass and shape: written into the record")
  _record_command(p, cmd_span_saving)


def cmd_step_identity(args) -> int:
  if getattr(args, "window_log", None):   # an engine's own per-window log, read alone (the runs are not read)
    from boltbeam.collectors import replay as rp
    fn = (rp.REPLAY_ENGINES.get(args.engine[-1]) or {}).get("window_log")
    if fn is None: return _fail(f"step-identity --window-log: {args.engine[-1]} has no window log reader (collectors/replay REPLAY_ENGINES window_log)")
    try: print("\n".join(fn(pathlib.Path(args.window_log).read_text())))
    except (OSError, ValueError, IndexError) as exc: return _fail(f"step-identity --window-log: {exc}")
    return 0
  options={} if getattr(args,"draft_options",False) else None
  pack=getattr(args,"draft_id_pack",None)
  request_coverage=getattr(args,"draft_request_coverage",False)
  request_cap=getattr(args,"draft_request_cap",None)
  if getattr(args,"draft_scorer_program",None) and not args.draft_feedback: return _fail("scorer pricing requires --draft-feedback")
  if getattr(args,"draft_price_bands",None) and not args.draft_trim_map: return _fail("price bands require --draft-trim-map")
  if getattr(args,"draft_feedback",None) and not args.draft_trim_map: return _fail("draft feedback requires --draft-trim-map")
  request_price=getattr(args,"draft_request_price",None)
  if request_price and request_cap is None: return _fail("request price needs --draft-request-cap")
  if request_cap is not None and not request_coverage: return _fail("request cap needs --draft-request-coverage")
  if request_coverage and not pack: return _fail("request coverage needs --draft-id-pack")
  header=getattr(args,"draft_row_header",None)
  control=getattr(args,"draft_row_control",False)
  if control and not header: return _fail("--draft-row-control needs --draft-row-header")
  if header and (not pack or len(args.run)!=1): return _fail("--draft-row-header requires one audited pack run")
  if pack and (args.clean_yield is None or options is not None or args.shadow_long_order is not None): return _fail("--draft-id-pack needs --clean-yield alone")
  prefix=getattr(args,"draft_vocab_prefix",None)
  capacity=getattr(args,"draft_refresh_rows",None)
  prior={} if getattr(args,"draft_prior_rows",False) else None
  through=getattr(args,"draft_prior_through",None)
  if through is not None:
    if prior is None or through<=0: return _fail("positive --draft-prior-through requires --draft-prior-rows")
    prior["through"]=through
  if prior is not None and capacity is None: return _fail("--draft-prior-rows requires --draft-refresh-rows")
  if capacity is not None and (options is None or capacity<=0): return _fail("positive --draft-refresh-rows requires --draft-options")
  if prefix is not None and (options is None or prefix<=0): return _fail("positive --draft-vocab-prefix requires --draft-options")
  if options is not None and not args.pair_prices: return _fail("--draft-options requires --pair-prices")
  from boltbeam.workflow import step_identity as si, session_compare as sc
  if reserve:=getattr(args,"draft_reserve",None):
    if prior is None: return _fail("--draft-reserve requires --draft-prior-rows")
    from boltbeam.workflow import vocab_subset
    try:
      ad=vocab_subset.adapter(args.engine[-1] if isinstance(args.engine,list) else args.engine)
      argv=json.loads(pathlib.Path(reserve[0]).read_text())["inputs"]["server_argv"]
      model=[b for a,b in zip(argv,argv[1:]) if a in ("-m","--model")][-1]
      forced=[b for a,b in zip(argv,argv[1:]) if a=="--reasoning-budget-message"]
      prior["reserve"]=set().union(*ad.always(ad.vocab(model,declared_padding=True),ad.tokenizer(model,reserve[1]),forced).values())
    except (OSError,ValueError,TypeError,IndexError,KeyError) as e: return _fail(f"draft reserve session or model: {e}")
  label,field,proof="stop prices","status",False
  try:
    if getattr(args,"compare_steps",False):
      label,field="native replay comparison","scope"
      if len(args.run)!=2 or not args.out: raise ValueError("need two NAME=PATH@ARM runs and --out")
      report=si.compare_steps(args.run)
      if args.engine!=report["engines"]: raise ValueError("supply both --engine names in arm order")
      _save_report(args.out,report)
      print(report[field])
      return 0
    if prices:=getattr(args,"stop_prices",None):
      analyze=si.stop_mixer if args.stop_mixer else si.stop_replay if args.stop_replay else si.stop_counts
      report=si.stop_clock(args.run,prices,args.stop_clock,args.stop_reference) if args.stop_clock else analyze(args.run,prices)
    elif positions:=getattr(args,"verify_margins",None):
      label,field="verification margins","total"
      if len(args.run)!=2 or not args.out: raise ValueError("need two PATH@ARM runs and --out")
      report=si.verify_margins(*args.run,positions)
    elif getattr(args,"loop_proof",False):
      label,proof="loop proof",True
      report=si.loop_proof(*args.run,expected=args.known_repeat)
    elif getattr(args,"loop_sweep",False):
      label,field="loop sweep","thresholds"
      report=si.loop_sweep(args.run,args.known_repeat)
    elif extra:=getattr(args,"teacher_coverage",None):
      label="teacher coverage"
      si.teacher_coverage(*args.run,extra,args.out)
      return 0
    elif getattr(args,"teacher_export",None) or getattr(args,"teacher_gate",None):
      label,proof="teacher",True
      export,teacher=getattr(args,"teacher_export",None),getattr(args,"teacher_gate",None)
      if export and teacher: raise ValueError("choose one teacher operation")
      report=si.teacher_export(*args.run,export) if export else si.teacher_gate(teacher,args.run,args.teacher_policy_run)
    else: report=None
    if report is not None:
      _save_report(args.out,report)
      print(report[field])
      return 2 if proof and report["status"]!="pass" else 0
  except (OSError,ValueError,KeyError,TypeError,IndexError) as e: return _fail(f"{label}: {e}")
  gate,vectors=getattr(args,"stopping_gate",None),getattr(args,"logit_vectors",None)
  tools=getattr(args,"compare_tool_calls",False)
  if getattr(args,"visible_excerpts",False): tools="visible"
  if tools and not gate: return _fail("--compare-tool-calls requires --stopping-gate")
  hashes=getattr(args,"prefix_hashes",False)
  if gate or vectors or hashes:
    if options is not None or args.pair_prices or args.turns or args.clean_yield is not None or args.shadow_long_order is not None:
      return _fail("cannot combine identity diagnostics with yield or draft scoring")
    if sum(map(bool,(gate,vectors,hashes)))!=1: return _fail("choose one identity diagnostic")
    try:
      if hashes: result=si.compare_prefix_hashes(*args.run)
      else: result=si.stopping_gate(*args.run,tools=tools) if gate else si.compare_vectors([s.split("=",1)[-1] for s in args.run],vectors)
      _save_report(args.out,result)
      if gate or not args.out: print(result["status"] if gate and args.out else json.dumps(result))
      return 2 if gate and result["status"]=="refused" else 0
    except (OSError,ValueError,TypeError,KeyError) as e: return _fail(f"step-identity: {e}")
  from boltbeam.collectors import replay
  from boltbeam.workflow.session_ab import untraced_runs
  runs,depth = {},args.clean_yield
  prices = None
  if args.pair_prices:
    if args.shadow_long_order is None: return _fail("--pair-prices needs --shadow-long-order")
    try: prices = [json.loads(line) for line in pathlib.Path(args.pair_prices).read_text().splitlines()]
    except (OSError,ValueError) as exc: return _fail(str(exc))
  if args.shadow_long_order is not None and depth is None: return _fail("shadow scoring needs --clean-yield")
  host_rows,input_profiles,preludes={},{},{}
  for spec in args.run:
    name, _, src = spec.partition("=")
    path, _, arm = src.rpartition("@") if "@" in src and "/" not in src.rpartition("@")[2] else (src, "", "")
    try:
      if not name or not pathlib.Path(path).is_file(): raise ValueError(f"missing NAME or file {path}")
      if depth is not None and (not arm or not path.endswith(".json")): raise ValueError("--clean-yield needs session JSON@ARM")
      text = pathlib.Path(path).read_text(errors="replace")
      if not path.endswith(".json"): runs[name] = si.from_log(text, args.engine)
      elif not arm: runs[name] = replay.llama_turns(json.loads(text)["turns"])
      else:
        d,folder = json.loads(text),pathlib.Path(path).parent
        blocks = untraced_runs(d,arm) if depth is None else [a for a in d["arms"] if a["name"]==arm and a.get("valid")]
        if not blocks: raise ValueError("no valid arm")
        for index,a in enumerate(blocks,1):
          label = f"{name}#{a['block']+1}"
          if label in runs: label += f".{index}"
          runs[label] = si.clean_yield(a["turns"],args.engine,depth,a) if depth is not None else replay.llama_turns(replay.arm_turns(a,folder,tb.engine_keys(args.engine)[-1]))
          if getattr(args,"host_counters",False):
            from boltbeam.collectors.session_ab import log_of
            from boltbeam.workflow.session_map import _request_counters, fixed_input_profile, host_preludes
            if a.get("attribution"): raise ValueError("host counters require untraced arms")
            log=log_of(folder,a).read_text(errors="replace")
            if profile:=fixed_input_profile(log): input_profiles[label]=profile
            if summary:=host_preludes(log): preludes[label]=summary
            host_rows[label]=[dict(turn=t["i"],**_request_counters(log,t,args.engine)) for t in a["turns"]]
          if pack:
            from boltbeam.collectors.session_ab import log_of
            if not d["inputs"]["count_only"]: raise ValueError("draft IDs require count-only")
            ids=set()
            facts=owner_import("boltbeam.collectors.replay_basalt","basalt_headers")(["serve",pack],draft_ids=ids)["main"]
            if not ids: raise ValueError("missing packed draft vocabulary")
            from boltbeam.profile import gguf
            meta=gguf.read_gguf_split(replay.model_of(d["inputs"]["server_argv"]))[0]
            tokens=meta["tokenizer.ggml.tokens"]
            requests=si.draft_request_text(d["inputs"]["session"],a["turns"],meta["tokenizer.ggml.model"]) if request_coverage else None
            other=facts["meta"].get("tokenizer.ggml.tokens")
            with log_of(folder,a).open(errors="replace") as lines:
              runs[label]["draft_ids"]=dict(pack=facts["draft_vocabulary"],**si.draft_id_coverage(lines,a["turns"],ids,depth,tokens,other,requests,request_cap))
            if request_price:
              sel=runs[label]["draft_ids"]["selector"]
              sel["budget"]=si.selector_budget(json.loads(pathlib.Path(request_price).read_bytes()),d["inputs"]["session"]["sha256"],d["power_cap_w"],a["turns"],sel)
          if getattr(args,"draft_trim_map",None):
            from boltbeam.collectors.session_ab import log_of
            if depth is None or not d["inputs"]["count_only"]: raise ValueError("draft trim requires count-only clean-yield")
            mapped=json.loads(pathlib.Path(args.draft_trim_map).read_bytes())
            window,=mapped["windows"]
            trace=json.loads(pathlib.Path(mapped["session"]).read_bytes())
            if trace["inputs"]["session"]["sha256"]!=d["inputs"]["session"]["sha256"] or trace["power_cap_w"]!=d["power_cap_w"]: raise ValueError("draft trim session or power mismatch")
            from boltbeam.workflow.session_ab import attribution_runs
            traced,=[t for arm0 in attribution_runs(trace,mapped["arm"]) if arm0.get("attribution") and arm0["trace_gates"][window["window"]]["passed"] for t in arm0["turns"] if t.get("win")==window["window"]]
            with log_of(folder,a).open(errors="replace") as lines:
              runs[label]["draft_trim"]=si.draft_trim(lines,a["turns"],window["cycle"],pathlib.Path(args.draft_feedback).read_text() if args.draft_feedback else None, [json.loads(pathlib.Path(p).read_bytes()) for p in args.draft_scorer_program or []])
            matched,=[t for t in a["turns"] if t["i"]==runs[label]["draft_trim"]["matched_turn"]]
            if any(matched[k]!=traced[k] for k in ("i","sha256","prompt_tokens","predicted_n","draft_n","draft_accepted")): raise ValueError("draft trim trace mismatch")
            if getattr(args,"draft_price_bands",None):
              trim=runs[label]["draft_trim"]
              bands=json.loads(pathlib.Path(args.draft_price_bands).read_bytes())
              trim["band_policy"]=si.price_band_policy(trim,a["turns"],bands)
              trim["adjacent_policy"]=si.price_band_policy(trim,a["turns"],bands,adjacent=True)
          if args.shadow_long_order is not None:
            if prior is not None: si.check_prior_order(prior,d["inputs"])
            from boltbeam.collectors.session_ab import log_of
            with log_of(folder,a).open(errors="replace") as lines:
              runs[label]["shadow"] = si.shadow_yield(lines,a["turns"],args.shadow_long_order,a["fill"],None if prices is None else {r["turn"] for r in prices},options,prefix,capacity,prior)
            runs[label]["shadow_counts"] = {i:si.shadow_counts(rows) for i,rows in runs[label]["shadow"].items()}
          if depth is not None and args.turns:
            runs[label]["accepted_bounds_by_position"]=sc.accepted_prefixes(folder,a,runs[label]["all"]["ids"])
    except (OSError,KeyError,ValueError,TypeError) as exc:
      return _fail(f"step-identity: {name}: {type(exc).__name__}: {exc}")
  if prices is not None:
    try: comparison = si.pair_comparison(runs,prices)
    except (KeyError,TypeError,ValueError) as exc: return _fail(f"pair scoring: {exc}")
    if options is not None: comparison={"by_turn":options,"bands":{r["turn"]:r["band"] for r in prices}}
    if dest:=getattr(args,"draft_prior_export",None):
      if not prior or not prior.get("reserve") or prior.get("trained")!=prior.get("through") or not prior.get("counts"): return _fail("missing frozen prior or reserved IDs")
      folder=pathlib.Path(dest); folder.mkdir(mode=0o700)
      for name,rows in (("reserved",sorted(prior["reserve"])),("prior",[t for t,_ in prior["counts"].most_common()])):
        (folder/name).write_text("".join(f"{i}\n" for i in rows))
    _save_report(args.out, comparison)
    print(json.dumps(comparison))
    return 0
  if header:
    if len(runs)!=1 or not next(iter(runs.values())).get("draft_ids"): return _fail("one verified draft arm required")
    try:
      static_row_map = owner_import("boltbeam.search.generator_repo").module("indexed_gather").static_row_map
      source=static_row_map(range(len(tokens)) if control else sorted(ids),len(tokens))
      with pathlib.Path(header).open("x") as f: f.write(source)
    except (ImportError,OSError,ValueError,Refused) as exc: return _fail(f"draft row emission: {exc}")
  try:
    scenario=getattr(args,"region_sensitivity",None)
    rec = {"runs":runs} if depth is not None else si.record(runs, args.engine, turns=args.turns or bool(scenario))
    if getattr(args,"host_counters",False):
      if host_rows.keys()!=runs.keys(): raise ValueError("host counters require JSON@ARM")
      rec["host_counters"]=host_rows
      if input_profiles: rec["arm_fixed_input_profile"]=input_profiles
      if preludes: rec["arm_preludes"]=preludes
    if scenario:
      if depth is not None or any(not s.rpartition("@")[0].endswith(".json") or not s.rpartition("@")[2] for s in args.run): raise ValueError("region sensitivity requires replay JSON@ARM")
      src,window,turn=scenario
      rec["region_sensitivity"]=si.region_scenarios(rec,_load_json(pathlib.Path(src)),window,None if turn=="all" else int(turn))
  except (OSError,KeyError,TypeError) as exc: return _fail(f"step-identity: {exc}")
  except ValueError as exc: return _fail(f"step-identity: {exc}")
  _save_report(args.out, rec)
  print(json.dumps(runs) if depth is not None else "\n".join(si.lines(rec)))
  return 0 if all(rec["runs"].values()) else 1




def cmd_frontier_profile(args) -> int:
  exactness, profile = owner_import("boltbeam.workflow.frontier_profile", "exactness", "profile")
  try:
    _write(exactness(args.session, args.plan) if args.exact else profile(args.session, args.plan, timed=args.timed), args.out)
    return 0
  except (KeyError, ValueError, OSError, TypeError, Refused) as exc:
    return _fail(f"frontier-profile: {exc}")


def cmd_trace_diff(args) -> int:
  trace_diff = owner_import("boltbeam.workflow.trace_diff")
  try:
    if args.prime_sample and not args.cache_chain: return _fail("--prime-sample requires --cache-chain")
    if (args.handoff_turn or args.cache_chain) and not args.handoffs: return _fail("--handoff-turn and --cache-chain require --handoffs")
    if args.handoffs:
      if any((args.candidate,args.vary,args.fallbacks,args.dispatch_source,args.dispatch_config,
              args.dispatch_session,args.dispatch_graphs,args.cost_session,args.reuse_attention)):
        return _fail("trace-diff --handoffs needs one saved trace and no comparison options")
      _write(trace_diff.handoff_inventory(args.baseline,args.handoff_turn,args.pair,args.cache_chain,args.prime_sample),args.out)
      return 0
    if not args.candidate: return _fail("trace-diff comparison requires a candidate")
    if args.fallbacks and args.pair:
      return _fail("trace-diff: --fallbacks reads raw hand symbols without --pair aliases")
    if args.dispatch_source:
      if not args.fallbacks or args.vary: return _fail("dispatch census requires --fallbacks and a fixed profile")
      audit = owner_import("boltbeam.search.dispatch", "audit")
      report = audit(pathlib.Path(args.baseline), pathlib.Path(args.candidate), args.cost_session, args.reuse_attention, args.dispatch_session, args.dispatch_graphs)
      if args.dispatch_config:
        configured_routes = owner_import("boltbeam.search.dispatch", "configured_routes")
        report["configured"]=configured_routes(args.dispatch_config,pathlib.Path(args.baseline),report)
      _write(report,args.out)
      if not report["closed"]:
        return _fail("dispatch closure refused: " + str(report["counts"]) + " see source_errors and refusals")
      return 0
    if args.cost_session or args.reuse_attention or args.dispatch_session or args.dispatch_graphs or args.dispatch_config: return _fail("cost or reuse audit requires --dispatch-source")
    compare = trace_diff.compare_fallbacks if args.fallbacks else trace_diff.compare
    _write(compare(args.baseline, args.candidate, vary=args.vary, **({} if args.fallbacks else {"pairs": args.pair})), args.out)
    return 0
  except (KeyError, IndexError, ValueError, OSError, TypeError, Refused) as exc:
    return _fail(f"trace-diff: {exc}")



# session-map's owner analyses (the ETL extract, the site map, the work ledger and idle audit, launch fits, read probes,
# the cycle hierarchy and program joins): each flag registered only where the module it runs is present (cli/region.py,
# the owner sentinel, for the cycle_roles.json readers); elsewhere it is absent and its value None.
_ETL = "boltbeam.workflow.hand_extract"
SESSION_MAP_OWNER_FLAGS = {
  **{f: _ETL for f in ("--extract", "--load-census", "--refresh-native-stages", "--native-proof", "--sass-census", "--sass-profile",
                       "--sass-prewait", "--sass-abi", "--source-tree", "--source-base", "--reference-inventory", "--reference-session",
                       "--generated", "--launch-abi", "--recipe-build", "--recipe-abi", "--generator-root", "--base-binary",
                       "--measured-launches", "--for-generator", "--layout")},
  "--waste": _ETL,   # waste() reads the extract's axis inventory and the dispatch audit's replay switches
  "--sites": "boltbeam.workflow.site_map", "--site-query": "boltbeam.workflow.site_map",
  **{f: "boltbeam.roofline.work_ledger" for f in ("--work-ledger", "--what-if", "--attn-tiles", "--ledger-launches", "--idle-audit")},
  **{f: "boltbeam.workflow.launch_cost" for f in ("--launch-fit", "--launch-table", "--launch-check", "--attention-rates")},
  **{f: "boltbeam.search.read_probe" for f in ("--read-probes", "--pack-budget", "--pack-train", "--pack-readers", "--pack-check")},
  **{f: "boltbeam.cli.region" for f in ("--hierarchy", "--program", "--products")}}


class _OwnerFlags:
  """A parser whose flags in `owner` register only where their module is present; an absent one's dest defaults to None."""

  def __init__(self, parser, owner):
    self.parser, self.owner = parser, owner

  def add_argument(self, *names, **kw):
    import importlib.util
    if (mod := next((self.owner[n] for n in names if n in self.owner), None)) and importlib.util.find_spec(mod) is None:
      self.parser.set_defaults(**{kw.get("dest") or names[0].lstrip("-").replace("-", "_"): kw.get("default")})
      return None
    return self.parser.add_argument(*names, **kw)

  def __getattr__(self, name):
    return getattr(self.parser, name)


def register(sub) -> None:
  p = sub.add_parser("trace-diff", help="compare two admitted session-ab attribution arms from the same replay")
  p.add_argument("baseline", help="baseline session_ab.json")
  p.add_argument("candidate", nargs="?", help="candidate session_ab.json")
  p.add_argument("--handoffs", action="store_true", help="rank observed idle between adjacent decode kernels by window on a single admitted trace")
  p.add_argument("--handoff-turn",action="append",type=int,default=[],help="limit handoff attribution to a recorded turn (repeatable)")
  p.add_argument("--cache-chain",nargs="+",metavar="PATTERN",help="price cold prefetch on consecutive launches: MAP SOURCE VIA [VIA ...] DEST")
  p.add_argument("--prime-sample",action="append",default=[],help="Weight a primed region-time receipt on matched destinations (repeatable)")
  p.add_argument("--pair", action="append", nargs=3, default=[], metavar=("LABEL", "BASE_REGEX", "CAND_REGEX"),
                 help="pair deliberately replaced symbols by full-name regex while retaining the raw identities. With --handoffs, match predecessor and successor respectively")
  p.add_argument("--vary", action="append", default=[], metavar="SWITCH", help="allow a stated arm switch to differ")
  p.add_argument("--dispatch-source",action="store_true",help="with --fallbacks use PORT_SOURCE MANIFEST instead of saved sessions")
  p.add_argument("--dispatch-config",type=pathlib.Path,help="verify guarded CMake configuration and locate the same cases in the proposed engine, without granting device credit")
  p.add_argument("--dispatch-session",type=pathlib.Path,help="attach single-arm startup and GGUF evidence to --dispatch-source without excluding any cases")
  p.add_argument("--dispatch-graphs",type=pathlib.Path,help="read a graph dump and check expert-to-router wiring per visit in --dispatch-source")
  p.add_argument("--cost-session",type=pathlib.Path,help="admitted session attribution for historical costs")
  p.add_argument("--reuse-attention",type=pathlib.Path,help="search saved manifests under DIR for attention gaps without emitting or installing")
  p.add_argument("--fallbacks", action="store_true", help="compare hand families, shapes and launch counts in prefill and decode")
  p.add_argument("--out", help="write every kernel, transition and ranked delta as JSON")
  p.set_defaults(fn=cmd_trace_diff)
  p = sub.add_parser("frontier-profile", help="verify guarded POST host-stage counters from a count-only session")
  p.add_argument("session", help="saved session_ab.json")
  p.add_argument("--plan", required=True, help="the pinned POST screen manifest pair and expected guarded entries")
  mode = p.add_mutually_exclusive_group()
  mode.add_argument("--timed", action="store_true", help="verify both guarded ABBA arms with stage profiling disabled")
  mode.add_argument("--exact", action="store_true", help="verify every guarded entry in a native check arm")
  p.add_argument("--out", help="verified profile JSON output")
  p.set_defaults(fn=cmd_frontier_profile)
  _register_time_budget(sub)
  _register_session_map(sub)
  _register_step_reports(sub)
  p = sub.add_parser("kernel-ledger", help="every kernel of a decode step by shape: launches, exclusive time, bytes, limit, distance, in two rankings (bytes known, "
                     "bound unknown), with search and install coverage (boltbeam.kernel_ledger.v1; docs/kernel-ledger.md); exits 1 when a check fails")
  p.add_argument("capture", nargs="+", help="an nsys sqlite export or its extract (JSON[.gz]), as PATH or PATH@DEPTH (tokens of context); two depths give slopes")
  p.add_argument("--model", required=True, help="the main model's header table ({meta, tensors: [name, dims, type id]})")
  p.add_argument("--draft", default=None, help="the draft head's header table, for the draft passes' join")
  p.add_argument("--engine", action="append", required=True, help="the engine's rows (data/kernel_registry.json): a fork, then its root; repeatable")
  p.add_argument("--vendor", default=None, help="the GPU vendor's family rows (nvidia, amd)")
  p.add_argument("--target", required=True, help="the chip (python -m boltbeam.workflow.screen targets): its measured bandwidth and its shapes facts")
  p.add_argument("--k", type=int, required=True, help="draft tokens a step: the verify runs k + 1 columns (0 without a draft)")
  p.add_argument("--kv-type", default=None, help="the KV cache's format (Q8_0, F16, ...): attention bytes and flash_space's coverage")
  p.add_argument("--selection", type=int, default=None, help="the KV cells a verify attention launch reads when the engine runs sparse attention")
  p.add_argument("--untraced-ms", type=float, action="append", help="the same turns' step untraced, ms, once per capture: discloses the trace's overhead")
  p.add_argument("--counters", action="append", help="JSON [{tokens, accepted, drafted}] of the capture's turns (the engine's counters), once per capture")
  p.add_argument("--lowering", default=None, help=LOWERING_HELP)
  p.add_argument("--session", default=None, help="the traced run's driver record (turns with span_ns, win, llama-server's timings): only the turns' "
                 "decode windows are read, so a capture that holds prefills is cut right; the counters are the turns'")
  p.add_argument("--window", action="append", help="with --session, the window each capture's turns are tagged with, once per capture")
  p.add_argument("--manifest", default=None, help="the kernel manifest the engine ran with (boltbeam.kernel_manifest.v1): its kernels joined by what they compute")
  p.add_argument("--routing", default=None, help="the model's measured routing profile: expert bytes from the experts a verify reaches under it")
  p.add_argument("--top", type=int, default=20, help="rows shown per ranking (the record holds all)")
  _record_command(p, cmd_kernel_ledger)
  p = sub.add_parser("context-audit", help="a session by context depth, host time as a role, the memory margin and ledger, each setting's output label, "
                     "and the checks that must reconcile (boltbeam.context_audit.v1); exits 1 when one fails")
  p.add_argument("record", help="the audit's input (JSON): context, turns, configuration, repeats and any of memory, ledger, host_points, host_functions (the host-function timer's records, optional captures), roles, arms (run folders), expert_cache (docs/context-audit.md)")
  p.add_argument("--engine", action="append", required=True, help="the engine's rows (data/kernel_registry.json, data/engine_knobs.json): a fork, then its root; repeatable")
  _record_command(p, cmd_context_audit)
  _register_trace_imports(sub)
  _register_collect_hw_trace(sub)
  _register_trace_reports(sub)
