from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
from typing import Any
from boltbeam.core.refused import Refused
from boltbeam.collectors import session_ab as sab

from boltbeam.cli._common import (_write, _profile, _parse_ctxs, _parse_route_flags,
  _run_manifest_defaults, _fail, _load_json, _load_evidences, _ensure_ledger_file, _add_common, _write_report)
from boltbeam.analyze import emit_analysis_bundle
from boltbeam.profile.loaders import profile_from_model
from boltbeam.search.emit import emit_search_space
from boltbeam.policy.emit import emit_seed_policy
from boltbeam.synth.fixtures import emit_fixture_manifest
from boltbeam.target.targets import get_target

from boltbeam.vocab import Verdict, Workload, SCHEMA_MODEL_PROFILE, SCHEMA_EVIDENCE_BUNDLE, SCHEMA_INGEST_ERROR
from boltbeam.artifacts.tinygrad import normalize, normalize_dir
from boltbeam.artifacts.base import NormalizedEvidence, AdapterIncomplete, UnsupportedArtifact
from boltbeam.ledger.model import CandidateDecision, LedgerEntry, status_for_verdict
from boltbeam.ledger.store import LedgerStore
from boltbeam.eval.evaluator import (evaluate, evaluate_all, candidate_in_search_space,
                                     candidates_in_search_space, primary_decision)
from boltbeam.manifest import candidate_by_id, load_candidates
from boltbeam.policy.check import check_policy
from boltbeam.report.markdown import render_report
from boltbeam.cache.store import CacheStore
from boltbeam.workflow import (load_run, autoscan_run, analyze_run, output_run, ingest_probe_run,
                               ingest_timing_run, runner_plan_run)
from boltbeam.core.refused import owner_import, owner_present   # owner tooling (exp only), refused by name where absent

# cache sweep / retention: disk retention by the owner's machine rules (data/disk_retention.json: his repos, test roots,
# live-process words): owner tooling, registered only where workflow/disk_sweep is present (else into a throwaway parser, one per call).
_SWEEP = importlib.util.find_spec("boltbeam.workflow.disk_sweep") is not None

def _register_inputs(sub) -> None:
  p = sub.add_parser("inspect", help="emit model profile JSON from GGUF/safetensors/AWQ/GPTQ/ONNX/MLX")
  p.add_argument("--gguf-layout",action="store_true",help="Include the non-tokenizer GGUF header and tensor shapes, formats and resident bytes")
  _add_common(p); p.set_defaults(fn=cmd_inspect)

  p = sub.add_parser("emit-search", help="emit candidate search space JSON")
  _add_common(p); p.set_defaults(fn=cmd_emit_search)

  p = sub.add_parser("vocab", help="derive the model's complete required codegen-primitive vocabulary + lowered/backlog coverage")
  _add_common(p); p.set_defaults(fn=cmd_vocab)

  p = sub.add_parser("vocab-capture", help="ingest an empirical vocab capture (real scheduled ISA) -> used/lowered-but-unused/backlog")
  p.add_argument("capture", help="capture JSON from tinygrad extra/qk_vocab_capture.py")
  p.add_argument("--out", default=None); p.set_defaults(fn=cmd_vocab_capture)

  p = sub.add_parser("decode-role-profile", help="profile GGUF decode weight roles without loading tinygrad")
  p.add_argument("model", help="GGUF model path")
  p.add_argument("--id", default=None, help="profile/model id override")
  p.add_argument("--out", default=None); p.set_defaults(fn=cmd_decode_role_profile)

  p = sub.add_parser("boundary-plan", help="convert tinygrad's boundary audit into an actionable BoltBeam migration plan")
  p.add_argument("audit", help="tinygrad boltbeam_boundary_audit.json")
  p.add_argument("--out", default=None, help="write plan JSON here instead of stdout")
  p.add_argument("--markdown", default=None, help="optional markdown report path")
  p.set_defaults(fn=cmd_boundary_plan)

  p = sub.add_parser("route-manifest", help="emit/validate the BoltBeam-owned tinygrad route manifest")
  p.add_argument("--out", default=None, help="write manifest JSON here instead of stdout")
  p.add_argument("--dump-default", default=None, help="optional path for default-route manifest JSON")
  p.add_argument("--dump-refuted", default=None, help="optional path for refuted-axes JSON")
  p.set_defaults(fn=cmd_route_manifest)

  p = sub.add_parser("emit-policy", help="emit seed route policy JSON")
  _add_common(p); p.set_defaults(fn=cmd_emit_policy)

  p = sub.add_parser("synth", help="emit synthetic fixture manifest")
  _add_common(p); p.set_defaults(fn=cmd_synth)



def cmd_inspect(args) -> int:
  try:
    profile, _target = _profile(args, need_target=False)
  except ValueError as exc:  # weight_ledger.WeightLedgerError or formats.UnknownFormat, when it names formats
    if not getattr(exc, "formats", None):
      raise
    # a format with no block layout: one JSON line a screen reads (formats, and the fork that reads them), the long
    # message on stderr
    from boltbeam.collectors import engine_families
    sys.stdout.write(json.dumps({"error": f"no block layout for {', '.join(exc.formats)}", "formats": list(exc.formats),
                                 "needs": engine_families.fork_for(exc.formats)}) + "\n")
    sys.stderr.write(str(exc) + "\n")
    return 1
  doc=profile.to_json()
  if getattr(args,"gguf_layout",False):
    from boltbeam.profile.gguf import header_of
    layout=header_of(profile.source)
    meta=layout.pop("kv")
    if any(".indexer.k_proj." in t[0] for t in layout["tensors"]):
      from boltbeam.workflow.tune_llama_cpp import kv_shape
      layout["llama_cpp_kv"]=kv_shape(doc,{"meta":meta,"tensors":[t[:3] for t in layout["tensors"]]})
    doc["metadata"]["gguf_layout"]=layout
  _write(doc,args.out)
  if ledger := profile.metadata.get("weights"):  # what the limit counts and what it leaves out, said every time
    from boltbeam.profile import weight_ledger
    sys.stderr.write("\n".join([weight_ledger.summary_line(ledger), *weight_ledger.detail_lines(ledger)]) + "\n")
  return 0




def cmd_emit_search(args) -> int:
  profile, target = _profile(args)
  _write(emit_search_space(profile, target), args.out)
  return 0




def cmd_vocab(args) -> int:
  from boltbeam.vocabulary.model_vocab import extract_model_vocabulary
  profile, target = _profile(args)
  _write(extract_model_vocabulary(profile, target).to_json(), args.out)
  return 0




def cmd_vocab_capture(args) -> int:
  from boltbeam.vocabulary.vocab_capture import ingest_capture
  cap = _load_json(args.capture)
  _write(ingest_capture(cap), args.out)
  return 0




def cmd_decode_role_profile(args) -> int:
  from boltbeam.profile.decode_roles import profile_from_gguf
  _write(profile_from_gguf(args.model, model_id=args.id).to_json(), args.out)
  return 0




def cmd_boundary_plan(args) -> int:
  from boltbeam.plan.boundary import build_boundary_plan, boundary_plan_markdown, load_tinygrad_boundary_audit
  plan = build_boundary_plan(load_tinygrad_boundary_audit(args.audit))
  return _write_report(args, plan, boundary_plan_markdown)




def cmd_route_manifest(args) -> int:
  from boltbeam.policy.route_manifest import dump, dump_refuted, to_manifest_dict, validate_manifest
  errors = validate_manifest()
  if errors:
    return _fail("route-manifest: validation failed:\n- " + "\n- ".join(errors))
  if args.out:
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(to_manifest_dict(), indent=2, sort_keys=True) + "\n")
  else:
    _write(to_manifest_dict(), None)
  if args.dump_refuted:
    dump_refuted(args.dump_refuted)
  if args.dump_default:
    dump(args.dump_default)
  return 0




def cmd_emit_policy(args) -> int:
  profile, target = _profile(args)
  _write(emit_seed_policy(profile, target), args.out)
  return 0




def cmd_synth(args) -> int:
  profile, _target = _profile(args, need_target=False)
  _write(emit_fixture_manifest(profile), args.out)
  return 0

def _register_pipeline(sub) -> None:
  p = sub.add_parser("load", help="stage model/weight/workload facts into a provider-neutral run directory")
  p.add_argument("model", help="model artifact path")
  p.add_argument("--run", required=True, help="run directory for staged artifacts")
  p.add_argument("--target", help="explicit target id; when omitted autoscan may replace the legacy AMD default")
  p.add_argument("--id", default=None, help="profile/model id override")
  p.add_argument("--workload", default="decode", choices=[w.value for w in Workload])
  p.add_argument("--ctxs", default=None, help="comma-separated contexts to seed the workload profile (default 128,512; "
                                              "a prefill: the sweep to the model's own cap; a session: cap for the derived depths)")
  p.add_argument("--out", default=None, help="write run manifest JSON here instead of stdout")
  p.set_defaults(fn=cmd_load)

  p = sub.add_parser("autoscan", help="record cheap machine/provider facts for a staged run")
  p.add_argument("--run", required=True, help="run directory created by `boltbeam load`")
  p.add_argument("--provider", action="append", default=[], help="provider hint, either NAME or NAME=/path (repeatable)")
  p.add_argument("--out", default=None, help="write run manifest JSON here instead of stdout")
  p.set_defaults(fn=cmd_autoscan)

  p = sub.add_parser("analyze", help="emit a Claude-ready profile/search/measurement bundle")
  p.add_argument("model", nargs="?", help="GGUF model path (legacy mode; omit when using --run)")
  p.add_argument("--run", default=None, help="provider-neutral run directory created by `boltbeam load`")
  p.add_argument("--target", default=None, help="registry target id; required unless --run supplies one")
  p.add_argument("--id", default=None, help="profile/model id override")
  p.add_argument("--out-dir", default=None, help="directory for legacy bundle artifacts")
  p.add_argument("--tinygrad-root", help="tinygrad checkout used in generated commands (default: TINYGRAD_ROOT or recognized sibling)")
  p.add_argument("--ctxs", default="128,512", help="comma-separated decode contexts for measurement commands")
  p.add_argument("--max-context", type=int, default=4608)
  p.add_argument("--route-flags", default="DECODE_Q4K_G3_ANYSHAPE=1", help="comma-separated KEY=VALUE env flags for route-on captures")
  p.add_argument("--out", default=None, help="write run manifest JSON here instead of stdout in --run mode")
  p.set_defaults(fn=cmd_analyze)

  p = sub.add_parser("output", help="package a staged run into policy/report/provider-plan artifacts")
  p.add_argument("--run", required=True, help="run directory created by `boltbeam load`")
  p.add_argument("--out", default=None, help="write run manifest JSON here instead of stdout")
  p.set_defaults(fn=cmd_output)

  p = sub.add_parser("ingest-probe", help="ingest provider-neutral primitive probe evidence into a staged run")
  p.add_argument("evidence", help="boltbeam.probe_evidence.v1 JSON from an external runner")
  p.add_argument("--run", required=True, help="run directory created by `boltbeam load`")
  p.add_argument("--out", default=None, help="write primitive profile JSON here instead of stdout")
  p.set_defaults(fn=cmd_ingest_probe)

  p = sub.add_parser("ingest-timing", help="ingest provider-neutral timing trace evidence into a staged run")
  p.add_argument("trace", help="boltbeam.timing_trace.v1 JSON from an external runner")
  p.add_argument("--run", required=True, help="run directory created by `boltbeam load`")
  p.add_argument("--out", default=None, help="write timing profile JSON here instead of stdout")
  p.set_defaults(fn=cmd_ingest_timing)

  p = sub.add_parser("runner-plan", help="prepare an audit-tracer handoff bundle for a tinygrad-side runtime executor")
  p.add_argument("--run", required=True, help="run directory created by `boltbeam load` and `boltbeam analyze`")
  p.add_argument("--provider", action="append", default=[], help="runtime executor hint, usually arkey or arkey=/path (repeatable)")
  p.add_argument("--bundle-dir", help="optional bundle directory; defaults to <run>/runner_bundle")
  p.add_argument("--out", default=None, help="write runner plan JSON here instead of stdout")
  p.set_defaults(fn=cmd_runner_plan)

  """matched-control and replay-ab: kept as names that refuse in words (RETIRED_HARNESS)."""
  for name in ("matched-control", "replay-ab"):
    p = sub.add_parser(name, help=f"{RETIRED_HARNESS.split(':')[0]} (the tinygrad fixed-depth harness)", prefix_chars="\0", add_help=False)
    p.add_argument("rest", nargs="*")   # no flag characters: every invocation, flags included, reaches the refusal
    p.set_defaults(fn=lambda args, name=name: _fail(f"{name}: {RETIRED_HARNESS}"))



def cmd_load(args) -> int:
  manifest = load_run(args.model, args.run, target_id=args.target or "amd_gfx1100", model_id=args.id,
                      workload=args.workload, contexts=_parse_ctxs(args.ctxs) if args.ctxs else None,
                      target_source="user" if args.target else "default")
  _write(manifest, args.out)
  return 0




def cmd_autoscan(args) -> int:
  manifest = autoscan_run(args.run, providers=tuple(args.provider or ()))
  _write(manifest, args.out)
  return 0




def cmd_analyze(args) -> int:
  if getattr(args, "run", None):
    manifest = analyze_run(args.run)
    _write(manifest, args.out)
    return 0
  if not args.model:
    return _fail("analyze: MODEL is required unless --run is supplied")
  if not args.out_dir:
    return _fail("analyze: --out-dir is required unless --run is supplied")
  if not args.target:
    return _fail("analyze: --target is required unless --run is supplied (no chip is assumed)")
  profile, target = _profile(args)
  manifest = emit_analysis_bundle(
    profile=profile,
    target=target,
    model_path=args.model,
    out_dir=args.out_dir,
    ctxs=_parse_ctxs(args.ctxs),
    tinygrad_root=args.tinygrad_root,
    max_context=args.max_context,
    route_flags=_parse_route_flags(args.route_flags),
  )
  sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
  return 0




def cmd_output(args) -> int:
  manifest = output_run(args.run)
  from boltbeam.workflow.output import OUTPUT_ARTIFACTS
  for name in OUTPUT_ARTIFACTS[:2]:  # the main report first, then its plain-text copy; stdout stays the manifest JSON
    print(f"{name}: {pathlib.Path(args.run) / name}", file=sys.stderr)
  _write(manifest, args.out)
  return 0




def cmd_ingest_probe(args) -> int:
  try:
    profile = ingest_probe_run(args.run, args.evidence)
  except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
    return _fail(f"ingest-probe: {exc}")
  _write(profile, args.out)
  return 0




def cmd_ingest_timing(args) -> int:
  try:
    profile = ingest_timing_run(args.run, args.trace)
  except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
    return _fail(f"ingest-timing: {exc}")
  _write(profile, args.out)
  return 0




def cmd_runner_plan(args) -> int:
  try:
    plan = runner_plan_run(args.run, providers=tuple(args.provider or ()), bundle_dir=args.bundle_dir)
  except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
    return _fail(f"runner-plan: {exc}")
  _write(plan, args.out)
  return 0

RETIRED_HARNESS = ("retired 2026-11-21: it ran the tinygrad fork's decode_runtime_overhead.py harness, which left tinygrad-arkey "
                   "with the kernel generator; time arkey with role-time, and llama.cpp with the session and replay A/Bs")




def _register_session_ab(sub) -> None:
  p = sub.add_parser("session-ab", help="paired session benchmark: server arms in alternating order on one recorded session")
  p.add_argument("--route-witness",help="append a cold indexed request for a route diagnostic, expanding the verified conversation prefix locally")
  p.add_argument("--out", default=None, help="the benchmark's folder: session_ab.json, the table, one server log per arm (required, but with --dry-run-cmd)")
  p.add_argument("--dry-run-cmd", default=None, metavar="FILE", help="a queued step's .cmd file read exactly as written (one line: cd DIR &&, gpu_run / memcap / env, "
                 "then session-ab, ncu-collect or mods apply, redirections), and only that command's own --dry-run run, never the command and never the GPU; "
                 "a file of any other shape is refused; ends with a RESULT line")
  p.add_argument("--server-argv", help="the server command every arm starts from; leading VAR=value tokens are its environment")
  p.add_argument("--arm", action="append", default=[], help="NAME=[VAR=value ...] [binary] [flags ...], the first is the base; repeat per arm")
  p.add_argument("--dispatch-boundaries",help="append source census probes to the cold --session fixture from a dispatch report")
  p.add_argument("--boundary-slice",nargs="+",type=int,metavar="CASE",help="independent attention slice by mapped source row, at the first eligible padded depth")
  p.add_argument("--boundary-upper",action="store_true",help="seed a separate warm chain ending at the upper prompt edge of each selected attention tier")
  p.add_argument("--boundary-witness",metavar="FILE",help="prepend recorded cold token turns to a boundary slice for tripwire and stream coverage")
  p.add_argument("--boundary-smoke",nargs="?",type=int,const=True,default=False,metavar="CASE",help="probe fixed attention gaps or select one conditional attention case by source index")
  p.add_argument("--checkpoint-tail",type=int,choices=(4,),help="generate the fast-checkpoint split diagnostic only, with four trailing tokens")
  prefix=p.add_mutually_exclusive_group()
  prefix.add_argument("--checkpoint-prefix",type=int,help="with --checkpoint-tail: tokens in full 4096-token batches before the middle batch (default 4096)")
  prefix.add_argument("--checkpoint-cached-prefix",type=int,help="with --checkpoint-tail: cold seed and exact warm extension for each width, with this many reused tokens (256, 512, 1024 or 2048)")
  p.add_argument("--prompt-bias-count",type=int,help="with --prompt-rows: allow EOS and request this many distinct token biases, including zero")
  p.add_argument("--prompt-rows", help="generate a cold token session only: comma-separated lengths or inclusive ranges")
  p.add_argument("--prompt-output-rows",help="with one --prompt-rows width: output-row counts including the final row "
                 "(comma-separated or inclusive ranges, one reply per request)")
  p.add_argument("--prompt-token-ids", help="with --prompt-rows: JSON token list or {tokens:[...]} for the same model")
  p.add_argument("--prompt-token-turn", type=int, help="use this exact turn i from a session-ab --save-replies JSONL")
  p.add_argument("--reply-tokens", type=int, help="tokens per --prompt-rows turn (default 8), or multi-token trace calibration with --checkpoint-tail (seed stays one)")
  p.add_argument("--session", help="the session: {\"system\", \"turns\": [{\"user\", \"assistant\", \"reply_tokens\"}]}")
  p.add_argument("--request", default=None, choices=("ignore_eos", "plain"), help="the turns' request fields (collectors/replay.REQUEST_MODES): ignore_eos "
                 "(default: exactly the reply length, thinking off) or plain (the 12-20 cross-engine requests: temperature 0, top_k 1, max_tokens the "
                 "reply length, no ignore_eos, the template's own thinking); recorded in the inputs; runs in different modes are never compared")
  p.add_argument("--cross", action="append", default=[], metavar="NAME=ENGINE=SERVER_ARGV", help="the same session, turns, history and --request on "
                 "each engine's own server (repeat, two or more; ENGINE a collectors/replay.REPLAY_ENGINES adapter, e.g. llama.cpp, ninfer): one "
                 "record per engine and block under OUT/NAME/BLOCK in the balanced order, then OUT/cross_engine.json: per engine decode tok/s, "
                 "ms and tokens a step, accepted/drafted, cold prefill and TTFT, each engine's own step count, and the text compared by kind and length")
  p.add_argument("--history-prompt", type=int, metavar="TURN", help="generate only: --session's recorded history to TURN's user message as one cold "
                 "chat request (a one-turn session, --out FILE, --reply-tokens default 1, --request default plain): the full prompt's prefill on any engine")
  p.add_argument("--repeats", type=int, default=3, help="blocks of every arm, arranged so no arm runs after itself more often than another, then evenly in time (A B | B A | A B at 3)")
  p.add_argument("--arms-file", default=None, help="arms from a file, one a line: NAME|BUILD|VAR=value ...[|flags ...] (BUILD: a build folder or program, "
                 "turned into its server and LD_LIBRARY_PATH by the engine's adapter; empty: the --server-argv binary); before any --arm")
  p.add_argument("--order", default=None, help="the run order, stated: blocks separated by '|', arm names by blanks, an arm as often as wanted, back to back too "
                 "(e.g. 'A A B B' or 'A B | B A A'); replaces --repeats. The table reports each arm's runs by what ran before them (order effect)")
  p.add_argument("--quiet-wait", type=float, default=3600.0, help="seconds the first arm's start gate waits for a quiet box (gate 5's ceiling) before refusing, per attempt (--retries more); 0: no quiet test at the start gate")
  p.add_argument("--lengths", help="reply lengths, one per turn (a JSON list or {\"lengths\": [...]}); default the session's reply_tokens")
  p.add_argument("--gaps", help="idle seconds before each turn (a JSON list or {\"gaps_s\": [...]}, e.g. mkgaps output); default back to back")
  p.add_argument("--history", default="own", help="what goes back into the history: own (the server's reply) or recorded (the session's)")
  p.add_argument("--engine", default="llama.cpp", help="the server's chat adapter (collectors/replay.REPLAY_ENGINES)")
  p.add_argument("--wrap", default="", help="a command prefix for every server, e.g. 'taskset -c 0-7'")
  p.add_argument("--power-cap", type=float, default=None, help="the power limit every arm must start and end at (W); default the first gate's")
  p.add_argument("--retries", type=int, default=2, help="reruns of an invalid arm before the run stops")
  p.add_argument("--turns", default=None, help="time only turns A-B (e.g. 40-59, a deep-turn screen; the history before A fills the cache untimed), or N: the first N")
  p.add_argument("--hook", default="", help="a shell command run once per arm after its turns, the server still up (a quality gate): SESSION_AB_URL, SESSION_AB_ARM, SESSION_AB_BLOCK, SESSION_AB_OUT")
  p.add_argument("--lossy", action="append", default=[], help="NAME=FILE: arm NAME is declared lossy (FILE: {\"identity\": \"lossy\", \"lossy\": {evidence, quality, envelope}}, "
                 "kernel_manifest_v2 $defs/lossy); without it an arm whose replies are not the base's is refused as a speed claim. Declared at the start "
                 "(an input of the run: a finished run is not declared afterwards; --resume takes the same --lossy)")
  p.add_argument("--before", default="", help="a shell command run once per arm before its start gate, no server of the run up, untimed; a nonzero exit or a hang (1 h) makes the arm invalid "
                 "(SESSION_AB_ARM, SESSION_AB_BLOCK, SESSION_AB_OUT): a cache state as a factor, e.g. 'dd if=MODEL iflag=nocache count=0' drops a file's pages")
  p.add_argument("--cold-model",action="append",default=[],help="Release cached pages of a stopped model file before each cold arm")
  p.add_argument("--cache-state", default=None, choices=("cold", "cold-release", "cold-prime", "as-left"), help="the page cache each arm starts from (default: cold for timing, as-left for --count-only and traces): "
                 "cold = the files the server's command names dropped, then this user's whole page cache (every program of the user: terminals, memcap jobs) reclaimed through memory.reclaim "
                 "of user@UID.service and exited jobs' charges in the wrap's limited parent (no root; skipped with a live job in that parent or swap on the box); "
                 "cold-release advises unused command file pages away after warmup, and before warmup on count-only runs. cold-prime also reads mapped libraries and executables. as-left = nothing done (a run that tests a cache state on purpose: with --before or SESSION_AB_PAGE_CACHE). Recorded per arm (cache_step); pairs in different modes are refused")
  p.add_argument("--expect-need", type=float, default=None, help="GiB the server cannot give back (default: the most memory.need_mib of a valid run of the arm in this record with nothing read back); "
                 "a timing arm whose wrap's parent has less room is refused before it starts")
  p.add_argument("--save-replies", action="store_true", help="also write every reply's text and token ids to OUT/replies/BLOCK-ARM-ATTEMPT.jsonl (the record itself keeps only the sha256)")
  p.add_argument("--resume", action="store_true", help="carry on with the record in --out (same inputs only)")
  p.add_argument("--analyze", action="store_true", help="print the table of the record in --out, run nothing")
  p.add_argument("--fusions-off", action="store_true", help="also run each arm's twin with the engine's stock fusions off (NAME + the row's suffix, "
                 "data/engine_adapters.json fusion_off), for session-compare --fusions-off (docs/session-ab.md 'Fusion check')")
  p.add_argument("--pin-draft", action="store_true", help="every arm drafts on one schedule (the engine's draft-pin switch, data/engine_adapters.json draft_pin: each request "
                 "drafts from a fresh state), for identity runs; an arm whose build has not the switch is refused by name")
  p.add_argument("--draft-health", action="store_true", help="the drafter's stated chances against the target's acceptance, by bin and depth band, "
                 "from each valid run's server log (data/engine_adapters.json draft_health; docs/session-ab.md 'Draft health')")
  p.add_argument("--plan-mtp", help="import a guarded MTP screen into a prospective full-session validation plan; no server")
  p.add_argument("--baseline-k", type=int, help="the intended served baseline's measured draft count")
  p.add_argument("--candidate-k", type=int, help="the screened draft count to validate")
  p.add_argument("--depth", choices=("short", "long"), help="the screened depth supporting the candidate")
  p.add_argument("--candidate-target", help="the intended chip scope of this validation")
  p.add_argument("--candidate-plan", help="verify/reassess a saved experiment; run its existing session-ab protocol only with --execute")
  p.add_argument("--execute", action="store_true", help="with --candidate-plan: run/resume its bound session-ab protocol with normal gates")
  p.add_argument("--quality-evidence", help="rejudge raw lossy-gate evidence; unrelated or unbound quality never clears promotion")
  p.add_argument("--validation-binding", help="the saved plan's producer binding; ordinary session-ab needs none")
  p.add_argument("--dry-run", action="store_true", help="CPU only, then exit: parse the arms file and --order, resolve each arm's build, check gate 3's files and "
                 "each kernel list's engine.builds against the arm build's commit (the hook's rule), and print the commands and limits as given; nothing starts")
  p.add_argument("--resident-pack",help="Count-only: hold and read back the selected expert layout from a session-map budget during replay")
  p.add_argument("--count-only", action="store_true", help="an identity check, no timing: replies, identity, gate 3 and the turns' counters; the timing gates "
                 "(GPU held, power cap, cooling, CPU) are notes, never voids; one arm is enough; no timing is kept or compared. What gpu_run --short jobs run")
  p.add_argument("--trace-windows", default=None, help="Use startup alone for initialization through warmup, or NAME:A-B[,NAME:A-B ...]: one traced run (one arm, --repeats 1) with the vendor's capture open over "
                 "each window's turns, exported to OUT/cap-NAME.sqlite; the record's turns carry span_ns and win, for session-map PATH@NAME --session OUT/session_ab.json@ARM")
  p.add_argument("--trace-diff", nargs=2, metavar=("BASE", "CANDIDATE"),
                 help="capture each named arm once on the same --trace-windows; write a paired attribution readout")
  p.add_argument("--trace-pair", action="append", nargs=3, default=[], metavar=("LABEL", "BASE_REGEX", "CAND_REGEX"),
                 help="with --trace-diff: pair renamed kernels by full-name regex")
  p.add_argument("--trace-vary", action="append", default=[], metavar="SWITCH", help="with --trace-diff: allow a named arm switch to differ")
  p.add_argument("--profile-check", action="store_true", help="diagnostic only: one armed count-only capture turn with verified CUDA activity")
  p.add_argument("--proof-warmup-tokens", type=int, help="shorten only the count-only warmup so first matches can occur inside recorded requests")
  p.add_argument("--capture-warmup", action="store_true", help="also arm server initialization and the first unmeasured request in a count-only capture, separately from recorded turns")
  p.add_argument("--capture-turns", default=None, metavar="I,J,..", help="with --count-only: the engine's tensor capture (data/engine_adapters.json kernel_list.capture: check mode, graphs off) "
                 "armed around these turns: each matched kernel-list entry's real inputs and its ext and stock outputs under OUT/captures/RUN-ARM-ATTEMPT/turn-I/, for region-time --captured")
  p.add_argument("--host-functions", default=None, metavar="RELEASE", help="every arm's server under the host-function timer (tools/host_functions: a BoltBeam exp tree): "
                 "the library built for each arm's build from data/host_functions.json's RELEASE rows, preloaded; each run writes OUT/hf/RUN-ARM-ATTEMPT.PID.tsv "
                 "and OUT/hf/RUN-ARM-ATTEMPT.audit.json, the record `boltbeam context-audit` reads. Attribution runs, never timing rows (the timer's overhead is unknown)")
  p.set_defaults(fn=cmd_session_ab)


def _register_sessions(sub) -> None:
  p = sub.add_parser("host-timer", help="the host-function timer for a build, run nothing: which functions of a release's rows (data/host_functions.json) it can time, "
                     "which not and why, and its library built (the step session-ab --host-functions takes per arm; tools/host_functions: a BoltBeam exp tree)")
  p.add_argument("program", nargs="+", help="the server program (a build's binary); repeatable")
  p.add_argument("--release", required=True, help="the rows' release key (data/host_functions.json engines.ENGINE)")
  p.add_argument("--engine", default="llama.cpp", help="the rows' engine")
  p.add_argument("--candidates", metavar="REGEX", help="list instead the build's own functions whose readable name matches REGEX: the symbol as exported, "
                 "its file, whether the timer can see it (reached through a dynamic symbol) and whether the release's rows already time it; a new row's symbols are copied from here")
  p.set_defaults(fn=cmd_host_timer)

  p = sub.add_parser("session-compare", help="session-ab runs turn by turn: replies and draft schedules (predicted_n, draft_n, draft_accepted) against the first run, "
                     "across arms, runs and machines; count-only totals per run (docs/session-ab.md)")
  p.add_argument("--first-prompt", action="store_true",help="Include server task 0 prompt eval cost for matching token counts (diagnostic only, text identity unknown)")
  p.add_argument("--job-durations",nargs=2,metavar=("ROOT","SINCE"),help="Summarize gpu_run command costs since a timestamp with timezone")
  p.add_argument("run", nargs="*", help="NAME=PATH[@ARM]: a session_ab.json (or its folder); with @ARM that arm's valid runs, without it every arm, "
                 "compared by arm name across the records")
  p.add_argument("--out", help="write the comparison here (JSON)")
  p.add_argument("--draft-map", help="predict adaptive draft caps from session-map widths. Give traced and matching untraced runs in that order")
  p.add_argument("--depth-turns",type=int,nargs="+",help="Restrict --depth-precision to these exact warm turn IDs inside the depth range.")
  p.add_argument("--depth-precision", nargs=2, type=int, metavar=("MIN","MAX"), help="paired 95%% half-width for warm prompts in this inclusive token range. Give both arms of one session as NAME=PATH@ARM")
  p.add_argument("--pool-null", action="append",default=[],metavar="SESSION",help="Pool valid pairs of matching A/A records for --size-effect, excluding invalid attempts")
  p.add_argument("--pair-steps", action="store_true",help="Pair target submits in complete host-mark logs for one --depth-precision comparison")
  p.add_argument("--size-effect", action="append", type=float, help="project balanced pairs for this absolute ms/step effect from a paired same-build null, with --depth-precision")
  p.add_argument("--cross-engine", metavar="FOLDER", help="read a session-ab --cross folder: per engine decode tok/s, ms and tokens a step, accepted/drafted, "
                 "cold prefill and TTFT, each engine's step convention, and the text by kind and length (writes nothing; --out for JSON)")
  p.add_argument("--cross-teacher", nargs=3, metavar=("REF=PATH@ARM", "OURS=PATH@ARM", "FILE"), help="write the port's forced-text file (BB_TEACHER lines) "
                 "from a NInfer run's own reply ids (its --request-log-jsonl) at our run's prompt depths: the forced-text lane")
  p.add_argument("--fusions-off", nargs=2, metavar="NAME=PATH@ARM", help="the same two arms with the engine's stock fusions off (session-ab --fusions-off "
                 "twins): the verdict whether the replies' divergence is the engine's own fusion choice (docs/session-ab.md 'Fusion check')")
  p.set_defaults(fn=cmd_session_compare)

  p = sub.add_parser("session-contention-fit", help="derive gate 5's machine figure (session_contention) from session_ab records; print it beside the stored row")
  p.add_argument("--records", action="append", default=[], help="a glob of session_ab.json records (repeatable; ~ expanded)")
  p.add_argument("--rows", help="rows already extracted (--save-rows of an earlier fit) instead of --records")
  p.add_argument("--save-rows", help="write the extracted rows here (the fit's data, kept with its run folder)")
  p.add_argument("--machine", help="the row to compare against (default: this machine)")
  p.add_argument("--engine", default="llama.cpp", help="the row's engine")
  p.add_argument("--judge", nargs="+", metavar="RECORD", help="instead: every arm of these session_ab.json records judged by the current gate 5 (arm k against arms 0..k that passed) beside what its record says")
  p.set_defaults(fn=cmd_session_contention_fit)

  p = sub.add_parser("session-live", help="a live coding-agent session on a real task, recorded, then replayed by every arm (session-ab on the recording)")
  p.add_argument("--out", required=True, help="the suite's folder: one sub-folder per task (live/, replay/, live_session.json, live_session.txt)")
  p.add_argument("--tasks", help="the task manifest (boltbeam.live_tasks.v1); private tasks stay on this machine")
  p.add_argument("--task", action="append", default=[], help="a task id; repeat for more")
  p.add_argument("--split", choices=("dev", "heldout"), help="every task of this split")
  p.add_argument("--server-argv", help="the server command every arm starts from; leading VAR=value tokens are its environment")
  p.add_argument("--arm", action="append", default=[], help="NAME=[VAR=value ...] [binary] [flags ...]; the first runs live and is the base of the replays")
  p.add_argument("--driver", default="codex", help="the agent harness (data/live_drivers.json)")
  p.add_argument("--engine", default="llama.cpp", help="the server's replay adapter (collectors/replay.REPLAY_ENGINES)")
  p.add_argument("--repeats", type=int, default=1, help="replay blocks of every arm, each in the reverse order of the one before")
  p.add_argument("--wrap", default="", help="a command prefix for every server")
  p.add_argument("--power-cap", type=float, default=None, help="the power limit every arm must start and end at (W)")
  p.add_argument("--retries", type=int, default=1, help="reruns of an invalid arm")
  p.add_argument("--root", default=None, help="where each task's repo and driver state live (fixed per task; default ~/.cache/boltbeam/live)")
  p.add_argument("--cold-model",action="append",default=[],help="Also release cached pages of this stopped model file before the live cold start; repeat per file")
  p.add_argument("--recount-seeds",nargs=2,metavar=("LIVE_JSON","CPU_BUILD"),help="Estimate whole-history starts with the live model tokenizer. Server count remains authoritative.")
  p.add_argument("--seed", action="append", default=[], help="start the agent at a depth: a row of the manifest's seeds (a saved history put before its own items; repeat for more); the folder is TASK-SEED")
  p.add_argument("--cache-state", choices=("as-left","cold-prime"), default="as-left", help="live server page cache preparation before measurement")
  p.add_argument("--no-replay", action="store_true", help="the live run only")
  p.add_argument("--agent-runner", default="contained", help="who the agent and the check run as (data/agent_runners.json; default contained: its own user, proxy port only)")
  p.add_argument("--allow-uncontained", action="store_true", help="accept an uncontained runner (the agent runs as you: your files, keys, network)")
  p.add_argument("--summary", action="store_true", help="read every task folder in --out: per task, per class, the ship gate; run nothing")
  p.add_argument("--depths", action="store_true", help="read every seeded live run below --out (--out RUN/BLOCK/ARM each): speed by depth and arm, the first arm as base; run nothing")
  p.add_argument("--bands", type=int, default=None, metavar="CONTEXT", help="read every live run below --out/--runs (any engine): per arm and depth band (CONTEXT cut in equal parts), client TTFT and decode rate, pooled and per run; run nothing")
  p.add_argument("--repeat-reference",action="append",default=[],help="With --bands, filter warm replies by session-ab loop_bound using the first valid arm of each named replay JSON.")
  p.add_argument("--band-start", type=int, action="append", default=[], help="With --bands, add a depth boundary in prompt tokens. Repeat for more.")
  p.add_argument("--runs", default="*", help="with --bands: the run folders below --out to read (a glob)")
  p.add_argument("--verify", action="store_true", help="check each task is usable (its check fails at the start, passes at the fix); no server")
  p.add_argument("--candidate", default=None, help="the arm the ship gate judges (default the second --arm)")
  p.add_argument("--drive", type=int, default=0, metavar="TURNS", help="a driven session: after each harness turn wait for TASK/live/next_prompt.txt (DONE ends it), up to TURNS follow-ups (docs/live-session.md)")
  p.add_argument("--drive-wait", type=float, default=900.0, metavar="SECONDS", help="how long a driven session waits for the next prompt before it ends")
  p.set_defaults(fn=cmd_session_live)

  p = sub.add_parser("load-probe", help="does a server command load: ready by its /health, why not by its exit, its free GPU memory")
  p.add_argument("--out", required=True, help="the probe's folder: load_probe.json (a measured row tune --measured reads) and server.log")
  p.add_argument("--server-argv", required=True, help="the server command; leading VAR=value tokens are its environment")
  p.add_argument("--session", help="a session (session-ab's format): its first turns run after ready, for the lowest free memory")
  p.add_argument("--turns", help="with --session: the span to run, A-B or N (default the first 3)")
  p.add_argument("--history", default="recorded", help="with --session: own or recorded (default recorded)")
  p.add_argument("--engine", default="llama.cpp", help="the server's chat adapter and out-of-memory row (data/engine_adapters.json)")
  p.add_argument("--stress", action="store_true", help="with --session: then new and resumed prompts across every chunk boundary until the free memory plateaus (the runtime headroom tune keeps)")
  p.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for /health before the load counts as hung")
  p.add_argument("--name", help="the probe's name in tune's fit (default the --out folder's name)")
  p.set_defaults(fn=cmd_load_probe)

  p = sub.add_parser("vram-map", help="the GPU memory map of a server at depth: driver free per turn and its lowest, the engine's buffers itemized, the unexplained remainder; --compare two maps")
  p.add_argument("--out", help="the map's folder: load_probe.json, server.log, vram_map.json and vram_map.txt (a new folder; with --compare: where the comparison is written)")
  p.add_argument("--server-argv", help="the server command; leading VAR=value tokens are its environment (the engine's log level and logging-only switches are added)")
  p.add_argument("--session", help="the session replayed count-only (session-ab's format)")
  p.add_argument("--turns", help="the span to replay, A-B or N (default every turn)")
  p.add_argument("--history", default="recorded", help="own or recorded (default recorded: every build sees the same prompts)")
  p.add_argument("--engine", default="llama.cpp", help="the engine whose row (data/engine_adapters.json vram_map) reads the log")
  p.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for /health before the load counts as hung")
  p.add_argument("--name", help="the map's name (default the --out folder's name)")
  p.add_argument("--probe", help="map a load-probe folder already run (its load_probe.json and server.log) instead of running a server")
  p.add_argument("--compare", nargs=2, metavar=("A", "B"), help="two maps (folders or vram_map.json): B - A per row, largest first")
  p.add_argument("--top", type=int, default=None, help="with --compare: print only the largest N rows (the record keeps all)")
  p.set_defaults(fn=cmd_vram_map)

  p = sub.add_parser("session-gate", help="stage 1 of the agreement gate against the running server: session-ab's --hook")
  p.add_argument("--reference", required=True, help="the arm every other arm is judged against: session-ab's first --arm")
  p.add_argument("--floor", required=True, help="the reference with llama.cpp's declared no-op change appended (session-ab's second --arm): d_floor")
  p.set_defaults(fn=cmd_session_gate)


def cmd_host_timer(args) -> int:
  try:
    if args.candidates:
      print(json.dumps(sab.host_timer_candidates(args.engine, args.release, [sab.build_of(args.engine, p) for p in args.program], args.candidates), indent=1))
      return 0
    print(json.dumps(sab.host_timer(args.engine, args.release, [sab.build_of(args.engine, p) for p in args.program], {})[0]["builds"], indent=1))
  except (OSError, ValueError, Refused) as exc:
    return _fail(f"host-timer: {exc}")
  return 0




def cmd_session_compare(args) -> int:
  """0 every run's turns identical to its reference's; 1 any differs; 2 an input refused."""
  from boltbeam.workflow import session_compare as sc
  if getattr(args, "cross_engine", None) or getattr(args, "cross_teacher", None):   # session-ab --cross folders and the forced-text lane
    try:
      got = sc.cross_engine(args.cross_engine) if args.cross_engine else sc.cross_teacher(*args.cross_teacher)
    except (OSError, ValueError, KeyError) as exc:
      return _fail(f"session-compare: {exc}")
    if args.out:
      with pathlib.Path(args.out).open("x") as f: json.dump(got, f, indent=1)
    print("\n".join(sc.cross_lines(got)) if args.cross_engine else json.dumps(got, indent=1))
    return 0 if not got.get("refused") else 2
  if getattr(args,"first_prompt",False) and (args.job_durations or args.fusions_off): return _fail("--first-prompt requires normal comparison")
  try:
    turns=getattr(args,"depth_turns",None)
    if turns and (not args.depth_precision or args.size_effect or args.pool_null): raise ValueError("--depth-turns requires --depth-precision without planning")
    if getattr(args,"pair_steps",False) and (not args.depth_precision or args.pool_null): raise ValueError("--pair-steps requires --depth-precision on one marked session")
    if getattr(args,"job_durations",None):
      import datetime
      job_durations = owner_import("boltbeam.search.realize", "job_durations")
      if args.run or args.fusions_off or args.depth_precision or args.size_effect or args.pool_null or args.draft_map: raise ValueError("--job-durations takes only ROOT SINCE and optional --out")
      root,since=args.job_durations
      data=job_durations(root,datetime.datetime.fromisoformat(since))
      if args.out:
        with pathlib.Path(args.out).open("x") as f: json.dump(data,f,indent=1)
      print(json.dumps(data["totals"] if args.out else data))
      return 0
    if not args.run: raise ValueError("need a session record")
    rec = sc.fusions(args.run, args.fusions_off) if args.fusions_off else sc.record(args.run)
    if getattr(args,"first_prompt",False):
      if not rec["same"]: raise ValueError("first prompt diagnostic requires identical measured replies and schedules")
      rec["first_prompt"]=sc.first_prompt(args.run)
      rec["first_prompt_scope"]="Diagnostic task 0, possibly warmup. Equal lengths only, text identity unknown. No TTFT or speed verdict."
      for name,data in rec["first_prompt"].items():print(name,"task 0 prompt only",data)
    pool=getattr(args,"pool_null",[])
    if pool and not args.size_effect: raise ValueError("--pool-null needs --size-effect")
    if getattr(args,"size_effect",None) and not args.depth_precision: raise ValueError("--size-effect needs --depth-precision")
    if getattr(args,"depth_precision",None):
      depth_precision = owner_import("boltbeam.search.realize", "depth_precision")
      parts=[s.partition("=")[2].rpartition("@") for s in args.run]
      if len(parts)!=2 or not all(p[1] for p in parts) or parts[0][0]!=parts[1][0] or args.fusions_off or args.draft_map or not rec["same"]:
        raise ValueError("--depth-precision requires two matching arms from one record")
      path=pathlib.Path(parts[0][0]).expanduser()
      paths=[path,*[pathlib.Path(s).expanduser() for s in pool]]
      inputs=[p/sc.FILE if p.is_dir() else p for p in paths]
      records=[json.loads(p.read_text()) for p in inputs]
      result=depth_precision(records[0],parts[0][2],parts[1][2],args.depth_precision,args.size_effect,pool=records[1:],turns=turns)
      if getattr(args,"pair_steps",False):
        paired_steps = owner_import("boltbeam.search.realize", "paired_steps")
        steps=paired_steps(records[0],inputs[0].parent,parts[0][2],parts[1][2],result["turn_ids"])
        result["paired_steps"]=steps
        if "planning" in result:
          result["planning"].pop("step_missing")
          result["planning"]["step_sd_ms"]=steps["step_sd_ms"]
        print("paired step cadence",{k:v for k,v in steps.items() if k!="per_turn"})
      if pool: result["planning"]["inputs"]=[str(p) for p in inputs]
      for row in result.get("planning",{}).get("plans",[]): print("planning only",row)
      rec["depth_precision"]=result
      print(f"planning only: {result['pairs']} pairs, 95% half-width {result['half_width_95_ms_step']:.6f} ms/step")
    if args.draft_map:
      if args.fusions_off or len(args.run)!=2 or not rec["same"]: raise ValueError("--draft-map requires matching traced and untraced runs")
      rec["draft_prediction"] = sc.draft_prediction(args.run[0], args.run[1], args.draft_map)
      for b in rec["draft_prediction"]["bands"]:
        print(f"{b['window']} depth {b['depth']}: baseline {b['baseline_tok_s']:.2f} tok/s, predicted best measured-width cap {b['best']}")
  except (OSError, ValueError, KeyError) as exc:
    return _fail(f"session-compare: {exc}")
  if args.out:
    pathlib.Path(args.out).expanduser().write_text(json.dumps(rec, indent=1) + "\n")
  print("\n".join(sc.lines(rec)))
  return 0 if rec["same"] and rec.get("fusions", {}).get("verdict", "same") == "same" else 1




def cmd_session_contention_fit(args) -> int:
  """Derive session_contention from records; print derived and stored side by side; exit 1 when they differ beyond the
  stored rounding (a pasted or stale row fails here)."""
  import glob
  from boltbeam.collectors.load_probe import machine_id
  cf = owner_import("boltbeam.workflow.contention_fit")
  from boltbeam.workflow.session_ab import contention_figure
  if args.judge:
    for row in cf.rejudge([pathlib.Path(f).expanduser() for f in args.judge]):
      print(json.dumps(row))
    return 0
  rows = json.loads(pathlib.Path(args.rows).expanduser().read_text()) if args.rows else \
         cf.rows_of(pathlib.Path(f) for g in args.records for f in glob.glob(os.path.expanduser(g), recursive=True))
  if args.save_rows:
    pathlib.Path(args.save_rows).expanduser().write_text(json.dumps(rows))
  got = cf.row_numbers(cf.derive(rows))
  fig = contention_figure(args.machine or machine_id(), args.engine)
  stored = {"effect": fig["effect"], "run_sd": fig["run_sd"], "idle_ceiling": fig["ceiling"], "range_cores": fig["range_cores"],
            "kernel_effect": fig["kernel_effect"], "kernel_quiet": fig["kernel_quiet"], "kernel_range": fig["kernel_range"]}
  print(json.dumps({"rows": len(rows), "derived": got, "stored": stored, "row": fig["id"], "measured_here": fig["measured"]}, indent=1))
  return 0 if cf.agrees(got, stored) else _fail("session-contention-fit: the derived figure differs from the stored row beyond its rounding")


def _session_trace_diff(args) -> int:
  """Run the existing one-arm attribution path for each side, with ordinary preflight and gates."""
  import contextlib
  import io
  from argparse import Namespace

  from boltbeam.policy.list_gate import result
  trace_diff = owner_import("boltbeam.workflow.trace_diff")

  try:
    if not args.trace_windows or args.order or args.resume or args.analyze or args.lossy or args.fusions_off or args.validation_binding:
      raise ValueError("--trace-diff requires --trace-windows and two explicit arms, with no alternate run order or protocol")
    if args.count_only or args.host_functions or args.capture_turns:
      raise ValueError("--trace-diff needs the ordinary Nsight attribution protocol")
    out = pathlib.Path(args.out).expanduser()
    specs = [*(sab.read_arms_file(args.arms_file, args.engine) if args.arms_file else []), *args.arm]
    names = [sab.parse_arm(spec)["name"] for spec in specs]
    if (len(set(args.trace_diff)) != 2 or any(names.count(n) != 1 or not sab.NAME.fullmatch(n) for n in args.trace_diff)):
      raise ValueError("--trace-diff needs two different named arms, each defined once")
    if not args.dry_run and out.exists():
      raise ValueError("--trace-diff needs a fresh output directory")
    sides = [Namespace(**{**vars(args), "trace_diff": None, "trace_pair": [], "trace_vary": [],
                          "order": name, "arm": [spec for spec in args.arm if sab.parse_arm(spec)["name"] == name],
                          "retries": 0, "out": str(out / name)}) for name in args.trace_diff]
    for dry in ([True] if args.dry_run else [True, False]):
      for side in sides:
        label = side.order
        print(f"session-ab trace-diff: {label} " + ("preflight" if dry else "capture"), file=sys.stderr, flush=True)
        with contextlib.redirect_stdout(io.StringIO()) as messages:
          rc = cmd_session_ab(Namespace(**{**vars(side), "dry_run": dry}))
        if rc:
          print(messages.getvalue(), file=sys.stderr, end="")
          raise ValueError(f"{label} " + ("preflight refused" if dry else "capture refused"))
        if args.dry_run:
          print(messages.getvalue().removesuffix("RESULT: OK\n"), end="")
    if not args.dry_run:
      report = trace_diff.compare(*(pathlib.Path(side.out) / sab.FILE for side in sides),
                                  pairs=args.trace_pair, vary=args.trace_vary)
      path = out / "trace_diff.json"
      _write(report, str(path))
      print(trace_diff.summary(report, path))
    print(result(None), flush=True)
    return 0
  except (KeyError, IndexError, ValueError, TypeError, OSError, Refused) as exc:
    why = f"session-ab trace-diff: {exc}"
    _fail(why)
    print(result(why), flush=True)
    return 2


def cmd_session_ab(args) -> int:
  """Run (or re-read) a paired session benchmark; write the record's analysis and print the short table."""
  if witness:=getattr(args,"route_witness",None):
    if not args.session or not args.out or args.arm or args.arms_file or args.server_argv or args.dispatch_boundaries or args.analyze or args.resume: return _fail("need only a session, witness and output")
    try:
      data,_=sab.read_session(args.session,"recorded")
      turns=sab.read_session(witness,"recorded")[0]["turns"]
      candidates=sab.tripwire_plan(turns,(1,len(turns)))["direct_witness_turns"]
      data.pop("seed",None)
      data["turns"].append(next(turns[i-1] for i in candidates if not turns[i-1].get("expected_cache")))
      with open(args.out,"x",opener=lambda path,flags: os.open(path,flags,0o600)) as f: json.dump(data,f)
      return 0
    except (StopIteration,OSError,ValueError,Refused) as exc: return _fail(f"cannot append cold indexed witness: {exc or witness}")
  bias_count=getattr(args,"prompt_bias_count",None)
  output_rows=getattr(args,"prompt_output_rows",None)
  checkpoint_tail=getattr(args,"checkpoint_tail",None)
  checkpoint_prefix=getattr(args,"checkpoint_prefix",None)
  checkpoint_cached_prefix=getattr(args,"checkpoint_cached_prefix",None)
  if (getattr(args,"dispatch_boundaries",None) or getattr(args,"boundary_smoke",False) or getattr(args,"boundary_slice",None) or getattr(args,"boundary_upper",False) or getattr(args,"boundary_witness",None) is not None
      or checkpoint_tail is not None or checkpoint_prefix is not None or checkpoint_cached_prefix is not None):
    write_boundaries = owner_import("boltbeam.collectors.dispatch_boundaries", "write_boundaries")
    if (bias_count is not None or output_rows is not None or not args.dispatch_boundaries or not args.session or not args.out or args.arm or args.arms_file or args.server_argv
        or args.dry_run_cmd or args.dry_run or args.analyze or args.execute or args.prompt_rows or args.prompt_token_ids
        or args.prompt_token_turn or (args.reply_tokens is not None and checkpoint_tail is None) or args.trace_diff or args.trace_windows or args.count_only or args.resume):
      return _fail("session-ab: boundary generation requires --dispatch-boundaries REPORT --session COLD --out FILE "
                   "[--boundary-slice CASE ... [--boundary-upper] [--boundary-witness FILE] | --boundary-smoke [CASE] | --checkpoint-tail 4 [--checkpoint-prefix TOKENS | --checkpoint-cached-prefix TOKENS]] only")
    try:
      print(json.dumps(write_boundaries(pathlib.Path(args.out),pathlib.Path(args.dispatch_boundaries),args.session,
                                        args.boundary_smoke,focus=getattr(args,"boundary_slice",None),checkpoint_tail=checkpoint_tail,checkpoint_prefix=checkpoint_prefix,
                                        checkpoint_cached_prefix=checkpoint_cached_prefix,trace_reply=args.reply_tokens,upper=getattr(args,"boundary_upper",False),witness=getattr(args,"boundary_witness",None))))
      return 0
    except (OSError, ValueError, TypeError, IndexError, KeyError) as exc:
      return _fail(f"session-ab: {exc}")
  if getattr(args, "history_prompt", None) is not None:   # a one-turn cold chat session of a workload session's whole prompt
    if not args.out or not args.session or args.server_argv or args.arm or args.arms_file or args.cross or args.prompt_rows or args.analyze or args.resume:
      return _fail("session-ab: --history-prompt TURN needs --session SOURCE and --out FILE [--reply-tokens N] [--request MODE] only")
    try:
      got = sab.write_history_session(pathlib.Path(args.out).expanduser(), args.session, args.history_prompt, args.reply_tokens or 1,
                                      args.request or "plain")
    except (OSError, ValueError, Refused) as exc:
      return _fail(f"session-ab: {exc}")
    print(json.dumps({"out": args.out, **got}))
    return 0
  if any(getattr(args,key,None) is not None for key in
         ("prompt_rows","prompt_token_ids","prompt_token_turn","reply_tokens","prompt_bias_count","prompt_output_rows")):
    if (not args.out or not args.prompt_rows or not args.prompt_token_ids or args.server_argv or args.session or args.arm
        or args.arms_file or args.dry_run or args.dry_run_cmd or args.analyze or args.plan_mtp or args.candidate_plan or args.trace_diff
        or args.count_only or args.trace_windows or args.resume or args.execute):
      return _fail("session-ab: fixture generation needs --prompt-rows, --prompt-token-ids and --out FILE "
                   "[--reply-tokens N] [--prompt-output-rows HEIGHTS | --prompt-bias-count N]")
    reply_tokens=args.reply_tokens if args.reply_tokens is not None else (1 if output_rows is not None else 8)
    try:
      sab.write_token_session(pathlib.Path(args.out).expanduser(), pathlib.Path(args.prompt_token_ids).expanduser(),
                          args.prompt_rows,reply_tokens,args.prompt_token_turn,bias_count=bias_count,prompt_output_rows=output_rows)
    except (OSError, ValueError) as exc:
      return _fail(f"session-ab: {exc}")
    print(args.out)
    return 0
  if getattr(args, "trace_diff", None):
    if not args.out or args.dry_run_cmd or args.plan_mtp or args.candidate_plan:
      return _fail("session-ab: --trace-diff requires --out and the ordinary replay arguments")
    return _session_trace_diff(args)
  if getattr(args, "trace_pair", ()) or getattr(args, "trace_vary", ()):
    return _fail("session-ab: --trace-pair and --trace-vary require --trace-diff")
  if args.dry_run_cmd and (args.out or args.arm or args.arms_file or args.server_argv or args.session or args.dry_run or args.analyze):
    return _fail("session-ab: --dry-run-cmd reads everything from the file: give it alone")
  if args.dry_run_cmd:   # a .cmd file's own dry run, nothing else (workflow/session_ab.dry_run_cmd)
    import subprocess
    from boltbeam.policy.list_gate import result
    from boltbeam.workflow.session_ab import dry_run_cmd
    try:
      why, out = dry_run_cmd(args.dry_run_cmd)
    except (OSError, ValueError, Refused, subprocess.SubprocessError) as e:
      why, out = f"session-ab --dry-run-cmd: {e}", ""
    print(out + ("\n" if out else "") + result(why), flush=True)
    return 0 if why is None else 2
  if not args.out:
    return _fail("session-ab: --out is required (the benchmark's folder)")
  if args.plan_mtp or args.candidate_plan:
    validation = owner_import("boltbeam.workflow.validation")
    from boltbeam.collectors.mtp import MtpRefused
    try:
      if args.plan_mtp:
        if args.execute or args.candidate_plan:
          raise ValueError("create a plan first, then use --candidate-plan FILE --execute")
        path, _ = validation.plan(args)
      else:
        path = pathlib.Path(args.candidate_plan).expanduser()
        manifest = validation.check(str(path))
        if args.execute:
          if validation.host_scope() != manifest.workload["host_scope"]:
            raise ValueError("execution machine/target differs from the prospective plan")
          from boltbeam.cli import main
          main(list(manifest.commands[0].argv[5:]))
      decision = validation.assess(str(path), args.quality_evidence)
      print(json.dumps({"plan": str(path), **decision}, indent=1))
      return 0 if args.plan_mtp else 2  # plan created; an incomplete validation is never a pass
    except (OSError, ValueError, KeyError, TypeError, Refused, MtpRefused) as exc:
      return _fail(f"session-ab candidate validation: {exc}")
  from boltbeam.policy.list_gate import result
  from boltbeam.workflow.session_ab import analyze, contended, engagement_runs, lines, quiet_reason
  out = pathlib.Path(args.out).expanduser()
  try:
    binding, runtime = None, None
    if args.validation_binding:
      validation = owner_import("boltbeam.workflow.validation")
      from boltbeam.collectors import mtp
      from boltbeam.cli import build_parser
      manifest = validation.check(args.validation_binding)
      if validation.host_scope() != manifest.workload["host_scope"]:
        raise ValueError("execution machine/target differs from the prospective plan")
      if vars(args) != vars(build_parser().parse_args(manifest.workload["cli"])):
        raise ValueError("execution arguments differ from the bound prospective protocol")
      binding = validation.binding(manifest)
      runtime = lambda url: mtp.engine(args.engine).validation_runtime(url, binding["allocation"]["requested"])
    if args.analyze and args.dry_run:
      return _fail("session-ab: --dry-run checks a run before it starts; --analyze reads one that ran: give one")
    if args.cross or (args.analyze and (out / sab.CROSS_RUNS).is_file()):   # one session on several engines' servers
      return _session_cross(args, out, contended, quiet_reason)
    if args.analyze:
      record = json.loads((out / sab.FILE).read_text())
    else:
      n_arms = len(args.arm or []) + (len(sab.read_arms_file(args.arms_file, args.engine)) if args.arms_file else 0)
      if not (args.server_argv and args.session and n_arms >= (1 if args.trace_windows or args.count_only or args.order or args.host_functions else 2)):
        print(result("session-ab: the run's inputs are incomplete"), flush=True)
        return _fail("session-ab: --server-argv, --session and at least two arms (--arm or --arms-file; one with --trace-windows, --count-only, --order or --host-functions) are needed")
      from boltbeam.workflow import builds, spend; hand_census = owner_present("boltbeam.workflow.hand_census")
      if args.fusions_off:
        args.arm = [*args.arm, *sab.fusion_twins([*(sab.read_arms_file(args.arms_file, args.engine) if args.arms_file else []), *args.arm], args.engine)]
      record = sab.run(out=args.out, server_argv=args.server_argv, arms=args.arm, session=args.session, repeats=args.repeats,
                       engine=args.engine, history=args.history, lengths=args.lengths, gaps=args.gaps, wrap=args.wrap,
                       power_cap_w=args.power_cap, retries=args.retries, turns=args.turns, hook=args.hook, resume=args.resume, save_replies=args.save_replies,
                       say=lambda m: print(m, file=sys.stderr, flush=True), files_read=spend.files_read, trace_windows=args.trace_windows, lossy=args.lossy,
                       contended=contended, resident_pack=getattr(args,"resident_pack",None), count_only=args.count_only, arms_file=args.arms_file, order_text=args.order, before=args.before, cache_state=args.cache_state, cold_models=getattr(args,"cold_model",()), expect_need_gib=args.expect_need,
                       quiet=quiet_reason, quiet_wait_s=args.quiet_wait, validation=binding, validation_read=runtime, host_functions=args.host_functions,
                       proof_warmup_tokens=args.proof_warmup_tokens,
                       dry_run=args.dry_run, pin=args.pin_draft, capture=args.capture_turns, capture_warmup=args.capture_warmup, profile_check=args.profile_check, verify_build=builds.verify, hand_census=hand_census and hand_census.from_session,
                       request_mode=args.request or "ignore_eos")
      if args.dry_run:   # CPU only: what would run and whether each arm's kernel lists load on its build; no record, no GPU
        from boltbeam.workflow.session_ab import dry_run
        got = dry_run(record)
        print(json.dumps(got, indent=1))
        why = "; ".join(got["problems"]) or None
        print(result(why), flush=True)
        return 0 if why is None else 2
    if record["inputs"].get("trace_windows") or record["inputs"].get("host_functions"):
      sab._write(out / sab.FILE, record)
      from boltbeam.workflow.session_ab import host_audits
      audits = [str(p) for p in host_audits(record, out)] if record["inputs"].get("host_functions") else None
      print(json.dumps({"traces": record.get("traces"), **({"host_functions": audits} if audits is not None else {}),   # a traced or timed run: attribution, never timing
                        "attribution": [bool(a.get("attribution")) for a in record["arms"]]}))
      why = record.get("stopped") or next((f"{n} block {b + 1}: no attribution run" for b, n in record["inputs"]["order"]
                                           if not any(a.get("attribution") for a in record["arms"] if (a["block"], a["name"]) == (b, n))), None)
      print(result(why), flush=True)
      return 0 if why is None else 2
    record["analysis"] = {**analyze(record), "engagement": engagement_runs(record, out)}
    if args.draft_health:
      from boltbeam.workflow.session_ab import draft_health_runs
      record["analysis"]["draft_health"] = draft_health_runs(record, out)
  except (OSError, ValueError, RuntimeError, Refused) as exc:
    code = _fail(f"session-ab: {exc}")
    print(result(f"session-ab: {exc}"), flush=True)
    return code
  sab._write(out / sab.FILE, record)
  why = record.get("stopped") or "; ".join(f"{c['arm']}: {' '.join(c['refused'])}" for c in record["analysis"]["comparisons"] if c["refused"]) or None
  from boltbeam.workflow.session_ab import draft_health_lines
  text = "\n".join(lines(record, record["analysis"]) + draft_health_lines(record["analysis"].get("draft_health") or {})) + "\n" + result(why) + "\n"   # the line a watcher matches: no verdict is a failure
  (out / "session_ab.txt").write_text(text)
  sys.stdout.write(text)
  return 0 if why is None else 2




def _session_cross(args, out:pathlib.Path, contended, quiet) -> int:
  """session-ab --cross (collectors/session_ab.cross_run), then the per-engine comparison (workflow/session_compare.cross_engine)."""
  from boltbeam.policy.list_gate import result
  from boltbeam.workflow import builds, session_compare as sc, spend; hand_census = owner_present("boltbeam.workflow.hand_census")
  if not args.analyze:
    if args.arm or args.server_argv or args.order or args.lossy or args.fusions_off or args.pin_draft or args.capture_turns or args.host_functions or args.dry_run or not args.session:
      return _fail("session-ab --cross: give --session and the shared replay inputs; each engine's server is its --cross spec (no --arm, --server-argv, --order; --arms-file: a spec named as one of its arms runs that arm)")
    common = dict(session=args.session, history=args.history, lengths=args.lengths, gaps=args.gaps, wrap=args.wrap, power_cap_w=args.power_cap, retries=args.retries,
                  turns=args.turns, hook=args.hook, save_replies=args.save_replies, say=lambda m: print(m, file=sys.stderr, flush=True), files_read=spend.files_read,
                  trace_windows=args.trace_windows, contended=contended, count_only=args.count_only, before=args.before, cache_state=args.cache_state,
                  cold_models=getattr(args, "cold_model", ()), expect_need_gib=args.expect_need, quiet=quiet, quiet_wait_s=args.quiet_wait,
                  verify_build=builds.verify, hand_census=hand_census and hand_census.from_session, request_mode=args.request or "ignore_eos")
    sab.cross_run(out=str(out), specs=args.cross, repeats=args.repeats, run_fn=lambda **kw: sab.run(**common, **kw), say=common["say"], arms_file=args.arms_file)
  got = sc.cross_engine(out)
  sab._write(out / "cross_engine.json", got)
  text = "\n".join(sc.cross_lines(got)) + "\n"
  (out / "cross_engine.txt").write_text(text)
  sys.stdout.write(text)
  print(result(got.get("refused")), flush=True)
  return 0 if not got.get("refused") else 2


def cmd_session_live(args) -> int:
  """Each task live then replayed; or (--summary) the suite's table and gate."""
  ls = owner_import("boltbeam.collectors.live_session")
  an = owner_import("boltbeam.workflow.live_session")
  from boltbeam.workflow.builds import verify as verify_build
  out = pathlib.Path(args.out).expanduser()
  def put(at:pathlib.Path, doc:dict, lines:list[str]) -> int:
    at.with_suffix(".json").write_text(json.dumps(doc, indent=1))
    at.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0
  try:
    if args.recount_seeds:
      doc=ls.recount_seeds(*args.recount_seeds)
      with out.open("x") as f: json.dump(doc,f)
      for s in doc["seeds"]: print(s["id"],"estimated start",s["start"],"tolerance",s["tolerance"])
      return 0
    if args.repeat_reference and not args.bands: return _fail("--repeat-reference requires --bands")
    if args.bands: return put(out / "live_bands", (d := an.bands(out, args.bands, args.runs, args.band_start, args.repeat_reference)), an.band_lines(d))
    if args.depths: return put(out / "live_depths", (d := an.depths(out)), an.depth_lines(d))
    if args.summary:
      results = [an.read(d) for d in sorted(out.iterdir()) if (d / "live" / "session_ab.json").exists()]
      s = an.summary(results, args.candidate)
      return put(out / "live_summary", s, an.summary_lines(s))
    if not (args.tasks and (args.server_argv and args.arm or args.verify) and (args.task or args.split)):
      return _fail("session-live: --tasks, --server-argv, at least one --arm and --task or --split are needed")
    rows, _ = ls.read_tasks(args.tasks)
    ids = list(args.task) + [k for k, t in rows.items() if args.split and t["split"] == args.split and k not in args.task]
    if args.verify:
      ar = owner_import("boltbeam.collectors.agent_runner")
      runner = ar.runner(args.agent_runner, allow_uncontained=args.allow_uncontained)
      runner.preflight()
      root = pathlib.Path(args.root or runner.root or pathlib.Path.home() / ".cache" / "boltbeam" / "live").expanduser()
      runner.only(root, "")
      got = [ls.verify(rows[k], root / k, runner) for k in ids]
      out.mkdir(parents=True, exist_ok=True)
      (out / "verify.json").write_text(json.dumps(got, indent=1))
      for v in got:
        print(f"{v['task']}: {'usable' if v['usable'] else 'NOT usable'} (start: check {'passed' if v['start']['passed'] else 'failed'}, "
              f"fix: check {'passed' if v['fix']['passed'] else 'failed'}, {v['fix']['s']} s)")
      return 0 if all(v["usable"] for v in got) else 2
    failed = []
    for task, seed in ((t, s) for t in ids for s in args.seed or [None]):
      folder = out / (f"{task}-{seed}" if seed else task)
      try:
        got = ls.run(out=str(folder), cache_state=args.cache_state, cold_models=args.cold_model, seed=seed, tasks=args.tasks, task=task, server_argv=args.server_argv, arms=args.arm, driver=args.driver,
                     engine=args.engine, repeats=args.repeats, wrap=args.wrap, power_cap_w=args.power_cap, retries=args.retries,
                     root=args.root, say=lambda m: print(m, file=sys.stderr, flush=True), replay=not args.no_replay,
                     agent_runner=args.agent_runner, allow_uncontained=args.allow_uncontained, follow=args.drive, wait_s=args.drive_wait, verify_build=verify_build)
      except (OSError, ValueError, RuntimeError) as exc:  # one task's failure is that task's; the suite goes on
        failed.append(task)
        print(f"session-live {folder.name}: {exc}", file=sys.stderr)
        continue
      res = an.analyze(got["live"], got["replay"], folder)
      put(folder / "live_session", res, an.lines(res))
  except (OSError, ValueError, RuntimeError) as exc:
    return _fail(f"session-live: {exc}")
  return 2 if failed else 0




def cmd_load_probe(args) -> int:
  """0 loaded (and its session span ran), 2 it did not, 1 refused."""
  from boltbeam.collectors import load_probe
  if args.stress and not args.session:
    return _fail("load-probe: --stress runs after a session: pass --session")
  try:
    rec = load_probe.run(out=args.out, server_argv=args.server_argv, engine=args.engine, session=args.session, turns=args.turns,
                         history=args.history, timeout_s=args.timeout, name=args.name, stress_on=args.stress, say=lambda m: print(m, file=sys.stderr, flush=True))
  except (OSError, ValueError, RuntimeError, sab.Refused) as exc:
    return _fail(f"load-probe: {exc}")
  print(load_probe.summary(rec))
  return 0 if rec["loaded"] and rec["session"] is not False else 2




def cmd_vram_map(args) -> int:
  """0 mapped (or compared); 2 the server did not load or finish, or the inputs were refused."""
  from boltbeam.workflow import vram_map as vm
  def read(p:str) -> dict:
    q = pathlib.Path(p).expanduser()
    return json.loads((q / vm.FILE if q.is_dir() else q).read_text())
  try:
    if args.compare:
      c = vm.compare(read(args.compare[0]), read(args.compare[1]))
      text = vm.compare_lines(c, args.top)
      if args.out:
        out = pathlib.Path(args.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        (out / "vram_compare.json").write_text(json.dumps(c, indent=1) + "\n")
        (out / "vram_compare.txt").write_text("\n".join(vm.compare_lines(c)) + "\n")
      print("\n".join(text))
      return 0
    if args.probe:
      m = vm.from_probe(args.probe, args.engine)
      vm.write(pathlib.Path(args.out or args.probe).expanduser(), m, vm.lines(m))
    else:
      if not (args.out and args.server_argv and args.session):
        return _fail("vram-map: --out, --server-argv and --session are needed (or --probe DIR, or --compare A B)")
      m = vm.run(out=args.out, server_argv=args.server_argv, session=args.session, turns=args.turns, history=args.history,
                 engine=args.engine, timeout_s=args.timeout, name=args.name, say=lambda s: print(s, file=sys.stderr, flush=True))
  except vm.NotMapped as exc:
    print(f"vram-map: {exc}", file=sys.stderr)
    return 2
  except (OSError, ValueError, RuntimeError, Refused, sab.Refused) as exc:
    return _fail(f"vram-map: {exc}")
  print("\n".join(vm.lines(m)))
  return 0




def cmd_session_gate(args) -> int:
  """Run inside session-ab's --hook (SESSION_AB_* in the environment): 0 reference or pass, 3 needs_eval."""
  from boltbeam.collectors import session_gate
  try:
    got = session_gate.from_env(args.reference, args.floor)
  except (OSError, ValueError, RuntimeError, Refused) as exc:
    return _fail(f"session-gate: {exc}")
  return 3 if got.get("gate", {}).get("verdict") == "needs_eval" else 0


# ---- machine-contract helpers (all commands exit nonzero on malformed contracts) -------------------------

def _register_records(sub) -> None:
  # ---- BB8 audit-loop commands ---------------------------------------------------------------------------
  p = sub.add_parser("ingest", help="normalize a tinygrad artifact (or directory) into evidence JSON")
  p.add_argument("path", help="artifact file or directory")
  p.add_argument("--kind", default="auto", help="artifact kind (only 'auto' supported in v1)")
  p.add_argument("--model-id", help="override/fill model_id for artifacts that do not carry one (e.g. reduce-source traces)")
  p.add_argument("--target-id", help="override/fill target_id for non-gfx1100 artifacts (avoids silently defaulting to amd_gfx1100)")
  p.add_argument("--out", default=None, help="write evidence JSON here instead of stdout")
  p.set_defaults(fn=cmd_ingest)

  p = sub.add_parser("evaluate", help="classify normalized evidence into a candidate decision")
  p.add_argument("--profile", required=True, help="model_profile.json")
  p.add_argument("--search", required=True, help="search_space.json")
  p.add_argument("--evidence", required=True, help="evidence.json (single or bundle)")
  p.add_argument("--candidate", default=None, help="evaluate only this candidate id (optional)")
  p.add_argument("--out", default=None, help="write decision JSON here instead of stdout")
  p.set_defaults(fn=cmd_evaluate)

  p = sub.add_parser("reopen-check", help="audit ONE candidate (incl. refuted) against fresh evidence, bypassing "
                     "search-space authorization; a would-be promote is downgraded to candidate (audit, not authorization)")
  p.add_argument("--candidate", required=True, help="candidate id to audit (may be refuted)")
  p.add_argument("--evidence", required=True, help="evidence.json (single or bundle)")
  p.add_argument("--profile", default=None, help="optional model_profile.json to enforce model_id agreement")
  p.add_argument("--out", default=None, help="write decision JSON here instead of stdout")
  p.set_defaults(fn=cmd_reopen_check)

  lg = sub.add_parser("ledger", help="durable route ledger operations")
  lgsub = lg.add_subparsers(dest="ledger_cmd", required=True)

  p = lgsub.add_parser("add", help="append a candidate decision to the ledger")
  p.add_argument("decision", help="decision.json")
  p.add_argument("--ledger", required=True, help="route_ledger.jsonl")
  p.add_argument("--do-not-retry", action="store_true", help="mark the entry as do_not_retry")
  p.add_argument("--out", default=None, help="write the stored entry JSON here instead of stdout")
  p.set_defaults(fn=cmd_ledger_add)

  p = lgsub.add_parser("report", help="render a deterministic markdown report from the ledger")
  p.add_argument("ledger", help="route_ledger.jsonl")
  p.add_argument("--out", default=None, help="write summary markdown here instead of stdout")
  p.set_defaults(fn=cmd_ledger_report)

  p = lgsub.add_parser("import", help="import a JSONL of LedgerEntry rows into the ledger")
  p.add_argument("source", help="seed JSONL of LedgerEntry rows")
  p.add_argument("--ledger", required=True, help="route_ledger.jsonl")
  p.set_defaults(fn=cmd_ledger_import)

  cache = sub.add_parser("cache", help="artifact cache operations")
  cachesub = cache.add_subparsers(dest="cache_cmd", required=True)
  p = cachesub.add_parser("status", help="report cache entries, producers, model ids, and missing/stale paths")
  p.add_argument("--cache", default="cache.json", help="cache index JSON")
  p.add_argument("--out", default=None, help="write status JSON here instead of stdout")
  p.set_defaults(fn=cmd_cache_status)
  p = (cachesub if _SWEEP else argparse.ArgumentParser(add_help=False).add_subparsers()).add_parser("sweep", help="disk retention (data/disk_retention.json): free space back to the target in "
                          "eviction order, lossless then regenerable then lossy (--allow); class 5 never; one ledger row per path")
  m = p.add_mutually_exclusive_group()
  m.add_argument("--dry-run", dest="apply", action="store_false", help="list what would go, change nothing (default)")
  m.add_argument("--apply", dest="apply", action="store_true", help="act and append the ledger")
  p.add_argument("--allow", action="append", default=[], metavar="RULE", help="a lossy rule to run (captures-scratch, captures-working), or uncommitted")
  p.add_argument("--move-to", help="move instead of delete (frees space only on another filesystem)")
  p.add_argument("--archive-uncommitted", metavar="DIR", help="with --allow uncommitted: archive each tree's uncommitted work "
                 "(diff, stashes, untracked) to DIR, then judge the tree as clean (default: the rules file's uncommitted_archive)")
  p.add_argument("--only", action="append", default=[], metavar="RULE", help="run only these rules (e.g. git-branches)")
  p.add_argument("--exclude", action="append", default=[], metavar="PATH", help="leave this path (or glob) alone, as a never path")
  p.add_argument("--path", action="append", default=[], metavar="PATH", help="act only on candidates in this path (or glob)")
  p.add_argument("--all", dest="everything", action="store_true", help="do not stop at the target: every path the rules let go")
  p.add_argument("--rules", help="rules JSON (default boltbeam/data/disk_retention.json)")
  p.add_argument("--ledger", help="ledger TSV (default: the rules' ledger)")
  p.add_argument("--top", type=int, default=5, help="paths listed per rule and reason")
  p.add_argument("--json", action="store_true")
  p.set_defaults(fn=cmd_cache_sweep, apply=False)
  p = (cachesub if _SWEEP else argparse.ArgumentParser(add_help=False).add_subparsers()).add_parser("retention", help="a run folder's retention record (class evidence|working|scratch); written with "
                          "the default class when missing")
  p.add_argument("run", help="run folder")
  p.add_argument("--set-class", help="evidence (at sign-off), working or scratch")
  p.set_defaults(fn=cmd_cache_retention)



def cmd_ingest(args) -> int:
  p = pathlib.Path(args.path)
  if not p.exists():
    return _fail(f"ingest: no such path {args.path!r}")
  if args.kind and args.kind != "auto":
    return _fail(f"ingest: only --kind auto is supported in v1, got {args.kind!r}")
  model_id = getattr(args, "model_id", None)
  target_id = getattr(args, "target_id", None)
  if p.is_dir():
    evs = normalize_dir(str(p), model_id=model_id, target_id=target_id)
    bundle = {"schema": SCHEMA_EVIDENCE_BUNDLE, "count": len(evs), "evidence": [e.to_json() for e in evs],
              "skipped": [{"path": sp, "reason": r} for sp, r in getattr(normalize_dir, "last_skipped", [])]}
    _write(bundle, args.out)
    return 0
  try:
    ev = normalize(str(p), model_id=model_id, target_id=target_id)
  except AdapterIncomplete as e:
    _write({"schema": SCHEMA_INGEST_ERROR, "verdict": Verdict.ADAPTER_INCOMPLETE.value,
            "reason": e.reason, "path": args.path}, args.out)
    return 3
  except UnsupportedArtifact as e:
    # an unrecognized artifact is still "cannot be safely read yet" -> the adapter-incomplete verdict.
    _write({"schema": SCHEMA_INGEST_ERROR, "verdict": Verdict.ADAPTER_INCOMPLETE.value,
            "reason": e.reason, "path": args.path}, args.out)
    return 4
  _write(ev.to_json(), args.out)
  return 0


# ---- BB8: evaluate ---------------------------------------------------------------------------------------




def cmd_evaluate(args) -> int:
  prof = _load_json(args.profile)
  if not (isinstance(prof, dict) and prof.get("schema") == SCHEMA_MODEL_PROFILE):
    return _fail(f"evaluate: {args.profile!r} is not a {SCHEMA_MODEL_PROFILE} profile")
  space = _load_json(args.search)
  if not isinstance(space, dict):
    return _fail(f"evaluate: {args.search!r} is not a JSON object search space")
  evidences = _load_evidences(args.evidence)
  if not evidences:
    return _fail(f"evaluate: {args.evidence!r} carried no normalized evidence")
  model_id, target_id, workload = evidences[0].model_id, evidences[0].target_id, evidences[0].workload

  # profile/search/evidence must agree on model + target — a stale/wrong search file must be able to BLOCK a
  # promotion, not be silently ignored (the profile/search/evidence contract).
  pm, sm, st = prof.get("model_id"), space.get("model_id"), (space.get("target") or {}).get("target_id")
  for a, b, what in ((pm, sm, "profile/search model_id"), (model_id, sm, "evidence/search model_id"),
                     (pm, model_id, "profile/evidence model_id"), (target_id, st, "evidence/search target_id")):
    if a and b and a != b:
      return _fail(f"evaluate: {what} mismatch ({a!r} != {b!r}); refusing to evaluate an inconsistent contract")

  if args.candidate:
    cand = candidate_by_id(args.candidate)
    if cand is None:
      return _fail(f"evaluate: unknown candidate id {args.candidate!r}")
    if not candidate_in_search_space(cand, space):
      decision = CandidateDecision(candidate_id=cand.candidate_id, model_id=model_id, target_id=target_id,
                                   workload=cand.workload, verdict=Verdict.INCONCLUSIVE.value,
                                   reason=f"candidate {cand.candidate_id!r} is not authorized by the supplied search space",
                                   next_action="add its role/quant to the search space or evaluate a candidate it lists")
      _write(decision.to_json(), args.out)
      return 0
    decision = evaluate(cand, evidences, model_id=model_id, target_id=target_id, workload=cand.workload)
  else:
    allowed = candidates_in_search_space(load_candidates(), space)
    decisions = evaluate_all(evidences, model_id, target_id, workload, candidates=allowed)
    if not decisions:
      decision = CandidateDecision(candidate_id="none", model_id=model_id, target_id=target_id,
                                   workload=workload, verdict=Verdict.INCONCLUSIVE.value,
                                   reason="no candidate in the manifest matched this evidence",
                                   next_action="add a matching candidate or capture more evidence kinds")
    else:
      decision = primary_decision(decisions)
  _write(decision.to_json(), args.out)
  return 0


# ---- reopen-check: audit a specific (possibly refuted) candidate against fresh evidence ------------------




def cmd_reopen_check(args) -> int:
  """Audit ONE candidate -- INCLUDING a refuted one -- against fresh evidence, bypassing the search-space
  authorization gate that `evaluate` enforces. This answers the reopen question directly: 'given this new
  evidence, does this candidate clear the bar to reopen, or does the evidence confirm the refute?'

  `evaluate` intentionally returns INCONCLUSIVE ('not authorized by the search space') for a refuted candidate,
  because a refuted candidate is excluded from the emitted search space. That is correct for a promotion pass,
  but it makes the refuted candidate un-auditable against new measurements (the evidence gets mis-attributed to
  the nearest authorized candidate). reopen-check evaluates the named candidate itself so the guardrails/tier
  logic and its refuted_axis_tags apply to the right candidate.

  The promotion contract is preserved: a would-be PROMOTE is downgraded to CANDIDATE (reopen-eligible), because
  a reopen-check is an audit, not an authorization -- promotion still requires the authorized `evaluate` path."""
  cand = candidate_by_id(args.candidate)
  if cand is None:
    return _fail(f"reopen-check: unknown candidate id {args.candidate!r}")
  evidences = _load_evidences(args.evidence)
  if not evidences:
    return _fail(f"reopen-check: {args.evidence!r} carried no normalized evidence")
  model_id, target_id, workload = evidences[0].model_id, evidences[0].target_id, cand.workload
  # optional profile: enforce the model_id agreement contract so stale evidence cannot audit the wrong model
  if args.profile:
    prof = _load_json(args.profile)
    if not (isinstance(prof, dict) and prof.get("schema") == SCHEMA_MODEL_PROFILE):
      return _fail(f"reopen-check: {args.profile!r} is not a {SCHEMA_MODEL_PROFILE} profile")
    pm = prof.get("model_id")
    if pm and model_id and pm != model_id:
      return _fail(f"reopen-check: profile/evidence model_id mismatch ({pm!r} != {model_id!r})")
  dec = evaluate(cand, evidences, model_id=model_id, target_id=target_id, workload=workload)
  d = dec.to_json()
  d["reopen_check"] = True
  d["authorization"] = "unauthorized_audit"
  if dec.verdict == Verdict.PROMOTE.value:
    d["reopen_check_original_verdict"] = Verdict.PROMOTE.value
    d["verdict"] = Verdict.CANDIDATE.value
    d["next_action"] = ("evidence clears the promotion bar; add this candidate to the search space and run "
                        "`evaluate` to authorize promotion (reopen-check is an unauthorized audit)")
  _write(d, args.out)
  return 0


# ---- BB8: ledger add / report / import -------------------------------------------------------------------




def cmd_ledger_add(args) -> int:
  try:
    dec = CandidateDecision.from_json(_load_json(args.decision))
  except (ValueError, KeyError, json.JSONDecodeError) as e:
    return _fail(f"ledger add: {args.decision!r} is not a valid candidate decision: {e}")
  status = status_for_verdict(dec.verdict)
  if status is None:
    _ensure_ledger_file(args.ledger)
    sys.stderr.write(f"ledger add: decision {dec.candidate_id!r} verdict {dec.verdict!r} is not a durable "
                     f"ledger status; nothing appended.\n")
    return 0
  reopen = dec.next_action or dec.reason or "reopen when new evidence supersedes this decision"
  entry = LedgerStore(args.ledger).add(dec, reopen_condition=reopen, do_not_retry=args.do_not_retry)
  _write(entry.to_json(), args.out)
  return 0


def cmd_ledger_report(args) -> int:
  store = LedgerStore(args.ledger)
  try:
    entries = list(store.latest_entries().values())
  except (ValueError, KeyError, json.JSONDecodeError) as e:
    return _fail(f"ledger report: {args.ledger!r} contains a malformed ledger entry: {e}")
  text = render_report(entries)
  if args.out:
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(text)
  else:
    sys.stdout.write(text)
  return 0


def cmd_ledger_import(args) -> int:
  src = pathlib.Path(args.source)
  if not src.exists():
    return _fail(f"ledger import: no such file {args.source!r}")
  store = LedgerStore(args.ledger)
  n = 0
  for i, line in enumerate(src.read_text().splitlines(), 1):
    line = line.strip()
    if not line:
      continue
    try:
      entry = LedgerEntry.from_json(json.loads(line))
    except (ValueError, json.JSONDecodeError) as e:
      return _fail(f"ledger import: line {i} is not a valid LedgerEntry: {e}")
    store.add(entry)
    n += 1
  sys.stderr.write(f"ledger import: imported {n} entries into {args.ledger}\n")
  return 0


# ---- BB8: cache status -----------------------------------------------------------------------------------




def cmd_cache_status(args) -> int:
  cache = CacheStore(args.cache)
  if pathlib.Path(args.cache).exists():
    try:
      cache.load()
    except (ValueError, KeyError, json.JSONDecodeError) as e:
      return _fail(f"cache status: {args.cache!r} is not a valid artifact cache: {e}")
  _write(cache.status(), args.out)
  return 0


def cmd_cache_sweep(args) -> int:
  from boltbeam.core.refused import Refused
  disk_sweep = owner_import("boltbeam.workflow.disk_sweep")
  try:
    res = disk_sweep.Sweep(disk_sweep.load_rules(args.rules), allow=args.allow, move_to=args.move_to,
                           archive=args.archive_uncommitted, only=args.only, exclude=args.exclude, paths=args.path).run(
      apply=args.apply, ledger=args.ledger, everything=args.everything)
  except Refused as e:
    return _fail(f"cache sweep: {e}")
  print(json.dumps(disk_sweep.as_json(res), indent=1, default=str) if args.json else disk_sweep.text(res, args.top))
  return 1 if args.apply and any(f["short"] for f in res["filesystems"]) else 0


def cmd_cache_retention(args) -> int:
  from boltbeam.core.refused import Refused
  disk_sweep = owner_import("boltbeam.workflow.disk_sweep")
  try:
    print(json.dumps(disk_sweep.retention(args.run, set_class=args.set_class), indent=1))
  except Refused as e:
    return _fail(f"cache retention: {e}")
  return 0


# ---- BB8: check-policy -----------------------------------------------------------------------------------

def _register_memory(sub) -> None:
  p = sub.add_parser("check-policy", help="check the route ledger for policy violations")
  p.add_argument("--ledger", required=True, help="route_ledger.jsonl")
  p.set_defaults(fn=cmd_check_policy)

  p = sub.add_parser("mem-sweep-request", help="emit a working-set sweep request for locating cache tiers")
  p.add_argument("--target", required=True, help="target id")
  p.add_argument("--out", default=None); p.set_defaults(fn=cmd_mem_sweep_request)

  p = sub.add_parser("ingest-mem-sweep", help="classify a working-set sweep sample file into a memory hierarchy profile")
  p.add_argument("samples", help="boltbeam.ws_sweep_samples JSON from the runner")
  p.add_argument("--snapshot", required=True, help="system snapshot id")
  p.add_argument("--out", default=None); p.set_defaults(fn=cmd_ingest_mem_sweep)

  p = sub.add_parser("lds-l2", help="decide LDS vs L2 residency for an operand tile against a memory hierarchy profile")
  p.add_argument("--profile", required=True, help="memory_hierarchy_profile JSON")
  p.add_argument("--tile-bytes", type=float, required=True)
  p.add_argument("--traffic-bytes", type=float, required=True)
  p.add_argument("--reuse", type=float, required=True)
  p.add_argument("--role", default=None)
  p.add_argument("--out", default=None); p.set_defaults(fn=cmd_lds_l2)



def cmd_check_policy(args) -> int:
  store = LedgerStore(args.ledger)
  try:
    violations = check_policy(store, selected_candidate_ids=None)
  except (ValueError, KeyError, json.JSONDecodeError) as e:
    return _fail(f"check-policy: {args.ledger!r} contains a malformed ledger entry: {e}")
  if violations:
    sys.stderr.write(f"check-policy: {len(violations)} violation(s):\n")
    for v in violations:
      sys.stderr.write(f"  [{v.rule}] {v.candidate_id}: {v.detail}\n")
    return 1
  sys.stdout.write("check-policy: ok (no violations)\n")
  return 0




def cmd_mem_sweep_request(args) -> int:
  from boltbeam.memory.mem_sweep import build_ws_sweep_request
  _write(build_ws_sweep_request(args.target), args.out)
  return 0




def cmd_ingest_mem_sweep(args) -> int:
  from boltbeam.memory.mem_hierarchy import classify_ws_sweep
  _write(classify_ws_sweep(_load_json(args.samples), system_snapshot_id=args.snapshot), args.out)
  return 0




def cmd_lds_l2(args) -> int:
  from boltbeam.memory.lds_l2 import lds_l2_for_operand
  _write(lds_l2_for_operand(_load_json(args.profile), tile_bytes=args.tile_bytes,
    traffic_bytes=args.traffic_bytes, reuse=args.reuse, role=args.role or ""), args.out)
  return 0


def register(sub) -> None:
  _register_inputs(sub)
  _register_pipeline(sub)
  _register_session_ab(sub)
  _register_sessions(sub)
  _register_records(sub)
  _register_memory(sub)
