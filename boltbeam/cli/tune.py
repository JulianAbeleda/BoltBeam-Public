"""`boltbeam tune MODEL --engine E`: this machine's values for an engine's knobs (workflow/tune.py, data/engine_knobs.json),
each with its source and reason. Facts only by default (instant, no model started); --measure runs the table's short
real-text prefill sweeps. The engines are the table's; each is read and run by its adapter."""
from __future__ import annotations

import json
import pathlib


def cmd_tune(args) -> int:
  from boltbeam.core.refused import Refused
  from boltbeam.workflow import tune
  try:
    budget = tune.time_budget(args.time_budget, args.prompt) if args.time_budget else None
    reply = tune.reply_budget(args.replies) if args.replies else None
    kept = {"machine_facts": machine_facts(args.facts_root)} if args.facts_root else {}
    if args.gpu_free_mib:  # a recorded reading of the GPU's free memory with nothing running (the GPU may be busy now)
      kept["gpu_free"] = args.gpu_free_mib * 2**20
    most = args.context == "max"
    if (most and not args.measured) or not (most or args.context is None or args.context.isdigit()):
      raise Refused(f"--context takes a token count, or max with --measured; got {args.context}")
    context = None if most or args.context is None else int(args.context)
    from boltbeam.collectors import engine_builds
    with engine_builds.for_command(args.engine, args.build):
      res = tune.tune(args.model, args.engine, args.build, prompt=args.prompt, context=context, measure=args.measure,
                      spend=args.measured, spend_max=most,
                      knobs_only=args.knob, port=args.port, out=pathlib.Path(args.out).expanduser() if args.out else None,
                      extra=args.flags.split() if args.flags else None, experts_in_ram=args.experts_in_ram,
                      workload=args.workload, reply=reply, draft=args.draft, measured_free=measured_free(args.measured_free_mib), arms_base=args.arms_base,
                      **kept, **({"time_budget": budget} if budget else {}))
    if args.arms_base and not res.get("search"):
      raise Refused("--arms-base: this build has no search axis (a knob row whose sweep is a session)")
    if args.arms_out:  # the planned arms as a session-ab arms file (missing base, axes or timing figure: refused by name)
      pathlib.Path(args.arms_out).expanduser().write_text(tune.arms_file(res.get("search")))
  except Refused as exc:
    print(f"tune: {exc}")
    return 2
  print(json.dumps(res, indent=1, default=str) if args.json else tune.text(res))
  return 0


def measured_free(given:list[str] | None) -> dict | None:
  """--measured-free-mib values: MiB for every record without its own reading, or PATH=MiB for the records under PATH."""
  from boltbeam.core.refused import Refused
  out = {}
  for g in given or []:
    path, _, mib = g.rpartition("=")
    try:
      out[str(pathlib.Path(path).expanduser().resolve()) if path else ""] = float(mib) * 2**20
    except ValueError:
      raise Refused(f"--measured-free-mib takes MiB or PATH=MiB; got {g}") from None
  return out or None


def machine_facts(roots:list[str]) -> dict | None:
  """This GPU's newest machine facts under the run folders (workflow/layout.newest_facts): where a measured draft count is kept."""
  from boltbeam.workflow import chips, layout
  tid = chips.detect().get("target_id")
  return layout.newest_facts([pathlib.Path(r).expanduser() for r in roots], tid) if tid else None


def register(sub) -> None:
  from boltbeam.workflow import tune
  p = sub.add_parser("tune", help="this machine's values for an engine's knobs (local patch knobs, chunk sizes, memory shares, "
                     "offload), each with its source; facts only unless --measure")
  p.add_argument("model", help="the model as the engine reads it (a file, a split model's first file, or a folder)")
  p.add_argument("--engine", required=True, choices=tune.engines(), help="the engine whose knobs to set")
  p.add_argument("--build", help="the engine build: its server binary or its python ("
                 "default: the selected build, as the build line says (--build, the engine's variables, the current build, else PATH))")
  p.add_argument("--experts-in-ram", help="all, or the first N layers' experts kept in host RAM (default: the offload plan's)")
  p.add_argument("--prompt", type=int, default=tune.PROMPT, help="the prompt length the setup is stated and swept at")
  p.add_argument("--context", help=f"the context the setup must hold (default: the prompt plus {tune.REPLY_TOKENS} tokens for the reply); "
                 "max, with --measured: the most any way of spending the GPU's memory holds")
  p.add_argument("--measured", action="append", help="measured runs for the spend fit: boltbeam session-ab records or measured-row files "
                 "(boltbeam.spend_measured.v1), a file or a folder (repeatable); ranks the ways to spend the GPU's memory at --context")
  p.add_argument("--gpu-free-mib", type=float, help="the GPU's free memory to fit against, in MiB, as recorded with nothing running "
                 "(default: read now)")
  p.add_argument("--measured-free-mib", action="append", help="the GPU's free memory with nothing running, in MiB, on the machine "
                 "--measured records ran on, for records that carry no such reading (session-ab before 0.3.31): MiB for all of them, "
                 "or PATH=MiB for the records under PATH (repeatable); their lowest free is moved by its difference from this machine's")
  p.add_argument("--replies", help="measured replies (a JSON line per reply: tokens, finish): the room for the reply is the length that holds 95%% "
                 "of them, instead of the unmeasured default (not with --context)")
  p.add_argument("--workload", choices=tune.WORKLOADS, default="chat",
                 help="what the server will serve: chat (follow-ups reuse earlier turns; the default) or one-shot (each prompt once)")
  p.add_argument("--time-budget", help="a measured time budget (boltbeam.time_budget.v1 JSON) of this setup's prompt: its kernel time "
                 "replaces the prompt limit's in the slot count")
  p.add_argument("--measure", action="store_true", help="run the measured rows' prefill sweeps (starts the engine once per point)")
  p.add_argument("--knob", action="append", help="with --measure: only this knob (repeatable)")
  p.add_argument("--port", type=int, default=0, help="with --measure: the server's port, for an engine that opens one (0: a free one)")
  p.add_argument("--flags", help="extra engine flags for the command and, where the engine's driver takes them, every measured point")
  p.add_argument("--out", help="with --measure: the folder for logs and the record (default ~/.boltbeam/tune/<engine>-<time>)")
  p.add_argument("--draft", help="the multi-token prediction head file, for an engine that loads one beside the model (default: the one found beside it)")
  p.add_argument("--facts-root", action="append", default=[], help="a runs folder: the newest machine facts of this GPU there hold the measured draft count")
  p.add_argument("--arms-base", help="FILE:NAME, a session-ab arms file's arm (the adopted one): the search axes' arms are it with one row moved")
  p.add_argument("--arms-out", help="with --arms-base: write the base and the planned arms as a session-ab arms file (CPU only; session-ab times them)")
  p.add_argument("--json", action="store_true", help="the whole record as JSON")
  p.set_defaults(fn=cmd_tune)
