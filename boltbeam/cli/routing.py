"""`boltbeam routing MODEL --engine E`: which experts the model's router picks per layer on real text, saved as a routing
profile the prompt limit, the offload plan and tune read (workflow/routing.py)."""
from __future__ import annotations

import json
import pathlib


def cmd_routing(args) -> int:
  from boltbeam.core.refused import Refused
  from boltbeam.workflow import routing
  try:
    if args.launches or args.observe_plans:
      if (args.launches and (not args.source or args.observe_plans)) or args.build or args.corpus or args.port or args.tokens!=routing.TOKENS:
        raise Refused("--launches requires --from SESSION and an annotated manifest in place of MODEL")
      report=(routing.observe_plans(pathlib.Path(args.model),args.engine,pathlib.Path(args.observe_plans),args.source,args.compare)
              if args.observe_plans else routing.captured_launches(pathlib.Path(args.model),args.engine,pathlib.Path(args.source)))
      if args.launches and args.compare:
        report["device_control"]=routing.device_plan_session(args.source,args.compare,json.loads(pathlib.Path(args.model).read_bytes()),reference=report)["receipt"]
      data=json.dumps(report,indent=1)
      if args.out:
        with pathlib.Path(args.out).expanduser().open("x") as f: print(data,file=f)
      print(data if args.json or "samples" not in report else f"{len(report['samples'])} captured launches only, without a step join")
      return 0
    from boltbeam.collectors import engine_builds
    import contextlib
    with contextlib.nullcontext() if args.source else engine_builds.for_command(args.engine, args.build):  # --from starts nothing
      res = routing.run(args.model, args.engine, tokens=args.tokens, source=args.source, out=pathlib.Path(args.out).expanduser() if args.out else None,
                        build=args.build, port=args.port, corpus=args.corpus)
  except (Refused, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
    print(f"routing: {exc}")
    return 2
  other = json.loads(pathlib.Path(args.compare).expanduser().read_text()) if args.compare else None
  print(json.dumps(res, indent=1) if args.json else routing.text(res, other))
  return 0


def register(sub) -> None:
  from boltbeam.workflow import routing
  p = sub.add_parser("routing", help="a routing profile: the experts an MoE model's router picks per layer on real text, which the "
                     "prompt limit, offload plan and tune then use instead of uniform routing")
  p.add_argument("model", help="the model file (a split model's first file), or annotated manifest for --launches")
  p.add_argument("--launches", action="store_true", help="distinct experts per verified launch from --from session_ab.json, never a whole-run estimate")
  p.add_argument("--observe-plans", metavar="DIR", help="use an annotated manifest to build a host CHECK routing observer, or read that observation with --from session_ab.json")
  p.add_argument("--engine", required=True, choices=routing.engines(), help="whose routing record to read or capture")
  p.add_argument("--tokens", type=int, default=routing.TOKENS, help="tokens of the corpus (data/gate_corpus.json) to read")
  p.add_argument("--from", dest="source", help="the engine's own routing record to read instead of capturing one")
  p.add_argument("--corpus", help="with --from: the text the run that wrote it read (a name, recorded in the profile)")
  p.add_argument("--out", help="where to save it (default ~/.boltbeam/routing/<model id>.json, where other commands look)")
  p.add_argument("--build", help="the engine's server binary for a capture (default: the selected build, as the build line says (--build, the engine's variables, the current build, else PATH))")
  p.add_argument("--port", type=int, default=0, help="the capture server's port (0: a free one)")
  p.add_argument("--compare", help="with --launches, a device plan session to check against signed captures; with --observe-plans, an expert-input session; otherwise a saved profile")
  p.add_argument("--json", action="store_true")
  p.set_defaults(fn=cmd_routing)
