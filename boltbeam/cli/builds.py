"""`boltbeam builds list|add|use|remove|import|source|verify|kernels`: the engine build registry (workflow/builds.py). It moves records, never a
build's files; a reviewed local-source build uses the canonical source action; a module-patched build is made by `boltbeam mods apply`."""
from __future__ import annotations

import importlib.util
import json


def cmd_builds(args) -> int:
  from boltbeam.core.refused import Refused
  from boltbeam.workflow import builds
  try:
    if args.require_capability and args.action != "verify":
      raise Refused("--require-capability is only for builds verify")
    if args.action == "list":
      res = builds.listing(args.engine)
      print(json.dumps(res, indent=1, default=str) if args.json else builds.text(res))
      return 0
    if not args.what:
      raise Refused(f"builds {args.action}: give {'PATH' if args.action == 'add' else 'FILE NAME' if args.action == 'import' else 'SOURCE' if args.action == 'source' else 'NAME'}")
    if args.action == "kernels":
      if len(args.what) != 1:
        raise Refused("builds kernels needs one BUILD folder")
      res = builds.kernels(args.engine, args.what[0], binary=args.binary, previous=args.previous, inventory=args.inventory, source_tree=args.source_tree,
                           source_base=args.source_base, sites=args.sites, like=args.like, out=args.out)
    elif args.action == "verify":
      if len(args.what) != 1:
        raise Refused("builds verify needs one NAME_OR_PROGRAM")
      extra = {"capability": args.require_capability} if args.require_capability else {}
      res = builds.verify(args.engine, args.what[0], **extra)
    elif args.action == "source":
      from boltbeam.workflow import source_build
      if len(args.what) != 1 or not all((args.name, args.build_dir, args.receipt, args.policy, args.target)):
        raise Refused("builds source needs SOURCE --name --build-dir --receipt --policy --target")
      res = source_build.build(args.engine, args.what[0], name=args.name, build_dir=args.build_dir, receipt=args.receipt,
                               policy_id=args.policy, target=args.target, jobs=args.jobs)
    else:
      res = (builds.add(args.engine, args.what[0], args.name) if args.action == "add" else
           builds.use(args.engine, args.what[0]) if args.action == "use" else
           builds.remove(args.engine, args.what[0]) if args.action == "remove" else
           builds.import_(args.engine, args.what[0], args.what[1] if len(args.what) > 1 else args.name or ""))
  except (Refused, OSError, ValueError) as exc:
    res = {"refused": str(exc)}
  print(json.dumps(res, indent=1, default=str) if args.json else res.get("refused") or res["words"])
  return 1 if res.get("refused") else 0


# builds source / verify (reviewed source-built loaders: their policy is the region match adapter's) and builds kernels (a
# previous kernel list made again for another build: the generator) are owner tooling, actions only
# where the owner tooling's sentinel (cli/region.py) is present.
OWNER_ACTIONS = ("source", "verify", "kernels") if importlib.util.find_spec("boltbeam.cli.region") else ()


def register(sub) -> None:
  p = sub.add_parser("builds", help="the engine builds this machine has registered: list, add an external one, use, remove, import, build reviewed source")
  p.add_argument("action", choices=["list", "add", "use", "remove", "import", *OWNER_ACTIONS], help="list: every record, its origin and files; "
                 "add PATH: a build made outside the project, as external; use NAME: make it current; remove NAME: drop the record "
                 "(never files); import FILE NAME: a build BoltBeam made, from another registry file, its files checked against its hashes; source SOURCE: build clean reviewed source into a fresh folder with an immutable receipt; verify NAME_OR_PROGRAM: revalidate explicit source-built receipt without changing current")
  p.add_argument("what", nargs="*", help="PATH (add), NAME (use, remove), FILE NAME (import), SOURCE (source), NAME_OR_PROGRAM (verify)")
  p.add_argument("--engine", default="llama.cpp", help="the engine (default llama.cpp)")
  p.add_argument("--name", help="add/source: the registered name (add defaults to its folder's name)")
  p.add_argument("--build-dir", help="source: a fresh CMake build folder")
  p.add_argument("--receipt", help="source: a fresh immutable build receipt JSON file")
  p.add_argument("--policy", help="source: an explicitly reviewed loader source policy")
  p.add_argument("--target", help="source: target id resolved by the target/compiler authority")
  p.add_argument("--jobs", type=int, default=4, help="source: positive compile parallelism (default 4)")
  p.add_argument("--require-capability", help="verify: require a compiled capability in the selected, hash-verified backend")
  for flag, words in (("--previous", "a kernel list folder made for an earlier build"), ("--binary", "this build's compiled backend library"), ("--inventory", "a session-map identity inventory (map.json)"),
                      ("--source-tree", "this build's engine source"), ("--source-base", "the upstream commit the source forks"), ("--sites", "the site map of a recording on this build (session-map --sites): the shape facts"), ("--like", "RECORD@ARM: a session-ab record whose session, server and switches the check uses"),
                      ("--out", "a new folder for the list")):
    p.add_argument(flag, help=f"kernels BUILD (a previous list made again for this build, docs: workflow/builds.kernels): {words}")
  p.add_argument("--json", action="store_true", help="the result as JSON")
  p.set_defaults(fn=cmd_builds)
