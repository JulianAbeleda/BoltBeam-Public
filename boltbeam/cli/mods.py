"""`boltbeam mods [apply]`: the arkey_ie_mods mods that fit this machine's engine build, with apply the modded build: the one
way a project engine build is made (from a mods commit: the repo at the commit read, or --mods-src, a local checkout at a
commit) (`--apply`, the 0.3.26 spelling, still works, hidden). The same command as `python -m boltbeam.workflow.screen mods`
(workflow/mods.py owns the flags, the plan and the build, screen.mods_page the record); this makes it reachable from an
install with only the `boltbeam` command, in plain lines unless --json. A build made outside the project is registered
with `boltbeam builds add`."""
from __future__ import annotations

import json
import sys


def cmd_mods(args) -> int:
  from boltbeam.core.refused import Refused
  from boltbeam.workflow import mods, screen
  args.apply = args.apply or args.action == "apply"
  if args.dry_run and not args.apply:
    res = {"kind": "mods", "refused": "--dry-run checks a build before it is made: `boltbeam mods apply --dry-run`"}
    print(json.dumps(res, indent=1) if args.json else mods.text(res))
    return 1
  try:
    res = screen.mods_page(args, say=(lambda line: print(line, file=sys.stderr, flush=True)) if args.apply else (lambda line: None))
  except Refused as exc:  # a bad --target, or no single engine to take
    res = {"kind": "mods", "refused": str(exc)}
  print(json.dumps(res, indent=1, default=str) if args.json else mods.text(res))
  if args.dry_run:   # the line a queue checks: a refusal is a failure, said on one line
    from boltbeam.policy.list_gate import result
    print(result(res.get("refused")), flush=True, file=sys.stderr if args.json else sys.stdout)   # --json keeps stdout one JSON object
  return 1 if res.get("refused") else 0


def register(sub) -> None:
  from boltbeam.workflow import mods
  p = sub.add_parser("mods", help=mods.HELP)
  p.add_argument("action", nargs="?", choices=["apply"], metavar="apply", help="apply: build the chosen mods into a clone (yours is never "
                 "changed), recorded in builds.json with its mods commit")
  mods.arguments(p, hide_apply=True)
  p.add_argument("--json", action="store_true", help="the whole record as JSON")
  p.set_defaults(fn=cmd_mods)
