from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
import textwrap

from boltbeam.cli import analysis, builds, doctor, fetch, gemm, mods, ncu, offload, profile, roofline, routing, selfcheck, self_update, speed_up, tui, tune, workflow

# Owner tooling: command modules registered only where the module is present (exp). main and dev lack the file, not this line.
_OWNER = ("region", "lossy_gate")
# Owner commands inside shared command modules: each registered only where the module it runs is present (cli/region.py,
# the owner tooling's sentinel, for one whose code is shared but whose use is the owner's). Elsewhere the command is absent.
OWNER_COMMANDS = {"session-live": "boltbeam.workflow.live_session", "session-contention-fit": "boltbeam.workflow.contention_fit",
                  "frontier-profile": "boltbeam.workflow.frontier_profile", "trace-diff": "boltbeam.workflow.trace_diff",
                  "step-predict": "boltbeam.cli.region"}
_MODULES = (analysis, profile, roofline, workflow, gemm, ncu, selfcheck, doctor, self_update, fetch, speed_up, tui, offload, tune, routing, mods, builds,
            *(importlib.import_module(f"boltbeam.cli.{name}") for name in _OWNER if importlib.util.find_spec(f"boltbeam.cli.{name}")))

# The core group `boltbeam --help` shows first, in the order a reader uses them.
# Every other command still runs. Scripts and papers call them by name. --help lists them after the core group.
CORE: tuple[tuple[str, tuple[str, ...]], ...] = (
  ("Check the install", ("selfcheck", "doctor")),
  ("Open the screen", ("tui",)),
  ("Read a model (no GPU)", ("inspect", "roofline-theoretical")),
  ("Run the pipeline", ("load", "autoscan", "analyze", "output")),
  ("Bring in measurements", ("fetch", "ingest-timing", "ingest-probe", "collect-hw-trace", "import-hw-trace",
                             "metal-measure", "metal-bandwidth")),
  ("Record what you learned", ("evaluate", "ledger", "reopen-check")),
)


def _present(module:str) -> bool:
  try:
    return importlib.util.find_spec(module) is not None
  except ModuleNotFoundError:   # a parent package absent (tools/ on main)
    return False


class _Recorder:
  """Wraps the subparsers object. It keeps each command's one-line help for the grouped listing,
  and passes it on as the command's own description, so `boltbeam <cmd> --help` still shows it."""

  def __init__(self, sub):
    self.sub, self.help = sub, {}

  def add_parser(self, name, **kw):
    if name in OWNER_COMMANDS and not _present(OWNER_COMMANDS[name]):
      return argparse.ArgumentParser(prog=name, add_help=False)   # owner tooling absent: the command is not registered
    text = kw.pop("help", None)
    self.help[name] = text or ""
    kw.setdefault("description", text)
    return self.sub.add_parser(name, **kw)


def _listing(helps:dict[str, str]) -> str:
  core = [name for _, names in CORE for name in names]
  missing = [name for name in core if name not in helps]
  if missing:  # a renamed core command must fail loudly, not vanish from the listing
    raise RuntimeError(f"core commands not registered: {missing}")
  lines = []
  for title, names in CORE:
    lines.append(f"{title}:")
    for name in names:
      first = helps[name].split(";")[0].strip()
      lines.append(f"  {name:<22}{first}")
  rest = sorted(n for n in helps if n not in core)
  lines.append("")
  lines.append(f"Advanced and campaign commands ({len(rest)}; `boltbeam <command> --help` for each):")
  lines += textwrap.wrap(", ".join(rest), width=100, initial_indent="  ", subsequent_indent="  ",
                         break_on_hyphens=False)
  return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
  ap = argparse.ArgumentParser(prog="boltbeam", description="Audit where inference time goes against a measured roofline.",
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True, metavar="<command>",
                          help="one of the commands listed below")
  rec = _Recorder(sub)
  for module in _MODULES:
    module.register(rec)
  ap.epilog = _listing(rec.help)
  return ap


def main(argv:list[str] | None=None) -> int:
  argv = list(sys.argv[1:] if argv is None else argv)
  if argv[:1] in (["--version"], ["-V"]):  # before the screen claims every leading dash
    print(f"boltbeam {self_update.installed() or 'unknown'}")  # pyproject in a checkout, the package metadata in a wheel
    return 0
  if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
    return tui.run(argv)  # bare `boltbeam`, or the screen's own flags with `tui` left out, opens the screen
  if argv[:1] == ["tui"] and argv[1:2] not in (["-h"], ["--help"]):
    return tui.run(argv[1:])  # every flag passes through to boltbeam-tui; argparse would claim the dashes
  if argv[:1] == ["offload"]:
    return offload.cmd_offload(argparse.Namespace(rest=argv[1:]))  # the screen's own flags and --help
  args = build_parser().parse_args(argv)
  return args.fn(args)


if __name__ == "__main__":
  raise SystemExit(main())
