"""`boltbeam doctor`: what this machine has for BoltBeam, one row each, and the one thing to do for each gap.

It is a report, so it exits 0 either way. Besides the compiler row below it probes nothing of its own: the GPU is read the way autoscan reads it
(target/hardware.hardware_profile, once), the engines are looked for by the engine scan and listed the way
Setup lists them (collectors/engine_scan, collectors/providers.available), the capture tool by the vendor table
(collectors/vendor_capture.plan), the GPU's health and counters by the vendor table too (target/vendors.py), each
Triton engine's Python.h (engine_common.missing_headers), the tinygrad fork by tinygrad_fork.readiness, and the Go
toolchain and the screen binary by cli/tui. --json prints the same rows as one object for an agent. The compiler row
runs nvcc --version, reads cicc's version from inside the binary and the GPU's architecture from nvidia-smi, and judges
them by data/compilers.json (target/compilers.py); the build check row says what the engine's own operator test gave on
its newest build (workflow/build_check); --check runs that test now, on the GPU (the one GPU job doctor runs).

    row      found / not found / n/a, a detail, and for a gap the fix: one command or one env var
    gap      a row that says not found; n/a rows (an engine that never runs on this GPU type) are not gaps
    blocks   a gap no run gets past: Python too old, no GPU, no chip profile, a GPU that needs a reset, or no
             engine at all; any other gap costs one engine or one per-role split
    group    what the row is about, for a screen that groups them: gpu, engines, tools (what splits a step by
             role), host (RAM now, RAM reads, the GPU's link to host memory, the copies to the GPU) or boltbeam (its own Python, Go
             and screen)

The host rows read what is saved (target/host.py's host.json) and what the system states now (/proc/meminfo, sysfs);
a figure not measured yet is never a gap, its fix is `boltbeam host`, which measures the RAM reads and the copies to
the GPU (about a second on the GPU) and prints the same rows.
"""
from __future__ import annotations

import json
import os
import pathlib
import platform
import subprocess
import sys
from typing import Any

from boltbeam.cli import tui
from boltbeam.collectors import engine_common as ec, engine_families, engine_scan, providers, arkey_role_time, vendor_capture
from boltbeam.search import tinygrad_fork
from boltbeam.target import targets as reg
from boltbeam.vocab import SCHEMA_DOCTOR as SCHEMA
from boltbeam.target import gpu as tgpu, hardware

FLOOR = (3, 10)
WORD = {True: "found", False: "not found", None: "n/a"}
AUTOSCAN = "python -m boltbeam.workflow.screen autoscan"


def row(item:str, found:bool | None, detail:str, fix:str | None = None, *, blocks:bool = False) -> dict[str, Any]:
  return {"item": item, "found": found, "detail": detail, "fix": fix, "blocks": blocks}


REMEASURE_FAILED = "the remeasure failed"  # in a host row's detail when a saved figure stood in


def _python() -> dict[str, Any]:
  ok = sys.version_info[:2] >= FLOOR
  return row("python", ok, f"{platform.python_version()} ({sys.executable})",
             None if ok else f"install Python {FLOOR[0]}.{FLOOR[1]} or newer and install BoltBeam with it: python3.12 -m pip install .", blocks=not ok)


def _gpu(gpu:dict[str, Any]) -> list[dict[str, Any]]:
  from boltbeam.workflow import layout as lay
  if gpu.get("status") != "detected":
    why = (gpu.get("notes") or [gpu.get("status") or "no GPU"])[0]
    return [row("GPU", False, why, "install the GPU's driver tool (nvidia-smi for NVIDIA, amd-smi for AMD): BoltBeam reads the GPU from it", blocks=True),
            row("chip profile", None, "no GPU")]
  devs = tgpu.devices(gpu)
  name = lay.summary(devs) or gpu.get("name") or "GPU"
  profile = gpu.get("profile") or {}
  out = [row("GPU", True, name + (f", driver {gpu['driver_version']}" if gpu.get("driver_version") else ""))]
  if profile.get("status") == "known":
    where = {"registry": "built in", "generated": "measured on this machine"}.get(profile.get("source") or "", profile.get("source") or "")
    if profile.get("source") == "generated" and reg.TARGETS.get(profile["id"]) and reg.fact_uncertainty(reg.TARGETS[profile["id"]]) is None:
      # a profile scanned before the scan measured its read's spread: every per-role check says not checked
      out.append(row("chip profile", False, f"{profile['id']} ({where}) has no measured bandwidth uncertainty, so the "
                     "per-role checks (no launch reads faster than the bandwidth) say not checked",
                     f"{AUTOSCAN} --remeasure   (plugged in, Low Power Mode off)"))
    else:
      out.append(row("chip profile", True, f"{profile['id']} ({where})"))
  else:
    out.append(row("chip profile", False, f"none yet for {gpu.get('name')}. A run does not measure the chip by itself, "
                   f"and without its measured bandwidth and compute peak every ceiling is refused. autoscan saves the "
                   f"profile as {profile.get('id')}",
                   f"{AUTOSCAN}   (measures this GPU once, about a minute, and saves the profile)", blocks=True))
  return out


def _engines(target, scanned:dict[str, Any], root) -> list[dict[str, Any]]:
  if target is None:
    return [row("engines", None, "not checked: no chip profile to measure on")]
  found = scanned.get("found") or {}
  avail = providers.available(target, tinygrad_root=root)
  by = {e["provider"]: e for e in avail}
  out = []
  for fam in engine_families.rows(avail):  # one row per family: the forks here; a fork not here is never a gap
    here = [f for f in fam["forks"] if f["state"] in ("available", "found")]
    missing = [f["label"] for f in fam["forks"] if f["state"] == "not_here"]
    if here:
      parts = []
      for f in here:
        if f["state"] == "available":
          hit = found.get(engine_scan.PRIMARY[f["provider"]]) or {}
          where = f"{hit['path']} ({hit['how']}); " if hit else ""
          parts.append(f"{f['label']}: {where}per-role time: {by[f['provider']]['capture']['method'] or 'whole step only'}")
        else:
          parts.append(f"{f['label']}: {f['path'] or 'found'} (BoltBeam cannot run it yet)")
      out.append({**row(fam["label"], True, " · ".join(parts)), "forks_missing": missing})
      continue
    runs = [f for f in fam["forks"] if f["provider"] in by]
    if not runs:  # no adapter of this family answered for this machine
      continue
    e = by[runs[0]["provider"]]  # the family's first fork BoltBeam runs
    name = e["provider"]
    if e["state"] == "not_compatible":
      out.append(row(fam["label"], None, e["reason"]))
    elif name == arkey_role_time.PROVIDER:
      ready = tinygrad_fork.readiness(root)
      out.append(row(fam["label"], False, ready["message"] or e["reason"], ready["fix"]))
    elif getattr(providers.ENGINES[name], "python", lambda: None)():
      out.append(row(fam["label"], False, e["reason"], "its python is found but it does not run here: the sentence above says why"))
    else:
      out.append(row(fam["label"], False, e["reason"], f"install it, or export {engine_scan.PRIMARY[name]}=<its path>; the next scan finds the usual places"))
  return out


def _vendor(target):
  from boltbeam.target import vendors
  return vendors.for_backend(target.backend) if target is not None else None


def _health(target) -> dict[str, Any]:
  """A GPU with a memory fault waiting for a reset runs slow, then crashes: its numbers look real (the vendor's read)."""
  from boltbeam.target.vendors import resolve
  v = _vendor(target)
  if v is None or v.health is None:
    return row("GPU health", None, "no memory-fault read for this GPU's vendor")
  got = resolve(v.health)()
  if got["healthy"] is None:
    return row("GPU health", False, f"not checked: {got['problems'][0]}", f"install {v.scan_tools[0]}")
  if got["healthy"]:
    return row("GPU health", True, "no remaps pending or failed, no uncorrectable DRAM errors since boot, every GPU opens a context")
  return row("GPU health", False, "; ".join(got["problems"]),
             "reset the GPU (reboot), or on a rented machine delete it and rent another: its numbers would not be its own", blocks=True)


def _headers(target) -> list[dict[str, Any]]:
  """Every found engine python that compiles C at startup (COMPILES_C) needs its Python.h."""
  out = []
  for name, mod in providers.ENGINES.items():
    py = getattr(mod, "COMPILES_C", False) and target is not None and target.backend in getattr(mod, "BACKENDS", ()) and mod.python()
    if not py:
      continue
    if (lack := ec.missing_headers(py)) is None:
      out.append(row(f"{name} headers", True, f"Python.h for {py}"))
    else:
      path, *ver = lack.split()
      dev = f"python{ver[0]}.{ver[1]}-dev" if len(ver) == 2 else "python3-dev"
      out.append(row(f"{name} headers", False, f"no {path}: Triton cannot compile its C helper, so {name} fails at startup",
                     f"install that Python's headers (Debian, Ubuntu: sudo apt install {dev})"))
  return out


def _counters(target) -> dict[str, Any]:
  """Closed vendor kernels (cuBLAS's nvjet) are split by role from the counters' executed SASS (instruction_path)."""
  from boltbeam.target.vendors import resolve
  v = _vendor(target)
  if v is None or v.counters is None:
    return row("GPU counters", None, "no counter permission to read for this GPU's vendor")
  read, how = v.counters
  if resolve(read)():
    return row("GPU counters", True, "open to this user: closed kernels (cuBLAS's nvjet) can be split by role")
  closed, own = how.split("; ", 1)
  return row("GPU counters", False, f"closed to this user ({closed}): a closed kernel's time stays unsplit by role",
             f"on your own machine: {own}; on a rented one (it cannot be set): run vLLM with --gemm-backends TRITON "
             "so its matrix kernels are readable")


def _compiler(target) -> dict[str, Any]:
  """The vendor's compiler, each part read from its file, judged by data/compilers.json (target/compilers.py), with the
  driver and the GPU architecture a build is made for."""
  from boltbeam.collectors import toolchain
  from boltbeam.target import compilers
  from boltbeam.workflow import engine_update
  v = _vendor(target)
  got = compilers.judge(v)
  if got is None:
    return row("GPU compiler", None, "no compiler row for this GPU's vendor (data/compilers.json)")
  if got["state"] == "absent":
    return row(got["label"], False, f"{got['why']}: BoltBeam cannot build an engine here", got["fix"])
  try:
    arch = engine_update._arch(v) or "unread"
  except (RuntimeError, OSError, subprocess.SubprocessError):
    arch = "unread"
  path = next(iter(got["parts"].values()))["path"]
  from boltbeam.collectors import engine_builds as eb
  lack = "; ".join(f"{e}: {why}" for e, r in eb.rows().items() if (why := engine_update.missing_headers(r.get("install") or {}, v, got)))
  return row(got["label"], got["state"] != "bad" and not lack, f"{compilers.words(got['parts'])} ({path}); driver "
             f"{toolchain.driver_version(v.vendor) or 'unread'}; GPU arch {arch}: {got['why']}" + (f"; cannot build {lack}" if lack else ""),
             lack or got["fix"])


def _build_checks(target, folder:str | None = None, model:str | None = None, run:bool = False) -> list[dict[str, Any]]:
  """Per engine with a check (data/compilers.json checks), what its own operator test gave on its newest build
  (workflow/build_check): run now (run), else what the build's record kept."""
  from boltbeam.collectors import engine_builds as eb
  from boltbeam.target import compilers
  from boltbeam.workflow import build_check
  if target is None:
    return [row("build check", None, "not checked: no chip profile")]
  out, state = [], eb.load()
  for engine in compilers.table()["checks"]:
    cur = eb.entry(state, engine).get("current") or {}
    where = folder or _selected_folder(engine) or cur.get("folder")  # the selected build, as tune and the pipeline select it
    real = os.path.realpath(where or "")
    build = next((b for b in eb._records(state, engine) if b.get("folder") and os.path.realpath(b["folder"]) == real), None) or {}
    if run and where:
      try:
        names = build_check.model_formats(model) if model else None
      except (ValueError, OSError) as exc:  # formats.UnknownFormat is a ValueError
        out.append(row(f"{engine} build check", False, f"{model} could not be read: {exc}", "pass a GGUF model file"))
        continue
      res = build_check.run(engine, where, _vendor(target).ggml_backend if _vendor(target) else None, names)
    elif not (res := build.get("build_check")):
      out.append(row(f"{engine} build check", None, f"not checked on {where or 'any build'}: BoltBeam runs it on the builds "
                     "it makes; `boltbeam doctor --check [--model <gguf>]` runs it on this one now"))
      continue
    out.append({**row(f"{engine} build check", None if res["state"] == "not checked" else res["state"] == "pass",
                      f"{where}: {build_check.words(res)}",
                      "build it again with a compiler the compiler row calls reference or valid" if res["state"] == "fail" else None), "check": res})
  return out


def _selected_folder(engine:str) -> str | None:
  """The selected build's folder (engine_builds.selected): its record's, else the folder above its build/; None when
  none is selected or the selectors disagree (the build row says why)."""
  from boltbeam.collectors import engine_builds as eb
  try:
    sel = eb.selected(engine)
  except eb.NotSelected:
    return None
  if not sel.get("root"):
    return None
  root = pathlib.Path(sel["root"])
  rec = next((b for b in eb._records(eb.load(), engine) if (b.get("key") or b.get("version")) == sel["name"] and b.get("folder")), None)
  return rec["folder"] if rec else str(root.parent if root.name == "build" else root)


def _build_rows() -> list[dict[str, Any]]:
  """Per engine with a select row: the build line every command prints (a refusal is a gap), and each registered or
  selected build whose own library search path (RUNPATH) leaves its build folder (a warning)."""
  from boltbeam.collectors import engine_builds as eb
  out = []
  for engine in eb.rows():
    if eb.select_row(engine) is None:
      continue
    try:
      sel = eb.selected(engine)
    except eb.NotSelected as exc:
      out.append(row(f"{engine} build", False, str(exc), "name one build: --build, or unset the variables that disagree"))
      continue
    cur = sel.get("current") or {}
    out.append(row(f"{engine} build", None if sel["how"] == "none" else True, eb.line(sel),
                   "a mods series that is retired: pass --build or set the engine's variables to the build you use" if cur.get("retired") else None))
    roots = [str(b) for r in eb._records(eb.load(), engine) if (b := eb._record_bin(eb.select_row(engine), r)) is not None]
    for text in eb.runpath_leaks(engine, [*roots, *([sel["bin"]] if sel.get("bin") else [])]):
      out.append(row(f"{engine} library path", None, text, "start it with its own folder first in the library path (BoltBeam's launches do)"))
  return out


def _exact(target, folder:str | None = None, server_argv:str | None = None) -> list[dict[str, Any]]:
  """Our kernels and switches against the same build with only gated ones on (workflow/build_check.exact), per engine with a check:
  run now (server_argv given, its result kept on the build's record), else what the record kept."""
  from boltbeam.collectors import engine_builds as eb
  from boltbeam.target import compilers
  from boltbeam.workflow import build_check
  if target is None:
    return []
  out, real = [], lambda p: os.path.realpath(p or "")  # noqa: E731
  for engine, row_ in compilers.table()["checks"].items():
    if "exact" not in row_:
      continue
    want = folder or _selected_folder(engine)  # the selected build, as tune and the pipeline select it
    build = next((b for b in reversed(eb.entry(eb.load(), engine).get("modded") or []) if want and real(b.get("folder")) == real(want)), None)
    if build is None:
      if server_argv or folder:
        out.append(row(f"{engine} exactness", None, f"not checked: no mods build{' at ' + folder if folder else ''}"))
      continue  # no mods build: nothing of ours to check
    if server_argv:
      res = build_check.exact(engine, build, server_argv, pathlib.Path(build["folder"]) / "exact-check", say=lambda line: print(line, file=sys.stderr))
      state = eb.load()  # read again: the check takes minutes and another writer may have saved
      if keep := next((b for b in eb.entry(state, engine).get("modded") or [] if real(b.get("folder")) == real(build["folder"])), None):
        keep["exact_check"] = res
        eb.save(state)
    elif not (res := build.get("exact_check")):
      out.append(row(f"{engine} exactness", None, f"not checked on {build['folder']}: `boltbeam doctor --exact '<your server line>'` "
                     "runs our switches and kernels on and off on this build (two server starts, BoltBeam's public prompts, on the GPU)"))
      continue
    out.append(row(f"{engine} exactness", None if res["state"] == "not checked" else res["state"] == "pass", f"{build['folder']}: {res['state']}: {res['why']}",
                   {"fail": "do not use this build's mods: they change the replies here; tell BoltBeam's owner",
                    "schedule differs": "a varied switch changes the drafts: it is not identical on this line; tell BoltBeam's owner"}.get(res["state"])))
  return out


def _kernel_source(target) -> dict[str, Any]:
  """The engine's kernel source the generic (kernel timer) measurement compiles: engine_kernels decides."""
  from boltbeam.collectors import engine_kernels, llama_bench_decode as lb
  if target is None:
    return row("kernel source", None, "not checked: no chip profile")
  try:
    why = engine_kernels.available(lb.PROVIDER, target.backend, lb.find(lb.DEFAULT))
  except ValueError as exc:  # engine_builds.NotSelected: the build row says it too
    why = str(exc)
  return row("kernel source", why is None, "llama.cpp's shipped kernels can be timed alone here" if why is None else why,
             None if why is None else "the sentence above names the env var; the engine scan also looks in the usual places")


def _capture(target) -> dict[str, Any]:
  if target is None:
    return row("capture tool", None, "not checked: no chip profile")
  p = vendor_capture.plan(target.backend)
  if p["method"] is None:
    return row("capture tool", None, p["reason"])
  if p["tool"]:
    return row("capture tool", True, f"{p['method']}: {p['tool']}")
  return row("capture tool", False, p["reason"].split(". To get it, ")[0], p["reason"].split(". To get it, ")[-1])


def _screen(facts:dict[str, Any]) -> list[dict[str, Any]]:
  need = facts["go_required"]
  if facts["go"] is None:
    go = row("Go", False, "not on PATH", tui.install_line(need))
  elif not facts["go_ok"]:
    go = row("Go", False, f"go{facts['go_version']} at {facts['go']} is older than the {need} the screen needs", tui.install_line(need))
  else:
    go = row("Go", True, f"go{facts['go_version']} at {facts['go']}")
  if facts["checkout"] is None:
    screen = row(tui.BINARY, False, "no checkout with tui/ found", f"run from the BoltBeam clone, or export {tui.REPO_ENV}=/path/to/BoltBeam")
  elif facts["binary"] is None:
    screen = row(tui.BINARY, False, "not built", "boltbeam tui   (builds it, then opens the screen)")
  elif facts["stale"]:
    screen = row(tui.BINARY, False, f"{facts['binary']} was built from older Go source", "boltbeam tui   (rebuilds it)")
  else:
    unchecked = "" if facts["stale"] is False else " (built by hand; boltbeam tui builds its own copy)"
    screen = row(tui.BINARY, True, facts["binary"] + unchecked)
  return [go, screen]


HOST_SCAN = "boltbeam host"


def _pci(gpu:dict[str, Any]) -> str | None:
  devs = tgpu.devices(gpu) if gpu.get("status") == "detected" else []
  return (devs[0].get("pci_bus_id") if devs else None) or gpu.get("pci_bus_id")


def _gpu_vendor(gpu:dict[str, Any]) -> str | None:
  return gpu.get("vendor") or next((d.get("vendor") for d in gpu.get("devices") or []), None)


def _host(gpu:dict[str, Any], *, measure:bool = False, remeasure:bool = False, failed:list[str] | None = None) -> list[dict[str, Any]]:
  """RAM total and available now, RAM read GB/s, the GPU's link to host memory (target/host_links.py) and the copies to the GPU from pinned and from pageable
  memory. measure: run the probes for what is not saved (remeasure: all of it); else saved figures only. failed collects
  the reason of each probe that raised (RAM reads, copies), whether or not a saved figure stood in."""
  from boltbeam.core.refused import Refused
  from boltbeam.target import host
  from boltbeam.workflow.offload import machine_rows
  pci = _pci(gpu)
  try:
    ram = host.ram_read(remeasure=remeasure) if measure else host._load(host.host_file())
    if not isinstance(ram.get("ram_gbs"), (int, float)):
      ram = {k: v for k, v in ram.items() if k != "ram_gbs"}
  except Refused as exc:  # a failed remeasure keeps the saved figure, and says the new one could not be taken
    if failed is not None:
      failed.append(str(exc))
    saved = host._load(host.host_file())
    ram = {"ram_gbs": saved["ram_gbs"], "remeasure_failed": str(exc)} if isinstance(saved.get("ram_gbs"), (int, float)) else {"error": str(exc)}
  from boltbeam.target import host_links
  try:  # whether the GPU shares the CPU's memory: the runtime's saved answer, asked now when measuring
    integ = host.integrated(pci, probe=host._integrated_probe if measure else None, remeasure=remeasure)
  except Refused:
    integ = host.integrated(pci)
  link = host.link(pci, vendor=_gpu_vendor(gpu), integrated=integ)
  why = "not measured yet"
  try:
    copies = host.h2d(pci, remeasure=remeasure) if measure else host.saved_h2d(pci)
  except Refused as exc:  # a failed (re)measure keeps the saved figure, as the RAM row does
    if failed is not None:
      failed.append(str(exc))
    copies, why = host.saved_h2d(pci), str(exc)
  mem = host.memory()
  figures = {"ram_bytes": mem["total_bytes"], "ram_available_bytes": mem["available_bytes"], "ram_gbs": ram.get("ram_gbs"),
             "link": link,
             "h2d_gbs": (copies or {}).get("h2d_gbs"), "h2d_measured_at": (copies or {}).get("measured_at")}
  rows = {r["label"]: r["value"] for r in machine_rows(figures)}
  out = [row("RAM", True, rows["RAM"] + f" ({mem['source']})")]
  out.append(row("RAM reads", True, rows["RAM reads"] + (f"; saved figure kept, {REMEASURE_FAILED}: {ram['remeasure_failed']}" if ram.get("remeasure_failed") else "")) if "RAM reads" in rows else
             row("RAM reads", True, ram.get("error") or "not measured yet", None if measure else HOST_SCAN + "   (measures RAM reads and the copies to the GPU, a few seconds)"))
  name = host_links.words(link, "name")
  out.append(row(name, None if link["kind"] == "unknown" else True, rows[name],
                 None if measure or link["verified"] or not pci else HOST_SCAN + "   (asks the GPU runtime whether the GPU shares the CPU's memory)"))
  if "Copies to the card" in rows and (copies or {}).get("h2d_gbs"):
    out.append(row("copies to the GPU", True, rows["Copies to the card"] + ("" if why == "not measured yet" else f"; saved figure kept, {REMEASURE_FAILED}: {why}")))
  elif pci:
    out.append(row("copies to the GPU", True, ("not measured: " + why) if measure else "not measured yet; until it is, " + host_links.stands_in(link),
                   None if measure else HOST_SCAN + "   (about a second on the GPU)"))
  elif link and link["semantics"] == "none":
    out.append(row("copies to the GPU", True, rows["Copies to the card"]))
  else:
    out.append(row("copies to the GPU", None, "no GPU to copy to"))
  return out


def report(root=None, *, folder:str | None = None, model:str | None = None, check:bool = False, server_argv:str | None = None) -> dict[str, Any]:
  """Every row with its group, then the count of gaps. One GPU read, one engine scan; check / server_argv run the build's
  checks on the GPU (--check, --exact), else nothing is measured."""
  scanned = engine_scan.scan_and_save()
  gpu = hardware.hardware_profile()["gpu"]
  target = reg.TARGETS.get(gpu.get("target_id") or "")
  engines = _engines(target, scanned, root)
  if not any(r["found"] for r in engines):  # no engine at all: every engine gap stops the run
    engines = [{**r, "blocks": r["found"] is False} for r in engines]
  grouped = (("boltbeam", [_python()]), ("gpu", [*_gpu(gpu), _health(target)]), ("engines", [*engines, *_build_rows(), *_headers(target)]),
             ("tools", [_compiler(target), *_build_checks(target, folder, model, check), *_exact(target, folder, server_argv), _kernel_source(target), _capture(target)]), ("gpu", [_counters(target)]), ("host", _host(gpu)),
             ("boltbeam", _screen(tui.facts())))
  rows = [{**r, "group": group} for group, some in grouped for r in some]
  gaps = sum(1 for r in rows if r["found"] is False)
  return {"schema": SCHEMA, "rows": rows, "gaps": gaps, "ready": gaps == 0, "engines_file": scanned["file"],
          "engines": engine_scan.rows(scanned)}


def render(rep:dict[str, Any]) -> str:
  width = max(len(r["item"]) for r in rep["rows"]) + 2
  lines = []
  for r in rep["rows"]:
    lines.append(f"{r['item']:<{width}}{WORD[r['found']]:<11}{r['detail']}")
    if r["fix"]:
      lines.append(f"{'':<{width}}{'':<11}-> {r['fix']}")
  n = rep["gaps"]
  lines.append("ready to run" if n == 0 else f"{n} thing{'s' if n != 1 else ''} to set up")
  return "\n".join(lines) + "\n"


def cmd_doctor(args) -> int:
  rep = report(folder=args.build, model=args.model, check=args.check, server_argv=args.exact)
  sys.stdout.write(json.dumps(rep, indent=2) + "\n" if args.json else render(rep))
  return 0


def cmd_host(args) -> int:
  """`boltbeam host`: measure what is not saved (or all with --remeasure) and print the host rows."""
  failed: list[str] = []
  rows = [{**r, "group": "host"} for r in _host(hardware.hardware_profile()["gpu"], measure=True, remeasure=args.remeasure, failed=failed)]
  rep = {"schema": SCHEMA, "rows": rows, "gaps": 0, "ready": True, "remeasure_failed": bool(failed)}
  sys.stdout.write(json.dumps(rep, indent=2) + "\n" if args.json else render(rep).rsplit("\n", 2)[0] + "\n")
  return 0


def register(sub) -> None:
  h = sub.add_parser("host", help="this machine's RAM (total and available now), RAM reads, the GPU's link to host memory and copies to the GPU from pinned and pageable memory; measures what is not saved")
  h.add_argument("--remeasure", action="store_true", help="measure the RAM reads and the copies again")
  h.add_argument("--json", action="store_true", help="the same rows as one JSON object")
  h.set_defaults(fn=cmd_host)
  p = sub.add_parser("doctor", help="what this machine has for BoltBeam, and the one thing to do for each gap (a report: exit 0)")
  p.add_argument("--json", action="store_true", help="the same rows as one JSON object")
  p.add_argument("--check", action="store_true", help="run the engine's own operator test on its newest build now (on the GPU)")
  p.add_argument("--build", default=None, help="with --check or --exact: the build folder (default: the selected build, as its build row says)")
  p.add_argument("--model", default=None, help="with --check: a GGUF model; only its quantized formats are checked (default: every quantized format)")
  p.add_argument("--exact", default=None, metavar="SERVER_LINE", help="run our switches and kernel list on and off on the newest mods build "
                 "(or --build) with this llama-server line, BoltBeam's public prompts, and say whether the replies and drafts are equal (two server "
                 "starts; only identical switches are varied, gated ones and their run dependencies held in both, each named)")
  p.set_defaults(fn=cmd_doctor)
