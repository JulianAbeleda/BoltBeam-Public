"""`screen engines --update`: look at each engine's upstream releases and install a newer one beside the builds here.

This is the one place BoltBeam installs or deletes an engine build (coding-principles: contain dangerous power). The
pipeline and the collectors never install; they read the current build (collectors/engine_builds.py). It runs only
when asked: the TUI Engine picker's "Upgrade <engine> to <release>" (Upgrade engines), or `pipeline --upgrade-engines`.

    look      the release table's source (data/engine_releases.json), short timeout, at most once per
              engine_latest_max_age_h (data/policy.json); a failed look is "could not check" and installs nothing
    seed      the first time, the build already on this machine (env var, PATH, the engine scan) is recorded as
              current, with the version and commit it reports; it is the user's and never deleted
    fit       a release that declares requirements (TensorRT-LLM: Python, torch, CUDA) is checked against this machine
              from its published metadata first; one that does not fit, or whose requirement cannot be read, is not
              installed and is recorded as such
    install   a newer release goes into its own folder, <root>/<engine>/<version>, never over a build:
              llama.cpp   git clone at the release tag (full history, no trees: the build number is counted), cmake
                          with the vendor row's flags (target/vendors.py ggml_cmake, ggml_arch), the table's targets
              vllm, tensorrt-llm   a venv named by the version, the table's pip steps
              ollama      the release archive for this platform, unpacked
              and is recorded as pending; the pipeline's next --analyze run compares it once with current
    prune     after a comparison that succeeded: the builds older than the previous one that BoltBeam installed
"""
from __future__ import annotations

import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
from typing import Any, Callable

from boltbeam.collectors import engine_builds as eb
from boltbeam.target import compilers, toolkits


class CannotInstall(RuntimeError):
  """This machine cannot install that build: the reason, said before anything is downloaded."""


class NotCompatible(CannotInstall):
  """The release's own requirements do not fit this machine, or cannot be read (unknown is not pass)."""


def sh(argv:list[str], log:pathlib.Path, *, env:dict[str, str] | None = None, timeout:float = 7200.0,
       cwd:str | None = None, receipt:Callable[[dict[str, Any]], None] | None = None, combined:bool = False,
       replace_env:bool = False) -> str:
  """Run one install command, its output appended to the build's install.log; raises naming the command and its end."""
  facts = {"argv": list(argv), "cwd": cwd or os.getcwd(), "log": str(log), "env_replaced": replace_env}
  try:
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=dict(env or {}) if replace_env else {**os.environ, **(env or {})},
                          **({"cwd": cwd} if cwd else {}))
  except (OSError, subprocess.SubprocessError) as exc:
    if receipt: receipt({**facts, "rc": None, "error": f"{type(exc).__name__}: {exc}"})
    raise
  if receipt: receipt({**facts, "rc": proc.returncode})
  log.parent.mkdir(parents=True, exist_ok=True)
  with log.open("a") as f:
    f.write(f"$ {' '.join(argv)}\n{proc.stdout}{proc.stderr}\n")
  if proc.returncode != 0:
    raise RuntimeError(f"{pathlib.Path(argv[0]).name} {argv[1] if len(argv) > 1 else ''} exited {proc.returncode}: "
                       f"{(proc.stderr or proc.stdout).strip()[-300:]} (log {log})")
  return proc.stdout + proc.stderr if combined else proc.stdout


def probe(engine:str, path:str, run:Callable[..., Any] = subprocess.run) -> dict[str, str | None]:
  """What a build says it is: {version, commit}, each None when it does not say."""
  v = eb.row(engine)["version"]
  try:
    proc = run([a.format(path=path) for a in v["argv"]], capture_output=True, text=True, timeout=60)
    text = proc.stdout + proc.stderr
  except (OSError, subprocess.SubprocessError):
    text = ""
  first = lambda pats: next((m.group(1) for p in pats if (m := re.search(p, text))), None)  # noqa: E731
  return {"version": first(v["pattern"]), "commit": first(v.get("commit") or [])}


def here(engine:str, run:Callable[..., Any] = subprocess.run) -> dict[str, Any] | None:
  """The build already on this machine, as the finders see it (env var, then the engine scan), with the version and
  commit it reports; None when the engine is not here. folder None: BoltBeam did not install it."""
  from boltbeam.collectors import engine_scan
  r, found = eb.row(engine), {}
  for var in r["paths"]:
    path = os.environ.get(var) or ((engine_scan.cached_or_scan().get("found") or {}).get(var) or {}).get("path")
    if path:
      found[var] = path
  if r["version"]["from"] not in found:
    return None
  return {**probe(engine, found[r["version"]["from"]], run), "folder": None, "paths": found, "installed_at": None}


def fits(engine:str, version:str, vendor, read:Callable[[str], Any] | None = None, *,
         python:str | None = None, machine:str | None = None, driver:str | None = "read") -> dict[str, str]:
  """Does this release's own published metadata fit this machine: what the install steps fill in ({torch_spec},
  {torch_index}). Raises NotCompatible with the reason; a requirement that cannot be read is not a pass."""
  from boltbeam.collectors import providers, toolchain
  spec = eb.row(engine)["install"]
  req = spec.get("requires")
  if vendor.backend not in spec.get("backends", [vendor.backend]):
    raise NotCompatible(f"BoltBeam installs this engine for {' or '.join(spec['backends'])} GPUs; this one is {vendor.backend}")
  if not req:
    return {}
  read = read or providers.upstream
  python = python or f"{sys.version_info[0]}.{sys.version_info[1]}"
  machine = (machine or platform.machine()).lower()
  try:
    meta = read(req["metadata"].format(version=version))["info"]
    index = str(read(eb.row(engine)["url"]))
  except (*providers.upstream_errors(), AttributeError) as exc:
    raise NotCompatible(f"its requirements could not be read ({type(exc).__name__}: {exc})") from exc
  if not meta.get("requires_python") or eb.satisfies(python, meta["requires_python"]) is None:
    raise NotCompatible(f"its Python requirement could not be read ({meta.get('requires_python')!r})")
  if not eb.satisfies(python, meta["requires_python"]):
    raise NotCompatible(f"it needs Python {meta['requires_python']}; BoltBeam runs on {python}")
  tag = "cp" + python.replace(".", "")
  if not any(t == tag and p.endswith(machine) for t, p in eb.wheels(index, eb.row(engine)["dist"], version)):
    raise NotCompatible(f"{eb.row(engine)['dist']} {version} publishes no wheel for Python {python} on {machine}")
  torch_spec, cuda_spec = (eb.requirement(meta.get("requires_dist"), req[k]) for k in ("torch", "cuda"))
  cuda = re.search(r"(?:>=|==|~=)\s*(\d+)", cuda_spec or "")
  if not torch_spec or not cuda or cuda.group(1) not in req["cuda_driver"]:
    raise NotCompatible(f"its torch ({torch_spec}) or CUDA ({req['cuda']}{cuda_spec or ''}) requirement could not be read")
  need = req["cuda_driver"][cuda.group(1)]
  driver = toolchain.driver_version(vendor.vendor) if driver == "read" else driver
  major = int(driver.split(".")[0]) if driver and driver.split(".")[0].isdigit() else None
  if major is None:
    raise NotCompatible(f"it needs CUDA {cuda.group(1)} (a driver of {need} or newer); this machine's driver could not be read")
  if major < need:
    raise NotCompatible(f"it needs CUDA {cuda.group(1)}, a driver of {need} or newer; this machine has {driver}")
  return {"torch_spec": torch_spec, "torch_index": req["torch_index"][cuda.group(1)]}


def _arch(vendor) -> str:
  if not vendor.ggml_arch:
    return ""
  argv, pattern = vendor.ggml_arch
  m = re.search(pattern, subprocess.run(list(argv), capture_output=True, text=True, timeout=30).stdout)
  if not m:
    raise CannotInstall(f"{argv[0]} did not say this GPU's architecture")
  return "".join(m.groups())


def llama_toolchain(spec:dict[str, Any], vendor) -> tuple[dict[str, str], dict[str, Any] | None]:
  if not vendor.ggml_cmake:
    raise CannotInstall(f"BoltBeam has no llama.cpp build recipe for {vendor.vendor} GPUs (target/vendors.py ggml_cmake)")
  env = {}
  if vendor.toolkit and (tool := toolkits.tool(vendor.toolkit.tools[0], shutil.which)):  # cmake finds the compiler on PATH
    env["PATH"] = os.pathsep.join([str(pathlib.Path(tool).parent), os.environ.get("PATH", "")])
  judged = compilers.judge(vendor)  # a compiler known to build wrong code is refused before anything is built
  if judged and judged["state"] == "bad":
    raise CannotInstall(f"{judged['label']} ({compilers.words(judged['parts'])}): {judged['why']}. To fix: {judged['fix']}")
  if lack := missing_headers(spec, vendor, judged):
    raise CannotInstall(lack)
  return env, judged


def llama_cmake(spec:dict[str, Any], src:pathlib.Path, build:pathlib.Path, vendor, log:pathlib.Path, fill:dict[str, Any],
                *, run:Callable[..., str] | None = None, toolchain=None) -> dict[str, Any] | None:
  """One configure/build phase shared by release/mod builds and reviewed local source builds."""
  env, judged = toolchain if toolchain is not None else llama_toolchain(spec, vendor)
  run = run or sh
  flags = [f.format(arch=fill.get("arch") or _arch(vendor)) if "{arch}" in f else f for f in vendor.ggml_cmake]
  _fresh_cache(build, (judged or {}).get("cmake", ()), log)
  run(["cmake", "-S", str(src), "-B", str(build), *spec["cmake"], *flags, *fill.get("cmake", ()), *(judged or {}).get("cmake", ())], log, env=env)
  run(["cmake", "--build", str(build), "--config", "Release", "--parallel", str(fill.get("jobs") or os.cpu_count() or 1),
      "--target", *spec["targets"]], log, env=env)
  return judged


def _llama(spec:dict[str, Any], version:str, folder:pathlib.Path, vendor, log:pathlib.Path, fill:dict[str, Any]) -> dict[str, Any]:
  toolchain = llama_toolchain(spec, vendor)
  src, build = folder / "src", folder / "build"
  if not (src / ".git").is_dir():
    sh(["git", "clone", *spec["clone"], "--branch", spec["ref"].format(version=version), spec["repo"], str(src)], log)
  judged = llama_cmake(spec, src, build, vendor, log, fill, toolchain=toolchain)
  return _checked(folder, vendor, judged, fill)

def missing_headers(spec:dict[str, Any], vendor, judged:dict[str, Any] | None) -> str | None:
  """Why the toolkit cannot build this engine: a header the engine includes (install row toolkit_headers) that the
  judged compiler's toolkit does not hold (its include/ or targets/*/include/), naming the package that ships it; None: all there.
  Never taken from another folder: a header from no package is a change no record can name."""
  need = (spec.get("toolkit_headers") or {}).get(getattr(vendor.toolkit, "name", None) if vendor and vendor.toolkit else None) or []
  nvcc = next(iter((judged or {}).get("parts", {}).values()), {}).get("path")
  if not need or not nvcc:
    return None
  top = pathlib.Path(nvcc).resolve().parent.parent
  ver = next((p.get("version") for p in judged["parts"].values() if p.get("version")), "") or ""
  major, minor = (ver.split(".") + ["?", "?"])[:2]
  dirs = [d for d in [top / "include", *top.glob("targets/*/include")] if d.is_dir()]
  lack = [h for h in need if dirs and not any((d / h["file"]).is_file() for d in dirs)]  # no include folder: not a toolkit read here
  return "; ".join(f"the toolkit in {top} has no {h['file']} ({h['why']}): install {h['package'].format(major=major, minor=minor)}"
                   for h in lack) or None


def _fresh_cache(build:pathlib.Path, pins:Any, log:pathlib.Path) -> None:
  """A build folder configured with another compiler than the one pinned is removed first (every object is rebuilt anyway).
  cmake would delete its cache itself mid-configure and lose the other flags; a cache-only removal still failed on what that
  left in the folder (measured: rebuilds from 13.5 to 13.2.86, the UI assets step, doctor-cuda-20261123)."""
  cache = build / "CMakeCache.txt"
  text = cache.read_text(errors="replace") if cache.is_file() else ""
  for pin in pins:
    var, _, want = pin[2:].partition("=")
    got = re.search(rf"^{re.escape(var)}:[A-Z]+=(.*)$", text, re.M)
    if got and got.group(1) != want:
      with log.open("a") as f:
        f.write(f"# {var} was {got.group(1)}, now {want}: the build folder is removed and built anew\n")
      shutil.rmtree(build)
      return


def _checked(folder:pathlib.Path, vendor, judged:dict[str, Any] | None, fill:dict[str, Any]) -> dict[str, Any]:
  """The engine's own check on what was built (workflow/build_check), kept on the build record; a failing one refuses the
  build with the compiler it was made with and the fix."""
  from boltbeam.workflow import build_check
  if fill.get("no_build_check"):  # mods apply --no-build-check: the GPU check runs later, through doctor --check (said on the record)
    return {"compiler": {k: judged[k] for k in ("toolkit", "parts", "state")} if judged else None,
            "build_check": {"state": "not checked", "why": "mods apply --no-build-check: `boltbeam doctor --check --build <name>` runs it on the GPU"}}
  res = build_check.run("llama.cpp", folder, vendor.ggml_backend, fill.get("formats"))
  if res["state"] == "fail":
    how = f"{judged['label']} {compilers.words(judged['parts'])}" if judged else "this compiler"
    fix = (judged.get("fix") or compilers.table()["toolkits"][judged["toolkit"]]["fix_unknown"]) if judged else "build with another compiler version"
    raise CannotInstall(f"the build computes wrong on this GPU ({build_check.words(res)}); it was built with {how}. To fix: {fix}")
  return {"compiler": {k: judged[k] for k in ("toolkit", "parts", "state")} if judged else None, "build_check": res}


def _venv(spec:dict[str, Any], version:str, folder:pathlib.Path, vendor, log:pathlib.Path, fill:dict[str, str]) -> None:
  from boltbeam.collectors import toolchain
  driver = toolchain.driver_version(vendor.vendor)
  major = int(driver.split(".")[0]) if driver and driver.split(".")[0].isdigit() else None
  venv = folder / "venv"
  py = str(venv / "bin" / "python")
  if not pathlib.Path(py).is_file():
    sh([sys.executable, "-m", "venv", str(venv)], log)
  steps = [list(s) for s in spec["steps"]]
  if (older := spec.get("older_driver")) and major is not None and major < older[0]:
    steps[-1] += older[1]
  steps[-1] += (spec.get("index") or {}).get(vendor.backend, [])  # the backend's own wheels (vLLM's ROCm builds)
  for step in steps:
    fill = {**fill, "version": version}
    if any("{torch}" in a for a in step):
      fill["torch"] = sh([py, "-c", "import torch; print(torch.__version__)"], log).strip()
    sh([py, "-m", "pip", "install", "-q", "--no-cache-dir", *[a.format(**fill) for a in step]], log)
  sh([py, "-c", spec["check"]], log)


def _archive(spec:dict[str, Any], version:str, folder:pathlib.Path, vendor, log:pathlib.Path, fill:dict[str, str]) -> None:
  import urllib.request
  where = f"{platform.system().lower()}-{platform.machine().lower()}"
  asset = spec["assets"].get(where)
  if asset is None:
    raise CannotInstall(f"no release archive for {where} in data/engine_releases.json")
  folder.mkdir(parents=True, exist_ok=True)
  with urllib.request.urlopen(spec["url"].format(version=version, asset=asset), timeout=60) as got, (folder / asset).open("wb") as f:
    shutil.copyfileobj(got, f)
  sh(["tar", "-xf", str(folder / asset), "-C", str(folder)], log)
  (folder / asset).unlink()


INSTALL = {"llama": _llama, "venv": _venv, "archive": _archive}


def install(engine:str, version:str, folder:pathlib.Path, vendor, fill:dict[str, Any] | None = None) -> dict[str, Any]:
  """One release into its own folder (a rerun after a failure reuses what it finished), marked as BoltBeam's; the
  build record: version, commit, folder, and the path each env var selects."""
  r = eb.row(engine)
  log = folder / "install.log"
  folder.mkdir(parents=True, exist_ok=True)
  (folder / eb.MARK).write_text(f"{engine} {version}\n")
  extra = INSTALL[r["install"]["kind"]](r["install"], version, folder, vendor, log, fill or {}) or {}
  paths = {}
  for var, rel in r["paths"].items():
    got = next((folder / p for p in ([rel] if isinstance(rel, str) else rel) if (folder / p).exists()), None)
    if got is not None:
      paths[var] = str(got)
  if r["version"]["from"] not in paths:
    raise RuntimeError(f"{engine} {version} installed, but {r['paths'][r['version']['from']]} is not in {folder} (log {log})")
  return {"version": version, "commit": probe(engine, paths[r["version"]["from"]])["commit"], "folder": str(folder),
          "paths": paths, "installed_at": eb.now(), **extra}


def prune(state:dict[str, Any], engine:str, rm:Callable[[str], None] = shutil.rmtree) -> list[dict[str, Any]]:
  """After a comparison that succeeded: delete the builds older than the previous one that BoltBeam installed, each
  recorded under deleted; a build that is not BoltBeam's stays in older with the reason (engine_builds.deletable)."""
  e = eb.entry(state, engine)
  keep, gone = [], []
  named = {os.path.realpath(b["folder"]) for k in eb.NAMED for b in e.get(k) or [] if b.get("folder")}
  for b in e.get("older") or []:
    if why := ("a named build (builds list) uses this folder" if b.get("folder") and os.path.realpath(b["folder"]) in named
               else eb.deletable(b, state.get("root"))):
      keep.append({**b, "kept": why})
      continue
    rm(b["folder"])
    gone.append({"version": b.get("version"), "folder": b["folder"], "at": eb.now()})
  e["older"] = keep
  e.setdefault("deleted", []).extend(gone)
  return gone


def look(state:dict[str, Any], engine:str, read:Callable[[str], Any] | None = None) -> dict[str, Any]:
  """Upstream's newest release into the machine's state, asked at most once per engine_latest_max_age_h."""
  e = eb.entry(state, engine)
  if not eb.fresh(e.get("checked")):
    got = eb.check(engine, read)
    e["checked"] = {k: got[k] for k in ("latest", "commit", "checked_at", "source", "error")}
  return e["checked"]


def latest(engines:list[str], read:Callable[[str], Any] | None = None,
           seed:Callable[[str], dict | None] = here, say:Callable[[str], None] = lambda w: print(w, file=sys.stderr)) -> list[dict[str, Any]]:
  """`engines --latest`, the TUI's look after the engine scan: each engine's standing (engine_builds.standing) after
  a look at upstream when the last one is stale. Nothing is installed; a build here that no update recorded is read
  (seed) for its version only, not recorded. A recorded build not on disk is said (engine_builds.usable), never changed."""
  state = eb.load()
  stale = [e for e in engines if not eb.fresh(eb.entry(state, e).get("checked"))]
  for engine in engines:
    eb.usable(state, engine, lambda w: say(f"engines {w}"), record=False)  # said, the record left as it is
    look(state, engine, read)
  if stale:  # only a new look at upstream is written; nothing else changes here
    eb.save(state)
  return [eb.standing(e, state, None if eb.entry(state, e).get("current") else seed(e)) for e in engines]


def update(engines:list[str], *, backend:str, root:pathlib.Path | None = None, say:Callable[[str], None] = print,
           read:Callable[[str], Any] | None = None, seed:Callable[[str], dict | None] = here,
           put:Callable[..., dict[str, Any]] = install, fit:Callable[..., dict[str, str]] = fits) -> list[dict[str, Any]]:
  """Look, seed, check the fit and install, per engine; the machine's state is saved after each. One row per engine:
  action (could_not_check, up_to_date, waiting, installed, not_compatible, not_installed) and words."""
  from boltbeam.target import vendors
  vendor = vendors.for_backend(backend)
  state = eb.load()
  root = pathlib.Path(root or state.get("root") or eb.state_file().with_name("engines")).expanduser()
  state["root"] = str(root)
  out = []
  for engine in engines:
    eb.usable(state, engine, lambda w: say(f"engines {w}"))
    e, got = eb.entry(state, engine), look(state, engine, read)
    if not e.get("current") and (found := seed(engine)):
      e["current"] = found
    cur, pend, latest, st = e.get("current"), e.get("pending"), got["latest"], eb.standing(engine, state)["state"]
    if st == "unknown":
      row = {"action": "could_not_check", "words": f"could not check upstream ({got['error']}); nothing installed"}
    elif st == "waiting":
      row = {"action": "waiting", "words": f"{pend['version']} is installed and waits for its one comparison with "
                                           f"{(cur or {}).get('version')} (the next --analyze run)"}
    elif st == "up_to_date":
      row = {"action": "up_to_date", "words": f"{cur['version']} is the latest release"}
    else:
      try:
        fill = fit(engine, latest, vendor, read)
        say(f"engines {engine}: installing {latest} into {root / engine / latest}")
        which = eb.installed(state, engine, put(engine, latest, root / engine / latest, vendor, fill))
        row = {"action": "installed", "words": f"{latest} installed as {which}" + (
          f"; the next --analyze run compares it once with {cur.get('version') or 'the build here'}" if which == "pending" else "")}
      except NotCompatible as exc:
        row = {"action": "not_compatible", "words": f"{latest} not compatible here: {exc}; current stays"}
      except (CannotInstall, RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        row = {"action": "not_installed", "words": f"{latest} not installed: {exc}"}
      if row["action"] != "installed":
        e["not_installed"] = {"version": latest, "reason": row["words"], "at": eb.now()}
    eb.save(state)
    say(f"engines {engine}: {row['words']}")
    out.append({"engine": engine, "latest": latest, "checked_at": got["checked_at"], **row,
                "current": (e.get("current") or {}).get("version"), "pending": (e.get("pending") or {}).get("version")})
  return out
