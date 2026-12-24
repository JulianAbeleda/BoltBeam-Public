"""Which build of each engine runs on this machine, and whether it was upstream's newest: the "current" build.

Two ideas, kept apart. The pin (data/engine_pins.json) is the audited reference and moves only by a justified
engine-upgrade audit (docs/engine-upgrade-audit.md). The current build is per machine: what runs use by default. It
lives in ~/.boltbeam/builds.json (beside the engine scan, engine_scan.engines_file), never in the repo.

    engine row     current {version, commit, folder, paths}   the build runs use
                   pending                                    a newer build installed beside it, not yet compared
                   previous                                   the build current replaced; kept
                   older [...]                                builds before previous; BoltBeam's own are deleted
                                                              after the next comparison that succeeds (deleted [...])
                   checked {latest, commit, checked_at, error} the last look at upstream (data/engine_releases.json)
                   not_installed {version, reason, at}        a release this machine did not install, and why
                   comparisons [...]                          each one-time comparison that moved current
                   missing [...]                              a current or pending build whose folder is gone (usable)

A build BoltBeam found already on the machine has folder None: it is the user's, recorded and never deleted. Only
releases count (no rc, dev, alpha, beta, local or GitHub-prerelease builds). Only `screen engines --update`
(workflow/engine_update.py) installs, sets pending and deletes. The pipeline reads current; on its first --analyze run
after a new build it runs the previous build once, compares the two (workflow/diff) and calls compared(). An env var
the user set always wins over current (as over PATH and the engine scan); no comparison is made with it.
"""
from __future__ import annotations

from boltbeam.core.canonical import sha256_file as _sha256

import contextlib
import datetime as _dt
import json
import os
import pathlib
import re
import shutil
from typing import Any, Callable, Iterator

from boltbeam.vocab import SCHEMA_ENGINE_BUILDS as SCHEMA

TABLE = pathlib.Path(__file__).resolve().parent.parent / "data" / "engine_releases.json"
UPGRADE_FILE = "engine_upgrade.json"  # the one-time comparison, saved in the new build's run
MARK = ".boltbeam-build"  # written into every folder BoltBeam installs; nothing without it is ever deleted
_PRE = {"dev": 0, "a": 1, "b": 2, "rc": 3}


def rows() -> dict[str, dict[str, Any]]:
  return json.loads(TABLE.read_text())["engines"]


def rows_for(backend:str | None) -> list[str]:
  """The engines this machine's GPU can run: a release row whose install names its backends lists this one (TensorRT-LLM
  is CUDA's only); every engine when the backend is unknown."""
  return [e for e, r in rows().items() if not backend or backend in (r.get("install") or {}).get("backends", [backend])]


def row(engine:str) -> dict[str, Any]:
  got = rows().get(engine)
  if got is None:
    raise ValueError(f"{engine} has no upstream release source in {TABLE.name}; one of {', '.join(rows())}")
  return got


# --- versions ------------------------------------------------------------------------------------------------------

def version_key(version:str | None) -> tuple | None:
  """An ordering key for a release version, or None for one this does not read (a dev build's "0.6.0-dev", a local
  "+cu130" build): 0.33.0, v0.9.0, 1.3.0rc29, 0.9.0.1, 0.8.5.post1; a pre-release sorts below its release."""
  m = re.fullmatch(r"v?(\d+(?:\.\d+)*)(?:\.?(dev|a|b|rc)(\d+))?(?:\.post(\d+))?", str(version or "").strip())
  if not m:
    return None
  nums = tuple(int(x) for x in m.group(1).split("."))
  pre = (_PRE[m.group(2)], int(m.group(3))) if m.group(2) else (9, 0)
  return (*nums, *(0,) * (6 - len(nums)), *pre, int(m.group(4) or 0))


def stable(version:str) -> bool:
  """A release: no rc, dev, alpha or beta, no local build. A .postN fix of a release is a release (PEP 440)."""
  key = version_key(version)
  return key is not None and key[6] == 9


def candidates(r:dict[str, Any], payload:Any) -> list[str]:
  """The versions an upstream answer names, before the stable filter. GitHub: no draft or prerelease (llama.cpp's
  daily bNNNNN builds are prereleases). PyPI: each release with a file not yanked."""
  if r["source"] == "github":
    out = []
    for rel in payload if isinstance(payload, list) else [payload]:
      m = None if rel.get("draft") or rel.get("prerelease") else re.fullmatch(r["tag"], str(rel.get("tag_name") or ""))
      out += [m.group(1)] if m else []
    return out
  if r["source"] == "pypi":
    return [v for v, files in (payload.get("releases") or {}).items() if any(not f.get("yanked") for f in files)]
  if r["source"] == "simple":
    return re.findall(rf">{re.escape(r['dist'])}-([^-<]+?)(?:-[^<]*\.whl|\.tar\.gz)<", str(payload))
  raise ValueError(f"unknown release source {r['source']!r} in {TABLE.name}")


def newest(r:dict[str, Any], payload:Any) -> str | None:
  """The newest release upstream names; None when it names none."""
  got = [v for v in candidates(r, payload) if stable(v)]
  return max(got, key=version_key) if got else None


def newer(a:str | None, b:str | None) -> bool | None:
  """Is a newer than b; None when either is not a release version (unknown is not an answer)."""
  ka, kb = version_key(a), version_key(b)
  return None if ka is None or kb is None else ka > kb


def satisfies(version:str, spec:str) -> bool | None:
  """Does a version meet a requirement such as ">=3.10,<4" or "<=2.10.0a0,>=2.9.1"; None when it cannot be read."""
  import operator
  ops = {">=": operator.ge, "<=": operator.le, "==": operator.eq, "!=": operator.ne, ">": operator.gt, "<": operator.lt, "~=": operator.ge}
  have = version_key(version.split("+")[0])
  for clause in filter(None, (c.strip() for c in spec.split(","))):
    m = re.fullmatch(r"(>=|<=|==|!=|~=|>|<)\s*([\w.]+)", clause)
    want = version_key(m.group(2)) if m else None
    if have is None or want is None:
      return None
    if not ops[m.group(1)](have, want):
      return False
  return True


def requirement(requires_dist:list[str] | None, name:str) -> str | None:
  """The version constraint a package's metadata puts on one dependency ("torch<=2.10.0a0,>=2.9.1" -> the part after
  the name); None when it names none."""
  for req in requires_dist or []:
    if m := re.match(rf"{re.escape(name)}(?![\w.-])\s*(?:\[[^\]]*\])?\s*\(?([<>=!~][^;)]*)", req.strip()):
      return m.group(1).strip()
  return None


def wheels(index:str, dist:str, version:str) -> list[tuple[str, str]]:
  """(python tag, platform) of each wheel a PEP 503 index page lists for that version."""
  return re.findall(rf">{re.escape(dist)}-{re.escape(version)}-(cp\d+)-[^-<]+-([^<]+?)\.whl<", index)


def check(engine:str, read:Callable[[str], Any] | None = None) -> dict[str, Any]:
  """Upstream's newest release, with the source, time and (GitHub) its commit; a failed read is "could not check"."""
  from boltbeam.collectors import providers
  r = row(engine)
  out = {"engine": engine, "source": r["url"], "checked_at": now(), "latest": None, "commit": None, "error": None}
  try:
    payload = (read or providers.upstream)(r["url"])
    out["latest"] = newest(r, payload)
    sha = str(payload.get("target_commitish") or "") if isinstance(payload, dict) else ""
    out["commit"] = sha if re.fullmatch(r"[0-9a-f]{40}", sha) else None
    if out["latest"] is None:
      out["error"] = "upstream named no stable release"
  except providers.upstream_errors() as exc:
    out["error"] = f"{type(exc).__name__}: {exc}"
  return out


def fresh(checked:dict[str, Any] | None) -> bool:
  """A check younger than the policy's engine_latest_max_age_h that read a release: upstream is not asked again."""
  from boltbeam.core.policy import value
  at = (checked or {}).get("checked_at")
  if not at or not checked.get("latest") or checked.get("error"):
    return False
  age = _dt.datetime.now(_dt.timezone.utc) - _dt.datetime.fromisoformat(at.replace("Z", "+00:00"))
  return age.total_seconds() / 3600 <= value("engine_latest_max_age_h")


def now() -> str:
  return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- the machine's state --------------------------------------------------------------------------------------------

def state_file() -> pathlib.Path:
  from boltbeam.collectors import engine_scan
  return engine_scan.engines_file().with_name("builds.json")


def load() -> dict[str, Any]:
  try:
    data = json.loads(state_file().read_text())
  except (OSError, ValueError):
    data = {}
  return data if isinstance(data, dict) and data.get("schema") == SCHEMA else {"schema": SCHEMA, "engines": {}}


def save(state:dict[str, Any]) -> pathlib.Path:
  path = state_file()
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(path.name + f".{os.getpid()}.tmp")  # whole or not at all: a reader never sees half a file
  tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
  os.replace(tmp, path)
  return path


def entry(state:dict[str, Any], engine:str) -> dict[str, Any]:
  return state.setdefault("engines", {}).setdefault(engine, {})


def installed(state:dict[str, Any], engine:str, build:dict[str, Any]) -> str:
  """A build is on the machine: current when there is none to compare it with, else pending (a pending build it
  replaces, never compared, joins older). Returns which."""
  e = entry(state, engine)
  e.pop("not_installed", None)
  if not e.get("current"):
    e["current"] = build
    return "current"
  if newer(build.get("version"), e["current"].get("version")) is False:
    raise ValueError(f"{engine} {build.get('version')} is not newer than the current {e['current'].get('version')}")
  if e.get("pending"):
    e.setdefault("older", []).append(e["pending"])
  e["pending"] = build
  return "pending"


def compared(state:dict[str, Any], engine:str, record:dict[str, Any]) -> dict[str, Any]:
  """The one-time comparison is saved: pending becomes current, current becomes previous, previous joins older."""
  e = entry(state, engine)
  if not e.get("pending"):
    raise ValueError(f"{engine} has no pending build to make current")
  e.setdefault("comparisons", []).append({**record, "before": e["current"].get("version"),
                                          "after": e["pending"]["version"], "at": now()})
  if e.get("previous"):
    e.setdefault("older", []).append(e["previous"])
  e["previous"], e["current"], e["pending"] = e["current"], e["pending"], None
  return e


def _absent(build:dict[str, Any]) -> list[str]:
  return [p for p in [build.get("folder"), *(build.get("paths") or {}).values()] if p and not os.path.exists(p)]


def usable(state:dict[str, Any], engine:str, say:Callable[[str], None], *, record:bool = True) -> dict[str, Any]:
  """The current and pending builds a run may be handed, each checked on disk: one with a recorded folder or path not
  there is never handed to a run, and is said. Gone (the parent folder is here and listable, the build is not): moved
  to `missing`. Unreachable (the parent is not there either: a drive not mounted): the record is kept. A `missing`
  build whose paths are back returns to its empty slot. previous and older are left alone (deletable refuses a folder
  that is not there). record=False changes nothing (engines --latest). {current, pending, changed}."""
  e, out = entry(state, engine), {"changed": False}
  for m in list(e.get("missing") or []):
    if record and not e.get(m["was"]) and not _absent(m):
      e["missing"].remove(m)
      e[m["was"]], out["changed"] = {k: v for k, v in m.items() if k not in ("was", "gone", "at")}, True
      say(f"{engine} {m.get('version')} is back ({m['gone'][0]}): {m['was']} again")
  for slot in ("current", "pending"):
    b = out[slot] = e.get(slot)
    if b and (absent := _absent(b)):
      up = pathlib.Path(absent[0]).parent
      gone, out[slot] = up.is_dir() and os.access(up, os.R_OK | os.X_OK), None  # its folder is here and listable
      if gone and record:
        e.setdefault("missing", []).append({**b, "was": slot, "gone": absent, "at": now()})
        e[slot], out["changed"] = None, True
      say(f"{engine} {b.get('version')} ({slot}): {absent[0]} " + (
        "is gone, its folder is here without it: moved to missing in builds.json, not used" if gone else
        f"cannot be reached ({up} is not there: a drive not mounted?): kept, not used"))
  return out


def deletable(build:dict[str, Any], root:str | None) -> str | None:
  """Why this older build must stay, or None when BoltBeam made it and may delete it: a folder it recorded, inside
  its builds root, holding its mark. A build found on the machine (folder None) is the user's."""
  folder = build.get("folder")
  if not folder:
    return "found on this machine, not installed by BoltBeam"
  p, base = pathlib.Path(folder).resolve(), pathlib.Path(root or "/nonexistent").resolve()
  if base not in p.parents or not (p / MARK).is_file():
    return f"{folder} is not a folder BoltBeam installed under {base}"
  return None


@contextlib.contextmanager
def using(build:dict[str, Any] | None) -> Iterator[list[str]]:
  """An engine with no `select` row (one path var each: vLLM's python, ollama): run with this build's vars set unless
  the user set them; yields the user's. llama.cpp goes through selected() and pinned() instead."""
  env, paths = os.environ, (build or {}).get("paths") or {}
  sets, theirs = {k: v for k, v in paths.items() if not env.get(k)}, sorted(k for k in paths if env.get(k))
  try:
    os.environ.update(sets)
    yield theirs
  finally:
    for k in sets:
      os.environ.pop(k, None)


# --- the selected build: one resolver for every command, the run and every launch ------------------------------------

from boltbeam.core.refused import Refused  # noqa: E402


class NotSelected(Refused, ValueError):
  """Two selectors name different builds, a named program is not there, several builds and none named, or the library
  path holds another build: refused in plain words before anything starts, never substituted."""


class Absent(NotSelected):
  """An engine variable names a program that is not there: that program is absent (find() says None), never another's."""


def select_row(engine:str) -> dict[str, Any] | None:
  """The engine's `select` row (engine_releases.json): its program and source vars, the build mark, its libraries; None
  for an engine without one (its identity is unknown and it runs as before)."""
  return (rows().get(engine) or {}).get("select")


def _w(key:str, **kw) -> str:
  from boltbeam.report import plain
  return plain.words()["builds"][key].format(**kw)


def _bin(sel:dict[str, Any], path:str | os.PathLike) -> pathlib.Path:
  """The folder holding a build's programs: a program's own folder; for a folder, itself, its bin/ or its build/bin/."""
  p = pathlib.Path(path).expanduser().resolve()
  if not p.is_dir():
    return p.parent
  return next((c for c in (p, p / "bin", p / "build" / "bin") if any((c / n).is_file() for n in sel["programs"].values())), p)


def _root(sel:dict[str, Any], bin_:pathlib.Path) -> pathlib.Path:
  """The build root: the folder holding the mark (CMakeCache.txt) among the programs' folder and its parent; else the
  parent of a bin/ folder, else the programs' folder."""
  return next((c for c in (bin_, bin_.parent) if (c / sel["mark"]).is_file()), bin_.parent if bin_.name == "bin" else bin_)


def _source(sel:dict[str, Any], root:pathlib.Path) -> pathlib.Path | None:
  try:
    text = (root / sel["mark"]).read_text(errors="replace")
  except OSError:
    return None
  m = re.search(sel["source_line"], text, re.M)
  return pathlib.Path(m.group(1).strip()) / sel["source"]["under"] if m else None


NAMED = ("modded", "external", "source_built", "kept")  # named mods, external, reviewed source-built and kept records


def source_built_record(engine:str, given:str | None, state:dict[str, Any] | None = None) -> dict[str, Any] | None:
  """A source-built record by its unambiguous name, root, or actual program; never a guessed parent."""
  if not given:
    return None
  real = os.path.realpath(os.path.expanduser(given))
  matches = []
  for record in entry(load() if state is None else state, engine).get("source_built") or []:
    paths = [record.get("folder"), record.get("root"), *(record.get("paths") or {}).values()]
    if given in (record.get("key"), record.get("name")) or real in {os.path.realpath(p) for p in paths if p}:
      matches.append(record)
  if len(matches) > 1:
    raise NotSelected(f"ambiguous source-built record for {given}")
  return matches[0] if matches else None


def source_root(engine:str, program:str | os.PathLike) -> pathlib.Path | None:
  """The source tree a program's build was configured from (the build mark's source line, e.g. CMake's home directory):
  the tree an engine's source paths are relative to, not role time's `under` folder; None when unread."""
  sel = select_row(engine)
  if sel is None:
    return None
  src = _source(sel, _root(sel, _bin(sel, program)))
  if src is None:
    return None
  under = pathlib.PurePath(sel["source"]["under"])
  return pathlib.Path(*src.parts[:len(src.parts) - len(under.parts)]) if src.parts[-len(under.parts):] == under.parts else None


def _records(state:dict[str, Any], engine:str) -> list[dict[str, Any]]:
  e = entry(state, engine)
  return [b for b in (e.get("current"), e.get("pending"), e.get("previous"), *(e.get("older") or []),
                      *(b for k in NAMED for b in e.get(k) or [])) if b]


def name_of(rec:dict[str, Any]) -> str | None:
  """A record's name: the one `mods apply --name` or `builds add` gave, else its key, else its version."""
  return rec.get("name") or rec.get("key") or rec.get("version")


def configure(engine:str, root:str | os.PathLike | None) -> dict[str, Any]:
  """The configure settings that change the code built, read by the engine's adapter (select row configure, configure_files:
  llama.cpp's CMakeCache.txt lines and the CUDA compiler version cmake found); {"settings": None, "why": ...} when unread."""
  import glob
  sel = select_row(engine)
  if sel is None or not sel.get("configure"):
    return {"settings": None, "why": f"no configure reader for {engine} (engine_releases.json select configure)"}
  try:
    text = (pathlib.Path(root) / sel["mark"]).read_text(errors="replace") if root else ""
  except OSError:
    text = ""
  if not text:
    return {"settings": None, "why": f"no {sel['mark']} in {root}"}
  out = {m.group(1): m.group(2) for m in re.finditer(sel["configure"], text, re.M)}
  for f in sel.get("configure_files") or []:
    for path in sorted(glob.glob(str(pathlib.Path(root) / f["glob"]))):
      try:
        out.update({m.group(1): m.group(2) for m in re.finditer(f["pattern"], pathlib.Path(path).read_text(errors="replace"), re.M)})
      except OSError:
        continue
  return {"settings": dict(sorted(out.items())), "file": str(pathlib.Path(root) / sel["mark"])}


def _record_bin(sel:dict[str, Any], rec:dict[str, Any]) -> pathlib.Path | None:
  paths = rec.get("paths") or {}
  got = next((paths[v] for v in sel["programs"] if paths.get(v) and os.path.isfile(paths[v])), None) or rec.get("folder")
  return _bin(sel, got) if got and os.path.exists(got) else None


def _library_dirs(sel:dict[str, Any], value:str | None) -> list[pathlib.Path]:
  """The folders in a library path that hold the engine's libraries."""
  out = []
  for d in filter(None, (value or "").split(os.pathsep)):
    p = pathlib.Path(d).expanduser()
    try:
      if p.is_dir() and any(re.match(sel["libraries"], f.name) for f in p.iterdir()):
        out.append(p.resolve())
    except OSError:
      continue
  return out


def library_var(sel:dict[str, Any]) -> str:
  import sys
  return sel["library_env"].get(sys.platform, sel["library_env"]["linux"])


def retired(engine:str, rec:dict[str, Any] | None) -> dict[str, Any] | None:
  """The mods index's retirement row (the index BoltBeam ships, data/ie_mods_index.json retired.versions) of the series
  this build record is, by version or base commit; None when it is not retired."""
  if not rec:
    return None
  try:
    rows_ = json.loads((TABLE.parent / "ie_mods_index.json").read_text()).get("retired", {}).get("versions") or []
  except (OSError, ValueError):
    return None
  have = [c for c in (rec.get("commit"), rec.get("base_commit")) if c]
  return next((r for r in rows_ if r.get("engine") == engine and (r.get("version") == rec.get("version")
               or any(_same(c, (r.get("base") or {}).get("commit")) for c in have))), None)


def selected(engine:str, given:str | dict[str, Any] | None = None, env:dict[str, str] | None = None,
             state:dict[str, Any] | None = None) -> dict[str, Any]:
  """THE build a command uses, and how it was chosen. Order: --build (given: a program, a folder, a builds.json key or a
  record); then the engine's program and source env vars (each a choice, as a flag is); then builds.json current; then,
  only when nothing names a build, PATH and then the engine scan, said as "not chosen" (several there: refused). Every
  selector must name one build root, else NotSelected names each (current is a default, not a selector: an explicit
  choice beats it). A library path holding another build's libraries is refused. Programs come from the build's own
  folder only: one it lacks is None, never looked up elsewhere. An engine with no `select` row: {"unknown": True}."""
  from boltbeam.collectors import engine_saved
  sel = select_row(engine)
  if sel is None:
    return {"engine": engine, "unknown": True}
  env = os.environ if env is None else env
  state = load() if state is None else state
  named:list[tuple[str, pathlib.Path]] = []   # (selector, programs' folder)
  if isinstance(given, dict):
    if (b := _record_bin(sel, given)) is None:
      raise NotSelected(_w("absent", by="the build record", path=given.get("folder")))
    named.append((f"the build {name_of(given)}", b))
  elif given:
    rec = next((r for r in _records(state, engine) if given in (r.get("name"), r.get("key"), r.get("version"))), None)
    if rec is not None and (b := _record_bin(sel, rec)) is None:
      raise NotSelected(_w("absent", by=f"--build {given}", path=rec.get("folder")))
    if rec is not None:
      named.append((f"--build {given}", b))
    elif os.path.exists(os.path.expanduser(given)):
      named.append((f"--build {given}", _bin(sel, given)))
    else:
      raise NotSelected(_w("given_unknown", given=given, engine=engine))
  for var in sel["programs"]:
    if env.get(var):
      if not os.path.isfile(os.path.expanduser(env[var])):
        raise Absent(_w("absent", by=f"${var}", path=env[var]))
      named.append((f"${var}", _bin(sel, env[var])))
  roots = {}
  for by, b in named:
    roots.setdefault(_root(sel, b), []).append((by, b))
  if len(roots) > 1:
    raise NotSelected(_w("disagree", engine=engine, pairs="; ".join(f"{by} -> {_name(sel, state, engine, r)} ({r})" for r, bys in roots.items() for by, _ in bys)))
  cur = entry(state, engine).get("current")
  src_var = sel["source"]["env"]
  out:dict[str, Any] = {"engine": engine, "current": None}
  if cur:
    out["current"] = {"name": name_of(cur), "retired": retired(engine, cur)}
  if named:
    out.update(how="chosen", by=[by for by, _ in named], bin=named[0][1])
  elif cur and (b := _record_bin(sel, cur)) is not None:
    out.update(how="current", by=["current"], bin=b)
  else:
    for how, look in (("path", lambda n, v: shutil.which(n, path=env.get("PATH"))), ("scan", lambda n, v: engine_saved.saved(v))):
      hits = {}
      for var, name in sel["programs"].items():
        if p := look(name, var):
          b = _bin(sel, p)
          hits.setdefault(_root(sel, b), b)
      if len(hits) > 1:
        raise NotSelected(_w("several", engine=engine, where="PATH" if how == "path" else "the engine scan",
                             builds=", ".join(map(str, hits))))
      if hits:
        out.update(how=how, by=[how], bin=next(iter(hits.values())))
        break
    else:  # no build anywhere: a source var alone still names role time's source (region-time --source)
      out.update(how="source_only", by=[f"${src_var}"], bin=None) if env.get(src_var) else out.update(how="none", by=[], bin=None)
  b = out.pop("bin")
  root = _root(sel, b) if b else None
  out.update(root=str(root) if root else None, bin=str(b) if b else None,
             name=_name(sel, state, engine, root) if root else None,
             programs={var: (str(b / n) if b and (b / n).is_file() else None) for var, n in sel["programs"].items()})
  for var in sel["programs"]:   # a program var names its own file (a wrapper's name may differ): that file is the program
    if env.get(var) and root:
      out["programs"][var] = str(pathlib.Path(env[var]).expanduser().absolute())
  src = _source(sel, root) if root else None
  out["source"] = str(src) if src and src.is_dir() else None
  if env.get(src_var):
    given_src = pathlib.Path(env[src_var]).expanduser().resolve()
    if out["how"] == "source_only":
      out["source"] = str(given_src)
    elif src is None:
      raise NotSelected(_w("source_unknown", var=src_var, path=env[src_var], name=out["name"], mark=sel["mark"], root=root))
    elif given_src != src.resolve():
      raise NotSelected(_w("source_differs", var=src_var, path=env[src_var], name=out["name"], have=src, mark=sel["mark"]))
  lib = library_var(sel)
  if b:
    for d in _library_dirs(sel, env.get(lib)):  # a folder inside the selected build (its bin, an install's lib/) is its own
      if d != b.resolve() and d != root and root not in d.parents:
        raise NotSelected(_w("library", var=lib, folder=d, other=_name(sel, state, engine, _root(sel, d)), name=out["name"], bin=b))
  return out


def _name(sel:dict[str, Any], state:dict[str, Any], engine:str, root:pathlib.Path) -> str:
  """A build's name: its builds.json key or version when a record is this build, else its folder's name."""
  for rec in _records(state, engine):
    if (b := _record_bin(sel, rec)) is not None and _root(sel, b) == root:
      return str(name_of(rec))
  return root.parent.name if root.name == "build" else root.name


def program(engine:str, var:str, given:str | None = None, env:dict[str, str] | None = None) -> str | None:
  """The selected build's program for this env var, or None when the build has none or a variable names a program
  that is not there (never another build's)."""
  try:
    return (selected(engine, given, env).get("programs") or {}).get(var)
  except Absent:
    return None


def line(sel:dict[str, Any]) -> str:
  """The one build line every command prints first."""
  if sel.get("unknown"):
    return _w("unknown", engine=sel["engine"])
  cur = sel.get("current") or {}
  if sel["how"] == "none":
    text = _w("none", engine=sel["engine"])
  elif sel["how"] == "source_only":
    text = _w("line", name=sel["source"], root=sel["source"], how=_w("source_only", by=", ".join(sel["by"])))
  else:
    how = _w("chosen", by=", ".join(sel["by"])) if sel["how"] == "chosen" else _w(sel["how"])
    text = _w("line", name=sel["name"], root=sel["root"], how=how)
    if cur and sel["how"] == "chosen" and cur.get("name") != sel["name"]:
      text += _w("over_current", current=cur["name"])
  if cur.get("retired"):
    text += _w("retired", current=cur["name"], date=cur["retired"].get("date"))
  return text


def launch_env(sel:dict[str, Any], env:dict[str, str] | None = None) -> dict[str, str]:
  """The library path every program of the selected build starts with: its own folder first."""
  row_ = select_row(sel["engine"])
  if row_ is None or not sel.get("bin"):
    return {}
  env, var = os.environ if env is None else env, library_var(row_)
  rest = [d for d in (env.get(var) or "").split(os.pathsep) if d and pathlib.Path(d).expanduser().resolve() != pathlib.Path(sel["bin"]).resolve()]
  return {var: os.pathsep.join([sel["bin"], *rest])}


@contextlib.contextmanager
def pinned(sel:dict[str, Any]) -> Iterator[dict[str, Any]]:
  """Run with this build pinned, in this process and every engine it starts: each program var set to the build's own
  program (unset where the build has none, so nothing falls through to PATH), the source var to its source, and its
  library folder first in the library path. Restored after."""
  row_ = select_row(sel["engine"])
  if row_ is None or sel.get("how") in (None, "none", "source_only"):
    yield sel
    return
  want:dict[str, str | None] = {**sel["programs"], row_["source"]["env"]: sel.get("source"), **launch_env(sel)}
  before = {k: os.environ.get(k) for k in want}
  try:
    for k, v in want.items():
      os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    yield sel
  finally:
    for k, v in before.items():
      os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


@contextlib.contextmanager
def for_command(engine:str, given:str | None = None, say:Callable[[str], None] | None = None) -> Iterator[dict[str, Any]]:
  """A command's build: selected once, its line said first (stderr unless say), and pinned for everything the command
  starts. NotSelected (a Refused) before anything runs."""
  import sys
  sel = selected(engine, given)
  (say or (lambda text: print(text, file=sys.stderr)))(line(sel))
  with pinned(sel):
    yield sel


# --- what a launch ran: the loader's answer, hashed --------------------------------------------------------------------

IDENTITY_FILE = "build.json"



def loaded(program_path:str, env:dict[str, str]) -> tuple[list[pathlib.Path] | None, str | None]:
  """The shared libraries the dynamic loader resolves for this program under this env (Linux: ldd, which runs the loader
  in trace mode, not the program); (None, why) where that is not read."""
  import subprocess
  import sys
  ldd = shutil.which("ldd") or shutil.which("ldd", path="/usr/bin:/bin")
  if not sys.platform.startswith("linux") or not ldd:
    return None, f"the loader's resolution is read with ldd on Linux only (here {sys.platform})"
  try:
    p = subprocess.run([ldd, program_path], capture_output=True, text=True, timeout=60, env=env)
  except (OSError, subprocess.SubprocessError) as exc:
    return None, f"ldd did not run: {exc}"
  if p.returncode != 0:
    return None, f"ldd exited {p.returncode}: {(p.stderr or p.stdout).strip()[-200:]}"
  got = [pathlib.Path(m.group(1)) for m in re.finditer(r"=>\s+(/\S+)\s+\(", p.stdout)]
  missing = re.findall(r"^\s*(\S+)\s+=>\s+not found", p.stdout, re.M)
  return got, (f"not found by the loader: {', '.join(missing)}" if missing else None)


def identity(sel:dict[str, Any], env:dict[str, str] | None = None) -> dict[str, Any]:
  """The run identity (RUN/build.json): the selected build, how it was chosen, and for each of its programs what the
  loader resolves under the launch env, each file with its sha256, split into the build's own files (under its root or
  its programs' folder) and the environment (system and CUDA libraries: recorded, not judged). The code, not the folder."""
  import time
  t0 = time.monotonic()
  out = {"schema": "boltbeam.build_identity.v1", "engine": sel["engine"]}
  if sel.get("unknown") or not sel.get("bin"):
    return {**out, "build": "unknown" if sel.get("unknown") else None, "why": line(sel)}
  launch = {**(os.environ if env is None else env), **launch_env(sel, env)}
  mine = [pathlib.Path(sel["root"]).resolve(), pathlib.Path(sel["bin"]).resolve()]
  files:dict[str, dict[str, Any]] = {}
  build, envd, notes = {}, {}, {}
  for var, prog in sel["programs"].items():
    if not prog:
      continue
    libs, why = loaded(prog, launch)
    if why:
      notes[pathlib.Path(prog).name] = why
    for f in [pathlib.Path(prog), *(libs or [])]:
      real = f.resolve()
      if str(real) in files or not real.is_file():
        continue
      files[str(real)] = rec = {"path": str(f), "real_path": str(real), "bytes": real.stat().st_size, "sha256": _sha256(real)}
      (build if any(d == real.parent or d in real.parents for d in mine) else envd)[str(real)] = rec
  src = None
  if sel.get("source") and pathlib.Path(sel["source"]).is_dir():
    import hashlib
    h = hashlib.sha256()
    for f in sorted(p for p in pathlib.Path(sel["source"]).rglob("*") if p.is_file()):
      h.update(f"{f.relative_to(sel['source'])}\0{_sha256(f)}\n".encode())
    src = {"dir": sel["source"], "sha256": h.hexdigest()}
  return {**out, "build": sel["name"], "root": sel["root"], "how": sel["how"], "by": sel["by"], "line": line(sel),
          "library_path": launch_env(sel, env), "files": {"build": list(build.values()), "environment": list(envd.values())},
          "source": src, "notes": notes, "hash_seconds": round(time.monotonic() - t0, 3)}


def runpath_leaks(engine:str, roots:list[str]) -> list[str]:
  """Each of these builds' programs and libraries whose own library search path (RUNPATH/RPATH, read with readelf)
  names a folder of engine libraries outside its build: started without a library path, it loads that folder's."""
  import subprocess
  sel = select_row(engine)
  if sel is None or not shutil.which("readelf"):
    return []
  out = []
  for r in dict.fromkeys(roots):
    b = _bin(sel, r)
    root = _root(sel, b)
    for f in sorted(b.iterdir()) if b.is_dir() else []:
      if not f.is_file() or f.is_symlink() or not (f.name in sel["programs"].values() or re.match(sel["libraries"], f.name)):
        continue
      p = subprocess.run(["readelf", "-d", str(f)], capture_output=True, text=True, timeout=30)
      for m in re.finditer(r"\((?:RUNPATH|RPATH)\).*\[(.*)\]", p.stdout):
        for d in m.group(1).replace("$ORIGIN", str(f.parent)).split(":"):
          dp = pathlib.Path(d).resolve() if d else None
          if dp and dp != root and root not in dp.parents and dp != b and _library_dirs(sel, str(dp)):
            out.append(_w("runpath", file=f, folder=dp, root=root))
  return out


# --- what a run says ------------------------------------------------------------------------------------------------

def _same(a:str | None, b:str | None) -> bool:
  return bool(a and b) and (a.startswith(b) or b.startswith(a))


def run_version(provider:str, run:pathlib.Path, state:dict[str, Any] | None = None) -> str | None:
  """The release a run measured: the recorded build (llama.cpp's commit, vLLM's version) matched to a build this
  machine recorded or to upstream's latest release; else the recorded build as it is."""
  from boltbeam.collectors import providers
  got = providers.run_build(run)
  e = entry(state if state is not None else load(), provider)
  known = [b for b in (e.get("current"), e.get("pending"), e.get("previous"), *(e.get("older") or []), *(e.get("missing") or [])) if b]
  checked = e.get("checked") or {}
  known.append({"version": checked.get("latest"), "commit": checked.get("commit")})
  return next((b["version"] for b in known if b.get("version") and (_same(got, b.get("commit")) or got == b["version"])), got)


def currency(provider:str, version:str | None, state:dict[str, Any] | None = None) -> dict[str, Any] | None:
  """Was this build the newest upstream release when the run measured it: from the last check (no network here). A
  check older than the policy's engine_latest_max_age_h, a failed one, or none: not checked."""
  if provider not in rows():
    return None
  checked = entry(state if state is not None else load(), provider).get("checked") or {}
  latest, at = checked.get("latest"), checked.get("checked_at")
  ran = f"build {version}" if version else "build not recorded"
  if not fresh(checked):
    why = (f"the last check failed: {checked['error']}" if checked.get("error") else
           f"last checked {at}" if at else "never checked; `screen engines --update` checks")
    return {"latest": latest, "checked_at": at, "is_latest": None, "words": f"{ran}; latest not checked ({why})"}
  order = newer(latest, version)  # a build that is not a release (a commit, a dev build) is not the latest release
  is_latest = None if version is None else version == latest or order is False
  words = f"{ran} (latest at run time)" if is_latest else f"{ran}; latest was {latest}" if is_latest is False else ran
  return {"latest": latest, "checked_at": at, "is_latest": is_latest, "words": f"{words}, checked {at}"}


def standing(engine:str, state:dict[str, Any] | None = None, found:dict[str, Any] | None = None) -> dict[str, Any] | None:
  """Where this machine's build of an engine stands against upstream's newest release, from the last check (no
  network): behind (a newer release is out; `engines --update` installs it), waiting (one is installed and waits for
  its comparison), up_to_date, or unknown (never checked, the check failed, or an equal answer older than
  engine_latest_max_age_h). found: the build here when none is recorded. The update and the TUI's Engine read this."""
  if engine not in rows():
    return None
  e = entry(state if state is not None else load(), engine)
  checked, pend = e.get("checked") or {}, (e.get("pending") or {}).get("version")
  cur, latest, at = (e.get("current") or found or {}).get("version"), checked.get("latest"), checked.get("checked_at")
  out = {"engine": engine, "current": cur, "pending": pend, "latest": latest, "checked_at": at}
  if checked.get("error") or not latest:
    why = f"the last check failed: {checked['error']}" if checked.get("error") else "never checked"
    return {**out, "state": "unknown", "words": f"latest release unknown ({why})"}
  if pend and newer(latest, pend) is False:
    return {**out, "state": "waiting", "words": f"{pend} installed; the next analyzed Run compares it once with {cur}"}
  if cur and (cur == latest or newer(latest, cur) is False):
    return ({**out, "state": "up_to_date", "words": f"{cur} is the latest release"} if fresh(checked) else
            {**out, "state": "unknown", "words": f"latest release unknown (last checked {at})"})
  return {**out, "state": "behind", "words": f"{cur or 'build unknown'} · {latest} is out"}


def comparison(run:pathlib.Path) -> dict[str, Any] | None:
  """The one-time comparison saved with this run, as one line; None when the run made none."""
  p = run / UPGRADE_FILE
  if not p.is_file():
    return None
  d = json.loads(p.read_text())
  how = f"refused: {d['refused']}" if d.get("refused") else f"see {UPGRADE_FILE}"
  return {"file": UPGRADE_FILE, "before_run": d.get("before_run"),
          "words": f"compared once with the previous build {d.get('before')} (run {d.get('before_run')}); {how}"}


def build_lines(engine:dict[str, Any]) -> list[str]:
  """The run's build beside upstream's newest, and the comparison it made: the words the summary, the report and the
  TUI's Run page show (results.results engine.build_lines)."""
  latest, cmp = (engine.get("build") or {}).get("latest") or {}, engine.get("comparison") or {}
  return ([f"Upstream: {latest['words']}."] if latest.get("words") else []) + (
    [f"Upgrade comparison: {cmp['words']}."] if cmp.get("words") else [])
