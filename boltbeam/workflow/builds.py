"""`boltbeam builds list|add|use|remove|import|source|verify`: the registry of engine builds (~/.boltbeam/builds.json, owned by
collectors/engine_builds.py) read and moved, never a build's files.

    list     every record with its origin (made by `mods apply` from a mods commit / external / legacy record), its
             identity (base and mods commit, compiler, architectures) and whether its files are still there; then each
             folder under the engines root that no record names, as not registered
    add      a build made OUTSIDE the project (a stock reference, a package manager's) recorded as external, with what
             the loader resolves for its programs (engine_builds.identity); refused for a build that carries engine mods
             (the mods index's markers in its files: `mods apply` makes those) or one BoltBeam made (its mark)
    use      the registry's current moves to a named build; the one it replaces, when no list names it, is kept (`kept`)
    remove   a record dropped (never files; never the current build, nor a slot `engines --update` owns)
    import   a build BoltBeam made or added, copied from another registry file, only when its files are still the
             bytes its record hashed

Module builds enter through mods apply; reviewed clean-source builds use builds source and an immutable build receipt.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
from typing import Any, Callable

from boltbeam.collectors import engine_builds as eb
from boltbeam.core.canonical import sha256_file
from boltbeam.core.refused import Refused
from boltbeam.core.refused import owner_import   # owner tooling (exp only), refused by name where absent

SLOTS = ("current", "pending", "previous", "older", "missing", *eb.NAMED)


def _w(key:str, **kw) -> str:
  from boltbeam.report import plain
  return plain.words()["builds"][key].format(**kw)


def origin(rec:dict[str, Any]) -> str:
  """Where a record came from, in words: made by `mods apply` (its mods commit and where it stands), external, or legacy."""
  if rec.get("origin") == "source-built":
    return f"source-built {str((rec.get('made') or {}).get('source_commit'))[:9]} (policy {(rec.get('source_build') or {}).get('policy')})"
  if made := rec.get("made"):
    return _w("origin_made", commit=str(made.get("mods_commit"))[:9], standing=made.get("mods_standing"), base=str(made.get("base_commit"))[:9]) + "".join(
      _w("origin_attested", commit=str(a.get("mods_commit"))[:9], standing=a.get("mods_standing"), at=a.get("at")) for a in rec.get("attested") or [])
  if rec.get("origin") == "external":
    return _w("origin_external")
  how = ("legacy_recorded" if rec.get("recorded") else "legacy_apply" if rec.get("mods") or rec.get("mods_commit")
         else "legacy_found" if not rec.get("folder") else "legacy_update")
  return _w("origin_legacy", how=_w(how))


def _slots(e:dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
  out = []
  for slot in SLOTS:
    v = e.get(slot)
    out += [(slot, b) for b in (v if isinstance(v, list) else [v]) if isinstance(b, dict)]
  return out


def _find(e:dict[str, Any], name:str, slots=SLOTS) -> tuple[str, dict[str, Any]] | None:
  return next(((s, b) for s, b in _slots(e) if s in slots and eb.name_of(b) == name), None)


def _names(e:dict[str, Any]) -> str:
  return ", ".join(dict.fromkeys(str(eb.name_of(b)) for _, b in _slots(e))) or "none"


def _places(rec:dict[str, Any]) -> list[str]:
  return [os.path.realpath(p) for p in [rec.get("folder"), rec.get("root"), *(rec.get("paths") or {}).values()] if p]


def listing(engine:str, state:dict[str, Any] | None = None) -> dict[str, Any]:
  """Each record once (by name, first slot wins) and the engines root's folders no record names."""
  state = eb.load() if state is None else state
  e, rows, seen = eb.entry(state, engine), [], set()
  cur = eb.name_of(e.get("current") or {})
  for slot, b in _slots(e):
    if (n := eb.name_of(b)) in seen:
      continue
    seen.add(n)
    gone = eb._absent(b)
    # the same build under several slots (current and its modded record): `mods apply --name` re-attests the modded one,
    # so its attested commits are read from every record of the build, each commit once
    att = list({a.get("mods_commit"): a for _, x in _slots(e) if eb.name_of(x) == n for a in x.get("attested") or []}.values())
    b = {**b, "attested": att} if att else b
    conf, keys = b.get("configure") or {}, (eb.select_row(engine) or {}).get("identity_fields") or {}
    rows.append({"name": n, "slot": slot, "current": n == cur, "origin": origin(b), "base_commit": b.get("base_commit") or b.get("commit"),
                 "mods_commit": (b.get("made") or {}).get("mods_commit") or b.get("mods_commit"),
                 "compiler": conf.get(keys.get("compiler")), "architectures": conf.get(keys.get("architectures")),
                 "folder": b.get("folder") or b.get("root"), "files": _w("files_gone", path=gone[0]) if gone else _w("files_here")})
  places = [p for _, b in _slots(e) for p in _places(b)]
  root = pathlib.Path(state.get("root") or eb.state_file().with_name("engines")).expanduser() / engine
  loose = [str(d) for d in sorted(root.iterdir()) if d.is_dir() and not any(p == os.path.realpath(d) or p.startswith(os.path.realpath(d) + os.sep)
                                                                             for p in places)] if root.is_dir() else []
  return {"engine": engine, "file": str(eb.state_file()), "builds": rows, "not_registered": loose}


def text(got:dict[str, Any]) -> str:
  out = [f"{got['engine']} builds ({got['file']}):"]
  for r in got["builds"]:
    ident = ", ".join(x for x in [f"base {str(r['base_commit'])[:9]}" if r["base_commit"] else "",
                                  f"mods {str(r['mods_commit'])[:9]}" if r["mods_commit"] else "",
                                  f"CUDA {r['compiler']}" if r["compiler"] else "", f"arch {r['architectures']}" if r["architectures"] else ""] if x)
    out += [f"  {'*' if r['current'] else ' '} {r['name']} [{r['slot']}] {r['origin']}", f"      {ident or 'identity not recorded'}; {r['files']}; {r['folder']}"]
  out += [f"  {_w('not_registered', folder=f)}" for f in got["not_registered"]]
  return "\n".join(out)


def _markers(engine:str, files:list[str]) -> tuple[list[str], str | None]:
  """The mods index's markers (switch-like names a mod adds) found in these files; and the first file holding one."""
  from boltbeam.workflow import mods
  names = sorted({m["marker"] for m in mods.mods(engine) if len(m.get("marker") or "") >= 8})  # switch names and symbols a mod adds
  for f in files:
    try:
      data = pathlib.Path(f).read_bytes()
    except OSError:
      continue
    if hit := [n for n in names if n.encode() in data]:
      return hit, f
  return [], None


def _external(engine:str, sel:dict[str, Any], ident:dict[str, Any]) -> None:
  """add's checks that a build is not a project build (also on an imported external record). A heuristic, said so: no
  BoltBeam mark beside it; none of the mods index's markers (the shipped index's) in its files; its source, when a git
  checkout, clean and at a commit the engine's upstream holds. A change with no marker in a build without its source
  is not seen."""
  from boltbeam.workflow import mods
  root = sel["root"]
  for d in (pathlib.Path(root), pathlib.Path(root).parent):
    if (d / eb.MARK).is_file():
      raise Refused(_w("add_ours", root=root, mark=eb.MARK))
  hit, where = _markers(engine, [f["real_path"] for f in (ident.get("files") or {}).get("build", [])])
  if hit:
    raise Refused(_w("add_project", root=root, markers=", ".join(hit[:5]), file=where))
  under = ((eb.select_row(engine) or {}).get("source") or {}).get("under") or ""
  home = pathlib.Path(sel["source"][: -len(under)] if under and sel.get("source", "").endswith(under) else sel.get("source") or "/nonexistent")
  if (head := mods.head_of(home)) and (mods._git(home, "status", "--porcelain", "-uno").stdout.strip() or not mods.upstream(engine, home, head)):
    raise Refused(_w("add_source", root=root, src=home, head=head[:9]))


def add(engine:str, path:str, name:str | None = None, run:Callable[..., Any] = subprocess.run) -> dict[str, Any]:
  """A build made outside the project, recorded as external (never as made by BoltBeam): its programs, its root and
  source, its configure settings and what the loader resolves (engine_builds.identity). Refused: a build _external()
  takes for a project build, one already recorded, or a name taken."""
  from boltbeam.workflow import engine_update
  if not os.path.exists(os.path.expanduser(path)):
    raise Refused(_w("add_not_there", path=path))
  state = eb.load()
  e = eb.entry(state, engine)
  env = {"PATH": os.environ.get("PATH", "")}
  sel = eb.selected(engine, os.path.expanduser(path), env=env, state={})
  root = sel.get("root")
  if sel.get("unknown") or not root:
    raise Refused(eb.line(sel))
  for _, b in _slots(e):
    if os.path.realpath(root) in _places(b) or any(p.startswith(os.path.realpath(root) + os.sep) for p in _places(b)):
      raise Refused(_w("add_known", root=root, name=eb.name_of(b)))
  ident = eb.identity(sel, env)
  _external(engine, sel, ident)
  r = pathlib.Path(root)
  name = name or (r.parent.name if r.name in (eb.select_row(engine) or {}).get("build_folders", []) else r.name)
  if _find(e, name):
    raise Refused(_w("add_known", root=name, name=name))
  progs = {v: p for v, p in sel["programs"].items() if p}
  said = engine_update.probe(engine, next(iter(progs.values())), run) if progs else {"version": None, "commit": None}
  conf = eb.configure(engine, root)
  rec = {"name": name, "key": name, "origin": "external", "folder": None, "root": root, "source": sel.get("source"), "paths": progs,
         "version": said["version"], "commit": said["commit"], "configure": conf.get("settings"), "identity": ident,
         "added_at": eb.now(), "status": _w("origin_external")}
  e.setdefault("external", []).append(rec)
  eb.save(state)
  return {"build": rec, "words": _w("added", name=name, root=root)}



def _compiled_capability(engine:str, record:dict[str, Any], name:str) -> dict[str, Any]:
  from boltbeam.core.canonical import sha256_file

  if engine != "llama.cpp" or name != "cuda.plain_frontier.v1":
    raise Refused(f"{engine}: no compiled capability rule for {name!r}")
  symbol = "ggml_cuda_ext_plain_frontier_v1"
  files = record["identity"]["files"]["build"]
  backends = {(f["real_path"], f["sha256"]) for f in files
              if re.fullmatch(r"libggml-cuda\.so(?:\.\d+)*", pathlib.Path(f["real_path"]).name)}
  if len(backends) != 1:
    raise Refused(f"{name}: need one selected, hash-verified CUDA backend")
  path, expected = next(iter(backends))
  if sha256_file(path) != expected:
    raise Refused(f"{name}: selected CUDA library changed after build verification")
  try:
    inspected = subprocess.run(["readelf", "--dyn-syms", "--wide", path],
                               capture_output=True, text=True, check=True, timeout=30)
  except (OSError, subprocess.SubprocessError) as exc:
    raise Refused(f"{name}: cannot inspect selected CUDA exports: {exc}") from exc
  exports = [f for line in inspected.stdout.splitlines() if len(f := line.split()) == 8
             and f[-1] == symbol and f[3:6] == ["FUNC", "GLOBAL", "DEFAULT"] and f[6].isdigit()]
  if sha256_file(path) != expected:
    raise Refused(f"{name}: selected CUDA library changed during capability inspection")
  if len(exports) != 1:
    raise Refused(f"{name}: selected CUDA library does not export one defined {symbol}")
  return {"name": name, "symbol": symbol, "library": {"path": path, "sha256": expected}, "device_checked": False}


def verify(engine:str, given:str, *, capability:str | None = None) -> dict[str, Any]:
  """Read-only explicit SOURCE-BUILT proof, by existing name/program resolver; never select or save current."""
  from boltbeam.workflow.source_build import validate
  rec = eb.source_built_record(engine, given)
  if rec is None or rec.get("origin") != "source-built":
    raise Refused("builds verify needs one explicitly registered source-built name or program")
  program = None if given in (rec.get("name"), rec.get("key")) else given
  proof = validate(rec, program=program)
  result = {"verified": True, **proof, "device_proof": "pending",
            "words": f"verified source-built {proof['commit'][:9]} ({proof['policy']}); device proof pending"}
  if capability:
    from boltbeam.workflow.session_ab import build_commit
    result["capability"] = _compiled_capability(engine, rec, capability)
    compiled, _ = build_commit(engine, proof["program"])
    if not compiled or not proof["commit"].startswith(compiled):
      raise Refused(f"{capability}: selected compiled commit changed after build verification")
    result["compiled_commit"] = compiled
    result["engine"] = engine
    result["tool_root"] = str(pathlib.Path(__file__).resolve().parents[2])
    result["words"] += f"; compiled capability {capability}"
  return result


def use(engine:str, name:str) -> dict[str, Any]:
  """current = the named build (its files must be there); the replaced current, when no list names it, joins kept. The
  registry file only: no build's files and no other configuration is touched."""
  state = eb.load()
  e = eb.entry(state, engine)
  got = _find(e, name)
  if got is None:
    raise Refused(_w("no_such", engine=engine, name=name, names=_names(e)))
  if got[1].get("origin") == "source-built":
    from boltbeam.workflow.source_build import validate
    validate(got[1])
  if got[1].get("recorded"):  # a hand-built tree `mods record` recorded before step 2: never made current
    raise Refused(_w("use_hand", name=name))
  if gone := eb._absent(got[1]):
    raise Refused(eb._w("absent", by=f"builds use {name}", path=gone[0]))
  old = e.get("current")
  words = _w("current_now", name=name)
  if old and eb.name_of(old) != name and not any(eb.name_of(b) == eb.name_of(old) for k in eb.NAMED for b in e.get(k) or []):
    e.setdefault("kept", []).append(old)
    words = _w("current_kept", name=name, old=eb.name_of(old))
  e["current"] = dict(got[1])
  eb.save(state)
  return {"current": name, "words": words}


def remove(engine:str, name:str) -> dict[str, Any]:
  """A named record dropped from the registry; never files, never the current build or a slot engines --update owns."""
  state = eb.load()
  e = eb.entry(state, engine)
  if eb.name_of(e.get("current") or {}) == name:
    raise Refused(_w("remove_current", name=name))
  got = _find(e, name)
  if got is None:
    raise Refused(_w("no_such", engine=engine, name=name, names=_names(e)))
  if got[0] not in eb.NAMED:
    raise Refused(_w("remove_slot", name=name, slot=got[0]))
  if got[1].get("folder") and any(os.path.realpath(b.get("folder") or "") == os.path.realpath(got[1]["folder"]) for s, b in _slots(e) if s not in eb.NAMED):
    raise Refused(_w("remove_guard", name=name, folder=got[1]["folder"]))  # the record keeps engines --update's prune off its folder
  e[got[0]] = [b for b in e[got[0]] if b is not got[1]]
  eb.save(state)
  return {"removed": name, "words": _w("removed", name=name, file=eb.state_file(), where=got[1].get("folder") or got[1].get("root"))}


def changed(engine:str, rec:dict[str, Any]) -> list[str] | None:
  """The build files a record hashed (identity files.build) that what its own paths run no longer are, read again (never
  the record's word for it): changed, gone or new, in order; None when the record holds no hashes."""
  files = ((rec.get("identity") or {}).get("files") or {}).get("build") or []
  if not files:
    return None
  env = {"PATH": os.environ.get("PATH", "")}
  now = eb.identity(eb.selected(engine, rec, env=env, state={}), env)
  have = {(f["real_path"], f["sha256"]) for f in (now.get("files") or {}).get("build", [])}
  bad = sorted({f["real_path"] for f in files} ^ {p for p, _ in have}) + [f["real_path"] for f in files if (f["real_path"], f["sha256"]) not in have]
  return list(dict.fromkeys(bad))


def import_(engine:str, file:str, name:str) -> dict[str, Any]:
  """A build BoltBeam made (`made`) or added (external) copied from another registry file, its files checked to be the
  bytes its record hashed (identity files.build), so the record still describes them."""
  other = json.loads(pathlib.Path(os.path.expanduser(file)).read_text())
  e = (other.get("engines") or {}).get(engine) or {}
  got = _find(e, name)
  if got is None:
    raise Refused(_w("import_none", file=file, engine=engine, name=name))
  rec = got[1]
  if rec.get("origin") == "source-built":
    raise Refused("source-built records are local build receipts; they cannot be imported as mods-made records")
  if not rec.get("made") and rec.get("origin") != "external":
    raise Refused(_w("import_not_made", name=name, file=file, origin=origin(rec)))
  if (bad := changed(engine, rec)) is None:
    raise Refused(_w("import_no_identity", name=name))
  if bad:
    raise Refused(_w("import_changed", name=name, files=", ".join(bad[:3])))
  files = rec["identity"]["files"]["build"]
  if rec.get("made") and not (rec.get("folder") and (pathlib.Path(rec["folder"]) / eb.MARK).is_file()):
    raise Refused(_w("import_unmarked", name=name, mark=eb.MARK))
  if not rec.get("made"):
    env = {"PATH": os.environ.get("PATH", "")}
    sel = eb.selected(engine, rec, env=env, state={})
    _external(engine, sel, eb.identity(sel, env))
  state = eb.load()
  mine = eb.entry(state, engine)
  if _find(mine, name):
    raise Refused(_w("add_known", root=name, name=name))
  mine.setdefault("modded" if rec.get("made") else "external", []).append(rec)
  eb.save(state)
  return {"build": rec, "words": _w("imported", name=name, file=file, n=len(files))}


MACHINE_CHECK = "machine_check.json"   # the generator's machine check beside a list it wrote: this machine's, never compared


def _list_files(folder:pathlib.Path, man:str) -> dict[str, str]:
  return {r: sha256_file(str(f)) for f in sorted(folder.rglob("*")) if f.is_file() and (r := str(f.relative_to(folder))) not in (man, MACHINE_CHECK)}


def _states(new:Any, old:Any, evidence:bool = False) -> bool:
  """Whether the previous list states everything the generated one does and nothing else, but for what its entries'
  evidence holds beyond the generated evidence: the one thing a kept list may add."""
  if isinstance(new, dict) and isinstance(old, dict):
    return (evidence or new.keys() == old.keys()) and all(k in old and _states(v, old[k], evidence or k == "evidence") for k, v in new.items())
  if isinstance(new, list) and isinstance(old, list):
    return len(new) == len(old) and all(_states(a, b, evidence) for a, b in zip(new, old))
  return new == old


def family_facts(family:str) -> dict[str, Any] | None:
  """The shape-fact rows of a generator family (data/region.json list_again FAMILY facts), or None: the one lookup."""
  TABLE = owner_import("boltbeam.search.region_space", "TABLE")
  return next((g["list_again"][family]["facts"] for g in json.loads(TABLE.read_text())["region_generators"].values()
               if isinstance(g.get("list_again", {}).get(family), dict)), None)


def shape_facts(site_map:dict[str, Any], rows:dict[str, Any]) -> dict[str, int | float]:
  """A family's shape facts (data/region.json list_again <family> facts) read from a site map: one value over every site
  of the row's kind in every graph. `path` ([[slot, op regex[, op_params hex regex]], ..]): the tensor reached through those source slots, each
  a node of that op (a site whose path does not hold is not one of the row's); `where`: such a path that must hold from
  the site, the fact still the site's own; op_param_f32 takes word `index` of the
  tensor's op_params (the site's `params`, hex). Refused by name: a fact no site states, or one the sites state differently."""
  import struct
  out, OLD = {}, "no params"
  dim = lambda t, r: t["shape"][r["dim"]] if r["dim"] < len(t["shape"]) else 1  # noqa: E731  (the reader trims trailing extents of 1)
  for name, r in rows.items():
    vals = set()
    for g in site_map["graphs"]:
      by = {**{x["id"]: x for x in g["leaves"]}, **{x["node"]: x for x in g["sites"]}}
      for s in (s for s in g["sites"] if re.search(r["site"], s["kind"]) and re.search(r["op"], s["op"])):
        def follow(t, steps):
          for slot, op, *params in steps:   # [slot, op regex[, op_params hex regex]]
            src = next((x["tensor"] for x in (t or {}).get("reads") or [] if x["slot"] == slot), None)
            t = by.get(src) if src is not None else None
            if t is None or not re.search(op, t.get("op") or ""): return None
            if params and "params" not in t: return OLD   # the path tests op params this map never kept: unknown, not "no site"
            if params and not re.search(params[0], t["params"]): return None
          return t
        t, held = follow(s, [[r["read"], ""], *r.get("path", [])] if "read" in r else r.get("path", [])), follow(s, r.get("where", []))   # read: a source slot by its number, as path
        if OLD in (t, held): vals.add(None)
        elif t is not None and held is not None:
          root = by[t["owner"]]
          if r["take"] == "op_param_f32":
            words = bytes.fromhex(t.get("params") or "").ljust(4 * (r["index"] + 1), b"\0")
            vals.add(struct.unpack_from("<f", words, 4 * r["index"])[0] if "params" in t else None)
          else: vals.add(dim(t, r) if r["take"] == "shape" else t["offset"] - root["offset"] if r["take"] == "view_offset" else root["bytes"] // dim(root, r))
    if len(vals) != 1 or None in vals:
      raise Refused(f"the site map {'has no site' if not vals else 'holds no op_params (a site map from before they were kept: write it again from its recording)' if None in vals else 'states ' + ', '.join(map(str, sorted(vals)))} for {name} "
                    f"(kind {r['site']}, op {r['op']}{', source ' + str(r['read']) if 'read' in r else ''}{', path ' + str(r['path']) if 'path' in r else ''}{', where ' + str(r['where']) if 'where' in r else ''}: {r['take']}): one value is needed")
    out[name] = vals.pop()
  return out


def kernels(engine:str, build:str, *, binary:str | None, previous:str | None, inventory:str | None, source_tree:str | None, source_base:str | None,
            sites:str | None, like:str | None, out:str | None, run:Callable[..., Any] | None = None) -> dict[str, Any]:
  """builds kernels BUILD: a previous kernel list made again for this engine build, into the new folder OUT.
  extract/ (session-map --extract of the inventory on this build's source and binary, for the generator), req/ (the
  shape facts read from the build's site map, the generator's own request from the previous list and those facts, data/
  region.json list_again by the list's family, and its reply), generated/ (what it made, its machine check beside it),
  kernels/ (the list to load) and carried.json. When every generated file is byte-identical to the previous list's and
  the previous list states all the generated one does, kernels/ is the previous list with only its build key changed, so
  what its entries' evidence holds beyond the generated evidence is kept; else it is the generated list and nothing is
  carried. words ends with the one count-only command that proves the list on the build (plain, with the list, with the
  list in checking mode), its session, server and switches those of --like RECORD@ARM. A refusal leaves no folder.
  Nothing is run on the GPU here."""
  import shlex, shutil, sys
  from boltbeam.collectors import session_ab as sab
  from boltbeam.policy import list_gate
  generator_repo = owner_import("boltbeam.search.generator_repo")
  TABLE = owner_import("boltbeam.search.region_space", "TABLE")
  from boltbeam.vocab import SCHEMA_KERNELS_FOR_BUILD
  from boltbeam.workflow.session_ab import build_commit
  need = {"--binary": binary, "--previous": previous, "--inventory": inventory, "--source-tree": source_tree, "--source-base": source_base, "--sites": sites, "--like": like, "--out": out}
  if missing := [k for k, v in need.items() if not v]:
    raise Refused(f"builds kernels needs {', '.join(missing)}")
  commit, why = build_commit(engine, binary)
  server = sab.build_of(engine, build)
  if commit is None or not server:
    raise Refused(f"the build's commit is not known: {why}" if commit is None else f"{build} has no server program the engine's adapter names")
  gate, prev, dest = list_gate.row(engine), pathlib.Path(previous).expanduser(), pathlib.Path(out).expanduser()
  gens = [r for r in json.loads(TABLE.read_text())["region_generators"].values() if r.get("list_again")]
  if not gate.get("switch") or not gate.get("check_env") or not gens:
    raise Refused(f"no row says how {engine} loads and checks a kernel list (data/engine_adapters.json kernel_list switch, check_env) or how a generator makes one again (data/region.json list_again)")
  man = gens[0]["emitted_list"]   # the list file's name: what the engine's switch names and the build key sits in
  if not (prev / man).is_file() or dest.exists():
    raise Refused(f"{dest} exists: a list is written into a new folder" if dest.exists() else f"{prev} is no kernel list: it has no {man}")
  old = json.loads((prev / man).read_text())
  families = sorted({str((e.get("evidence") or {}).get("family")) for e in old["entries"]})
  row = next(({**g, "list_again": g["list_again"][families[0]]} for g in gens if len(families) == 1 and families[0] in g["list_again"]), None)
  if row is None:
    raise Refused(f"no generator row makes a list of {' + '.join(families)} again (data/region.json list_again: one family a list, {', '.join(k for g in gens for k in g['list_again'] if k != 'why')})")
  rec, _, name = like.rpartition("@")
  try:
    inputs = json.loads(pathlib.Path(rec).expanduser().read_text())["inputs"]
    arm = next((a for a in inputs["arms"] if a["name"] == name), None)
    if arm is None:
      raise Refused(f"--like {like}: the record has no arm {name!r} (RECORD@ARM; its arms: {', '.join(a['name'] for a in inputs['arms'])})")
    own = {gate["switch"], *gate["check_env"], *sab.build_env(engine, arm["binary"])}
    base = [f"{k}={v}" for k, v in arm["env"].items() if k not in own]
    head = ["--session", inputs["session"]["path"], *(["--history", str(inputs["history"])] if inputs.get("history") else []), "--turns", "-".join(map(str, inputs["turns"])),
            "--server-argv", shlex.join([*(f"{k}={v}" for k, v in (inputs.get("server_env") or {}).items()), server, *inputs["server_argv"][1:]]),   # this build's server, not the record's
            *(["--wrap", shlex.join(inputs["wrap"])] if inputs.get("wrap") else [])]
    facts = shape_facts(json.loads(pathlib.Path(sites).expanduser().read_text()), row["list_again"]["facts"])
  except (KeyError, TypeError, IndexError) as exc:
    raise Refused(f"--like {rec} is no session-ab record of an arms run, or --sites {sites} no site map: it lacks {exc}") from exc
  if odd := [x for x in base if re.search(r"\s", x) or sab.ARMS_FILE_SEP in x]:
    raise Refused(f"--like {like}: a switch value with a space or {sab.ARMS_FILE_SEP!r} cannot be written to an arms file: {odd[0]}")
  run = run or subprocess.run
  try:
    (dest / "extract").mkdir(parents=True); (dest / "req").mkdir()
    root, axes, gen = generator_repo.root(row), dest / "extract" / "axes.json", dest / "generated"
    got = run([sys.executable, "-P", "-s", "-m", "boltbeam.cli", "session-map", "--extract", inventory, "--source-tree", source_tree, "--source-base", source_base, "--engine", engine,
               "--binary", binary, "--out", str(dest / "extract" / "extract.json"), "--for-generator", str(axes), "--generator-root", str(root)], capture_output=True, text=True)
    (dest / "extract" / "run.out").write_text(got.stdout + got.stderr)
    if not axes.is_file():
      raise Refused(f"session-map --extract wrote no generator file for this build: {' '.join((got.stderr or got.stdout).strip().splitlines()[-1:]) or 'no words'}")
    (dest / "req" / "shape_facts.json").write_text(json.dumps({"site_map": str(sites), "site_map_sha256": sha256_file(str(pathlib.Path(sites).expanduser())), **facts}, indent=1) + "\n")
    argv, cwd, env = generator_repo.command(row, root, "list_again", {"previous": str(prev), "shape_facts": str(dest / "req" / "shape_facts.json"), "extract_axes": str(axes), "engine_build": build,
                                                                         "out_dir": str(gen), "request_id": f"build-{commit}"})
    asked = run(argv, cwd=cwd, env=env, capture_output=True, text=True)
    if asked.returncode:
      raise Refused(f"the generator does not make {prev} again: {' '.join(asked.stderr.strip().splitlines()[-1:]) or 'no words'}")
    (dest / "req" / "request.jsonl").write_text(asked.stdout)
    try:
      req = json.loads(asked.stdout)
      reply = generator_repo.ask(row, root, req["action"], req["payload"])
      (dest / "req" / "response.json").write_text(json.dumps(reply, indent=1) + "\n")
      new = json.loads((gen / man).read_text())
      keyed = new["engine"]["builds"]
    except (RuntimeError, KeyError, ValueError, OSError) as exc:
      raise Refused(f"the generator made no list for this build: {exc}") from exc
    if keyed != [commit] or not (gen / MACHINE_CHECK).is_file():
      raise Refused(f"the generated list is keyed to {keyed}, the build says {commit}" if keyed != [commit] else f"{gen} has no {MACHINE_CHECK}: the generator ran no machine check")
    flagged = json.loads((gen / MACHINE_CHECK).read_text()).get("flagged") or {}
    a, b = _list_files(prev, man), _list_files(gen, man)
    rekey = lambda m: {**m, "engine": {**m["engine"], "builds": [commit]}}  # noqa: E731
    differ = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k)) or ([] if _states(new, rekey(old)) else [f"{man}: what the list states"])
    shutil.copytree(gen if differ else prev, dest / "kernels")
    if not differ:   # the build check reads engine.builds only: the one thing changed; the machine check is this generation's
      (dest / "kernels" / man).write_text(json.dumps(rekey(old), indent=1) + "\n")
      shutil.copy(gen / MACHINE_CHECK, dest / "kernels" / MACHINE_CHECK)
    carried = {"schema": SCHEMA_KERNELS_FOR_BUILD, "build": commit, "previous": {"list": str(prev), "builds": old["engine"]["builds"], "manifest_sha256": sha256_file(str(prev / man))},
               "shape_facts": facts, "extract_exit": got.returncode, "identical": not differ, "files": len(b), "differ": differ[:20], "rekeyed": [f"{man} engine.builds"] if not differ else [],
               "machine_check_flagged": sorted(flagged)}
    (dest / "carried.json").write_text(json.dumps(carried, indent=1) + "\n")
    with_list = [*base, f"{gate['switch']}={dest / 'kernels' / man}"]
    flags = shlex.join(arm.get("flags") or [])
    (dest / "arms-check.txt").write_text("".join(sab.ARMS_FILE_SEP.join([n, build, " ".join(e), flags]) + "\n" for n, e in (
      ("PLAIN", base), ("LIST", with_list), ("LISTCHK", [*with_list, *(f"{k}={v}" for k, v in gate["check_env"].items())]))))
  except BaseException:
    shutil.rmtree(dest, ignore_errors=True)   # a run that stopped leaves nothing: the next one starts in the same folder
    raise
  check = shlex.join(["boltbeam", "session-ab", "--count-only", *head, "--arms-file", str(dest / "arms-check.txt"), "--order", "PLAIN LIST LISTCHK", "--repeats", "1", "--retries", "0", "--out", str(dest / "check")])
  said = (f"all {len(b)} generated files are byte-identical to {prev}: its list is kept, re-keyed from {', '.join(old['engine']['builds'])} to {commit}, the evidence of its entries with it" if not differ else
          f"{len(differ)} files differ from {prev} ({', '.join(differ[:3])}): the generated list is written, no evidence is carried")
  return {**carried, "list": str(dest / "kernels"), "check": check,
          "words": f"kernels for build {commit}: {said}; shape facts from the site map: {', '.join(f'{k} {v}' for k, v in facts.items())}; machine check: {len(flagged)} entries flagged "
                   f"({dest / 'kernels' / MACHINE_CHECK}).\nProve it on the build (count-only, GPU):\n{check}"}
