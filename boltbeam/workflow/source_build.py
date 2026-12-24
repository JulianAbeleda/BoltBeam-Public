"""Reviewed source-built loaders: one canonical fresh build, an immutable receipt, no borrowed mods provenance."""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
from typing import Any

from boltbeam.collectors import engine_builds as eb
from boltbeam.core.canonical import canonical_json, pretty_json, sha256_file, sha256_json
from boltbeam.core.refused import Refused
from boltbeam.workflow import engine_update as eu
from boltbeam.core.refused import owner_import   # owner tooling (exp only), refused by name where absent

SCHEMA = "boltbeam.source_build.v1"


class InvalidSourceBuild(Refused, ValueError):
  """A source-built loader without complete current tool-owned build evidence."""


def _policy(engine:str, name:str) -> dict[str, Any]:
  region_match = owner_import("boltbeam.search.region_match")
  adapter = region_match.adapter(engine)
  read = getattr(adapter, "source_build_policy", None)
  if read is None:
    raise InvalidSourceBuild(f"{engine} has no reviewed source-build policy reader")
  policy = read(name)
  if not isinstance(policy, dict) or policy.get("id") != name or policy.get("engine") != engine:
    raise InvalidSourceBuild("source-build policy identity differs")
  return policy


def _git(source:pathlib.Path, *args:str) -> str:
  proc = subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True, timeout=30)
  if proc.returncode:
    raise InvalidSourceBuild(f"source Git identity unreadable: {proc.stderr.strip()}")
  return proc.stdout.strip()


def _source(source:pathlib.Path, policy:dict[str, Any]) -> dict[str, Any]:
  if pathlib.Path(_git(source, "rev-parse", "--show-toplevel")).resolve() != source:
    raise InvalidSourceBuild("SOURCE must be the Git worktree root")
  head = _git(source, "rev-parse", "HEAD")
  if head != policy["commit"] or _git(source, "status", "--porcelain"):
    raise InvalidSourceBuild("source must be clean at the exact reviewed commit")
  under = (source / policy["source_subdir"]).resolve()
  if source not in under.parents:
    raise InvalidSourceBuild("reviewed source subdirectory escapes SOURCE")
  bundle = {}
  for name, want in policy["bundle"].items():
    path = (under / name).resolve()
    if under not in path.parents or not path.is_file() or sha256_file(path) != want:
      raise InvalidSourceBuild(f"reviewed loader source differs: {name}")
    bundle[name] = want
  return {"path": str(source), "commit": head, "bundle": bundle}


def _recipe(engine:str, policy:dict[str, Any], target:str, jobs:int):
  from boltbeam.target import vendors
  from boltbeam.target.targets import compiler_arch, target_vendor
  if type(jobs) is not int or jobs < 1:
    raise InvalidSourceBuild("source build jobs must be a positive integer")
  vendor = vendors.vendor(target_vendor(target))
  if vendor.backend != policy["backend"]:
    raise InvalidSourceBuild(f"target {target} is not supported by this reviewed {policy['backend']} loader policy")
  arch = compiler_arch(target)
  if not arch:
    raise InvalidSourceBuild(f"no compiler architecture for target {target}")
  # CUDA's CMake architecture spelling omits the compiler's sm_ prefix.
  cmake_arch = arch.removeprefix("sm_") if vendor.ggml_backend == "cuda" else arch
  row = eb.row(engine)
  extra = row.get("source_build")
  if row["install"]["kind"] != "llama" or not isinstance(extra, dict):
    raise InvalidSourceBuild(f"{engine} has no canonical local-source CMake recipe")
  if vendor.backend not in row["install"].get("backends", [vendor.backend]):
    raise InvalidSourceBuild(f"{engine} recipe does not support {vendor.backend}")
  spec = {**row["install"], "targets": list(policy["targets"])}
  fill = {"cmake": [*extra["cmake"], *policy.get("cmake",[])], "arch": cmake_arch, "jobs": jobs}
  toolchain = eu.llama_toolchain(spec, vendor)
  env, judged = toolchain
  if not judged or judged.get("state") != "reference":
    raise InvalidSourceBuild("source-built loader needs the compiler authority's reference toolchain")
  flags = [*spec["cmake"], *(f.format(arch=cmake_arch) for f in vendor.ggml_cmake),
           *fill["cmake"], *judged.get("cmake", [])]
  recipe = {"target": target, "backend": vendor.backend, "architecture": cmake_arch, "cmake": flags,
            "targets": spec["targets"], "jobs": jobs, "compiler": judged, "program": extra["program"],
            "backend_component": vendor.ggml_backend}
  return vendor, spec, fill, toolchain, recipe


def _selected(engine:str, record:dict[str, Any], program:str | None, env:dict[str, str]) -> dict[str, Any]:
  sel = eb.selected(engine, given=program or record, env=env, state={})
  expected = pathlib.Path(record["paths"][record["source_build"]["program_key"]]).resolve()
  actual = sel.get("programs", {}).get(record["source_build"]["program_key"])
  if not actual or pathlib.Path(actual).resolve() != expected or pathlib.Path(sel["root"]).resolve() != pathlib.Path(record["root"]).resolve():
    raise InvalidSourceBuild("actual selected program/build differs from the source-built receipt")
  return sel


def _configure(engine:str, root:pathlib.Path, recipe:dict[str, Any]) -> dict[str, str]:
  settings = eb.configure(engine, root).get("settings")
  if not settings:
    raise InvalidSourceBuild("actual CMake configure identity is missing")
  expected = {}
  for flag in recipe["cmake"]:
    match = re.fullmatch(r"-D([^:=]+)(?::[^=]+)?=(.*)", flag)
    if match:
      expected[match[1]] = match[2]
  if any(settings.get(key) != value for key, value in expected.items()):
    raise InvalidSourceBuild("actual CMake settings differ from the reviewed canonical recipe")
  for key in ("CMAKE_C_FLAGS", "CMAKE_CXX_FLAGS", "CMAKE_CUDA_FLAGS", "CMAKE_HIP_FLAGS"):
    if settings.get(key, "") != expected.get(key, ""):
      raise InvalidSourceBuild(f"unreviewed compiler flags in {key}")
  fields = eb.select_row(engine).get("identity_fields", {})
  if settings.get(fields.get("architectures")) != recipe["architecture"]:
    raise InvalidSourceBuild("actual CMake target architecture differs")
  parts = recipe["compiler"].get("parts") or {}
  version = next((part.get("version") for part in parts.values() if part.get("path") and
                  pathlib.Path(part["path"]).name in {"nvcc", "hipcc"}), None)
  if not version or settings.get(fields.get("compiler")) != version:
    raise InvalidSourceBuild("actual CMake compiler version differs from its reference judgment")
  return settings


def _identity(sel:dict[str, Any], env:dict[str, str], component:str) -> dict[str, Any]:
  identity = eb.identity(sel, env)
  own = identity.get("files", {}).get("build") or []
  if not own or identity.get("notes"):
    raise InvalidSourceBuild("actual binary/resolved-library identity is incomplete")
  if not any(re.fullmatch(r"libggml-" + re.escape(component) + r"\S*\.(?:so(?:\.\d+)*|dylib)", pathlib.Path(f["real_path"]).name)
             for f in own):
    raise InvalidSourceBuild(f"required actual shared backend component libggml-{component} is absent")
  if not identity.get("source"):
    raise InvalidSourceBuild("actual CMake-bound source identity is missing")
  return identity


def _files(identity:dict[str, Any]) -> list[tuple[str, str, int]]:
  return sorted((f["real_path"], f["sha256"], f["bytes"]) for rows in identity["files"].values() for f in rows)


def _same_commit(source:pathlib.Path, full:str, short:str | None) -> bool:
  return bool(isinstance(short, str) and re.fullmatch(r"[0-9a-f]{7,40}", short) and
              _git(source, "rev-parse", "--verify", short + "^{commit}") == full)


def _ctest_pattern(names:list[str]) -> str:
  if not names or len(set(names)) != len(names) or not all(isinstance(x, str) and x for x in names):
    raise InvalidSourceBuild("reviewed native CTest names are incomplete")
  return "^(" + "|".join(re.escape(x) for x in names) + ")$"


def _commands(source:pathlib.Path, root:pathlib.Path, program:str, engine:str, recipe:dict[str, Any], policy:dict[str, Any]) -> list[list[str]]:
  return [["cmake", "-S", str(source), "-B", str(root), *recipe["cmake"]],
          ["cmake", "--build", str(root), "--config", "Release", "--parallel", str(recipe["jobs"]), "--target", *recipe["targets"]],
          [x.format(path=program) for x in eb.row(engine)["version"]["argv"]],
          ["ctest", "--test-dir", str(root), "--show-only=json-v1"],
          ["ctest", "--test-dir", str(root), "-R", _ctest_pattern(policy["ctests"]), "--no-tests=error", "--output-on-failure"]]


def _receipt_policy(policy, receipt):
  """Reconstruct the recorded CMake path only for an identical digest-pinned profile."""
  prefix = "-DLLAMA_DISPATCH_PROFILE="
  current = policy.get("cmake", [])
  paths = [v for v in current if v.startswith(prefix)]
  if not paths: return policy
  old, = (v for v in receipt["recipe"]["cmake"] if v.startswith(prefix))
  here, = paths
  pin, = (v.split("=",1)[1] for v in current if v.startswith("-DLLAMA_DISPATCH_PROFILE_SHA256="))
  original = dict(policy,cmake=[old if v==here else v for v in current])
  if sha256_json(original)!=receipt["policy_sha256"]:
    raise InvalidSourceBuild("source-built receipt no longer matches the reviewed loader policy")
  for item in (here,old):
    path = pathlib.Path(item[len(prefix):])
    if not path.is_absolute() or path.name!="dispatch_profile.json" or not path.is_file() or sha256_file(path)!=pin:
      raise InvalidSourceBuild("dispatch profile path or digest differs")
  return original


def _validate(record:dict[str, Any], program:str | None, env:dict[str, str]) -> dict[str, Any]:
  from boltbeam.workflow.session_ab import build_commit
  if not isinstance(record, dict) or record.get("origin") != "source-built" or not isinstance(record.get("made"), dict) or record["made"].get("by") != "source-build":
    raise InvalidSourceBuild("not a tool-owned source-built record")
  ref = record["source_build"]
  path = pathlib.Path(ref["receipt"])
  if not path.is_absolute() or not path.is_file() or sha256_file(path) != ref["receipt_sha256"]:
    raise InvalidSourceBuild("source-built receipt is missing or changed")
  receipt = json.loads(path.read_text())
  if not isinstance(receipt, dict):
    raise InvalidSourceBuild("source-built receipt is not an object")
  engine = record["engine"]
  policy = _receipt_policy(_policy(engine, ref["policy"]), receipt)
  if receipt.get("schema") != SCHEMA or receipt.get("policy") != policy["id"] or receipt.get("policy_sha256") != sha256_json(policy):
    raise InvalidSourceBuild("source-built receipt no longer matches the reviewed loader policy")
  source = pathlib.Path(receipt["source"]["path"]).resolve()
  snapshot = _source(source, policy)
  if any(receipt["source"].get(k) != v for k, v in snapshot.items()) or record["made"].get("source_commit") != snapshot["commit"] or record.get("commit") != snapshot["commit"]:
    raise InvalidSourceBuild("receipt source identity differs")
  _, _, _, _, recipe = _recipe(engine, policy, receipt["recipe"]["target"], receipt["recipe"]["jobs"])
  if receipt.get("recipe") != recipe or receipt.get("recipe_sha256") != sha256_json(recipe):
    raise InvalidSourceBuild("canonical build recipe/compiler judgment changed")
  sel = _selected(engine, record, program, env)
  if pathlib.Path(sel.get("source") or "").resolve() != source / policy["source_subdir"]:
    raise InvalidSourceBuild("actual selected CMake source is not the reviewed worktree")
  root = pathlib.Path(sel["root"]).resolve()
  if str(root) != receipt["build"]["root"] or ref["program_key"] != recipe["program"]:
    raise InvalidSourceBuild("receipt build root/program authority differs")
  owner = receipt["build"]["owner"]
  if pathlib.Path(owner["path"]).resolve() != root / ".boltbeam-source-build" or sha256_file(owner["path"]) != owner["sha256"]:
    raise InvalidSourceBuild("tool-owned fresh build marker is missing or changed")
  owner_doc = json.loads(pathlib.Path(owner["path"]).read_text())
  if owner_doc != {"source": snapshot, "root": str(root), "policy_sha256": sha256_json(policy), "recipe_sha256": sha256_json(recipe)}:
    raise InvalidSourceBuild("build ownership marker differs from the immutable receipt")
  settings = _configure(engine, root, recipe)
  if settings != receipt["build"]["configure"]:
    raise InvalidSourceBuild("actual CMake configuration changed")
  compiled, header = build_commit(engine, str(sel["programs"][recipe["program"]]))
  if not _same_commit(source, snapshot["commit"], compiled) or compiled != receipt["build"]["compiled_commit"]:
    raise InvalidSourceBuild("actual compiled header identity differs")
  if str(pathlib.Path(header).resolve()) != receipt["build"]["header"]["path"] or sha256_file(header) != receipt["build"]["header"]["sha256"]:
    raise InvalidSourceBuild("compiled build header changed")
  identity = _identity(sel, env, recipe["backend_component"])
  if _files(identity) != _files(receipt["build"]["identity"]) or identity["source"] != receipt["build"]["identity"]["source"]:
    expected=receipt["build"]["identity"]
    before,after=set(_files(expected)),set(_files(identity))
    raise InvalidSourceBuild("actual source/program/resolved libraries differ from the immutable receipt: "
                             f"source_changed={identity['source']!=expected['source']} "
                             f"missing={sorted(before-after)} extra={sorted(after-before)}")
  if record.get("identity") != receipt["build"]["identity"] or record.get("configure") != settings:
    raise InvalidSourceBuild("registry identity differs from its receipt")
  commands = receipt["commands"]
  expected_commands = _commands(source, root, str(sel["programs"][recipe["program"]]), engine, recipe, policy)
  if [c.get("argv") for c in commands] != expected_commands or any(c.get("rc") != 0 or c.get("cwd") != str(source) for c in commands):
    raise InvalidSourceBuild("source-built canonical command/exit receipts are incomplete or differ")
  for command in commands:
    child_env = command.get("env") or {}
    if command.get("env_replaced") is not True or not set(child_env).issubset({"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "LD_LIBRARY_PATH"}) or \
       child_env.get("LD_LIBRARY_PATH") != str(root / "bin") or child_env.get("LANG") != "C" or child_env.get("LC_ALL") != "C":
      raise InvalidSourceBuild("source-build command environment contains an unreviewed compiler override")
  trace = receipt["trace"]
  if sha256_file(trace["path"]) != trace["sha256"] or [json.loads(line) for line in pathlib.Path(trace["path"]).read_text().splitlines()] != commands:
    raise InvalidSourceBuild("actual source-build command trace changed")
  ctests = receipt["ctests"]
  if ctests.get("names") != policy["ctests"] or ctests.get("rc") != 0 or set(ctests["artifacts"]) != set(policy["ctests"]):
    raise InvalidSourceBuild("required native CTest evidence is incomplete")
  for artifact in ctests["artifacts"].values():
    if root not in pathlib.Path(artifact["path"]).resolve().parents:
      raise InvalidSourceBuild("native CTest executable is outside the actual build")
  if any(c.get("log") != receipt["log"]["path"] for c in commands):
    raise InvalidSourceBuild("source-build command log authority differs")
  for artifact in [*ctests["artifacts"].values(), receipt["log"]]:
    if not pathlib.Path(artifact["path"]).is_file() or sha256_file(artifact["path"]) != artifact["sha256"]:
      raise InvalidSourceBuild("native CTest/build log artifact is missing or changed")
  return {"policy": policy["id"], "loader_rule": policy["loader_rule"], "source": str(source), "root": str(root),
          "commit": snapshot["commit"], "program": str(pathlib.Path(sel["programs"][recipe["program"]]).resolve()),
          "receipt_sha256": ref["receipt_sha256"]}


def timing_pin(record):
  """Check a separately launched arm in its own loader environment without changing process defaults."""
  program=record["paths"][record["source_build"]["program_key"]]
  proof=_validate(record,program,{"PATH":os.environ.get("PATH",""),"LD_LIBRARY_PATH":str(pathlib.Path(program).parent)})
  path=proof["program"]
  digest,=[f["sha256"] for f in record["identity"]["files"]["build"] if f["real_path"]==path]
  return {"path":path,"sha256":digest,"commit":proof["commit"],"root":proof["root"],"receipt_sha256":proof["receipt_sha256"]}


def validate(record:dict[str, Any], *, program:str | None = None) -> dict[str, Any]:
  """Verify actual selected files/source and a current reviewed rule; an origin marker alone grants nothing."""
  try:
    return _validate(record, program, dict(os.environ))
  except InvalidSourceBuild:
    raise
  except (OSError, ValueError, KeyError, TypeError, AttributeError, Refused, eb.NotSelected, RuntimeError, LookupError, subprocess.SubprocessError) as exc:
    raise InvalidSourceBuild(f"source-built proof refused: {exc}") from exc


def build(engine:str, source:str, *, name:str, build_dir:str, receipt:str, policy_id:str, target:str, jobs:int = 4) -> dict[str, Any]:
  """A fresh build of a clean reviewed worktree, published only after every actual identity and test succeeds."""
  try:
    return _build(engine, source, name=name, build_dir=build_dir, receipt=receipt, policy_id=policy_id, target=target, jobs=jobs)
  except InvalidSourceBuild:
    raise
  except (OSError, ValueError, KeyError, TypeError, Refused, subprocess.SubprocessError, RuntimeError) as exc:
    raise InvalidSourceBuild(f"source build refused: {exc}") from exc


def _build(engine:str, source:str, *, name:str, build_dir:str, receipt:str, policy_id:str, target:str, jobs:int) -> dict[str, Any]:
  from boltbeam.workflow.session_ab import build_commit
  policy = _policy(engine, policy_id)
  source_path, root, output = (pathlib.Path(p).expanduser().resolve() for p in (source, build_dir, receipt))
  snapshot = _source(source_path, policy)
  if not name or any(eb.name_of(x) == name for x in eb._records(eb.load(), engine)):
    raise InvalidSourceBuild("source-built name is empty or already registered")
  if root.exists() or output.exists() or root == source_path or source_path in root.parents or source_path in output.parents or \
     output == root or root in output.parents or output in root.parents:
    raise InvalidSourceBuild("build and receipt must be fresh, separate paths outside the source worktree")
  vendor, spec, fill, toolchain, recipe = _recipe(engine, policy, target, jobs)
  log = output.with_suffix(".build.log")
  trace = output.with_suffix(".commands.jsonl")
  if log.exists() or trace.exists():
    raise InvalidSourceBuild("source-build command/log paths already exist")
  root.parent.mkdir(parents=True, exist_ok=True)
  root.mkdir()  # exclusive ownership claim; CMake must never adopt an existing folder
  output.parent.mkdir(parents=True, exist_ok=True)
  owner = root / ".boltbeam-source-build"
  owner_doc = {"source": snapshot, "root": str(root), "policy_sha256": sha256_json(policy), "recipe_sha256": sha256_json(recipe)}
  with owner.open("x") as stream:
    stream.write(pretty_json(owner_doc))
  owned = (root.stat().st_dev, root.stat().st_ino)
  owner_sha = sha256_file(owner)
  trace.open("x").close()
  commands = []
  env = {"PATH": os.environ.get("PATH", os.defpath), "HOME": os.environ.get("HOME", ""),
         "LANG": "C", "LC_ALL": "C", "LD_LIBRARY_PATH": str(root / "bin")}
  if os.environ.get("TMPDIR"):
    env["TMPDIR"] = os.environ["TMPDIR"]
  def record(command):
    commands.append(command)
    with trace.open("a") as stream:
      stream.write(canonical_json(command) + "\n")
  def run(argv, at, **kwargs):
    if (root.stat().st_dev, root.stat().st_ino) != owned or sha256_file(owner) != owner_sha:
      raise InvalidSourceBuild("fresh build directory ownership changed")
    child_env = {**env, **kwargs.pop("env", {})}
    return eu.sh(argv, at, env=child_env, cwd=str(source_path),
                 receipt=lambda command: record({**command, "env": child_env}), replace_env=True, **kwargs)
  eu.llama_cmake(spec, source_path, root, vendor, log, fill, run=run, toolchain=toolchain)
  if _source(source_path, policy) != snapshot:
    raise InvalidSourceBuild("source changed during the fresh compile")
  sel = eb.selected(engine, given=str(root), env=env, state={})
  program = (sel.get("programs") or {}).get(recipe["program"])
  if not program or pathlib.Path(sel.get("source") or "").resolve() != source_path / policy["source_subdir"]:
    raise InvalidSourceBuild("new build lacks its actual CMake-bound server/source")
  settings = _configure(engine, root, recipe)
  compiled, header = build_commit(engine, program)
  if not _same_commit(source_path, snapshot["commit"], compiled):
    raise InvalidSourceBuild("new compiled header does not identify the reviewed source")
  version_argv = [x.format(path=program) for x in eb.row(engine)["version"]["argv"]]
  version = run(version_argv, log, combined=True)
  reported = next((m.group(1) for pattern in eb.row(engine)["version"].get("commit", [])
                   if (m := re.search(pattern, version))), None)
  if not _same_commit(source_path, snapshot["commit"], reported):
    raise InvalidSourceBuild("actual server --version does not identify the reviewed source")
  shown = json.loads(run(["ctest", "--test-dir", str(root), "--show-only=json-v1"], log))
  found = {t["name"]: t for t in shown["tests"] if t["name"] in policy["ctests"]}
  if set(found) != set(policy["ctests"]):
    raise InvalidSourceBuild("actual CMake did not define every required native CTest")
  artifacts = {}
  for test, row in found.items():
    artifact = pathlib.Path(row["command"][0]).resolve()
    if root not in artifact.parents or not artifact.is_file():
      raise InvalidSourceBuild("native CTest command is not this fresh build's own executable")
    artifacts[test] = {"path": str(artifact), "sha256": sha256_file(artifact)}
  run(["ctest", "--test-dir", str(root), "-R", _ctest_pattern(policy["ctests"]), "--no-tests=error", "--output-on-failure"], log)
  identity = _identity(sel, env, recipe["backend_component"])
  if _source(source_path, policy) != snapshot:
    raise InvalidSourceBuild("source changed during native identity/tests")
  doc = {"schema": SCHEMA, "policy": policy["id"], "policy_sha256": sha256_json(policy), "recipe": recipe,
         "recipe_sha256": sha256_json(recipe), "source": snapshot,
         "build": {"root": str(root), "program": program, "compiled_commit": compiled, "version": version,
                   "header": {"path": str(pathlib.Path(header).resolve()), "sha256": sha256_file(header)},
                   "owner": {"path": str(owner), "sha256": owner_sha},
                   "configure": settings, "identity": identity},
         "commands": commands, "ctests": {"names": policy["ctests"], "rc": 0, "artifacts": artifacts},
         "log": {"path": str(log), "sha256": sha256_file(log)},
         "trace": {"path": str(trace), "sha256": sha256_file(trace)}}
  with output.open("x") as stream:
    stream.write(pretty_json(doc))
  rec = {"engine": engine, "name": name, "key": name, "origin": "source-built", "folder": str(root), "root": str(root),
         "source": sel["source"], "paths": {k: v for k, v in sel["programs"].items() if v},
         "commit": snapshot["commit"], "configure": settings, "identity": identity, "status": "source-built; native CTests passed; device proof pending",
         "made": {"by": "source-build", "source_commit": snapshot["commit"], "at": eb.now()},
         "source_build": {"policy": policy["id"], "receipt": str(output), "receipt_sha256": sha256_file(output),
                          "program_key": recipe["program"]}}
  _validate(rec, program, env)
  state = eb.load()
  if any(eb.name_of(x) == name for x in eb._records(state, engine)):
    raise InvalidSourceBuild("name registered while the source build ran; no registry update")
  eb.entry(state, engine).setdefault("source_built", []).append(rec)
  eb.save(state)
  return {"build": rec, "words": f"source-built {name}: {snapshot['commit'][:9]}, native CTests passed; device proof pending"}
