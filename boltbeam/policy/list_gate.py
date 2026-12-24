"""policy/list_gate: the bring-up playbook's gate 3 (every arm loads every entry) refused, never remembered, and the one
status line a run ends with. Engine-blind: a kernel list is BoltBeam's (search/kernel_list reads it); the switch that
names it and the words the engine logs about it are the engine's row (data/engine_adapters.json kernel_list).

  preflight  before any GPU work: every file each entry of a kernel list names (its kernel, a launches entry's one a
             launch, its builds), resolved beside the list as the engine's loader resolves it (../ included), present and
             hashing as the entry says. A list that is not there or not a kernel list is refused too.
  loaded     after a server start: an entry the arm's list declares that the engine's log says it dropped or refused, or
             never says it loaded, or the list not used: the arm is invalid, in the engine's words (no timing row).
  result     RESULT: OK, or RESULT: FAILED <why>: the single line a watcher matches; a run with no valid result exits nonzero.
(11-21: two entries silently dropped understated and mislabeled an A/B; 11-22: an hour of idle rental after a quiet end.)"""
from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Iterable, Mapping
from typing import Any

from boltbeam.search.kernel_list import SCHEMA, V1, V3, V4, V5
from boltbeam.core.refused import owner_rows

KERNEL_LISTS = (V1, SCHEMA, V3, V4, V5)


def row(engine:str) -> dict[str, Any]:
  """The engine's kernel_list row (data/engine_adapters.json): switch, log; {} for an engine with none."""
  adapters = pathlib.Path(__file__).resolve().parents[1] / "data" / "engine_adapters.json"   # read here: no collector import (the region act's import rules)
  return dict((owner_rows(adapters)["engines"].get(engine) or {}).get("kernel_list") or {})


def named(engine:str, env:Mapping[str, Any] | Iterable[str]) -> list[str]:
  """The kernel lists an environment names through the engine's switch (env a mapping, or VAR=value strings)."""
  sw = row(engine).get("switch")
  pairs = env.items() if isinstance(env, Mapping) else (x.split("=", 1) for x in env if "=" in x)
  return [str(v) for k, v in pairs if sw and k == sw and v]


def files(path:str | pathlib.Path) -> list[tuple[str, pathlib.Path, str | None]]:
  """(entry id, file, sha256 the entry states) for every file a kernel list names, resolved beside it. Raises ValueError
  for a list that is not one."""
  from boltbeam.search.kernel_list import kernels, upgrade, validate_frontiers
  p = pathlib.Path(os.getcwd(), pathlib.Path(path).expanduser())   # not normalized: the OS resolves .. through the real folder, as the loader's open does
  doc = json.loads(p.read_text())
  if not isinstance(doc, dict) or doc.get("schema") not in KERNEL_LISTS:
    raise ValueError(f"{p} is not a kernel list ({', '.join(KERNEL_LISTS)})")
  if doc["schema"] == V4:
    upgrade(doc)
  else:
    validate_frontiers(doc)
  out = []
  for e in doc.get("entries") or []:
    ks = [k for k in kernels(e) if not k.get("placeholder")]
    ks += [x for b in (e.get("builds") or {}).values() for x in (b if isinstance(b, list) else [b]) if not x.get("placeholder")]
    out += [(str(e.get("id")), p.parent / str(k.get("file")), k.get("sha256")) for k in ks]
  return out


def preflight(paths:Iterable[str | pathlib.Path]) -> list[str]:
  """What is wrong with the lists before any GPU work, in words, one a file; [] when every file is there as stated."""
  from boltbeam.core.canonical import sha256_file
  out, seen = [], set()
  for path in paths:
    try:
      named_ = files(path)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
      out.append(f"kernel list {path}: {type(e).__name__}: {e}")
      continue
    for eid, f, sha in named_:
      if (eid, f, sha) in seen:
        continue
      seen.add((eid, f, sha))
      if not f.is_file():
        out.append(f"entry {eid}: {f} is missing")
      elif (got := sha256_file(f)) != sha:
        out.append(f"entry {eid}: {f} hashes {got[:12]}, its entry says {str(sha)[:12]}")
  return out


def refuse(paths:Iterable[str | pathlib.Path], who:str) -> None:
  """preflight(), raised as a ValueError that names who refused."""
  if bad := preflight(paths):
    raise ValueError(f"{who}: refused before any GPU work, the kernel list is not complete (gate 3, every entry loads): {'; '.join(bad)}")


def declared(paths:Iterable[str | pathlib.Path]) -> list[str]:
  """The entry ids of the lists (each once, in order). Raises ValueError for a list that cannot be read: an arm whose list
  is unknown is not checked as one with none."""
  out: dict[str, None] = {}
  for p in paths:
    try:
      out.update((str(e.get("id")), None) for e in json.loads(pathlib.Path(p).expanduser().read_text()).get("entries") or [])
    except (OSError, ValueError, AttributeError) as e:
      raise ValueError(f"kernel list {p}: {type(e).__name__}: {e}") from e
  return list(out)


def check_mode(env:Mapping[str, Any], engine:str) -> bool:
  """Whether the engine's kernel_list check_switch (data/engine_adapters.json) is set on in this environment."""
  from boltbeam.collectors.load_probe import ADAPTERS
  sw = ((owner_rows(ADAPTERS)["engines"].get(engine) or {}).get("kernel_list") or {}).get("check_switch")
  return bool(sw) and str(env.get(sw) or "0") not in ("", "0")


def unexercised(load:Mapping[str, Any] | None, ids:Iterable[str], env:Mapping[str, Any], engine:str) -> list[str]:
  """A check-mode arm's entries that matched no node (the session never ran their shape, e.g. a window width it never
  reached): not exercised, so unproven; [] outside check mode, or when no entry matched (then nothing is proven and
  checked() says so for each)."""
  if not check_mode(env, engine) or load is None or not (ids := list(ids)):
    return []
  out = [i for i in ids if i not in (load.get("matched") or [])]
  return out if len(out) < len(ids) else []


def checked(load:Mapping[str, Any] | None, ids:Iterable[str], env:Mapping[str, Any], engine:str, count_only:bool = False) -> list[str]:
  """Why a check-mode arm (the engine's kernel_list check_switch set on, data/engine_adapters.json) is no proof: an entry
  that matched no node, has no check summary, was checked 0 times or differed; [] for an arm not in check mode.
  count_only (a --count-only check run): an entry that matched no node is not judged here (unexercised lists it,
  unproven) while another entry matched; the matched ones must have checks > 0 and differ 0. A timed run keeps the
  strict gate: every declared entry matched and checked."""
  if not check_mode(env, engine) or not (ids := list(ids)) or load is None:
    return []
  skip = set(unexercised(load, ids, env, engine)) if count_only else set()
  out = []
  for i in (x for x in ids if x not in skip):
    n, d = (load.get("checks") or {}).get(i, [None, None])
    out += [f"entry {i}: check mode, but {'it matched no node' if i not in (load.get('matched') or []) else 'no check summary in the log' if n is None else 'checked 0 times' if n == 0 else f'{d} of {n} checks differ'}"] \
      if i not in (load.get("matched") or []) or n is None or n == 0 or d else []
  return out


def loaded(load:Mapping[str, Any] | None, ids:Iterable[str]) -> list[str]:
  """Why an arm that declared these entries is invalid, from what the engine said it did with its list
  (collectors/session_ab.kernel_load: loaded, dropped, unused, refused); [] when every one loaded and none was refused."""
  ids = list(ids)
  if not ids:
    return []
  if load is None:
    return ["the engine's log says nothing of the kernel list: what ran is not known"]
  out = [f"the kernel list not used: {w}" for w in load.get("unused") or []]
  if load.get("failure"):
    out.append(f"the engine reported a kernel failure: {load['failure']}")
  for i in ids:
    if i in (load.get("dropped") or {}):
      out.append(f"entry {i} dropped: {load['dropped'][i]}")
    elif i in (load.get("refused") or {}):
      out.append(f"entry {i} refused: {load['refused'][i]}")
    elif i not in (load.get("loaded") or []):
      out.append(f"entry {i}: the log never says it loaded")
  return out


def result(why:str | None) -> str:
  """The run's one status line: RESULT: OK, or RESULT: FAILED and why on one line."""
  return "RESULT: OK" if why is None else "RESULT: FAILED " + " ".join(str(why).split())


__all__ = ["KERNEL_LISTS", "check_mode", "checked", "declared", "files", "loaded", "named", "preflight", "refuse", "result", "row", "unexercised"]
