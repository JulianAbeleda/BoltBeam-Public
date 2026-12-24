"""The GPU compiler an engine build is made with, and its class from data/compilers.json: reference (the reference build's
text), valid (the checks pass; text differs from the reference), bad (a build is refused, with why and the one fix) or
unverified (not listed: the build's own checks decide, workflow/build_check and doctor --exact).

    read     each part of the vendor's toolkit compiler (nvcc and the cicc beside it), from the very files the build
             runs: the tool BoltBeam builds with (target/toolkits.tool, as engine_update's build puts it on PATH)
    verdict  the weakest class of any part (bad, then unverified, valid, reference): one part bad makes the compiler bad
"""
from __future__ import annotations

import functools, json, pathlib, re, shutil, subprocess
from typing import Any, Callable

PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "compilers.json"


@functools.lru_cache(maxsize=1)
def table() -> dict[str, Any]: return json.loads(PATH.read_text(encoding="utf-8"))


def _banner(path:pathlib.Path, pattern:str) -> str | None:
  """The version string inside a binary (cicc prints none of its own), read in chunks that overlap by the pattern's reach."""
  rx, tail = re.compile(pattern.encode()), b""
  with path.open("rb") as f:
    while chunk := f.read(1 << 22):
      if m := rx.search(tail + chunk):
        return m.group(1).decode()
      tail = chunk[-256:]
  return None


def _argv(path:pathlib.Path, argv:list[str], pattern:str) -> str | None:
  try:
    p = subprocess.run([str(path), *argv], capture_output=True, text=True, timeout=30)
  except (OSError, subprocess.SubprocessError):
    return None
  return m.group(1) if (m := re.search(pattern, p.stdout + p.stderr)) else None


def read(toolkit:str, which:Callable[[str], str | None] = shutil.which) -> dict[str, Any]:
  """{part: {path, version}} for each part of the toolkit's compiler; version None: the file is absent or unread."""
  from boltbeam.target import toolkits
  out = {}
  for p in table()["toolkits"][toolkit]["parts"]:
    tool = toolkits.tool(p["tool"], which)
    path = (pathlib.Path(tool).resolve().parent / p["rel"]).resolve() if tool and p.get("rel") else pathlib.Path(tool) if tool else None
    ver = None
    if path is not None and path.is_file():
      ver = _banner(path, p["pattern"]) if p["read"] == "banner" else _argv(path, p.get("argv", []), p["pattern"])
    out[p["part"]] = {"path": str(path) if path else None, "version": ver}
  return out


def _key(v:str) -> tuple[int, ...]: return tuple(int(x) for x in re.findall(r"\d+", v))


def verdict(toolkit:str, parts:dict[str, dict[str, Any]]) -> dict[str, Any]:
  """{state, why, fix}: a class of data/compilers.json classes. bad: some part's version is listed bad; reference or valid:
  every part read, one listed so, none bad; unverified: any other; absent: no part read (no toolkit here)."""
  t = table()["toolkits"][toolkit]
  if not any(p.get("version") for p in parts.values()):
    return {"state": "absent", "why": f"no {t['label']} found", "fix": t["fix_absent"]}
  hits = [k for k in t["known"] if (parts.get(k["part"]) or {}).get("version") == k["version"]]
  cls = table()["classes"]
  if bad := [k for k in hits if k["verdict"] == "bad"]:
    k = bad[0]
    good = sorted((g["version"] for g in t["known"] if g["part"] == k["part"] and g["verdict"] != "bad" and _key(g["version"]) > _key(k["version"])), key=_key)
    fix = t["fix"].format(good=good[0]) if good else t["fix_unknown"]
    return {"state": "bad", "why": f"{cls['bad']}: {k['part']} {k['version']}: {k['why']} ({k['evidence']})", "fix": fix}
  unread = [n for n, p in parts.items() if not p.get("version")]
  if hits and not unread:  # the weakest class a part holds: valid below reference
    state = "valid" if any(k["verdict"] == "valid" for k in hits) else "reference"
    return {"state": state, "why": f"{cls[state]}: " + "; ".join(f"{k['part']} {k['version']}: {k['evidence']}" + (f"; limits: {k['limits']}" if k.get("limits") else "")
                                                                for k in hits), "fix": None}
  return {"state": "unverified", "why": (f"{', '.join(unread)} not read; " if unread else "") + cls["unverified"], "fix": None}


def words(parts:dict[str, dict[str, Any]]) -> str:
  return ", ".join(f"{n} {p.get('version') or 'unread'}" for n, p in parts.items())


def judge(vendor, which:Callable[[str], str | None] = shutil.which) -> dict[str, Any] | None:
  """The vendor's compiler read and judged ({toolkit, label, parts, cmake, ...verdict}); None: the vendor's toolkit has no
  row. cmake: the flags that make the build use the very compiler judged (a CUDACXX or a cached compiler would not be)."""
  name = vendor.toolkit.name if vendor is not None and vendor.toolkit else None
  if name not in table()["toolkits"]:
    return None
  parts = read(name, which)
  t, first = table()["toolkits"][name], next(iter(parts.values()))
  cmake = [f.format(path=first["path"]) for f in t.get("cmake", [])] if first["path"] else []
  return {"toolkit": name, "label": t["label"], "parts": parts, "cmake": cmake, **verdict(name, parts)}
