"""Where llama.cpp's ggml-cuda source (mmvq.cu) is on this machine, found without the kernel adapter (engine_kernels.py)
that builds from it: gemv_reference.iq3s_grid reads ggml-common.h beside it."""
from __future__ import annotations

import hashlib
import os
import pathlib
from typing import Any


GGML_CUDA_ENV = "BOLTBEAM_GGML_CUDA_SRC"  # the ggml-cuda source folder (llama.cpp/ggml/src/ggml-cuda)


class NoEngineSource(RuntimeError):
  """The engine's shader source is not on this machine, so its kernels cannot be timed here."""


def _file_record(path:pathlib.Path) -> dict[str, Any]:
  real = path.resolve()
  version = None
  parts = real.parts
  if "Cellar" in parts:  # /opt/homebrew/Cellar/ggml/0.19.0/libexec/...: the formula and its version
    i = parts.index("Cellar")
    version = f"{parts[i + 1]} {parts[i + 2]}" if len(parts) > i + 2 else None
  return {"path": str(path), "real_path": str(real), "version": version, "bytes": real.stat().st_size,
          "sha256": hashlib.sha256(real.read_bytes()).hexdigest(), "mtime": _mtime(real)}


def _mtime(path:pathlib.Path) -> str:
  import datetime
  return datetime.datetime.fromtimestamp(path.stat().st_mtime, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def mmvq_source_dir() -> dict[str, Any]:
  """The selected llama.cpp build's ggml-cuda source folder (engine_builds.selected: its CMakeCache's source tree, or
  $BOLTBEAM_GGML_CUDA_SRC, which must be that tree). A build with no source tree has none: never another checkout's."""
  from boltbeam.collectors import engine_builds as eb
  try:
    sel = eb.selected("llama.cpp")
  except eb.NotSelected as exc:
    raise NoEngineSource(str(exc)) from exc
  if not sel.get("source"):
    row = eb.select_row("llama.cpp")
    raise NoEngineSource(eb._w("no_source", name=sel["name"], mark=row["mark"], root=sel["root"]) if sel.get("root") else
                         eb._w("no_build_source", engine="llama.cpp"))
  p = pathlib.Path(sel["source"])
  if not (p / "mmvq.cu").is_file():
    raise NoEngineSource(f"llama.cpp's ggml-cuda source (mmvq.cu) is not in {p}, the source of {sel.get('name') or 'the selected build'}")
  rec = _file_record(p / "mmvq.cu")
  git = p.parents[2] / ".git" if len(p.parents) > 2 else None
  head = None
  if git and (git / "HEAD").is_file():
    ref = (git / "HEAD").read_text().strip()
    head = (git / ref.split(" ", 1)[1]).read_text().strip()[:12] if ref.startswith("ref:") and (git / ref.split(" ", 1)[1]).is_file() else ref[:12]
  return {**rec, "dir": str(p), "commit": head, "build": sel.get("name")}


def format_source_dir() -> pathlib.Path:
  """A ggml-cuda source folder to read a format's constant tables from (ggml-common.h's codebooks, the same in every
  build): the selected build's, else a known checkout or the engine scan's. Never what a build is timed or compiled from."""
  try:
    return pathlib.Path(mmvq_source_dir()["dir"])
  except NoEngineSource as exc:
    from boltbeam.collectors.engine_saved import saved
    for cand in (os.environ.get(GGML_CUDA_ENV) or "", "~/env/llama.cpp/ggml/src/ggml-cuda", "~/llama.cpp/ggml/src/ggml-cuda", saved(GGML_CUDA_ENV) or ""):
      if cand and (p := pathlib.Path(cand).expanduser() / "mmvq.cu").is_file():
        return p.parent
    raise exc


def cited(root:str | os.PathLike, path:str, function:str) -> tuple[str | None, str]:
  """A cited function's text in an engine source tree and its sha256 (an order or dispatch row's `cites`: the file under
  the tree's root and the function the row was read from): the first definition of the name (the name, its parameter
  list, then a body), from the line it starts on to its closing brace, bytes as they are. (sha256, words) or (None, why)."""
  text, where = cited_text(root, path, function)
  return (hashlib.sha256(text.encode()).hexdigest() if text is not None else None), where


def cited_text(root:str | os.PathLike, path:str, function:str) -> tuple[str | None, str]:
  """The text cited() hashes, (text, file:lines function) or (None, why)."""
  import re
  f = pathlib.Path(root).expanduser() / path
  if not f.is_file():
    return None, f"no {path} under {root}"
  text = f.read_text(errors="replace")
  for m in re.finditer(rf"\b{re.escape(function)}\s*\(", text):
    depth, i = 0, m.end() - 1
    while i < len(text):   # the parameter list
      depth += {"(": 1, ")": -1}.get(text[i], 0)
      i += 1
      if depth == 0:
        break
    j = i
    while j < len(text) and text[j] not in "{;(":   # const, noexcept, a trailing return or attributes before the body
      j += 1
    if j >= len(text) or text[j] != "{":
      continue
    depth, k = 0, j
    while k < len(text):
      depth += {"{": 1, "}": -1}.get(text[k], 0)
      k += 1
      if depth == 0:
        break
    start = text.rfind("\n", 0, m.start()) + 1
    return text[start:k], f"{path}:{text.count(chr(10), 0, start) + 1}-{text.count(chr(10), 0, k) + 1} {function}"
  return None, f"no definition of {function} in {path}"
