"""Publish content-addressed performance freeze records."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from boltbeam.core.canonical import pretty_json, sha256_json


def freeze_prediction(prediction: Mapping[str, Any], output: str | Path, schema: str,
                      holdout_field: str, *, make_parents: bool = False) -> dict[str, Any]:
  body = {"schema": schema, "prediction": dict(prediction), holdout_field: True}
  artifact = {**body, "freeze_id": sha256_json(body)}
  path = Path(output)
  if path.exists():
    raise FileExistsError(path)
  if make_parents:
    path.parent.mkdir(parents=True, exist_ok=True)
  fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
  try:
    with os.fdopen(fd, "w") as f:
      f.write(pretty_json(artifact))
    os.replace(temporary, path)
  except Exception:
    Path(temporary).unlink(missing_ok=True)
    raise
  return artifact
