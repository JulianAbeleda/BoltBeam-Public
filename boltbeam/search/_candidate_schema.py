"""Field validation for content-addressed search candidates."""
from __future__ import annotations

import re
from typing import Any

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def strict_keys(d:dict[str, Any], required:set[str], label:str) -> None:
  if not isinstance(d, dict): raise ValueError(f"{label} must be an object")
  missing, unknown = required - set(d), set(d) - required
  if missing: raise ValueError(f"{label} missing fields {sorted(missing)}")
  if unknown: raise ValueError(f"{label} has unknown fields {sorted(unknown)}")


def positive_int(value:Any, label:str) -> int:
  if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
    raise ValueError(f"{label} must be a positive int, got {value!r}")
  return value


def nonempty_str(value:Any, label:str) -> str:
  if not isinstance(value, str) or not value: raise ValueError(f"{label} must be a non-empty string")
  return value


def validate_target_identity(target: Any, label: str) -> dict[str, Any]:
  strict_keys(target, {"target_id", "backend", "arch", "subgroup_size", "resolved_target_hash"}, label)
  for name in ("target_id", "backend", "arch"):
    nonempty_str(target[name], f"{label}.{name}")
  positive_int(target["subgroup_size"], f"{label}.subgroup_size")
  if not isinstance(target["resolved_target_hash"], str) or not SHA256_RE.fullmatch(target["resolved_target_hash"]):
    raise ValueError(f"{label}.resolved_target_hash must be a lowercase SHA-256 hex digest")
  return target


def validate_provenance(provenance, version, *, document_order=False):
  fields = ("generator_id", "generator_revision", "schema_revision")
  strict_keys(provenance, set(fields), "provenance")
  for field in provenance if document_order else fields:
    nonempty_str(provenance[field], f"provenance.{field}")
  if provenance["schema_revision"] != version:
    raise ValueError("provenance.schema_revision must match candidate schema_version")
