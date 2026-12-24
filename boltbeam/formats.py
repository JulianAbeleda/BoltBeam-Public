"""The one format registry: every weight, KV-cache and activation format BoltBeam knows (data/formats.json), read by
every component. No other module lists formats (sz.py's formats authority fails a commit that does). A format the
table does not hold is refused in words (unknown()), never guessed, skipped or counted as another. docs/formats.md."""
from __future__ import annotations

import functools, importlib, json, os, pathlib
from typing import Any

PATH = pathlib.Path(__file__).resolve().parent / "data" / "formats.json"
KINDS = ("weights", "kv_cache", "activations")
STATUSES = ("supported", "refuses", "n/a", "unaudited")


@functools.lru_cache(maxsize=1)
def table() -> dict[str, Any]:
  from boltbeam.core.refused import owner_rows   # the port-local rows (formats_owner.json) merged in where present
  return owner_rows(PATH)


def components() -> tuple[str, ...]: return tuple(table()["components"])


@functools.lru_cache(maxsize=None)
def rows(kind:str = "weights") -> tuple[dict[str, Any], ...]:
  """A kind's rows, each with its family and kind; a same_as row takes its weights row's layout and ids."""
  return tuple({**{k: v for k, v in (row(r["same_as"]) if "same_as" in r else {}).items() if k in ("ggml", "block", "bits")},
                **r, "family": family, "kind": kind} for family, group in table()[kind].items() for r in group)


@functools.lru_cache(maxsize=None)
def _index(kind:str) -> dict[Any, dict[str, Any]]:
  """Every spelling of a row: its aliases, torch name, safetensors dtype and name; ("ggml", id) and ("onnx", id)."""
  own = [r for r in rows(kind) if "same_as" not in r]
  return {**{a: r for r in rows(kind) for a in r.get("aliases", ())}, **{r[k]: r for r in rows(kind) for k in ("torch", "safetensors", "name") if k in r},
          **{(k, r[k]): r for r in own for k in ("ggml", "onnx") if k in r}}


# A format's row by any of its spellings (exact), or None.
def row(name:Any, kind:str = "weights") -> dict[str, Any] | None: return _index(kind).get(name)


def unknown(fmt:Any, where:str) -> str: return f"unknown format {fmt} in {where}: add a row to data/formats.json"


class UnknownFormat(ValueError):
  """A format the registry does not hold, refused in words; formats names each one (a screen says them in a line)."""
  def __init__(self, message:str, formats:Any = ()):
    super().__init__(message)
    self.formats = tuple(formats)


def require(fmt:Any, where:str, kind:str = "weights") -> dict[str, Any]:
  """The row, or a refusal in words: the one path every reader takes for a format it meets."""
  if (r := row(fmt, kind)) is None:
    label = f"{fmt[0].upper()} type {fmt[1]}" if isinstance(fmt, tuple) else fmt
    raise UnknownFormat(unknown(label, where), [label])
  return r


# BoltBeam's name for an engine's spelling of a format (a torch dtype, an alias, a -ctk or --kv-cache-dtype word).
def canonical(word:Any) -> str | None: return r["name"] if (r := row(word)) else (row(word, "kv_cache") or {}).get("same_as")


# The 16-bit float with a matrix path of its own (F16, BF16) this word spells, or None.
def half(word:Any) -> str | None: return r["name"] if (r := row(canonical(word))) and r.get("half_path") else None


def elem_bytes(word:Any) -> float | None: return r["block"][1] / r["block"][0] if (r := row(canonical(word))) and "block" in r else None


# {format name: its value} for every row that has this field (ggml, block, capability, llama_mmq ...).
def field(name:str, kind:str = "weights") -> dict[str, Any]: return {r["name"]: r[name] for r in rows(kind) if r.get(name) is not None and "same_as" not in r}


# The formats whose capability sets this flag (packed_linear ...).
def capable(flag:str) -> list[str]: return [q for q, c in field("capability").items() if c.get(flag)]


def scale_type(fmt:Any) -> dict[str, Any]:
  """A block format's scale type row (scale_types; f16 where the row names none), with its name; a format or a row."""
  name = (fmt if isinstance(fmt, dict) else row(fmt) or {}).get("scale_type", "f16")
  return {**table()["scale_types"][name], "name": name}


def ggml_names() -> dict[int, str]: return {i: n for n, i in sorted(field("ggml").items(), key=lambda x: x[1])}


# A model header's tensor type id as BoltBeam's format name (the id itself when the registry lacks it).
def header_type(type_id:int) -> str: return ggml_names().get(type_id, str(type_id))


# A C type a kernel's template names (cuda_c_names: float, __nv_bfloat162, half, ...) as BoltBeam's format name, or None.
def from_c_type(word:str) -> str | None: return next((n for n, names in field("cuda_c_names").items() if word in names), None)
def from_type_name(word:str) -> str | None: return next((n for n, g in field("ggml_type_name").items() if g == word), None)


# ggml type id -> (values per block, bytes per block).
def layouts() -> dict[int, tuple[int, int]]: return {r["ggml"]: tuple(r["block"]) for r in rows() if "ggml" in r and "same_as" not in r}


# An engine's KV cache words the roofline sizes: word -> the weights format it is.
def kv_words(engine:str) -> dict[str, str]: return {r["name"]: r["same_as"] for r in rows("kv_cache") if engine in r["engines"] and r["status"]["roofline"] == "supported"}


# The KV types recommend offers an engine, by label, full precision first: bytes per element.
def kv_offer(engine:str) -> dict[str, float]: return {r["offer"]: r["block"][1] / r["block"][0] for r in rows("kv_cache") if engine in r["engines"] and "offer" in r}


def status(component:str, fmt:Any, kind:str = "weights", op:str | None = None) -> tuple[str, str | None]:
  """(supported, pending, refuses or the status word; the words): the row's status for the component, the op's own when the
  status names it (status.<component>.ops: a search that covers one op of a format, e.g. expert matmuls, and not another)."""
  if (r := row(fmt, kind)) is None: return "refuses", unknown(fmt, component)
  s = r["status"][component]
  s = (s.get("ops") or {}).get(op, s) if isinstance(s, dict) else s
  if isinstance(s, dict): return (k := "pending" if "pending" in s else "refuses"), f"{fmt}: {s[k]}"
  return s, None if s == "supported" else f"{fmt}: {component} is {s} for this format"


def refusal(component:str, fmt:Any, kind:str = "weights", op:str | None = None) -> str | None:
  """None when the component supports the format (for op, when the row's status names it) or only a check is pending,
  else the words it refuses with (the row's, or unknown())."""
  k, words = status(component, fmt, kind, op)
  return None if k in ("supported", "pending") else words


def supports(component:str, fmt:Any, kind:str = "weights") -> bool: return refusal(component, fmt, kind) is None


@functools.lru_cache(maxsize=None)
def dequant(fmt:str, kind:str = "dequant"):  # BoltBeam's own per-block dequant for a format (its row's dequant reference), or None;
  # kind "fields": its integer fields reader (the values, scale and sub-scales an integer-dot kernel reads), or None
  return getattr(importlib.import_module(ref.split(":")[0]), ref.split(":")[1]) if (ref := (row(fmt) or {}).get(kind)) else None


# The config.json quant_method values the weights rows declare.
def quant_methods() -> set[str]: return {m for r in rows() for m in r.get("quant_method", ())}


# --- activation policy (data/formats.json activation_policy: levels most precise first, a ceiling per role kind) ------

class PolicyRefused(ValueError):
  """A level the registry does not hold, or a route below the ceiling its run and roles permit, refused in words."""


def policy_levels() -> tuple[str, ...]: return tuple(lv["name"] for lv in table()["activation_policy"]["levels"])


def policy_level(word:Any, where:str = "activation_policy") -> str:
  """The level a word names (absent: the switch's default), or a refusal naming the levels."""
  if word in (None, ""): return table()["activation_policy"]["switch"]["default"]
  if (w := str(word).strip().lower()) not in policy_levels():
    raise PolicyRefused(f"{where}: unknown activation policy {word!r}; levels (most precise first): {', '.join(policy_levels())} (data/formats.json activation_policy)")
  return w


def policy_switch() -> str: return table()["activation_policy"]["switch"]["env"]


def run_policy(env:Any = None) -> str:
  """The run's level from its one switch (GGML_ACTIVATION_POLICY) in env (default: this process's environment)."""
  return policy_level((os.environ if env is None else env).get(policy_switch()), policy_switch())


def allows(level:str, tag:Any) -> bool:
  """Whether a run at level may select a route tagged tag (a level allows itself and every more precise one)."""
  order = policy_levels()
  return order.index(policy_level(tag)) <= order.index(policy_level(level))


def role_ceiling(role:Any) -> str:
  """A weight use's ceiling by its role kind (fine RoleClass value, else the coarse group), else the table's unlisted level."""
  t = table()["activation_policy"]["role_ceilings"]
  if role in t["roles"]: return t["roles"][role]
  from boltbeam.vocab import role_group_of
  return t["roles"].get(role_group_of(str(role)), t["unlisted"])


def effective(level:Any, roles:Any = ()) -> str:
  """The most precise of the run's level and every role's ceiling: a fused route's uses take the intersection (NInfer)."""
  order = policy_levels()
  return order[min([order.index(policy_level(level))] + [order.index(role_ceiling(r.get("role") if isinstance(r, dict) else r)) for r in roles or ()])]


def criterion(level:Any) -> dict[str, Any]:
  """The criterion row a route's declared level is judged by (exact: the fp64 gate; below: divergence then lossy-gate)."""
  lv = policy_level(level)
  return {"level": lv, **next(r for r in table()["activation_policy"]["levels"] if r["name"] == lv)["criterion"]}


def route_refusal(entry:Any, env:Any = None, roles:Any = None) -> str | None:
  """None when a route (an entry tagged activation_policy, absent = exact) may be selected under the run's switch and its
  roles' ceilings (roles: the entry's own `roles` when None; an entry naming none is held to the switch alone), else the
  words it is refused with."""
  entry, run = entry or {}, run_policy(env)
  tag, roles = policy_level(entry.get("activation_policy"), "entry activation_policy"), (entry.get("roles") or ()) if roles is None else roles
  if allows(eff := effective(run, roles), tag): return None
  return f"route {entry.get('id', '?')} declares activation policy {tag}, below {eff} (run {policy_switch()}={run}" + \
         (f", role ceilings {', '.join(f'{r}={role_ceiling(r)}' for r in roles)}" if roles else "") + ")"
