"""Refused: a command that cannot answer (an unknown target, a folder that is not a run, a chip with no ceiling).

One exception for every screen command and the limit below them (roofline/limit.py), so a caller catches one class.
"""


class Refused(Exception):
  """A command that cannot answer: an unknown target, a folder that is not a run, a chip with no ceiling."""


OWNER_ONLY_WORDS = "owner-only tool, not in this build"


def owner_import(module:str, *names:str):
  """Owner tooling (the region search, the generator glue, the owner's analyses: exp only) where it is present: the
  module, or its names in order (one name: the object). Where the module is absent (main, the public mirror), Refused
  naming it, never a guess; any other import failure propagates."""
  import importlib
  try:
    mod = importlib.import_module(module)
  except ModuleNotFoundError as e:
    if e.name and (module == e.name or module.startswith(e.name + ".")):
      raise Refused(f"{module}: {OWNER_ONLY_WORDS}") from None
    raise
  got = tuple(getattr(mod, n) for n in names)
  return mod if not names else got[0] if len(got) == 1 else got


def owner_present(module:str):
  """An optional owner feature a product path only reads when it is there (a qualified host table's record): the module,
  or None where the module is absent; any other import failure propagates."""
  import importlib
  try:
    return importlib.import_module(module)
  except ModuleNotFoundError as e:
    if e.name and (module == e.name or module.startswith(e.name + ".")):
      return None
    raise


def box(key:str) -> str | None:
  """One of the owner's machine conventions (data/box.json: owner data, exp only), home-expanded; None where the file is
  absent (main): the caller's environment variable names it, else the feature is off or refused by name."""
  import json, os, pathlib
  path = pathlib.Path(__file__).resolve().parents[1] / "data" / "box.json"
  value = json.loads(path.read_text()).get(key) if path.exists() else None
  return os.path.expanduser(value) if value else None


class OwnerRowsAbsent(Refused):
  """A row or key of a two-file table that lives in its owner file, asked for where that file is absent (main)."""


class _OwnerKeys(dict):
  """A table level whose declared keys are owner rows: reading one ([], get, in) where the owner file is absent refuses
  by name, so no caller takes a missing owner row for an empty one."""
  def _check(self, k):
    absent = self.__dict__.get("absent", ())
    if k in absent or isinstance(k, str) and _hashed(k) in absent:
      raise OwnerRowsAbsent(f"{self.__dict__['where']} {k}: owner rows ({self.__dict__['why']}): {OWNER_ONLY_WORDS}")
  def __getitem__(self, k): self._check(k); return super().__getitem__(k)
  def get(self, k, default=None): self._check(k); return super().get(k, default)
  def __contains__(self, k): self._check(k); return super().__contains__(k)


def _hashed(name:str) -> str:
  """A declared owner key written as its hash, so the public file need not spell an owner row's name (sha256:<hex>)."""
  import hashlib
  return "sha256:" + hashlib.sha256(name.encode()).hexdigest()


def _merge(pub:dict, own:dict, where:str) -> dict:
  out = dict(pub)
  for k, v in own.items():
    if k not in out: out[k] = v
    elif isinstance(out[k], dict) and isinstance(v, dict): out[k] = _merge(out[k], v, f"{where}.{k}")
    elif isinstance(out[k], list) and isinstance(v, list): out[k] = out[k] + v
    else: raise ValueError(f"{where}.{k}: set by both the public and the owner file")
  return out


def _owner_half(path):
  import json, pathlib
  path = pathlib.Path(path)
  pub_raw = path.read_bytes()
  pub = json.loads(pub_raw)
  decl = pub.get("owner_rows") if isinstance(pub, dict) else None
  own = path.with_name(decl["file"]) if decl else None
  return path, pub_raw, pub, decl, (own if own and own.exists() else None)


def owner_rows(path) -> dict:
  """One table in up to two files: <name>.json (public: main ships it) and, beside it, the owner file its `owner_rows`
  names ({"file", "why", "keys": [[key, ...], ...]}: exp only). Present, the owner file is merged in (dicts by key,
  lists appended after the public rows; a leaf both set is refused) and must hold every declared key; absent, each
  declared key refuses by name (OwnerRowsAbsent) where it is read. A file with no `owner_rows` is read as it is."""
  import json
  path, _, pub, decl, own = _owner_half(path)
  if not decl: return pub
  keys = [tuple(k) for k in decl["keys"]]
  def at(t, k):
    for p in k:
      if isinstance(t, dict) and p not in t and p.startswith("sha256:"):
        p = next((n for n in t if _hashed(n) == p), p)
      if not isinstance(t, dict) or p not in t: return None
      t = t[p]
    return t
  if own:
    o = json.loads(own.read_bytes())
    if bad := [k for k in keys if at(o, k) is None or at(pub, k) is not None]:
      raise ValueError(f"{path.name} owner_rows: {'.'.join(bad[0])} must be in {own.name} only")
    return _merge(pub, o, path.name)
  parents: dict = {}
  for k in keys: parents.setdefault(k[:-1], set()).add(k[-1])
  for parent in sorted(parents, key=len, reverse=True):
    node = _OwnerKeys(at(pub, parent) if parent else pub)
    node.__dict__.update(absent=parents[parent], why=decl["why"], where=".".join((path.name,) + parent))
    if parent: at(pub, parent[:-1])[parent[-1]] = node
    else: pub = node
  return pub



def owner_merged(*parts:dict) -> dict:
  """{**a, **b, ...} that keeps the parts' owner-row marks (an _OwnerKeys level's absent keys still refuse by name)."""
  out = {}
  for x in parts: out.update(x)
  marked = [x for x in parts if isinstance(x, _OwnerKeys)]
  if not marked: return out
  node = _OwnerKeys(out)
  node.__dict__.update({**marked[0].__dict__, "absent": set().union(*(m.__dict__.get("absent", ()) for m in marked))})
  return node


def owner_rows_sha256(path) -> str:
  """The identity of a two-file table: its public file's bytes, then its owner file's where present (a pin over the
  table covers both halves)."""
  from boltbeam.core.canonical import sha256_hex
  _, pub_raw, _, _, own = _owner_half(path)
  return sha256_hex(pub_raw + (b"\n" + own.read_bytes() if own else b""))
