"""The weight ledger: every tensor in the file, counted in the decode limit or excluded with a stated reason.

The limit (kernel_analysis/theoretical_roofline.model_roofline) is the weight bytes a decode reads per token. The rule:
every weight the decode reads once per token counts in it. A tensor the classifier (profile/roles.py) maps, by its name
and shape, to a limit role (vocab.is_weight_gemv_role) is counted through the profile's roles: a matrix once per token,
a MoE expert stack k of its n experts per token (reads_per_token). Every other tensor is still counted,
as the row "unclassified weight: <tensor name pattern>" with its bytes and count, unless one of the stated exclusions
below applies. An unrecognised tensor never drops out of the limit: the 27B hybrid's recurrent-block matrices
(5.9 GB per token) once did, and the limit read 137 tok/s against a truth of 92.8.

The exclusions, each with its reason (EXCLUSIONS):

    row_gather       token_embd: the decode reads one row of the table per token, not the table. When the file has no
                     output head the table is the output head, read whole, and it is counted.
    small_vector     a vector, or a matrix with a side under VECTOR_SIDE (norm, bias, conv taps, per-head scale),
                     under SMALL_BYTES per tensor.
    inactive_experts an expert stack (rank 3, n experts): the decode reads expert_used_count of them per token, so
                     the other n - k are not read. The k are counted; without expert_used_count all n are counted.
                     The engine launches the stack once per layer, and that one launch reads the k experts' bytes
                     (llama.cpp mul_mat_id: on CUDA one mul_mat_vec_q with grid.y = k, on Metal one mul_mv_id
                     dispatch over k), so the stack's calls per token are its tensor count, not count x k.
    draft_layer      a multi-token-prediction block (`<arch>.nextn_predict_layers`, the file's last blocks): a
                     speculative draft head that a prompt's prefill and a decode without speculation never run.

The invariant (check): bytes counted in the limit + bytes excluded with a reason = total tensor bytes in the file, and
that total fills the file's data region to within its alignment padding. The counted bytes are read back from the
profile's own limit roles, not from this ledger's view of them, so a reader that drops a tensor breaks the sum. The
profile writer refuses with the difference named.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable, Mapping

from boltbeam.profile.decode_roles import GGML_TYPE_NAMES, _physical_bytes
from boltbeam.profile.roles import VECTOR_SIDE, is_expert_role, role_from_tensor_name
from boltbeam.vocab import is_ssm_role, is_weight_gemv_role

SMALL_BYTES = 1 << 20  # 1 MiB per tensor: below this a vector-like tensor is a stated exclusion
UNCLASSIFIED = "unclassified weight"

EXCLUSIONS = {
  "row_gather": "token_embd is read as one row per token (a gather), not as the table; the output head is its own tensor",
  "small_vector": f"vector-like (rank 1, or a side under {VECTOR_SIDE}) and under {SMALL_BYTES >> 20} MiB per tensor: "
                  "a norm, bias, conv tap or scale",
  "inactive_experts": "expert stack: only expert_used_count of the experts are read per token; the rest are not read",
  "draft_layer": "a multi-token-prediction block (nextn_predict_layers): a speculative draft head the prefill and a "
                 "decode without speculation never run",
}


class WeightLedgerError(ValueError):
  """The limit's bytes and the file's bytes do not add up: the profile is refused. formats names the weight formats
  BoltBeam has no block layout for, when that is why (a screen says it in a line); empty otherwise."""
  def __init__(self, message:str, formats:Iterable[str] = ()):
    super().__init__(message)
    self.formats = tuple(formats)


def name_pattern(name:str) -> str:
  """The tensor name with its block index replaced: blk.12.ssm_in.weight -> blk.*.ssm_in.weight."""
  return re.sub(r"(?<=\.)\d+(?=\.)", "*", name)


def draft_blocks(kv:Mapping[str, Any], arch:str | None) -> tuple[str, ...]:
  """The name prefixes (blk.N.) of a multi-token-prediction head's blocks: the last `<arch>.nextn_predict_layers`."""
  n, blocks = int(kv.get(f"{arch}.nextn_predict_layers") or 0), int(kv.get(f"{arch}.block_count") or 0)
  return tuple(f"blk.{i}." for i in range(blocks - n, blocks)) if 0 < n < blocks else ()


def is_limit_role_tensor(name:str, dims:tuple[int, ...]) -> bool:
  """True for a tensor the profile's roles carry into the limit: a rank-two weight of a limit role, or a rank-three
  expert stack of one. The same test gguf.profile_from_gguf applies (a `.weight`, or any ssm tensor)."""
  role = role_from_tensor_name(name, dims)
  rank_ok = len(dims) == 2 or (len(dims) == 3 and is_expert_role(role))
  return is_weight_gemv_role(role) and rank_ok and (name.endswith(".weight") or is_ssm_role(role))


def experts_read(kv:Mapping[str, Any], arch:str | None, n_expert:int) -> int:
  """The experts of an n-expert stack the decode reads per token: expert_used_count, or all n without it."""
  k = _expert_used(kv, arch)
  return min(k, n_expert) if k else n_expert


def reads_per_token(role:Mapping[str, Any]) -> int:
  """How many matrices of a profile role's shape the decode reads per token: its tensor count, times the experts
  read per stack for a MoE expert role (count x k of n). Its launches per token stay its count (one launch per
  stack reads its k experts)."""
  count = int(role.get("count") or 1)
  return count * int(role.get("experts_read") or role.get("n_expert") or 1) if role.get("n_expert") else count


def _ngram_metadata(kv,arch):
  """The n-gram head layout (one row per head, gathered): any of its head keys present. ngram_size (with conv_kernel)
  alone is the older single-row layout (qwen4exp header-main.json): one table row a token, the plain row_gather below."""
  return any(f"{arch}.ple.{key}" in kv for key in ("heads_per_ngram","head_offsets","head_vocab_sizes"))


def indexed_embedding(kv,arch,name,dims,typ):
  """Selected payload, distinct from resident storage. One row per n-gram head, shared by PLE consumers."""
  if name!="per_layer_token_embd.weight" or not _ngram_metadata(kv,arch): return None
  def field(key):
    k=f"{arch}.{key}"
    if k not in kv: raise WeightLedgerError(f"{name}: missing {k} for indexed gather")
    return kv[k]
  n,h,d=(field(k) for k in ("ple.ngram_size","ple.heads_per_ngram","embedding_length_per_layer_input"))
  if any(type(v)!=int or v<1 for v in (n,h,d)) or n<2 or len(dims)!=2 or dims[0]!=d:
    raise WeightLedgerError(f"{name}: invalid n-gram geometry or row width")
  heads=(n-1)*h
  offsets,sizes=field("ple.head_offsets"),field("ple.head_vocab_sizes")
  for values,minimum in ((offsets,0),(sizes,1)):
    if not isinstance(values,list) or len(values)!=heads or any(type(i)!=int or i<minimum for i in values):
      raise WeightLedgerError(f"{name}: expected {heads} head offsets and vocabulary sizes")
  ranges=sorted((o,o+s) for o,s in zip(offsets,sizes))
  if ranges[-1][1]>dims[1] or any(a[1]>b[0] for a,b in zip(ranges,ranges[1:])):
    raise WeightLedgerError(f"{name}: overlapping or out-of-bounds ranges require actual row IDs")
  size=_physical_bytes(d,typ,tensor_name=name)
  return dict(tensor_name=name,ngram_size=n,heads_per_ngram=h,selected_rows=heads,row_bytes=size,
              logical_bytes_per_token=heads*size,resident_bytes=dims[1]*size)


def _vector_like(dims:tuple[int, ...]) -> bool:
  return len(dims) <= 1 or min(int(d) for d in dims) < VECTOR_SIDE


def _expert_used(kv:Mapping[str, Any], arch:str | None) -> int | None:
  k = kv.get(f"{arch}.expert_used_count") if arch else None
  return int(k) if isinstance(k, int) and k > 0 else None


def build(kv:Mapping[str, Any], tensors:Iterable[tuple[str, tuple[int, ...], int, int]], *, arch:str | None,
          data_bytes:int | None = None, alignment:int = 32) -> dict[str, Any]:
  """Sort every tensor of the file into the limit's roles, an unclassified counted row, or a stated exclusion."""
  tensors = list(tensors)
  gathers = []
  has_head = any(role_from_tensor_name(n, tuple(d)) == "lm_head" for n, d, *_ in tensors)
  k_used, drafts = _expert_used(kv, arch), draft_blocks(kv, arch)
  total = limit_bytes = limit_tensors = limit_stacks = 0
  counted: dict[tuple, dict[str, Any]] = {}
  excluded: dict[tuple, dict[str, Any]] = {}
  notes: list[str] = []

  def exclude(pattern:str, reason:str, nbytes:int, detail:str | None = None) -> None:
    row = excluded.setdefault((pattern, reason, detail), {"pattern": pattern, "reason": reason, "why": detail or EXCLUSIONS[reason],
                                                          "tensors": 0, "bytes": 0})
    row["tensors"] += 1
    row["bytes"] += nbytes

  unsized: list[dict[str, Any]] = []
  for name, dims, typ, _off in tensors:
    dims = tuple(int(d) for d in dims)
    try:
      nbytes = _physical_bytes(math.prod(dims) if dims else 1, typ, tensor_name=name)
    except ValueError as exc:  # a type with no block layout: its bytes are unknown, said, never guessed into a sum
      unsized.append({"tensor_name": name, "ggml_type": typ, "why": str(exc)})
      continue
    total += nbytes
    role, pattern = role_from_tensor_name(name, dims), name_pattern(name)
    if name.startswith(drafts):
      exclude(".".join(name.split(".")[:2]) + ".*", "draft_layer", nbytes)
      continue
    if gather:=indexed_embedding(kv,arch,name,dims,typ):
      gathers.append(gather)
      exclude(pattern,"row_gather",nbytes,f"{gather['selected_rows']} selected rows, {gather['logical_bytes_per_token']} logical bytes/token outside the GEMM limit")
      continue
    if name=="per_layer_token_embd.scale" and _ngram_metadata(kv,arch) and dims==(1,) and GGML_TYPE_NAMES[typ]=="F32":
      exclude(pattern,"small_vector",nbytes,"scalar applied after embedding lookup")
      continue
    if is_limit_role_tensor(name, dims):
      limit_tensors += 1
      if len(dims) == 3:  # an expert stack, GGUF ne = [in, out, n_expert]: k of n counted, the rest excluded
        n_expert, limit_stacks = dims[2], limit_stacks + 1
        reads = experts_read(kv, arch, n_expert)
        if reads < n_expert:
          exclude(pattern, "inactive_experts", nbytes // n_expert * (n_expert - reads),
                  f"{n_expert - reads} of {n_expert} experts not read per token (expert_used_count {reads})")
        nbytes = nbytes // n_expert * reads
      limit_bytes += nbytes
      continue
    if role == "embedding" and has_head:
      exclude(pattern, "row_gather", nbytes)
      continue
    if nbytes < SMALL_BYTES and _vector_like(dims) and role != "embedding":  # a tied head is never "small"
      exclude(pattern, "small_vector", nbytes)
      continue
    cols = dims[0] if dims else 1
    reads, note = 1, None
    if len(dims) == 3 and "expert" in role and "shared" not in role:  # GGUF ne = [in, out, n_expert]
      n_expert, rows = dims[2], dims[1]
      reads = min(k_used, n_expert) if k_used else n_expert
      note = f"{reads} of {n_expert} experts read per token" + ("" if k_used else " (no expert_used_count: all counted)")
      if reads < n_expert:
        exclude(pattern, "inactive_experts", nbytes // n_expert * (n_expert - reads),
                f"{n_expert - reads} of {n_expert} experts not read per token (expert_used_count {reads})")
      nbytes = nbytes // n_expert * reads
    else:
      rows = math.prod(dims[1:]) if len(dims) > 1 else 1
    if role == "embedding":
      note = "no output head in the file: the output head reads this table whole"
    key = (pattern, typ, rows, cols)
    row = counted.setdefault(key, {"role": f"{UNCLASSIFIED}: {pattern}", "pattern": pattern, "classifier_role": role,
                                   "quant": GGML_TYPE_NAMES.get(typ, f"GGML_{typ}"), "ggml_type": typ, "rows": rows,
                                   "cols": cols, "tensors": 0, "count": 0, "bytes": 0, "note": note})
    row["tensors"] += 1
    row["count"] += reads
    row["bytes"] += nbytes
  if unsized:
    notes.append(f"{len(unsized)} tensors have a type with no block layout, so their bytes are unknown and neither in "
                 "the limit nor in the file total: the limit is incomplete")
  if not k_used and (limit_stacks or any("expert" in r["classifier_role"] and "shared" not in r["classifier_role"] for r in counted.values())):
    notes.append(f"{arch}.expert_used_count is absent, so every expert of every stack is counted")
  unclassified = sorted(counted.values(), key=lambda r: -r["bytes"])
  dropped = sorted(excluded.values(), key=lambda r: -r["bytes"])
  out = {
    "rule": "every tensor in the file is counted in the limit or excluded with a stated reason",
    "tensor_count": len(tensors), "total_bytes": total,
    "limit_role_tensors": limit_tensors, "limit_role_bytes": limit_bytes,
    "unclassified": unclassified,
    "unclassified_tensors": sum(r["tensors"] for r in unclassified),
    "unclassified_bytes": sum(r["bytes"] for r in unclassified),
    "excluded": dropped, "excluded_bytes": sum(r["bytes"] for r in dropped),
    "unsized": unsized, "exclusion_rules": dict(EXCLUSIONS), "notes": notes,
  }
  if gathers: out["indexed_gathers"]=gathers
  out["counted_bytes"] = limit_bytes + out["unclassified_bytes"]
  if data_bytes is not None and data_bytes > 0:
    out["file"] = {"data_bytes": int(data_bytes), "alignment": int(alignment), "padding_bytes": int(data_bytes) - total}
  elif data_bytes is not None:  # a shape-only file (synth/): the table is checked, there is no data region to check it against
    out["file"] = {"data_bytes": 0, "alignment": int(alignment), "header_only": True}
  return out


def check(ledger:Mapping[str, Any], roles:Iterable[Any]) -> None:
  """The invariant: the bytes the limit counts (the profile's own limit roles plus the unclassified rows) plus the bytes
  excluded with a reason equal every tensor byte in the file, and those fill the file's data region but for padding.
  Raises WeightLedgerError naming the difference."""
  if ledger.get("unsized"):
    raise WeightLedgerError("weight ledger incomplete: tensors have unknown block layouts: " +
                            ", ".join(r["tensor_name"] for r in ledger["unsized"]),
                            sorted({GGML_TYPE_NAMES.get(r["ggml_type"], f"GGML type {r['ggml_type']}") for r in ledger["unsized"]}))
  from_roles = 0
  for r in roles:
    role = r if isinstance(r, Mapping) else r.to_json()
    if not is_weight_gemv_role(str(role.get("role"))):
      continue
    try:
      from_roles += _physical_bytes(int(role["rows"]) * int(role["cols"]), int(role["ggml_type"]),
                                    tensor_name=str(role.get("tensor_name"))) * reads_per_token(role)
    except ValueError:  # unsized: listed in ledger["unsized"] and left out of both sides
      continue
  counted = from_roles + int(ledger["unclassified_bytes"])
  diff = counted + int(ledger["excluded_bytes"]) - int(ledger["total_bytes"])
  if diff:
    raise WeightLedgerError(
      f"weight ledger does not add up: counted in the limit {counted} B (limit roles {from_roles} B, unclassified "
      f"{ledger['unclassified_bytes']} B) + excluded {ledger['excluded_bytes']} B = {counted + int(ledger['excluded_bytes'])} B, "
      f"file tensors {ledger['total_bytes']} B: {'+' if diff > 0 else ''}{diff} B "
      f"({'counted twice' if diff > 0 else 'dropped without a reason'}); the ledger's limit roles say {ledger['limit_role_bytes']} B")
  f = ledger.get("file")
  if f and not f.get("header_only") and not ledger.get("unsized"):
    slack = int(f["data_bytes"]) - int(ledger["total_bytes"])
    if slack < 0 or slack > int(f["alignment"]) * max(int(ledger["tensor_count"]), 1):
      raise WeightLedgerError(f"weight ledger does not add up: the tensor table holds {ledger['total_bytes']} B but the "
                              f"file's data region is {f['data_bytes']} B ({slack:+d} B beyond alignment padding of "
                              f"{f['alignment']} B per tensor): a tensor is missing from the table or mis-sized")


def summary_line(ledger:Mapping[str, Any]) -> str:
  """One line for inspect: what is unclassified (counted) and what is excluded, in GB per token."""
  gb = lambda b: f"{b / 1e9:.2f} GB" if b >= 1e7 else f"{b / 1e6:.2f} MB"
  head = (f"weights: {gb(ledger['counted_bytes'])} per token counted in the limit, {gb(ledger['excluded_bytes'])} "
          f"excluded with a reason, {gb(ledger['total_bytes'])} in the file")
  n = ledger["unclassified_tensors"]
  unc = (f"{n} tensors, {gb(ledger['unclassified_bytes'])} per token, not classified; counted in the limit"
         if n else "0 tensors not classified")
  return f"{head}; {unc}"


def detail_lines(ledger:Mapping[str, Any]) -> list[str]:
  """The unclassified rows and the exclusions, one line each."""
  out = [f"  unclassified weight: {r['pattern']} {r['quant']} x{r['tensors']}, {r['bytes'] / 1e6:.2f} MB per token"
         + (f" ({r['note']})" if r.get("note") else "") for r in ledger["unclassified"]]
  out += [f"  excluded {r['reason']}: {r['pattern']} x{r['tensors']}, {r['bytes'] / 1e6:.2f} MB: {r['why']}"
          for r in ledger["excluded"]]
  out += [f"  note: {n}" for n in ledger.get("notes") or []]
  return out


def facts(ledger:Mapping[str, Any] | None) -> dict[str, Any] | None:
  """The ledger as the run's results carry it beside the limit: the totals, the line, and the rows."""
  if not ledger:
    return None
  keep = ("total_bytes", "counted_bytes", "limit_role_bytes", "unclassified_bytes", "unclassified_tensors", "excluded_bytes")
  return {**{k:ledger[k] for k in (*keep,"indexed_gathers") if k in ledger}, "line": summary_line(ledger),
          "unclassified": [{k: r[k] for k in ("pattern", "quant", "tensors", "count", "bytes", "classifier_role")}
                           for r in ledger["unclassified"]],
          "excluded": [{k: r[k] for k in ("pattern", "reason", "tensors", "bytes")} for r in ledger["excluded"]],
          "notes": list(ledger.get("notes") or [])}


def _verify_weights(path):
  """Return unique target weight objects, grouped by the operation that reads them."""
  import json
  from boltbeam.profile.gguf import header_of
  with path.open("rb") as f:
    magic = f.read(8)
    if magic == b"NINFER\x00\x03":
      length = int.from_bytes(f.read(8), "little")
      if not 0 < length <= min(64 << 20, path.stat().st_size - 32):
        raise ValueError("invalid NInfer object directory size")
      f.seek(32)
      doc = json.loads(f.read(length))
  if magic.startswith(b"GGUF"):
    h = header_of(str(path))
    meta, arch = h["header"], h["architecture"]
    if arch != "qwen4exp":
      raise ValueError(f"verify weight roles unsupported for {arch}")
    layers = meta[arch+".block_count"] - meta[arch+".nextn_predict_layers"]
    total, used = meta[arch+".expert_count"], meta[arch+".expert_used_count"]
    sizes = {name: size for name, _, _, size in h["tensors"]}
    def group(prefix, names):
      return sum(sizes[prefix + n] for n in names.split())
    def layer(i):
      p = f"blk.{i}."
      gdn = p+"attn_qkv.weight" in sizes
      return {
        "hc": [group(p+"hc_"+kind+"_", "down.weight up.weight inject.weight norm.weight") for kind in ("attn", "ffn")],
        "experts": group(p, "ffn_gate_inp.weight ffn_gate_inp_shexp.weight ffn_down_shexp.weight ffn_gate_shexp.weight ffn_up_shexp.weight"),
        "bank": group(p, "ffn_gate_exps.weight ffn_up_exps.weight ffn_down_exps.weight"),
        "recurrent" if gdn else "attention": group(p,
          "ssm_a ssm_conv1d.weight ssm_dt.bias ssm_alpha.weight ssm_beta.weight attn_qkv.weight attn_gate.weight ssm_norm.weight ssm_out.weight"
          if gdn else "attn_q.weight attn_k.weight attn_v.weight attn_output.weight attn_q_norm.weight attn_k_norm.weight indexer.q_proj.weight indexer.k_proj.weight indexer.q_norm.weight indexer.k_norm.weight")}
    boundary = group("", "output.weight output_hc_norm.weight output_hc_down.weight output_hc_up.weight")
  elif magic == b"NINFER\x00\x03":
    cfg = doc["components"]["text"]["config"]
    layers, total, used = (cfg[key] for key in ("num_hidden_layers", "num_experts", "num_experts_per_tok"))
    objects = {o["id"]: o["bytes"] for o in doc["objects"]}
    def group(prefix, names):
      # Q/K/V and gate/up slices can share a single packed object.
      ids = set()
      for name in names.split():
        b = doc["bindings"][prefix + name]
        parts = b.get("parts", [b])
        if not parts:
          raise ValueError(f"empty binding {prefix}{name}")
        ids.update(part["object"] for part in parts)
      return sum(objects[key] for key in ids)
    def layer(i):
      p = f"text/layers/{i}/"
      gdn = p+"gdn/query" in doc["bindings"]
      return {
        "hc": [group(p+kind+"_hc/", "down up inject norm") for kind in ("attention", "moe")],
        "experts": group(p+"moe/", "router shared_score shared/down shared/gate shared/up"),
        "bank": group(p+"moe/experts/", "gate up down"),
        "recurrent" if gdn else "attention": group(p+"gdn/", "query key value z a_projection b_projection output convolution a_log dt_bias norm")
          if gdn else group(p+"attention/", "query key value output output_gate query_norm key_norm index_query index_key index_query_norm index_key_norm")}
    boundary = group("text/", "output_head final_hc/norm final_hc/down final_hc/up")
  else:
    raise ValueError("expected GGUF or NInfer v3 model")
  return [layer(i) for i in range(layers)], total, used, boundary
