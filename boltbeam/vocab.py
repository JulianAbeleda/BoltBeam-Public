"""Centralized authority for BoltBeam vocabularies.

Per coding-principles.md ("Centralize authority"): every verdict, artifact kind, ledger status, guardrail
state, reachability class, tier, workload, and schema id lives HERE and is imported everywhere else. No module
may invent a parallel string vocabulary. Adding a value = editing this file, not scattering literals.

Enums subclass (str, Enum) so members are JSON-serializable and compare equal to their string value on Python
3.10+ (the project's floor), without needing 3.11 StrEnum.
"""
from __future__ import annotations

from enum import Enum


class Verdict(str, Enum):
  """The only verdicts an evaluator/decision may emit (audit-brain-build-scope 'Verdict Vocabulary')."""
  DIAGNOSTIC = "diagnostic"                              # explains a bottleneck, not a candidate
  CANDIDATE = "candidate"                                # worth measuring, not promoted
  PROMOTE = "promote"                                    # passes correctness/route/speed/memory/rollback
  REFUTE = "refute"                                      # failed the relevant gate with firm evidence
  DEFER = "defer"                                        # promising but blocked by a named capability
  INCONCLUSIVE = "inconclusive"                          # evidence insufficient or noisy
  SEARCH_SPACE_INCOMPLETE = "search-space-incomplete"    # needed knob not expressible yet
  ADAPTER_INCOMPLETE = "adapter-incomplete"              # artifact cannot be safely read yet


class Tier(str, Enum):
  """Speed-movement tier (thresholds live in boltbeam/eval/thresholds.py)."""
  A = "A"          # broad win, default-promotable if guardrails pass
  B = "B"          # residual win, promotable with clean rollback + no protected regression
  C = "C"          # diagnostic only unless strategic
  NONE = "none"


class OperandStrategy(str, Enum):
  """Exclusive software transport selected for one semantic kernel operand."""
  REGISTER_RESIDENT = "register_resident"
  LDS_STAGED = "lds_staged"
  CACHE_STREAMED = "cache_streamed"
  RELOADED = "reloaded"
  UNKNOWN = "unknown"


class ServingTier(str, Enum):
  """Physical tier serving operand traffic; deliberately orthogonal to OperandStrategy."""
  REGISTER = "register"
  SCRATCH = "scratch"
  LDS = "lds"
  L0 = "l0"
  L1 = "l1"
  L2 = "l2"
  LAST_LEVEL_CACHE = "last_level_cache"
  DRAM = "dram"
  HOST = "host"
  UNKNOWN = "unknown"


class EvidenceConfidence(str, Enum):
  HIGH = "high"
  MEDIUM = "medium"
  LOW = "low"
  UNKNOWN = "unknown"


class Workload(str, Enum):
  DECODE = "decode"
  PREFILL = "prefill"
  SESSION = "session"  # a chat session at depth: the turn, decode, the KV cache, compaction (collectors/session.py)
  REPLAY = "replay"  # a recorded session replayed on the user's own server, per turn against the roofline (collectors/replay.py)


class Architecture(str, Enum):
  """Derived architecture class (audit A2). Metadata-first, tensor-shape fallback second. `unknown_transformer`
  is not a crash — it yields an honest incomplete profile the downstream must not treat as dense."""
  DENSE_DECODER = "dense_decoder"
  MOE_DECODER = "moe_decoder"
  HYBRID_DECODER = "hybrid_decoder"
  HYBRID_MOE_DECODER = "hybrid_moe_decoder"
  ENCODER_DECODER = "encoder_decoder"
  UNKNOWN_TRANSFORMER = "unknown_transformer"


class RoleClass(str, Enum):
  """Fine-grained tensor role taxonomy (audit A1). This is the richest role model; the coarse grouped roles
  used by the search space are DERIVED from these via ROLE_GROUP_OF. Classification (name -> RoleClass) lives
  in profile/roles.py; the vocabulary and the fine->coarse map live here as the single authority."""
  ATTENTION_Q = "attention_q"
  ATTENTION_K = "attention_k"
  ATTENTION_V = "attention_v"
  ATTENTION_O = "attention_o"
  ATTENTION_QKV = "attention_qkv"    # one fused q, k and v projection (`attn_qkv`): one tensor, one GEMV
  ATTENTION_GATE = "attention_gate"  # the output gate projection beside it (`attn_gate`, gated attention / delta net)
  ATTENTION_KV_A = "attention_kv_a"  # latent attention's (MLA) compressed K and V and shared rope key (`attn_kv_a_mqa`)
  ATTENTION_KV_B = "attention_kv_b"  # its up-projection of the latent to every head's K and V (`attn_kv_b`)
  FFN_GATE = "ffn_gate"
  FFN_UP = "ffn_up"
  FFN_DOWN = "ffn_down"
  LM_HEAD = "lm_head"
  EMBEDDING = "embedding"
  NORM = "norm"
  MOE_ROUTER = "moe_router"
  MOE_EXPERT_GATE = "moe_expert_gate"
  MOE_EXPERT_UP = "moe_expert_up"
  MOE_EXPERT_DOWN = "moe_expert_down"
  MOE_SHARED_EXPERT_GATE = "moe_shared_expert_gate"
  MOE_SHARED_EXPERT_UP = "moe_shared_expert_up"
  MOE_SHARED_EXPERT_DOWN = "moe_shared_expert_down"
  SSM_PROJECTION = "ssm_projection"  # an ssm matrix no pattern names: its coarse role is its tensor's name (`ssm_dt`)
  SSM_IN = "ssm_in"                  # the state-space input projection (`ssm_in`: x, z, B, C and dt in one matrix)
  SSM_OUT = "ssm_out"                # the state-space output projection
  SSM_ALPHA = "ssm_alpha"            # the decay gate projection of a gated delta net
  SSM_BETA = "ssm_beta"              # the update gate projection beside it, the same shape
  SSM_CONV = "ssm_conv"
  SSM_STATE = "ssm_state"
  SSM_SCAN = "ssm_scan"
  # a hyper-connection mixer's matrices: they mix the residual streams, no FFN or attention (llama.cpp
  # models/qwen4exp.cpp build_hc_mix). Its low-rank down and up before each layer's token mixer (`hc_attn_*`), before
  # its FFN (`hc_ffn_*`) and before the head (`output_hc_*`); its inject (`hc_*_inject`, 4 rows), no limit role
  HYPER_CONNECTION_ATTN = "hyper_connection_attn"
  HYPER_CONNECTION_FFN = "hyper_connection_ffn"
  HYPER_CONNECTION_INJECT = "hyper_connection_inject"
  HYPER_CONNECTION_HEAD = "hyper_connection_head"
  PER_LAYER_EMBEDDING = "per_layer_embedding"  # a per-layer embedding's key and value projections (`ple_key`, `ple_value`):
                                               # they read the layer's own token embedding (llama.cpp qwen4exp build_ple)
  ATTENTION_INDEXER = "attention_indexer"  # a sparse attention's indexer (`indexer.q_proj`, `indexer.k_proj`): it scores
                                           # which cached blocks attention reads; not attention's own q or k
  OTHER = "other"


class RoleGroup(str, Enum):
  """Coarse grouped roles — the DERIVED views the search space and candidate manifest key off. The four dense
  legacy groups (attn_qo, attn_kv, ffn_gate_up, ffn_down) are preserved byte-for-byte; the rest generalize the
  taxonomy (MoE groups added by A5)."""
  ATTN_QO = "attn_qo"
  ATTN_KV = "attn_kv"
  ATTN_QKV = "attn_qkv"
  ATTN_GATE = "attn_gate"
  FFN_GATE_UP = "ffn_gate_up"
  FFN_DOWN = "ffn_down"
  LM_HEAD = "lm_head"
  EMBEDDING = "embedding"
  NORM = "norm"
  MOE_ROUTER = "moe_router"
  MOE_EXPERT_GATE_UP = "moe_expert_gate_up"
  MOE_EXPERT_DOWN = "moe_expert_down"
  MOE_SHARED_EXPERT_GATE_UP = "moe_shared_expert_gate_up"
  MOE_SHARED_EXPERT_DOWN = "moe_shared_expert_down"
  SSM_PROJECTION = "ssm_projection"  # an ssm tensor of unknown shape; a matrix of known shape is named after its tensor
  SSM_IN = "ssm_in"
  SSM_OUT = "ssm_out"
  SSM_ALPHA_BETA = "ssm_alpha_beta"  # alpha and beta collapse as k and v do: two launches of one program, one shape
  SSM_CONV = "ssm_conv"
  SSM_STATE = "ssm_state"
  SSM_SCAN = "ssm_scan"
  HYPER_CONNECTION_ATTN = "hyper_connection_attn"  # a group per stage: a profile row is one (group, shape, format)
  HYPER_CONNECTION_FFN = "hyper_connection_ffn"
  HYPER_CONNECTION_INJECT = "hyper_connection_inject"
  HYPER_CONNECTION_HEAD = "hyper_connection_head"
  ATTN_INDEXER = "attn_indexer"
  PER_LAYER_EMBEDDING = "per_layer_embedding"
  OTHER = "other"


# fine RoleClass -> coarse RoleGroup (the derived grouped view). q/o collapse to attn_qo, k/v to attn_kv, and
# gate/up to *_gate_up exactly as the shipped dense pipeline did; MoE fine roles collapse to MoE groups.
ROLE_GROUP_OF: dict[str, str] = {
  RoleClass.ATTENTION_Q.value: RoleGroup.ATTN_QO.value,
  RoleClass.ATTENTION_O.value: RoleGroup.ATTN_QO.value,
  RoleClass.ATTENTION_K.value: RoleGroup.ATTN_KV.value,
  RoleClass.ATTENTION_V.value: RoleGroup.ATTN_KV.value,
  RoleClass.ATTENTION_KV_A.value: RoleGroup.ATTN_KV.value,
  RoleClass.ATTENTION_KV_B.value: RoleGroup.ATTN_KV.value,
  RoleClass.ATTENTION_QKV.value: RoleGroup.ATTN_QKV.value,
  RoleClass.ATTENTION_GATE.value: RoleGroup.ATTN_GATE.value,
  RoleClass.FFN_GATE.value: RoleGroup.FFN_GATE_UP.value,
  RoleClass.FFN_UP.value: RoleGroup.FFN_GATE_UP.value,
  RoleClass.FFN_DOWN.value: RoleGroup.FFN_DOWN.value,
  RoleClass.LM_HEAD.value: RoleGroup.LM_HEAD.value,
  RoleClass.EMBEDDING.value: RoleGroup.EMBEDDING.value,
  RoleClass.NORM.value: RoleGroup.NORM.value,
  RoleClass.MOE_ROUTER.value: RoleGroup.MOE_ROUTER.value,
  RoleClass.MOE_EXPERT_GATE.value: RoleGroup.MOE_EXPERT_GATE_UP.value,
  RoleClass.MOE_EXPERT_UP.value: RoleGroup.MOE_EXPERT_GATE_UP.value,
  RoleClass.MOE_EXPERT_DOWN.value: RoleGroup.MOE_EXPERT_DOWN.value,
  RoleClass.MOE_SHARED_EXPERT_GATE.value: RoleGroup.MOE_SHARED_EXPERT_GATE_UP.value,
  RoleClass.MOE_SHARED_EXPERT_UP.value: RoleGroup.MOE_SHARED_EXPERT_GATE_UP.value,
  RoleClass.MOE_SHARED_EXPERT_DOWN.value: RoleGroup.MOE_SHARED_EXPERT_DOWN.value,
  RoleClass.SSM_PROJECTION.value: RoleGroup.SSM_PROJECTION.value,
  RoleClass.SSM_IN.value: RoleGroup.SSM_IN.value,
  RoleClass.SSM_OUT.value: RoleGroup.SSM_OUT.value,
  RoleClass.SSM_ALPHA.value: RoleGroup.SSM_ALPHA_BETA.value,
  RoleClass.SSM_BETA.value: RoleGroup.SSM_ALPHA_BETA.value,
  RoleClass.SSM_CONV.value: RoleGroup.SSM_CONV.value,
  RoleClass.SSM_STATE.value: RoleGroup.SSM_STATE.value,
  RoleClass.SSM_SCAN.value: RoleGroup.SSM_SCAN.value,
  RoleClass.HYPER_CONNECTION_ATTN.value: RoleGroup.HYPER_CONNECTION_ATTN.value,
  RoleClass.HYPER_CONNECTION_FFN.value: RoleGroup.HYPER_CONNECTION_FFN.value,
  RoleClass.HYPER_CONNECTION_INJECT.value: RoleGroup.HYPER_CONNECTION_INJECT.value,
  RoleClass.HYPER_CONNECTION_HEAD.value: RoleGroup.HYPER_CONNECTION_HEAD.value,
  RoleClass.ATTENTION_INDEXER.value: RoleGroup.ATTN_INDEXER.value,
  RoleClass.PER_LAYER_EMBEDDING.value: RoleGroup.PER_LAYER_EMBEDDING.value,
  RoleClass.OTHER.value: RoleGroup.OTHER.value,
}


# The coarse roles whose weights a decode reads once per token as one matrix-vector product each: the roles of the
# roofline limit (kernel_analysis/theoretical_roofline.model_roofline), of the per-role tables and of the pairing by
# bytes and count (collectors/attribution.py). Those tables key on (role, quant), so two different tensors of one
# quant must be two names here: the 27B hybrid's `ssm_out` (5120x6144) and `ssm_alpha`/`ssm_beta` (48x5120) are both
# Q8_0 and collapsed into one row while both were `ssm_projection`.
#   MoE: the router (`ffn_gate_inp`) and the shared experts are one GEMV per layer. A routed expert stack (rank 3,
#   n experts) is read k of n per token (expert_used_count, profile/weight_ledger.reads_per_token), and the engine
#   launches it once per layer: one launch reads k experts' bytes (llama.cpp mul_mat_id).
#   ssm: an ssm matrix of known shape that no pattern names is a GEMV role named after its tensor (`ssm_dt`):
#   is_weight_gemv_role. Conv, state and scan tensors, and an ssm tensor of unknown shape, are not GEMV roles.
#   A hyper-connection mixer's down and up and a sparse attention's indexer projections are read once per token each,
#   as their own matrix-vector launches (Flash-Next's H200 llama.cpp capture). The mixer's inject (4 rows) is read too,
#   but is vector-like and under 1 MiB: the ledger's small_vector exclusion, as the shared expert's gate vector, so no
#   limit role (its 4-block launch is floor-bound, where the walk's M = 1 bytes order does not hold).
WEIGHT_GEMV_ROLES: tuple[str, ...] = (
  RoleGroup.ATTN_QO.value, RoleGroup.ATTN_KV.value, RoleGroup.ATTN_QKV.value, RoleGroup.ATTN_GATE.value,
  RoleGroup.FFN_GATE_UP.value, RoleGroup.FFN_DOWN.value, RoleGroup.LM_HEAD.value,
  RoleGroup.SSM_IN.value, RoleGroup.SSM_OUT.value, RoleGroup.SSM_ALPHA_BETA.value,
  RoleGroup.MOE_ROUTER.value, RoleGroup.MOE_EXPERT_GATE_UP.value, RoleGroup.MOE_EXPERT_DOWN.value,
  RoleGroup.MOE_SHARED_EXPERT_GATE_UP.value, RoleGroup.MOE_SHARED_EXPERT_DOWN.value,
  RoleGroup.HYPER_CONNECTION_ATTN.value, RoleGroup.HYPER_CONNECTION_FFN.value, RoleGroup.HYPER_CONNECTION_HEAD.value,
  RoleGroup.ATTN_INDEXER.value, RoleGroup.PER_LAYER_EMBEDDING.value,
)
_ROLE_GROUPS = frozenset(g.value for g in RoleGroup)


def is_weight_gemv_role(role:str) -> bool:
  """True for a coarse role the decode reads once per token as a matrix-vector product: a WEIGHT_GEMV_ROLES name, or
  an ssm matrix named after its tensor (an `ssm_*` name that is no fixed group: profile/roles.py gives it only to a
  rank-two ssm matrix)."""
  return role in WEIGHT_GEMV_ROLES or (role.startswith("ssm_") and role not in _ROLE_GROUPS)


# Where a role runs within one layer of a block, in the block's own data flow (collectors/pairing.py): the
# projections that read the layer's input run before the block's kernels; the gate projection may run on either
# side (an engine computes it when it needs it); the output projection and the FFN run after, in this order; the head
# runs once per call, after the last layer. Keyed by the fine RoleClass. A coarse group whose classes sit at
# different stages (attn_qo: q reads the input, o writes the output) holds one launch per class per layer.
# A hyper-connection mixer runs before the token mixer (mix_in, the layer's input side), before the FFN (mix_out, after
# the out projection) and before the head (on the tail). Each mixer's inject (4 rows, the scatter weights) is read when
# its combine needs it (llama.cpp models/qwen4exp.cpp build_hc_combine): the token mixer's after the block's out
# projection (out), the FFN's after the FFN, its routed and shared experts both (mix_post, pruned with the FFN). It is no
# limit role (WEIGHT_GEMV_ROLES), but a prefill runs it as a matrix kernel the walk pairs: PREFILL_ONLY_CLASSES names the
# class and the classes its one profile row (both tensors, one shape and format) is split into, one per mixer
# (prefill.prefill_roles). A sparse attention's indexer reads the layer's input before attention reads the cache (in). A
# per-layer embedding (PLE) layer's key and value read that layer's token embedding first, before its mixer (ple).
STAGE: dict[str, str] = {
  "per_layer_embedding": "ple",
  "hyper_connection_attn": "mix_in",
  "attention_q": "in", "attention_k": "in", "attention_v": "in", "attention_qkv": "in",
  "attention_kv_a": "in", "attention_kv_b": "in", "attention_indexer": "in",
  "ssm_in": "in", "ssm_alpha": "in", "ssm_beta": "in", "ssm_projection": "in",
  "attention_gate": "gate",
  "attention_o": "out", "ssm_out": "out", "hyper_connection_inject_attn": "out",
  "hyper_connection_ffn": "mix_out",
  "ffn_gate": "ffn_in", "ffn_up": "ffn_in", "moe_router": "ffn_in", "moe_expert_gate": "ffn_in", "moe_expert_up": "ffn_in",
  "moe_shared_expert_gate": "ffn_in", "moe_shared_expert_up": "ffn_in",
  "ffn_down": "ffn_out", "moe_expert_down": "ffn_out", "moe_shared_expert_down": "ffn_out", "hyper_connection_inject_ffn": "mix_post",
  "lm_head": "head", "hyper_connection_head": "head",
}
STAGES: tuple[str, ...] = ("ple", "mix_in", "in", "gate", "out", "mix_out", "ffn_in", "ffn_out", "mix_post", "head")  # in a layer's order
STAGE_SIDE: dict[str, str | None] = {"ple": "input", "mix_in": "input", "in": "input", "gate": None, "out": "output", "mix_out": "output",
                                     "ffn_in": "output", "ffn_out": "output", "mix_post": "output", "head": "tail"}  # None: either side of the block
OUTPUT_ORDER: tuple[str, ...] = ("gate", "out", "mix_out", "ffn_in", "ffn_out", "mix_post")  # the output side's data flow
# stages whose rows read no output of the layer before (a per-layer embedding reads its own token lookup): the engine may
# run them anywhere before the layer (llama.cpp ran Flash-Next's layer-1 PLE between layer 0's routed and shared
# experts), so the gap's order neither binds nor is set by them
UNORDERED_STAGES: tuple[str, ...] = ("ple",)
# classes a prefill pairs although they are no limit role: a matrix the ledger counts as a small vector at one token,
# which a chunk of tokens runs as a matrix kernel (Flash-Next's mixer inject: a cutlass GEMM of N = 4 at 2,048 tokens),
# each with the classes its profile row is split into, evenly (one tensor per class in every layer)
PREFILL_ONLY_CLASSES: dict[str, tuple[str, ...]] = {"hyper_connection_inject": ("hyper_connection_inject_attn", "hyper_connection_inject_ffn")}
# a shared expert is an FFN beside the routed one (either may run first): the FFN stages keep their order within each
FFN_BRANCH: dict[str, str] = {c: "shared_expert" for c in ("moe_shared_expert_gate", "moe_shared_expert_up", "moe_shared_expert_down")}

# A model's layer sequence, when its config names each layer's block (Jamba's and Nemotron 3.5's layers_block_type,
# Nemotron-H's hybrid_override_pattern letters): the loaders record it in the walk's kinds (metadata.layers.sequence,
# profile/loaders._layers_from_config). A block kind's layers are marked by their kernels (collectors/pairing.BLOCKS); a
# layer of the other kinds (a standalone expert layer, a dense FFN layer) has no block and runs between the blocks
# around it, holding the rows of LAYER_CLASSES. A block type the table lacks records no sequence: the walk then goes
# by counts, as for a model whose config names none.
LAYER_KIND_OF_BLOCK: dict[str, str] = {"mamba": "recurrent", "mamba2": "recurrent", "attention": "attention", "moe": "moe", "mlp": "ffn"}
HYBRID_PATTERN: dict[str, str] = {"M": "mamba", "*": "attention", "-": "mlp", "E": "moe"}
LAYER_CLASSES: dict[str, tuple[str, ...]] = {
  "moe": ("moe_router", "moe_expert_gate", "moe_expert_up", "moe_expert_down",
          "moe_shared_expert_gate", "moe_shared_expert_up", "moe_shared_expert_down"),
  "ffn": ("ffn_gate", "ffn_up", "ffn_down"),
}


def role_group_of(role_class:str) -> str:
  """Coarse grouped role for a fine RoleClass value (defaults to 'other' for unknown input)."""
  return ROLE_GROUP_OF.get(role_class, RoleGroup.OTHER.value)


def role_group_members(group:str) -> tuple[str, ...]:
  """The fine RoleClass values that collapse into a coarse group (the derived-view membership)."""
  return tuple(rc for rc, g in ROLE_GROUP_OF.items() if g == group)


# Shared coarse-role priority table used by the two role rankers in analyze.py and workflow/analyze.py
# (_rank_by_memory_cost and _rank_by_routability). Both formerly hardcoded this same name->priority mapping;
# it is one rule (which coarse role sorts before which, all else equal) and now has one owner. Unlisted
# roles rank last (see ROLE_RANK_DEFAULT). This is orthogonal to each ranker's quant-priority axis, which is
# genuinely different between the two (memory cost vs. route support) and stays local to each caller.
ROLE_RANK_ORDER: dict[str, int] = {
  RoleGroup.ATTN_KV.value: 0,
  RoleGroup.FFN_DOWN.value: 1,
  RoleGroup.FFN_GATE_UP.value: 2,
  RoleGroup.ATTN_QO.value: 3,
  RoleGroup.LM_HEAD.value: 4,
}
ROLE_RANK_DEFAULT = 8


def role_rank_priority(role:str) -> int:
  """Shared coarse-role ordering rule: lower sorts first. Roles absent from ROLE_RANK_ORDER rank last
  (ROLE_RANK_DEFAULT). Used identically by both _rank_by_memory_cost (boltbeam/analyze.py) and
  _rank_by_routability (boltbeam/workflow/analyze.py); those two functions differ only on the quant axis."""
  return ROLE_RANK_ORDER.get(role, ROLE_RANK_DEFAULT)


def is_moe_role(role_class_or_group:str) -> bool:
  """True for any MoE fine role or MoE coarse group (router / expert / shared-expert)."""
  return role_class_or_group.startswith("moe_")


def is_ssm_role(role_class_or_group:str) -> bool:
  """True for any state-space / DeltaNet fine role or coarse group."""
  return role_class_or_group.startswith("ssm_")


def architecture_compatible(candidate_architectures:tuple[str, ...], architecture:str | None) -> bool:
  """Whether an arch-scoped candidate may apply to a model architecture.

  Hybrid decoder profiles inherit the dense decoder route surface for their attention/dense/shared roles.
  Hybrid-MoE profiles additionally inherit MoE route templates for expert/router roles. Keeping this relation
  centralized avoids copying every dense/MoE candidate row for each hybrid architecture variant.
  """
  if not architecture or not candidate_architectures:
    return True
  expanded = {architecture}
  if architecture == Architecture.HYBRID_DECODER.value:
    expanded.add(Architecture.DENSE_DECODER.value)
  if architecture == Architecture.HYBRID_MOE_DECODER.value:
    expanded.update({Architecture.DENSE_DECODER.value, Architecture.MOE_DECODER.value,
                     Architecture.HYBRID_DECODER.value})
  return bool(expanded & set(candidate_architectures))


class TinygradArtifactKind(str, Enum):
  """Raw tinygrad artifact families BoltBeam v1 can ingest (audit-brain-build-scope BB0)."""
  DECODE_ROLE_ATTRIBUTION = "decode_role_attribution"
  DECODE_REDUCE_SOURCE_TRACE = "decode_reduce_source_trace"
  DECODE_RUNTIME_OVERHEAD = "decode_runtime_overhead"
  DECODE_WD = "decode_wd"
  PREFILL_AUTHORITY = "prefill_authority"
  PROMOTION_GATE = "promotion_gate"
  CEILING_REPORT = "ceiling_report"
  COMPILER_PATHOLOGY = "compiler_pathology"   # tinygrad.compiler_pathology.v1 disasm/resource artifact
  KV_CTX_SLOPE = "kv_ctx_slope"               # tinygrad.llama_kv_ctx_slope.v1 long-context KV slope artifact
  REG_SCALAR_LOWERING = "reg_scalar_lowering" # tinygrad.reg_scalar_lowering.v1 REG/reduction-accumulator lowering repro


class RowKind(str, Enum):
  """Normalized evidence row kinds (what a single normalized measurement describes)."""
  ROLE_ATTRIBUTION = "role_attribution"       # per-role wall share / bandwidth
  REDUCE_SOURCE = "reduce_source"             # a reduce kernel attributed to a source op
  RUNTIME_OVERHEAD = "runtime_overhead"       # host-sync vs GPU wall separation
  WD_SPEED = "wd_speed"                       # whole-decode tok/s (W==D)
  PREFILL_SPEED = "prefill_speed"             # whole-prefill tok/s
  CEILING = "ceiling"                         # roofline / Amdahl derived
  COMPILER_PATHOLOGY = "compiler_pathology"   # per-kernel resource/timing diagnostic row
  KV_CTX_SLOPE = "kv_ctx_slope"               # ms/token = A + B*ctx for a KV cache dtype pair
  COMPILER_LOWERING = "compiler_lowering"     # a generated-UOp compile/lowering outcome (compile_ok/numeric_ok/accum state)


class KVPolicyClass(str, Enum):
  """Quantized KV cache policy classes (kv-cache-quantization-policy-scope.md)."""
  STORAGE_WIN_SPEED_LOSS = "KV_STORAGE_WIN_SPEED_LOSS"
  STORAGE_WIN_SPEED_WIN = "KV_STORAGE_WIN_SPEED_WIN"
  CAPACITY_ONLY = "KV_CAPACITY_ONLY"
  FASTPATH_MISSING = "KV_FASTPATH_MISSING"
  MIXED_FASTPATH_UNKNOWN = "KV_MIXED_FASTPATH_UNKNOWN"
  INCONCLUSIVE = "KV_INCONCLUSIVE"


class PracticalRooflineClass(str, Enum):
  """Practical-roofline classification for promotion/route-family closeout."""
  PROMOTABLE = "PRACTICAL_ROOFLINE_PROMOTABLE"
  CLOSEOUT = "PRACTICAL_ROOFLINE_CLOSEOUT"
  HEADROOM_REMAINS = "HEADROOM_REMAINS"
  INCONCLUSIVE = "PRACTICAL_ROOFLINE_INCONCLUSIVE"


class TargetCapability(str, Enum):
  """Target capability keys stored in data/targets.json."""
  SAME_TYPE_QUANT_KV_FLASH_FASTPATH = "same_type_quant_kv_flash_fastpath"
  MIXED_QUANT_KV_FLASH_FASTPATH = "mixed_quant_kv_flash_fastpath"
  KV_QUANT_SPEED_RESIDUAL_REQUIRED = "kv_quant_speed_residual_required"
  KV_QUANT_QUALITY_GATE_REQUIRED = "kv_quant_quality_gate_required"


class PathologyClass(str, Enum):
  """Compiler pathology classifications (compiler-pathology-diagnostics-scope.md CP2)."""
  REGALLOC_SPILL = "REGALLOC_SPILL"           # scratch_bytes > 0 → spills to global memory
  BARRIER_EXPLOSION = "BARRIER_EXPLOSION"     # barrier_count far above expected
  LDS_OR_MEMORY_OVERHEAD = "LDS_OR_MEMORY_OVERHEAD"  # LDS/VMEM traffic dominates without spill
  LOOP_LOWERING_BAD = "LOOP_LOWERING_BAD"     # static instruction ratio >> math ops
  VECTOR_LOAD_LOST = "VECTOR_LOAD_LOST"       # emitted vector_load_bits < expected
  WAITCNT_BAD = "WAITCNT_BAD"                 # waitcnt density anomalously high
  NATIVE_ISA_ORACLE_NEEDED = "NATIVE_ISA_ORACLE_NEEDED"  # timing known but no resource rows yet
  STRUCTURAL_ROUTE_REFUTED = "STRUCTURAL_ROUTE_REFUTED"  # oracle also slow; route is structurally bad
  UNKNOWN = "UNKNOWN"                         # resource rows present but no class matches


class LedgerStatus(str, Enum):
  """Durable status a route/candidate holds in the ledger."""
  PROMOTED = "promoted"
  REFUTED = "refuted"
  DEFERRED = "deferred"
  SEARCH_SPACE_INCOMPLETE = "search-space-incomplete"
  CANDIDATE = "candidate"


class Guardrail(str, Enum):
  """The promotion guardrails (audit-brain-build-scope BB5). Each resolves to a GuardrailState."""
  CORRECTNESS = "correctness"
  ROUTE_BOUND = "route_bound"
  SPEED = "speed"
  MEMORY_FIT = "memory_fit"
  FALLBACK = "fallback"
  DETERMINISM = "determinism"
  ROLLBACK = "rollback"
  # mechanism check for reduce-elimination candidates: the targeted reduce bucket must actually shrink in the
  # before/after profile, not merely a faster tok/s number (which attention timing can produce by confound).
  REDUCE_ELIMINATED = "reduce_eliminated"


class GuardrailState(str, Enum):
  PASS = "pass"
  FAIL = "fail"
  UNKNOWN = "unknown"


class Reachability(str, Enum):
  """Search-space reachability classes (audit-brain-build-scope BB10). This is the codegen-directive signal."""
  REACHABLE = "reachable"
  EMITTER_BLOCKED = "emitter-blocked"
  PRIMITIVE_MISSING = "primitive-missing"
  TARGET_INCOMPLETE = "target-incomplete"
  REFUTED_BY_LEDGER = "refuted-by-ledger"


class BackendStatus(str, Enum):
  """How far a target backend is actually built (audit A6). Only `complete` targets can promote a route;
  descriptor-only targets carry capability data but have no evaluator yet, so their routes are
  target-backend-incomplete, never promoted."""
  COMPLETE = "complete"
  DESCRIPTOR_ONLY = "descriptor_only"
  UNSUPPORTED = "unsupported"


class QuantSupport(str, Enum):
  """How far the quant capability rows (data/formats.json) can reason about a quant (audit A3)."""
  SUPPORTED = "supported"                 # in the registry AND has at least one route family
  KNOWN_NO_ROUTE = "known_no_route"       # in the registry but no route family emitted yet (pending)
  UNSUPPORTED = "unsupported_quant"       # not in the registry -> search-space-incomplete, never silent


class Confidence(str, Enum):
  MEASURED = "measured"
  DERIVED = "derived"
  MODELED = "modeled"
  IMPORTED = "imported"        # historical seed, not freshly measured by BoltBeam
  ASSUMED = "assumed"


# ---- schema ids (the durable boundary; bump the trailing version to break compatibility) -------------------
SCHEMA_MODEL_PROFILE = "boltbeam.model_profile.v1"
SCHEMA_NORMALIZED_EVIDENCE = "boltbeam.normalized_evidence.v1"
SCHEMA_CANDIDATE_DECISION = "boltbeam.candidate_decision.v1"
SCHEMA_ROUTE_LEDGER_ENTRY = "boltbeam.route_ledger_entry.v1"
SCHEMA_ROUTE_LEDGER_SUMMARY = "boltbeam.route_ledger_summary.v1"
SCHEMA_ARTIFACT_CACHE = "boltbeam.artifact_cache.v1"
SCHEMA_CEILING_REPORT = "boltbeam.ceiling_report.v1"
SCHEMA_CANDIDATE_MANIFEST = "boltbeam.candidate_manifest.v1"
SCHEMA_QUANT_REGISTRY = "boltbeam.formats.v1"  # the capabilities live in data/formats.json
SCHEMA_TARGET_REGISTRY = "boltbeam.target_registry.v1"
SCHEMA_REACHABILITY_REPORT = "boltbeam.reachability_report.v1"
SCHEMA_EVIDENCE_BUNDLE = "boltbeam.evidence_bundle.v1"
SCHEMA_INGEST_ERROR = "boltbeam.ingest_error.v1"
SCHEMA_RUN_MANIFEST = "boltbeam.run_manifest.v1"
SCHEMA_WEIGHT_INVENTORY = "boltbeam.weight_inventory.v1"
SCHEMA_WORKLOAD_PROFILE = "boltbeam.workload_profile.v1"
SCHEMA_HARDWARE_PROFILE = "boltbeam.hardware_profile.v1"
SCHEMA_RUNTIME_PROFILE = "boltbeam.runtime_profile.v1"
SCHEMA_PROVIDER_CAPABILITIES = "boltbeam.provider_capabilities.v1"
SCHEMA_SCAN_EVIDENCE = "boltbeam.scan_evidence.v1"
SCHEMA_MEASUREMENT_PLAN = "boltbeam.measurement_plan.v1"
SCHEMA_ANALYSIS_REPORT = "boltbeam.analysis_report.v1"
SCHEMA_OUTPUT_MANIFEST = "boltbeam.output_manifest.v1"
SCHEMA_PROBE_REQUEST = "boltbeam.probe_request.v1"
SCHEMA_PROBE_EVIDENCE = "boltbeam.probe_evidence.v1"
SCHEMA_PRIMITIVE_PROFILE = "boltbeam.primitive_profile.v1"
SCHEMA_TRACE_REQUEST = "boltbeam.trace_request.v1"
SCHEMA_TRACE_EXECUTION_PROFILE = "boltbeam.trace_execution_profile.v1"
SCHEMA_TIMING_TRACE = "boltbeam.timing_trace.v1"
SCHEMA_TUI = "boltbeam.tui.v1"  # every document the screen seam prints (python -m boltbeam.workflow.screen)
SCHEMA_TIMING_PROFILE = "boltbeam.timing_profile.v1"
SCHEMA_HW_TRACE = "boltbeam.hw_trace.v1"
# SCHEMA_PROFILER_CAPABILITIES / SCHEMA_COUNTER_REGISTRY are owned by profiler/ (capabilities.py,
# counters.py); re-exported here for callers that import the whole schema vocabulary from one place.
from boltbeam.profiler.capabilities import SCHEMA_PROFILER_CAPABILITIES  # noqa: E402
from boltbeam.profiler.counters import SCHEMA_COUNTER_REGISTRY  # noqa: E402
SCHEMA_PROFILER_REPORT = "boltbeam.profiler_report.v1"
SCHEMA_HW_TRACE_COMPARE = "boltbeam.hw_trace_compare.v1"
SCHEMA_SUBSTRATE_COMPARE = "boltbeam.substrate_compare.v1"
SCHEMA_RUNNER_PLAN = "boltbeam.runner_plan.v1"
SCHEMA_MATCHED_CONTROL_PROTOCOL = "boltbeam.matched_control_protocol.v1"
SCHEMA_MATCHED_CONTROL_ROW = "boltbeam.matched_control_row.v1"
SCHEMA_MATCHED_CONTROL_SUMMARY = "boltbeam.matched_control_summary.v1"
SCHEMA_RUNTIME_OUTPUT_IDENTITY = "boltbeam.runtime_output_identity.v1"
SCHEMA_TINYGRAD_GRAPH_ADMISSION_CENSUS = "tinygrad.graph_admission_census.v1"
SCHEMA_REPLAY_AB_PROTOCOL = "boltbeam.replay_ab_protocol.v1"
SCHEMA_REPLAY_AB_ROW = "boltbeam.replay_ab_row.v1"
SCHEMA_SPEND_PROBE = "boltbeam.spend_probe.v1"  # collectors/load_probe.py: one load probe, read by workflow/spend.py
SCHEMA_SESSION_AB = "boltbeam.session_ab.v1"  # collectors/session_ab.py: a paired session benchmark's one record
SCHEMA_KERNELS_FOR_BUILD = "boltbeam.kernels_for_build.v1"  # workflow/builds.kernels: carried.json, what a list made again for a build kept or changed
SCHEMA_SESSION_COMPARE = "boltbeam.session_compare.v1"  # workflow/session_compare.py: replies and draft schedules of session_ab runs, across runs and machines
SCHEMA_LOSSY_JUDGED = "boltbeam.lossy_judged.v1"  # eval/lossy_gate.py: a lossy gate's quality and divergence judged from its evidence
SCHEMA_LOSSY_JUDGED3 = "boltbeam.lossy_judged.v3"  # eval/lossy_gate.judge_family, judge_suite: version 3, the test by kind of change
SCHEMA_REPLAY_AB_SUMMARY = "boltbeam.replay_ab_summary.v1"
SCHEMA_EXECUTION_BRIDGE_REQUEST = "execution_bridge.request.v1"
SCHEMA_EXECUTION_BRIDGE_RESULT = "execution_bridge.result.v1"
SCHEMA_TINYGRAD_KV_CTX_SLOPE = "tinygrad.llama_kv_ctx_slope.v1"
SCHEMA_TINYGRAD_REG_SCALAR_LOWERING = "tinygrad.reg_scalar_lowering.v1"
SCHEMA_FACT = "boltbeam.fact.v1"
SCHEMA_SYSTEM_SNAPSHOT = "boltbeam.system_snapshot.v1"
# LDS-vs-L2 analysis pipeline (docs/lds-vs-l2-analysis-scope-20260712.md)
SCHEMA_WS_SWEEP_REQUEST = "boltbeam.ws_sweep_request.v1"
SCHEMA_WS_SWEEP_SAMPLES = "boltbeam.ws_sweep_samples.v1"
SCHEMA_MEMORY_HIERARCHY_PROFILE = "boltbeam.memory_hierarchy_profile.v1"
SCHEMA_LDS_L2_CANDIDATE = "boltbeam.lds_l2_candidate.v1"
SCHEMA_EXPERIMENT_MANIFEST = "boltbeam.experiment_manifest.v1"
SCHEMA_EVIDENCE_REQUIREMENTS = "boltbeam.evidence_requirements.v1"
SCHEMA_KERNEL_EVIDENCE = "boltbeam.kernel_evidence.v1"
SCHEMA_KERNEL_ANALYSIS = "boltbeam.kernel_analysis.v1"
SCHEMA_KERNEL_RECOMMENDATION = "boltbeam.kernel_recommendation.v1"
SCHEMA_KERNEL_EVIDENCE_REQUEST_SET = "boltbeam.kernel_evidence_request_set.v1"
SCHEMA_THEORETICAL_ROOFLINE = "boltbeam.theoretical_roofline.v1"
# NOTE: SCHEMA_TINYGRAD_ARTIFACT_INDEX was removed — it was never referenced (no index emitter/consumer
# exists), so per "centralize authority / no dead vocabulary" it is dropped rather than kept as a stub.
# tools/ same-run promotion pipeline (outstanding-fixes-scope-20260731.md item 2): these scripts mint
# artifacts inside the boltbeam.* namespace, so the ids they claim are defined here even though the scripts
# themselves are gate/evidence checkers rather than CandidateDecision producers.
#
# These ids name a KIND of gate, never the model under test. A schema id carrying a model name cannot
# describe a second model, which is what forced a per-model copy of each script; the model, target, quant
# and context ladder are fields of the artifact instead. See docs/task_workflow/output/
# model-agnostic-same-run-tools-20260731.md.
SCHEMA_ROUTE_PROMOTION_GATE = "boltbeam.route_promotion_gate.v1"
SCHEMA_FUSED_ROUTE_PROMOTION = "boltbeam.fused_route_promotion.v1"
SCHEMA_PREFILL_ROLE_ACCOUNTING = "boltbeam.prefill_role_accounting.v1"
SCHEMA_SAME_RUN_PARITY = "boltbeam.same_run_parity.v1"
SCHEMA_QUANT_COMPARISON_PREPARATION = "boltbeam.quant_comparison_preparation.v1"
SCHEMA_SAME_RUN_MEASUREMENT = "boltbeam.same_run_measurement.v1"
SCHEMA_SAME_RUN_PREPARATION = "boltbeam.same_run_preparation.v1"
SCHEMA_DOCTOR = "boltbeam.doctor.v1"  # cli/doctor.py: the machine report
SCHEMA_ENGINES = "boltbeam.engines.v1"  # collectors/engine_scan.py: the saved engine scan
SCHEMA_ENGINE_BUILDS = "boltbeam.engine_builds.v1"  # collectors/engine_builds.py: each engine's current build here


def enum_values(enum_cls:type[Enum]) -> list[str]:
  """String values of an enum, for schema `enum` blocks and validation messages."""
  return [m.value for m in enum_cls]
