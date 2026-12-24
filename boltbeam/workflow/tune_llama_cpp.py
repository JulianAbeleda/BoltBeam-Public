"""The llama.cpp adapter of `boltbeam tune` (workflow/tune.py): the build read for the getenv names compiled into it, the
GGUF's expert bytes and host tables, the offload plan's placement and chunk, a measured point through the real-text
llama-server prefill driver, and the env + flags command.

The build is read, not run: a knob applies when its env-var name is a string in llama-server or the libraries beside it
(getenv literals), so a stock build gets only stock flags, and a v1 pinned-stream build no pin budget."""
from __future__ import annotations

import functools
import itertools
import json
import math
import mmap
import pathlib
import platform
import re
import statistics
import sys
from typing import Any, Callable

from boltbeam import formats
from boltbeam.collectors import capture_settings as cs
from boltbeam.collectors.replay import flag_value
from boltbeam.core.refused import Refused, owner_rows
from boltbeam.roofline import routing_profile as rp

ENGINE = "llama.cpp"
NS = "llama_cpp"
PLACEMENT_FACTS = ("host_expert_bytes",)  # facts that hold only with the experts placed as the command places them
FACTS = {"pin_in_build": "the build can pin host experts at load (LLAMA_WS_PIN_GIB is in it)",
         "prompt_cache_default_bytes": "llama-server's prompt cache in RAM by default (recommend.CACHE_RAM_DEFAULT)",
         "prompt_cache_bytes": "the prompt cache this setup keeps (set by the --cache-ram row)",
         "plan_ubatch": "the chunk the offload plan's prompt limit picks (workflow/offload.prefill_plan)",
         "plan_ubatch_why": "why the plan's chunk: the bytes = compute crossover and the fit (roofline/chunk_size), or why there is none",
         "plan_ubatch_output": "the plan chunk's output label: quality-gated only with gate evidence for that chunk on this model, else untested",
         "plan_ubatch_output_why": "the evidence behind that label, or why there is none",
         "plan_ubatch_candidates": "the memory fit's chunks: the plan's chunk and the smaller ones down to llama-server's default -ub, largest first",
         "plan_ubatch_gains": "each of those chunks' prompt speed over the default -ub's, from the plan's prompt limit (derived, not measured)",
         "routing_note": "a clause from the saved routing profile of this model (how concentrated its expert use is), or empty when there is none",
         "host_tables_resident_bytes": "the host-mapped input tables' rows one prompt reads (one row per token, at least a page each): an estimate",
         "on_card_bytes": "the model's weights on the GPU: the GGUF's tensor bytes less the host experts and the host-mapped tables",
         "kv_cache_bytes": "the KV cache llama.cpp allocates at the context and the command's type (load_facts: the attended layers, a sparse indexer's keys, a quantized type's dequant copy) plus the recurrent state",
         "kv_dequant_bytes": "the f16 copy of one attended layer's K and V a quantized KV cache adds per cell on a backend whose flash attention dequantizes it (kv_shape)",
         "kpool_indexer": "the model has a k-pool sparse attention indexer: its scores and selection masks add to the compute buffer per cell and chunk token",
         "kpool_ratio": "the k-pool indexer's pool ratio: cells per pooled key (the GGUF header's compress ratios)",
         "kpool_cell_bytes": "the compute buffer's bytes per cell and chunk token of a k-pool indexer's scores and masks (the stock path's, or an on mod's row)",
         **{n: f"a figure measured per machine (data/machine_figures.json {n.split('.')[-1]}): this chip's row, else borrowed widened or not used, said" for n in
            ("server_runtime_bytes", "kpool_mask_bytes", "cublas_shared_bytes", "graph_instance_mib", "ws_ring_l3_parts", "ws_ring_chunks", "ckpt_min_head_tokens", "draft_step_bytes")},
         "kv_stream_why": "why the kv-stream mod streams no layer of this model, in words",
         "draft_plane_bytes": "one rollback plane of the target's recurrent state, kept a draft token (0 for a model with none)",
         "indexer_row": "the indexer cache's keys per cell, in key heads of its key length (the stock path's, or an on mod's row)",
         "kv_type": "the KV cache type the command runs, as llama-server spells it",
         "kv_dequant_types": "the block-quantized KV types this command keeps the f16 dequant copy for (an on mod may read some in place)",
         "draft_head_shared": "the draft reads the target's output head, so its own is not loaded (an on mod's row)",
         "mods_on": "the mods the command runs with on: the build has them and their switches are set (mods_on)",
         "first_layers_expert_bytes": "the experts of the model's first N layers, by N (what --n-cpu-moe N keeps in host RAM)",
         "layer_expert_bytes": "each expert layer's experts in bytes, by layer (the GGUF tensor table: what -ot keeps in host RAM per layer)",
         "expert_layer_count": "the model's layers that hold routed experts",
         "layer_reach": "per prompt chunk size, the share of each layer's experts a chunk reaches a forward (a measured routing profile, tokens independent; a looped layer's visits summed, so it can pass 1; None: uniform)",
         "layer_reach_source": "where the per-layer reach came from (a measured routing profile, or uniform routing assumed)",
         "draft_expert_bytes": "one routed expert of the draft head, its rows of every expert tensor and its router row (the draft file's tensors over its expert count)",
         "draft_head_bytes": "the draft file's own output head (what it loads unless an on mod has it read the target's)",
         "draft_input_row_bytes": "the draft's input rows per batch token: the target's hidden state, every stream, in f32",
         "recurrent_state_bytes": "one sequence's recurrent state (the model's profile)",
         "model_context": "the context the model was trained to (the GGUF header's context_length)",
         "kv_layer_elems": "one attended layer's K and V elements per cell (the model's profile)", "kv_stream_layers": "the layers the kv-stream mod streams: the target's sparse-attention layers (the GGUF header's compress_ratios above 0) of an architecture it streams (its spend row's archs), else 0",
         "host_expert_tensors": "the expert tensors this placement keeps in host RAM (a slot holds one)",
         "host_expert_tensor_max_bytes": "the largest of those tensors: a slot grows to the largest it has held",
         "host_expert_layers": "the layers whose experts this placement keeps in host RAM",
         "model_layers": "the model's layers (--n-cpu-moe counts them)",
         "chunk_tokens": "the chunk (-ub) the command runs: the offload plan's, else llama-server's 512",
         "hidden_size": "the model's hidden width", "experts_used": "experts each token is routed to", "expert_ffn": "one expert's FFN width",
         "prompt_compute_ms": "the GPU's compute time for the prompt: a measured time budget's kernel time when one is given, else the prompt limit's (a lower bound)",
         "prompt_compute_source": "where the compute time came from",
         "free_after_load_bytes": "--measure: the GPU's free memory once llama-server has loaded the model",
         "free_after_warm_bytes": "--measure: the GPU's free memory after llama-server read one prompt (its slots and pools grown)",
         "slot_alloc_failures": "--measure: the streamer's failed slot allocations in llama-server's log",
         "logged_compute_buffer_bytes": "--measure: the GPU compute buffer llama-server logged at load",
         "vram_why": "which of the facts the slot count reads could not be read, or empty",
         "fa_modes": "the values this build's -fa takes (its --help)",
         "flash_attn": "the flash attention setting the command runs: the build's default, else the -fa row's value",
         "kv_types": "the KV cache types this build takes (its --help) that it has flash attention kernels for, K and V alike (its GPU library), with the default first",
         "kv_quantized_types": "those of the KV types that are block-quantized",
         "v_quant_needs_fa": "the build refuses a block-quantized V cache with flash attention off (its own error message is in it)",
         "kv_sizes": "the KV cache's bytes per token at each of those types",
         "thread_candidates": "the thread counts a decode sweep tries: the cores sharing one L3, the physical cores and the logical CPUs",
         "fa_default": "the build's own -fa default (its --help)", "kv_default": "the build's own KV cache type default (its --help)",
         "kv_setup": "the KV cache type the Recommended setup's command uses (screen tune --kv), when this build has flash attention kernels for it",
         "kv_setup_from": "where the setup's KV type came from (the Recommended setup's --kv, or the measured runs of this model)",
         "kv_setup_output": "its output label: untested, no agreement gate ran for it", "kv_setup_output_why": "why it is untested",
         "threads_default": "the build's own -t default (its --help)",
         "split_modes": "the ways this build splits the model across GPUs (its --help -sm values)", "split_default": "the build's own -sm default",
        
         "switch_values": "the values an on/off environment switch of a local patch takes",
         "kv_splits": "LLAMA_FATTN_KV_SPLITS' candidates, blocks per output tile, from the verify step's stream-K launch math (kv_split_points)",
         "kv_splits_why": "the launch figures behind them, or why none are derived",
         "per_layer_embd_bytes": "the per-layer token embedding llama.cpp keeps in host RAM and gathers a row of per token and layer",
         "mtp_head": "the multi-token prediction head the command loads (--draft, else the one beside the model)",
         "mtp_k_measured": "the MTP draft count measured on this machine for this model", "mtp_why": "why there is no measured draft count",
         "mtp_says": "where the measured draft count was measured, its speed and spread", "vocab_size": "the model's vocabulary, in tokens",
         "server_slots": "llama-server's slots: -np in --flags, else the requests the setup is stated for (the command passes them as -np)", "draft_tokens": "the draft tokens per step the command runs (--flags' draft count, else the MTP draft count row's; 0 without)",
         "draft_from_flags": "--flags give the draft count (the command's own wins over the row's)",
         "model_thinks": "the model's chat template (the GGUF header) names an end-of-thinking tag llama.cpp's chat parsers know (engines.llama.cpp.thinking)",
         "think_budget_from_flags": "--flags give the thinking budget (the command's own wins over the row's)",
         "think_capped": "a thinking budget is on (the row's, or a budget of 0 or more --flags give) on a model that thinks: llama.cpp then samples every thinking request on the CPU, so -bs does nothing unless the build has the rbudget-backend mod (rbudget_in_build)",
         "rbudget_in_build": "the build keeps backend sampling on under a thinking budget (LLAMA_RBUDGET_BACKEND, arkey_ie_mods host/rbudget-backend, is in it)",
         "backend_sampling": "the command samples on the GPU: -bs in --flags, or the -bs row sets it",
         "flags_given": "the flag names --flags give (a row of one of them stands down: the command's own value wins)",
         "think_budget_why": "why the thinking budget row is not set: the template names no such tag, or --flags give the budget",
         "kv_type_bytes": "bytes per element of each KV cache type this build takes (ggml's block layouts)",
         "kv_elems_per_token": "the KV cache's elements one token adds: K and V of the attended layers (the model's profile) and a sparse indexer's keys (the GGUF header; kv_shape)",
         "draft_kv_elems_per_token": "those the draft head adds: an MTP head's layers at the model's elements per attended layer, a block head's own attended layers",
         "draft_block": "the most one pass of a block draft head drafts (its header's block less its kind's; 0 for any other head)", "draft_block_why": "where the block came from", "draft_kind": "the draft head's kind: mtp, or a block head's (kernel_registry.json llama.cpp decode.block_draft.kinds)", "draft_spec_type": "the --spec-type for the head's kind (engines.llama.cpp.draft.types)", "draft_window_cell_elems": "a block head's windowed layers' K and V elements per cell of its window (0 for none)", "draft_window": "a block head's window, in cells (its header's sliding_window)", "draft_feature_row_bytes": "a block head's target-feature buffer per batch token: its target layers x the target's hidden width, f32 (0 for none)", "batch_default": "the -b the command runs: --flags' (any spelling), else llama-server's default", "swa_pad": "the cells a windowed KV cache is padded to (engines.llama.cpp.draft.swa_pad)", "draft_ks": "a block head's counts the memory fit may choose: none and its block (none when --flags give one)", "draft_kv_flag": "--flags' draft K cache type (-ctkd, any spelling), '' when unset", "kv_from_flags": "--flags give the target's K cache type", "logit_bytes": "a logit's bytes: f32 (ggml_mul_mat's output type)", "draft_logit_rows": "the rows of the output head the draft's logits come from: its own, else the target's (padding included)", "draft_ubatch": "--flags' draft n_ubatch (--spec-draft-n-ubatch), 0 when unset: the target's",
         "draft_weight_bytes": "the draft head's file as it sits on the GPU: its tensors less the host-RAM input tables, and less its output head when the draft reads the target's",
         "mtp_ks": "the draft counts the memory fit may choose: none and each one measured, when a measured one is used",
         "mtp_gains": "each measured draft count's speed over no draft (at the pick's depth, else the nearest it was measured at)",
         "mtp_gain_words": "where each of those speeds was measured, in words",
         "model_file_bytes": "the model's GGUF files on disk, every shard: what the engine maps when it maps the model",
         "load_none_ram_bytes": "what --load-mode none reads into RAM at load: the host experts and the host tables it does not leave mapped (engines.llama.cpp.load_none)",
         "load_modes": "the values this build's -lm takes (its --help)", "job_room_bytes": "the host memory a server started here may be charged: the least room of the limited cgroups above this one and MemAvailable (cache_state.limits)",
         "ckpt_pool_bytes": "the pinned context-checkpoint pool of the ckpt-pinned mod: checkpoints + 1 buffers of one slot's recurrent state (an estimate); 0 when the build lacks the mod"}
NAMES = re.compile(rb"(?:LLAMA|GGML)_[A-Z0-9_]{2,}")  # getenv literals in the build
READ_FROM = "llama.cpp b12257-19-g7592b61d3 (2026-11-10)"  # the build LITERALS and FA_KERNELS were read from: a later build that renames them reads as lacking them, said
LITERALS = {"draft-mtp": rb"adding speculative implementation 'draft-mtp'",  # common/speculative.cpp: llama-server registers the MTP draft type
            "quantized-v-needs-flash-attention": rb"quantized V cache requires flash_attn"}  # src/llama-context.cpp: refused with flash attention off
FA_KERNELS = (re.compile(rb"flash_attn_ext_vecILi\d+ELi\d+EL9ggml_type(\d+)ELS0_(\d+)E"),  # ggml-cuda/fattn-vec.cuh: one CUDA/HIP template instance per (K, V) type id
              re.compile(rb"kernel_flash_attn_ext_vec_([a-z0-9]+(?:_[0-9])?)_dk\d+"))  # ggml-metal: one Metal kernel per type
HELP_TIMEOUT_S = 60  # --help loads no model; a build that has not answered in a minute is hung, and its help is read as empty
GiB = 1 << 30
NP = ("-np", "--parallel")  # llama-server's slots: the command passes the requests the setup is stated for (tools/server/server.cpp:126-134)
CHECK_TOOL = "llama-perplexity (it scores the logits)"  # the output check's tool, in tune's words
def _chips():
  from boltbeam.workflow import chips
  return chips


@functools.lru_cache(maxsize=16)
def machine_figures(chip:str | None, l3_mib:float | None = None) -> tuple[dict[str, Any], tuple]:
  """llama.cpp's machine figures for a chip and an L3 (workflow/figures.py): the facts its formulas read and each figure's
  resolution. The borrowed margin's t is the spend fit's (engines.llama.cpp.spend.same_setup_t)."""
  from boltbeam.workflow import figures
  got, how = figures.facts(ENGINE, {"chip": chip, "l3_mib": l3_mib}, tuple(_row()["spend"]["same_setup_t"]["t"]))
  return got, tuple(how)


def _target_indexer(header):
  """Select target blocks with the same exclusion as the weight ledger and GGUF profile."""
  from boltbeam.profile.weight_ledger import draft_blocks
  meta=header["meta"]
  arch=meta.get("general.architecture")
  drafts=draft_blocks(meta,arch)
  keys={n.split(".indexer.k_proj.")[0] for n,_,_ in header["tensors"] if ".indexer.k_proj." in n and not n.startswith(drafts)}
  ratios=meta.get(f"{arch}.attention.compress_ratios") or []
  if ratios and meta.get(f"{arch}.nextn_predict_layers") and not meta.get(f"{arch}.block_count"):  # no silent all-ratios
    raise ValueError(f"missing {arch}.block_count: the target's compress ratios cannot be told from the next-token blocks'")
  return len(keys),ratios[:int(meta[f"{arch}.block_count"])-len(drafts)] if ratios and meta.get(f"{arch}.block_count") else ratios


def kv_stream_fit(header:dict[str, Any]) -> tuple[int, str]:
  """The layers the kv-stream mod streams and, when none, why: the sparse-attention layers with pooled keys the header
  shows (compress ratios above 0 beside indexer key tensors), then the rest of the shape the mod's own gate reads
  (data/mod_shapes.json kv-stream: its capability and shape, no architecture's name), said when it withholds them. The
  command's K/V type is the spend row's own check (valid), so the shape is read at q8_0 here."""
  from boltbeam.report.plain import words
  from boltbeam.workflow import mods
  w, meta = words()["tune_llama_cpp"], header["meta"]
  keys,ratios=_target_indexer(header)
  n = sum(1 for r in ratios if (r or 0)>0) if keys else 0
  if n and (why := mods.shape_why(ENGINE, "kv-stream", model_shape(header, 0, False))):
    return 0, w["kv_stream_gate"].format(n=n, why=why)
  return n, "" if n else w["kv_stream_shape"]
GATE_CHUNKS = 1  # the output check reads one chunk of the tuned context per document: its second half is what is scored, the depth tune is for


def _flag_of(fact:str) -> str:
  """The flag whose default this fact holds: the row of the knob table that reads its default from it (default_from)."""
  from boltbeam.workflow import tune
  return next(k["name"] for k in tune.knobs(ENGINE) if k.get("default_from") == f"{NS}.{fact}")


def _row() -> dict[str, Any]:
  """This engine's row of the knob table: the names of its draft flags and its per-layer host table."""
  from boltbeam.workflow import tune
  return tune.table()["engines"][ENGINE]


def linked(binary:pathlib.Path, run_command=None) -> list[pathlib.Path]:
  """The ggml and llama libraries a program links, as the loader lists them (ldd on Linux, otool -L on macOS); [] when
  neither tool answers. Read only: the program is not run."""
  from boltbeam.target.hardware import run_tool
  rc, out, _ = (run_command or run_tool)(("otool", "-L", str(binary)) if platform.system() == "Darwin" else ("ldd", str(binary)))
  if rc != 0:
    return []
  found = re.findall(r"(/\S*lib(?:ggml|llama)\S*\.(?:so|dylib)\S*)", out)
  return [pathlib.Path(f) for f in dict.fromkeys(found) if pathlib.Path(f).is_file()]


def detect(server:str | pathlib.Path | None) -> dict[str, Any]:
  """What a llama-server build is, read without running it: the env-var names compiled into it and the libraries beside it
  (each patch's knobs are getenv literals), its backend from those libraries' names and the fork row it matches
  (data/engine_families.json). A Refused when there is no such file."""
  from boltbeam.collectors import llama_server_decode as lsd
  found = lsd.server(server)  # the one build resolver
  if not found:
    raise Refused(f"no llama-server found ({lsd.WHERE}); pass --build PATH")
  p = pathlib.Path(found)
  if not p.is_file():
    raise Refused(f"no llama-server at {p}; pass --build PATH or put llama-server on PATH")
  real = p.resolve()
  dirs = {real.parent, real.parent.parent / "lib"}
  for dep in linked(real):  # a packaged build (Homebrew) keeps ggml and its loadable backends (libexec) apart
    dirs |= {dep.parent, dep.parent.parent / "libexec"}
  files = [real] + sorted(f for d in dirs if d.is_dir() for f in d.iterdir() if f.is_file() and re.search(r"^lib(ggml|llama)\S*\.(so|dylib)", f.name))
  seen, names, libs, where, fa = set(), set(), [], {}, set()
  from boltbeam.workflow import mods
  marks = {m["marker"]: m["marker"].encode() for m in mods.mods(ENGINE) if m.get("marker") and not NAMES.fullmatch(m["marker"].encode())}  # a mod known by a message, not a getenv name
  marks |= {c: c.encode() for v in mods.index().get("versions", []) if v["engine"] == ENGINE and (c := v["base"].get("commit"))}  # the base commit a build was configured with (apply row commit_cmake): which version it is (mods.found)
  for f in files:
    r = f.resolve()
    if r in seen:
      continue
    seen.add(r)
    libs.append(f.name)
    try:
      with open(r, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for m in NAMES.finditer(mm):
          where.setdefault(m.group().decode(), f.name)
        for name, lit in {**{t: b"\0" + t.encode() + b"\0" for t in _row()["draft"]["types"].values()}, **LITERALS, **marks}.items():  # a draft type's name in common/speculative.cpp:72-80's table
          if mm.find(lit) >= 0:
            where.setdefault(name, f.name)
        fa |= fa_kernel_types(mm)
    except (OSError, ValueError):
      continue
  names = set(where)
  joined = " ".join(libs)
  kinds = (("hip", "ggml-hip", "GGML_HIP_"), ("metal", "ggml-metal", "GGML_METAL_"), ("cuda", "ggml-cuda", "GGML_CUDA_"))
  backend = next((k for k, lib, _ in kinds if lib in joined), None) or \
    next((k for k, _, pre in kinds if any(n.startswith(pre) for n in names)), "cpu")  # a HIP build carries GGML_CUDA_ names too
  fork = None
  try:
    from boltbeam.collectors import engine_families
    row = engine_families.build_of(str(p), ENGINE)
    fork = row.get("label") if row and not row.get("provider") else None  # the root row is build_of's fallback, not a match
  except Exception:  # noqa: BLE001  a fork name is a label, never a reason to refuse
    pass
  return {"build": str(p), "files": libs, "features": where, "backend": backend, "fork": fork, "version": None,
          "fa_kv_types": sorted(fa) or None, "source": f"env-var names in {len(libs)} file(s) of the build (no run); messages and kernel names as {READ_FROM} has them"}


def fa_kernel_types(blob) -> set[str]:
  """The KV cache types a GPU library has flash attention kernels for with K and V of that same type (FA_KERNELS), by
  ggml's type names (profile/gguf.GGML_TYPE_NAMES)."""
  from boltbeam.profile.gguf import GGML_TYPE_NAMES
  out = {GGML_TYPE_NAMES.get(int(k), "").lower() for k, v in FA_KERNELS[0].findall(blob) if k == v}
  return (out | {m.decode() for m in FA_KERNELS[1].findall(blob)}) - {""}


def build_help(server:str, run_command=None) -> str:
  """llama-server --help, the build's own list of its flags and the values each takes, with every GPU hidden from it (it
  loads no model and touches no GPU); empty when it does not answer."""
  import os, subprocess
  from boltbeam.target import vendors
  hide = {name: "" for v in vendors.VENDORS.values() for name in v.visible}  # each vendor runtime's own variables that hide its GPUs
  try:
    got = (run_command or (lambda argv: subprocess.run(argv, capture_output=True, text=True, timeout=HELP_TIMEOUT_S, env={**os.environ, **hide})))([server, "--help"])
  except (OSError, subprocess.SubprocessError):
    return ""
  return (got.stdout or "") + (got.stderr or "")


def _help_block(text:str, flag:str) -> list[str]:
  """A flag's lines in --help: its own and the indented ones after it (a deeply indented "- value: ..." list is its own)."""
  lines = text.splitlines()
  at = next((i for i, ln in enumerate(lines) if re.match(rf"\s*(?:\S+,\s*)*{re.escape(flag)}[,\s]", ln + " ")), None)
  return [] if at is None else [lines[at]] + list(itertools.takewhile(lambda ln: not re.match(r"\s{0,7}-", ln) and ln.strip(), lines[at + 1:]))


def help_default(text:str, flag:str) -> str | None:
  """The default a flag's --help states, (default: x) or default: 'x', or a listed value marked "- x (default):"."""
  m = re.search(r"default:\s*'?(-?[a-z0-9_]+)|- ([a-z0-9_]+) \(default\)", " ".join(_help_block(text, flag)))
  return (m.group(1) or m.group(2)) if m else None


def help_choices(text:str, flag:str) -> list[str]:
  """The values a flag takes, read from --help: its [a|b|c] or {a,b,c}, its "allowed values: a, b, ..." (wrapped lines
  joined), or its list of "- value: what it does" lines."""
  block = _help_block(text, flag)
  if not block:
    return []
  if m := re.search(r"\[([a-z0-9_]+(?:\|[a-z0-9_]+)+)\]|\{([a-z0-9_]+(?:,[a-z0-9_]+)+)\}", block[0]):
    return m.group(1).split("|") if m.group(1) else m.group(2).split(",")
  if listed := [m.group(1) for x in block[1:] if (m := re.match(r"\s+- ([a-z0-9_]+)[ :(]", x))]:
    return listed
  joined = " ".join(x.strip() for x in block)
  m = re.search(r"allowed values:\s*(.*?)(?:\(default|$)", joined)
  return [v.strip() for v in m.group(1).split(",") if v.strip()] if m else []


# --- the facts ---------------------------------------------------------------------------------------------------------

def expert_layers(source:str | pathlib.Path) -> dict[str, Any]:
  """Expert bytes per layer in layer order and the experts per layer, from the GGUF tensor table (0 for a dense model). A
  next-token block (weight_ledger.draft_blocks: the header's nextn_predict_layers, which the engine without a draft never
  runs) is no expert layer of the model, the same exclusion as the weight ledger's."""
  from boltbeam.profile.decode_roles import decode_roofline_inventory_from_gguf, read_gguf_metadata
  from boltbeam.profile.weight_ledger import WeightLedgerError, draft_blocks
  p = pathlib.Path(source).expanduser()
  try:
    inv = decode_roofline_inventory_from_gguf(p)
    kv = read_gguf_metadata(p)[0]
    aux = draft_blocks(kv, kv.get("general.architecture"))
  except WeightLedgerError as exc:  # the table was read; a fact it needs is missing or malformed: said by name
    raise Refused(f"{p.name}: {exc}") from exc
  except (OSError, ValueError) as exc:
    raise Refused(f"{p.name}: its GGUF tensor table could not be read (the file is missing, cut short or not a GGUF)") from exc
  per: dict[int, int] = {}
  tensors: list[tuple[int, int]] = []  # (layer, bytes) of each expert tensor: a slot holds one
  n = used = ff = 0
  for t in inv["tensors"]:
    if t.get("n_expert") and not t["tensor_name"].startswith(aux or ("\0",)):
      layer = int(t["tensor_name"].split(".")[1])
      size = t["packed_weight_bytes"] * t["n_expert"] // t["experts_read"]
      per[layer] = per.get(layer, 0) + size
      tensors.append((layer, size))
      n, used, ff = max(n, t["n_expert"]), max(used, t["experts_read"]), max(ff, min(t["shape"]))
  return {"per_layer": [per[k] for k in sorted(per)], "ids": sorted(per), "experts": n, "tensors": tensors, "experts_used": used, "expert_ffn": ff,
          "source": f"{p.name} GGUF tensor table"}


def cpu_moe_layers(ids:list[int], expert_layers:int) -> int:
  """llama.cpp's --n-cpu-moe N keeps the experts of the model's layers 0..N-1 in RAM: N counts the model's layers, dense
  ones included (a model whose first layers are dense has no experts there). The N that puts the first `expert_layers`
  expert layers (in layer order) in RAM."""
  return ids[min(expert_layers, len(ids)) - 1] + 1 if expert_layers > 0 and ids else 0


def kv_shape(profile:dict[str, Any], header:dict[str, Any]) -> dict[str, Any]:
  """llama.cpp's KV cache per token, in elements, as the stock path keeps it: K and V of the attended layers
  (prefill_work's rule), plus a sparse attention indexer's own cache, one key head of its key length per indexer layer,
  as wide as the engine row's stock indexer_row (src/llama-memory-hybrid-idx.cpp:55; measured: 204 MiB of q8_0 indexer
  cache at 65,536 cells beside 816 MiB of KV, Flash-Next IQ1_M on b11571). dequant: one attended layer's K and V, the f16
  copy CUDA flash attention makes of a quantized cache over the context (measured: 2,048 bytes per q8_0 cell over f16,
  same model). idx: the indexer's key elements per cell before that width; ratio: its pool ratio. A mod that changes
  either is a row of engines.llama.cpp.mod_memory (memory_facts). header: offload.header_table."""
  from boltbeam.roofline import prefill_work as pw
  meta, arch = header["meta"], header["meta"].get("general.architecture")
  attn = pw.kv_bytes_per_token(profile, element_bytes=1) or 0.0
  layers = pw.kv_slot_count(profile)
  idx_layers,ratios=_target_indexer(header)
  ratio = max((r or 0 for r in ratios), default=0)
  if idx_layers and not meta.get(f"{arch}.attention.indexer.key_length"):
    raise ValueError(f"missing {arch}.attention.indexer.key_length for target indexer")
  idx = idx_layers * int(meta.get(f"{arch}.attention.indexer.key_length") or 0)
  kpool = ratio > 1 and idx > 0
  row = memory_facts({"attn": attn, "idx": idx, "kpool": kpool, "ratio": ratio, "dequant": 0.0}, kv_type="f16", backend=None)
  return {"elems": row[f"{NS}.kv_elems_per_token"], "attn": attn, "idx": idx, "kpool": kpool, "ratio": ratio,
          "dequant": attn / layers if layers and attn else 0.0}


def dequant_bytes(shape:dict[str, Any], backend:str | None) -> float:
  """Bytes per cell a quantized KV cache adds as the f16 copy of one attended layer, on a backend whose flash attention makes one."""
  from boltbeam.target import vendors
  return shape["dequant"] * 2 if any(v.ggml_kv_dequant for v in vendors.VENDORS.values() if v.ggml_backend == backend) else 0.0


def server_slots(host:dict[str, Any], extra:list[Any] | None) -> int | None:
  """llama-server's slots the command runs: -np in --flags, else the requests the setup is stated for (the command
  passes them as -np); None when --flags give no count of 1 or more (-1 is auto)."""
  np = flag_value([str(x) for x in extra or []], NP)
  return host.get("served_requests") if np is None else int(np) if np.isdigit() and int(np) >= 1 else None


def model_shape(header:dict[str, Any], experts:int, host_experts:bool, draft:bool = True, kv_type:str = "q8_0", slots:int | None = None) -> dict[str, Any]:
  """What a mod's needs read (data/mod_shapes.json) from a header and the command (draft, kv_type: set once read; slots:
  the server slots, which a row's slots reads)."""
  from boltbeam.workflow.min_memory import one  # a per-layer list as one value (or None): a row divides head counts
  meta, arch = header["meta"], header["meta"].get("general.architecture")
  has = lambda part: any(part in n for n, _, _ in header["tensors"])  # noqa: E731
  keys,ratios=_target_indexer(header)
  return {"arch": arch, "indexer": bool(keys), "pool_ratio": max((r or 0 for r in ratios), default=0),
          **{k: one(meta.get(f"{arch}.attention.{k}")) for k in ("key_length", "value_length", "head_count", "head_count_kv")},
          "top_k": meta.get(f"{arch}.attention.indexer.top_k"), "experts": experts,
          "host_experts": host_experts, "recurrent": has(".ssm_out."), "per_layer_embedding": has(_row()["per_layer_table"]),
          "draft": draft, "kv_type": kv_type, "slots": slots}


def _units() -> tuple[int | None, int | None, int | None]:
  """This machine's target's SM count, shared memory per SM and NVIDIA sm number (data/targets.json), or Nones."""
  from boltbeam.target.targets import TARGETS, compiler_arch
  from boltbeam.workflow import chips
  chip = chips.this_chip() or ""
  t, arch = TARGETS.get(chip), compiler_arch(chip) or ""
  return (t.compute_units, t.lds_bytes_per_cu, int(arch[3:]) if arch.startswith("sm_") and arch[3:].isdigit() else None) if t else (None, None, None)


def kv_split_points(shape:dict[str, Any], q:int, units:int | None, lds:int | None, *, context:int | None = None,
                    quantized:bool = False, nvidia:bool = True) -> tuple[list[str], str]:
  """LLAMA_FATTN_KV_SPLITS' candidates at a q-token step, by engines.llama.cpp.fattn_launch's rule, and the figures (or why none)."""
  r = _row()["fattn_launch"]
  heads, kv, ratio, top = (shape.get(k) for k in ("head_count", "head_count_kv", "pool_ratio", "top_k"))
  if not nvidia:
    return [], "the launch rule is read for NVIDIA sm80 and later only"
  if not (top and ratio and ratio > 1 and isinstance(heads, int) and isinstance(kv, int) and kv > 0):
    return [], "the model has no k-pool sparse selection with one head count (the GGUF header's indexer top_k, compress_ratios, head_count, head_count_kv)"
  if (shape.get("key_length"), shape.get("value_length")) != (r["head_dim"], r["head_dim"]) or heads // kv <= r["gqa_min"]:
    return [], f"the rule is read for head dim {r['head_dim']} and more than {r['gqa_min']} query heads a K/V head, not {shape.get('key_length')} / {heads // kv}"
  if q > r["wide_above"]:
    return [], f"a {q}-token step takes the wide sparse variant (more than {r['wide_above']} tokens), whose launch is not modelled here"
  if quantized and q <= r["vec_at_most"]:
    return [], f"a {q}-token step with a quantized KV cache runs the vector kernel, which has no stream-K launch"
  sel = ratio * (top // ratio) + ratio - 1
  if context is not None and context < max(r["sparse_min_cells"], 2 * q * sel):
    return [], f"the {context:,}-token context is below the sparse launch's threshold ({max(r['sparse_min_cells'], 2 * q * sel):,} cells)"
  if not units or not lds:
    return [], "this machine's SM count or shared memory per SM is not known (no hardware scan of its target)"
  tiles = q * -(-(heads // kv) // r["cols2"]) * kv
  kv_tiles = -(-sel // r["tile_kv"])
  resident = units * min(r["occupancy"], lds // (r["block_shared_bytes"] + r["block_reserved_bytes"]))
  if not resident or tiles >= resident:
    return [], f"{tiles} output tiles do not leave the {resident} resident blocks room to split: the engine keeps its own count"
  raw = min(resident, kv_tiles * tiles)
  stock = raw // tiles * tiles if 100 * (raw - raw // tiles * tiles) // raw <= r["round_loss_pct"] else raw
  ks = sorted(k for k in {1} | {-(-kv_tiles // (1 << i)) for i in range(kv_tiles.bit_length())}
              if k * tiles <= r["max_waves"] * resident and not (stock % tiles == 0 and k == stock // tiles))
  return [str(k) for k in ks], (f"{tiles} output tiles at a {q}-token step (one request, the draft count's maximum), {kv_tiles} KV tiles, "
                                 f"{resident} resident blocks ({units} SMs): stock runs {stock} blocks ({stock / tiles:g} a tile)")


def mods_on(b:dict[str, Any], shape:dict[str, Any] | None = None, env:dict[str, str] | None = None) -> list[str]:
  """The mods a run of the command has on, by name: the build has the mod (its marker is compiled in) and its switch is
  set, as a run on a modded build sets it (mods.run_env of its record, or of its mods found by their markers: mods.found)
  or in this environment, at its on value, and the model shows the shape its code needs (shape: mods.shape_why; a mod
  that does nothing on this model changes no memory term). A mod on
  by default (switch unset) reads as off: the conservative side, it is charged the stock path's memory."""
  import os
  from boltbeam.workflow import mods
  feats, env = set(b.get("features") or {}), {**mods.run_env(mods.found(ENGINE, b.get("build"), b.get("features")) or {}), **(os.environ if env is None else env)}
  return list(dict.fromkeys(m["name"] for m in mods.mods(ENGINE) if m.get("marker") in feats and (sw := mods.switch(m)) in env  # once a name: versions share it
          and (env[sw] == mods.run_on(m) if mods.run_on(m) else env[sw] not in ("", "0"))
          and not mods.shape_why(ENGINE, m["name"], shape)))  # a value-valued switch (a path): set and not 0


def memory_facts(shape:dict[str, Any], *, kv_type:str, backend:str | None, mods:list[str] | tuple = (),
                 extra:dict[str, Any] | None = None, chip:str | None = None) -> dict[str, Any]:
  """The per-cell memory facts of the command: the stock path's (the engine row's mod_memory.stock over the shape) with
  each on mod's row over them (mod_memory.rows, in the order given), then the KV's elements per cell. extra: further facts
  a row may read (the draft head's bytes). chip: the chip whose machine figures the terms read (None: this machine's).
  The one place a mod's memory effect is applied; the rows are data."""
  from boltbeam.workflow import tune
  rule = _row()["mod_memory"]
  f = {f"{NS}.kpool_indexer": shape["kpool"], f"{NS}.kpool_ratio": shape["ratio"] or 1, f"{NS}.kv_type": kv_type,
       f"{NS}.kv_dequant_bytes": dequant_bytes(shape, backend), **machine_figures(chip or _chips().this_chip())[0], **(extra or {})}
  allowed = set(f) | {f"{NS}.{n}" for n in FACTS}
  for name, expr in [*rule["stock"].items(), *((n, e) for m in mods for n, e in ((rule["rows"].get(m) or {}).get("sets") or {}).items())]:
    f[name] = tune._try(expr, f, allowed)  # a row that reads a figure not measured for this chip is unknown, as a row's terms are: what reads it says so
  f[f"{NS}.kv_elems_per_token"] = shape["attn"] + shape["idx"] * f[f"{NS}.indexer_row"]
  return f


def header_of(model:str | pathlib.Path) -> dict[str, Any]:
  """The model file's header (offload.header_table); an empty one when it cannot be read (kv_shape then sees no indexer)."""
  from boltbeam.workflow.offload import header_table
  try:
    return header_table(str(pathlib.Path(model).expanduser()))
  except (OSError, ValueError, KeyError):
    return {"meta": {}, "tensors": []}


def load_facts(profile:dict[str, Any], header:dict[str, Any], ex:dict[str, Any], *, kv_type:str, context:int, chunk:int,
               backend:str | None, slots:int = 1, mods:list[str] | tuple = (), chip:str | None = None) -> dict[str, Any]:
  """The facts llama.cpp's after_load formula (data/engine_knobs.json engines.llama.cpp.after_load) reads from the model
  and the command, besides the GPU's memory and the weights on the card: the one source tune's memory fit and the
  Recommended setup's context both read. kv_cache_bytes: the cells at the KV type, a quantized type's dequant copy (on a
  backend that makes one), each slot's recurrent state and the windowed slots' fixed cells (pw.window_kv_bytes); the expert shapes (ex: expert_layers) the compute buffer's
  chunk term reads. mods: the mods the command runs with on (mods_on), whose memory rows replace the stock path's terms."""
  from boltbeam.roofline import prefill_work as pw
  block = (formats.row(formats.canonical(kv_type)) or {"block": (1, 2)})["block"]
  f = memory_facts(kv_shape(profile, header), kv_type=str(kv_type).lower(), backend=backend, mods=mods, chip=chip)
  dequant = f[f"{NS}.kv_dequant_bytes"]
  return {**{k: v for k, v in f.items() if k != f"{NS}.kv_type"},
          f"{NS}.kv_cache_bytes": int(context * (f[f"{NS}.kv_elems_per_token"] * block[1] / block[0] + (dequant if block[0] > 1 else 0))
                                      + (pw.recurrent_state_bytes(profile) or 0) * slots + pw.window_kv_bytes(profile, context, block[1] / block[0], chunk, slots)),
          f"{NS}.chunk_tokens": chunk, f"{NS}.experts_used": ex.get("experts_used"), f"{NS}.expert_ffn": ex.get("expert_ffn"),
          f"{NS}.hidden_size": int(profile["hidden_size"]) if profile.get("hidden_size") else None, "context_tokens": context}


def after_load(facts:dict[str, Any]) -> float | None:
  """GPU memory free once llama-server has loaded the model: the engine's after_load formula over these facts (tune.after_load)."""
  from boltbeam.workflow import tune
  return tune.after_load(facts, ENGINE, tune.table()).get("gpu_after_load_bytes")


def host_tables(source:str | pathlib.Path, prompt:int, page:int) -> dict[str, Any]:
  """The input tables llama.cpp keeps mapped in host RAM (recommend.HOST_ONLY: token_embd, per_layer_token_embd): their bytes
  and the rows one prompt reads, one row per token and table, at least a page each (rows sit apart): an estimate.
  lazy_bytes: those that stay mapped even under --load-mode none (engines.llama.cpp.load_none)."""
  from boltbeam.profile import gguf
  from boltbeam.workflow import tune
  from boltbeam.workflow.recommend import HOST_ONLY, _gguf_files
  rule = tune.table()["engines"][ENGINE]["load_none"]
  total = resident = data = lazy = 0
  by: dict[str, int] = {}
  for f in _gguf_files(pathlib.Path(source).expanduser()):
    _, ts, start = gguf.read_gguf_layout(f)
    data += f.stat().st_size - start
    offs = sorted((o, name, dims) for name, dims, _, o in ts)
    for (o, name, dims), nxt in zip(offs, [o for o, *_ in offs[1:]] + [f.stat().st_size - start]):
      if name.split(".")[0] in HOST_ONLY:
        rows = max(1, math.prod(dims[1:]))
        total += nxt - o
        lazy += nxt - o if name.split(".")[0] in rule["lazy_tables"] and nxt - o > rule["lazy_min_bytes"] else 0
        by[name.split(".")[0]] = by.get(name.split(".")[0], 0) + nxt - o
        resident += min(nxt - o, prompt * max((nxt - o) // rows, page))
  return {"bytes": total, "resident_bytes": resident, "file_bytes": data, "by_table": by, "lazy_bytes": lazy}


def offload_plan(model:str, prompt:int, draft:str | None = None, context:int | None = None, features=None) -> dict[str, Any]:
  """The offload page's setup for prompts on this machine's GPU (workflow/offload.prefill_plan through recommend): the
  layers whose experts it keeps in RAM and the chunk its prompt limit picks; {"why"} when there is none."""
  try:
    from boltbeam.profile.loaders import profile_from_model
    from boltbeam.target.targets import get_target
    from boltbeam.workflow import chips, screen
    tid = chips.detect().get("target_id")
    if not tid:
      return {"why": "no GPU target detected"}
    prof, tgt = profile_from_model(model, None).to_json(), get_target(tid)
    got = screen.recommended(prof, tgt, engine=ENGINE, context=context or prompt, offload=True, draft=draft, turn=prompt, build_features=features)
    saved = rp.find(model, engine=ENGINE)
    flat = screen.recommended(prof, tgt, engine=ENGINE, context=prompt, offload=True, routing=False) if saved else None
  except Refused as exc:  # a refusal is already in words
    return {"why": str(exc)}
  except (Exception, SystemExit) as exc:  # noqa: BLE001  no plan is a stated default, never a crash; the raw text is provenance
    from boltbeam.report.plain import words
    return {"why": words()["tune_llama_cpp"]["no_plan"], "detail": f"{type(exc).__name__}: {exc}"}
  pre = (got.get("offload") or {}).get("prefill") or {}
  if pre.get("status") != "recommended":
    return {"why": pre.get("reason") or (got.get("offload") or {}).get("reason") or "no prompt setup"}
  out = {"layers_in_ram": int(pre["layers_in_ram"]), "ubatch": int(pre["ubatch"]), "source": f"the offload plan on {tid} (boltbeam offload)"}
  if ch := pre.get("chunk"):  # the derived chunk (roofline/chunk_size): its words and its output label
    out |= {"why": "; ".join(n for n in pre["notes"] if n.startswith(("chunk ", "fit: ", "placement "))), "output": ch["output"]}
    if ch["placement"]["label"] != "measured":  # an unmeasured placement is said, never put in the session command
      out.pop("layers_in_ram")
      out["placement_why"] = "the derived placement is an estimate with no timed arm"
  else:
    out["why"] = words_of_tie()
  out["chunk_tok_s"] = {int(c["ubatch"]): float(c["tok_s"]) for c in pre.get("chunks") or [] if c.get("tok_s")}
  chunk = next((c for c in pre.get("chunks") or [] if c.get("ubatch") == out["ubatch"]), None)
  if chunk and (chunk.get("ms") or {}).get("gpu"):
    out["gpu_ms"] = float(chunk["ms"]["gpu"])  # the prompt limit's GPU time at that chunk: compute, the copy apart
  flat_pre = ((flat or {}).get("offload") or {}).get("prefill") or {}
  if saved and flat_pre.get("status") == "recommended":
    out |= {"ubatch_uniform": int(flat_pre["ubatch"]), "routing_profile": saved}
  return out


def chunk_fit(plan:dict[str, Any]) -> dict[str, Any]:
  """The chunks the memory fit may pick (the -ub row's vram): the plan's chunk and each smaller one of its prompt limit
  down to llama-server's default, largest first, with each one's prompt speed over the default's; none without a plan."""
  rate, top, low = plan.get("chunk_tok_s") or {}, plan.get("ubatch"), int(knob_default(ENGINE, "-ub"))
  if not top or not rate.get(low):
    return {f"{NS}.plan_ubatch_candidates": None, f"{NS}.plan_ubatch_gains": None}
  keep = sorted((u for u in rate if low <= u <= top), reverse=True)
  return {f"{NS}.plan_ubatch_candidates": [str(u) for u in keep], f"{NS}.plan_ubatch_gains": {str(u): rate[u] / rate[low] for u in keep}}


def words_of_tie() -> str:
  from boltbeam.report.plain import words
  return words()["tune_llama_cpp"]["ubatch_tie"]


def routing_note(p:dict[str, Any] | None) -> str:
  """A clause for a knob's reason from the model's saved routing profile; empty without one."""
  return f"; on this model the hottest 10% of experts take {p['derived']['top10_share']:.0%} of selections" if p and p.get("derived") else ""


def compute_time(plan:dict[str, Any], budget:dict[str, Any] | None, prompt:int) -> tuple[float | None, str]:
  """The GPU's compute time for the prompt (ms) and where it came from: a measured time budget's kernel time
  (collectors/time_budget.py, boltbeam.time_budget.v1) when one is given and was measured at this prompt length
  (tune.budget_unusable), else the prompt limit's GPU time at the plan's chunk (a lower bound: the real kernels are
  slower), saying why a given budget was not used."""
  from boltbeam.workflow.tune import budget_unusable
  unused = ""
  if budget and isinstance(budget.get("kernels_ms"), (int, float)) and budget["kernels_ms"] > 0:
    if (why := budget_unusable(budget, prompt)) is None:
      return float(budget["kernels_ms"]), f"kernel time of a measured time budget ({budget.get('what') or budget.get('source') or 'given'})"
    unused = f"; the time budget given is not used: {why}"
  if plan.get("gpu_ms"):
    return float(plan["gpu_ms"]), "the prompt limit's GPU time, a lower bound" + unused
  return None, "no measured time budget and no prompt limit" + unused


def gpu_backend(b:dict[str, Any]) -> str | None:
  """The ggml backend whose GPUs the build runs on (its detect()), None for a CPU build or an unknown one: every GPU."""
  return None if b.get("backend") in (None, "cpu") else b["backend"]


def knob_default(engine:str, name:str) -> int:
  from boltbeam.workflow.offload import knob_default as read  # the knob row's own default, the one place it is stated
  return read(engine, name)


def slot_facts(model:str, ex:dict[str, Any], tabs:dict[str, Any], host:dict[str, Any], *, in_ram:int, host_experts:int, plan:dict[str, Any],
               options:dict[str, Any], kv:str | None = None, header:dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
  """The facts the streamer's slot count reads, read and not combined (the rule is the row's, data/engine_knobs.json): the
  host expert tensors (count, the largest, their layers), the GPU's free memory now, what the model takes of it on the
  card (weights, KV at the context and the recurrent state), the shapes the compute buffer scales with, the chunk, and
  the GPU's compute time for the prompt. vram_why names any that could not be read. options: gpu ({free, total}),
  profile, time_budget (a measured boltbeam.time_budget.v1 record of this setup's prompt). kv: the KV type the command
  runs (None: f16, the build's type unread); the KV cache and the per-cell terms are load_facts', as the Recommended setup's."""
  held = [(layer, b) for layer, b in ex.get("tensors") or [] if layer < in_ram]
  ids = ex.get("ids") or list(range(len(ex.get("per_layer") or [])))
  ms, ms_src = compute_time(plan, options.get("time_budget"), int(host["prompt_tokens"]))
  out: dict[str, Any] = {f"{NS}.host_expert_tensors": len(held), f"{NS}.host_expert_tensor_max_bytes": max((b for _, b in held), default=None),
                         f"{NS}.host_expert_layers": len({layer for layer, _ in held}) or None, f"{NS}.model_layers": (ids[-1] + 1) if ids else None,
                         f"{NS}.chunk_tokens": int(plan.get("ubatch") or knob_default(ENGINE, "-ub")), f"{NS}.experts_used": ex.get("experts_used"),
                         f"{NS}.expert_ffn": ex.get("expert_ffn"), f"{NS}.hidden_size": None, f"{NS}.on_card_bytes": None,
                         f"{NS}.kv_cache_bytes": None, f"{NS}.prompt_compute_ms": ms, f"{NS}.prompt_compute_source": ms_src,
                         f"{NS}.vram_why": "", "gpu_total_bytes": None, "gpu_free_bytes": None, "gpu_count": None}
  src = {f"{NS}.host_expert_tensors": f"{ex.get('source')}: expert tensors of layers 0-{in_ram - 1}", f"{NS}.host_expert_tensor_max_bytes": ex.get("source"),
         f"{NS}.host_expert_layers": ex.get("source"), f"{NS}.model_layers": ex.get("source"), f"{NS}.experts_used": ex.get("source"),
         f"{NS}.expert_ffn": ex.get("source"), f"{NS}.chunk_tokens": plan.get("source") if plan.get("ubatch") else "llama-server's default -ub",
         f"{NS}.prompt_compute_ms": ms_src}
  gpu = options.get("gpu")
  if gpu is None:
    from boltbeam.workflow.tune_vllm import gpu_memory
    gpu = gpu_memory(every=True, ggml_backend=options.get("ggml_backend"))  # llama-server splits its layers over every GPU of its backend
    if options.get("gpu_free") is not None:  # a recorded reading given in its place (--gpu-free-mib)
      gpu = {**gpu, "free": options["gpu_free"], "free_min": options["gpu_free"]}
  out["gpu_total_bytes"], out["gpu_free_bytes"] = gpu.get("total"), gpu.get("free")
  out["gpu_count"], out["gpu_free_min_bytes"] = gpu.get("cards", 1 if gpu else None), gpu.get("free_min", gpu.get("free"))
  src |= dict.fromkeys(("gpu_total_bytes", "gpu_free_bytes", "gpu_count", "gpu_free_min_bytes"), "the GPU's telemetry source (NVML / amdgpu sysfs)")
  profile = options.get("profile")
  try:
    if profile is None:
      from boltbeam.profile.loaders import profile_from_model
      profile = profile_from_model(model, None).to_json()
    from boltbeam.roofline import prefill_work as pw
    src[f"{NS}.hidden_size"] = "the model's profile"
    if pw.kv_bytes_per_token(profile) is None and pw.recurrent_state_bytes(profile) is None:
      raise ValueError("the profile gives no attention or recurrent shape for a KV size")
    ctx = int(host.get("context_tokens") or host["prompt_tokens"])
    got = load_facts(profile, header if header is not None else header_of(model), ex, kv_type=kv or "f16", context=ctx, chunk=out[f"{NS}.chunk_tokens"],
                     backend=options.get("ggml_backend"), mods=options.get("mods") or ())
    out |= {k: v for k, v in got.items() if k != "context_tokens"}
    at = f"the command's type, {kv}" if kv else "f16 (the build's cache type could not be read)"
    src[f"{NS}.kv_cache_bytes"] = f"tune_llama_cpp.load_facts at {at}: {ctx} cells x (KV and indexer keys per cell + a quantized type's dequant copy) + the recurrent state"
  except Exception as exc:  # noqa: BLE001  an unsized piece is a stated unknown, never a crash; the raw text is provenance
    out[f"{NS}.vram_why"] = "the model's shapes could not be read for a KV size"
    src[f"{NS}.vram_why"] = f"{type(exc).__name__}: {exc}"
  if tabs.get("file_bytes") is not None:
    out[f"{NS}.on_card_bytes"] = max(tabs["file_bytes"] - host_experts - tabs["bytes"], 0)
    src[f"{NS}.on_card_bytes"] = "the GGUF files' tensor data less the host experts and the host-mapped tables"
  total, on_card, kv_b = out.get("gpu_total_bytes"), out.get(f"{NS}.on_card_bytes"), out.get(f"{NS}.kv_cache_bytes")
  sized = [n[0] for n in (("-c", "--ctx-size"), ("-ctk", "--cache-type-k"), ("-ctv", "--cache-type-v"), NP) if flag_value([str(x) for x in options.get("extra") or []], n)]
  if sized:  # the KV here is one slot's, at f16 and the context given: flags that change these (slots split the context, each its own state) are not seen, so no fit is claimed
    src[f"{NS}.kv_cache_bytes"] = src.get(f"{NS}.kv_cache_bytes", "") + f"; the fit of one request on the GPU is not checked: --flags sets {', '.join(sized)}"
  elif not options.get("spend") and total and on_card is not None and kv_b is not None and on_card + kv_b > total:  # one request cannot fit this GPU: say so, never clamp the slots to 4 and go on (the spend fit's placement answers it instead)
    from boltbeam.report.plain import words
    raise Refused(words()["tune_llama_cpp"]["no_fit_context"].format(context=int(host.get("context_tokens") or host["prompt_tokens"]),
                                                                       need=(on_card + kv_b) / GiB, gpu=total / GiB))
  need = {"gpu_free_bytes": "the GPU's free memory was not read", f"{NS}.on_card_bytes": "the GGUF's size was not read", f"{NS}.kv_cache_bytes": "no KV size",
          f"{NS}.hidden_size": "no hidden width", f"{NS}.host_expert_tensor_max_bytes": "no host expert tensor",
          f"{NS}.prompt_compute_ms": "no compute time for the prompt (no measured time budget and no prompt limit)"}
  missing = [why for k, why in need.items() if out.get(k) is None]
  if not host.get("h2d_pinned_gbs"):
    missing.append("no measured pinned copy rate to the GPU (boltbeam host measures it)")
  if missing:
    out[f"{NS}.vram_why"] = "; ".join(filter(None, [out[f"{NS}.vram_why"], *missing]))
  return out, src


def facts(model:str, host:dict[str, Any], b:dict[str, Any], options:dict[str, Any]) -> dict[str, Any]:
  """The model's facts (experts per layer and those this placement keeps in host RAM, the host tables) and llama.cpp's own
  (llama_cpp.*), with "sources" and "notes". options: experts_in_ram ("all" or a layer count; default the offload
  plan's), plan (a stand-in; {} skips it), system. No GPU is touched: the plan reads saved figures only."""
  from boltbeam.report.plain import words
  from boltbeam.workflow.recommend import CACHE_RAM_DEFAULT
  w = words()["tune_llama_cpp"]
  system = options.get("system") or platform.system()
  shared = b["backend"] == "metal" or (system == "Darwin" and platform.machine() == "arm64")
  ex = expert_layers(model)
  layers = len(ex["per_layer"])
  ids = ex.get("ids") or list(range(layers))
  top = ids[-1] + 1 if ids else 0  # --n-cpu-moe at least this keeps every expert in RAM (--cpu-moe)
  plan = options.get("plan")
  if plan is None:
    plan = offload_plan(model, int(host["prompt_tokens"]), options.get("draft"), int(host.get("context_tokens") or host["prompt_tokens"]),
                        b.get("features")) if not shared else {"why": "shared memory: no offload plan"}
  given = options.get("experts_in_ram")
  # in_ram: --n-cpu-moe's N, the model's layers 0..N-1 (dense layers count); the plan counts expert layers
  if given == "all":
    in_ram, where = top, "--experts-in-ram all (given)"
  elif given is not None:
    in_ram, where = min(max(int(given), 0), top), f"--experts-in-ram {given} (given)"
  elif "layers_in_ram" in plan:
    in_ram, where = cpu_moe_layers(ids, plan["layers_in_ram"]), plan["source"]
  else:
    in_ram, where = 0, f"none given and no offload plan ({plan.get('placement_why') or plan.get('why')}): every expert on the GPU"
  host_experts = 0 if shared else sum(b_ for l, b_ in zip(ids, ex["per_layer"]) if l < in_ram)
  tabs = host_tables(model, host["prompt_tokens"], host["page_bytes"])
  placement = "shared memory: the GPU reads the experts where they are, nothing is copied" if shared else where
  from boltbeam.workflow import mods, tune
  have = [g for g in tune.table()["engines"][ENGINE]["groups"].values() if tune.group_markers(ENGINE, g) & set(b["features"])]
  named = sorted({m["id"].split("/", 1)[1] for g in tune.table()["engines"][ENGINE]["groups"].values() for m in mods.named(ENGINE, g["mod"])})
  none = [] if have else [w["no_patch_modded" if mods.found(ENGINE, b.get("build"), b.get("features")) else "no_patch"].format(mods=", ".join(named))]
  notes = none + ([w["shared_memory"]] if shared else []) + ([options["kv_ask"]] if options.get("kv_ask") else [])
  name = pathlib.Path(model).name
  if plan.get("ubatch_uniform") is not None and plan.get("ubatch") != plan["ubatch_uniform"] and plan.get("routing_profile"):
    p = plan["routing_profile"]
    notes.append(w["routing_changed"].format(what=rp.words(p, ENGINE).removeprefix(rp.MEASURED + " "), before=plan["ubatch_uniform"], after=plan["ubatch"]))
  notes.append(w["model_dense"].format(name=name) if not ex["experts"] else
               w["model"].format(name=name, layers=layers, experts=ex["experts"], gib=sum(ex["per_layer"]) / GiB, placement=placement, host=host_experts / GiB))
  out = {"host_expert_bytes": host_experts, "model_experts": ex["experts"], f"{NS}.host_tables_resident_bytes": tabs["resident_bytes"],
         "shared_memory": shared, f"{NS}.prompt_cache_default_bytes": CACHE_RAM_DEFAULT, f"{NS}.prompt_cache_bytes": CACHE_RAM_DEFAULT,
         f"{NS}.routing_note": routing_note(options.get("routing_profile", plan.get("routing_profile") or rp.find(model, engine=ENGINE))),
         f"{NS}.plan_ubatch": plan.get("ubatch"), f"{NS}.plan_ubatch_why": plan.get("why") or plan.get("source"),
         f"{NS}.plan_ubatch_output": (plan.get("output") or {}).get("output"), f"{NS}.plan_ubatch_output_why": (plan.get("output") or {}).get("why"),
         **chunk_fit(plan),
         f"{NS}.pin_in_build": "LLAMA_WS_PIN_GIB" in b["features"], "layers": top, "layers_in_ram": 0 if shared else in_ram,
         "expert_bytes_total": sum(ex["per_layer"]), "host_tables_bytes": tabs["bytes"], "placement": placement, "notes": notes}
  lf, lsrc = placed_facts(model, host_experts, b["features"], tabs=tabs, draft=options.get("draft"), extra=options.get("extra"))
  out |= lf
  header = options["header"] if "header" in options else header_of(model)  # a test's stand-in, else the file's
  shape = model_shape(header, int(ex["experts"] or 0), host_experts > 0, slots=server_slots(host, options.get("extra")))
  out["model_arch"] = shape["arch"]
  on = mods_on(b, shape)  # the mods the command runs with: their memory rows replace the stock path's terms (a row reads the KV type and the draft itself)
  out[f"{NS}.mods_on"] = on
  dr, dsrc = decode_facts(model, host, b, {**options, "mods": on}, tabs, header=header)
  out |= dr
  if options.get("draft") and dr[f"{NS}.mtp_head"] and not dr["model_draft_layers"]:  # a draft that declares no draft layers is no MTP head: said, never dropped silently
    notes.append(w["draft_block"].format(draft=dr[f"{NS}.mtp_head"], kind=dr[f"{NS}.draft_kind"], why=dr[f"{NS}.draft_block_why"], n=dr[f"{NS}.draft_block"], ngld=_row()["draft"]["gpu_layers"])
                 if dr[f"{NS}.draft_block"] else w["draft_not_mtp"].format(draft=dr[f"{NS}.mtp_head"], arch=header_of(dr[f"{NS}.mtp_head"])["meta"].get("general.architecture")))
  if not shared:  # the KV it sizes is at the type the command starts from: the Recommended setup's, else the build's own (decode_facts)
    kv_type = tune.given(_flag_of("kv_default"), out, ENGINE) or dr[f"{NS}.kv_setup"] or dr[f"{NS}.kv_default"]  # the type the command runs: --flags' (any spelling), the setup's, the build's
    vr, vsrc = slot_facts(model, ex, tabs, host, in_ram=in_ram, host_experts=host_experts, plan=plan, options={"ggml_backend": gpu_backend(b), **options, "mods": on},
                          kv=kv_type, header=header)
    out |= vr
    try:
      out |= spend_facts(ex, options.get("profile") or _profile(model), header, dr[f"{NS}.mtp_head"],
                         routing=options["routing_profile"] if "routing_profile" in options else rp.find(model, engine=ENGINE))
    except (OSError, ValueError, KeyError) as exc:  # the spend fit then says which fact it lacks
      out["spend_why"] = f"{type(exc).__name__}: {exc}"
    from boltbeam.workflow import figures
    figs, how = machine_figures(_chips().this_chip(), (host.get("l3_bytes") or 0) / (1 << 20) or None)  # this chip's and this L3's rows
    out |= figs
    out["mod_shape"] = {**shape, "draft": bool(dr[f"{NS}.mtp_head"]), "kv_type": str(kv_type).lower()}
    holds = lambda e: tune._holds(e, out, tune.fact_names(ENGINE))  # noqa: E731
    notes += figures.said(how, b["features"], holds)  # borrowed or not used: said, never silent
    if unused := figures.unused(how, b["features"], holds):  # the fits that read them say they rest on them
      out["unmeasured_figures"] = unused
  else:
    vsrc = {}
  vsrc = {**vsrc, **dsrc}
  out["sources"] = {**vsrc, "host_expert_bytes": f"{ex['source']}: layers 0-{in_ram - 1} ({where})" if in_ram and not shared else where,
                    "model_experts": ex["source"], "model_arch": "the GGUF header's general.architecture", f"{NS}.host_tables_resident_bytes": f"estimate: {host['prompt_tokens']} tokens x one row (at least a {host['page_bytes']} B page) per host table",
                    f"{NS}.prompt_cache_default_bytes": "llama-server --cache-ram default (8192 MiB)", f"{NS}.prompt_cache_bytes": "the --cache-ram row",
                    f"{NS}.plan_ubatch": plan.get("source") or plan.get("detail") or plan.get("why"), f"{NS}.pin_in_build": b["source"],
                    "shared_memory": f"build backend {b['backend']}, {system}", **lsrc}
  return out


def placed_facts(model:str, host_experts:float, features=None, *, tabs:dict[str, Any] | None = None,
                 profile:dict[str, Any] | None = None, draft:str | None = None, extra:list[str] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
  """The facts of the rows that hang on where the experts sit and on RAM alone (knob rows marked placed: tune.placed, the
  offload page): the model's files on disk (and the draft's: -lm applies to -md too), what --load-mode none reads into
  RAM at that placement (the host experts, the host tables of both files it does not leave mapped), the pinned
  checkpoint pool, the prompt cache at its default (the --cache-ram row sets it in tune) and whether the build pins a
  second copy of the host experts. The engine's rules are engines.llama.cpp.load_none. features: the build's (None: not
  read: no pin, the pool counted). extra: the command's own flags: its checkpoint count sizes the pool, the engine's default
  only when it sets none. A fact that cannot be read is None (the row keeps its default), said in its source."""
  from boltbeam.workflow import tune
  from boltbeam.workflow.recommend import _gguf_files, CACHE_RAM_DEFAULT
  from boltbeam.roofline import prefill_work as pw
  from boltbeam.profile.loaders import profile_from_model
  rule = tune.table()["engines"][ENGINE]["load_none"]
  files = [model, *([draft] if draft else [])]
  out: dict[str, Any] = {f"{NS}.model_file_bytes": None, f"{NS}.load_none_ram_bytes": None, f"{NS}.prompt_cache_bytes": CACHE_RAM_DEFAULT,
                         f"{NS}.pin_in_build": features is not None and "LLAMA_WS_PIN_GIB" in features,
                         f"{NS}.ckpt_pool_bytes": 0 if features is not None and rule["ckpt_pool_marker"] not in features else None}
  src = {f"{NS}.model_file_bytes": "the GGUF files' sizes, the draft's included",
         f"{NS}.load_none_ram_bytes": "the host experts + the host tables (the draft's too) under the lazy floor (engines.llama.cpp.load_none)",
         f"{NS}.ckpt_pool_bytes": "(n_ctx_checkpoints + 1) x the profile's recurrent state (engines.llama.cpp.load_none)"}
  try:  # an unread fact is a stated unknown (None: the row keeps its default), never a crash
    out[f"{NS}.model_file_bytes"] = sum(f.stat().st_size for m in files for f in _gguf_files(pathlib.Path(m).expanduser()))
    ts = [tabs if tabs is not None and m == model else host_tables(m, 1, 4096) for m in files]
    if all(t.get("lazy_bytes") is not None for t in ts):
      out[f"{NS}.load_none_ram_bytes"] = int(host_experts + sum(t["bytes"] - t["lazy_bytes"] for t in ts))
  except Exception as exc:  # noqa: BLE001
    src[f"{NS}.model_file_bytes"] += f"; not read: {type(exc).__name__}: {exc}"
  out[f"{NS}.job_room_bytes"], src[f"{NS}.job_room_bytes"] = job_room()
  if out[f"{NS}.ckpt_pool_bytes"] is None:
    try:  # a model with no recurrent state may still checkpoint (sliding-window attention): unknown, not 0
      state = pw.recurrent_state_bytes(profile or profile_from_model(model, None).to_json())
      given = flag_value(extra or [], rule["ctx_checkpoints_flags"])  # the command's own count; the engine's default only when it sets none
      n = int(given) if given is not None else rule["ctx_checkpoints"]  # not a whole number: a ValueError, said below as not read
      if n < 0:
        raise ValueError(f"the command's checkpoint count {given} is not a count")
      src[f"{NS}.ckpt_pool_bytes"] += f"; n_ctx_checkpoints {n}, " + ("the command's" if given is not None else "the engine's default: the command sets none")
      out[f"{NS}.ckpt_pool_bytes"] = int((n + 1) * state) if state else None
    except Exception as exc:  # noqa: BLE001
      src[f"{NS}.ckpt_pool_bytes"] += f"; not read: {type(exc).__name__}: {exc}"
  return out, src


def job_room() -> tuple[int | None, str]:
  """The host memory a server started from here may be charged (bytes), its source: the least room of the limited cgroups above this process's own (cache_state.headroom's rule) and MemAvailable."""
  from boltbeam.collectors import cache_state as cs
  from boltbeam.target.host import memory
  cg, avail = cs.probe_cgroup([]), memory().get("available_bytes")
  rooms = [((r["limit_mib"] - r["current_mib"] + (r.get("inactive_file_mib") or 0)) * 2**20, f"{r['path']} room") for r in (cs.limits(cg) if cg else []) if r["path"] != cg and r.get("limit_mib") is not None] + ([(avail, "MemAvailable")] if avail else [])
  return (int(min(rooms)[0]), min(rooms)[1] + " (cache_state.limits, /proc/meminfo)") if rooms else (None, "no cgroup limit or MemAvailable read")


def spend_facts(ex:dict[str, Any], profile:dict[str, Any] | None, header:dict[str, Any], head:str | None,
                routing:dict[str, Any] | None = None) -> dict[str, Any]:
  """The facts the spend rows (engines.llama.cpp.spend) read beyond tune's: the experts of the first N model layers by N,
  each expert layer's own bytes (the GGUF tensor table: a mixed-type model's layers differ), the share of a layer's
  experts a prompt chunk reaches per chunk size (a measured routing profile; None: uniform routing), the draft's bytes
  per routed expert, its input rows per batch token, one sequence's recurrent state and the KV the kv-stream mod streams."""
  from boltbeam.roofline import prefill_work as pw
  ids, per = ex.get("ids") or [], ex.get("per_layer") or []
  top = (ids[-1] + 1) if ids else 0
  first = {n: sum(b for i, b in zip(ids, per) if i < n) for n in range(top + 1)}
  meta, arch = header["meta"], header["meta"].get("general.architecture")
  streams = int(meta.get(f"{arch}.hyper_connection.count") or 1)
  reach = None
  if routing and routing.get("layers"):
    order = list(dict.fromkeys(r["layer"] for r in routing["layers"]))  # one figure a layer: a looped layer's visits summed (rp.reached)
    reach = {w: {l: x / routing["n_expert"] for l, x in zip(order, rp.reached(routing, w))} for w in rp.CHUNKS}
  out = {f"{NS}.first_layers_expert_bytes": first, f"{NS}.layer_expert_bytes": dict(zip(ids, per)), f"{NS}.expert_layer_count": len(ids),
         f"{NS}.layer_reach": reach, f"{NS}.layer_reach_source": rp.words(routing) if routing else rp.UNIFORM,
         f"{NS}.recurrent_state_bytes": (pw.recurrent_state_bytes(profile) if profile else None),
         f"{NS}.draft_input_row_bytes": 4 * int(profile["hidden_size"]) * streams if profile and profile.get("hidden_size") else None,
         f"{NS}.draft_expert_bytes": None, f"{NS}.model_context": meta.get(f"{arch}.context_length"),
         f"{NS}.kv_layer_elems": (pw.kv_bytes_per_token(profile, element_bytes=1) or 0) / max(pw.kv_slot_count(profile) or 0, 1) if profile else None,
         **dict(zip((f"{NS}.kv_stream_layers", f"{NS}.kv_stream_why"), kv_stream_fit(header)))}
  out[f"{NS}.draft_plane_bytes"] = (out[f"{NS}.recurrent_state_bytes"] or 0) if profile else None
  out[f"{NS}.draft_head_bytes"] = draft_parts(pathlib.Path(head))[1].get("head", 0) if head else None
  if head:
    out[f"{NS}.draft_expert_bytes"] = draft_expert_bytes(pathlib.Path(head))
  return out


def block_head(head:pathlib.Path, hidden:int | None) -> dict[str, Any]:
  """A block draft head (the DFlash family): its kind and the most one pass drafts, as session-map counts it
  (kernel_ledger.draft_row over the decode row's block_draft rows: the header's <arch>.<meta> less the kind's own; the
  engine clamps an asked count to it, common/speculative.cpp:1080-1086), its own KV cache's elements
  (engines.llama.cpp.draft.block_memory): per token, its attended layers; per cell of its window, its windowed layers;
  and the target-feature buffer's bytes a batch token (its target layers x the target's hidden width, f32).
  {} for a head that states no block."""
  from boltbeam.collectors import time_budget as tb
  from boltbeam.profile.loaders import profile_from_model
  from boltbeam.roofline import prefill_work as pw
  from boltbeam.workflow import kernel_ledger as kl, offload
  row, h = tb.decode_row(ENGINE) or {}, offload.header_table(str(head))
  key = f"{(arch := h['meta'].get('general.architecture'))}.{(row.get('block_draft') or {}).get('meta')}"
  if (size := h["meta"].get(key)) is None or not (most := kl.draft_row(row, h, int(size))).get("block"):
    return {}
  att = ((prof := profile_from_model(str(head), None).to_json()).get("metadata") or {}).get("attention") or {}
  return {"kind": most["draft_kind"], "block": most["block"],
          "why": f"the draft header's {key} {int(size)}, a {most['draft_kind']} head: kernel_registry.json llama.cpp decode.block_draft",
          "kv_elems_per_token": pw.kv_bytes_per_token(prof, element_bytes=1) or 0,
          "window_cell_elems": pw.window_kv_bytes(prof, 1, 1), "window": int(att.get("sliding_window") or 0),
          "feature_row_bytes": formats.elem_bytes("F32") * len(h["meta"].get(f"{arch}.{_row()['draft']['feature_meta']}") or []) * int(hidden or 0)}


def kv_types_given(given:dict[str, str], kinds:list[str], w:dict[str, Any], text:str = "") -> list[list[str | None]]:
  """Each kv_pairs pair's types as --flags give them (None: not given). Refused: K and V (or the draft's) of two types, one
  alone (the other at the build's --help default), or a type the build does not take (its --help and flash attention kernels)."""
  pairs = [[next((given[n] for n in names if n in given), None) for names in pair] for pair in _row()["kv_pairs"]]
  for pair, got in zip(_row()["kv_pairs"], pairs):
    if got[0] != got[1] or (kinds and any(t is not None and t not in kinds for t in got)):  # no --help read: the types are not checked
      raise Refused(w["kv_given"].format(flags=" / ".join(names[0] for names in pair), kinds=", ".join(kinds), got=" / ".join(
        t or w["kv_not_given"].format(default=help_default(text, names[0]) or w["kv_default_unread"]) for t, names in zip(got, pair))))
  return pairs


def head_rows(table:dict[str, Any]) -> int:
  """The rows of a header's output head (min_memory.kind "head"): the logits a forward over it writes per output, padding
  included; 0 when it has none (a draft that reads the target's)."""
  from boltbeam.workflow import min_memory
  return next((int(d[-1]) for n, d, _ in table.get("tensors") or [] if min_memory.kind(n, list(d)) == "head"), 0)


def draft_expert_bytes(head:pathlib.Path) -> float | None:
  """One routed expert of a draft file: the bytes of its tensors with an expert dimension (the expert stacks and the
  router's rows) over its expert count."""
  from boltbeam.profile import gguf
  meta, ts, start = gguf.read_gguf_layout(head)
  n = int(meta.get(f"{meta.get('general.architecture')}.expert_count") or 0)
  if not n:
    return None
  size = head.stat().st_size - start
  offs = sorted((o, name, dims) for name, dims, _, o in ts)
  return sum(nxt - o for (o, name, dims), nxt in zip(offs, [o for o, *_ in offs[1:]] + [size]) if dims and dims[-1] == n) / n


def gpu_total() -> int | None:
  """Every GPU of the build's backend, summed: what a stored spend record's GPU size is matched against."""
  from boltbeam.workflow.tune_vllm import gpu_memory
  return gpu_memory(every=True).get("total")


def spend_value(fact:str, path:str) -> Any:
  """What a spend row reads from a file a command names (its read.file_flags): "experts", the expert count of a draft file."""
  from boltbeam.profile import gguf
  if fact != "experts":
    raise ValueError(f"no file fact {fact!r}")
  meta = gguf.read_gguf_layout(pathlib.Path(path).expanduser())[0]
  return int(meta.get(f"{meta.get('general.architecture')}.expert_count") or 0)


def _profile(model:str) -> dict[str, Any] | None:
  from boltbeam.profile.loaders import profile_from_model
  try:
    return profile_from_model(model, None).to_json()
  except Exception:  # noqa: BLE001  no profile: the facts that need it are unknown
    return None


def run_headers(argv:list[str], env:dict[str, str], program:str | None) -> dict[str, Any]:
  """The header tables a recorded server run read, for session-map when --model / --draft are not given: the model
  file's (the command's model flag, engine_adapters.json vram_map.identity) and the draft head's GGUF headers
  (offload.header_table), the draft's output head dropped when a mod the run had on has the draft read the target's
  (a mod_memory row setting draft_head_shared; mods_on over the program's build, read without running it, and the run's
  own environment). {main, draft, said: [where each came from]}; a table is None when the command names no such file."""
  from boltbeam.workflow.min_memory import kind
  from boltbeam.workflow.offload import header_table
  from boltbeam.collectors.load_probe import ADAPTERS
  ident = owner_rows(ADAPTERS)["engines"][ENGINE]["vram_map"]["identity"]
  model, draft = flag_value(list(argv), tuple(ident["model"])), flag_value(list(argv), tuple(ident["draft"]))
  out:dict[str, Any] = {"main": None, "draft": None, "said": []}
  if model:
    out["main"] = header_table(model)
    out["said"].append(f"main header: {model} (the run's {ident['model'][0]})")
  if draft:
    t, on = header_table(draft), mods_on(detect(program), env={k: v for k, v in env.items() if v is not None}) if program else []
    shared = memory_facts({"attn": 0.0, "idx": 0, "kpool": False, "ratio": 0, "dequant": 0.0}, kv_type="f16", backend=None, mods=on)[f"{NS}.draft_head_shared"]
    if shared:
      t = {**t, "tensors": [x for x in t["tensors"] if kind(x[0], list(x[1])) != "head"]}
    out["draft"] = t
    out["said"].append(f"draft header: {draft} (the run's {ident['draft'][0]})" + ("; its output head dropped: an on mod has the draft read the target's (" + ", ".join(m for m in on if f"{NS}.draft_head_shared" in
                        ((_row()["mod_memory"]["rows"].get(m) or {}).get("sets") or {})) + ")" if shared else
                       "; no draft head tensor: ledger uses the target projection" if not any(kind(x[0],list(x[1]))=="head" for x in t["tensors"]) else
                       "; its own output head kept: no on mod shares the target's" if program else "; the build was not read (no program): its own output head kept")
                       + " (judged on the record's switches and the program as it is on disk now)")
  return out


def draft_parts(head:pathlib.Path) -> tuple[int, dict[str, int]]:
  """A draft file's tensor bytes and their split by kind (host: the input tables llama.cpp keeps in host RAM,
  recommend.HOST_ONLY; head: its output head; the rest by min_memory.kind)."""
  from boltbeam.profile import gguf
  from boltbeam.workflow.min_memory import kind
  from boltbeam.workflow.recommend import HOST_ONLY
  _, ts, start = gguf.read_gguf_layout(head)
  size = head.stat().st_size - start
  offs = sorted((o, name, dims) for name, dims, _, o in ts)
  by: dict[str, int] = {}
  for (o, name, dims), nxt in zip(offs, [o for o, *_ in offs[1:]] + [size]):
    k = "host" if name.split(".")[0] in HOST_ONLY else kind(name, list(dims))
    by[k] = by.get(k, 0) + nxt - o
  return size, by


def draft_on_card(head:pathlib.Path, mods:list[str] | tuple = ()) -> int:
  """The draft head file's tensors on the GPU: every tensor less the host tables, and less its output head when an on
  mod has the draft read the target's (a mod_memory row setting draft_head_shared)."""
  size, by = draft_parts(head)
  shared = memory_facts({"attn": 0.0, "idx": 0, "kpool": False, "ratio": 0, "dequant": 0.0}, kv_type="f16", backend=None, mods=mods)[f"{NS}.draft_head_shared"]
  return int(size - by.get("host", 0) - (by.get("head", 0) if shared else 0))


def thinking_facts(header:dict[str, Any], extra:list[str]) -> tuple[dict[str, Any], dict[str, str]]:
  """Whether the model thinks (its chat template names an end-of-thinking tag of the engine row's list: the template
  --flags give (--chat-template-file read, --chat-template's text) over the GGUF header's; a built-in template's name is
  not read), whether the command's own flags give the thinking budget (they win), and whether a budget is on (every
  thinking request then samples on the CPU): the facts the budget and -bs rows read, with their words."""
  row = _row()["thinking"]
  template, said = str((header.get("meta") or {}).get(row["template_key"]) or ""), f"the GGUF header's {row['template_key']}"
  path, text = flag_value(extra, ("--chat-template-file",)), flag_value(extra, ("--chat-template",))
  if path is not None:
    try:
      template, said = pathlib.Path(path).expanduser().read_text(errors="replace"), f"--flags --chat-template-file {path}"
    except OSError:
      said = f"{said} (--flags --chat-template-file {path} could not be read)"
  elif text is not None:
    template, said = (text, "--flags --chat-template") if "{" in text else (template, f"{said} (--flags --chat-template {text}: {row['builtin']})")
  tags = [t for t in row["end_tags"] if t in template]
  given = flag_value(extra, (row["budget"],))
  why = row["why_flags"].format(value=given) if given is not None else None if tags else row["why_none"].format(tags=", ".join(row["end_tags"]))
  capped = bool(tags) and (given is None or (given.lstrip("-").isdigit() and int(given) >= 0))
  return ({f"{NS}.model_thinks": bool(tags), f"{NS}.think_budget_from_flags": given is not None, f"{NS}.think_budget_why": why, f"{NS}.think_capped": capped},
          {f"{NS}.model_thinks": f"{said}: " + (", ".join(tags) if tags else "no end-of-thinking tag"),
           f"{NS}.think_budget_from_flags": f"--flags {row['budget']} {given}" if given is not None else f"--flags give no {row['budget']}",
           f"{NS}.think_capped": f"{row['budget']} {given if given is not None else 'the row'} on a thinking model" if capped else "no thinking budget on"})


def decode_facts(model:str, host:dict[str, Any], b:dict[str, Any], options:dict[str, Any], tabs:dict[str, Any],
                 header:dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
  """The facts the decode rows read, each from where it is: the -fa, -ctk and -t values and defaults this build takes
  (its --help; options help stands in), the KV types it has flash attention kernels for (detect), the KV cache's elements
  per token (the model's profile) and its bytes at each type (ggml's block layouts), the thread counts to try (the CPU's
  topology), the per-layer embedding kept in host RAM, and the MTP head with the draft count measured for it (options:
  draft, the head file; machine_facts, where the measurement is kept)."""
  from boltbeam.collectors import llama_mtp
  from boltbeam.profile import gguf
  from boltbeam.report.plain import words
  from boltbeam.workflow import recommend as rec, tune
  w = words()["tune_llama_cpp"]
  text = options["help"] if "help" in options else build_help(b["build"])
  said = "llama-server --help" if text else "llama-server --help did not answer"
  kv_flag, fa_flag, t_flag, sm_flag = (_flag_of(x) for x in ("kv_default", "fa_default", "threads_default", "split_default"))
  extra_flags = [str(x) for x in options.get("extra") or []]
  np, dk = (flag_value(extra_flags, n) for n in (NP, (_row()["draft"]["count"],)))  # the user's own, which win
  header = header if header is not None else header_of(model)
  think, think_src = thinking_facts(header, [str(x) for x in options.get("extra") or []])
  default = help_default(text, kv_flag)
  layout = {t: tuple(r["block"]) if (r := formats.row(formats.canonical(t))) else None for t in help_choices(text, kv_flag)}
  unknown = [t for t, lay in layout.items() if lay is None]  # a type ggml's block table here does not hold: its size is not known, so it is not a candidate
  kinds = [t for t, lay in layout.items() if lay and (b.get("fa_kv_types") is None or t in b["fa_kv_types"])]
  kinds = ([default] if default in kinds else []) + [t for t in kinds if t != default]
  out: dict[str, Any] = {f"{NS}.fa_modes": help_choices(text, fa_flag), f"{NS}.flash_attn": help_default(text, fa_flag), f"{NS}.fa_default": help_default(text, fa_flag),
                         f"{NS}.kv_default": default, f"{NS}.threads_default": help_default(text, t_flag),
                         f"{NS}.split_modes": help_choices(text, sm_flag), f"{NS}.load_modes": help_choices(text, "-lm") or None,
                         f"{NS}.split_default": help_default(text, sm_flag),
                         f"{NS}.switch_values": ["0", "1"],
                         f"{NS}.v_quant_needs_fa": "quantized-v-needs-flash-attention" in b["features"], f"{NS}.kv_types": kinds,
                         f"{NS}.kv_quantized_types": [t for t in kinds if layout[t][0] > 1], "kv_bytes_per_token": None, f"{NS}.kv_sizes": None,
                         f"{NS}.per_layer_embd_bytes": (tabs.get("by_table") or {}).get(_row()["per_layer_table"], 0), f"{NS}.vocab_size": None,
                         f"{NS}.server_slots": server_slots(host, options.get("extra")),
                         f"{NS}.draft_tokens": 0 if dk is None else int(dk) if dk.isdigit() else None, f"{NS}.draft_from_flags": dk is not None}
  out |= think
  out[f"{NS}.think_capped"] = think[f"{NS}.think_capped"] and (think[f"{NS}.think_budget_from_flags"] or all(x in b["features"] for x in _row()["thinking"]["features"]))  # a build without the flag runs no cap
  out["given_flags"] = {x: flag_value(extra_flags, (x,)) or "on" for x in (y.split("=", 1)[0] for y in extra_flags if y.startswith("-") and not y[1:2].isdigit())}
  kv_given = kv_types_given(out["given_flags"], kinds, w, text)  # mixed or unknown K/V types are refused, not priced as one
  out[f"{NS}.flags_given"] = sorted({x.split("=", 1)[0] for x in map(str, options.get("extra") or []) if x.startswith("-") and not x[1:2].isdigit()})  # -1 is a value
  out |= {f"{NS}.rbudget_in_build": "LLAMA_RBUDGET_BACKEND" in b["features"], f"{NS}.backend_sampling": bool({"-bs", "--backend-sampling"} & set(out[f"{NS}.flags_given"]))}
  src = {**think_src, f"{NS}.flags_given": "--flags", f"{NS}.rbudget_in_build": b["source"], f"{NS}.backend_sampling": "--flags (the -bs row sets it after)", f"{NS}.switch_values": "a switch: off and on", f"{NS}.fa_modes": said, **{f"{NS}.{k}_{x}": said for k in ("split", "load") for x in ("modes", "default")}, f"{NS}.flash_attn": f"{said}: its default, until the -fa row sets it", f"{NS}.v_quant_needs_fa": b["source"],
         f"{NS}.kv_types": f"{said}, " + ("the flash attention kernels in the build's GPU library" if b.get("fa_kv_types") else "no flash attention kernels read in the build: every type it takes")
         + (f"; not {', '.join(unknown)}: no block layout for them here" if unknown else ""), f"{NS}.per_layer_embd_bytes": "the GGUF tensor table",
         f"{NS}.server_slots": "the requests the setup is stated for (the command passes -np)" if np is None else f"--flags -np {np}" + ("" if out[f"{NS}.server_slots"] else
                                ": not a slot count of 1 or more (-1 is llama-server's auto: 4 slots, one KV), so the slots are unknown")}
  try:
    profile = options.get("profile")
    if profile is None:
      from boltbeam.profile.loaders import profile_from_model
      profile = profile_from_model(model, None).to_json()
    from boltbeam.roofline import prefill_work as pw
    shape = kv_shape(profile, header)  # K and V of every attended layer, and a sparse indexer's keys
    on = options.get("mods") or ()
    mem = {t: memory_facts(shape, kv_type=t, backend=gpu_backend(b), mods=on) for t in kinds}  # the per-cell terms at each type, with the on mods' rows
    elems = memory_facts(shape, kv_type=default or "f16", backend=gpu_backend(b), mods=on)[f"{NS}.kv_elems_per_token"] or None
    per_layer = shape["dequant"] or None  # one attended layer's K and V: a draft head's layer
    out[f"{NS}.kv_dequant_bytes"] = dequant_bytes(shape, gpu_backend(b))  # the -ctk row's cost reads it on every backend (0 where none is made)
    out[f"{NS}.kv_dequant_types"] = [t for t in kinds if layout[t][0] > 1 and mem[t][f"{NS}.kv_dequant_bytes"] > 0]  # where the copy stays (an on mod reads some in place)
    out[f"{NS}.vocab_size"], src[f"{NS}.vocab_size"] = profile.get("vocab_size"), "the model's profile"
  except Exception as exc:  # noqa: BLE001  an unread shape is a stated unknown; the raw text is provenance
    elems, per_layer, src["kv_bytes_per_token"] = None, None, f"the model's shapes could not be read: {type(exc).__name__}: {exc}"
  size = lambda t: elems * layout[t][1] / layout[t][0]  # noqa: E731  bytes per token at a type: its block's bytes over its block's elements
  out[f"{NS}.kv_type_bytes"], out[f"{NS}.kv_elems_per_token"] = {t: layout[t][1] / layout[t][0] for t in kinds}, elems
  if elems and default in kinds:
    out["kv_bytes_per_token"] = size(default)
    out[f"{NS}.kv_sizes"] = ", ".join(w["kv_size"].format(type=t, bytes=size(t)) for t in kinds)
    src["kv_bytes_per_token"] = f"roofline/prefill_work.kv_bytes_per_token's elements (the attended layers) at the build's default type, {default}"
  setup = options.get("kv")  # the Recommended setup's type (--kv), else the measured runs' (tune.kv_of): the -ctk row starts from it
  out[f"{NS}.kv_setup"] = setup if setup in kinds else None
  out[f"{NS}.kv_setup_from"] = options.get("kv_from") or w["kv_setup_from"]
  out[f"{NS}.kv_setup_output"], out[f"{NS}.kv_setup_output_why"] = "untested", w["kv_setup_untested"]
  src[f"{NS}.kv_setup"] = (f"--kv {setup}: {out[f'{NS}.kv_setup_from']}" if setup in kinds else
                           f"--kv {setup}: not a type this build has flash attention kernels for, so not used" if setup else "no --kv given")
  topo = {"l3": host.get("cpu_l3_cores"), "physical": host.get("cpu_physical_cores"), "logical": host.get("cpu_logical_cores")}
  out[f"{NS}.thread_candidates"] = sorted({int(v) for v in topo.values() if v})
  src[f"{NS}.thread_candidates"] = "the CPU's topology (target/host.cpu_cores): " + ", ".join(f"{k} {v}" for k, v in topo.items() if v)
  given = options.get("draft")
  if given and not pathlib.Path(given).expanduser().is_file():
    raise Refused(w["no_head"].format(head=given))
  heads = [pathlib.Path(given).expanduser()] if given else llama_mtp.heads(model)
  head = str(heads[0].absolute()) if len(heads) == 1 else None
  layers, blk = 0, {}
  if head:
    kv = gguf.read_gguf_layout(heads[0])[0]
    layers = int(kv.get(f"{kv.get('general.architecture')}.nextn_predict_layers") or 0)
    blk = {} if layers else block_head(heads[0], (header["meta"] or {}).get(f"{header['meta'].get('general.architecture')}.embedding_length"))
  pick = rec.mtp_tune(options.get("machine_facts"), ENGINE, str(pathlib.Path(model).expanduser()), host.get("context_tokens"), b.get("backend"), b.get("build"),
                      seqs=host["served_requests"]) if head else \
    {"k": None, "says": None, "why": w["heads"].format(heads=", ".join(h.name for h in heads)) if heads else w["no_heads"]}
  out |= {"model_draft_layers": layers, f"{NS}.mtp_head": head, f"{NS}.mtp_k_measured": pick["k"], f"{NS}.mtp_why": pick["why"], f"{NS}.mtp_says": pick["says"],
          f"{NS}.draft_block": blk.get("block", 0), f"{NS}.draft_kind": "mtp" if layers else blk.get("kind"), f"{NS}.draft_block_why": blk.get("why"),
          f"{NS}.draft_window_cell_elems": blk.get("window_cell_elems", 0), f"{NS}.draft_window": blk.get("window", 0),
          f"{NS}.draft_feature_row_bytes": blk.get("feature_row_bytes", 0), f"{NS}.batch_default": int(tune.given("-b", out, ENGINE) or knob_default(ENGINE, "-b")), f"{NS}.logit_bytes": formats.elem_bytes("F32"), f"{NS}.draft_logit_rows": (head_rows(header_of(head)) or head_rows(header)) if head else 0,
          f"{NS}.draft_ubatch": int(du) if (du := flag_value([str(x) for x in options.get("extra") or []], (_row()["draft"]["ubatch"],))) and du.isdigit() else 0}
  if (kind := out[f"{NS}.draft_kind"]) and kind not in _row()["draft"]["types"]:
    raise Refused(w["no_spec_type"].format(kind=kind, draft=head))
  out |= {f"{NS}.draft_spec_type": _row()["draft"]["types"].get(kind) if kind else None, f"{NS}.swa_pad": _row()["draft"]["swa_pad"],
          f"{NS}.draft_ks": [None, blk["block"]] if blk and dk is None else [], f"{NS}.draft_kv_flag": kv_given[1][0] or "",
          f"{NS}.kv_from_flags": tune.given(_flag_of("kv_default"), out, ENGINE) is not None}
  gains = {str(k): g for k, g in sorted((pick.get("gains") or {}).items())} if pick["k"] and dk is None else {}  # the fit's draft counts: only where one is used, never the flags' own
  out |= {f"{NS}.draft_kv_elems_per_token": blk["kv_elems_per_token"] if blk else per_layer * layers if per_layer else None, f"{NS}.draft_weight_bytes": draft_on_card(heads[0], options.get("mods") or ()) if head else None,
          f"{NS}.mtp_ks": [None, *gains] if gains else [], f"{NS}.mtp_gains": {k: g[0] for k, g in gains.items()},
          f"{NS}.mtp_gain_words": {k: w["mtp_gain"].format(k=k, speedup=g[0], context=g[1]) for k, g in gains.items()}}
  units = options.get("gpu_units") or _units()  # the verify step's tokens: the flags' draft count, else the measured one
  q = 1 + int((out[f"{NS}.draft_tokens"] or 0) if dk is not None else (pick["k"] or 0))
  kvt = out[f"{NS}.kv_setup"] or out[f"{NS}.kv_default"]
  out[f"{NS}.kv_splits"], out[f"{NS}.kv_splits_why"] = kv_split_points(model_shape(header, 0, False), q, *units[:2], context=host.get("context_tokens"),
                                                                       quantized=kvt in out[f"{NS}.kv_quantized_types"], nvidia=(units[2] or 0) >= _row()["fattn_launch"]["min_sm"])
  src[f"{NS}.kv_splits"] = "engines.llama.cpp.fattn_launch over the GGUF header, the draft count and the target's SMs (data/targets.json)"
  src |= {f"{NS}.draft_block": blk["why"] if blk else "no block draft head", f"{NS}.draft_spec_type": "engines.llama.cpp.draft.types by the head's kind",
          f"{NS}.draft_window_cell_elems": "the draft header's windowed layers (profile.gguf.kv_slots)" if blk else "no block draft head",
          "model_draft_layers": f"{heads[0].name}: its nextn_predict_layers" if head else "no MTP head (--draft, or one beside the model)",
          f"{NS}.mtp_head": "--draft (given)" if given else "the one MTP head beside the model (collectors/llama_mtp.heads)"}
  return out, src


# --- the command and a measured point -----------------------------------------------------------------------------------

def _placement(f:dict[str, Any]) -> list[str]:
  if f.get("shared_memory") or not f.get("layers_in_ram"):
    return []
  return ["--cpu-moe"] if f["layers_in_ram"] >= f["layers"] else ["--n-cpu-moe", str(f["layers_in_ram"])]


def _env_flags(values:list[dict[str, Any]], f:dict[str, Any] | None = None, extra:list[str] | None = None) -> tuple[dict[str, str], list[str]]:
  """The env block and the flags; -b is raised to -ub when -ub is larger than llama-server's default batch. A flag row's
  `with` adds the flags it goes with (their values filled from the row's value and the facts), and its `with_draft` those
  for the draft model, only when a draft model (-md) is in the command. extra: the server command's own flags (a run's
  --flags), given where the command runs: a drafting command gets its head (head_flags)."""
  from boltbeam.workflow.tune import say
  env = {v["name"]: v["value"] for v in values if v["kind"] == "env"}
  flags: list[str] = []
  given = {v["name"] for v in values}
  fill = lambda t, v: say(t, {**(f or {}), "value": v["value"]})  # noqa: E731
  from boltbeam.workflow.tune import knobs
  aka = {k["name"]: (k["name"], *k.get("aliases", ())) for k in knobs(ENGINE)}
  named = {x.split("=", 1)[0] for x in extra or []}
  values = [v for v in values if not (v["kind"] != "env" and named & set(aka.get(v["name"], (v["name"],))))]  # a flag --flags give, any spelling, any kind: theirs
  for v in values:
    if v["kind"] == "flag":
      flags += [v["name"], v["value"], *(x for k, t in (v.get("with") or {}).items() for x in (k, fill(t, v)))]
      if v["name"] == "-ub" and "-b" not in given and int(v["value"]) > knob_default(ENGINE, "-b"):
        flags += ["-b", v["value"]]
  if extra is not None:
    flags += head_flags(f or {}, flags, extra)
  if _row()["draft"]["model"] in flags:
    flags += [x for v in values if v["kind"] == "flag" for k, t in (v.get("with_draft") or {}).items() for x in (k, fill(t, v))]
  return env, flags + [v["name"] for v in values if v["kind"] == "switch" and v["value"] == "on"]  # no value: after the pairs


def head_flags(f:dict[str, Any], flags:list[str], extra:list[str] | None = None) -> list[str]:
  """The draft model flag with the head (-md HEAD) when the command drafts (a draft count or a speculation type, set by a
  row or given in --flags) and names no draft model itself: the head goes with the drafting, measured draft count or not
  (a server told to draft with no head stops: "failed to create MTP context")."""
  given = [*flags, *(extra or [])]
  row = _row()["draft"]
  if not f.get(f"{NS}.mtp_head") or flag_value(given, (row["model"], "--model-draft")) is not None:
    return []
  spec, count = flag_value(given, ("--spec-type",)), flag_value(given, (row["count"],))
  drafts = spec == (f.get(f"{NS}.draft_spec_type") or "draft-mtp") or (spec is None and count not in (None, "0"))  # a draft asked: the head's type or a count above 0
  return [row["model"], f[f"{NS}.mtp_head"]] if drafts else []


def render(values:list[dict[str, Any]], f:dict[str, Any], b:dict[str, Any], model:str, extra:list[str] | None = None) -> dict[str, Any]:
  from boltbeam.workflow import mods
  env, flags = _env_flags(values, f, extra or [])
  ctx = [] if flag_value(extra or [], ("-c", "--ctx-size")) or not f.get("context_tokens") else ["-c", str(f["context_tokens"])]  # the context the KV estimate used
  ctx += [] if flag_value(extra or [], NP) or not f.get("served_requests") else ["-np", str(f["served_requests"])]  # not llama-server's auto: 4 slots, KV shared
  argv = [b["build"], "-m", model, *cs.all_layers(extra), *_placement(f), *ctx, *flags, *(extra or [])]
  place = _placement(f)  # where the experts sit: a run takes it as a setting, so "use these" copies it with the values that assume it
  placement = [{"name": "--cpu-moe", "value": "on"}] if place == ["--cpu-moe"] else [{"name": place[0], "value": place[1]}] if place else []
  return {"env": env, "flags": flags, "config": {}, "argv": argv, "command": mods.command_line(env, argv),
          "placement": placement}


SLOT_FAILED = re.compile(r"cudaMalloc of a [\d.]+ MiB slot failed")  # the streamer's log line (arkey_ie_mods llama.cpp/7592b61d3/pinned-copy-stream)
COMPUTE_BUFFER = re.compile(r"[A-Za-z]+\d+ compute buffer size\s*=\s*([\d.]+) MiB")  # any GPU backend: CUDA0, ROCm0, MTL0
def memory_cmd(backend:str | None) -> list[str]:
  """The driver's --memory-cmd: the tightest card of the build's backend, so a fit and its lowest reading are per card (a
  sum over cards hides one card at zero behind another's free memory)."""
  return [sys.executable, "-c", "import json; from boltbeam.workflow.tune_vllm import gpu_memory; "
          f"print(json.dumps(gpu_memory(every=True, ggml_backend={backend!r}, tightest=True)))"]


def server_log_facts(text:str) -> dict[str, Any]:
  """What a llama-server log says about GPU memory: the streamer's failed slot allocations and the compute buffer it
  logged at load (None when it logged none)."""
  bufs = [float(m) for m in COMPUTE_BUFFER.findall(text)]
  return {f"{NS}.slot_alloc_failures": len(SLOT_FAILED.findall(text)),
          f"{NS}.logged_compute_buffer_bytes": int(max(bufs) * 2**20) if bufs else None}


def point(server:str, model:str, *, prompt:int, flags:list[str], env:dict[str, str], reps:int, port:int, log:pathlib.Path,
          memory:bool = False, backend:str | None = None, context:int | None = None, slots:int = 1) -> dict[str, Any]:
  """One cold real-text prefill of `prompt` tokens in a fresh llama-server (the --prefill driver): {"ms" (the median client
  wall), "facts"}. memory: the driver also reads the GPU's free memory right after load and after the warm-up prompt, and
  the facts add those and what the server's log says (server_log_facts). context: the server's context, as the command
  runs it (at least the prompt plus the driver's headroom), so a fit is measured beside the KV cache the command holds."""
  from boltbeam.collectors import engine_common as ec, llama_server_decode as lsd
  from boltbeam.collectors.llama_server_prefill import CORPUS
  srv_log = log.with_suffix(".server.log")
  argv = [sys.executable, str(lsd.DRIVER), "--server", server, "--model", str(pathlib.Path(model).absolute()), "--port", str(port),
          "--ctx-size", str(max(prompt + lsd.HEADROOM, context or 0)), "--contexts", str(prompt), "--reps", str(reps), "--flags", json.dumps(flags),
          "--log", str(srv_log), "--prefill", "--corpus", str(CORPUS), "--slots", str(slots)] + (["--memory-cmd", json.dumps(memory_cmd(backend))] if memory else [])
  lines = ec.run_driver(argv, env=env, log=log)
  got = next(line for line in lines if line.get("prefill"))
  out: dict[str, Any] = {"ms": statistics.median(got.get("wall_samples_ms") or got["samples_ms"]), "facts": {}}
  if memory:
    mem = got.get("memory") or {}
    out["facts"] = {f"{NS}.free_after_load_bytes": (mem.get("loaded") or {}).get("free"), f"{NS}.free_after_warm_bytes": (mem.get("warm") or {}).get("free"),
                    **server_log_facts(srv_log.read_text(errors="replace") if srv_log.is_file() else "")}
  return out


def decode_point(server:str, model:str, *, flags:list[str], env:dict[str, str], port:int, log:pathlib.Path, context:int | None = None,
                 slots:int = 1, memory:bool = False, backend:str | None = None) -> dict[str, Any]:
  """Decode speed at one request in a fresh llama-server, as the MTP measurement times it (the driver's --mtp-prompts
  mode, collectors/llama_mtp): the shipped short prompts and the real-text long corpus cut to the setup's context, each
  with its task, a reply of collectors/mtp.TOKENS each, the server's own tok/s, held to the loop guard (collectors/mtp.guard:
  a reply that repeats itself is refused). The draft count is the setup's (the engine row's draft count flag, else none). {tokens, depths:
  {depth: {context, per_prompt}}}; memory: and facts, the GPU's free memory right after load and the least after any request (tune's
  gpu_free_after_load_bytes, gpu_free_lowest_bytes: the memory fit's budget)."""
  from boltbeam.collectors import engine_common as ec, llama_mtp, llama_server_decode as lsd, mtp
  prompts = mtp.prompt_set()
  count = _row()["draft"]["count"]
  k = int(flags[flags.index(count) + 1]) if count in flags else 0
  long_tokens = max(0, (context or 0) - prompts["room"] - mtp.TOKENS)  # the long prompts fill the setup's context, as screen mtp --context sizes them
  argv = [sys.executable, str(lsd.DRIVER), "--server", server, "--model", str(pathlib.Path(model).absolute()), "--port", str(port),
          "--ctx-size", str(max(prompts["room"] + long_tokens + mtp.TOKENS + lsd.HEADROOM, context or 0)), "--flags", json.dumps([*flags, "--metrics"]),
          "--mtp-prompts", prompts["path"], "--k", str(k), "--tokens", str(mtp.TOKENS), "--long-tokens", str(long_tokens), "--long-corpus", str(mtp.LONG),
          "--log", str(log.with_suffix(".server.log")), "--end-ids", json.dumps(llama_mtp.end_ids(model)), "--deadline-s", str(llama_mtp.deadline_s(prompts)), "--slots", str(slots)] + (["--memory-cmd", json.dumps(memory_cmd(backend))] if memory else [])
  lines = ec.run_driver(argv, env=env, log=log, timeout_s=llama_mtp.deadline_s(prompts) + llama_mtp.DRIVER_GRACE_S)
  rows, eng = [x for x in lines if "decode_tok_s" in x], next(x["engine"] for x in lines if "engine" in x)
  if why := mtp.guard(rows, eng["real_text"]) + list(mtp.ended(rows, eng["real_text"]).values()):  # paired across settings: an early end refuses
    raise Refused("; ".join(why))
  mem = next((x["memory"] for x in lines if "memory" in x), None) if memory else None
  loaded = (mem or {}).get("loaded") or {}
  return {"tokens": mtp.TOKENS, "depths": {d: {"context": statistics.median(r["context"] for r in rows if r["depth"] == d),
                                               "per_prompt": {r["prompt"]: r["decode_tok_s"] for r in rows if r["depth"] == d}}
                                           for d in sorted({r["depth"] for r in rows})},
          **({"facts": {"gpu_free_after_load_bytes": loaded.get("free"), "gpu_free_lowest_bytes": (mem.get("lowest") or loaded).get("free")}} if mem else {})}


def help_flags(text:str) -> set[str]:
  """Every flag a tool's --help lists on its option lines."""
  return {m for ln in text.splitlines() if re.match(r"\s*-", ln) for m in re.findall(r"(?<![\w-])(--?[a-zA-Z][\w-]*)", ln.split("  ")[0])}


def gate_flags(values:list[dict[str, Any]], f:dict[str, Any], accepted:set[str]) -> tuple[dict[str, str], list[str]]:
  """The setup as the output check's tool runs it: the placement and each of the command's flags the tool accepts (its
  --help: the server's own and the draft model's are not its; a draft cache's flags only beside a draft model it loads)."""
  took = lambda d: {k: t for k, t in (d or {}).items() if k in accepted}  # noqa: E731
  env, flags = _env_flags([{**v, "with": took(v.get("with")), "with_draft": took(v.get("with_draft"))} for v in values
                           if v["kind"] == "env" or v["name"] in accepted], f)
  return env, [*_placement(f), *flags]


def launch_measure(model:str, b:dict[str, Any], f:dict[str, Any], *, port:int, out:pathlib.Path, extra:list[str] | None = None) -> Callable[..., Any]:
  """run(values=, prompt=, reps=, tag=) -> wall ms: a fresh llama-server per point with that setup. facts=True: {"ms",
  "facts"} with the GPU's free memory after load and after one prompt, and the server log's slot failures (a fit sweep).
  decode=True: decode speed per real-text prompt at one request (decode_point). agree=setup values, texts=, context=:
  Speed up's accuracy check (llama-perplexity, one pair per document, one chunk of the context each) of these values
  against those, on one model; refused when the two do not differ or the tool does not take a flag they differ in.
  floor=True, texts=, context=: the engine's own noise at these values (quantization/speed_up.noise_floor, Speed up's
  function and cache: the same check of the values against themselves, with the engine's declared change)."""
  def run(*, values, prompt, reps, tag, facts=False, decode=False, agree=None, texts=None, context=None, floor=False):
    if floor:
      from boltbeam.quantization import speed_up
      from boltbeam.quantization.head_writers import gguf_quantize as gq
      env, flags = gate_flags(values, f, help_flags(build_help(gq.tool(b["build"], "llama-perplexity"))))
      return speed_up.noise_floor(pathlib.Path(model), ENGINE, gq, b["build"], texts, src_flags=flags, dst_flags=flags, env=env, ctx=context, chunks=GATE_CHUNKS)
    env, flags = _env_flags(values, f, extra or [])
    if agree is not None:
      from boltbeam.quantization.head_writers import gguf_quantize as gq
      accepted = help_flags(build_help(gq.tool(b["build"], "llama-perplexity")))
      a, c = ({v["name"]: v for v in vals} for vals in (agree, values))
      differ = [a.get(n) or c[n] for n in sorted(a.keys() | c.keys()) if (a.get(n) or {}).get("value") != (c.get(n) or {}).get("value")]
      if not differ:
        raise Refused("the output check would compare a setting with itself")
      if any(r["kind"] == "env" for r in differ):
        raise Refused("the output check runs both settings in one environment, and these two differ in their environment variables")
      draft = _row()["draft"]["model"] in accepted  # no draft model there: no draft cache
      if missing := [x for r in differ for x in (r["name"], *(r.get("with") or {}), *((r.get("with_draft") or {}) if draft else ())) if x not in accepted]:
        raise Refused(f"llama-perplexity does not take {', '.join(missing)}, so the answers with it cannot be checked")
      base_env, base = gate_flags(agree, f, accepted)
      cand = gate_flags(values, f, accepted)[1]
      return gq.accuracy(model, model, b["build"], texts, src_flags=tuple(base), dst_flags=tuple(cand), env=base_env, ctx=context, chunks=GATE_CHUNKS)
    if decode:
      return decode_point(b["build"], model, flags=[*cs.all_layers(extra), *_placement(f), *flags, *(extra or [])], env=env, port=port,
                          log=out / f"{tag}.driver.log", context=f.get("context_tokens"), slots=f["served_requests"], memory=facts, backend=gpu_backend(b))
    got = point(b["build"], model, prompt=prompt, flags=[*cs.all_layers(extra), *_placement(f), *flags, *(extra or []), "--no-warmup"], env=env,
                reps=reps, port=port, log=out / f"{tag}.driver.log", memory=facts, context=f.get("context_tokens"), slots=f["served_requests"], backend=gpu_backend(b))
    return got if facts else got["ms"]
  return run
