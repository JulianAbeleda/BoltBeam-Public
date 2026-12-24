"""The model and the run folder as facts for a screen: `python -m boltbeam.workflow.screen <command>`.

This is the one machine-readable seam between BoltBeam's artifacts and anything that shows them (the Go TUI in
`tui/`, or an agent). Python stays the only writer of run artifacts; readers get JSON. Every command prints one
JSON object on stdout and exits 0, or prints `{"kind": "error", "error": ...}` and exits 1. `results` exits 3
when the run holds no measurement yet; the facts are still printed, so a screen can say what is missing.

    targets                                    the registered chips and which of them carry a ceiling
    chips                                      every chip in Setup's groups: this machine, measured, not measured
                                               yet, families (workflow/chips.py)
    autoscan [--remeasure]                     use the profile that fits this machine's GPU, or measure and save
                                               a new one; --remeasure refreshes a profile made here
    detect                                     the chip this machine is, as autoscan reads it (target_id or null)
    ceiling  MODEL | --profile P  --target T   the roofline: the best tokens/s this chip allows for this model
    ceilings MODEL | --profile P               the decode limit on every registered chip with a ceiling (what-if)
    recommend MODEL | --profile P --target T [--gpus N] [--engine E]  the engine settings for this model on this machine: context, speed, flags (derived)
    tune MODEL --engine E [--build B] [--measure]  Tuned for this machine: each knob's value, source and reason (workflow/tune.py);
                                               --measure prints pipeline progress lines, then the page
    offload MODEL --target T [--engine E]  (also `boltbeam offload`) the offload page: what goes to the card and to RAM, each setup's limits, the pinned-copy gap (derived)
    runs     --root DIR [--all]                one summary per run folder under DIR; --all adds DIR/.work and the
                                               saved runs, each row marked where: runs, work or saved
    run      --run DIR | --run ID --root DIR   the stages, what is blocked, the next step, the results; an id is
                                               looked up in DIR/ID, DIR/.work/ID, then SAVED/ID (find_run)
    delete   --run DIR --root ROOT             remove one run folder; refused unless DIR is a run directly under ROOT
    save     --run DIR --to SAVED              export a run: the run, results.json, report.html, summary.txt
    saved    --root SAVED                      the saved runs, newest first, with the share of the limit reached; a run
                                               brought home by `boltbeam fetch` says from where and when (fetched)
    clean-work --work DIR --before ISO         remove temporary runs started before ISO (never --keep ones)
    results  --run DIR | --run ID --root DIR   what won per role, the timing against the ceiling, the regimes
    plain    --run DIR | --run ID --root DIR   the plain-results block (report/plain.py), the words every screen shows:
                                               layer 1 (how fast, how close, what holds it back, the top three parts
                                               with their gains, the trust line) and layer 2 (the four-column table,
                                               How it was measured, Machine and engine, the glossary)
    words                                      the plain words (data/plain_words.json): stage names, glossary, templates
    speedup-offer MODEL                        Speed up for this model: enabled or why not, the copy's size, the stages' expected seconds
    speedup-plain LOG                          a Speed up job's log as layer 1: kept, not kept, refused or crashed, in plain words
    speedup-verify COPY                        a copy against its record (derive lighter-head --verify), pass or the plain reason
    head-to-head --a DIR --b DIR [--bands F]   two runs side by side (compare_runs): their headline figures, the better
                                               one marked, what differs; their parts too when both are of one model
    emit     --run DIR | --run ID --root DIR   Emit: write <run>/gameplan.json and gameplan.md (workflow/gameplan.py), the
                                               run's measured work turned into investigations, or per-role kernel instructions when supported,
                                               from the run's own files only; prints where, the plan and its markdown.
                                               Refused (exit 1) before a run has a per-role table. Refreshes report.html.
    pipeline MODEL --run DIR --target T        load, autoscan, analyze, [measure], [ingest-probe, ingest-timing], output;
                                               `pipeline steps: N` (counted stages only) and `pipeline counted:`
                                               first, then one text line per stage, for tailing.
                                               --measure auto runs the target's BoltBeam collector here when this
                                               machine can (Metal: collectors/metal_native.py; NVIDIA: the
                                               llama-bench decode, collectors/llama_bench_decode.py) and writes
                                               measure_status.json either way: measured, skipped or failed, with
                                               the reason and the command to run instead. --provider llama.cpp
                                               (default), arkey, vllm, ollama or tensorrt-llm picks the engine;
                                               an engine that cannot read the model's weight format is refused, and
                                               so is a busy GPU. --batch 1,32 also times a decode step of 32 streams.
    engines                                    look for every engine on this machine now and save what was found
                                               (collectors/engine_scan.py, ~/.boltbeam/engines.json); the screen runs
                                               it at boot, and `providers` reads the saved paths after env and PATH
    engines --update [--engine E] [--into DIR]  look at each engine's upstream releases; install a newer one beside
                                               the current build, as pending (workflow/engine_update.py, the only
                                               installer). pipeline --analyze runs the previous build once, compares
                                               (RUN/engine_upgrade.json), then makes it current; --upgrade-engines first
    engines --latest                           each engine's build against upstream's newest release (a look at most
                                               once per engine_latest_max_age_h); the screen runs it after the scan
    mods --engine E [--src DIR] [--base V] [--apply] [--label L] [--mod ID]
                                               the arkey_ie_mods mods that fit the build you run (workflow/mods.py):
                                               --apply builds them into a clone of its checkout (yours is untouched),
                                               the series' identical and quality-gated ones (the benchmarked set)
                                               unless --label or --mod narrow it, configured with the base commit
                                               (a tree without .git: the mods' base, or --base) and checked against it;
                                               recorded as not verified
    update [--skip V]                          is a newer BoltBeam released: the installed and newest versions, how to
                                               upgrade this install; --skip V keeps V from prompting (cli/self_update.py)
    providers --target T                       the engines that can measure here (collectors/providers.ENGINES),
                                               each with the reason when it cannot, the weight formats it reads,
                                               and how step 5 times its roles
    gpu-free --target T                        is the GPU free, or which program holds it
    mtp MODEL --target T --out DIR [--engine E] [--build B] [--draft HEAD] [--ks 1,2,3] [--context N]  multi-token prediction per
                                               draft count k on vLLM or llama-server (more k while a larger one could still
                                               win) on the shipped natural prompts at a short and a long context, against
                                               k=0: tok/s per prompt and their spread, acceptance
    role-time --run DIR [--provider P]         time every role inside a real decode with the run's provider
                                               (collectors/providers.py); feeds `results.loss`
    compare-ready --run DIR                    whether step 5 can compare kernels per role: no (retired 2026-11-21)
    compare  --run DIR                         the per-role kernel comparison: retired 2026-11-21, refused in words.
                                               Run's "search" stage runs the region search (the kernel generator's
                                               contract) where it applies, else skips with a reason
                                               (kernel_compare/search_status.json, results loss.search).

Nothing here computes a new kind of fact. The ceiling is `model_roofline` exactly as `roofline-theoretical`
calls it, with tokens/s read off the floor (one token at context 1 for decode; the context's tokens for
prefill). The stage order, the next-step ladder and the hot-kernel pick are the report's (`report/html.py`);
the stages `pipeline` runs are the workflow's own functions. The contract is pinned by `tui/testdata`: the
fixture run folders and the expected JSON, checked by `tests/test_workflow_screen.py` here and by
`tui/internal/seam` on the Go side.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import shutil
import sys
from typing import Any

from boltbeam.cli import self_update
from boltbeam.collectors import capture_settings, engine_builds, engine_families, engine_scan, mtp, providers, arkey_role_time
from boltbeam.collectors import replay as rp
from boltbeam.core import draft_count
from boltbeam.core.canonical import pretty_json
from boltbeam.profile.loaders import profile_from_model
from boltbeam.quantization import speed_up
from boltbeam.report import plain, speed_up_plain
from boltbeam.target.targets import adopt_run_chip, get_target
from boltbeam.target import gpu as tgpu
from boltbeam.trace import replay_trace as rt
from boltbeam.vocab import Workload
from boltbeam.roofline import limit
from boltbeam.workflow import chips, engine_update, fetch, gameplan, layout as lay, output_run, pipeline, recommend as rec
from boltbeam.workflow import repeat_bands as rb, replay as rw, results as rs, run_folder as rf
from boltbeam.target.hardware import hardware_profile
from boltbeam.artifacts.run_io import load_manifest, optional, read_json
from boltbeam.collectors.capture_scope import PIN_RUNS
from boltbeam.core.refused import Refused, owner_import
from boltbeam.vocab import SCHEMA_TUI as SCHEMA
from boltbeam.workflow.text_report import summary_text, why_no_roles

def compare_ready(run:pathlib.Path, root:pathlib.Path | None = None) -> dict[str, Any]:
  """Whether step 5 can time roles here (the fork, its venv, numpy, the model: role-time) and compare kernels per role
  (no: retired 2026-11-21, said in words). Kept out of `results`, whose pinned JSON must not depend on the machine."""
  from boltbeam.search import tinygrad_fork
  from boltbeam.search.search_stage import RETIRED
  manifest = load_manifest(run)
  out = {"schema": SCHEMA, "kind": "compare_ready", "id": run.name}
  try:  # the runtime role times come from, named once (arkey_role_time.runtime_name)
    out["runtime"] = arkey_role_time.runtime_name(get_target(manifest.get("target_id")))
  except SystemExit:
    out["runtime"] = None
  return out | tinygrad_fork.readiness(root, model=manifest.get("model_path")) | {
    "applies": False, "compare_message": f"Comparing kernels per role: {RETIRED}."}

def compare_runs(a:pathlib.Path, b:pathlib.Path, bands:dict[str, Any] | None = None) -> dict[str, Any]:
  """Two runs head to head (report/plain.head_to_head): their headline figures side by side and what differs, for any
  two measured runs. The parts are compared too when both runs are of the same model (plain.model_name): the replay
  diff or the engine-upgrade audit (diff), or replay-cross for two replays from different engines; a refusal there is
  one plain line (plain.parts_note), never a refusal of the whole compare."""
  from boltbeam.workflow.diff import DiffRefused
  ra, rb = rs.results(a), rs.results(b)
  head = plain.head_to_head({"id": a.name, "res": ra, "run": a}, {"id": b.name, "res": rb, "run": b})
  out = {"schema": SCHEMA, "kind": "head_to_head", "head": head, "lines": [], "plain": None, "parts_note": None}
  if head["refused"]:
    return out
  same = plain.model_name(ra, a) == plain.model_name(rb, b)
  refused = None
  if same:
    try:
      if ra.get("workload") == rb.get("workload") == "replay" and providers.run_provider(a) != providers.run_provider(b):
        c = rw.cross(a, b)
        out["lines"] = rw.cross_lines(c)
      else:
        d = rw.diff(a, b, bands=bands)
        out.update(lines=rw.diff_lines(d), plain=plain.compare(d))
    except DiffRefused as exc:
      refused = exc
  out["parts_note"] = plain.parts_note(same, refused)
  return out


def replay_command(args) -> dict[str, Any]:
  """The replay's seam commands: list the shapes, find running servers, compare two runs."""
  if args.command == "replay-shapes":
    table = rt.shapes()
    return {"schema": SCHEMA, "default": table["default"],
            "shapes": [{"name": n, "label": rt.label(rt.shape(n)), "words": s["words"]} for n, s in table["shapes"].items()]}
  if args.command == "replay-servers":
    return {"schema": SCHEMA, "servers": rp.running_servers()}
  if args.command == "replay-cross":
    c = rw.cross(pathlib.Path(args.a).expanduser(), pathlib.Path(args.b).expanduser())
    return {**c, "lines": rw.cross_lines(c)}
  if args.command == "head-to-head":
    return compare_runs(pathlib.Path(args.a).expanduser(), pathlib.Path(args.b).expanduser(),
                        bands=read_json(args.bands) if getattr(args, "bands", None) else None)
  if args.command in ("replay-diff", "diff"):
    d = rw.diff(pathlib.Path(args.before).expanduser(), pathlib.Path(args.after).expanduser(),
                bands=read_json(args.bands) if getattr(args, "bands", None) else None)
    return {**d, "lines": rw.diff_lines(d), "plain": plain.compare(d)}
  from boltbeam.collectors.forced_replay import publish  # replay-review
  publish(pathlib.Path(args.run),read_json(args.inputs))
  output_run(pathlib.Path(args.run))
  return rs.results(pathlib.Path(args.run))

# --- the command line ------------------------------------------------------------------------------------------

def provider_list(target, root:pathlib.Path | None = None, gpu_count:int | None = None, profile:dict[str, Any] | None = None,
                  facts:dict[str, Any] | None = None) -> dict[str, Any]:
  """The providers that can measure this target here, how step 5 would time their roles, and the GPU layouts each
  can run on this machine (one GPU unless more are found). With the model's profile and this machine's facts, each
  layout carries its predicted decode limit (layout.limit), the highest marked recommended, and a note when the model
  fits one GPU; a layout whose limit cannot be derived keeps its words."""
  devs = tgpu.devices(hardware_profile()["gpu"])
  n = gpu_count if gpu_count is not None else len(devs)
  from boltbeam.workflow import mods
  rows = [{**p, "layouts": lay.layouts(n, p["provider"], target.backend), "settings": capture_settings.offered(p["provider"]),
           # the Engine picker offers Apply mods (screen mods); mods_note: why it does not on this chip (the mods' chip rows), said in its place
           "mods": p["provider"] in mods.pointer()["apply"] and not mods.chip_note(p["provider"], target.target_id),
           "mods_note": mods.chip_note(p["provider"], target.target_id) if p["provider"] in mods.pointer()["apply"] else None}
          for p in providers.available(target, tinygrad_root=root, cached=True)]
  note = None
  if n > 1 and profile and facts:
    try:
      model_bytes = limit.ceiling(profile, target, read=limit.read_bandwidth(facts))["decode"]["bytes_moved"]
    except (Refused, SystemExit):
      model_bytes = None
    if model_bytes:
      for r in rows:
        r["layouts"] = lay.predict(r["layouts"], r["provider"], bytes_per_token=model_bytes, facts=facts,
                                   hidden_size=profile.get("hidden_size"), layers=profile.get("layer_count"))
      note = lay.recommend([l for r in rows for l in r["layouts"]], model_bytes, devs)
  return {"schema": SCHEMA, "kind": "providers", "target_id": target.target_id, "default": providers.DEFAULT,
          "gpu_count": n, "providers": rows, "families": mods.with_forks(engine_families.rows(rows), rows), "note": note,
          "repeat_runs": PIN_RUNS}  # Setup's Repeats offers this n; the Engine picker shows families (engine_families)


def recommended(profile:dict[str, Any], target, *, engine:str = "vllm", gpus:int | None = None, facts:dict[str, Any] | None = None,
                seqs:int = 1, context:int | None = None, check_in:list[pathlib.Path] | None = None, **offload) -> dict[str, Any]:
  """The engine settings for this model on this machine's GPUs (workflow/recommend.py): derived, nothing runs.
  check_in (run folders): also start the engine once with the recommended flags, read its own KV figures, cache its
  overhead in the newest machine facts there and add predicted against measured as `check`."""
  devs = tgpu.devices(hardware_profile()["gpu"])[:gpus or None]
  args = dict(target=target, seqs=seqs, context=context or rec.CONTEXT, typed=context is not None, **offload)
  if engine == "llama.cpp" and devs:  # the engine's fit reads the GPU's free memory now, as tune's does (one reading, one estimate)
    from boltbeam.workflow.tune_vllm import gpu_memory
    args["free_bytes"] = gpu_memory(every=True, ggml_backend=rec.vendors.for_backend(target.backend).ggml_backend).get("free_min")
  out = {"schema": SCHEMA, "kind": "recommend", "target_id": target.target_id, **rec.setup(profile, facts, engine, devs, **args)}
  out["mtp_measure"] = mtp_offer(out.get("mtp_measure"), profile["source"], context, engine)
  from boltbeam.workflow import figures, tune
  if engine in tune.engines() and hasattr(ad := tune.adapter(engine), "machine_figures"):  # a figure borrowed for this target is said here too
    out["figures_said"] = figures.said(ad.machine_figures(target.target_id)[1], None, lambda when: True)
  if check_in is None:
    return out
  free = gpu_free(target)
  if not free["free"]:
    raise Refused("Check needs a free GPU: " + free["reason"])
  found = lay.newest_facts_file(check_in, target.target_id)
  try:
    got = rec.check(out, profile["source"], facts_file=found[0] if found else None, facts=facts)
  except ValueError as exc:
    raise Refused(str(exc)) from exc
  after = rec.setup(profile, rec.facts_with_overhead(facts or {}, engine, got["overhead"], "", path=got["key"]), engine, devs, **args)
  return {**out, "check": {**got, "after": rec.compare(after, got["overhead"], got["layout"])}}


def run_time_budget(model:str, engine:str, roots:list[pathlib.Path], prompt:int, target:str | None = None) -> dict[str, Any] | None:
  """The measured time budget of the newest run under roots, of this model, engine and chip (target), whose results.json holds one that
  stands for this prompt (tune.budget_unusable); its "what" names the run. None when no run has one."""
  from boltbeam.profile.ir import model_name
  from boltbeam.workflow import tune
  mid, runs = model_name(model), []
  for root in roots:
    runs += [p for p in root.glob("*/results.json") if rf.is_run(p.parent)]
  for p in sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True):
    try:
      man = load_manifest(p.parent)
      if man.get("model_id") != mid or providers.run_provider(p.parent) != engine or (target and man.get("target_id") != target):
        continue
      budget = {**tune.time_budget(p, prompt), "what": f"the saved run {p.parent.name}"}
    except (Refused, ValueError, OSError):
      continue
    if tune.budget_unusable(budget, prompt) is None:
      return budget
  return None


def mtp_sized(model:pathlib.Path, head:str | None) -> tuple[dict[str, Any], int]:
  """What the long context is sized from: the model's position limit and KV in the keys speed_up.long_context reads
  (config.json; a GGUF's from its profile, the one KV rule), and the bytes on the GPU (a GGUF's resident tensors, as the
  recommended setup counts them, and its draft head's file)."""
  if model.suffix != ".gguf":
    return json.loads((model / "config.json").read_text()), speed_up.checkpoint_bytes(model)
  from boltbeam.roofline import prefill_work as pw
  p = profile_from_model(str(model)).to_json()
  cfg = {"max_position_embeddings": p["metadata"]["context"]["length"], "kv_bytes_per_token": int(pw.kv_bytes_per_token(p, element_bytes=2) or 0)}
  return cfg, rec.weights_resident(rec.tensor_bytes(model), text_only=True) + (pathlib.Path(head).stat().st_size if head else 0)


def mtp_long(model:pathlib.Path, long_tokens:int | None, context:int | None, tokens:int, engine:str = "vllm",
             head:str | None = None, fit_in:pathlib.Path | None = None, k_top:int = draft_count.K_MAX, build:str | None = None,
             extra:list[str] | None = None) -> tuple[int, str]:
  """The long depth's document tokens and why. --long-tokens as asked; --context N: the document tokens that keep the
  prompt room (the chat template and the task), the document and the measured tokens within N, refused past the model's position limit or the KV that fits
  (quantization/speed_up.long_context at the engine's GPU share and reserve, mtp_sized); neither: Speed up's long
  context less that room. Past the long-depth corpus's length a long depth is refused here, before an engine loads.
  fit_in: the run's folder, where an engine with its own fit (the module's fit_context: llama.cpp's common_fit_params,
  with the draft head at k_top, the largest asked draft count; a k the sweep grows to is fitted on its own, mtp_admit) is asked what context it holds on the GPU's
  free memory now; that bounds the KV in place of the byte count, and a context it cannot hold is refused before a load."""
  if long_tokens is not None and context:
    raise mtp.MtpRefused("--long-tokens and --context both set the long depth: give one")
  room, docs = mtp.prompt_set()["room"], min(d["qwen3_tokens"] for d in json.loads(mtp.LONG.read_text())["documents"])
  if (long_tokens or 0) > docs or (context or 0) - room - tokens > docs:  # docs: the corpus as one tokenizer reads it; the driver refuses a shorter read
    raise mtp.MtpRefused(f"the long-depth corpus holds about {docs:,} tokens a document (data/mtp_long_corpus.json): ask a long depth within it")
  if long_tokens is not None:
    return long_tokens, "asked (--long-tokens)"
  if context and context - room - tokens < 1:
    raise mtp.MtpRefused(f"--context {context} is too short to measure: it must hold the prompt room ({room}) and the {tokens} measured tokens")
  from boltbeam.workflow import tune_vllm
  total = tune_vllm.gpu_memory().get("total")
  if not total:
    raise mtp.MtpRefused("the GPU's memory could not be read, so the long context cannot be sized: pass --long-tokens")
  cfg, weights = mtp_sized(model, head)
  if (m := mtp.engine(engine)) is None:
    raise mtp.MtpRefused(f"{engine} has no MTP measurement in its engine row (data/engine_adapters.json)")
  fit = None
  if fit_in is not None and hasattr(m, "fit_context"):
    got, said = m.fit_context(str(model), head, k=k_top, need=context or room + tokens + 1, out=fit_in, build=build, extra=extra)
    fit = (got and got - tokens, said)  # the decode context: the server's less the measured tokens, as the model limit is cut
  lc = speed_up.long_context(cfg, weights, int(total * m.GPU_SHARE), tokens=tokens, reserve=getattr(m, "RESERVE", speed_up.RESERVE_BYTES), engine_fit=fit)
  if context:
    bound = min(("model_limit", "kv_fit"), key=lc["bounds"].get)
    if context > lc["bounds"][bound]:
      raise mtp.MtpRefused(f"--context {context} cannot be measured here: past {lc['bounds'][bound]} tokens, "
                                f"{'the position limit' if bound == 'model_limit' else 'the KV that fits'} ({lc['why']})")
    return context - room - tokens, f"the asked context, {context} (--context), less the prompt room and the measured tokens"
  return lc["context"] - room, f"Speed up's long context, {lc['context']} tokens: {lc['why']}"


def mtp_admit(model:pathlib.Path, head:str | None, engine:str, build:str | None, out:pathlib.Path, need:int, extra:list[str] | None = None,
              allocation:int | None = None):
  """What the sweep asks before it grows past the asked draft counts (fitted at the largest of them): the engine's own fit
  at the new k, at the context the measurement runs (need). None: the engine has no fit, nothing to ask. The callable
  returns None (it fits) or why it does not, and the sweep stops there, said."""
  m = mtp.engine(engine)
  if m is None or not hasattr(m, "fit_context"):
    return None
  if allocation is not None:
    need = m.context_size(need, allocation, extra) - m.CONTEXT_HEADROOM
  def admit(k:int) -> str | None:
    try:
      m.fit_context(str(model), head, k=k, need=need, out=out, build=build, extra=extra)
    except Exception as exc:  # noqa: BLE001  a fit that fails stops the growth, said; the measured ks are kept
      return str(exc) if isinstance(exc, mtp.MtpRefused) else f"its fit failed: {type(exc).__name__}: {exc}"
    return None
  return admit


def mtp_offer(offer:dict[str, Any] | None, model:str, context:int | None, engine:str = "vllm") -> dict[str, Any] | None:
  """Measure MTP's offer with its cost said up front: the stated context (Setup's Context) it measures at, else the
  derived long one, and the tokens it generates first."""
  if not offer or offer.get("blocked"):
    return offer
  try:
    long, why = mtp_long(pathlib.Path(model), None, context, mtp.TOKENS, engine, offer.get("head"))
  except (mtp.MtpRefused, Refused, OSError, ValueError, KeyError) as exc:
    return {**offer, "context": context, "says": None, "blocked": str(exc)}
  w, ps = plain.words()["mtp_pick"]["measure"], mtp.prompt_set()
  return {**offer, "context": context, "says": w.format(ks=", ".join(map(str, offer["ks"])), kmax=draft_count.K_MAX,
                                                        ctx=context or long + ps["room"], why=why, n=len(mtp.long_corpus()["ids"]), long=long)}


def setting_flags(engine:str, settings:list[str]) -> tuple[list[str] | None, list[str]]:
  """Settings (NAME=VALUE, the names a run is asked with) as the engine's own flags, through the one setting<->flag map
  (capture_settings.KNOB_SETTINGS) and the pipeline's value types (ASKED). A setting whose flag is a knob this page tunes
  is left out and named: its value is the page's to set, and a flag given last would pin a sweep."""
  from boltbeam.workflow import tune
  flag_of = {name: flag for flag, name in capture_settings.KNOB_SETTINGS.get(engine, {}).items()}
  knobs = {n for k in tune.knobs(engine, tune.table()) for n in (k["name"], *(k.get("with") or {}), *(k.get("with_draft") or {}))}  # a flag a row sets beside it too
  flags, tuned_here = [], []
  for item in settings:
    name, _, value = item.partition("=")
    if flag_of.get(name) in knobs:
      tuned_here.append(flag_of[name])
    elif flag_of.get(name, "").startswith("-"):  # a config key or a setting only the pipeline takes (matrix backends) is no flag
      kind = capture_settings.ASKED.get(name, (str,))[0]
      flags += [flag_of[name]] if kind is capture_settings.switch and kind(value) else [flag_of[name], str(kind(value))]
  return flags or None, tuned_here


def tuned(model:str, engine:str, build:str | None = None, *, measure:bool = False, knobs:list[str] | None = None,
          experts_in_ram:str | None = None, say=None, prompt:int | None = None, context:int | None = None, replies:str | None = None,
          workload:str | None = None, settings:list[str] | None = None, roots:list[pathlib.Path] | None = None,
          target:str | None = None, draft:str | None = None, kv:str | None = None) -> dict[str, Any]:
  """Tuned for this machine (workflow/tune.py): the engine's knob rows as the Recommended setup page lays them out, and what
  a run passes of them (capture_settings.knob_setting; env rows as environment). Facts only unless measure, which writes
  its progress through say as pipeline lines. prompt, context, replies, workload, settings (NAME=VALUE: the pipeline's
  names, turned into the engine's flags here) and experts_in_ram are Setup's
  (the screen passes what the user set; unset keeps tune's own); kv is the Recommended setup's KV type (its `launch`), which
  the KV row starts from, as that command does; the time budget is the newest run's under roots. An
  engine with no knob table, or a build or model the adapter cannot read, is a refusal in plain words, with no page."""
  from boltbeam.core.refused import Refused
  from boltbeam.workflow import tune
  out = {"schema": SCHEMA, "kind": "tune", "engine": engine, "model": model, "page": None, "refused": None}
  refused = plain.words()["tune"]["page"]["refused"]
  if engine not in tune.engines():
    return {**out, "refused": refused.format(reason=f"BoltBeam has no knob table for {engine} yet")}
  try:
    # below tune's own prompt (the offload command's), the prompt the context holds less tune's room for the reply
    kw: dict[str, Any] = {"prompt": prompt or tune.prompt_at(context), "context": context, "workload": workload or "chat",
                          "reply": tune.reply_budget(replies) if replies else None}
    kw["extra"], tuned_here = setting_flags(engine, settings or [])
    if budget := run_time_budget(model, engine, roots or [], kw["prompt"], target):
      kw["time_budget"] = budget
    if target and roots:  # this chip's facts: an MTP measurement kept there gives the draft count (recommend.mtp_pick)
      kw["machine_facts"] = lay.newest_facts(roots, target)
    from boltbeam.workflow import mods
    with mods.switched(mods.run_env(mods.modded(engine, build) or {})):  # a modded build is tuned as it runs
      res = tune.tune(model, engine, build, measure=measure, knobs_only=knobs, experts_in_ram=experts_in_ram, say=say, draft=draft,
                      **({"kv": kv} if kv else {}), **kw)
  except Refused as exc:
    return {**out, "refused": refused.format(reason=str(exc))}
  if workload:
    res["facts"]["sources"]["workload"] = plain.words()["tune"]["page"]["setup_workload"]
  if tuned_here:
    res["facts"].setdefault("notes", []).append(plain.words()["tune"]["page"]["settings_tuned"].format(knobs=", ".join(tuned_here)))
  modded = (res["build"].get("modded") or {}).get("key")
  return {**out, "build": res["build"].get("build"), "out": res.get("out"),  # none: no series mod in the build: Apply mods' link
          "mods": {"none": not modded and not res["build"].get("series"), "modded": modded},
          "page": tune.page(res, lambda r: capture_settings.knob_setting(engine, r["name"]))}


def engines(*, cached:bool = False) -> dict[str, Any]:
  """Look for every engine on this machine now and save what was found (collectors/engine_scan.py): one row per
  item with its path and how it was found. The screen runs this at boot; `providers` then sees the saved paths."""
  got = engine_scan.cached_or_scan() if cached else engine_scan.scan_and_save()
  return {"schema": SCHEMA, "kind": "engines", "file": got["file"], "scanned_at": got["scanned_at"],
          "seconds": got["seconds"], "engines": engine_scan.rows(got)}

def save(run:pathlib.Path, to_root:pathlib.Path) -> dict[str, Any]:
  """Export a run into the saved-runs folder: the run itself (so it opens again), results.json (this seam's results),
  report.html and summary.txt (the tie-out and the per-role table as text). An existing save is replaced."""
  if not rf.is_run(run):
    raise Refused(f"{run} is not a run folder")
  dest = to_root.expanduser().resolve() / run.name
  if dest == run.resolve():
    raise Refused(f"{run} is already saved in {to_root}")
  res = rs.results(run)  # validate before replacing a previously saved report
  if dest.exists():
    shutil.rmtree(dest)
  shutil.copytree(run, dest, symlinks=True)  # a link stays a link: a run may link a checkpoint's weights (trtllm_decode)
  # Regenerate all presentation artifacts from the same current evidence.
  # Copying an older report/validation file can otherwise contradict results.json.
  output_run(dest)
  (dest / "results.json").write_text(pretty_json(res))
  (dest / "summary.txt").write_text("\n".join(plain.layer1_lines(plain.plain_results(res, dest))) + "\n\n"
                                    + summary_text(res, why_no_roles(dest, res)))
  record = {"saved_at": datetime.datetime.now().isoformat(timespec="seconds"), "from": str(run)}
  (dest / rf.SAVE_RECORD).write_text(json.dumps(record, indent=2) + "\n")
  return {"schema": SCHEMA, "kind": "saved_run", "id": run.name, "dir": str(dest),
          "files": ["report.html", "results.json", "summary.txt"], **record}

def saved(root:pathlib.Path) -> dict[str, Any]:
  """The saved runs, newest first: model, chip, engine, date and the share of the limit reached."""
  rows = []
  if root.is_dir():
    for d in root.iterdir():
      if not (rf.is_run(d) and (d / rf.SAVE_RECORD).exists()):
        continue
      rec, manifest, res = read_json(d / rf.SAVE_RECORD), load_manifest(d), optional(d, "results.json")
      validation = optional(d, "report_validation.json")
      if validation.get("status") == "failed":
        res = {}  # a previously saved success cannot override the current validation failure
      timing, ceil, loss = res.get("timing") or {}, res.get("ceiling") or {}, res.get("loss") or {}
      if loss.get("session") and loss.get("runtimes"):  # the limit is the focus depth's: so is the turn set against it
        timing = {"tok_s": loss["runtimes"][0].get("tok_s")}
      pct = (100.0 * timing["tok_s"] / ceil["tok_s"]) if timing.get("tok_s") and ceil.get("tok_s") and not loss.get("pct_withheld") else None
      rows.append({"id": d.name, "dir": str(d), "model_id": manifest.get("model_id"), "target_id": manifest.get("target_id"),
                   "provider": providers.run_provider(d), "saved_at": rec.get("saved_at"), "tok_s": timing.get("tok_s"),
                   "pct_of_limit": pct, "workload": manifest.get("workload"), "measured": bool(res.get("measured")),
                   "validation_failed": validation.get("status") == "failed", "layout": rf.layout_words(d),
                   "fetched": fetch.provenance(d),
                   "roofline_pct": ((res.get("loss") or {}).get("replay") or {}).get("headline", {}).get("e_pct")})
  rows.sort(key=lambda r: r["saved_at"] or "", reverse=True)
  return {"schema": SCHEMA, "kind": "saved", "root": str(root), "runs": rows}

def clean_work(work:pathlib.Path, *, before:str, keep:list[str]) -> dict[str, Any]:
  """Remove temporary runs started before `before` (ISO time, the session start), except those in keep. Only on an
  explicit request; never a run of this session or one still in use."""
  cut = datetime.datetime.fromisoformat(before).timestamp()
  removed = []
  if work.is_dir():
    for d in sorted(work.iterdir()):
      if rf.is_run(d) and d.name not in keep and (d / "run_manifest.json").stat().st_mtime < cut:
        shutil.rmtree(d)
        removed.append(d.name)
  return {"schema": SCHEMA, "kind": "cleaned", "work": str(work), "removed": removed}


def gpu_free(target) -> dict[str, Any]:
  return {"schema": SCHEMA, "kind": "gpu_free", "target_id": target.target_id, **providers.gpu_free(target.backend)}


def _profile_arg(args) -> dict[str, Any]:
  if args.profile:
    return read_json(args.profile)
  if not args.model:
    raise Refused("ceiling needs MODEL or --profile")
  return profile_from_model(args.model, args.id).to_json()


def _target_arg(name:str):
  try:
    return get_target(name)
  except SystemExit as exc:
    raise Refused(str(exc)) from exc


def _saved_arg(args) -> pathlib.Path | None:
  return pathlib.Path(args.saved).expanduser() if getattr(args, "saved", None) else None


def _run_arg(args) -> pathlib.Path:
  """--run as a folder; with --root, an id looked up by find_run. The run's own chip profile is adopted."""
  run = rf.find_run(pathlib.Path(args.root).expanduser(), args.run, _saved_arg(args)) if args.root else pathlib.Path(args.run).expanduser()
  adopt_run_chip(run)
  return run


def mods_page(args, say) -> dict[str, Any]:
  """The mods that fit (workflow/mods.run); with --apply, the modded build. No --engine: the one engine with mods here."""
  from boltbeam.workflow import mods
  here = args.target or chips.detect().get("target_id")  # the chip: each mod's chip row says whether it applies there (mods.chip_why)
  backend = _target_arg(here).backend if here else None
  engine = args.engine or mods.only_engine(backend)
  got = mods.run(engine, src=args.src, labels=tuple(args.label) or None, only=args.mod, base=args.base, apply_them=args.apply,
                 backend=backend, rebuild=getattr(args, "rebuild", False), pin=getattr(args, "pin", None), say=say,
                 target=here, build_only=getattr(args, "allow_build_only", False), mods_src=getattr(args, "mods_src", None),
                 name=getattr(args, "name", None), jobs=getattr(args, "jobs", None), no_check=getattr(args, "no_build_check", False),
                 dry_run=getattr(args, "dry_run", False))
  return {"schema": SCHEMA, "kind": "mods", "engine": engine, **got}  # rows: run reads them at the commit it resolved


def _offload_args(p) -> None:
  p.add_argument("--offload", action="store_true", help="state the offload setup and speed limit (experts in RAM, a cache on the card) even when the model fits")
  p.add_argument("--experts", type=int, help="with --offload: re-size the experts to N per layer (a file not on disk; the result is an estimate)")
  p.add_argument("--bits-per-weight", type=float, help="with --experts: the experts' bits per weight")
  p.add_argument("--draft", help="a draft model's file (an MTP head kept apart): its weights and KV count against the fit")


def _context_args(p) -> None:
  p.add_argument("--prompt", type=int, help="with --replies: the prompt length; the context is it plus the reply measured replies call for")
  p.add_argument("--replies", help="measured replies (a JSON line per reply): the room for the reply is the length that holds 95%% of them")


def _context(args) -> int | None:
  """The context a page is stated at: --context, or the prompt plus the reply tune.reply_budget reads from --replies (the one authority)."""
  from boltbeam.workflow import tune
  if args.replies and args.context is not None:
    raise Refused("--context and --replies both say how much room the reply gets: give one or the other")
  if args.prompt and not args.replies:
    raise Refused("--prompt goes with --replies (the context is the prompt plus the reply those replies call for); without them give --context")
  return (args.prompt or tune.PROMPT) + tune.reply_budget(args.replies)["value"] if args.replies else args.context


def _offload_kw(args) -> dict[str, Any]:
  if (args.experts is None) != (args.bits_per_weight is None):
    raise Refused("--experts and --bits-per-weight go together: an estimate needs both")
  if args.experts is not None and not args.offload:
    raise Refused("--experts is an estimate for --offload")
  return {"offload": args.offload, "moe_estimate": {"experts": args.experts, "bits_per_weight": args.bits_per_weight} if args.experts is not None else None,
          "draft": args.draft}


def main(argv:list[str] | None = None, prog:str = "python -m boltbeam.workflow.screen") -> int:
  parser = argparse.ArgumentParser(prog=prog, description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = parser.add_subparsers(dest="command", required=True)
  sub.add_parser("targets")
  p = sub.add_parser("chips")
  p.add_argument("--facts-root", action="append", default=[], help="a runs folder to read this machine's measured read from")
  p = sub.add_parser("autoscan")
  p.add_argument("--remeasure", action="store_true", help="measure a profile made on this machine again")
  sub.add_parser("detect")
  sub.add_parser("words", help="the plain words: stage names, glossary, layer-1 templates (data/plain_words.json)")
  p = sub.add_parser("ceiling")
  p.add_argument("model", nargs="?")
  p.add_argument("--profile", help="a model_profile.json instead of the model file")
  p.add_argument("--target", required=True)
  p.add_argument("--id", default=None)
  p.add_argument("--context", type=int, default=512, help="prefill token dimension (decode is always 1)")
  p.add_argument("--dtype", default="fp16")
  p.add_argument("--peak-gbs", type=float, default=None)
  p.add_argument("--peak-tflops", type=float, default=None)
  p.add_argument("--facts-root", action="append", default=[],
                 help="a runs folder: the newest machine facts there for this chip set the memory speed (one GPU)")
  p.add_argument("--engine", default="llama.cpp", choices=list(providers.NAMES), type=engine_families.provider_name, help="with --offload: the engine whose flags are given")
  _offload_args(p)
  p = sub.add_parser("ceilings")
  p.add_argument("model", nargs="?")
  p.add_argument("--profile", help="a model_profile.json instead of the model file")
  p.add_argument("--id", default=None)
  p = sub.add_parser("runs")
  p.add_argument("--root", required=True)
  p.add_argument("--saved", default=None, help="the saved-runs folder (default ROOT/saved)")
  p.add_argument("--all", action="store_true", help="also list ROOT/.work and the saved runs, each marked where")
  for name in ("run", "results", "emit", "plain"):
    p = sub.add_parser(name)
    p.add_argument("--run", required=True, help="a run folder, or a run id with --root")
    p.add_argument("--root", default=None, help="look the id up in ROOT, ROOT/.work, then the saved runs")
    p.add_argument("--saved", default=None, help="the saved-runs folder (default ROOT/saved)")
  p = sub.add_parser("machine")
  p.add_argument("--run", required=True)
  p.add_argument("--remeasure", action="store_true", help="measure again instead of reusing the cached facts")
  p.add_argument("--tinygrad-root", default=None)
  p = sub.add_parser("save")
  p.add_argument("--run", required=True)
  p.add_argument("--to", required=True, help="the saved-runs folder")
  p = sub.add_parser("saved")
  p.add_argument("--root", required=True, help="the saved-runs folder")
  p = sub.add_parser("clean-work")
  p.add_argument("--work", required=True)
  p.add_argument("--before", required=True, help="ISO time: runs started before it go (the session start)")
  p.add_argument("--keep", action="append", default=[])
  p = sub.add_parser("delete")
  p.add_argument("--run", required=True)
  p.add_argument("--root", required=True)
  p = sub.add_parser("pipeline")
  p.add_argument("model")
  p.add_argument("--run", required=True)
  p.add_argument("--target", required=True)
  p.add_argument("--id", default=None)
  p.add_argument("--workload", default="decode", choices=[w.value for w in Workload])
  p.add_argument("--bands", help="repeat calibration artifact; only an exact setup match can supply bands")
  for name, (kind, _, about) in capture_settings.ASKED.items():
    p.add_argument("--" + name.replace("_", "-"), type=kind, help=about)
  p.add_argument("--engine-env", action="append", default=[], metavar="NAME=VALUE", type=pipeline.env_pair, help="an environment variable for the "
                 "engine (repeatable): set for every engine the run starts, recorded with the run (workload_profile.engine_env)")
  p.add_argument("--engine-env-any", action="store_true", help="let --engine-env set a name BoltBeam does not list for an engine, "
                 "or one that picks devices (CUDA_VISIBLE_DEVICES and the like) or starts with BOLTBEAM_; without it those are refused")
  p.add_argument("--repeats", type=int, default=None, help=f"run the same setup N times (N >= 2; {PIN_RUNS} before a band "
                 "may justify an engine pin), then their repeat band into RUN/repeat_bands.json (workflow/repeat_bands.py)")
  p.add_argument("--ctxs", default=None, help="decode contexts (default 128,512) or prompt lengths (default: the sweep "
                                              "to the model's own cap, prefill_work.sweep; a session: cap for the derived depths)")
  p.add_argument("--probe", default=None, help="boltbeam.probe_evidence.v1 JSON to ingest after analyze")
  p.add_argument("--timing", default=None, help="boltbeam.timing_trace.v1 JSON to ingest after analyze")
  p.add_argument("--measure", default="none", choices=["none", "auto"],
                 help="auto: measure with the target's BoltBeam collector when this machine can, then ingest")
  p.add_argument("--provider", default=providers.DEFAULT, choices=list(providers.NAMES), type=engine_families.provider_name,
                 help="the runtime that decodes the model in step 4")
  p.add_argument("--layout", default="one", choices=["one", "layer", "row"],
                 help="how the engine uses this machine's GPUs (more than one GPU is limited support)")
  p.add_argument("--analyze", action="store_true",
                 help="one press: measure here, the machine's facts, then per-role time with the same engine")
  p.add_argument("--tinygrad-root", default=None, help="the tinygrad fork; default $BOLTBEAM_TINYGRAD_ROOT")
  p.add_argument("--batch", default="1", help="batch sizes to time, as 1,32; batch 1 is always timed")
  p.add_argument("--role-time", default="auto", choices=["auto", "in-model", "generic"],
                 help="how roles are timed: in-model (a capture of the real token), generic (BoltBeam's kernel timer, "
                      "each kernel alone) or auto (in-model when this machine has it, else generic)")
  p.add_argument("--no-search", action="store_true",
                 help="with --analyze: skip the per-role kernel search (a quick run)")
  p.add_argument("--upgrade-engines", "--update-engines", dest="update_engines", action="store_true", help="Upgrade "
                 "engines first: `engines --update` for this engine installs a newer release beside the current build; "
                 "the run itself never installs (--update-engines is the old name)")
  p.add_argument("--modded", default=None, metavar="KEY", help="run on this modded build of the provider (screen mods --apply, "
                 "builds.json modded) with its mods' switches set (recorded as --engine-env); the Engine picker's \"with mods\" fork")
  p.add_argument("--build", default=None, help="the engine build to run (a program, its folder or a builds.json key; a modded build's key "
                 "is --modded); default: the selected build, as the build line says (the engine's variables, the current build, else PATH)")
  p.add_argument("--forced-replay", action="store_true", help="vLLM replay on a backend whose capture records a marked window (vendor_capture.windowed): scripted production capture, exact pairing and forced native repeats")
  p.add_argument("--replay-trace", default=None, help="a replay: a boltbeam.replay_trace.v1 file or a shape's name "
                                                      "(default: the default shape in data/replay_shapes.json)")
  p.add_argument("--server-argv", default=None, help="a replay: the user's llama-server command, as one string")
  p.add_argument("--replay-pairs", type=int, default=None, help="a llama.cpp replay: native/profiled server pairs, in the order NP,NP,PN,PN (default 4)")
  p = sub.add_parser("repeat-plan", help="fix n before collecting repeats (an engine pin needs n >= 4 fixed so)")
  p.add_argument("--n", type=int, default=PIN_RUNS)
  p.add_argument("--out", required=True)
  p = sub.add_parser("repeat-bands", help="derive per-row bands from n >= 2 identical repeat runs (no GPU)")
  p.add_argument("--runs", nargs="+", required=True, help="the before runs, all of one exact setup")
  p.add_argument("--plan", help="the repeat-plan file written before these runs were collected")
  p.add_argument("--out", required=True, help="repeat_bands.json; existing calibrations are retained")
  p = sub.add_parser("replay-review", help="reconcile retained forced replay captures without GPU measurement")
  p.add_argument("--run", required=True)
  p.add_argument("--inputs", required=True, help="local capture manifest; raw tokens remain local")
  sub.add_parser("replay-shapes", help="the shipped replay shapes, each with its label")
  sub.add_parser("replay-servers", help="the llama-server commands running on this machine, to replay on")
  p = sub.add_parser("replay-cross", help="two engines' replays of one trace: the same work per turn, each against its roofline")
  p.add_argument("--a", required=True)
  p.add_argument("--b", required=True)
  p = sub.add_parser("head-to-head", help="two runs head to head: their headline figures side by side, what differs, and their "
                                     "parts when both are of the same model")
  p.add_argument("--a", required=True)
  p.add_argument("--b", required=True)
  p.add_argument("--bands", help="repeat_bands.json containing calibrations for both setups")
  for name, about in (("replay-diff", "two replay runs of one trace, turn by turn"),
                      ("diff", "two runs of one model and target: replays turn by turn, prefill or decode audits row by row "
                               "(the engine-upgrade audit, docs/engine-upgrade-audit.md)")):
    p = sub.add_parser(name, help=about)
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--bands", help="repeat_bands.json containing calibrations for both setups")
  for name in ("providers", "gpu-free"):
    p = sub.add_parser(name)
    p.add_argument("--target", required=True)
    p.add_argument("--tinygrad-root", default=None)
    if name == "providers":
      p.add_argument("model", nargs="?", help="with this machine's facts, each layout shows its predicted decode limit")
      p.add_argument("--profile", help="a model_profile.json instead of the model file")
      p.add_argument("--id", default=None)
      p.add_argument("--facts-root", action="append", default=[], help="a runs folder: the newest machine facts there")
  p = sub.add_parser("recommend", help="the engine settings for this model on this machine's GPUs: context, speed and flags (derived; nothing runs)")
  p.add_argument("model", nargs="?")
  p.add_argument("--profile", help="a model_profile.json instead of the model file")
  p.add_argument("--id", default=None)
  p.add_argument("--target", required=True)
  p.add_argument("--gpus", type=int, default=None, help="use the first N GPUs (default: every GPU found)")
  p.add_argument("--engine", default="vllm", choices=list(providers.NAMES), type=engine_families.provider_name)
  p.add_argument("--seqs", type=int, default=1, help="sequences served together (1: one user)")
  p.add_argument("--context", type=int, default=None, help="the context the sequence count and the speed are stated at")
  _context_args(p)
  p.add_argument("--facts-root", action="append", default=[], help="a runs folder: the newest machine facts there")
  _offload_args(p)
  q = sub.add_parser("offload", help="the offload page for this model on this machine: the card and RAM, each setup's limits, the pinned-copy gap (derived; the first call on a GPU measures its copy rate, about a second)")
  q.add_argument("model", nargs="?")
  q.add_argument("--profile", help="a model_profile.json instead of the model file")
  q.add_argument("--id", default=None)
  q.add_argument("--target", required=True)
  q.add_argument("--engine", default="llama.cpp", choices=list(providers.NAMES), type=engine_families.provider_name)
  q.add_argument("--context", type=int, default=None, help="the context the KV and the prompt are stated at")
  q.add_argument("--draft", help="the draft model loaded beside it (its weights, KV and rows are in the fit)")
  _context_args(q)
  q.add_argument("--facts-root", action="append", default=[], help="a runs folder: the newest machine facts there")
  g = q.add_argument_group("the model's row-gathered host table in RAM (workflow/host_table.py)")
  for flag, meta, words in (("--table-source", "DIR", "the original BF16 checkpoint folder: state the table budget, each format's error and the choice"),
                            ("--table-tool", "FILE", "the port's llama-quantize (--table-bf16, --table-check, --table-error)"),
                            ("--memory-record", "SESSION_AB.json", "the server's RAM and one saved conversation, from --arm of this record (run at -lv 4)"),
                            ("--arm", "NAME", "the arm of --memory-record, or of --qualify-table"),
                            ("--load-proof", "SESSION_AB.json", "with --qualify-table: a record whose server loaded the table from a full page cache (--cache-state as-left)"),
                            ("--shipped-table", "FILE", "the table the model shipped with, when it is a file of its own")):
    g.add_argument(flag, metavar=meta, help=words)
  g.add_argument("--other-ram", type=float, metavar="GIB", help="other programs' RAM, in place of memcap's history")
  g.add_argument("--build-table", action="store_true", help="also build and check the chosen table; serves nothing")
  g.add_argument("--qualify-table", nargs=2, metavar=("RECORD", "SESSION_AB.json"), help="qualify a built table on a session-ab record against the shipped one")
  p.add_argument("--check", action="store_true", help="start the engine once with these flags (a free GPU, a minute or two), "
                 "read its KV cache figures, cache its overhead in the facts and show predicted against measured")
  p = sub.add_parser("tune", help="Tuned for this machine: the engine's knob rows, each with its value, source and reason "
                     "(workflow/tune.py); facts only unless --measure (pipeline progress lines, then the page)")
  p.add_argument("model")
  p.add_argument("--engine", required=True, help="the engine (a provider name)")
  p.add_argument("--build", help="the build the screen chose (its program or python); default: the selected build, as the build line says (--build, the engine's variables, the current build, else PATH)")
  p.add_argument("--measure", action="store_true", help="run the measured rows' sweeps on this machine's GPU")
  p.add_argument("--knob", action="append", help="with --measure: only this knob (repeatable)")
  p.add_argument("--experts-in-ram", help="all, or the first N layers' experts in host RAM (default: the offload plan's)")
  p.add_argument("--prompt", type=int, help="the prompt length the setup is stated and swept at")
  p.add_argument("--context", type=int, help="the context the setup must hold (not with --replies)")
  p.add_argument("--replies", help="measured replies (a JSON line per reply): the room for the reply is the length that holds 95%% of them")
  p.add_argument("--workload", help="chat or one-shot (refused otherwise)")
  p.add_argument("--setting", action="append", default=[], help="NAME=VALUE: an engine setting Setup holds, passed as the engine's flag unless this page tunes it")
  p.add_argument("--target", help="the chip: only a run on it gives the time budget")
  p.add_argument("--draft", help="the multi-token prediction head file (default: the one beside the model)")
  p.add_argument("--kv", help="the Recommended setup's KV cache type (screen recommend's launch.kv): the KV row starts from it")
  p.add_argument("--facts-root", action="append", default=[], help="a runs folder: the newest run there with a measured time budget is used")
  p = sub.add_parser("mtp", help="multi-token prediction per draft count on natural prompts, on the engine's row (collectors/mtp)")
  p.add_argument("model")
  p.add_argument("--target", required=True)
  p.add_argument("--out", required=True, help="the folder the measurement and the logs go to")
  p.add_argument("--engine", default="vllm", help="the engine (a provider name whose row names an MTP measurement: vllm, llama.cpp)")
  p.add_argument("--draft", help="llama.cpp: the MTP head file (default: the one beside the model, collectors/llama_mtp.heads)")
  p.add_argument("--build", help="the build to measure (any of its programs, as tune takes it; default: the selected build, as the build line says (--build, the engine's variables, the current build, else PATH))")
  p.add_argument("--ks", default=",".join(map(str, mtp.KS)), help="draft counts to measure; k=0 always runs as the baseline")
  p.add_argument("--tokens", type=int, default=mtp.TOKENS, help="tokens generated per prompt and depth")
  p.add_argument("--long-tokens", type=int, help="the long depth's real-text document tokens (data/mtp_long_corpus.json); 0: short only (default: derived, mtp_long)")
  p.add_argument("--context", type=int, help="measure the long depth at this context (tune's asked context)")
  p.add_argument("--allocation", type=int, help="llama.cpp server capacity, independent of --context/--long-tokens replay depth; actual capacity is verified through /props")
  p.add_argument("--no-grow", action="store_true", help="measure only --ks plus the k=0 baseline (default: extend the sweep while a larger k could win)")
  p.add_argument("--flags", help="the served command's other engine flags (as tune's --flags), on every measured server: measure the setup that is served")
  p.add_argument("--facts-root", action="append", default=[], help="a runs folder: the measurement is cached in the newest "
                 "machine facts there, where the recommended setup reads it")
  p = sub.add_parser("speedup-offer", help="Speed up for this model: enabled or why not, the copy's size and time, no GPU (quantization/speed_up.offer)")
  p.add_argument("model")
  p = sub.add_parser("speedup-plain", help="a Speed up job's log as layer 1: kept, not kept, refused or crashed, in plain words (report/speed_up_plain)")
  p.add_argument("log")
  p = sub.add_parser("speedup-verify", help="check a Speed up copy against its record, in plain words (derive lighter-head --verify)")
  p.add_argument("copy")
  sub.add_parser("update", help="is a newer BoltBeam released (cli/self_update.py)").add_argument("--skip", help="skip this version")
  from boltbeam.workflow import mods
  mods.arguments(sub.add_parser("mods", help=mods.HELP))
  p = sub.add_parser("engines", help="look for every engine on this machine now and save what was found")
  p.add_argument("--cached", action="store_true", help="reuse saved discovery when settings and paths still match")
  p.add_argument("--update", action="store_true", help="look at upstream releases and install newer builds beside "
                 "these (workflow/engine_update.py); the next --analyze run compares each once, then uses it")
  p.add_argument("--latest", action="store_true", help="each engine's build against upstream's newest release; installs nothing")
  p.add_argument("--engine", action="append", choices=list(engine_builds.rows()), help="with --update or --latest: only this engine")
  p.add_argument("--target", default=None, help="with --update: the chip the builds are for (default: this machine's)")
  p.add_argument("--into", default=None, help="with --update: the folder builds go in (default ~/.boltbeam/engines; kept)")
  for name in ("compare", "compare-ready", "role-time"):
    p = sub.add_parser(name)
    p.add_argument("--run", required=True)
    p.add_argument("--tinygrad-root", default=None, help="the tinygrad fork; default $BOLTBEAM_TINYGRAD_ROOT or ../tinygrad-arkey-exp")
    if name == "role-time":
      p.add_argument("--provider", default=None, choices=list(providers.NAMES), type=engine_families.provider_name,
                     help="default: the provider step 4 measured the run with")
      p.add_argument("--batch", type=int, default=1, help="capture one decode step of this many streams")
      p.add_argument("--role-time", default="auto", choices=["auto", "in-model", "generic"])
  args = parser.parse_args(argv)
  if args.command in ("repeat-bands", "repeat-plan"):
    try:
      if args.command == "repeat-plan":
        print(f"n = {rb.plan(args.n, pathlib.Path(args.out).expanduser())['n']} fixed in {args.out}")
        return 0
      fixed = read_json(pathlib.Path(args.plan).expanduser()) if args.plan else None
      got = rb.save([pathlib.Path(r).expanduser() for r in args.runs], pathlib.Path(args.out).expanduser(), fixed)
    except (ValueError, FileNotFoundError) as exc:
      parser.error(str(exc))
    print(f"measured repeat bands written to {args.out}: n = {got['n']}, false-move rate {got['false_move_rate']:.0%} per row"
          + (" (weak)" if got["weak"] else ""))
    return 0
  if args.command == "pipeline":
    try:
      pipeline.check_engine_env(args)
      pipeline.check_modded(args)
    except ValueError as exc:
      parser.error(str(exc))
    return pipeline.pipeline_repeated(args) if args.repeats else pipeline.pipeline_current(args)
  if args.command == "compare":
    return pipeline.compare(args)
  if args.command == "role-time":
    return pipeline.role_time(args)
  code = 0
  try:
    if args.command == "targets":
      out = limit.targets()
    elif args.command == "chips":
      roots = [pathlib.Path(r).expanduser() for r in args.facts_root]
      out = {"schema": SCHEMA, **chips.chip_list(facts_roots=roots)}
    elif args.command == "autoscan":
      out = {"schema": SCHEMA, **chips.autoscan(remeasure=args.remeasure)}
    elif args.command == "detect":
      out = chips.detect()
    elif args.command == "providers":
      target = _target_arg(args.target)
      model = _profile_arg(args) if args.model or args.profile else None
      out = provider_list(target, pipeline.tinygrad_root(args), profile=model,
                          facts=lay.newest_facts([pathlib.Path(r).expanduser() for r in args.facts_root], target.target_id))
    elif args.command == "recommend":
      target = _target_arg(args.target)
      roots = [pathlib.Path(r).expanduser() for r in args.facts_root]
      out = recommended(_profile_arg(args), target, engine=args.engine, gpus=args.gpus, seqs=args.seqs, context=_context(args),
                        facts=lay.newest_facts(roots, target.target_id), check_in=roots if args.check else None, **_offload_kw(args))
    elif args.command == "offload" and args.qualify_table:
      if not (args.arm and args.load_proof):
        raise Refused("--qualify-table also needs --arm and --load-proof")
      out = {"kind": "host-table", **owner_import("boltbeam.workflow.host_table").qualify(*args.qualify_table, args.arm, args.load_proof)}
    elif args.command == "offload" and args.table_source:
      if missing := [f for f in ("model", "table_tool", "memory_record", "arm") if not getattr(args, f)]:
        raise Refused(f"--table-source also needs {', '.join(missing)}")
      out = {"kind": "host-table", **owner_import("boltbeam.workflow.host_table").plan(args.model, engine=args.engine, source=args.table_source, tool=args.table_tool, record=args.memory_record, arm=args.arm,
                                                     shipped=args.shipped_table, other=args.other_ram, build=args.build_table)}
    elif args.command == "offload":
      target = _target_arg(args.target)
      roots = [pathlib.Path(r).expanduser() for r in args.facts_root]
      got = recommended(_profile_arg(args), target, engine=args.engine, context=_context(args), facts=lay.newest_facts(roots, target.target_id), offload=True,
                        probe_h2d=True, draft=args.draft)  # the offload page may measure the copy rate (an idle GPU only); recommend reads the saved one
      moe = got.get("offload") or {}
      from boltbeam.workflow import routing  # Measure routing is offered where there are experts to place and the engine captures a profile
      out = {"schema": SCHEMA, "kind": "offload", "target_id": target.target_id, "model": got.get("model"), "status": moe.get("status"), "page": moe.get("page"),
             "routing": moe.get("status") == "recommended" and bool(routing.table().get(args.engine, {}).get("captures"))}
    elif args.command == "engines" and args.update:
      target = _target_arg(args.target or chips.detect().get("target_id") or "")
      out = {"schema": SCHEMA, "kind": "engines-update", "file": str(engine_builds.state_file()),
             "engines": engine_update.update(args.engine or engine_builds.rows_for(target.backend), backend=target.backend,
                                             root=pathlib.Path(args.into) if args.into else None,
                                             say=lambda line: print(line, file=sys.stderr))}
    elif args.command == "engines" and args.latest:
      out = {"schema": SCHEMA, "kind": "engines-latest", "file": str(engine_builds.state_file()),
             "engines": engine_update.latest(args.engine or engine_builds.rows_for(_target_arg(here).backend if (here := args.target or chips.detect().get("target_id")) else None))}
    elif args.command == "mods":
      out = mods_page(args, say=lambda line: print(line, file=sys.stderr))
      code = 1 if out.get("refused") else code
    elif args.command == "update":
      out = {"schema": SCHEMA, **self_update.screen(args.skip)}
    elif args.command == "engines":
      out = engines(cached=args.cached)
    elif args.command == "tune":
      say = (lambda line: print(line, flush=True)) if args.measure else None  # the job's log: progress, then the page
      with engine_builds.for_command(engine_families.provider_name(args.engine), args.build):
        out = tuned(str(pathlib.Path(args.model).expanduser()), args.engine, args.build, measure=args.measure, knobs=args.knob,
                    experts_in_ram=args.experts_in_ram, say=say, prompt=args.prompt, context=args.context, replies=args.replies,
                    workload=args.workload, settings=args.setting, roots=[pathlib.Path(r).expanduser() for r in args.facts_root],
                    target=args.target, draft=args.draft, kv=args.kv)
    elif args.command == "gpu-free":
      out = gpu_free(_target_arg(args.target))
    elif args.command == "mtp":
      found = lay.newest_facts_file([pathlib.Path(r).expanduser() for r in args.facts_root], _target_arg(args.target).target_id)
      try:
        with engine_builds.for_command(engine_families.provider_name(args.engine), args.build):  # its line first, pinned
          model = pathlib.Path(args.model).expanduser()
          head = args.draft or (mtp.offer(args.engine, str(model), 1, facts=True) or {}).get("head")
          ks = [int(k) for k in args.ks.split(",") if k.strip()]
          out_dir = pathlib.Path(args.out).expanduser()
          extra = args.flags.split() if args.flags else None
          m = mtp.engine(args.engine)
          if args.allocation is not None and not hasattr(m, "context_size"):
            raise mtp.MtpRefused(f"{args.engine} does not implement explicit --allocation for MTP")
          if args.allocation is not None and args.long_tokens is None and args.context is None:
            raise mtp.MtpRefused("--allocation sets capacity only: give --long-tokens or --context for the replay depth")
          if hasattr(m, "context_size"):
            m.context_size(0, args.allocation, extra)  # reject conflicting flags before any fit probe starts a server
          long_tokens, why = mtp_long(model, args.long_tokens, args.context, args.tokens, args.engine, head,
                                      fit_in=out_dir, k_top=max(ks or [1]), build=args.build, extra=extra)
          admit = mtp_admit(model, head, args.engine, args.build, out_dir, mtp.prompt_set()["room"] + long_tokens + args.tokens, extra, args.allocation)
          if args.allocation is not None and admit and (no := admit(max(ks or [1]))):
            raise mtp.MtpRefused(f"--allocation {args.allocation} does not fit at the largest asked k: {no}")
          record = mtp.measure(args.engine, str(model), ks, backend=_target_arg(args.target).backend,
                             out=out_dir, tokens=args.tokens, long_tokens=long_tokens, long_why=why, grow=not args.no_grow,
                             head=head, build=args.build, extra=extra, admit=admit, **({"allocation": args.allocation} if args.allocation is not None else {}))
      except mtp.MtpRefused as exc:  # refused before or between engines: free the GPU or fix the request, then rerun
        sys.stdout.write(pretty_json({"schema": SCHEMA, "kind": "refused", "error": str(exc), "retry": "after the cause is fixed"}))
        return 2
      except RuntimeError as exc:  # an engine failed; its log is in --out
        sys.stdout.write(pretty_json({"schema": SCHEMA, "kind": "error", "error": str(exc), "logs": str(args.out)}))
        return 1
      out = {k: record.get(k) for k in ("schema", "model", "prompts", "ks", "sweep", "long_why", "allocation", "depths", "measured_at", "size_check", "extra_flags")}
      out["cached_in"] = str(found[0]) if found else "not cached: no machine facts for this chip under --facts-root"
      try:
        if found:
          found[0].write_text(json.dumps(rec.facts_with_mtp(found[1], args.engine, record["model"], record), indent=2, sort_keys=True))
      except Refused as exc:  # the measurement is in --out; the facts keep the earlier one
        out["cached_in"] = f"not cached: {exc}"
    elif args.command == "ceiling":
      target = _target_arg(args.target)
      read = None
      if args.facts_root:
        roots = [pathlib.Path(r).expanduser() for r in args.facts_root]
        read = limit.read_bandwidth(lay.newest_facts(roots, target.target_id))
      kw = _offload_kw(args)
      out = limit.ceiling(_profile_arg(args), target, context=args.context, dtype=args.dtype,
                    peak_gbs=args.peak_gbs, peak_tflops=args.peak_tflops, read=read)
      if args.offload:  # the offload limit beside the all-in-VRAM one: the band and its arithmetic (workflow/offload.py)
        got = recommended(_profile_arg(args), target, engine=args.engine, facts=lay.newest_facts([pathlib.Path(r).expanduser() for r in args.facts_root], target.target_id), **kw)
        out = {**out, "offload": got["offload"], "offload_command": got["command"]}
    elif args.command == "ceilings":
      out = limit.ceilings(_profile_arg(args))
    elif args.command == "runs":
      out = rf.runs(pathlib.Path(args.root).expanduser(), _saved_arg(args), all_places=args.all)
    elif args.command == "plain":
      run = _run_arg(args)
      out = plain.plain_results(rs.results(run), run)
    elif args.command == "speedup-offer":
      out = {"schema": SCHEMA, "kind": "speedup_offer", **speed_up.offer(args.model)}
    elif args.command == "speedup-plain":
      out = {"schema": SCHEMA, **speed_up_plain.log_result(args.log)}
    elif args.command == "speedup-verify":
      out = {"schema": SCHEMA, **speed_up_plain.verify(args.copy)}
    elif args.command == "words":
      out = {"schema": SCHEMA, "kind": "words", **plain.words()}
    elif args.command == "run":
      out = rs.show(_run_arg(args))
    elif args.command == "emit":
      run = _run_arg(args)
      out = gameplan.emit(run)  # Emit validates before writing and invalidates stale plans on failure
      output_run(run)  # the report links gameplan.md once it exists
    elif args.command == "compare-ready":
      out = compare_ready(pathlib.Path(args.run).expanduser(), pipeline.tinygrad_root(args))
    elif args.command == "machine":
      run = pathlib.Path(args.run).expanduser()
      out = pipeline.machine(run, remeasure=args.remeasure, provider=providers.run_provider(run),
                    root=pipeline.tinygrad_root(args))
    elif args.command == "save":
      out = save(pathlib.Path(args.run).expanduser(), pathlib.Path(args.to))
    elif args.command == "saved":
      out = saved(pathlib.Path(args.root).expanduser())
    elif args.command == "clean-work":
      out = clean_work(pathlib.Path(args.work).expanduser(), before=args.before, keep=args.keep)
    elif args.command == "delete":
      out = rf.delete(pathlib.Path(args.root).expanduser(), pathlib.Path(args.run).expanduser())
    elif args.command.startswith("replay-") or args.command in ("diff", "head-to-head"):
      out = replay_command(args)
    else:
      out = rs.results(_run_arg(args))
      code = 0 if out["measured"] else 3
  except (Refused, FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
    sys.stdout.write(pretty_json({"schema": SCHEMA, "kind": "error", "error": str(exc)}))
    return 1
  sys.stdout.write(pretty_json(out))
  return code


if __name__ == "__main__":
  raise SystemExit(main())
