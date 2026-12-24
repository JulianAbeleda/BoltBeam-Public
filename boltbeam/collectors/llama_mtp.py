"""llama.cpp's multi-token prediction (MTP) on llama-server, measured as collectors/mtp.py measures any engine (one
record shape, one sweep). The draft head is a GGUF of its own beside the model (a sidecar, heads()), passed as
-md HEAD --spec-type draft-mtp --spec-draft-n-max K; k=0 is the same server without it. Each k is one server start
through runtime/llama_server_decode_drive.py --mtp-prompts on its own free port, in its own process group: the driver
stops the group on any exit it can catch (its own deadline too), and collectors/mtp.sweep stops the group the driver
recorded (SERVER_GROUP) when the driver itself was killed. Decode speed is the server's own predicted_per_second,
(predicted_n - 1) / predicted_ms: no prefill. The acceptance is the server's spec-decode counters (--metrics) per request.

Folded in from the hand runs of 2026-11-10/12 (boltbeam-runs/headtohead-20261110 arm4.sh/drive4.py,
decode-parity-20261112 llama_arm.sh/drive.py): the flags (-ngl 99, -np 1, -md, --spec-type draft-mtp,
--spec-draft-n-max), temperature 0 and the prompt cache off per request, the timings fields, and the quiet-CPU gate
(runtime/mtp_shared.quiet, now both engines'). Not folded: their fixed port and kill by
pid (the driver's free port and process group replace them), their warm passes and repetitions (one warm request and one
timed request per prompt and depth, as on vLLM), and chat requests (token ids here, the chat template applied by the
server's /apply-template, so every k reads the same ids)."""
from __future__ import annotations

import json, os, pathlib, shutil, sys
from typing import Any

from boltbeam.collectors import capture_settings as cs, engine_common as ec, llama_server_decode as lsd, mtp
from boltbeam.core.refused import owner_rows

PROVIDER = "llama.cpp"
GPU_SHARE = 1.0  # llama.cpp takes no share of the card: the long context is sized on all of it, less RESERVE
RESERVE = 1 << 30  # llama.cpp's own -fit target, 1024 MiB free (common_params_fit, -fitt), as workflow/recommend.ENGINES states it
DRIVER_GRACE_S = 300  # how long past its own deadline the driver may take to stop its server before it is killed
TIMEOUT_PER_PROMPT_S = 450  # one server start, per prompt at both depths: a stated guard on a hung server, not a measured length (2 h for 16 prompts until 2026-11-12)
CONTEXT_HEADROOM = lsd.HEADROOM
FIT_DEADLINE_S = TIMEOUT_PER_PROMPT_S  # the fit probe: a server start that stops before the weights load, no prompt timed; one prompt's guard covers it
END_KEYS = ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id")  # the GGUF's end tokens


def deadline_s(prompts:dict[str, Any]) -> int:
  """One server start's guard: TIMEOUT_PER_PROMPT_S for each prompt and long document it times."""
  return TIMEOUT_PER_PROMPT_S * (len(prompts["ids"]) + len(mtp.long_corpus()["ids"]))


def end_ids(model:str | pathlib.Path) -> list[int]:
  """The model's end tokens as its GGUF names them (END_KEYS), for collectors/mtp.guard's early-end check."""
  from boltbeam.profile import gguf
  kv = gguf.read_gguf_layout(pathlib.Path(model).expanduser())[0]
  return sorted({int(kv[k]) for k in END_KEYS if kv.get(k) is not None})


def _blocks(names:list[str]) -> set[int]:
  return {int(n.split(".")[1]) for n in names if n.startswith("blk.")}


def heads(model:str | pathlib.Path) -> list[pathlib.Path]:
  """The MTP head sidecars beside a GGUF model: the GGUFs in its folder of its architecture that declare draft layers
  (<arch>.nextn_predict_layers) and hold no block but those (the last of <arch>.block_count). An mmproj, a shard or
  another model is no head."""
  from boltbeam.profile import gguf
  path = pathlib.Path(model).expanduser()
  if path.suffix != ".gguf" or not path.is_file():
    return []
  arch = gguf.read_gguf_layout(path)[0].get("general.architecture")
  out = []
  for f in sorted(path.parent.glob("*.gguf")):
    if f.resolve() == path.resolve():
      continue
    try:
      kv, ts, _ = gguf.read_gguf_layout(f)
    except (ValueError, EOFError, OSError):
      continue
    draft, blocks = int(kv.get(f"{arch}.nextn_predict_layers") or 0), _blocks([t[0] for t in ts])
    if kv.get("general.architecture") == arch and draft and blocks and min(blocks) >= int(kv.get(f"{arch}.block_count") or 0) - draft:
      out.append(f)
  return out


def offer(model:str, draft_bytes:int, *, facts:bool) -> dict[str, Any] | None:
  """What Measure MTP runs for this checkpoint: the one MTP head beside it, else None; several are named, not guessed."""
  from boltbeam.report.plain import words
  found, w = heads(model), words()["mtp_pick"]
  if not found:
    return None
  blocked = w["offer_heads"].format(heads=", ".join(f.name for f in found)) if len(found) > 1 else None if facts else w["offer_facts"]
  return {"ks": list(mtp.KS), "blocked": blocked, "head": str(found[0]) if len(found) == 1 else None}


def resolve(model:str, head:str | None, build:str | None) -> tuple[pathlib.Path, str]:
  """The draft head (the one named, else the one heads() finds) and the build's llama-server (llama_server_decode.server,
  the one resolver tune uses: build is any program of it, none: as tune finds one), or MtpRefused saying which is missing."""
  if head and not pathlib.Path(head).expanduser().is_file():
    raise mtp.MtpRefused(f"the draft head {head} is not a file")
  found = [pathlib.Path(head).expanduser()] if head else heads(model)
  if len(found) != 1:
    said = ", ".join(f.name for f in found) + " are all MTP heads" if found else "no MTP head is"
    raise mtp.MtpRefused(f"{said} beside {pathlib.Path(model).name}: name the one to measure (--draft HEAD)")
  if (server := lsd.server(build)) is None:
    raise mtp.MtpRefused(f"llama-server was not found ({lsd.WHERE}): pass --build or set ${lsd.ENV}")
  if build and not (pathlib.Path(server).expanduser().is_file() or shutil.which(server)):
    raise mtp.MtpRefused(f"no llama-server at {server}: pass --build as any program of the build")
  return found[0], server


def spec_flags(head:pathlib.Path, k:int) -> list[str]:
  return ["-md", str(head.absolute()), "--spec-type", "draft-mtp", "--spec-draft-n-max", str(k)] if k else []


def served_environment(env:dict[str, str]) -> dict[str, str]:
  if env.get("LD_PRELOAD"):
    raise mtp.MtpRefused("LD_PRELOAD library identity is unsupported by this validation handoff")
  return {k: v for k, v in env.items() if (k.startswith(("GGML_", "LLAMA_")) and not k.endswith(("API_KEY", "TOKEN", "PASSWORD", "SECRET"))) or k in
          ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "LD_LIBRARY_PATH")}


def validation_delta(baseline:list[str], candidate:list[str], delta:list[str]) -> bool:
  """A config candidate changes only the adapter-owned draft count, including aliases and effective settings."""
  old = served_settings(baseline[1:], strict=True)
  new = served_settings(candidate[1:], strict=True)
  changes = served_settings(delta, strict=True)
  return baseline[0] == candidate[0] and set(changes) == {"count", "unrecognized_argv"} and not changes["unrecognized_argv"] and new == {**old, "count": changes["count"]}


def served_settings(flags:list[str], *, strict:bool = False) -> dict[str, Any]:
  """Canonical actual flags, not tune's bundled knobs. Unknown repeatable flags retain their order/values."""
  from boltbeam.collectors.replay import FLAGS
  from boltbeam.adapters.llama_server_control import OWN_FLAGS
  row = owner_rows(mtp.TABLE)["engines"][PROVIDER]
  groups = {**FLAGS, **row["vram_map"]["identity"], **row["mtp_validation"]["identity"], **{f: [f] for f in OWN_FLAGS}}
  names = {f: k for k, fs in groups.items() for f in fs}
  out, unknown, i = {}, [], 0
  while i < len(flags):
    flag, eq, value = flags[i].partition("=")
    flag = flag.replace("_", "-")
    if flag not in names:
      unknown.append(flags[i])  # lossless ordered stream: unknown arity, negative/message values and repeatable flags
      i += 1
      continue
    if not eq and i + 1 < len(flags):
      i += 1
      value = flags[i]
    elif not eq:
      raise mtp.MtpRefused(f"{flag} needs a value")
    key = names.get(flag, flag)
    if key in ("model", "draft") and isinstance(value, str):
      value = str(pathlib.Path(value).expanduser().resolve())
    if strict and key in row["mtp_validation"]["identity"] | row["vram_map"]["identity"] and key in out and (out[key] != value or key == "type"):
      raise mtp.MtpRefused(f"contradictory {key} flags: {out[key]!r} and {value!r}")
    out[key] = value  # the existing engine's last-value semantics (replay.flag_value)
    i += 1
  return {**out, "unrecognized_argv": unknown}


def cache_setup(record:dict[str, Any]) -> dict[str, Any] | None:
  """Common actual served setup across draft counts. Missing legacy flags are unknown, not verified empty flags."""
  engines = record.get("engines") or []
  recorded = record.get("served_setup") or {}
  if "env" not in recorded or not recorded.get("files") or not engines or any("flags" not in e for e in engines):
    return None
  setups, drafts = [], []
  for e in engines:
    s = served_settings(e["flags"])
    drafts += [s["draft"]] if s.get("draft") else []
    setups.append({k: v for k, v in s.items() if k not in ("count", "type", "draft")})
  if any(s != setups[0] for s in setups) or len(set(drafts)) != 1:
    raise mtp.MtpRefused("MTP engines do not share one served setup/draft head")
  return {"flags": setups[0], "env": recorded["env"], "files": recorded["files"], "draft": drafts[0], "builds": sorted({e.get(PROVIDER) for e in engines if e.get(PROVIDER)})}


def validation_setup(record:dict[str, Any], argv:list[str], baseline:int, candidate:int, depth:str) -> dict[str, Any]:
  """A schedule delta on the existing engine, independent of dense/MoE architecture; never a kernel declaration."""
  from boltbeam.collectors.replay import _version, build_metadata
  settings = served_settings(argv[1:], strict=True)
  measured = {e["k"]: e for e in record.get("engines") or [] if "k" in e}
  if baseline == candidate or baseline < 1 or candidate < 1 or any(k not in measured for k in (baseline, candidate)):
    raise mtp.MtpRefused("baseline and candidate must be different measured MTP draft counts")
  if depth not in record.get("depths", {}) or any(str(k) not in record["depths"][depth] for k in (baseline, candidate)):
    raise mtp.MtpRefused(f"both draft counts need measured {depth} rows")
  wanted = served_settings(measured[baseline]["flags"], strict=True)
  allocation = record.get("allocation")
  if not allocation or allocation.get("slots") != 1:
    raise mtp.MtpRefused("the discovery needs verified single-slot allocation facts")
  if (settings.get("model") != record["model"] or settings.get("draft") != wanted.get("draft") or
      settings.get("count") != str(baseline) or settings.get("type") != "draft-mtp" or
      settings.get("context") != str(allocation["total"]) or settings.get("slots") != "1"):
    raise mtp.MtpRefused("served model/draft/baseline k/type/capacity/slots do not match the discovery")
  common = lambda s: {k: v for k, v in s.items() if k not in ("model", "context", "slots", "--host", "--port")}  # noqa: E731
  if common(settings) != common(wanted):
    raise mtp.MtpRefused("served flags differ from the screened baseline's actual flags")
  for k in (baseline, candidate):
    actual = served_settings(measured[k]["flags"], strict=True)
    if actual.get("count") != str(k) or {n: v for n, v in actual.items() if n != "count"} != {n: v for n, v in wanted.items() if n != "count"} or measured[k].get("allocation") != allocation:
      raise mtp.MtpRefused("screened draft counts do not share the stated setup/allocation")
  version = _version(pathlib.Path(argv[0]))
  got = build_metadata(PROVIDER, version)
  if not got.get("build") or not str(measured[baseline].get(PROVIDER) or "").endswith(got["build"]):
    raise mtp.MtpRefused("server build version does not match the discovery")
  from boltbeam.profile import gguf
  kv, tensors, _ = gguf.read_gguf_layout(pathlib.Path(settings["model"]))
  arch = kv["general.architecture"]
  return {"baseline": baseline, "candidate": candidate, "depth": depth, "allocation": allocation,
          "screen_context": record["depths"][depth][str(candidate)]["context"], "settings": settings,
          "facts": {"architecture": arch, "experts": kv.get(f"{arch}.expert_count"), "experts_used": kv.get(f"{arch}.expert_used_count"),
                    "storage_types": sorted({gguf.GGML_TYPE_NAMES[t[2]] for t in tensors})},
          "delta": ["--spec-draft-n-max", str(candidate)], "files": [settings["model"], settings["draft"], argv[0]],
          "capabilities": owner_rows(mtp.TABLE)["engines"][PROVIDER]["mtp_validation"]["capabilities"]}


def validation_runtime(url:str, requested:int) -> dict[str, Any]:
  from boltbeam.collectors.replay import _get_json
  props = _get_json(url + "/props")
  cells, slots = (props.get("default_generation_settings") or {}).get("n_ctx"), props.get("total_slots")
  if not isinstance(cells, int) or not isinstance(slots, int) or min(cells, slots) < 1:
    raise ValueError("runtime validation: actual per-slot allocation unavailable")
  return {"allocation": {"requested": requested, "total": cells * slots, "per_slot": cells, "slots": slots, "source": "llama-server /props"}}


def fit_context(model:str, head:str | None, *, k:int, need:int, out:pathlib.Path, build:str | None = None,
                extra:list[str] | None = None) -> tuple[int | None, str]:
  """The largest server context llama.cpp's own fit (common_fit_params, with the draft head and its context at draft
  count k, to its free-memory target) holds on this GPU's free memory now, and how it says so: a server started with the fit on
  (no -c, no -ngl) and stopped as soon as it has logged the fit, before the weights load. None: the model's own context
  fits. need and the context returned are the measurement's, the server's less the driver's HEADROOM; the fit never goes
  below need (-fitc): MtpRefused when even that fits only with layers off the GPU."""
  from boltbeam.report.plain import words
  context_size(0, None, extra)
  hd, server = resolve(model, head, build)
  w = words()["llama_server"]
  argv = [sys.executable, str(lsd.DRIVER), "--server", server, "--model", str(pathlib.Path(model).absolute()), "--port", "0", "--ctx-size", "0",
          "--flags", json.dumps([*(extra or []), *spec_flags(hd, k)]), "--fit-probe", str(need + lsd.HEADROOM), "--log", str(out / f"llama-server-fit-k{k}.log"),
          "--deadline-s", str(FIT_DEADLINE_S), "--pgid-file", str(out / mtp.SERVER_GROUP.format(k="fit"))]
  out.mkdir(parents=True, exist_ok=True)
  try:
    got = next(x["fit"] for x in ec.run_driver(argv, log=out / f"mtp-fit-k{k}.log", timeout_s=FIT_DEADLINE_S + DRIVER_GRACE_S) if "fit" in x)
  finally:
    mtp.stop_group(out / mtp.SERVER_GROUP.format(k="fit"))
  if not got["fits"]:
    raise mtp.MtpRefused(w["fit_refused"].format(k=k, why=got["why"]))
  return None if got["context"] is None else got["context"] - lsd.HEADROOM, w["fit_bound"].format(k=k, why=got["why"])


def context_size(need:int, allocation:int | None = None, extra:list[str] | None = None) -> int:
  """Server capacity, independent of replay depth; the driver owns -c and verifies the actual /props allocation."""
  if any(f.split("=", 1)[0] in ("-c", "--ctx-size") for f in extra or []):
    raise mtp.MtpRefused("MTP owns -c/--ctx-size: use --allocation for server capacity, separate from --context/--long-tokens replay depth")
  minimum = need + CONTEXT_HEADROOM
  if allocation is not None and allocation < minimum:
    raise mtp.MtpRefused(f"--allocation {allocation} cannot hold the replay, output and headroom ({minimum} cells)")
  return minimum if allocation is None else allocation


def measure(model:str, ks:list[int], *, backend:str, out:pathlib.Path, tokens:int = mtp.TOKENS, long_tokens:int = 2048,
            long_why:str = "asked (--long-tokens)", grow:bool = False, head:str | None = None, build:str | None = None,
            admit=None, extra:list[str] | None = None, allocation:int | None = None) -> dict[str, Any]:
  """collectors/mtp.sweep on llama-server (admit: what the sweep asks before a grown k, screen.mtp_admit). head: the draft head (default: the one heads() finds); build: any program of
  the build (resolve: the one resolver tune uses); extra: the served command's other flags (tune's --flags, e.g. the split
  mode), on every server before the draft flags, so the measured k is the one that runs; kept on the record."""
  prompts = mtp.prompt_set()
  capacity = context_size(prompts["room"] + long_tokens + tokens, allocation, extra)
  hd, server = resolve(model, head, build)
  deadline, ends = deadline_s(prompts), json.dumps(end_ids(model))

  def run_k(k:int) -> list[dict[str, Any]]:
    flags = [*cs.all_layers(None), "--metrics", *(extra or []), *spec_flags(hd, k)]
    argv = [sys.executable, str(lsd.DRIVER), "--server", server, "--model", str(pathlib.Path(model).absolute()), "--port", "0",
            "--ctx-size", str(capacity), "--flags", json.dumps(flags),
            "--mtp-prompts", prompts["path"], "--k", str(k), "--tokens", str(tokens), "--long-tokens", str(long_tokens),
            "--long-corpus", str(mtp.LONG), "--log", str(out / f"llama-server-k{k}.log"),
            "--end-ids", ends, "--deadline-s", str(deadline), "--pgid-file", str(out / mtp.SERVER_GROUP.format(k=k))]
    return ec.run_driver(argv, log=out / f"mtp-k{k}.log", timeout_s=deadline + DRIVER_GRACE_S)  # the driver's own deadline first: it stops its server
  record = mtp.sweep(run_k, ks, model=model, backend=backend, out=out, tokens=tokens, long_tokens=long_tokens, long_why=long_why, grow=grow,
                   decode_speed="(predicted_n - 1) / predicted_ms, llama-server's own timings: no prefill", admit=admit,
                   served_setup={"env": served_environment(dict(os.environ))})
  return record | {"extra_flags": list(extra or [])}
