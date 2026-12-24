# Using BoltBeam from the command line

BoltBeam reads a model file, works out how fast it could ever run on a chip, runs it in an engine, and shows where
the time actually goes. The [README](../README.md) has the five-minute first run. This page is the command line
underneath it: the audit pipeline first, then the model-only commands, then the older campaign commands.

Everything below was run on a MacBook Air (M3) against an 8B Q4_K GGUF unless it says otherwise. Commands that need a
GPU or the arkey fork (tinygrad-arkey) are marked.

## The audit pipeline

One command runs a whole audit: read the model, read the machine, the ceilings, measure in the engine, time each
role, write the report.

```
python -m boltbeam.workflow.screen pipeline MODEL --run runs/a --target TARGET --provider ENGINE \
  --workload decode|prefill|session|replay --analyze --no-search [--bands bands.json]
python -m boltbeam.workflow.screen results --run runs/a          # the same facts the screen shows, as JSON
python -m boltbeam.workflow.screen plain --run runs/a            # the same results in plain words: layer 1 and 2, as JSON
python -m boltbeam.workflow.screen repeat-bands --runs runs/a runs/b runs/c runs/d --out bands.json
python -m boltbeam.workflow.screen diff --before runs/a --after runs/b          # the engine-upgrade audit
python -m boltbeam.workflow.screen replay-cross --a runs/a --b runs/b           # two engines, one replay trace
python -m boltbeam.workflow.screen autoscan                       # measure this GPU once when it has no chip profile
python -m boltbeam.workflow.screen recommend MODEL --target TARGET --engine ENGINE [--check]   # context, speed and flags per GPU layout
boltbeam offload MODEL --target TARGET [--engine ENGINE]       # the offload page: what goes to the card and to RAM (the same as screen offload)
boltbeam tune MODEL --engine llama.cpp|vllm [--build BIN] [--experts-in-ram all|N] [--prompt N] [--context N] [--replies REPLIES.jsonl] [--workload chat|one-shot] [--time-budget BUDGET.json] [--measure]
boltbeam tune MODEL --measured RECORD [--context N|max] [--gpu-free-mib N]   # rank the ways to spend GPU memory from measured runs
boltbeam session-ab --out DIR --server-argv CMD --session S.json --arm A=SPEC --arm B=SPEC [--repeats N] [--turns A-B] [--hook CMD] [--trace-windows P:A-B,...]   # paired session benchmark; one traced arm with --trace-windows (the audit's capture)
boltbeam session-live --out DIR --tasks T.json --task ID|--split dev|heldout --server-argv CMD --arm A=SPEC [--arm B=SPEC] [--repeats N] [--seed ID]   # live coding-agent task recorded, then replayed per arm (docs/live-session.md); --seed: start at a depth; --depths: speed by depth; --summary: per task/class + ship gate
boltbeam session-gate --reference ARM [--floor ARM]   # output-agreement check per arm, run as session-ab's --hook
boltbeam session-compare NAME=RECORD[@ARM] NAME=RECORD[@ARM] ... [--out C.json]   # replies and draft schedules turn by turn against the first run, across arms, runs and machines; count-only totals (docs/session-ab.md)
boltbeam lossy-gate run|ask|grade|judge|forced|divergence ...   # the lossy gate: N problems per arm (original, copy, noise pair) graded, merged across boxes, judged with the noise-pair margin; teacher-forced divergence rows (docs/lossy-gate.md)
boltbeam load-probe --out DIR --server-argv CMD [--session S.json --turns N] [--timeout S]   # does it load: ready by /health, failure by exit status; free GPU memory; a probe row tune --measured reads
boltbeam vram-map --out DIR --server-argv CMD --session S.json [--turns A-B] [--history recorded|own] | --probe DIR | --compare A B [--top N]   # GPU memory map at depth: free per turn + lowest, the engine's buffers itemized, the unexplained remainder by phase (docs/vram-map.md)
boltbeam time-budget capture.sqlite --engine ENGINE [--driver LINE.json | --wall-ms MS] [--out budget.json]
boltbeam context-audit RECORD.json --engine ENGINE [--out audit.json]
boltbeam kernel-ledger CAP@DEPTH ... --model M.json --engine ENGINE --target T --k K [--session RECORD --window W ...] [--manifest M] [--routing R]
boltbeam session-map CAP@WINDOW ... --session RECORD --model M.json --engine ENGINE --target T --k K [--untraced RECORD[@ARM]] [--reference REF.json] [--previous MAP.json | --first] [--floors F.json] [--draft-selection N] [--server-log LOG] [--kernels] [--since PREV_MAP.json] [--generator-answers ANSWERS.json]   # per kernel key (symbol<template>|b<block>|g<grid>, origin, compute families; unseen kernels as their own rows; --kernels every row; --since new/gone/changed keys against a previous map, gated only on the same windows; --generator-answers: can_express is the kernel generator's answer, expressible or kind: what, BoltBeam's tables beside it, a disagree line where they differ, "not asked" without it) and per kernel class: now, floor, reference, critical path, gap s, can the search express it; step axes: verify widths, kernel-list coverage, passes, graph churn, slots; the audit: slopes, shape flags, stock proof, realization-ranked queue (docs/session-map.md)
boltbeam step-identity NAME=LOG|RECORD[@ARM] ... [--turns] [--out I.json]   # decode tok/s = tok/step / ms/step per run (and turn), acceptance, drafted/step; each run against the first split exactly into its tok/step and ms/step parts
boltbeam step-predict --base MAP.json --step-ms MS --tokens-per-step N --step-source SRC [--rebuild-ms MS --not-reused S] --change CHANGE.json [--out P.json]   # a candidate configuration's ms a step and tok/s, term by term (M/D/E/U); unknown when any term is (docs/session-map.md "Step axes")
boltbeam routing MODEL --engine llama.cpp|strata|vllm [--tokens N | --from RECORD] [--compare OTHER.json]
```

- `tune` gives this machine's values for an engine's settings (chunk sizes, memory shares, offload, the local patch
  knobs), each with where it came from, and the command to run. It reads facts only (the model file, the GPU, RAM, the
  build); `--measure` also runs the measured rows' prefill sweeps, starting the engine once per point, and `--knob`
  limits that to one setting. llama.cpp `-lm dio` is set only when the mapped model files alone pass the host
  memory a server started here may be charged (the least room of the limited cgroups above tune's own, and MemAvailable)
  and the build's `--help` lists `dio` for `-lm` (its exactness is not shown); otherwise nothing is said
  about the load mode. KV per token counts the slots that grow with the context (windowed layers out, a looped block once a visit);
  the prefill work estimate does not count windows, loop visits or `--swa-full`. For vLLM, a model whose weights and KV cannot fit is refused in words. The command's
  context (`-c`) is `--context`, else the prompt plus the reply budget: with `--replies FILE` (a JSON line per
  measured reply, `tokens` and `finish`, where `length` means cut off) the length that holds 95% of the replies,
  refused when more than 5% were cut (measure again at a larger budget); with neither, 2,048 tokens, said to be
  unmeasured. `--context` and `--replies` together are refused. A context that cannot fit one request on the GPU is
  refused in words (llama.cpp: at least the model's card share plus the KV, unless `--flags` sets `-c`, `-ctk` or
  `-ctv`; vLLM: the weights plus the KV). With experts in RAM, the patched build's prefetch slot count is worked out
  from the copy rate, the compute time and the GPU memory left after load
  (`--time-budget` gives a measured compute time); `--measure` reads that memory from a running server and backs off
  if a slot fails to allocate. llama.cpp's `-bs` (sampling on the GPU) is shown off, with the GPU memory its sampler
  chains would take (from the model's vocabulary, the server's slots and the draft count) and why it is not set here. `--workload one-shot` turns on one checkpoint per prompt (faster prompts; a follow-up
  that changes an earlier turn re-reads the whole prompt). A measured number is quoted only on the GPU and model it
  was measured on.
- `time-budget` splits one request's wall time from an nsys capture's sqlite export: GPU kernels by family, copies
  no kernel hides, GPU idle by its cause, and host time outside the GPU work. Give the client's wall time with
  `--wall-ms`, or the prefill driver's JSON line with `--driver`. The screen shows the same split as "Where the time
  went" on Results and Compare.
- `context-audit` reads one session's records and reports it by context depth (tok/s, ms per step, tokens per step,
  acceptance, prompt ms per turn), host time per step with its growth per 1k of context, the memory margin and
  ledger, and each setting's output label. Its checks must reconcile; it exits 1 when one fails
  ([context-audit.md](context-audit.md)).
- `routing` records which experts an MoE model's router picks per layer on real text (the in-tree corpus), and saves
  it to `~/.boltbeam/routing/`, where the prompt limit, the offload plan and `tune` then read it instead of assuming
  uniform routing. `--from` reads a record the engine already wrote. A profile is in-sample: it describes the text it
  was measured on, and a hottest-first cache's hit rate is an upper estimate for llama.cpp's LRU cache.

`--provider` is `llama.cpp` (default), `arkey`, `vllm`, `ollama` or `tensorrt-llm` (`tinygrad`, arkey's former name, is still read). Engines come in families, a root
and its forks ([data/engine_families.json](../boltbeam/data/engine_families.json)): `ollama` is llama.cpp's Ollama fork,
`arkey` runs the tinygrad family's own fork (tinygrad-arkey); Strata (its own engine built on llama.cpp's ggml library and MMQ kernels, listed in the llama.cpp family) is not run yet. A run
records its `engine_family` and `fork` in measure_status.json. `--role-time` picks
`in-model` (a capture of the real token), `generic` (the engine's kernels timed alone) or `auto`. `python -m
boltbeam.workflow.screen --help` lists every subcommand; the screen (`boltbeam tui`) reads the same ones.

Engines are found, not configured. `doctor` and the screen look in the usual places (PATH, Homebrew, `~/env`,
`~/storage/*`, the fork next to the checkout, venvs under `~/env` and `~/storage`) and remember what they found in
`~/.boltbeam/engines.json`. Set an env var (`BOLTBEAM_LLAMA_BENCH`, `BOLTBEAM_TINYGRAD_ROOT`, `BOLTBEAM_VLLM_PYTHON`,
`BOLTBEAM_OLLAMA`, `BOLTBEAM_TRTLLM_PYTHON`, `BOLTBEAM_GGML_CUDA_SRC`) only when the scan misses; an env var always
wins.

## Getting it running

Python 3.10 or newer. No dependencies.

A stock macOS ships 3.9 as `python3`. On an interpreter below the floor BoltBeam stops on import
and says which one it is and where it found it, so if you see that message, name a newer one:

```
python3.12 -m boltbeam.cli --help
```

```
git clone https://github.com/JulianAbeleda/BoltBeam-Public.git
cd BoltBeam-Public
python3 -m boltbeam.cli --help
```

`pip install -e .` also installs a `boltbeam` command, which is the same thing.

Two commands say where this machine stands and open the screen:

```
boltbeam doctor      # what this machine has (Python, GPU, engines, capture tool, Go) and the one fix per gap; exit 0
boltbeam host        # RAM, RAM reads, PCIe link and copies to the GPU; measures what is not saved (no numpy needed)
boltbeam tui         # the screen; builds boltbeam-tui into ~/.cache/boltbeam first when needed
boltbeam update      # is a newer BoltBeam released, and how this install upgrades; --yes runs it (the screen asks at start;
                     # BOLTBEAM_NO_UPDATE_CHECK=1 turns that off)
boltbeam builds list # the engine builds registered here, each one's origin (mods apply from a mods commit / external /
                     # legacy) and whether its files are there; add PATH (external), use NAME, remove NAME, import FILE NAME
boltbeam mods        # the arkey_ie_mods mods that fit the engine build here (llama.cpp); `mods apply` builds them into a
                     # clone of its checkout, recorded as not verified (engine-mods.md); --json for the record. Default:
                     # the benchmarked series (identical + quality-gated, marked with its evidence); --label/--mod narrow;
                     # reads the newest compatible arkey_ie_mods commit (the pin offline); --pin COMMIT reads exactly one
```

`doctor` looks for the engines in the usual folders and remembers them (`~/.boltbeam/engines.json`); set an env var
only when it misses. On Linux with an NVIDIA GPU, [linux.md](linux.md) is the page to follow.

Most commands take a GGUF model and a `--target`, and write JSON to stdout or to `--out`.

## The chips it knows

```
python3 -m boltbeam.cli route-manifest --dump-default routes.json
python3 -c "import json;print([t['target_id'] for t in json.load(open('boltbeam/data/targets.json'))['targets']])"
```

| Target | What it is | Where its numbers come from |
|---|---|---|
| `amd_gfx1100` | Radeon RX 7900 XTX | vendor sheet, plus modelled memory tiers |
| `nvidia_sm89` | Ada, descriptor only | no speeds recorded |
| `nvidia_sm120` | RTX 5090 | measured: 1,693.3 GB/s, 237.1 TFLOP/s on the matrix unit |
| `apple_metal` | any Metal GPU, family row | no speeds; pass your own |
| `apple_m3_10c` | MacBook Air M3, 10-core GPU | measured: 89.9 GB/s, 3.152 TFLOP/s |
| `apple_m4_10c` | Mac mini M4, 10-core GPU | vendor sheet: 120 GB/s |

A GPU with no built-in row gets a generated profile from the autoscan, saved in the local registry; the Apple M5's
`apple_m5_10c_16g` (131.3 GB/s, measured 2026-10-13) is one, see
[metal-m5-macbook-air-20261108.md](metal-m5-macbook-air-20261108.md).

A row records where each number came from, under `capabilities.fact_status` and
`fact_sources`: `measurement`, `hardware_scan`, `derived`, `vendor_spec`, `estimate`, or
`unknown`, each with the method and the date. Nothing is guessed. A chip with no number for
something simply has none, and the commands that need it say so instead of inventing one.

Speeds are measured, not read off the box. The RTX 5090's bus arithmetic gives 1,792 GB/s
and a streaming read reaches 1,693.3, so 1,693.3 is the ceiling the roofline uses and 1,792
is recorded beside it as the theoretical figure. A peak is only a fact with its clock: the
same matrix kernel reads 237.1 TFLOP/s with the clock pinned and 214.5 at the speed the card
picks on its own, and the row says so.

Two compute numbers are not the same number. `peak_tflops` is the vector-ALU rate, and
`matrix_tflops` is what the matrix unit actually did. The roofline prefers your own
`--peak-tflops`, then the measured matrix rate, then the ALU rate.

A row also states which machine it is, in `capabilities.match`. That is what `autoscan` reads
to recognise the GPU in front of it, so teaching BoltBeam a new chip is an edit to
`targets.json` and no code at all.

## 1. What is in this model

```
python3 -m boltbeam.cli inspect ~/models/Qwen3-8B.gguf --out profile.json
```

Layer count, hidden size, the roles (attention, FFN, vocabulary), and the quantisation each
weight table uses. This is the input to everything else.

## 2. How fast could it ever go

```
python3 -m boltbeam.cli roofline-theoretical ~/models/Qwen3-8B.gguf \
  --target apple_m3_10c --out ceiling.json
```

Per role and for the whole model: bytes moved, the floor in milliseconds, arithmetic
intensity, and whether the role is held back by memory or by sums. On the M3 above: 7.624 GB
moved, a 2,458 ms floor at the default 512-token prefill, ridge point 35.1 sums per byte.
The default is prefill; `--context N` changes the length it assumes.

If your chip's row has no speeds, pass them:

```
--peak-gbs 1693.3 --peak-tflops 237.1
```

The write-ups on research.arkey.ai quote 1,700 GB/s and 255.4 TFLOP/s for the RTX 5090, from
an earlier session. Re-measured on 2026-09-23 the same card gave 1,693.3 and 237.1, and the
registry carries the new figures with their method and date. The bandwidth agrees to 0.4%.
The matrix figure moved because the clock did.

**Tokens per second** needs a memory hierarchy on the target row, which today only
`amd_gfx1100` has:

```
python3 -m boltbeam.cli roofline-theoretical MODEL --target amd_gfx1100 --throughput
```

That adds `decode` and `prefill` blocks with `tok_s` and `step_ms` (205.3 tokens per second
for Qwen3-8B on that card, modelled). For a chip without tiers you get a clear error, not a
number. To give a chip tiers, measure them:

```
python3 -m boltbeam.cli mem-sweep-request --target nvidia_sm120 --out sweep.json
# run the sweep on the hardware, then:
python3 -m boltbeam.cli ingest-mem-sweep samples.json --snapshot SNAPSHOT_ID
```

## 3. What to try, and in what order

```
python3 -m boltbeam.cli emit-search MODEL --target apple_m3_10c --out search_space.json
python3 -m boltbeam.cli vocab MODEL --out vocab.json
python3 -m boltbeam.cli boundary-plan audit.json --out boundary.json   # takes an audit, not a model
```

Or all of it at once, which is the usual way in:

```
python3 -m boltbeam.cli analyze MODEL --target apple_m3_10c --out-dir out/
```

That writes `model_profile.json`, `search_space.json`, `route_policy.seed.json`,
`next_measurement_plan.json`, `fixture_manifest.json`, `analysis_manifest.json`, and
`tinygrad_commands.md`, which is the list of commands to run on the compiler side. Those commands
begin `cd $TINYGRAD_ROOT`. Set `BOLTBEAM_TINYGRAD_ROOT` (the older `TINYGRAD_ROOT` is still read), or pass
`--tinygrad-root`, and they are ready to paste.
You do not need a checkout to produce them.

## 4. A run folder, when you are doing this properly

```
python3 -m boltbeam.cli load MODEL --run run/ --target apple_m3_10c --workload decode
python3 -m boltbeam.cli autoscan --run run/          # what is on this machine
python3 -m boltbeam.cli output --run run/            # the run manifest so far
```

`load` writes `model_profile.json`, `weight_inventory.json`, `workload_profile.json` and a
`run_manifest.json` that every later stage appends to.

## 5. Bringing measurements back

Runs measured on another machine (a rented pod, a Linux box) come home over SSH:

```
boltbeam fetch DEST [-p PORT]                    # list DEST's runs: id, model, chip, GPU, date, size, already here or not
boltbeam fetch DEST [-p PORT] RUN_ID ... | --all # copy them into the local saved runs, every file checked by sha256
    [--root REMOTE_RUNS_ROOT] [--with-traces] [--into LOCAL_RUNS_ROOT] [--json]
```

DEST is `user@host` or an ssh `Host` alias. The remote needs only `python3` and `rsync` or `tar`, not BoltBeam.
Fetched runs go to `<runs>/saved/<id>` (`<runs>` is `--into`, else `BOLTBEAM_RUNS`) with a `fetched.json` saying
where they came from; raw traces stay behind unless `--with-traces`; a run already here is skipped and a different
run under the same id is refused. [pods.md](pods.md#bring-results-home) has the pod side.

BoltBeam does not time anything itself. You measure with the vendor's profiler or the
arkey fork, then hand it the result.

```
python3 -m boltbeam.cli import-ncu ncu.csv --run run/                      # Nsight Compute
python3 -m boltbeam.cli import-hw-trace kernels.csv --provider llama --run run/
python3 -m boltbeam.cli compare-hw-trace --baseline before.json --candidate after.json
python3 -m boltbeam.cli profiler-report trace.json --top 20
python3 -m boltbeam.cli roofline trace.json --peak 1700                   # per kernel -> whole model
```

`roofline` takes a per-kernel trace and attributes the whole token: which kernels are near
their floor, which are not, and how much time is neither.

Reading a prompt has its own three, because prefill is a comparison against a baseline rather than a
ceiling on its own:

```
python3 -m boltbeam.cli prefill-roofline --baseline before.json --candidate after.json --context 512
python3 -m boltbeam.cli prefill-roofline-ladder --baseline before.json --candidate after.json
python3 -m boltbeam.cli prefill-role-trace --role ffn_gate_up --quant Q4_K --shape 12288x4096
```

## 6. The verdict, and the ledger

```
python3 -m boltbeam.cli evaluate --profile model_profile.json --search search_space.json \
  --evidence evidence.json
python3 -m boltbeam.cli ledger add decision.json --ledger ledger.jsonl   # one verdict, with its reason
python3 -m boltbeam.cli ledger report ledger.jsonl                       # deterministic markdown
python3 -m boltbeam.cli check-policy --ledger ledger.jsonl
```

`evaluate` judges a candidate against the model's floors and returns one of eight verdicts.
The ledger keeps every verdict with its reason, wins and losses alike, so nobody pays for the
same refuted idea twice.

## 7. The search space, cut before the GPU runs

BubbleBeam proposes the legal dimensions from the chip's declared facts and FutureSight rejects what cannot fit or
fill the chip and orders the rest (`search/futuresight_adapter.py`). The per-role kernel search that spent GPU time on what
survived (the screen's Compare) was retired on 2026-11-21 with the tinygrad fork's search provider; the search is the
region search through the kernel generator's contract (docs/generator-boundary.md). The standalone
campaign commands that once exposed each stage (`propose-semantic-dimensions`, `export-semantic-population`,
`assess-semantic-population`, `semantic-campaign`, `search-full-kernel`, the `mr7-*`, `mr8-*`, `mr9-*`, `mr12-*` and
`mr13-*` commands) are gone; their records stay in [semantic-campaign.md](semantic-campaign.md) and the MR documents.

## On a screen, or as JSON for an agent

`boltbeam tui` opens the screen: `tui/` holds `boltbeam-tui`, a Go program over the same commands: the model's roles, the speed limit for a
chip, the run stages with live status, and the results with measured speed against the limit. `boltbeam-tui
--json <command>` prints the same facts as one JSON object for an agent. Both read through one seam,
`python3 -m boltbeam.workflow.screen`, which is the only Python this adds. See [`tui/README.md`](../tui/README.md).

## What needs what

| You have | You can run |
|---|---|
| this repo and a model file | `inspect`, `roofline-theoretical`, `emit-search`, `vocab`, `analyze`, `load`, `autoscan`, `boundary-plan` |
| a profiler trace from any vendor | `import-ncu`, `import-hw-trace`, `compare-hw-trace`, `profiler-report`, `roofline`, `evaluate`, `ledger` |
| the arkey fork and a GPU | `role-time`, `collect-hw-trace --sampler metal-system-trace` |

`python3 -m boltbeam.cli --help` lists every command; each one takes `--help` too.

## What actually needs tinygrad

Almost nothing. Every command loads and takes `--help` with no tinygrad anywhere on the machine, and
BoltBeam never imports it on any path the command line reaches. Only one thing wants a real checkout:

- `role-time` and `collect-hw-trace` (metal-system-trace), which run the model, so they need the thing that runs
  models. The other arkey samplers (rocprofv3, tinygrad-profile-events, tinygrad-native-pmc) ran the fork's bench
  harnesses and were retired on 2026-11-21; they refuse in words.

`analyze` writes commands that mention the checkout but does not read it. Without one it writes
`$TINYGRAD_ROOT` and reports the three helper scripts as absent, which is true and says so.

That is the division of labour. BoltBeam does the arithmetic and keeps the books, and it can do all of
that on its own. A compiler runs the kernels and hands back measurements, and tinygrad is one such
compiler. Any producer that emits the normalised artifacts in `schemas/` works in its place.

## Reading the output

Every command writes JSON with a `schema` field, and the schemas are in `schemas/`. A run folder holds:

| file | what it holds |
|---|---|
| `run_manifest.json` | the stages, the engine build against its pin, the toolchain |
| `model_profile.json` | tensor census, roles, shapes, quant types |
| `timing_trace.json` | the untraced whole-step times |
| `<engine>_timing_trace.json`, `prefill_trace.json` | the captured kernels, paired with roles |
| `machine_facts.json` | this GPU's measured read bandwidth |
| `repeat_bands.json` | the repeat bands the run was given (`--bands`) |
| `search_space.json`, `route_policy.json`, `measurement_plan.json` | the search space, the route policy, what to measure next |
| `report.html`, `summary.md` | the report: the answer on top, the detail below it; summary.md is its plain-text copy |
 A number
carries its status where one exists: `hardware` when a chip reported it, `measurement` when
someone measured it, `modeled` when it was derived. When you see `modeled`, it is arithmetic,
not an observation.
