# How BoltBeam works

BoltBeam measures where inference time goes, against the fastest the chip could do it, then helps close the gap.
One run is one folder. Every stage reads the folder and writes back into it, and the report is rendered from the
folder alone, so a run made on a rented GPU can be read anywhere.

## End to end

```
 model file + machine
        |
 1  AUDIT        boltbeam run / the screen
        |        profile/      read the model: tensors, roles, quant, architecture (from tensor facts, never names)
        |        workflow/     scan the machine: GPUs, engines, toolchains
        |        collectors/   run the engine, capture every kernel, pair each kernel with the weight role it serves
        |        roofline/     each role's floor = its bytes over measured bandwidth, or its ops over measured peak
        |        report/       ms now, ms at the limit, ms lost, per role and kernel
        v
 2  MEASURE      session-ab     recorded sessions, paired arms, fresh server per run, intervals, reply identity
    REAL WORK    session-live   a coding agent driving a real task in a real repo (exp)
        |        session-map    where each ms of a session turn goes, per phase
        v
 3  SEARCH       region search (exp, owner tooling): windows of engine graph nodes that lose time
        |        region-record > region-space > region-cost   ranked candidates, savings registered before timing
        |        generator     a private kernel generator writes the kernel, through one JSON-lines contract
        |        region-check  the kernel on the CPU against BoltBeam's own computation, bit for bit, mutants must fail
        |        region-match  the engine's gate: does it take the kernel at every spot
        |        region-time   device timing against the engine's stock launches
        v
 4  GATE         whole-model A/B with session-ab: same work, identical replies or a quality gate, faster beyond noise
        |        a kernel that got faster while the model got slower is recorded as exactly that
        v
 5  SHIP         as a mod in arkey_ie_mods: a patch or a kernel list, one switch, off = stock, labelled output
        v
 6  USE          boltbeam mods apply   applies the verified series to a clone of your engine, builds, checks it
                 boltbeam tune         derives flags for your GPU, model and context
                 then audit again
```

## Three repos

| repo | holds | visibility |
|---|---|---|
| BoltBeam | the tool: audit, measurement, search driver, gates, `mods apply`, `tune` | public mirror of `main`, MIT |
| [arkey_ie_mods](https://github.com/JulianAbeleda/arkey_ie_mods) | every engine artifact: patches, kernel lists, their rules and benchmarks | public, MIT |
| the kernel generator | writes candidate kernels behind BoltBeam's generator contract | private |

BoltBeam holds no engine patch. It ships a copy of the mods index at a pinned commit (`data/ie_mods_index.json`) and
reads newer commits when it can ([engine-mods.md](engine-mods.md)). It reaches the generator only through
`search/generator_repo.py` and the row in `data/region.json` ([generator-boundary.md](generator-boundary.md)).

## Packages

| package | does |
|---|---|
| `profile/` | model readers (GGUF, safetensors, AWQ, GPTQ, ONNX, MLX), the role taxonomy, the architecture classifier |
| `target/` | chip capability rows (`data/targets.json`), the machine's GPU scan |
| `collectors/` | one adapter per engine and capture tool, the kernel-to-role pairing, kernel kinds (`data/kernel_registry.json`) |
| `workflow/` | the stages in order (`pipeline.py`), session-ab, tie-out, mods, the run folder |
| `roofline/` | the limits: memory (weights, KV, recurrent state), compute paths, MoE, prefill |
| `search/` | the region search and the generator contract |
| `report/` | HTML report and Markdown summary |
| `runtime/` | drivers BoltBeam runs on a GPU (vLLM, TensorRT-LLM, Ollama), device bridges, bounded builds |
| `core/`, `data/` | shared types, canonical JSON, the policy table and every other authority file |
| `cli/` | command wiring only |

## Rules the code keeps

- **No number without a command.** Every figure comes from a BoltBeam, generator or mods command and is kept in a run
  folder.
- **Choices are data.** A tolerance, search limit or ceiling is a row of `data/policy.json` with its reason. A missing
  row is an error, never a default in code.
- **Fail loudly.** Unknown format, model or engine is refused in words. Nothing guesses.
- **One import direction.** `workflow` imports `collectors`, never the reverse. `profile/`, `target/`, `artifacts/`,
  `roofline/` and `core/` import neither (`policy/guards.py` enforces it).
- **Branches.** Work on `exp`, qualify on `dev`, ship on `main` ([branch-flow.md](branch-flow.md)). Commands marked
  exp above are not on `main`.
