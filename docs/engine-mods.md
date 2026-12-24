# Engine mods

## BoltBeam vs arkey_ie_mods

- **arkey_ie_mods** holds every engine artifact: patches and kernels (a kernel's source, built binaries if kept, its
  manifest entry for the install hook mod), each with the same rules: one switch (a kernel: through the hook's
  manifest), off = stock, a check mode (a kernel: the hook's check), an output label with evidence, a line budget,
  gains against the same engine's stock build. Its `tools/check.py` enforces them; its `index.json` is the export.
- **BoltBeam** holds no engine patch and no engine kernel artifact. It is the tool: it measures, searches and applies
  mods (a clone of the user's tree, built). Producing mods in the repo's format (a writer that runs the repo's check)
  and verifying a modded build come next. It keeps BoltBeam-side facts only: `boltbeam/data/engine_patches.json` says
  where the repo is, the commit it reads (the pin) and which BoltBeam features use which mod; it ships a copy of the
  repo's index at the pin.
- **arkey** is BoltBeam's own provider and search machinery: the owner's fork of tinygrad (`tinygrad-arkey`), run by
  the `arkey` provider. Upstream tinygrad is a different engine row and is not run. A run record that says
  `tinygrad` (the provider's name before 2026-11-15) reads as `arkey`. The arkey
  capture patch (`tools/patches/arkey-capture-support.patch`) and arkey's kernel routes
  (`boltbeam/data/nv_sm120_kernel_authority.json`) are BoltBeam's own, not engine mods, and stay in BoltBeam.
- **Kernels** come with `boltbeam mods`: the kernels module's kernel list, one build per chip architecture. Chips with
  builds today: sm_120 (RTX 5090) for every searched kernel; gfx1201 (R9700) none, so there the engine's own kernels run
  (the kernel hook is not ported to HIP yet: it loads nothing there and its log says nothing of it).

## Where and which commit

The repo: `$BOLTBEAM_IE_MODS`, else `~/arkey_ie_mods` (`engine_patches.json` `mods_repo`). BoltBeam ships the repo's
index.json at `mods_repo.pin` as `boltbeam/data/ie_mods_index.json`; every reader (results, the context audit, tune,
recommend, the kernel ledger) answers from it, so the answers are the same with or without the repo. The repo itself
is read only for a patch's text when mods are applied (`git show <commit>:<patch>`). Moving the pin is a BoltBeam
commit that copies the new index; tests/test_engine_patches.py fails until the copy equals the pinned index (a named
setup skip without the repo).

The pin is the floor and the offline default, not the only commit `boltbeam mods` reads (`workflow/mods.resolve`).
It fetches BoltBeam's own clone, then walks origin's default branch from its newest commit back to the pin and reads
the first commit whose index schema this BoltBeam reads (`mods.SCHEMAS`) and whose `requires.boltbeam` (arkey_ie_mods
engines.json, checked by its tools/check.py) is this version or older. Offline, a branch without the pin, or nothing
newer it can read: the pin, and it says why. A configured clone (`$BOLTBEAM_IE_MODS` or the default path) is never
fetched into: its `origin/HEAD` as last fetched is walked. `--pin COMMIT` or `$BOLTBEAM_IE_MODS_PIN` reads exactly
that commit (refused if missing or unreadable). The commit is said first (`mods: arkey_ie_mods <commit> (newest
compatible)`), kept in the plan (`mods_commit`), in the build record (`mods_commit`, `mods_resolved`) and in a run on
the build (`workload_profile.json` `modded_build`), so `--pin` with it rebuilds the same mods. The build key hashes
the chosen mods' patch and kernel sha256, so a commit that changes a patch builds anew. Only mods of a version the
index marks verified (a tested tree) are applied; the rest are listed with why (`--mod` naming one is refused).
What this trusts: by default the patches come from the tip of the repo's default branch, not a commit a BoltBeam
release reviewed; the sha256 checks catch a file that differs from its index at the same commit, not a change made in
the repo. `--pin` (the pin's full id is in `engine_patches.json`) reads only a reviewed commit. A switch that is both a mod's and a knob row's takes the mod's output label; the knob row's
evidence is kept beside it. A run through the kernel hook mod (`install_paths`) reads untested: the mods repo has
no kernel rows yet to label what a manifest installs.

## Applying mods to the build you run

`boltbeam mods [--engine llama.cpp] [--src DIR]` lists the mods that fit the build: base = its commit, or for
another commit each mod tried in series order in a scratch clone, applies or conflicts by name, never forced. It names
a mod left out because an apply dependency is not chosen, and the uncommitted or untracked changes in the checkout
that a clone does not carry. By default it takes the series for the base: its identical and quality-gated mods, the
set the benchmarks measured (never a parked one; the published one is for llama.cpp 1.0.0, a version retired
2026-11-24 and kept as history).
The list marks the quality-gated ones and names their evidence (`engine_patches.json` `benchmarks`, keyed
engine/version: arkey_ie_mods benchmarks/llama.cpp-1.0.0-0.3.26, the retired 1.0.0's: no live mod names it). `--label identical|quality-gated|untested` takes
only the series mods with those labels, `--mod ID` exactly those mods. `boltbeam mods apply` (the 0.3.26 `--apply`
still works) applies all of them or none to a clone of the checkout at its commit (yours is never changed; a rerun
resets the clone), builds it with the engine's install recipe (workflow/engine_update.install) and records it in
`~/.boltbeam/builds.json` under `modded`, once per set of mods, as "applied, not verified". tune names such a build
"Modded build, applied, not verified" beside its setup.

It is the one way a project build is made (build-identity step 2, 2026-11-25; hand cmake is not a supported path).
`--mods-src DIR` reads the mods from a local checkout at its HEAD (or `--pin`): a work-in-progress branch counts, a
checkout with uncommitted changes is refused. A tree without .git, or an engine checkout at a local commit that is not a
mods base, is refused: their changes are in no mods commit. `--name` names the build and its folder (never one it did
not begin), `--jobs` the compile's parallel jobs, `--no-build-check` leaves the GPU operator test to `doctor --check`.
Every program and library looks for libraries in its own folder (`$ORIGIN`). The record keeps `made` (mods commit and
whether it is the pin, on the remote or local only; base commit and checkout), the configure settings that change code
(CMakeCache lines, the CUDA compiler version), each kernel list with its files' sha256 and entry ids, and the run
identity (every file the loader resolves, hashed). `boltbeam builds list|add|use|remove|import` moves the registry:
`add` records a build made outside the project (a stock reference, a package manager's) as external and refuses one
carrying engine mods; `use` moves current; `remove` drops a record, never files; `import` takes a build BoltBeam made
from another registry file when its files are still the bytes it hashed.

A run on a modded build sets the switches of its mods (`workflow/mods.run_env`) except the `engine_patches.json`
`plan_only` rows: they are built but left off, and tune's spend fit or the mod's own tune row names the switch where
it pays. Since 2026-11-24 `mtp-share-head` (quality-gated) is one of them (owner rule: a switch that can change text
is off by default for others). Who is affected: a qwen4exp model with an MTP draft on a modded build. The draft now
loads its own output head (+357 MB of VRAM for a hot-220-style draft; tune charges it) and its drafts, so its text,
match stock at more settings (onoff-ncmoe-20261124: 5/57 turns equal with it on at -c 86016 -ncmoe 2). Opt back in by
setting `LLAMA_MTP_SHARE_HEAD=1` on the server line; tune's spend fit names it (`draft_shared_head`) only where the
same plan with it off does not fit, as on the 256k line, which does not load without it (r7). Where the plan with it
off fits but no measured setup ran it off, the measured (on) setups stay ranked and the fit says the off cost is
unmeasured. tune's memory fit reads the opt-in from the environment it runs in (`LLAMA_MTP_SHARE_HEAD=1 boltbeam tune
...`); `pipeline --modded` says the switch is off and the `--engine-env` that sets it. Every other run "as the build
runs" (the hot-draft derivation, routing capture, the screen's tune run) now runs with it off unless it is set in
that environment: a hot draft derived so is measured with the draft's own head, not the target's the 256k plan runs
with, and a screen run at 256k with it off will not load.

`boltbeam doctor --exact SERVER_LINE` checks the line's own switches and kernel list against the same build: ON is the
line as given, the build's run env only for a switch the line does not set (a differing value is said); OFF drops
only the identical switches. Each (switch, value) is classed by the mods index `resolve` reads (`$BOLTBEAM_IE_MODS`
and `$BOLTBEAM_IE_MODS_PIN` choose it); a quality-gated switch, every switch its row's `depends_on.run` needs and the
switch its tune spend row runs with (`with`: kv-stream with graph-cap) stay in both arms, as do the draft and every
other argument. A `LLAMA_`/`GGML_` name the build's base source already has is the engine's own, kept in both arms; any
other name with no row there is "not checked", named. Equal replies with a different per-turn draft schedule
(drafted, accepted) is "schedule differs", never a pass. The result names what was held in both arms, why, and what
was varied, with its value.

Every mods build is configured with its base commit (`engine_patches.json` `apply` `commit_cmake`; llama.cpp:
`-DLLAMA_BUILD_COMMIT=<base> -DGGML_BUILD_COMMIT=<base> -DGIT_EXE=OFF`), a checkout's too: its ggml commit is the
full 40-character base and ggml's `-dirty` marker no longer appears (the applied mods would have made it dirty). Once
built, the commit it says (`commit_header`: build/ggml/src/ggml-version.h) must be the base, or it is refused and not
recorded. A source tree without .git (git archive, tarball, a copy) is accepted: it cannot say its commit, so it is
taken as the base of `--base VERSION|COMMIT`, else of the engine's only live mods version, else of its one live released
version (a llama.cpp tree carries no evidence of its commit: its build number comes from git); none or several (since
1.0.0 retired, no llama.cpp version names a release) is refused with the live versions listed, never guessed, and a
retired version (index `retired.versions`) is never taken: `--base` naming one is refused with its date and why. Copied
(top-level build directories left out) instead of cloned, and never checked: its header agrees by construction, so
its commit line and every kernel line say "base taken, unchecked: the build was told it is <base>", its status is
"applied, not verified; base unchecked (no .git)" and its key is marked `-copy`, so it never replaces a checkout's
build. Without the flags such a tree builds ggml commit "unknown" and the ext-kernels hook refuses every manifest,
running stock kernels with only a WARN line (boltbeam-runs/decode-topk-fused-20261115 Round 2). With the hook among
the applied mods, each kernel row's manifest at the pin is checked against the built commit by the hook's own rule
(`install_paths` `commit_match`: the build's commit cut at `-`, then a common prefix of 7 or more characters with a
manifest entry): "will not load", "unknown: <reason>" for a manifest that cannot be read (the build is still
recorded), or "not confirmed" with the log lines that confirm it (`ext_load: loaded <id>` per entry, WARN;
llama-server drops ggml INFO lines) and the manifest path, said when that working-tree file is not the pinned one
checked. No load check runs here: it needs the GPU and a model. vLLM lists nothing yet: its mods use patch_p1 (into a copy of
a venv), and no applier for that is wired (`engine_patches.json` `apply` has llama.cpp only).

## Next: verifying a modded build

Not built yet; it lands with the writer that produces mods. A check that a mod is safe to turn on must reach the
mod's own code path, so: each mod's check mode run on a workload that exercises it (server mods through the server,
long-context mods at their depth), a check-count pattern in the index so a run with zero comparisons reads "not
exercised", not "passed"; explicit off values for switches that are on by default or take a value (a manifest, a
token count); run dependencies set; and stock against switches-off on the same workload. Until then a modded build is
never presented as checked.
