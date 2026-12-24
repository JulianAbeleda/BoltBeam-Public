# Maintaining BoltBeam

This page is for people who work on BoltBeam itself. A reader who wants to use it starts at the
[README](../README.md).

## Install for development

```bash
python -m pip install -e '.[dev]'
python3 tools/install_hooks.py     # the commit-message checker and the pre-commit sz.py check
boltbeam selfcheck
```

The trunk (`main`) carries Go tests and their minimal fixtures in `tui/testdata/`. Python tests live on `dev`:

```bash
git checkout dev && pytest
```

`boltbeam selfcheck` also ships on `main`. The `dev` suite runs it too
(`tests/test_selfcheck.py`).

## Branches

`master` ⊂ `dev` ⊂ `exp`. They are split by content category, not by maturity.

- `main` holds the runnable product and the records. No Python tests. No module without a live caller.
- `dev` adds the verification apparatus: the test suite and the campaign gates.
- `exp` holds active experimentation.

`tools/sync_branches.sh` first runs `go vet ./...` and `go test -count=1 ./...` in the trunk’s `tui/`
with `BOLTBEAM_PYTHON=python3.12` set by the caller; that interpreter also runs `sz.py` and the Python suite,
so it needs the dev extras. A failed Go gate stops before either outward merge. A branch another worktree
holds is merged in that worktree; any other branch is checked out in the calling one.
It then carries the trunk outward. `dev` is hard-gated on the Python suite, so a trunk commit that
breaks the product cannot reach `exp`. `exp` is report-only, because it admits broken intermediate states by
design. Do not pipe `sync_branches.sh` into `head`: closing its stdout kills it before it merges.

[branch-flow.md](branch-flow.md) has the full layout. It also covers the one case that needs a person:
when the trunk prunes something the outer branches keep.

## The public mirror

[BoltBeam-Public](https://github.com/JulianAbeleda/BoltBeam-Public) is a snapshot of `main`. It differs from
`main` in one file: README.md, where the mirror adds a note on the line after the
`<!-- mirror-note: ... -->` marker. Keep that marker in the README.

The published articles link into the mirror by path. Never move or rename a file an article links to.
[README.md](README.md) in this folder lists those files.

## Releasing to Homebrew

[release-runbook.md](release-runbook.md) is the runbook: bump the version on `main`, publish the mirror from a
worktree of `origin/dev`, run `tools/release_brew.sh VERSION`, and check the install as a user would.

## Scripts

| script | what it does |
|---|---|
| `sz.py` | the size budget and the duplicate-authority check (the `pre-commit` hook) |
| `tools/install_hooks.py` | installs the hooks: the commit-message checker and `pre-commit` |
| `tools/check_commit_msg.py` | enforces `[subsystem]` prefixes and `NFC` marking |
| `tools/release_brew.sh` | tags the mirror and points the Homebrew formula at the tag |
| `tools/sync_branches.sh` | carries the trunk outward to `dev` and `exp` |
| `tools/classify_bench.py` | classifies `bench/` artifacts as verdict or measurement |
| `tools/export_route_manifest_snapshot.py` | the only exporter for the tinygrad EXP snapshot |
| `tools/trace_from_chat_log.py` | converts a chat log into a counts-only replay trace; nothing in `boltbeam/` imports it |

That is the whole of `tools/` on the trunk: repo infrastructure, one exporter and one converter.

### Campaign gates live on `dev`

The same-run measurement gates are campaign tooling: `promote_routes.py`, `prepare_same_run.py`,
`measure_same_run.py`, `compare_same_run.py`, `prepare_quant_comparison.py`,
`validate_fused_route_promotion.py`, `account_prefill_roles.py` and their shared `same_run.py`.
[branch-flow.md](branch-flow.md) keeps that category off the trunk. They and their runbooks are on `dev`,
with their tests:

```bash
git checkout dev
python tools/promote_routes.py --model <model-id> \
  --evidence evidence.json --roles roles/ --run-id clean-1 --out report.json
```

They take the model, target, quant set and context ladder as arguments. A second model is a different
invocation, not a second copy of the script. Their verdicts are records: the raw measurements are in `bench/`, the write-up
(`task_workflow/output/model-agnostic-same-run-tools-20260731.md`) is on `dev`.

### Vendor conformance fixtures

`tests/test_vendor_conformance.py` checks the generic readers once, against one recorded bundle per vendor under
`tests/fixtures/vendors/`. `tools/record_vendor_fixture.py` writes those bundles from real runs. Both are test
apparatus and are not on the trunk. [vendor-fixtures.md](vendor-fixtures.md) is the runbook. It gives the commands to
record a vendor on its own machine and to update the golden outputs after an intended change.

## The command list

`boltbeam --help` shows a core group first. The table is `CORE` in `boltbeam/cli/__init__.py`. Every other
command is listed after it under "Advanced and campaign commands". A command leaves the core group by
editing that table. It never stops working because of it: records and scripts call commands by name.

## Packaging

Only the `boltbeam` package ships (`[tool.setuptools.packages.find]` in `pyproject.toml`). The data files the
code reads next to its own modules (`boltbeam/data/`, `boltbeam/policy/assets/`) are package data, so a
plain `pip install .` carries them. `schemas/` is a repo folder. `selfcheck` checks required keys against it
when it is present, and checks the schema id alone when it is not.

## Route-manifest authority

`boltbeam/policy/assets/route_manifest.v1.json` and its SHA-256 sidecar are the only canonical
route-selection policy. `boltbeam.policy.route_manifest` validates the asset before exposing it. Refresh the
tinygrad EXP snapshot with the exporter. Do not copy the file:

```bash
python tools/export_route_manifest_snapshot.py \
  /path/to/tinygrad-arkey-exp/extra/llm_research/generated/boltbeam_route_manifest.v1.json
```

Missing, stale-schema, noncanonical or hash-mismatched input fails closed.

## Handing a model to an agent

```bash
boltbeam analyze /path/to/model.gguf --target amd_gfx1100 \
  --id qwen3-14b --out-dir outputs/qwen3-14b-analysis
```

The bundle is audit-first. It emits the profile, search and policy files, then states which provider commands
to run next. If a generated candidate fails because a topology knob is missing, the expected outcome is
`search-space-incomplete`. Expose the knob. Do not hand-write a one-off route.

## Size

`sz.py` at the repo root holds the size budget and the duplicate-authority check. The `pre-commit` hook runs
it, and `tools/sync_branches.sh` runs it after each merge (hard on `dev`, report-only on `exp`).

```bash
python3 sz.py              # the table, the total and the cap, then the authority check
SZ_FILES=1 python3 sz.py   # every file
```

The budget counts Python, Go and C/C++ lines that hold code in `boltbeam/` and `tui/`. Native collector helpers
use the same comment stripping as Go and count against the same cap. Blank lines, comments and docstrings do not
count. Tests do not count. `tools/` is reported but not budgeted. The cap is written in the header of
`sz.py`, with the reason for the number.

A commit over the cap is refused. Raising the cap is a decision, not a fix. The CX-RC selected-manifest head-boundary connection has an explicit coordinator decision
to raise 98,626 to 98,686 (+60 measured: collectors+3/workflow+57), preserving unknown bytes/joins,
backend separation and strict publication ABI proof; the full actual table is in its commit/docs.
 The CX-RC existing-native855 extent connection has an explicit coordinator decision
to raise 98,432 to 98,595 (+163 measured: adapters+31/search+132) for generic checked extent
arithmetic/bounds, lossless v3 lists, selected-server compiled/source capability and captured relations.
No authority moved or unbudgeted code shift; full actual table and evidence scope are in its commit.
 The CX-RC resolved-view capture change has an explicit coordinator decision
to raise 98,363 to 98,432 (+69 measured), all in the existing search owner; the full
table and validation evidence are in its commit, with no authority relocation. The code has to earn the lines,
and the commit that raises the cap shows the table in its message.

Line count is not the main metric. Duplicated knowledge is. `sz.py` keeps a short list of authorities, each
with the one module that owns it: the ggml type table, the block layouts, the role vocabulary, the measured
chip peaks, the dispatch-floor and noisy constants, the correctness tolerance, the vendor rows, and the kernel
classification (`data/kernel_registry.json`, read by `collectors/kernel_kind.py`). A second definition of one
of them anywhere else in `boltbeam/` or `tools/` fails the check, with its file and line. Only definitions
count: assignments, dict, tuple, list and set literals, and numeric tolerance arguments. A mention in a
comment or a doc does not.

The duplicates that existed when the check landed are listed in `ALLOWED` in `sz.py`, each with its review
finding. Review landing 6 removes them. Do not add to that list to get a commit through: import the owner
instead. A new authority is one entry in `AUTHORITIES` and one detector.

## Design principles

Measured, not asserted. Every claim in an artifact cites the evidence that produced it. A gate that cannot
verify its input fails closed. It does not guess.

Provider-neutral. Backend differences live inside adapters. Shared policy lives above them. A capability a
backend lacks is stated, never faked.

The house rules are in [coding-principles.md](coding-principles.md) and
[commit-discipline.md](commit-discipline.md).

## Further reading

- [branch-flow.md](branch-flow.md): branch layout and sync procedure
- [vendor-fixtures.md](vendor-fixtures.md): recording a vendor's conformance bundle
- [task_workflow/](task_workflow/): how delegated work is specified and recorded
- [exp-metal-mr0-mr13-runbook.md](exp-metal-mr0-mr13-runbook.md): the Apple Metal MR0 to MR13 workflow

### Development apparatus

The apparatus boundary record (`apparatus-boundary-20261011.md`, on `dev`) lists the experiment, search,
analysis, runtime and policy helpers retained on dev with their tests. The packed-quant oracle
and descriptor-policy reproduction module commands also live on dev. Main retains the product
CLI, screen and their subprocess drivers; importing a helper only from a test does not admit it to main.

### Historical exactness diagnostics, Dec 11 2026

The coordinator approved 104,260 to 104,360 (+100 measured) for the E0 diagnostic mode of
`region-round-verify`. Use `--check-log LOG --request REQUEST --check-history HISTORY --out FRESH_JSON`
on a frozen single-slot recording with one startup task. HISTORY is a JSON array of
`{"kind":"native","path":"old.log","dependency":"why it mattered"}` or
`{"kind":"control","path":"ladder.json"}` rows. Paths are relative to HISTORY. Each
report includes its command and snapshot hashes. The adapter owns the log formats.
Use cumulative `elapsed_us=N` on native CHECK records when available. Earlier logs yield null for
per-entry costs. Sparse reports bound first failure between the last clean count plus one
and the first failing count minus its cumulative differences plus one. A proposed cap doubles
the largest upper bound as an exploratory safety margin for each entry and depth band.
This cannot prove that unobserved inputs are safe. No checks are skipped. The mode
does not accept rounds, change tests or move authorities. The commit includes the full size table.

The S5 integration on Dec 11 raises the measured budget from 104,360 to 104,470
by coordinator decision. It restores detailed port fallback attribution and
CUPTI configuration counts to the unified registry branch. One admission
check protects guarded trace comparisons and round reports. The full table is
in the commit. No authority moved outside the budget.

Dec 11, 2026. S3 restores the compiled schedule reader and structural
comparison on the shared registry branch. The coordinator accepted 301
measured lines (104470 to 104771). Extract and the first ladder check use
one reader so unsupported facts and duplicate symbols receive consistent
treatment. The commit includes the full table.

Dec 11, 2026. The compiled comparison and first ladder check share a single
decision on missing and differing facts. After sharing the PDL reader, the
coordinator accepted two measured lines (104771 to 104773) for this gate.
The full table is in the commit.

Dec 11, 2026. The coordinator accepted 22 measured lines (104773 to
104795) to separate executed loads from compiled sites and carry the
observations into extract. Stall, PDL and memory analysis now share
source validation. The commit includes the size table.

### E0 count intervals and host slices

Supply `--check-period P` only when the engine is known to report ordinals 1,
1+P, 1+2P, and so on. For an intact prefix, `summary.depth_work` bounds
the checks per observed entry and per depth band. It also estimates what
the same observed work would cost in checks if a historical K were applied
separately in each band. Session timing and this diagnostic share depth
cuts. Startup includes engine initialization and has its own bucket. A
history fill before a selected subspan and the final repeated warmup are
unarmed. An open turn is classified by full input tokens when it begins.
A report anchors exactly one check. Missing checks between two reports can
be anywhere in the intervening armed bands, with zero to P−1 more checks
after the last report. The joint bounds account for those shared intervals.
Do not add the individual band maxima or minima.

Use `--require-check-profile` together with the period to require every
ordinal and a matching shutdown summary. `summary.host_profile` contains
per-entry totals in ms, ms per check, transfer bytes and disjoint host
slices in ns. Dispatch time is CPU time spent submitting work. Read GPU
activity separately. No count estimate or timing summary supplies an
acceptance verdict.

Dec 12, 2026. The coordinator accepted 105 measured lines (104795 to
104900) for this E0 diagnostic, including shared depth cuts, joint count
bounds and closed host profiles. The commit includes the full size table.

Dec 12, 2026. Coordinator approved 58 measured lines (104900 to 104958)
for an isolated CHECK window with server-bound GPU activity and log linkage.
The commit includes the size table.

Dec 12, 2026. Coordinator measured and approved 7 lines, 104958 to 104965,
for cross-build payload comparison. Engine verification stays separate.

Dec 12 2026 E0. The coordinator approved 104965 to 105112 (+147 measured) for offline
native staging refresh. Inputs include the existing typed extract, window-scoped Nsight
launches and digest-bound captured weight bytes. The change grants no execution capability,
acceptance or cross-build proof. The commit has the size table.

Dec 12 2026 E1. The coordinator approved 105112 to 105177 (+65 measured).
Use `region-round-verify --checker-pair session_ab.json` on a two-arm CHECK run
with the host first and device second. The reader requires identical work, full
final counts and worst errors, and rejects fallback, flips and incomplete logs.
This diagnostic grants no install or cross-build proof. The size table is in the commit.

Dec 12 2026 E2. The coordinator approved 105177 to 105262 (+85 measured).
An armed all-hand round may request exact_capture.coverage with an explicit k,
rule entry_depth_band and depths keyed by turn label. The driver rejects
unqualified builds before replay. It checks actual server depths against the
turns, keeps startup separate and requires full physical checks. The size
table is in the commit. No E2 build is admitted by this change.

Dec 12 2026 checker qualification. The coordinator approved 105262 to 105316
(+54 measured). The checker-pair diagnostic accepts a third, capped arm to
compare actual matches against uncapped counts. A partial diagnostic window
does not qualify as full-depth coverage. Use region-round-verify --checker-control
with the refused session and output:ID, state:ID or arithmetic:ID to audit the
first differing check. Failure to load a kernel cannot satisfy the control.
