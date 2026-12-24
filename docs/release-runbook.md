# Release runbook: a new BoltBeam version on Homebrew

Users install with `brew install JulianAbeleda/tap/boltbeam` and upgrade with `brew update && brew upgrade boltbeam`.
The formula is `Formula/boltbeam.rb` in [homebrew-tap](https://github.com/JulianAbeleda/homebrew-tap). It downloads
a tagged tarball of [BoltBeam-Public](https://github.com/JulianAbeleda/BoltBeam-Public), builds the screen once, and
installs a `boltbeam` that opens it. A release is four steps, in this order, after step 0 (main's tree built and checked). 0.2.0 (2026-10-13) was released this way.

## Before you start

- `gh auth status` is logged in with `repo` scope. The push goes to the mirror and the tap.
- Commits are authored with the GitHub noreply address. A personal address is refused at push time.
- `main`, `dev` and `exp` match `origin`, and the working tree is clean.
- `tools/publish_mirror.sh` is on `dev` only (tooling stays off the trunk, [branch-flow.md](branch-flow.md)), so it
  is not in a `main` checkout or in the mirror. `tools/release_brew.sh` is on `main`.

## 0. Build and check main's tree

main is built by hand from exp (every file main has takes exp's version whole or is dropped, main keeps its own few,
new exp files are admitted one by one). `tools/main_filter.py` (dev only, stdlib, facts in `tools/main_filter.json`)
writes that tree from git objects and checks it; it does not touch the checkout:

```bash
python tools/main_filter.py run --ref exp --main main --out "$TMPDIR/mainfilter/tree"
```

The build refuses while a new exp file under a product root (`product_roots`) matches no `admit`, `owner_only` or
`dev_only` entry, and lists them in `tree-undecided.txt` beside the tree: classify each in the json (with its why),
then run again. The checks, each with every hit as file:line: **static** (import closure over `boltbeam/` at any
depth, `forbidden_imports` anywhere, `owner_module(...)` strings that name no owner-only module, data literals naming
exp data files absent from the tree), **imports** (every module imports; `boltbeam --help` and each `<cmd> --help`),
**leak** (publish_mirror.sh's own `leak_patterns`, minus `leak_ok`), **sz** (`python sz.py` in the tree: the count
to set main's cap from; `--sz-cap N` sets it), **smoke** (the `smoke` rows: each product command's main path run as
`python -m boltbeam.cli ARGV`, a dry run where the command has one, in the tree with a fresh HOME, `BOLTBEAM_CPU_ONLY=1`,
`CUDA_VISIBLE_DEVICES=""`, exp's `tests/` fixtures copied in (or a tiny inline input), and each `smoke_no_run` program
(the GPU queries) replaced by a guard that records its call and answers exit 127; a row fails on a Traceback, the
owner-refusal words `owner-only tool, not in this build`, an import error, a guarded call unless the row says
`guard_answers`, a missing `says` line, or a nonzero exit without the `refusal` the row names: the check that sees a
command calling `owner_import(...)` on a path every real run on main takes, which static and `--help` pass), **tests**
(the `tests` rows: for each admitted product module, the exp test files that test it, run with pytest on a copy of the
tree with exp's `tests/` folder under its conftest, in `--jobs` processes; fails on any failed or erroring test, a listed
file that imports owner or dev-only tooling at module level, a listed file that does not import its module unless the
row says `via`, or an admitted module with no row; a module no test reaches off exp has an empty row that says why,
printed as a note. 17 files, 503 tests, about a minute with 2 processes on the dev box, 2026-12-24). An
`absent_data_ok` row names its call site: the data file, the file and the enclosing def (`<module>` at module level). The report is `tree-report.json`. Step 1 starts only when it ends `OK`.
`--allow-undecided` includes the undecided files to see their findings; that tree is labelled NOT A RELEASE BUILD
and the run exits nonzero. Cheap (well under a minute): run it after every exp landing too, so drift shows the day it
lands.

### 0b. The full product suite over main's tree (once per release candidate)

The tests check runs a bounded subset; the whole of dev's tests over main's tree runs once per candidate (about 11
minutes in one process on the dev box: 0.3.35's 645 s). Tests of owner tooling are set aside by name there
(`tests/conftest.py` OWNER_FILES, OWNER_TESTS, APPARATUS_FILES, APPARATUS_TESTS); any failure is a product bug or a
list that needs a decision, never a reason to skip by exception:

```bash
python tools/main_filter.py build --ref exp --main main --out "$TMPDIR/mainfilter/tree" --replace
rm -rf "$TMPDIR/maintest" && cp -a "$TMPDIR/mainfilter/tree" "$TMPDIR/maintest"
git archive dev tests | tar -x -C "$TMPDIR/maintest" --skip-old-files   # dev's tests/; a main_own test keeps main's copy
(cd "$TMPDIR/maintest" && python -m pytest -q -rfE -p no:cacheprovider)
```

## 1. Bump the version on main and carry it outward

Set `version` in `pyproject.toml` (for example `0.3.0`) and commit it on `main` as `[repo] version 0.3.0`. Then merge
it into `dev` and `exp` (`tools/sync_branches.sh --full`: a release candidate runs the whole suite, not the selected
tests; or merge by hand with the suite green on `dev`), and push all three:

```bash
git push origin main dev exp
```

## 2. Publish the mirror, from a worktree of origin/dev

```bash
git worktree add --detach "$TMPDIR/pubwt" origin/dev
(cd "$TMPDIR/pubwt" && tools/publish_mirror.sh --dry-run && tools/publish_mirror.sh)
git worktree remove --force "$TMPDIR/pubwt"
```

It publishes `origin/main`, refusing on a leak (see below), a failed install or a failed `selfcheck`. It ends with
`published <mirror sha> from private <main sha>`.

## 3. Release to the tap

From the `main` checkout. **Commit nothing to `main` between step 2 and this step.**

```bash
tools/release_brew.sh 0.3.0 --dry-run
tools/release_brew.sh 0.3.0
```

It tags the mirror's head `v0.3.0`, hashes that tag's tarball, and commits `boltbeam 0.3.0` to the tap with the new
`url` and `sha256`. It ends with `released boltbeam 0.3.0`. The dry run hashes the head's tarball instead of the
tag's, so its `sha256` differs from the real run's. That is expected.

## 4. Check it as a user would

```bash
brew update
brew install JulianAbeleda/tap/boltbeam      # or brew upgrade boltbeam
brew test boltbeam
boltbeam doctor                              # boltbeam-tui found under the brew prefix
```

On a machine that runs BoltBeam from a checkout, `brew uninstall boltbeam` afterwards so the checkout's `boltbeam`
is the one on PATH.

## When a step refuses

| message | cause | fix |
|---|---|---|
| `pyproject.toml says version X, not Y` | step 1 not done or not pushed | bump, push, publish the mirror again |
| `the mirror's head is ..., not the snapshot of <sha>` | `main` moved after the mirror was published | run step 2 again, then step 3 |
| `vY already exists on the mirror at ..., not the head` | the version was released from older code | bump to a new version; never move a released tag |
| `pattern '...' found in:` (publish_mirror) | private text in the tree, for example the account name in lower case | remove it on `main`; write the tap `JulianAbeleda/tap` |
| `the mirror already matches <sha>: nothing to publish` | the mirror is current | go to step 3 |
| `the formula already names vY: nothing to push` | the release is already done | nothing |

A tag on the mirror is never deleted or moved: the formula's `sha256` and anyone's installed copy depend on it.
