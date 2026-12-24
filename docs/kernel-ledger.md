# Kernel ledger

`boltbeam kernel-ledger` lists every kernel a decode step launches, grouped by name and grid. For each group it reports launches per step, exclusive time, bytes, the limit and the distance from it. It also says whether the search can propose a candidate for the group and whether the engine can install one. The full list feeds the kernel search, so the search no longer starts from hand-picked rows. Code: `boltbeam/workflow/kernel_ledger.py`. Record: `boltbeam.kernel_ledger.v1`.

```
boltbeam kernel-ledger CAP@10013 CAP@102621 --model main.json --draft draft.json --engine llama.cpp --vendor nvidia \
  --target nvidia_sm120 --k 3 --kv-type Q8_0 --selection 8192 --untraced-ms 15.995 --untraced-ms 18.875 \
  [--counters turns.json ...] [--lowering lowering.json] [--out ledger.json]
```

- **Inputs**
  - A capture that holds prefills (a window of a session's turns) is read with `--session RECORD --window W` (once per capture): only each turn's decode window is kept, placed by the driver's span on the host clock and the engine's own prompt and decode times (`time_budget.turn_windows`), the turns joined end to end. The counters are then the turns'. Without it a prefill's forwards set the per-layer maximum and every verify is read as a draft.
  - `--manifest` is the kernel manifest the engine ran with (`boltbeam.kernel_manifest.v1`). Its kernels are joined by what each entry computes (its matmul's weight format and output rows), so a generated kernel is not left unattributed.
  - `--routing` is the model's measured routing profile. Expert bytes are then the experts a verify of k + 1 columns reaches under it (derived), not the experts_used x columns upper estimate.
  - A capture is an nsys sqlite export, or an extract of one in JSON. The extract carries each launch's grid and the device copies. It may also carry the engine's counters for its turns. The fixtures are in `tests/fixtures/kernel_ledger/`.
  - `--model` and `--draft` are header tables (`{meta, tensors: [name, dims, type id]}`), the same tables `min_memory` reads.
  - Two depths give each row a slope in ms per 1k tokens.
- **Steps**
  - The output layer is the matmul launch whose output rows equal the vocabulary. A forward that runs at least half the most per-layer launches is a verify.
  - A step runs from the end of one verify's output layer to the end of the next.
  - The draft passes the cut finds are checked against the engine's counters (`decode_steps`, the decode row's `draft_forwards`).
- **Join**
  - Launch groups are tied to the header's matrices by launches per forward. This uses the engine's `shapes` rows in `data/kernel_registry.json`: rows per block, format families, `min_k`, and `tensors_per_launch`. Chip facts such as `min_cols` sit under `by_target`.
  - Launches per forward are the most common count a step, so a step that a cut shortens (the one across two joined turns) does not unjoin a group.
  - When no single set of matrices fits a group, the group is marked "unattributed", by name. The join never guesses.
  - **Units.** One name and grid can run several formats (`mul_mat_vec_f` at grid 2304: BF16 and F32 weights). Where the
    shapes row states `template` facts and the trace gives demangled names, each launch's own template says its weight's
    format (a C type through `formats.from_c_type`, or a ggml type id), its columns and its rows per block (`small_k`:
    the block's y), and the group splits into one row per unit. `ids_grid`: a `mul_mat_vec_q` launch whose grid y is the
    experts a token uses is the one-token MUL_MAT_ID path and joins to expert tensors.
  - **Applications.** A header that states a loop (the engine's `applications` row: `loop.start`, `loop.end`,
    `loop.count`) applies blocks [start, end) count times a forward (their `loop_*` tensors count - 1): a cell's count and
    bytes are a forward's, the header's own in `tensors` / `stored_bytes`. A header with none applies each tensor once.
  - **Why not.** An unjoined matmul row says why (`unjoined`): no header tensor of its N and format, launches a forward
    not a whole count, no subset summing to them (with the closest below and the launches no tensor accounts for), its
    template's columns not the phase's, or several ways to join.
- **Two rankings**
  - **Byte-limited.** The bytes are known, so distance = time − bytes / measured bandwidth.
    - Dense matmuls are derived.
    - Experts are an estimate: the number of distinct experts a launch reads lies between `experts_used` and `experts_used × columns`, and the estimate uses the high end.
    - Attention is an estimate: cells read (the selection if given, otherwise a windowed layer's window or the depth) × bytes per
      cell (the phase header's KV heads × (key × K format + value × V format); the formats the launch's template states,
      else --kv-type). A launch's layer is its place among its pass's attention launches against the header's attention
      visits (`attention_visits`: the window flags a block, the loop); a pass that does not match is `layer U`, bytes unknown.
  - **Bound unknown.** No bytes are known, so the ranking value is time − launch floor. The floor is the cheapest lone launch, so this value is an upper bound on what the row can give.
  - The family roll-up and the missing-piece sums keep the two apart. A row with no bound is never sorted as 0.
- **Critical path, beside the rankings (not ranking them)**
  - `critical_path_ms` (estimate): a ceiling (upper bound) on what removing the row's launches could save a step given their neighbours (`collectors/critical_path.py`). Under PDL a launch's time can be hidden: on the 42k live trace the quantize row [8,5] spends 358 us a step but only 85 us of it is on the critical path.
  - Per launch, all streams in start order: 0 when the next launch's host call started after this one and all earlier work ended (the host, not the kernel, held it); else the next launch's start − max(union end before + typical gap, the next launch's call start). The typical gap is the median over launches not made late (no cutoff). Turn joins read as late launches. Copies are left out (most run inside the graph on device work, so a removal moves them too); `span-saving` counts a gap a copy ends in as a wait, since a fused launch keeps the copy.
  - `hidden_share`: the share of launches that save nothing. `critical_path_headroom_ms` = min(distance, or time − floor; critical path): what shortening the row can give.
  - Needs launch call times (an nsys export with the runtime API rows); otherwise unknown. `span-saving` uses the same host-late rule for host waits inside a run.
- **Coverage, computed per depth**
  - `search_can_propose`: whether the region search (the only search since 2026-11-21) covers the row
    (`kernel_ledger.region_covers`, from `data/region.json` alone).
    - The engine that ran has an `engines` row, a generator row has a `generate` action, and the row's kernel is one of
      the engine's graph-op kernels (`engines.<E>.graph_ops.kernels`).
    - `formats.refusal("search")` for matmul formats.
    - `data/decode_graph.json` `kinds` for the other kernels, with `fusion_space.REFERENCE_OPS`.
  - `check`: whether a reference exists for the row's formats.
  - `install_path`: from `data/engine_patches.json` `install_paths`. For llama.cpp this is the external-kernel hook proven in ext-kernel-hook-20261115.
- **Checks**
  - Join coverage: matmul time that no row joined, and main-file matrices that were never joined.
  - No row runs below its derived limit.
  - Overlap across streams.
  - Draft passes against the counters, and against k.
  - Traced step against the untraced step, with the overhead disclosed.
  - Every figure labelled.
- **Conventions**
  - Exclusive time goes to the launch that started first, so a downstream PDL wait is charged to the launch upstream.
  - Every time is a traced time.
  - Idle covers the steps in the capture, not the whole session.
