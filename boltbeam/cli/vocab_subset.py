"""`boltbeam derive vocab-subset MODEL`: the token ids a draft head computes logits for, as a data row the engine's
vocabulary-subset switch reads (workflow/vocab_subset.py). --json prints the record, or {"kind": "error", "error": ...}."""
from __future__ import annotations

import json
import sys


def cmd_vocab_subset(args, out=sys.stdout) -> int:
  from boltbeam.core.refused import Refused
  from boltbeam.workflow import vocab_subset as vs
  try:
    rec = vs.derive(args.model, engine=args.engine, sources=args.source, out=args.out, build=args.build, scores=args.score or [],
                    forced=args.forced or [], loss_per_miss=args.loss_per_miss, step_ms=args.step_ms, passes=args.passes,
                    head_us=args.head_us, budget_mib=args.budget_mib, grid=args.grid, file_cap=args.file_cap, source_cap=args.source_cap)
  except (Refused, OSError, ValueError) as exc:
    print(json.dumps({"schema": vs.SCHEMA, "kind": "error", "error": str(exc)}) if args.json else f"vocab-subset refused: {exc}", file=out)
    return 1
  print(json.dumps({**{k: x for k, x in rec.items() if k != "ids"}, "lines": vs.words(rec)}, indent=1) if args.json else "\n".join(vs.words(rec)), file=out)
  return 0


def add(what) -> None:
  q = what.add_parser("vocab-subset", help="the token ids a draft head computes logits for (quality-gated switch), sized from measured coverage and head time")
  q.add_argument("model", help="the model's GGUF (its tokenizer and output projection)")
  q.add_argument("--engine", default="llama.cpp", help="the engine whose tokenizer, vocabulary rows and id file it uses (data/vocab_subset.json)")
  q.add_argument("--build", help="the engine build (bin folder) whose tokenizer reads the model")
  q.add_argument("--out", required=True, help="the id file the engine reads; its record is <out>.json")
  q.add_argument("--source", action="append", required=True, help="NAME=PATH counted for the ranking (two or more): text file/folder, recorded session JSON, replies .jsonl")
  q.add_argument("--score", action="append", help="NAME=PATH scored only (dev and held-out sessions), never counted")
  q.add_argument("--forced", action="append", help="a text the engine injects (e.g. the reasoning-budget message): its tokens are always kept")
  q.add_argument("--loss-per-miss", type=float, required=True, help="measured tokens-a-step lost (fraction) per unit of out-of-list token share")
  q.add_argument("--step-ms", type=float, required=True, help="the measured decode step (ms) the saving is a share of")
  q.add_argument("--passes", type=int, required=True, help="draft head passes a step (the draft count)")
  q.add_argument("--head-us", action="append", required=True, help="ROWS=US: a measured head pass time at that many rows (two or more)")
  q.add_argument("--budget-mib", type=float, help="measured MiB of GPU memory the gathered rows may take")
  q.add_argument("--grid", type=int, default=1024, help="N is tried in multiples of this")
  q.add_argument("--file-cap", type=int, default=400_000, help="bytes: a larger text file is skipped")
  q.add_argument("--source-cap", type=int, help="bytes a text-folder source reads at most (in sorted order)")
  q.add_argument("--json", action="store_true")
  q.set_defaults(fn=cmd_vocab_subset)
