"""`boltbeam derive lighter-head CHECKPOINT`: a copy of a model with one part lighter (--part, data/speed_up.json parts: the
output layer by default), kept only if it passes the part's gates (quantization/speed_up.py). --json prints the record, or {"kind": "error", "error": ...}."""
from __future__ import annotations

import json
import sys

from boltbeam.core.refused import Refused
from boltbeam.core.shell import split_command
from boltbeam.quantization import speed_up


def cmd_lighter_head(args, out=sys.stdout) -> int:
  try:
    named = args.engine in {r["engine"] for r in speed_up.table()["engines"]}  # an engine row, else the engine's own path
    if args.verify:
      rec = speed_up.verify(args.checkpoint, args.engine if named else None, None if named else args.engine, None if getattr(args, "eval_flags", None) is None else split_command(args.eval_flags))
      print(json.dumps(rec, indent=2) if args.json else f"verified: {rec['name']} matches its record: files, gate text, {rec['engine_version']}, " + ("speed measured on this GPU" if speed_up.measured(rec) else "SPEED WAS NOT MEASURED"), file=out)
      return 0
    progress = getattr(args, "progress", False)
    if progress:  # the pipeline's own lines on stderr, for a screen's bar; stdout stays the one JSON object
      for line in speed_up.progress_lines(args.checkpoint, not args.no_speed, getattr(args, "part", None)):
        print(line, file=sys.stderr, flush=True)
    rec = speed_up.derive(args.checkpoint, args.engine if named else None, args.out, None if named else args.engine, not args.no_speed,
                          (lambda stage, event: print(f"stage {stage}: {event}", file=sys.stderr, flush=True)) if progress else None, want=getattr(args, "part", None),
                          main=getattr(args, "main", None))
  except Refused as exc:
    print(json.dumps({"schema": speed_up.SCHEMA, "kind": "error", "error": str(exc)}) if args.json else f"speed up refused: {exc}", file=out)
    return 1
  if getattr(args, "progress", False):
    print("pipeline done: speed up", file=sys.stderr, flush=True)
  print(json.dumps({**rec, "lines": speed_up.words(rec)}, indent=2) if args.json else "\n".join(speed_up.words(rec)), file=out)
  return 0 if rec["kept"] and speed_up.verdict(rec) == "pass" else 2  # every gate of the part passed (a copy waiting on its task eval has not yet)


def register(sub) -> None:
  p = sub.add_parser("derive", help="make a derived copy of a model; the original stays (lighter-head: a lighter output layer, kept only if it still answers the same; hot-draft: a draft holding only its hottest experts; vocab-subset: the ids a draft head computes logits for)")
  what = p.add_subparsers(dest="what", required=True, metavar="<what>")
  from boltbeam.cli import hot_draft, vocab_subset
  hot_draft.add(what)
  vocab_subset.add(what)
  q = what.add_parser("lighter-head", help="a faster copy: the output layer quantized lighter, stock engines only")
  q.add_argument("checkpoint", help="a GGUF file or a Hugging Face checkpoint folder")
  q.add_argument("--engine", default=None, help="an engine row of data/speed_up.json (vllm, llama.cpp), or the engine's python (vLLM) or llama-bench (llama.cpp); default: the row for the format, the engine found as other commands find it")
  q.add_argument("--out", default=None, help="where the copy goes (default: <checkpoint>-boltbeam beside it)")
  q.add_argument("--part", choices=[r["part"] for r in speed_up.table()["parts"]], help="the part to lighten (data/speed_up.json parts): " + ", ".join(
    f"{r['part']} ({r['label']}{', the default' if r['default'] else ''}; gates: {', '.join(r['gates'])})" for r in speed_up.table()["parts"]) + "; on a copy, a copy of it with this part added, gated against it")
  q.add_argument("--main", default=None, help="the main model's GGUF a llama.cpp MTP draft head (its own file, llama-server -md) drafts for: its speed is measured with it")
  q.add_argument("--no-speed", action="store_true", help="skip the decode-speed measurement (original vs copy, short and long context)")
  q.add_argument("--verify", action="store_true", help="CHECKPOINT is a copy: check its files, gate text, engine version and GPU against its speed_up.json; refuses on a mismatch")
  q.add_argument("--eval-flags", default=None, help="with --verify: the engine arguments the task eval ran the original with (llama-server's), so the noise run's change is derived for that setup (threshold.noise.engines tail); env is not read, so put LLAMA_ARG_* settings here as flags")
  q.add_argument("--progress", action="store_true", help="print the stages to stderr as they start and finish (a screen draws its bar from them)")
  q.add_argument("--json", action="store_true")
  q.set_defaults(fn=cmd_lighter_head)
