"""`boltbeam derive vocab-subset MODEL`: the token ids a draft head computes logits for (an engine's vocabulary-subset
switch; quality-gated: the draft proposes only these ids, the target's verify pass is untouched).

  sources   token counts of texts that are NOT the sessions the list is scored on (--source NAME=PATH, two or more):
            a text file or a folder of text files (sorted walk, --exts, --file-cap bytes a file, --source-cap bytes a
            source), a recorded session (JSON with turns[].assistant: its turns rendered as the model writes them by the
            engine adapter, one document), or a session-ab replies file (.jsonl, each line's token ids); PATH,PATH,...
            joins several.
  rank      by the mixture of the sources' token frequencies, each source weighted equally (sum over sources of
            count / source total); ties by id. The always set (engine adapter: control, user-defined and end tokens, the
            chat template's literals, forced texts) comes first whatever its frequency.
  coverage  c(N) = the share of a text's tokens inside the first N ids. Unseen-kind curve: each source scored against
            the order ranked from the other sources only (a kind of text the list never saw, as a held-out session is);
            the curve the size uses is the lowest over the sources at each N.
  size      N = argmax over N (multiples of --grid) of F(N) = (1 - m (1 - c(N))) T / (T - S(N)): m the measured tokens-a-step
            lost per unit of out-of-list share (--loss-per-miss), T the measured step (--step-ms), S(N) = passes x (t(V) - t(N))
            the head time saved a step, t(n) = a + b n least squares over measured head times (--head-us ROWS=US, two or
            more; V = the vocabulary). Capped at the rows a measured memory budget holds (--budget-mib / bytes a row).
  score     each --score NAME=PATH (dev or held-out sessions, same kinds as sources) is counted only to be scored: never
            ranked; a score file whose bytes equal a source file's is refused.
  record    boltbeam.vocab_subset.v1 beside the id file (<out>.json): ids, N, rule, inputs with sha256, curves, the size
            table and every score set's coverage.
Engine-blind: an engine is a row of data/vocab_subset.json and its adapter module."""
from __future__ import annotations

import bisect
import collections
import hashlib
import importlib
import json
import pathlib
from typing import Any, Callable

from boltbeam.core.refused import Refused

SCHEMA = "boltbeam.vocab_subset.v1"
TABLE = pathlib.Path(__file__).resolve().parents[1] / "data" / "vocab_subset.json"
MiB = 1 << 20
EXTS = (".md", ".py", ".cpp", ".h", ".hpp", ".c", ".cu", ".cuh", ".rs", ".go", ".ts", ".js", ".toml", ".sh", ".txt", ".json")
SKIP_DIRS = {"node_modules", "build", "venv", "__pycache__"}


def row(engine:str) -> dict[str, Any]:
  rows = json.loads(TABLE.read_text())["engines"]
  if engine not in rows:
    raise Refused(f"no vocab-subset adapter for {engine}; the engines with one: {', '.join(sorted(rows))}")
  return rows[engine]


def adapter(engine:str):
  return importlib.import_module(row(engine)["adapter"])


def _sha(p:pathlib.Path) -> str:
  return hashlib.sha256(p.read_bytes()).hexdigest()


def documents(path:str, ad, template:str | None, exts=EXTS, file_cap:int = 400_000, source_cap:int | None = None) -> dict[str, Any]:
  """{kind, docs: [text or token-id list], files: [(path, sha256)]} of one source or score set (PATH[,PATH...]), in order."""
  if "," in path:
    parts = [documents(x, ad, template, exts, file_cap, source_cap) for x in path.split(",") if x]
    kinds = sorted({d["kind"] for d in parts})
    return {"kind": "+".join(kinds), "docs": [x for d in parts for x in d["docs"]], "files": [x for d in parts for x in d["files"]]}
  p = pathlib.Path(path).expanduser()
  if p.is_dir():
    docs, files, used = [], [], 0
    for f in sorted(x for x in p.rglob("*") if x.is_file() and x.suffix in exts
                    and not any(part.startswith(".") or part in SKIP_DIRS for part in x.relative_to(p).parts)):
      n = f.stat().st_size
      if n > file_cap or (source_cap is not None and used + n > source_cap):
        continue
      docs.append(f.read_text(errors="replace")); files.append((str(f), _sha(f))); used += n
    return {"kind": "text", "docs": docs, "files": files}
  if not p.is_file():
    raise Refused(f"no such file or folder: {p}")
  if p.suffix == ".jsonl":
    return {"kind": "token ids", "docs": [json.loads(x)["tokens"] for x in p.read_text().splitlines() if x.strip()], "files": [(str(p), _sha(p))]}
  if p.suffix == ".json":
    d = json.loads(p.read_text())
    if not isinstance(d, dict) or not isinstance(d.get("turns"), list) or not all("assistant" in t for t in d["turns"]):
      raise Refused(f"{p} is not a recorded session (turns[].assistant)")
    return {"kind": "recorded", "docs": ["\n\n".join(ad.render(t["assistant"], template) for t in d["turns"])], "files": [(str(p), _sha(p))]}
  return {"kind": "text", "docs": [p.read_text(errors="replace")], "files": [(str(p), _sha(p))]}


def count(docs:list, tokenize:Callable[[list[str]], list[list[int]]], chunk:int = 4 << 20) -> collections.Counter:
  """Token counts of the documents; texts go to the tokenizer joined in chunks of about `chunk` characters."""
  out: collections.Counter = collections.Counter()
  for d in docs:
    if isinstance(d, list):
      out.update(d)
  batch, size = [], 0
  for t in [d for d in docs if isinstance(d, str)] + [None]:
    if t is None or (batch and size + len(t) > chunk):
      for ids in tokenize(["\n\n".join(batch)] if batch else []):
        out.update(ids)
      batch, size = [], 0
    if t is not None:
      batch.append(t); size += len(t)
  return out


def rank(sources:dict[str, collections.Counter], first:list[int], n_vocab:int) -> list[int]:
  """The order ids enter the list: the always set, then by summed per-source frequency (desc), then by id."""
  score: collections.Counter = collections.Counter()
  for c in sources.values():
    tot = sum(c.values())
    for i, x in c.items():
      if 0 <= i < n_vocab:
        score[i] += x / tot if tot else 0.0
  head = sorted(set(first))
  seen = set(head)
  rest = sorted((i for i in score if i not in seen), key=lambda i: (-score[i], i))
  tail = [i for i in range(n_vocab) if i not in seen and i not in score]
  return head + rest + tail


def curve(order:list[int], c:collections.Counter, grid:list[int]) -> list[float]:
  """c(N) at each N of the grid: the share of c's tokens whose id is among the first N of the order."""
  pos = {i: k for k, i in enumerate(order)}
  tot = sum(c.values())
  ps = sorted((pos.get(i, len(order)), x) for i, x in c.items())
  keys = [p for p, _ in ps]
  cum = [0]
  for _, x in ps:
    cum.append(cum[-1] + x)
  return [cum[bisect.bisect_left(keys, n)] / tot if tot else 1.0 for n in grid]


def unseen_curve(srcs:dict[str, collections.Counter], first:list[int], n_vocab:int, grid:list[int]) -> dict[str, list[float]]:
  """Per source: its tokens scored against the order ranked from the other sources only."""
  return {s: curve(rank({t: c for t, c in srcs.items() if t != s}, first, n_vocab), held, grid) for s, held in srcs.items()}


def head_model(points:dict[int, float]) -> tuple[float, float]:
  """t(n) = a + b n by least squares over measured (rows, us) points."""
  if len(points) < 2:
    raise Refused("--head-us needs two or more measured ROWS=US points of the head pass")
  xs, ys = list(points), list(points.values())
  mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
  b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
  return my - b * mx, b


def size(grid:list[int], c:list[float], *, m:float, step_ms:float, passes:int, head:dict[int, float], n_vocab:int,
         max_rows:int | None) -> dict[str, Any]:
  a, b = head_model(head)
  t_full = head.get(n_vocab, a + b * n_vocab)
  rows = []
  for n, cov in zip(grid, c):
    saved = passes * (t_full - (a + b * n)) / 1000.0
    rows.append({"n": n, "coverage": cov, "saved_ms": saved, "factor": (1 - m * (1 - cov)) * step_ms / (step_ms - saved)})
  ok = [r for r in rows if max_rows is None or r["n"] <= max_rows]
  if not ok:
    raise Refused(f"the memory budget holds {max_rows} rows, below the smallest size tried ({grid[0]})")
  best = max(ok, key=lambda r: (r["factor"], -r["n"]))
  return {"n": best["n"], "best": best, "table": rows, "head_fit_us": {"a": a, "b_per_row": b, "full": t_full,
          "full_source": "measured" if n_vocab in head else "extrapolated"}, "max_rows": max_rows}


def derive(model:str, *, engine:str, sources:list[str], out:str, build:str | None = None, scores:list[str] = (),
           forced:list[str] = (), loss_per_miss:float, step_ms:float, passes:int, head_us:list[str], budget_mib:float | None = None,
           grid:int = 1024, file_cap:int = 400_000, source_cap:int | None = None, tokenize=None) -> dict[str, Any]:
  """The id file (<out>) and its record (<out>.json). A Refused says what is missing."""
  ad = adapter(engine)
  v = ad.vocab(model)
  tok = tokenize or (ad.tokenizer(model, build) if build else None)
  if tok is None:
    raise Refused("no tokenizer: pass --build (the engine build whose tokenizer reads the model)")
  pairs = [x.split("=", 1) if "=" in x else (pathlib.Path(x).stem, x) for x in list(sources) + list(scores)]
  if len({n for n, _ in pairs}) < len(pairs):
    raise Refused(f"two sources or score sets share a name: {', '.join(n for n, _ in pairs)}")
  src, sc = dict(pairs[:len(sources)]), dict(pairs[len(sources):])
  if len(src) < 2:
    raise Refused("two or more --source are needed: the size is read on each source's documents against a list built without them")
  head = {int(k): float(x) for k, x in (h.split("=", 1) for h in head_us)}
  docs = {s: documents(p, ad, v["template"], file_cap=file_cap, source_cap=source_cap) for s, p in src.items()}
  held = {s: documents(p, ad, v["template"], file_cap=file_cap) for s, p in sc.items()}
  owned = {h: s for s, d in docs.items() for _, h in d["files"]}
  if clash := sorted(f"{s} = source {owned[h]}" for s, d in held.items() for _, h in d["files"] if h in owned):
    raise Refused(f"a score set is also a source (same bytes): {', '.join(clash)}")
  always = ad.always(v, tok, list(forced))
  first = sorted({i for ids in always.values() for i in ids})
  whole = {s: count(d["docs"], tok) for s, d in docs.items()}
  steps = list(range(max(grid, -(-len(first) // grid) * grid), v["n_vocab"], grid))
  unseen = unseen_curve(whole, first, v["n_vocab"], steps)
  worst = [min(c[g] for c in unseen.values()) for g in range(len(steps))]
  max_rows = int(budget_mib * MiB // v["head"]["row_bytes"]) if budget_mib is not None else None
  z = size(steps, worst, m=loss_per_miss, step_ms=step_ms, passes=passes, head=head, n_vocab=v["n_vocab"], max_rows=max_rows)
  order = rank(whole, first, v["n_vocab"])
  ids = sorted(order[:z["n"]])
  dst = pathlib.Path(out).expanduser()
  ad.write_ids(dst, ids)
  marks = [n for n in (16384, 32768, 49152, 65536, 98304, 131072, z["n"]) if n < v["n_vocab"]]
  score = {s: {"kind": d["kind"], "tokens": sum(c.values()), "coverage": dict(zip(map(str, marks), curve(order, c, marks)))}
           for s, d in held.items() for c in [count(d["docs"], tok)]}
  rec = {"schema": SCHEMA, "engine": engine, "switch": row(engine)["switch"], "label": row(engine)["label"], "model": str(model),
         "ids_file": str(dst), "ids_sha256": _sha(dst), "n": z["n"], "n_vocab": v["n_vocab"], "head": v["head"],
         "gathered_mib": z["n"] * v["head"]["row_bytes"] / MiB,
         "rule": "ids = the always set, then by the sources' summed per-source token frequency; N = argmax of (1 - m(1 - c(N))) T / (T - S(N)) "
                 "on the lowest unseen-kind coverage curve (each source against a list from the others), capped by the memory budget",
         "always": {k: len(x) for k, x in always.items()}, "always_n": len(first),
         "sources": {s: {"kind": d["kind"], "path": src[s], "documents": len(d["docs"]), "tokens": sum(whole[s].values()),
                         "distinct": len(whole[s]), "files_sha256": hashlib.sha256("".join(h for _, h in d["files"]).encode()).hexdigest()}
                     for s, d in docs.items()},
         "inputs": {"loss_per_miss": loss_per_miss, "step_ms": step_ms, "passes": passes, "head_us": head, "budget_mib": budget_mib,
                    "grid": grid, "forced": list(forced)},
         "size": {**z, "unseen_curve": {s: dict(zip(map(str, steps), c)) for s, c in unseen.items()}},
         "scores": score, "ids": ids}
  pathlib.Path(str(dst) + ".json").write_text(json.dumps(rec, indent=1))
  return rec


def words(rec:dict[str, Any]) -> list[str]:
  z, b = rec["size"], rec["size"]["best"]
  out = [f"Vocab subset: {rec['n']:,} of {rec['n_vocab']:,} ids ({rec['always_n']} always kept) -> {rec['ids_file']} "
         f"({rec['gathered_mib']:.1f} MiB gathered {rec['head']['format']} head rows); switch {rec['switch']} ({rec['label']}).",
         f"Size: F(N) = {b['factor']:.4f} at N {b['n']:,} (unseen-kind coverage {b['coverage']:.4f}, head saving {b['saved_ms']:.3f} ms a step; "
         f"m {rec['inputs']['loss_per_miss']}, step {rec['inputs']['step_ms']} ms, {rec['inputs']['passes']} passes"
         + (f", memory budget {z['max_rows']:,} rows" if z["max_rows"] is not None else ", no memory budget") + ")."]
  out += [f"  {s}: {d['kind']}, {d['documents']} documents, {d['tokens']:,} tokens, {d['distinct']:,} distinct ids" for s, d in rec["sources"].items()]
  for s, d in rec["scores"].items():
    out.append(f"  score {s} ({d['tokens']:,} tokens): " + ", ".join(f"{int(k) // 1024}k {x:.4f}" for k, x in d["coverage"].items()))
  out.append("Quality-gated: the draft proposes only these ids; measure tokens a step and replies with the switch on and off before use.")
  return out
