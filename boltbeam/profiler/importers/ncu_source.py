"""Nsight Compute's source page as per-PC stall samples: the NVIDIA adapter of profiler/stall_sites.

    collect    ncu with the SourceCounters section (warp-state PC sampling, per SASS instruction), e.g.
               `ncu --section SourceCounters -k K --launch-skip 2 --launch-count 4 -o R CMD`. Line info is not needed:
               sites are PC ranges. ncu locks the clock to base by default: the durations are then longer than the
               engine's, so give the live time a call to the ceiling (site_ceiling kernel_us, realize --kernel-us).
    export     `ncu --import R --page source --csv --print-source sass` (export_source_csv): one block per launch,
               headed "Kernel Name",NAME; then a header row and one row per instruction: absolute address, the SASS
               text, "Warp Stall Sampling (All Samples)", and one stall_<reason> column per reason (plus the same again
               "(Not Issued)", not read). The launches' durations come from the raw page (gpu__time_duration.sum, in its
               unit, ncu_counters' scaling), its rows of the kernel in the same launch order (the counts must agree).
    parse      pc = address - the block's first address; a branch's target (BRA/JMP ..., 0x<abs>) the same way, so
               loops are read off the code itself (stall_sites.loops; the first unpredicated EXIT bounds them). Every
               launch of one kernel must be the same code (same instructions, addresses read as offsets), else refused.
Nothing here decides a ceiling; profiler/stall_sites does."""
from __future__ import annotations

import collections, csv, io, pathlib, re, subprocess
from typing import Any, Iterable, Mapping, Sequence

from boltbeam.profiler import ncu_counters as nc, stall_sites as st

ALL, DURATION, EXECUTED = "Warp Stall Sampling (All Samples)", "gpu__time_duration.sum", "Instructions Executed"
MEMORY = ("Address Space", "Access Operation", "Access Size", "L1 Tag Requests Global", "L2 Theoretical Sectors Global")   # the source page's per-line memory columns
_BRANCH = re.compile(r"\b(?:BRA|JMP)\b.*?(0x[0-9a-fA-F]+)\s*;?\s*$")
_HEX = re.compile(r"0x[0-9a-fA-F]+")


def export_source_csv(report:str | pathlib.Path, *, ncu:str = "ncu") -> str:
  return subprocess.run([ncu, "--import", str(report), "--page", "source", "--csv", "--print-source", "sass"], check=True, capture_output=True, text=True).stdout


def parse_source_csv(text:str) -> list[dict[str, Any]]:
  """Each launch: {kernel, samples [(pc, samples, {reason: n})], branches [(pc, target)], exit, size, end, code}."""
  out = []
  for block in re.split(r'^(?="Kernel Name",)', text, flags=re.M):
    rows = [r for r in csv.reader(io.StringIO(block)) if r]
    if not rows or rows[0][0] != "Kernel Name":
      continue
    hdr, body = rows[1], [r for r in rows[2:] if r[0].startswith("0x")]
    if ALL not in hdr or "Address" not in hdr or not body:
      raise ValueError("a source block without per-PC warp-stall samples: collect with --section SourceCounters")
    ia, isrc, iall = hdr.index("Address"), hdr.index("Source"), hdr.index(ALL)
    reasons = [(i, h[len("stall_"):]) for i, h in enumerate(hdr) if h.startswith("stall_") and "(Not Issued)" not in h]
    base = int(body[0][ia], 16)
    pcs, code = [int(r[ia], 16) - base for r in body], [_HEX.sub(lambda m: hex(int(m[0], 16) - base) if int(m[0], 16) >= base else m[0], r[isrc].strip()) for r in body]
    size = min((b - a for a, b in zip(pcs, pcs[1:]) if b > a), default=16)
    executed = [nc._f(r[hdr.index(EXECUTED)], None) for r in body] if EXECUTED in hdr else None
    if executed and any(x is None or not x.is_integer() or x < 0 for x in executed):
      raise ValueError(f"{rows[0][1]}: missing or invalid per-PC executed count")
    out.append({"kernel": rows[0][1], "samples": [(pc, nc._f(r[iall]), {k: v for i, k in reasons if (v := nc._f(r[i]))}) for pc, r in zip(pcs, body)],
                "branches": [(pc, int(m.group(1), 16)) for pc, c in zip(pcs, code) if (m := _BRANCH.search(c))],
                "exit": next((pc for pc, c in zip(pcs, code) if c.split()[0] == "EXIT"), None), "size": size, "end": pcs[-1] + size, "code": code,
                "executed": executed,
                "memory": [tuple(r[hdr.index(c)] if c in hdr else "" for c in MEMORY) for r in body] if MEMORY[0] in hdr else None})
  return out


def durations_us(raw_text:str, kernel:str) -> list[float]:
  """Each launch's duration, us, from the raw page, for the launches of `kernel`, in order."""
  rows, units = nc.read_raw_csv(raw_text)
  return [nc._scaled(r, units, DURATION, nc._TIME_TO_US, "time") for r in rows if _plain(r.get("Kernel Name") or "") == _plain(kernel)]


def _plain(name:str) -> str:
  """A kernel name as both pages agree on it: the source page writes ap3::k<(int)16>(ap3::Args3), the raw page k<16>(Args3)."""
  return re.sub(r"\b\w+::", "", re.sub(r"\((?:unsigned )?\w+\)(?=-?\d)", "", name))


def record(source_text:str, raw_text:str, kernel:str, extra:Iterable[str] = (), source:str = "") -> dict[str, Any]:
  """The stall-sites record of `kernel`: code sites from its loops, plus each named range (NAME=LO-HI), inside the code
  and under a name no code site has."""
  launches = [l for l in parse_source_csv(source_text) if l["kernel"] == kernel]
  if not launches:
    raise ValueError(f"no launch of {kernel} in the source export")
  if any(l["code"] != launches[0]["code"] for l in launches[1:]):
    raise ValueError(f"the launches of {kernel} are not the same code: one record is one binary")
  first = launches[0]
  try:
    sites = st.code_sites(st.loops(first["branches"], first["size"], first["exit"]), first["end"])
  except ValueError:   # an out-of-line block branching back (an early exit before the loop): the named ranges alone, as the refusal asks
    if not extra: raise
    sites = {}
  for word in extra:
    name, _, rng = word.rpartition("=")
    lo, hi = st.parse_range(rng)
    if not name or name in sites or hi > first["end"]:
      raise ValueError(f"site {word!r}: a named range is NAME=LO-HI, under a name of its own (not {', '.join(sites)}), inside the code (0x0-{first['end']:#x})")
    sites[name] = (lo, hi)
  return st.shares([l["samples"] for l in launches], durations_us(raw_text, kernel), sites, kernel=kernel, source=source)


# ---- per-line stalls: which instructions the samples sit on, and what each waits on ------------------------------
# A warp-stall sample is taken at the instruction the warp is waiting to issue (the consumer). A scoreboard stall
# (short_sb: shared memory, MUFU and other variable-latency units; long_sb: global/local memory) waits on the result of
# an earlier instruction: its producer is read off the code as the nearest earlier writer of one of the line's source
# registers, in code order, wrapping once around the loop that holds the line (a loop-carried value). The SASS text
# carries no scoreboard bits, so this is a reading of the code, labelled so; a line whose writer is not found says so.

STALL_LINES_SCHEMA = "boltbeam.stall_lines.v1"
PRODUCER_CLASS = {**dict.fromkeys(("LDS", "LDSM", "LDSU", "ATOMS"), "shared memory"), "MUFU": "MUFU",
                  **dict.fromkeys(("S2R", "SHFL", "LDC", "I2F", "F2I", "F2F", "I2I", "FRND", "POPC", "FLO", "BREV", "MATCH", "REDUX", "BMOV"), "other short"),
                  **dict.fromkeys(("LDG", "LDL", "LD", "ATOM", "ATOMG", "TLD", "TEX", "SULD"), "global/local memory")}
WAITS_ON = {"short_sb": ("shared memory", "MUFU", "other short"), "long_sb": ("global/local memory",)}
_NO_DEST = ("ST", "RED", "BAR", "BRA", "EXIT", "MEMBAR", "DEPBAR", "WARPSYNC", "BSYNC", "BSSY", "CALL", "RET", "NOP", "YIELD", "JMP")
_REG = re.compile(r"(?<![A-Z_])R(\d+)(\.64)?\b")


def _instr(text:str) -> tuple[str, list[str], list[str]]:
  """(root opcode, its modifiers, operands) of one SASS line; a predicate guard dropped."""
  words = text.strip().rstrip(";").split(None, 1)
  if words and words[0].startswith("@"):
    words = words[1].split(None, 1) if len(words) > 1 else []
  if not words:
    return "", [], []
  root, *mods = words[0].split(".")
  return root, mods, [o.strip() for o in (words[1] if len(words) > 1 else "").split(",")]


def _writes(text:str) -> set[int]:
  """The registers a line writes: its first operand when the opcode has one (a vector load's .64/.128 width, LDSM's .x2/.x4)."""
  root, mods, ops = _instr(text)
  if len(ops) > 1 and re.fullmatch(r"U?P[T0-6]", ops[0]): ops = ops[1:]   # a predicate then a register written (SHFL PT, R25, ..)
  m = _REG.fullmatch(ops[0].split()[0]) if ops and ops[0] else None
  if not m or root.startswith(_NO_DEST):
    return set()
  width = 4 if "128" in mods or (root == "LDSM" and {"4", "x4"} & set(mods)) else 2 if {"64", "WIDE"} & set(mods) or (root == "LDSM" and {"2", "x2"} & set(mods)) else 1
  return set(range(int(m[1]), int(m[1]) + width))


def _reads(text:str) -> set[int]:
  """The registers a line reads: every register operand after the destination (all of them for a store or branch);
  an R.64 operand is its pair, an MMA operand its four (an over-reading, never a miss)."""
  root, _, ops = _instr(text)
  src = ops if root.startswith(_NO_DEST) else ops[1:]
  width = 4 if root.endswith("MMA") else 1
  return {r for o in src for m in _REG.finditer(o) for r in range(int(m[1]), int(m[1]) + (2 if m[2] else width))}


def producer(code:Sequence[str], i:int, loop_ranges:Sequence[tuple[int, int]] = (), size:int = 16) -> list[tuple[int, int]]:
  """The nearest earlier writer of each source register of line i: [(line index, register)], nearest first; inside a loop
  [lo, hi) the walk wraps once from the loop's end back to the line (a value the previous iteration wrote)."""
  lo, hi = next(((a // size, b // size) for a, b in loop_ranges if a <= i * size < b), (0, i))
  want, out = _reads(code[i]) | (_writes(code[i]) if _instr(code[i])[0] in PRODUCER_CLASS else set()), []   # a load also waits on its own target (WAW)
  for j in [*range(i - 1, lo - 1, -1), *range(hi - 1, i - 1, -1)]:   # the wrap ends on the line itself (its previous pass)
    if not want:
      break
    for r in sorted(want & _writes(code[j])):
      out.append((j, r)); want.discard(r)
  return out


def waited_on(code:Sequence[str], i:int, classes:Sequence[str], loop_ranges:Sequence[tuple[int, int]] = (), size:int = 16, depth:int = 4) -> tuple[int, int, int] | None:
  """The producer of one of `classes` line i waits on: (line, register, hops), breadth first through fixed-latency
  writers (an address computed from a loaded value: hops > 0), at most `depth` hops; None when none is found."""
  frontier, seen = [i], {i}
  for hops in range(depth + 1):
    nxt = []
    for k in frontier:
      for j, r in producer(code, k, loop_ranges, size):
        if PRODUCER_CLASS.get(_instr(code[j])[0]) in classes: return j, r, hops
        if j not in seen and _instr(code[j])[0] not in PRODUCER_CLASS: seen.add(j); nxt.append(j)
    frontier = nxt
  return None


def _source_launches(source_text, part):
  launches = [l for l in parse_source_csv(source_text) if part in l["kernel"]]
  launches = [l for l in launches if l["kernel"] == part] or launches   # a part that is one kernel's whole name names that kernel (ncu_audit.pair's rule)
  if not launches:
    raise ValueError(f"no launch of a kernel whose name holds {part!r} in the source export")
  if len(names := {l["kernel"] for l in launches}) > 1:
    raise ValueError(f"{part!r} names {len(names)} kernels in the source export, name one: {sorted(n[:80] for n in names)}")
  if any(l["code"] != launches[0]["code"] for l in launches[1:]):
    raise ValueError(f"the launches of {part!r} are not the same code: one table is one binary")
  first, size = launches[0], launches[0]["size"]
  if any(pc != k * size for launch in launches for k, (pc, *_) in enumerate(launch["samples"])):
    raise ValueError("the source rows are not one instruction a row at a fixed size: no line index to walk")
  return launches


def stall_lines(source_text:str, part:str, top:int = 20) -> dict[str, Any]:
  """The kernel whose name holds `part`: its warp-stall samples per SASS line (summed over its launches, one binary),
  the top lines by samples with each line's reasons and, for a scoreboard stall, the producer it waits on; and each
  scoreboard reason's samples split by its producers' class (short_sb: shared memory / MUFU / other short / not found)."""
  launches = _source_launches(source_text, part)
  first, size = launches[0], launches[0]["size"]
  n, code = len(first["code"]), first["code"]
  try:
    loop_ranges = st.loops(first["branches"], size, first["exit"])
  except ValueError:   # an out-of-line block branching back: no loop to wrap around, the walk stays in code order
    loop_ranges = []
  samples, reasons = [0.0] * n, [collections.Counter() for _ in range(n)]
  for l in launches:
    for k, (_, s, r) in enumerate(l["samples"]):
      samples[k] += s; reasons[k].update(r)
  if not (total := sum(samples)):
    raise ValueError(f"{part!r}: no warp-stall samples (collect with ncu-collect --source-counters)")
  waits, split = {}, {r: collections.Counter() for r in WAITS_ON}
  for k in range(n):
    for reason, classes in WAITS_ON.items():
      if reasons[k].get(reason):
        hit = waited_on(code, k, classes, loop_ranges, size)
        cls = PRODUCER_CLASS[_instr(code[hit[0]])[0]] if hit else "not found"
        split[reason][cls] += reasons[k][reason]
        waits.setdefault(k, {})[reason] = {"pc": hit[0] * size, "sass": code[hit[0]].strip(), "register": f"R{hit[1]}", "class": cls, "hops": hit[2]} if hit else {"class": cls}
  by_reason = collections.Counter()
  for c in reasons: by_reason.update(c)
  executed = [sum(l["executed"][k] for l in launches) / len(launches) for k in range(n)] if all(l["executed"] for l in launches) else None
  return {"schema": STALL_LINES_SCHEMA, "kernel": first["kernel"], "launches": len(launches), "samples": total, "loops": [list(x) for x in loop_ranges],
          "producer_rule": "nearest earlier writer of a source register in code order, wrapping once around the line's loop",
          "by_reason": {r: v / total for r, v in by_reason.most_common()},
          "scoreboard_split": {r: {c: {"samples": v, "share_of_reason": v / sum(cs.values()), "share_of_all": v / total} for c, v in cs.most_common()} for r, cs in split.items()},
          "lines": [{"pc": k * size, "sass": code[k].strip(), "executed": executed[k] if executed else None, "samples": samples[k], "share": samples[k] / total,
                     "in_loop": any(a <= k * size < b for a, b in loop_ranges), "reasons": {r: v / samples[k] for r, v in reasons[k].most_common(3)} if samples[k] else {},
                     "waits_on": waits.get(k, {})} for k in sorted(range(n), key=lambda k: -samples[k])[:top]]}


def stall_line_text(doc:Mapping[str, Any]) -> list[str]:
  """A stall_lines record as lines: reasons, the scoreboard split by producer class, then the top lines (L: in a loop)."""
  out = [f"{doc['kernel'][:90]}: {doc['launches']} launches, {doc['samples']:.0f} warp-stall samples; " + ", ".join(f"{r} {v:.0%}" for r, v in list(doc["by_reason"].items())[:6])]
  for r, cs in doc["scoreboard_split"].items():
    if cs: out.append(f"  {r} by producer ({doc['producer_rule']}): " + ", ".join(f"{c} {v['share_of_reason']:.0%} ({v['share_of_all']:.1%} of all)" for c, v in cs.items()))
  for x in doc["lines"]:
    w = "; ".join(f"{r} on " + (f"{v['pc']:#06x} {v['sass'][:44]} ({v['class']}, {v['register']}" + (f", via {v['hops']} ALU" if v["hops"] else "") + ")" if "pc" in v else v["class"]) for r, v in x["waits_on"].items())
    out.append(f"  {x['pc']:#06x} {x['share']:6.1%} {'L' if x['in_loop'] else ' '} {x['sass'][:52]:52s} | " + ", ".join(f"{r} {v:.0%}" for r, v in x["reasons"].items())
               + (f" | {w}" if w else "") + ("" if x["executed"] is None else f" | executed {x['executed']:.3g}"))
  return out


# ---- per-line memory census: which global loads a kernel runs a loop trip, and how wide each is -----------------
# The source page carries per SASS line its executed count (warp level), address space, access operation, and L1 tag
# requests / L2 theoretical sectors of a global access (no per-line L1 hit: that is the kernel's). Read off it: sectors a
# request (1.0 = every lane of the warp reads one 32-B sector: a warp-uniform address), executed a trip of the innermost
# loop that holds the line (the trips: its back-edge branch's executed count), the address's base register and offset,
# and whether the loop writes that base (not written: the address does not change from trip to trip).

MEMORY_LINES_SCHEMA = "boltbeam.memory_lines.v1"
_ADDR = re.compile(r"\[(U?R\d+)(\.64)?(?:\s*([+-])\s*(0x[0-9a-fA-F]+))?\]\s*;?\s*$")


def pdl_facts(code:Sequence[str], ops:Mapping[str, Sequence[str]]) -> dict[str, Any]:
  """Where a kernel keeps the PDL protocol in its SASS (instructions in order; ops: data/counter_registry.json kernel_diff.pdl):
  the wait's and the trigger's index, the first global load's and the first EXIT's, and the global loads issued before the
  wait and before the trigger. None where the kernel has no such instruction."""
  op = lambda c: (c.split()[1] if c.startswith("@") and len(c.split()) > 1 else (c.split() or [""])[0])   # noqa: E731 (a predicate first)
  find = lambda kind: next((i for i, c in enumerate(code) if op(c).split(".")[0] in ops[kind]), None)   # noqa: E731
  loads = [i for i, c in enumerate(code) if op(c).split(".")[0] in ops["global_load"]]
  wait, trig = find("wait"), find("trigger")
  bulk = [i for i,c in enumerate(code) if any(op(c)==p or op(c).startswith(p+".") for p in ops.get("bulk_read_prefix",()))]
  return {"instructions": len(code), "wait": wait, "trigger": trig, "first_global_load": loads[0] if loads else None, "exit": find("exit"), "global_loads": len(loads),
          "global_loads_before_wait": None if wait is None else sum(i < wait for i in loads),
          "bulk_read_sites": len(bulk), "bulk_read_sites_before_wait": None if wait is None else sum(i<wait for i in bulk),
          "global_loads_before_trigger": None if trig is None else sum(i < trig for i in loads),
          "trigger_before_wait": None if wait is None or trig is None else trig < wait, "uses_pdl": wait is not None,
          "load_bytes_before_wait": None if wait is None else sorted({_bits(op(code[i])) // 8 for i in loads if i < wait})}


def _bits(opcode:str) -> int:
  """A global load's width in bits from its SASS suffixes: LDG.E.128 -> 128, LDG.E.64 -> 64, LDG.E.U16 -> 16, LDG.E -> 32."""
  return next((int(m.group(1)) for x in opcode.split(".")[1:] if (m := re.fullmatch(r"[US]?(\d+)", x))), 32)


def source_pdl(source_text:str, part:str, ops:Mapping[str, Sequence[str]]) -> dict[str, Any]:
  """pdl_facts of the kernel whose name holds `part` in an ncu source export (its first launch's code)."""
  launch = _source_launches(source_text, part)[0]
  return {"kernel": launch["kernel"], **pdl_facts(launch["code"], ops)}


def _executed_loads(code, size, executed, launches, wait):
  """Mean warp instruction executions at load PCs. A PC before the wait is a static region, not a timing claim."""
  census = load_census([{"pc": i * size, "text": text} for i, text in enumerate(code)])
  by_path = collections.Counter()
  early = 0 if wait is not None else None
  for row in census["loads"]:
    count = executed[row["site"]]
    by_path[f'{row["from"]}->{row["to"]}'] += count
    if wait is not None and row["site"] < wait and row["from"] == "global":
      early += count
  return {"unit": "warp instructions per launch", "launches": launches, "by_path": dict(by_path),
          "global_before_first_wait_pc": early,
          "unclassified": [{"pc": x["pc"], "opcode": x["opcode"], "executed": executed[x["site"]]}
                           for x in census["unclassified_memory_sites"]]}


def memory_lines(source_text:str, part:str, uniform:float = 1.05, *, pdl=None) -> dict[str, Any]:
  """One binary, launches averaged. Compare loop trips, addresses and warp-level load executions."""
  launches = _source_launches(source_text, part)
  first, size = launches[0], launches[0]["size"]
  if any(l["memory"] is None or l["executed"] is None for l in launches):
    raise ValueError(f"{part!r}: the source page has no per-line memory columns or executed counts (collect with ncu-collect --source-counters)")
  code, n = first["code"], len(first["code"])
  mean = lambda k, f: sum(f(l, k) for l in launches) / len(launches)   # noqa: E731
  executed = [mean(k, lambda l, k: l["executed"][k] or 0.0) for k in range(n)]
  edges = [(t, pc) for pc, t in first["branches"] if 0 <= t < pc]   # back edges: a loop [t, pc]
  loops = [{"lo": t, "hi": pc + size, "trips": executed[pc // size]} for t, pc in sorted(set(edges))]
  out = []
  for k in range(n):
    space, op = first["memory"][k][0], first["memory"][k][1]
    if space != "Global" or op != "Load":
      continue
    req, sec = mean(k, lambda l, k: nc._f(l["memory"][k][3]) or 0.0), mean(k, lambda l, k: nc._f(l["memory"][k][4]) or 0.0)
    pc, root, mods, _ = k * size, *_instr(code[k])
    loop = min((x for x in loops if x["lo"] <= pc < x["hi"]), key=lambda x: x["hi"] - x["lo"], default=None)
    m = _ADDR.search(code[k])
    base, body = m[1] if m else None, range(loop["lo"] // size, loop["hi"] // size) if loop else range(0)
    if base:
      n = int(base.lstrip("UR"))
      regs = {n, n + 1} if m[2] else {n}
      writes = (lambda t: _writes(t)) if base[0] == "R" else (lambda t: {int(x[1]) for x in re.finditer(r"^\s*(?:@\S+\s+)?\S+\s+UR(\d+)\b", t)})   # noqa: E731
    written = None if not loop or not base else any(regs & writes(code[j]) for j in body)
    out.append({"pc": pc, "sass": code[k].strip(), "op": ".".join([root, *mods]), "access_bits": nc._f(first["memory"][k][2], None), "executed": executed[k],
                "requests": req, "sectors": sec, "sectors_per_request": sec / req if req else None, "uniform": bool(req) and sec / req <= uniform,
                "loop": [loop["lo"], loop["hi"]] if loop else None, "per_trip": executed[k] / loop["trips"] if loop and loop["trips"] else None,
                "base": base, "offset": (-1 if m[3] == "-" else 1) * int(m[4], 16) if m and m[4] else 0, "base_written_in_loop": written})
  wait = pdl_facts(code, pdl)["wait"] if pdl else None
  return {"executed_loads": _executed_loads(code, size, executed, len(launches), wait),
          "schema": MEMORY_LINES_SCHEMA, "kernel": first["kernel"], "launches": len(launches), "loops": loops, "lines": out}


def _signature(x:Mapping[str, Any]) -> tuple:
  """Two kernels on one window run different trip counts (chunk sizes, splits): a load is matched by what it does a trip."""
  return (x["op"], x["access_bits"], x["uniform"], round(x["per_trip"], 2) if x["per_trip"] is not None else float(f"{x['executed']:.3g}"))


def line_diff(reference:Mapping[str, Any], ours:Mapping[str, Any]) -> dict[str, Any]:
  """The loop-body global loads one kernel runs and the other does not, matched by (opcode, access width, uniform, executed
  a trip): each side's extra lines grouped into runs by loop, base register and executed count (offsets, stride,
  sectors a request, executed a trip, whether the loop writes the base: an address recomputed each trip can still be the
  same address, so that is context, not a class)."""
  def body(doc): return [x for x in doc["lines"] if x["loop"]]
  def extra(mine, other):
    left = collections.Counter(_signature(x) for x in body(other))
    got = []
    for x in body(mine):
      if left[_signature(x)]: left[_signature(x)] -= 1
      else: got.append(x)
    runs = {}
    for x in got: runs.setdefault((tuple(x["loop"]), x["base"], float(f"{x['executed']:.3g}")), []).append(x)
    out = []
    for (loop, base, _), xs in runs.items():
      offs = sorted(x["offset"] for x in xs)
      steps = {b - a for a, b in zip(offs, offs[1:])}
      req, sec = sum(x["requests"] for x in xs), sum(x["sectors"] for x in xs)
      trips = sorted(x["per_trip"] for x in xs if x["per_trip"] is not None)
      out.append({"loop": list(loop), "base": base, "lines": len(xs), "pcs": [x["pc"] for x in xs], "ops": sorted({x["op"] for x in xs}), "offsets": offs,
                  "stride": steps.pop() if len(steps) == 1 else None, "executed": sum(x["executed"] for x in xs), "requests": req, "sectors": sec,
                  "sectors_per_request": sec / req if req else None, "uniform": all(x["uniform"] for x in xs), "per_trip": trips[len(trips) // 2] if trips else None,
                  "base_written_in_loop": None if any(x["base_written_in_loop"] is None for x in xs) else any(x["base_written_in_loop"] for x in xs)})
    return sorted(out, key=lambda r: -r["executed"])
  return {"rule": "loop-body global loads matched by (opcode, access width, uniform, executed a trip); the rest of each side grouped by loop, base register and executed count",
          "executed_loads": {"reference": reference.get("executed_loads"), "ours": ours.get("executed_loads")},
          "ours_extra": extra(ours, reference), "reference_extra": extra(reference, ours)}


def _validate_sites(sites:Sequence[Mapping[str, Any]]) -> list[int]:
  if any(not isinstance(s, Mapping) or not isinstance(s.get("text"), str) for s in sites):
    raise ValueError("SASS census requires addressed instruction text")
  pcs = [s.get("pc") for s in sites]
  if any(type(x) is not int or x < 0 for x in pcs) or pcs != sorted(set(pcs)):
    raise ValueError("SASS census requires unique increasing byte PCs for one symbol/profile")
  return pcs


def load_census(sites:Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  """Static compiled instruction sites, never executed counts, traffic, pipeline depth or operand reuse."""
  pcs = _validate_sites(sites)
  decoded = [_instr(s["text"]) for s in sites]
  loads, dependencies, barriers, branches, unknown = [], [], [], [], []
  kinds = {"LDG": ("global", "register"), "LDS": ("shared", "register"), "LDL": ("local", "register"),
           "LDC": ("constant", "register"), "LDCU": ("constant", "register"), "ULDC": ("constant", "register"),
           "LD": ("generic", "register"), "LDGSTS": ("global", "shared"), "LDSM": ("shared", "matrix registers")}
  for i, (s, (root, mods, operands)) in enumerate(zip(sites, decoded)):
    row = {"site": i, "pc": s["pc"], "opcode": ".".join([root, *mods]), "text": s["text"]}
    if root in ("LDGDEPBAR", "DEPBAR"):
      row.update(kind="commit" if root == "LDGDEPBAR" else "dependency_wait", operands=operands)
      if root == "DEPBAR":
        row["threshold"] = int(operands[-1], 0) if operands and re.fullmatch(r"0x[0-9a-fA-F]+|\d+", operands[-1]) else None
      dependencies.append(row)
    elif root in ("BAR", "WARPSYNC", "BSYNC", "BSSY", "MEMBAR"):
      barriers.append({**row, "operands": operands})
    elif root in kinds:
      explicit = {int(m.group(1)) for x in mods if (m := re.fullmatch(r"[US]?(\d+)", x))}
      width = None
      if root != "LDSM" and len(explicit) <= 1 and (not explicit or explicit <= {8, 16, 32, 64, 128}):
        width = _bits(row["opcode"]) // 8 if explicit or root != "LDGSTS" else None
      origin, destination = kinds[root]
      loads.append({**row, "from": origin, "to": destination, "width_bytes": width,
                    "width_evidence": "explicit opcode suffix" if width is not None and explicit else
                     "scalar opcode default32 bits" if width is not None else "not inferred for matrix/unspecified/unsupported width",
                    "operands": operands})
    elif root.startswith(("LD", "ULD", "UTMA", "UBLKCP")):
      unknown.append(row)
    if root == "BRA":
      target = next((int(o, 16) for o in reversed(operands) if re.fullmatch(r"0x[0-9a-fA-F]+", o)), None)
      if target is not None and target < s["pc"]:
        first = pcs.index(target) if target in pcs else None
        branches.append({"branch_site": i, "branch_pc": s["pc"], "target_pc": target, "first_site": first,
                         "opcode_sites": dict(collections.Counter(r for r, _, _ in decoded[first:i + 1])) if first is not None else None,
                         "load_sites": [x["site"] for x in loads if first is not None and first <= x["site"] <= i],
                         "dependency_sites": [x["site"] for x in dependencies if first is not None and first <= x["site"] <= i],
                         "meaning": "static backward-branch address window; not a proven natural loop or runtime trip count"})
  grouped = collections.Counter((x["from"], x["to"], x["width_bytes"]) for x in loads)
  counts = [{"from": a, "to": z, "width_bytes": w, "sites": n} for (a, z, w), n in
            sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1], -1 if x[0][2] is None else x[0][2]))]
  return {"schema": "boltbeam.sass_load_census.v1", "scope": "static instruction sites in one exact symbol/profile",
          "instruction_sites": len(sites), "load_counts": counts, "loads": loads, "async_dependencies": dependencies,
          "barriers": barriers, "backward_branch_windows": branches, "unclassified_memory_sites": unknown,
          "unproven": {"stage_depth": "dependency thresholds alone do not prove buffer rotation or prologue/drain",
                       "tile_sharing": "requires traced writer/reader lane and address relationships",
                       "operand_identity": "address space alone does not identify weights, activations or buffer ownership",
                       "empty_work_skip": "requires the predicate's meaning and bypassed-work proof",
                       "dynamic_shared_bytes": "requires an exact matched measured launch",
                       "runtime_frequency_or_bytes": "static sites are not executed instructions or traffic"}}


def arithmetic_census(sites:Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  """Compiled arithmetic boundaries and conservative basic-block register flow, never tensor identities or axes."""
  _validate_sites(sites)
  decoded = [_instr(s["text"]) for s in sites]
  indices = {s["pc"]: i for i, s in enumerate(sites)}
  control = {"BRA", "BRX", "JMP", "JMX", "CALL", "RET", "EXIT", "BSSY", "BSYNC"}
  leaders = {0}
  indirect = any(root in {"BRX", "JMX"} for root, _, _ in decoded)
  for i, (root, _, operands) in enumerate(decoded):
    if root in control:
      leaders.add(i + 1)
      for operand in operands:
        if re.fullmatch(r"0x[0-9a-fA-F]+", operand) and int(operand, 16) in indices:
          leaders.add(indices[int(operand, 16)])
  forms = {"FFMA": ("fma", 32, 1), "FMUL": ("mul", 32, 1), "FADD": ("add", 32, 1),
           "UFFMA": ("fma", 32, 1), "UFMUL": ("mul", 32, 1), "UFADD": ("add", 32, 1),
           "DFMA": ("fma", 64, 1), "DMUL": ("mul", 64, 1), "DADD": ("add", 64, 1),
           "HFMA2": ("fma", 16, 2), "HMUL2": ("mul", 16, 2), "HADD2": ("add", 16, 2)}
  conversions = {"F2F", "F2FP", "F2I", "I2F", "I2I"}
  definitions, facts, unknown, barriers, block = {}, [], [], [], 0
  # Only explicit known destination footprints may preserve other register definitions.
  scalar_writers = {"MOV", "UMOV", "MUFU", "S2R", "S2UR", "LEA", "ULEA", "IADD", "IADD3", "UIADD3",
                    "IMAD", "UIMAD", "IMNMX", "FMNMX", "FSEL", "SEL", "LOP", "LOP3", "ULOP3", "SHF", "USHF",
                    "PRMT", "SHFL", "SGXT", "POPC", "FLO", "BREV", "MATCH", "REDUX", "LD", "LDG", "LDL", "LDS", "LDC", "ULDC", "LDCU"}
  no_gpr_write = control | {"NOP", "YIELD", "BAR", "MEMBAR", "WARPSYNC", "DEPBAR", "LDGDEPBAR", "ISETP", "FSETP", "PSETP", "UISETP", "PLOP3"}
  whole = lambda text: re.fullmatch(r"(U?R\d+)(?:\.reuse)?", text)   # no lane/expression inference
  for i, (site, (root, mods, operands)) in enumerate(zip(sites, decoded)):
    if i in leaders: definitions, block = {}, i
    predicated = site["text"].lstrip().startswith("@")
    args = operands[1:] if operands else []
    kind, bits, lanes = forms.get(root, ("conversion", None, None))
    flow = []
    for operand in args:
      reg = whole(operand)
      source = definitions.get(reg.group(1)) if reg else None
      entry = {"operand": operand, "register": reg.group(1) if reg else None}
      if source and source.get("definite"):
        entry["producer"] = {k: source[k] for k in ("site", "pc", "opcode", "kind")}
        entry["producer"]["scalar_arithmetic_proven"] = source.get("safe", False)
        if source.get("via"): entry["producer"]["via"] = source["via"]
      else:
        entry["unknown"] = source.get("reason", "opaque definition") if source else "basic-block input or unsupported lane/expression"
      flow.append(entry)
    arithmetic = root in forms or root in conversions
    expected = 3 if kind == "fma" else 2 if kind in ("mul", "add") else None
    safe = not indirect and arithmetic and bits == 32 and lanes == 1 and not predicated and operands and whole(operands[0]) is not None and len(args) == expected and not any(re.search(r"\.H[01]", x) for x in args)
    if arithmetic:
      qualifiers = [x for x in mods if re.fullmatch(r"(?:BF|F|S|U)\d+", x)]
      record = {"site": i, "pc": site["pc"], "block_first_site": block, "opcode": ".".join([root, *mods]),
                "text": site["text"], "destination": operands[0] if operands else None, "kind": kind, "value_bits": bits, "lanes": lanes,
                "format_qualifiers": qualifiers, "round_qualifiers": [x for x in mods if x in {"RN", "RZ", "RM", "RP", "RNI", "RZI", "RMI", "RPI", "TRUNC"}],
                "ftz_qualifier": "FTZ" in mods, "predicated": predicated, "inputs": flow,
                "boundary": "fused multiply-add instruction" if kind == "fma" else "separate instruction result",
                "dataflow": "whole-register scalar32 in one basic block" if safe else "unproven: indirect control/predicate/width/lane/conversion"}
      if safe and expected is not None and len(args) == expected:
        candidates = [flow[2]] if kind == "fma" else flow if kind == "add" else []
        product = [x for x in candidates if (x.get("producer") or {}).get("kind") == "mul" and x["producer"].get("scalar_arithmetic_proven")]
        if product:
          record["rounded_mul_addend" if kind == "fma" else "separate_mul_then_add"] = [
            {"register": x["register"], "multiply": x["producer"], "consumer_pc": site["pc"],
             "meaning": "prior multiply instruction result is this add operand; no tensor identity inferred"} for x in product]
      facts.append(record)
    elif root.startswith(("FFMA", "FMUL", "FADD", "HFMA", "HMUL", "HADD", "DFMA", "DMUL", "DADD", "F2", "I2F")):
      unknown.append({"site": i, "pc": site["pc"], "text": site["text"], "reason": "unsupported arithmetic encoding; no width/boundary inferred"})
    # Unknown footprints can clobber more than the textual first register (texture/matrix/opaque ops).
    known_write = root in forms or root in scalar_writers
    if not known_write and root not in no_gpr_write and not root.startswith(("STG", "STS", "STL")):
      definitions.clear()
      barriers.append({"site": i, "pc": site["pc"], "text": site["text"], "reason": "unknown register-write footprint; prior provenance refused"})
    destinations = {f"R{r}" for r in _writes(site["text"])} if known_write else set()
    dest = operands[1] if len(operands) > 1 and re.fullmatch(r"U?P[T0-6]", operands[0]) else operands[0] if operands else ""
    width = None  # unsupported destination classification cannot inherit the preceding instruction width
    base = re.match(r"(U?R)(\d+)", dest)
    if base and known_write:
      width = 2 if bits == 64 or "64" in mods or "WIDE" in mods else 4 if "128" in mods else 1
      destinations.update(f"{base[1]}{int(base[2])+j}" for j in range(width))
    for destination in destinations:
      definitions[destination] = {"site": i, "pc": site["pc"], "opcode": root, "kind": kind if arithmetic else root,
                                  "safe": bool(safe), "definite": bool(not indirect and not predicated and width == 1 and whole(dest)),
                                  "reason": "predicated write" if predicated else "opaque/partial/wide definition"}
    # Pure same-bank MOV aliases preserve a previously proven scalar result, bounded to avoid graph expansion.
    if root in ("MOV", "UMOV") and not predicated and len(operands) == 2 and whole(operands[0]) and whole(operands[1]):
      destination, source = whole(operands[0])[1], whole(operands[1])[1]
      prior = flow[0].get("producer") if flow else None
      if prior and destination.startswith("UR") == source.startswith("UR") and len(prior.get("via", [])) < 8:
        definitions[destination] = {**prior, "safe": prior["scalar_arithmetic_proven"], "definite": True,
                                    "via": [*prior.get("via", []), {"site": i, "pc": site["pc"]}]}
  return {"schema": "boltbeam.sass_arithmetic_census.v1", "scope": "static instruction boundaries and same-basic-block register provenance",
          "instructions": facts, "unclassified_arithmetic_sites": unknown, "provenance_barriers": barriers,
          "unproven": {"semantic_operand_identity": "registers are not old/incoming/alpha/beta or tensor identities",
                       "implicit_round_mode": "only encoded round qualifiers are reported; no default inferred",
                       "joins_predicates_lanes": "no cross-block phi, predicate equivalence, lane or reduction-order inference",
                       "indirect_control": "unresolved BRX/JMX disables arithmetic provenance for this symbol" if indirect else "no BRX/JMX sites",
                       "numeric_generator_axes": "facts do not select an arithmetic generator policy",
                       "runtime_or_equality": "static code is not executed frequency or numerical/device equality"}}
