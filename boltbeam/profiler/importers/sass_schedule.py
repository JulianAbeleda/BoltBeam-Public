"""Static data-movement evidence from one exact addressed SASS symbol."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import collections
from collections import Counter
import re

from boltbeam.profiler.importers.ncu_source import _bits, _instr, arithmetic_census, load_census
from boltbeam.core.refused import owner_import   # owner tooling (exp only), refused by name where absent


def scalar_fma_recurrences(arithmetic):
  """Identify where a proven earlier FMA feeds another FMA with a rounded product."""
  instructions = {row["pc"]: row for row in arithmetic["instructions"]}
  for consumer in instructions.values():
    addends = consumer.get("rounded_mul_addend", [])
    if len(addends) != 1:
      continue
    product = instructions[addends[0]["multiply"]["pc"]]
    for mode, inputs in (("rounded_product", product["inputs"]), ("fused_product", consumer["inputs"][:2])):
      for value in inputs:
        producer = value.get("producer", {})
        if producer.get("kind") != "fma" or not producer.get("scalar_arithmetic_proven"):
          continue
        prior = instructions.get(producer["pc"])
        if not prior or not prior.get("rounded_mul_addend"):
          continue
        # The arithmetic census already closes provenance at block boundaries and clobbers.
        yield {"mode": mode, "prior_fma_pc": prior["pc"], "rounded_multiply_pc": product["pc"],
               "consumer_fma_pc": consumer["pc"]}


def rsqrt_mean_orders(sites, arithmetic):
  """Follow each RSQ to a scalar multiply by RCP and an add. No tensor identity inferred."""
  from boltbeam.profiler.importers.ncu_source import _writes
  ops = {item["site"]:item for item in arithmetic["instructions"]}
  code = [_instr(s["text"]) for s in sites]
  targets = {int(x,16) for root,_,args in code if root in ("BRA","BRX","JMP","JMX","CALL","BSSY")
             for x in args if re.fullmatch(r"0x[0-9a-fA-F]+",x)}
  def mean(i,reg):
    if not re.fullmatch(r"R[0-9]+",reg): return
    for j in range(i-1,-1,-1):
      if sites[j+1]["pc"] in targets: return
      root,_,_ = code[j]
      if int(reg[1:]) in _writes(sites[j]["text"]): break
      if root not in ("LDC","LDG","IMAD","NOP","STL","MOV","UMOV","IADD3") and not (
          root=="EXIT" and sites[j]["text"].lstrip().startswith("@")): return
    else: return
    op = ops.get(j,{})
    if op.get("destination")!=reg or op["opcode"] not in ("FFMA.FTZ","FADD.FTZ") or not op["dataflow"].startswith("whole-register"): return
    fused = op["kind"]=="fma"
    if not fused:
      if len(op.get("separate_mul_then_add",[]))!=1: return
      op = ops[op["separate_mul_then_add"][0]["multiply"]["site"]]
      if op["opcode"]!="FMUL.FTZ": return
    if sum(code[p["site"]][:2]==("MUFU",["RCP"]) for x in op["inputs"][:2] if (p:=x.get("producer")))==1:
      return "fma_reciprocal" if fused else "mul_add"
  return [mean(i,args[1]) or "unknown" for i,(op,mods,args) in enumerate(code)
          if op=="MUFU" and mods==["RSQ"] and len(args)==2]


def instruction_structure(sites, census, arithmetic=None, schedule=None):
  """Count and order compiled instruction sites without inferring execution or store destinations."""
  decoded = [_instr(row["text"]) for row in sites]
  stores, barriers, shuffles = {}, Counter(), Counter()
  loads = {row["site"]: f'{row["from"]}->{row["to"]}:{row["width_bytes"]}' for row in census["loads"]}
  for i, (op, mods, _) in enumerate(decoded):
    opcode = ".".join([op, *mods])
    if op == "BAR":
      barriers[opcode] += 1
    elif op == "SHFL":
      shuffles[opcode] += 1
    elif op in ("ST", "STG", "STS", "STL"):
      width = _bits(opcode)
      stores[i] = f"{op}:{width // 8 if width in (8, 16, 32, 64, 128) else None}"
  waits = [i for i, (op, _, _) in enumerate(decoded) if op == "ACQBULK"]
  triggers = [i for i, (op, _, _) in enumerate(decoded) if op == "PREEXIT"]
  first_wait = waits[0] if waits else None
  loops = [
    [kind for i in range(row["first_site"], row["branch_site"] + 1)
     for kind in (loads.get(i), stores.get(i)) if kind is not None]
    for row in census["backward_branch_windows"] if row["first_site"] is not None
  ]
  arithmetic = arithmetic if arithmetic is not None else arithmetic_census(sites)
  ops = arithmetic["instructions"]
  windows = (schedule if schedule is not None else load_schedule(sites, census))["matrix_backedge_windows"]
  products = Counter(f'{op["opcode"]}.operand_{i + 1}:{source["opcode"]}'
                     for op in ops if op["kind"] in ("add", "fma") and op["dataflow"].startswith("whole-register")
                     for i, operand in enumerate(op["inputs"])
                     if (source := operand.get("producer")) and source["kind"] == "mul" and source["scalar_arithmetic_proven"])
  return {
    **({"rsqrt_mean_orders":orders} if (orders:=rsqrt_mean_orders(sites,arithmetic)) else {}),
    "arithmetic_instruction_sites": dict(Counter(op["opcode"] for op in ops)),
    "rounded_product_operand_sites": dict(products),
    "scalar_fma_recurrence_modes": sorted({x["mode"] for x in scalar_fma_recurrences(arithmetic)}),
    "matrix_loop_staging_sites": [
      {"async_copies": len(w["async_copy_pcs"]), "shared_reads": len(w["shared_read_pcs"]),
       "cta_barriers": len(w["cta_barrier_pcs"]), "commits": len(w["commits"]),
       "wait_thresholds": [threshold for _, threshold in w["waits"]]} for w in windows
    ],
    "barrier_instruction_sites": dict(barriers),
    "shuffle_instruction_sites": dict(shuffles),
    "store_instruction_order": list(stores.values()),
    "loop_memory_instruction_order": loops,
    "load_instruction_widths": census["load_counts"],
    "prewait_load_instruction_widths": dict(Counter(kind for i, kind in loads.items()
                                                    if first_wait is not None and i < first_wait)),
    "programmatic_wait_present": first_wait is not None,
    "trigger_instructions_after_wait": [i - first_wait for i in triggers]
                                       if first_wait is not None else None,
  }


def parameter_structure(abi):
  """Keep the verified parameter block size and slot layout, without assigning types or values."""
  return {"kernel_parameter_bytes": abi["bank_bytes"], "kernel_parameter_layout": abi["parameters"]} if abi else {}


def structural_differences(reference, candidate):
  """Name every differing compiled fact without assigning an unsupported generator axis."""
  return {name: {"hand": reference.get(name), "generated": candidate.get(name)}
          for name in sorted(reference.keys() | candidate.keys()) if name not in reference or name not in candidate or reference[name] != candidate[name]}


def compiled_rung1(hand, generated):
  """The structural part of rung one only. Never certify launch safety or performance."""
  missing = [side for side, facts in (("hand", hand), ("generated", generated)) if not isinstance(facts, dict) or not facts]
  diff = {} if missing else structural_differences(hand, generated)
  return {"structural_differences": diff, "compiled_rung1": {
    "status": "fail" if missing or diff else "match", "missing_structure": missing, "unresolved_facts": sorted(diff)}}


def load_schedule(sites, census=None):
  """Expose the instruction evidence without promoting it to generator axes."""
  census = load_census(sites) if census is None else census
  pcs = {row["pc"] for row in sites}
  decoded = [_instr(row["text"]) for row in sites]
  matrix_pcs = [row["pc"] for row, (op, _, _) in zip(sites, decoded) if op.endswith("MMA")]
  async_pcs = [row["pc"] for row in census["loads"] if row["from"] == "global" and row["to"] == "shared"]
  shared_pcs = [row["pc"] for row in census["loads"] if row["from"] == "shared"]
  deps = census["async_dependencies"]
  cta_pcs = [row["pc"] for row in census["barriers"] if row["opcode"].startswith("BAR.SYNC")]

  def matrix_span(start, stop):
    return matrix_pcs[bisect_left(matrix_pcs, start):bisect_left(matrix_pcs, stop)]

  windows = []
  for window in census["backward_branch_windows"]:
    start, stop = window["target_pc"], window["branch_pc"]
    matrix = matrix_span(start, stop)
    if window["first_site"] is None or not matrix:
      continue
    windows.append({"start_pc": start, "backedge_pc": stop, "matrix_instruction_sites": len(matrix),
                    "async_copy_pcs": async_pcs[bisect_left(async_pcs, start):bisect_right(async_pcs, stop)],
                    "shared_read_pcs": shared_pcs[bisect_left(shared_pcs, start):bisect_right(shared_pcs, stop)],
                    "cta_barrier_pcs": cta_pcs[bisect_left(cta_pcs, start):bisect_right(cta_pcs, stop)],
                    "commits": [row["pc"] for row in deps if start <= row["pc"] <= stop and row["kind"] == "commit"],
                    "waits": [[row["pc"], row["threshold"]] for row in deps
                              if start <= row["pc"] <= stop and row["kind"] == "dependency_wait"]})

  bypasses, guarded_exits = [], []
  for site, (op, mods, operands) in zip(sites, decoded):
    pc, text = site["pc"], site["text"].strip()
    guard = text.split()[0] if text.startswith("@") else None
    if op == "EXIT" and guard and matrix_pcs and pc < matrix_pcs[-1]:
      guarded_exits.append({"pc": pc, "guard": guard})
    if op != "BRA" or not operands or not re.fullmatch(r"0x[0-9a-fA-F]+", operands[-1]):
      continue
    if guard is None and "U" in mods and len(operands) == 2 and re.fullmatch(r"!?UP\d+", operands[0]):
      guard = operands[0]
    target = int(operands[-1], 16)
    if not guard or target <= pc or target not in pcs:
      continue
    matrix = matrix_span(pc, target)
    if matrix:
      bypasses.append({"branch_pc": pc, "target_pc": target, "guard": guard,
                       "matrix_pcs_bypassed_by_taken_edge": matrix})

  return {"schema": "boltbeam.sass_load_schedule.v1",
          "scope": "static addressed sites and direct edges; no reachability or execution claim",
          "global_load_widths": [row for row in census["load_counts"] if row["from"] == "global"],
          "matrix_backedge_windows": windows, "forward_matrix_bypasses": bypasses,
          "guarded_exits_before_later_matrix_sites": guarded_exits,
          "dependencies_outside_matrix_windows": [row for row in deps
                                                  if not any(w["start_pc"] <= row["pc"] <= w["backedge_pc"] for w in windows)],
          "unproven": dict(census["unproven"])}


COMPILED_CENSUS_SCHEMA = "boltbeam.compiled_load_census.v1"


def compare_censuses(reference, candidate):
  """Compare exact binary/profile instruction evidence before device timing."""
  from pathlib import Path
  compiled_load_census = owner_import("boltbeam.workflow.hand_extract", "compiled_load_census")

  def side(receipt):
    if receipt.get("schema") != COMPILED_CENSUS_SCHEMA:
      raise ValueError("data movement comparison requires two compiled load census receipts")
    actual = compiled_load_census(Path(receipt["binary"]), receipt["symbol"], receipt["profile"], abi="parameter_abi" in receipt)
    for key in ("binary_sha256", "sass_sha256", "sites_sha256", "parameter_abi", "identical_addressed_copies"):
      if receipt.get(key) != actual.get(key):
        raise ValueError(f"compiled load receipt {key} changed for {receipt['symbol']}")
    schedule, census = actual["load_schedule"], actual["census"]
    waits = [row["pc"] for row in actual["sites"] if _instr(row["text"])[0] == "ACQBULK"]
    compiled = {k: actual[k] for k in ("binary", "binary_sha256", "symbol", "profile", "sass_sha256", "sites_sha256")}
    if "identical_addressed_copies" in actual:
      compiled["identical_addressed_copies"] = actual["identical_addressed_copies"]
    return {
      "compiled": compiled,
      "load_widths": schedule["global_load_widths"],
      "instruction_structure": {**instruction_structure(actual["sites"], census, actual["arithmetic"], schedule),
                                **parameter_structure(actual.get("parameter_abi"))},
      "matrix_windows": schedule["matrix_backedge_windows"],
      "scalar_fma_recurrences": list(scalar_fma_recurrences(actual["arithmetic"])),
      "guarded_matrix_bypasses": schedule["forward_matrix_bypasses"],
      "pre_wait": {
        "wait_pcs": waits,
        "global_load_sites_before_first_wait": [r["pc"] for r in census["loads"]
                                                 if waits and r["pc"] < waits[0] and r["from"] in ("global", "generic")],
        "scope": "static sites before first wait; operand roles and path execution require separate proof",
      },
      "unproven": schedule["unproven"],
    }

  hand, generated = side(reference), side(candidate)
  return {"schema": "boltbeam.compiled_movement_comparison.v1",
          "scope": "static instruction evidence; no claim about dynamic reuse, traffic, or timing",
          "reference": hand, "candidate": generated,
          **compiled_rung1(hand["instruction_structure"], generated["instruction_structure"])}


def thread_bytes_in_flight(census):
  """A thread's global-load bytes in flight (static estimate): max(the backward-branch window with the most global or generic
  load bytes, its cp.async bytes x (1 + its DEPBAR.LE SB0 threshold); the loads outside every window). `unread`: what the
  census cannot size (TMA / bulk loads, an unresolved window)."""
  def width(x):   # the census sizes widths up to 128 bits; a 256-bit load is 32 B; none stated: 4 B
    return x["width_bytes"] or (32 if ".256" in x["opcode"] else 4)
  loads = {x["site"]: x for x in census["loads"] if x["from"] in ("global", "generic")
           and not (x["opcode"].startswith("LD.") and re.search(r"\.(S|SHARED)(\.|$)", x["opcode"][2:]))}   # generic LD .S: shared
  waits = {x["site"]: x.get("threshold") or 0 for x in census["async_dependencies"] if x["kind"] == "dependency_wait"
           and x["operands"][:1] == ["SB0"] and not x["text"].lstrip().startswith("@")}
  windows, inside = [], set()
  for w in census["backward_branch_windows"]:
    if w["first_site"] is None: continue
    inside.update(range(w["first_site"], w["branch_site"] + 1))
    stages = 1 + max((waits[s] for s in w["dependency_sites"] if s in waits), default=0)
    windows.append({"loop": [hex(w["target_pc"]), hex(w["branch_pc"])],
                    "bytes": sum(width(loads[s]) * (stages if loads[s]["opcode"].startswith("LDGSTS") else 1) for s in w["load_sites"] if s in loads)})
  outside = sum(width(x) for s, x in loads.items() if s not in inside)
  best = max(windows, key=lambda b: b["bytes"], default=None)
  # the load width the bytes travel at (R8): over the loop that streams the most bytes, else the whole kernel, each global load
  # instruction once (a cp.async counted once, not per stage); byte-weighted: sum(w^2) / sum(w), the width of the average byte
  best_w = next((w for w in census["backward_branch_windows"] if best and w["first_site"] is not None and [hex(w["target_pc"]), hex(w["branch_pc"])] == best["loop"]), None)
  sites = [s for s in best_w["load_sites"] if s in loads] if best_w and best["bytes"] else list(loads)
  ws = [width(loads[s]) for s in sites]
  load_width = {"scope": "loop " + "-".join(best["loop"]) if best_w and best["bytes"] else "kernel", "instructions": len(ws), "bytes": sum(ws),
                "bytes_a_load": round(sum(x * x for x in ws) / sum(ws), 3) if ws else None,
                "widths": dict(sorted(collections.Counter(ws).items()))}
  unread = ("TMA / bulk copies (their bytes are not in the instruction)" if any(x["opcode"].startswith(("UTMALDG", "UBLKCP", "UTMAPF")) for x in census["unclassified_memory_sites"])
            else "branches whose targets did not resolve" if any(w["first_site"] is None for w in census["backward_branch_windows"]) else None)
  return {"bytes_a_thread": max(outside, best["bytes"] if best else 0), "loop": best, "outside_loops": outside, "unread": unread, "load_width": load_width}
