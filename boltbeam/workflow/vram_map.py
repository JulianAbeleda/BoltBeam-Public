"""The GPU memory map of a server at depth: what holds the device's memory at the lowest free point of a replayed session.

    boltbeam vram-map --out DIR --server-argv 'VAR=value ... SERVER ARGS' --session S.json [--turns A-B] [--history recorded]
    boltbeam vram-map --probe DIR            (the map of a load-probe folder already run: its record and server.log)
    boltbeam vram-map --compare A B          (two maps: the per-row difference B - A)

The run is load-probe's (collectors/load_probe.run: one fresh server, session-ab's player over the turns, count-only, the
driver's memory sampled every 0.25 s), with the engine's buffer-size log level forced on and the logging-only switches
of the engine's row set. Engine-blind: every log pattern, group name and buffer-name rule is the engine's row
(data/engine_adapters.json <engine>.vram_map); this module only sums.

Measured (driver): free before the start, at ready, after each turn (its lowest), the lowest with its turn. The server's
memory at the lowest = free before - lowest free (other programs held what they held before the start).
Itemized (the engine's own lines): one row per (row, context[, key]). A buffer re-reserved keeps its largest size
(held: largest); a re-reserve line whose size equals one an earlier context logged is that context's (lines do not name
their context), any other line goes to the context whose model loaded last, or to `runtime` after ready. Rows on the
host (a buffer name that is not a device's, or `on: host`) are listed apart and never summed into the device.
Unexplained = server's memory - sum of device rows: its own row, never absorbed. The engine's free-memory lines (and the
driver's readings at ready and at the lowest) cut the account into phases, each with its drop, its itemized rows and
its own unexplained part, so a remainder is placed in time (runtime start, a model's load, after load, the session).
What no line itemizes is the row's `unlogged` list, said beside the remainder.

compare: B - A per row, sorted by size, rows on one side only named; refused when the two maps are of different models,
draft models or contexts (a difference there is the setup's, not the build's)."""
from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Callable

from boltbeam.core.refused import Refused, owner_rows

FILE, TEXT = "vram_map.json", "vram_map.txt"
SCHEMA = "boltbeam.vram_map.v1"
ADAPTERS = pathlib.Path(__file__).resolve().parents[1] / "data" / "engine_adapters.json"
SAME = 0.015  # MiB: two logged sizes this close are the same buffer re-reserved (the lines print two decimals; 1137.91 and 1137.92 are one buffer rounded twice, prose-J2OFF)


class NotMapped(RuntimeError):
  """The server did not load or did not finish the session: no map (the CLI's exit 2)."""


def row_of(engine:str) -> dict[str, Any]:
  got = (owner_rows(ADAPTERS)["engines"].get(engine) or {}).get("vram_map")
  if not got:
    raise Refused(f"vram-map: no vram_map row for engine {engine} in data/engine_adapters.json")
  return got


def _ctx_name(spec:dict[str, Any], k:int) -> str:
  names = spec.get("contexts") or []
  return names[k] if k < len(names) else f"model {k + 1}"


def itemize(log:str, spec:dict[str, Any]) -> dict[str, Any]:
  """The engine's lines as items: {items: [{row, group, context, key, on, mib, lines, detail}], free: [checkpoints],
  ready_line, runtime_free: [the engine's own free readings at run time], lines}."""
  lines = log.splitlines()
  seg, dev = re.compile(spec["segment"]), re.compile(spec["device"])
  ready = re.compile(spec["ready"]) if spec.get("ready") else None
  rows = [(r, re.compile(r["line"]), re.compile(r["detail"]) if r.get("detail") else None) for r in spec["rows"]]
  frees = [(f, re.compile(f["line"])) for f in spec.get("free_lines") or []]
  rt = re.compile(spec["runtime_free"]) if spec.get("runtime_free") else None
  k, ready_line, items, seen, checkpoints, runtime_free, pending, ambiguous, bufs = -1, None, {}, {}, [], [], [], [], set()
  for n, ln in enumerate(lines, 1):
    if seg.search(ln):
      k += 1
    if ready is not None and ready_line is None and ready.search(ln):
      ready_line = n
    for f, pat in frees:
      if ready_line is None and (m := pat.search(ln)):
        checkpoints.append({"line": n, "free_mib": float(m["free"]), "at": f"{f['at']}" + (f" ({_ctx_name(spec, k)})" if k >= 0 else ""), **({"total_mib": float(m["total"])} if "total" in m.groupdict() and m["total"] else {})})
    if rt is not None and (m := rt.search(ln)):
      runtime_free.append({"line": n, "free_mib": float(m["free"])})
    for r, pat, det in rows:
      if (m := pat.search(ln)) is None:
        continue
      g = m.groupdict()
      on = r.get("on") or ("device" if g.get("buf") and dev.search(g["buf"]) else "host")
      if r.get("sum"):
        key = (r["row"], "all", None, None)
        it = items.setdefault(key, {"row": r["row"], "group": r["group"], "context": "all", "key": None, "on": on, "mib": 0.0, "lines": [], "parts": []})
        it["mib"] = round(it["mib"] - float(g[r["sum"]]), 3)   # a delta of free memory: memory taken is its negative
        it["lines"].append(n)
        it["parts"].append([n, -float(g[r["sum"]])])   # each delta in its own phase
        continue
      if on == "device" and g.get("buf"):
        bufs.add(g["buf"])
      mib = float(g["mib"]) * (int(g["n"]) if g.get("n") else 1)
      ctx = "runtime" if ready_line is not None else _ctx_name(spec, max(k, 0))
      held = r.get("held") == "largest" or g.get("key") is not None
      if r.get("held") == "largest":   # a re-reserve of a buffer an earlier context logged at this size is that context's
        match = [c for (row, c, buf), sizes in seen.items() if row == r["row"] and buf == g.get("buf") and any(abs(mib - x) <= SAME for x in sizes)]
        if match:
          ctx = match[-1]
        elif (r["row"], ctx, g.get("buf")) in seen or (ctx == "runtime" and any(row == r["row"] and buf == g.get("buf") for (row, _c, buf) in seen)):
          ambiguous.append({"row": r["row"], "line": n, "mib": mib, "booked_to": ctx})   # a new size the line does not name a context for
        seen.setdefault((r["row"], ctx, g.get("buf")), []).append(mib)
      key = (r["row"], ctx, g.get("key"), g.get("buf"))
      it = items.get(key)
      if it is None:
        it = items[key] = {"row": r["row"], "group": r["group"], "context": ctx, "key": g.get("key"), "on": on, "buf": g.get("buf"), "mib": mib, "lines": [n]}
        if det is not None:
          pending.append((it, det, n))
      else:   # held: the buffer re-reserved keeps its largest size; otherwise each line is a buffer of its own (an iSWA model's two KV caches)
        it["lines"].append(n)
        it["mib"] = max(it["mib"], mib) if held else it["mib"] + mib
    for p in list(pending):   # a row's detail is the first matching line after it (the KV type, the recurrent copies)
      if p[2] < n and (m := p[1].search(ln)):
        p[0]["detail"] = m["type"]
        pending.remove(p)
  if len(bufs) > 1:   # the driver readings are one card's; a sum over cards would not be its account
    raise Refused(f"vram-map: the log names {len(bufs)} devices ({', '.join(sorted(bufs))}): the map accounts one device; run it on one")
  return {"items": list(items.values()), "free": checkpoints, "ready_line": ready_line, "runtime_free": runtime_free, "lines": len(lines),
          "ambiguous": ambiguous}


def identity(argv:list[str], spec:dict[str, Any]) -> dict[str, Any]:
  from boltbeam.collectors.replay import flag_value
  import os
  got = {k: flag_value([str(a) for a in argv], tuple(v)) for k, v in (spec.get("identity") or {}).items()}
  return {k: os.path.expanduser(v) if isinstance(v, str) else v for k, v in got.items()}   # ~/x and /home/u/x are one file


REQUIRED = ("model", "context")   # a map whose argv does not name these (model from the environment or a hub id) cannot be told apart


def _r(x:float | None) -> float | None:
  return round(x, 1) if x is not None else None


def account(probe:dict[str, Any], log:str, spec:dict[str, Any]) -> dict[str, Any]:
  """The map of one load-probe record and its server log (module docstring)."""
  got = itemize(log, spec)
  before, low, ready = probe.get("free_before_mib"), probe.get("free_min_after_ready_mib"), probe.get("free_ready_mib")
  if before is None or low is None:
    raise Refused("vram-map: the probe has no driver reading before the start or after ready (no GPU telemetry)")
  turns = probe.get("turns_free") or []
  at = min((t for t in turns if t.get("free_low_mib") is not None), key=lambda t: t["free_low_mib"], default=None)
  used = before - low
  dev = [i for i in got["items"] if i["on"] == "device"]
  host = [i for i in got["items"] if i["on"] != "device"]
  summed = sum(i["mib"] for i in dev)
  # phases: the driver's free before the start, the engine's free lines during load, the driver's at ready, the lowest
  cuts = [{"line": 0, "free_mib": before, "at": "before the start (driver)"}, *got["free"],
          {"line": got["ready_line"] or got["lines"], "free_mib": ready, "at": "ready (driver)"},
          {"line": got["lines"] + 1, "free_mib": low, "at": "the session's lowest (driver)"}]
  cuts = [c for c in cuts if c["free_mib"] is not None]
  phases = []
  for a, b in zip(cuts, cuts[1:]):
    parts = [(i, x) for i in dev for ln, x in (i.get("parts") or [[i["lines"][0], i["mib"]]]) if a["line"] < ln <= b["line"]]
    inside = [i for i, _ in parts]
    drop, held = a["free_mib"] - b["free_mib"], sum(x for _, x in parts)
    phases.append({"from": a["at"], "to": b["at"], "drop_mib": _r(drop), "itemized_mib": _r(held), "unexplained_mib": _r(drop - held),
                   "rows": sorted({f"{i['row']} ({i['context']})" for i in inside})})
  return {"schema": SCHEMA, "name": probe.get("name"), "engine": probe.get("engine"), "identity": identity(probe.get("argv") or [], spec), "span": probe.get("turns"),
          "binary": probe.get("binary"), "env": probe.get("env"), "total_mib": probe.get("memory_total_mib"),
          "free": {"before_mib": before, "ready_mib": ready, "lowest_mib": low, "lowest_turn": at["i"] if at else None,
                   "lowest_turn_prompt_tokens": at["prompt_tokens"] if at else None, "lowest_turn_mib": at["free_low_mib"] if at else None,
                   "label": "measured (driver); lowest_turn is the turn with the lowest per-turn reading (lowest_turn_mib), lowest_mib also covers warm-up and the settle after the last turn"},
          "turns": turns, "server_mib": {"value": _r(used), "label": "derived", "formula": "free before the start - lowest free after ready"},
          "rows": sorted([{**i, "mib": _r(i["mib"])} for i in dev], key=lambda i: -i["mib"]),
          "itemized_mib": _r(summed), "ambiguous_reserves": got["ambiguous"],
          "unexplained": {"mib": _r(used - summed), "label": "derived", "formula": "server_mib - sum of device rows",
                          "not_itemized_by_any_line": spec.get("unlogged") or []},
          "phases": phases, "host_rows": sorted([{**i, "mib": _r(i["mib"])} for i in host], key=lambda i: -i["mib"]),
          "engine_free_lowest_mib": min((f["free_mib"] for f in got["runtime_free"]), default=None),
          "processes": probe.get("processes"), "log_lines": got["lines"]}


def _key(r:dict[str, Any]) -> str:
  return f"{r['group']} / {r['row']} [{r['context']}{'/' + str(r['key']) if r.get('key') is not None else ''}]" + \
    (f" {r['buf']}" if r.get("on") != "device" and r.get("buf") else "") + (f" {r['detail']}" if r.get("detail") else "")


def compare(a:dict[str, Any], b:dict[str, Any]) -> dict[str, Any]:
  """B - A per row (device rows, the unexplained total and each phase's unexplained part), largest first; refused when
  the two maps' models, draft models, contexts or turn spans differ, or either does not name its model or context."""
  import os
  for m in (a, b):
    if missing := [k for k in REQUIRED if not (m.get("identity") or {}).get(k)]:
      raise Refused(f"vram-map --compare: map {m.get('name')} does not name its {', '.join(missing)} on the command line: the two setups cannot be told apart")
  if (a.get("span") or None) != (b.get("span") or None):   # lowest free and the server's MiB grow with depth: one span or no comparison
    raise Refused(f"vram-map --compare: the maps cover different turns ({a.get('span')} vs {b.get('span')}): the lowest is the depth's, not the build's")
  for k in sorted(set(a.get("identity") or {}) | set(b.get("identity") or {})):
    norm = lambda v: os.path.expanduser(v) if isinstance(v, str) else v   # maps written before identity() expanded ~
    if norm((a.get("identity") or {}).get(k)) != norm((b.get("identity") or {}).get(k)):
      raise Refused(f"vram-map --compare: the maps differ in {k} ({(a.get('identity') or {}).get(k)} vs {(b.get('identity') or {}).get(k)}): "
                    "a difference there is the setup's, not the build's")
  def flat(m):
    out = {f"{r['group']} / {r['row']} [{r['context']}{'/' + str(r['key']) if r.get('key') is not None else ''}]" + (f" {r['buf']}" if r.get("buf") else ""): r for r in m["rows"]}
    out["unexplained / total"] = {"mib": m["unexplained"]["mib"]}
    for p in m["phases"]:
      out[f"unexplained / phase {p['from']} -> {p['to']}"] = {"mib": p["unexplained_mib"]}
    return out
  fa, fb = flat(a), flat(b)
  rows = []
  for k in sorted(set(fa) | set(fb)):
    va, vb = (fa.get(k) or {}).get("mib"), (fb.get(k) or {}).get("mib")
    rows.append({"row": k, "a_mib": va, "b_mib": vb, "diff_mib": _r((vb or 0.0) - (va or 0.0)),
                 "only": "a" if k not in fb else "b" if k not in fa else None,
                 "detail": [(fa.get(k) or {}).get("detail"), (fb.get(k) or {}).get("detail")]})
  rows.sort(key=lambda r: -abs(r["diff_mib"] or 0.0))
  return {"schema": SCHEMA + ".compare", "a": a["name"], "b": b["name"], "identity": a.get("identity"),
          "free_lowest_mib": [a["free"]["lowest_mib"], b["free"]["lowest_mib"]], "lowest_turn": [a["free"]["lowest_turn"], b["free"]["lowest_turn"]],
          "lowest_turn_mib": [a["free"].get("lowest_turn_mib"), b["free"].get("lowest_turn_mib")],
          "server_mib": [a["server_mib"]["value"], b["server_mib"]["value"]], "server_diff_mib": _r(b["server_mib"]["value"] - a["server_mib"]["value"]),
          "unexplained_mib": [a["unexplained"]["mib"], b["unexplained"]["mib"]], "rows": rows}


def lines(m:dict[str, Any]) -> list[str]:
  """The map as text (FILE's twin)."""
  f = m["free"]
  out = [f"vram-map {m['name']}: total {m['total_mib']} MiB; free before {f['before_mib']}, at ready {f['ready_mib']}, "
         f"lowest {f['lowest_mib']} (lowest per turn {f['lowest_turn_mib']} at turn {f['lowest_turn']}, {f['lowest_turn_prompt_tokens']} prompt tokens); server {m['server_mib']['value']} MiB",
         f"{'MiB':>10}  device row [context]"]
  out += [f"{r['mib']:>10.1f}  {_key(r)}" for r in m["rows"]]
  out += [f"  re-reserve at a new size, context not named in the line (booked to {a['booked_to']}; the holding may be max, not sum): line {a['line']}, {a['mib']} MiB"
          for a in m.get("ambiguous_reserves") or []]
  out += [f"{m['itemized_mib']:>10.1f}  itemized", f"{m['unexplained']['mib']:>10.1f}  UNEXPLAINED (server - itemized)", "phases (drop = itemized + unexplained):"]
  out += [f"  {p['from']} -> {p['to']}: drop {p['drop_mib']}, itemized {p['itemized_mib']}, unexplained {p['unexplained_mib']}" for p in m["phases"]]
  out += ["not itemized by any engine line:"] + [f"  {u['what']}: {u['missing']}" for u in m["unexplained"]["not_itemized_by_any_line"]]
  if m["host_rows"]:
    out += ["host rows (not device memory):"] + [f"{r['mib']:>10.1f}  {_key(r)}" for r in m["host_rows"]]
  if m.get("processes"):
    out += ["driver per-process memory after the last turn:"] + [f"  {p['name']} pid {p['pid']}: {p['memory_mib']} MiB{' (the server)' if p.get('server') else ''}" for p in m["processes"]]
  if m["turns"]:
    out += ["turn  prompt_tokens  free_low_mib"] + [f"{t['i']:>4}  {t['prompt_tokens']!s:>13}  {t['free_low_mib']!s:>12}" for t in m["turns"]]
  return out


def compare_lines(c:dict[str, Any], top:int | None = None) -> list[str]:
  out = [f"vram-map compare: A {c['a']} vs B {c['b']}; lowest free {c['free_lowest_mib'][0]} (per turn {c['lowest_turn_mib'][0]} at turn {c['lowest_turn'][0]}) vs "
         f"{c['free_lowest_mib'][1]} (per turn {c['lowest_turn_mib'][1]} at turn {c['lowest_turn'][1]}); server {c['server_mib'][0]} vs {c['server_mib'][1]} MiB (B - A {c['server_diff_mib']:+.1f}); "
         f"unexplained {c['unexplained_mib'][0]} vs {c['unexplained_mib'][1]}", f"{'B - A':>9} {'A':>10} {'B':>10}  row"]
  for r in c["rows"][:top]:
    side = " (A only)" if r["only"] == "a" else " (B only)" if r["only"] == "b" else ""
    out.append(f"{r['diff_mib']:>+9.1f} {r['a_mib']!s:>10} {r['b_mib']!s:>10}  {r['row']}{side}")
  return out


def write(out:pathlib.Path, m:dict[str, Any], text:list[str]) -> None:
  out.mkdir(parents=True, exist_ok=True)
  (out / FILE).write_text(json.dumps(m, indent=1) + "\n")
  (out / TEXT).write_text("\n".join(text) + "\n")


def from_probe(folder:str, engine:str | None = None) -> dict[str, Any]:  # engine None: the probe's own
  """The map of a load-probe folder (its record and server.log)."""
  from boltbeam.collectors.load_probe import FILE as PROBE
  d = pathlib.Path(folder).expanduser()
  probe = json.loads((d / PROBE).read_text())
  log = pathlib.Path(probe.get("log") or d / "server.log")
  log = log if log.is_file() else d / "server.log"
  if not (engine or probe.get("engine")):
    raise Refused(f"vram-map: {d} names no engine: pass --engine")
  return account(probe, log.read_text(errors="replace"), row_of(engine or probe["engine"]))


def log_argv(engine:str) -> list[str]:
  """The log flags the map runs with: the engine's buffer-size level (its probe_log row), whatever the command sets."""
  got = ((owner_rows(ADAPTERS)["engines"].get(engine) or {}).get("probe_log") or {}).get("argv")
  if not got:
    raise Refused(f"vram-map: engine {engine} has no probe_log row: its log carries no buffer sizes")
  return list(got)


def run(*, out:str, server_argv:str, session:str, turns:str | None = None, history:str = "recorded", engine:str = "llama.cpp",
        timeout_s:float = 600.0, name:str | None = None, say:Callable[[str], None] = print, probe_run:Callable[..., dict] | None = None) -> dict[str, Any]:
  """One server over the session (load_probe.run, the engine's log level forced on, its logging-only switches set), then its map."""
  from boltbeam.collectors import load_probe
  from boltbeam.collectors import session_ab as sab
  spec = row_of(engine)
  turns = turns or f"1-{len(sab.read_session(session, history)[0]['turns'])}"   # every turn by default (load-probe's own default is 3)
  env = " ".join(f"{k}={v}" for k, v in (spec.get("env") or {}).items())
  rec = (probe_run or load_probe.run)(out=out, server_argv=f"{env} {server_argv}".strip(), engine=engine, session=session, turns=turns,
                                      history=history, timeout_s=timeout_s, name=name, say=say, log_argv=log_argv(engine))
  if not rec.get("loaded") or not rec.get("session"):
    raise NotMapped(f"vram-map: the server {'did not load' if not rec.get('loaded') else 'did not finish the session'}: {rec.get('failure')}")
  m = from_probe(out, engine)
  write(pathlib.Path(out).expanduser(), m, lines(m))
  return m
