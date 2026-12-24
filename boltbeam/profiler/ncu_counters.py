"""Nsight Compute kernel counters: one collector for any target command, one importer, one evidence schema.

BoltBeam owns NCU measurement. A compiler only has to produce something ncu can see:
  * a program that launches its kernels through the CUDA driver (tinygrad: the DEV=CUDA proxy of its NV routes, or
    ``collectors/cubin_launch.py`` replaying a ``tinygrad.nv_cubin_capture.v1`` cubin + launch spec), or
  * a reference program (vLLM / cuBLAS ``F.linear``).
``ncu_command`` builds the one ncu command line (sections, cache and clock control, the memory-capped sudo scope --
a root profiler once OOM-crashed the dev box); ``export_raw_csv`` exports ``--page raw``; ``import_raw_csv`` parses it
into ``boltbeam.ncu_kernel_counters.v1`` rows labelled with the (role, M) each kernel belongs to, from the NVTX
push/pop range (``role/M``) or from the target's ``SHAPE role M kernels`` stdout lines, and marks each shape's GEMM
kernel.  Parsing is pure and CPU-testable.  ``to_hw_trace`` feeds the rows to the kernel-evidence adapters.

The column mapping was first written for the 2026-09-26 Nemotron kernel audit (tinygrad-arkey
docs/nemotron-vllm-parity/bench/audit/ncu_kernel_counters.py, schema ``tinygrad.nv_ncu_kernel_counters.v1``); that
schema is accepted by ``load_counters`` so the committed audit evidence imports unchanged.
"""
from __future__ import annotations

import csv, io, json, pathlib, re, subprocess, sys
from typing import Any, Iterable, Mapping, Sequence

from boltbeam.vocab import SCHEMA_HW_TRACE

SCHEMA = "boltbeam.ncu_kernel_counters.v1"
LEGACY_SCHEMAS = ("tinygrad.nv_ncu_kernel_counters.v1",)
NCU_SECTIONS = ("SpeedOfLight", "LaunchStats", "Occupancy", "WarpStateStats", "MemoryWorkloadAnalysis",
                "ComputeWorkloadAnalysis", "InstructionStats")
SIDES = ("ours", "reference")
_SIDE_ALIASES = {"tinygrad": "ours", "ours": "ours", "reference": "reference"}


# ---- collection ---------------------------------------------------------------------------------------------------

# ncu's default --clock-control base locks the GPU at its base clock for every profiled kernel: every duration it
# reports is then slower than the clock the engine runs at. BoltBeam compares ncu's times with its own and with the
# engine's token, so every ncu command it builds runs at the free clock. Not a parameter: there is no caller for which
# locked clocks are right.
CLOCK_CONTROL = "none"
PASS_SH = 'n=$(($(cat "$0" 2>/dev/null || echo 0) + 1)); echo $n > "$0"; for a; do shift; set -- "$@" "$(printf %s "$a" | sed "s/{pass}/$n/g")"; done; exec "$@"'   # application replay: one pass
MEM_MAX = "20G"   # host memory cap of ncu, its target and what it starts: ncu-collect --mem-max's default, and the collectors' that run ncu


def mem_bytes(mem_max:str) -> int:
  """A cap as ncu-collect --mem-max takes it ("20G": K/M/G/T binary, or bytes) in bytes."""
  return int(float(mem_max[:-1]) * 1024 ** (" KMGT".index(mem_max[-1].upper()))) if mem_max[-1].upper() in "KMGT" else int(mem_max)


def user_scope(mem_max:str, cgroup:str | None=None, root:str="/sys/fs/cgroup") -> list[str]:
  """The capped scope of the user's systemd manager for a command (no root, no swap). A new scope is a sibling of the
  caller's, not its child, so it would leave a cap the caller runs under (memcap, 2026-11-29 review: 600M allocated past an
  outer 256M): its cap is the least of mem_max and every finite memory.max above the caller, and it goes in the caller's slice."""
  parts = (cgroup if cgroup is not None else pathlib.Path("/proc/self/cgroup").read_text().strip().rsplit("::", 1)[-1]).strip("/").split("/")
  cap = mem_bytes(mem_max)
  for i in range(1, len(parts) + 1):
    limit = pathlib.Path(root, *parts[:i], "memory.max")
    if limit.exists() and (v := limit.read_text().strip()) != "max": cap = min(cap, int(v))
  slices = [x for x in parts[:-1] if x.endswith(".slice") and not x.startswith("user")]
  return ["systemd-run", "--user", "--scope", "-q", "--collect", *([f"--slice={slices[-1]}"] if slices else []), "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0"]


CACHE_CONTROLS = ("all", "none")   # ncu --cache-control


def ncu_command(target_cmd:Sequence[str], *, out:str, ncu:str="ncu", sections:Iterable[str]=NCU_SECTIONS,
                metrics:Iterable[str]=(), cache_control:str="all", profile_from_start:str="off", nvtx:bool=False,
                kernel_name:str | None=None, launch_count:int | None=None, sudo_mem_max:str | None=None, user_mem_max:str | None=None,
                env:Mapping[str, str] | None=None, replay_mode:str | None=None, launch_skip:int | None=None, kernel_name_base:str | None=None, job_mem_max:str | None=None,
                per_config:bool=False) -> list[str]:
  """The one ncu argv BoltBeam builds, for one target command, always at the free clock (CLOCK_CONTROL); with
  ``sudo_mem_max`` wrapped in a memory-capped root scope, with ``user_mem_max`` in one of the user's systemd manager (no root, no swap), job_mem_max: capped."""
  if cache_control not in CACHE_CONTROLS: raise ValueError(f"cache_control must be one of {CACHE_CONTROLS}, not {cache_control!r}")
  cmd = [ncu, "--profile-from-start", profile_from_start, "--target-processes", "all"]
  for section in sections: cmd += ["--section", section]
  if metrics: cmd += ["--metrics", ",".join(metrics)]
  if nvtx: cmd.append("--nvtx")
  if per_config:
    if not kernel_name or not launch_count or replay_mode!="application": raise ValueError("configuration sampling requires application replay, kernel filter and count")
    import shlex
    # Tracking ldd itself adds the profiler's own dependencies to the engine receipt check.
    # Keep verification uninstrumented and direct all kernel profiling to the server.
    program=pathlib.Path(shlex.split(target_cmd[target_cmd.index("--server-argv")+1])[0]).name
    if not re.fullmatch(r"[\w.-]+",program): raise ValueError("family profiling needs explicit server executable")
    cmd+=["--target-processes-filter","exclude-tree:ldd,"+program,
          "--filter-mode","per-launch-config","--graph-profiling","node"]
  elif "region-time" in target_cmd and "--captured-reference" in target_cmd:
    cmd+=["--target-processes-filter","exclude-tree:ldd"]
  if kernel_name: cmd += (["--kernel-name-base", kernel_name_base] if kernel_name_base else []) + ["--kernel-name", kernel_name]
  if launch_skip is not None: cmd += ["--launch-skip", str(launch_skip)]
  if launch_count is not None: cmd += ["--launch-count", str(launch_count)]
  if replay_mode: cmd += ["--replay-mode", replay_mode]
  cmd += ["--cache-control", cache_control, "--clock-control", CLOCK_CONTROL, "-f", "-o", str(out), *target_cmd]
  return capped(cmd, sudo_mem_max=sudo_mem_max, user_mem_max=user_mem_max, job_mem_max=job_mem_max, env=env)


def _counters(metrics:Sequence[str], source_counters:bool, with_sections:bool = False) -> dict[str, Any]:
  """ncu_command's counter arguments: the sections, or these metrics alone (with the time), or both (with_sections: one
  record holds the sections' census and stalls and the metrics' absolute counters); SourceCounters added to any."""
  src = ("SourceCounters",) if source_counters else ()
  if not metrics: return {"sections": (*NCU_SECTIONS, *src)}
  return {"sections": (*(NCU_SECTIONS if with_sections else ()), *src), "metrics": list(dict.fromkeys(["gpu__time_duration.sum", *metrics]))}


def capped(cmd:Sequence[str], *, sudo_mem_max:str | None=None, user_mem_max:str | None=None, job_mem_max:str | None=None, env:Mapping[str, str] | None=None) -> list[str]:
  """An ncu argv in its memory-capped scope: root's (sudo_mem_max) or the user's (user_mem_max, user_scope); job_mem_max: the
  caller runs it through runtime/bounded_job.run at limit=mem_bytes(job_mem_max), whose system service is the cap (a scope
  made here would leave that service's cgroup), so no scope is added. ncu's kernel replay saves device memory to host RAM
  (2026-11-29: an uncapped run, the host's OOM killer), so exactly one cap, or refused."""
  if (n := sum(map(bool, (sudo_mem_max, user_mem_max, job_mem_max)))) != 1: raise ValueError(f"ncu: {'one memory cap' if n else 'no memory cap'}, sudo_mem_max, user_mem_max or job_mem_max (ncu-collect --mem-max, default {MEM_MAX})")
  scope, args = ["sudo", "systemd-run", "--scope", "-q", "-p", f"MemoryMax={sudo_mem_max}"] if sudo_mem_max else user_scope(str(user_mem_max)) if user_mem_max else [], [f"{k}={v}" for k, v in (env or {}).items()]
  return [*scope, "env", *args, *cmd] if scope or args else list(cmd)


def cap_failure(code:int, cap:str | None, log:Any) -> str:
  """An ncu run that exited non-zero, its cap named: the scope's memory limit may have killed it."""
  return f"ncu, or the scope that caps it, exited {code} (memory cap {cap}; a kill at the cap is in journalctl -k); see {log}"


def export_raw_csv(report:str | pathlib.Path, *, ncu:str="ncu", instances:bool=False) -> str:
  """The raw page.  Scalars come from the plain export (instance exports round them); ``instances`` adds per-instance
  values, which carry the per-opcode SASS census (sass__inst_executed_per_opcode)."""
  extra = ["--print-metric-instances", "details"] if instances else []
  return subprocess.run([ncu, "--import", str(report), "--page", "raw", "--csv", *extra], check=True, capture_output=True, text=True).stdout


def family_pass(counter,argv):
  """Number application replays directly in session-ab so the profiler never interposes a shell on the verifier."""
  path=pathlib.Path(counter)
  if path.suffix!=".passes" or argv.count("--out")!=1 or "--count-only" not in argv or "{pass}" not in argv[argv.index("--out")+1]:
    raise ValueError("family pass requires a numbered count-only session")
  if path.is_symlink(): raise ValueError("refuse symlink for pass counter")
  with path.open("a+") as f:
    f.seek(0)
    lines=f.read().splitlines()
    if lines!=[str(i+1) for i in range(len(lines))]: raise ValueError("unexpected family pass ledger")
    n=str(len(lines)+1)
    cmd=[arg.replace("{pass}",n) for arg in argv]
    if pathlib.Path(cmd[cmd.index("--out")+1]).exists(): raise ValueError("family pass output already exists")
    f.write(n+"\n")
  return cmd


def collect(target_cmd:Sequence[str], *, out:str | pathlib.Path, side:str, ncu:str="ncu", sudo_mem_max:str | None=MEM_MAX,
            env:Mapping[str, str] | None=None, nvtx:bool=False, owner:str | None="ubuntu:ubuntu", kernel_name:str | None=None,
            launch_skip:int | None=None, launch_count:int | None=None, kernel_name_base:str | None=None, from_start:bool=False,
            metrics:Sequence[str]=(), user_mem_max:str | None=None, allow_replay:bool=False, replay_mode:str | None=None,
            source_counters:bool=False, with_sections:bool=False, per_config:bool=False, cache_control:str="all") -> dict[str, Any]:
  """Profile ``target_cmd`` under ncu, export and import: returns the counters document (and writes the raw CSV and
  target stdout next to the report). kernel_name (matched on kernel_name_base: function, demangled or mangled, ncu's names),
  launch_skip / launch_count: ncu's own filters (one kernel instantiation at one depth), counted across every process ncu
  follows, not per server (measured: a count reached in the first server never profiles the second). from_start: profile from the first
  launch (a target that never calls cudaProfilerStart, such as an engine server), else from the target's own start call.
  metrics: these counters instead of the sections, so one pass can hold them (a kernel replay saves and restores device
  memory, which fails in an engine that fills the card); each row carries their values under "metrics", and a counter
  neither set holds reads None, not 0. A requested counter the report lacks is named in provenance.missing_metrics and
  on stderr (the CLI then exits 1): ncu drops a name the chip does not have without an error (dram__bytes_read.sum on sm_120).
  from_start under ncu's kernel replay is refused unless allow_replay: on 2026-11-29 a 256k server profiled so grew 28.6 GB of
  shared memory beside its 29 GB card (the sections, uncapped: the host's OOM killer), and 10.8 GB before its 12G cap killed it
  with 22 metrics. replay_mode application relaunches the target a pass instead (a deterministic target). user_mem_max: ncu_command.
  source_counters: ncu's SourceCounters section too (warp-state PC sampling and executed counts per SASS line, beside the
  sections or the metrics); its source page is exported to <report>.source.csv, named in provenance.source_csv (ncu-audit
  --pair --source, ncu-sites --source-csv). with_sections: the sections as well as the metrics (ncu-audit --pair --collect).
  cache_control: ncu's --cache-control. "all" (default) flushes the caches before each profiled launch (a cold, repeatable
  launch); "none" keeps what the target's previous launches left in L2, the only way to see a launch's reuse of data a
  launch before it wrote (12-19: the Q8 attention's in-turn loss vs a fresh f16 copy). Recorded in provenance."""
  if cache_control not in CACHE_CONTROLS: raise ValueError(f"cache_control must be one of {CACHE_CONTROLS}, not {cache_control!r}")
  if from_start and replay_mode != "application" and not allow_replay:
    raise ValueError("from_start under kernel replay saves and restores device memory for each profiled kernel (a target that fills the card fills host memory, metrics or sections); use replay_mode application (the target relaunched a pass), or allow_replay for a target that leaves the card room")
  out = pathlib.Path(out)
  out.parent.mkdir(parents=True, exist_ok=True)   # ncu writes no report into a missing folder
  if why := pass_refusal(target_cmd, replay_mode): raise ValueError(why)
  if per_config:
    index=target_cmd.index("session-ab")+1
    if list(target_cmd[index-3:index])!=["-m","boltbeam.cli","session-ab"] or out.with_suffix(".passes").exists():
      raise ValueError("family sampling needs python -m boltbeam.cli session-ab and a fresh report")
    target_cmd=[*target_cmd[:index],"--ncu-pass-counter",str(out.with_suffix(".passes")),*target_cmd[index:]]
  elif replay_mode == "application": out.with_suffix(".passes").unlink(missing_ok=True); target_cmd = ["sh", "-c", PASS_SH, str(out.with_suffix(".passes")), *target_cmd]   # P1-N2 12-04: pass 2 refused its --out
  cmd = ncu_command(target_cmd, out=str(out), ncu=ncu, nvtx=nvtx, sudo_mem_max=sudo_mem_max, user_mem_max=user_mem_max, env=env, kernel_name=kernel_name,
                    launch_skip=launch_skip, launch_count=launch_count, kernel_name_base=kernel_name_base,
                    profile_from_start="on" if from_start else "off", replay_mode=replay_mode, cache_control=cache_control,
                    per_config=per_config, **_counters(metrics, source_counters, with_sections))
  proc = subprocess.run(cmd, capture_output=True, text=True)
  out.with_suffix(".stdout.log").write_text(proc.stdout); out.with_suffix(".ncu.log").write_text(proc.stderr)
  report = out.with_suffix(".ncu-rep") if out.suffix != ".ncu-rep" else out
  if sudo_mem_max and owner and report.exists(): subprocess.run(["sudo", "chown", owner, str(report)], check=False)
  if proc.returncode: raise RuntimeError(cap_failure(proc.returncode, sudo_mem_max or user_mem_max, out.with_suffix(".ncu.log")))
  raw, instances = export_raw_csv(report, ncu=ncu), export_raw_csv(report, ncu=ncu, instances=True)
  out.with_suffix(".raw.csv").write_text(raw); out.with_suffix(".instances.csv").write_text(instances)
  # SHAPE lines label launches in order, so they count every launch: with a filter, or with none printed (an engine
  # server), the rows stay unlabelled instead of failing the count after the whole profile ran
  picked = kernel_name or launch_skip is not None or launch_count is not None
  labels = None if picked or not _shape_lines(proc.stdout) else proc.stdout
  doc = import_raw_csv(raw, side=side, target_stdout=labels, source_report=str(report), instances_text=instances, metrics=metrics)
  doc["provenance"]["command"] = cmd
  doc["provenance"]["cache_control"] = cache_control
  if source_counters:
    from boltbeam.profiler.importers.ncu_source import export_source_csv
    out.with_suffix(".source.csv").write_text(export_source_csv(report, ncu=ncu)); doc["provenance"]["source_csv"] = str(out.with_suffix(".source.csv"))
  if missing := missing_metrics(raw, metrics):
    doc["provenance"]["missing_metrics"] = missing; print(f"ncu reported no {', '.join(missing)} (not a metric on this chip?)", file=sys.stderr)
  return doc


def _of_metric(column:str, m:str) -> bool:
  """A raw column holds metric m: its name, or (m a base name, no rollup) one of the rollups ncu expands it to."""
  return column == m or ("." not in m and column.startswith(m + "."))


def missing_metrics(raw:str, metrics:Iterable[str]) -> list[str]:
  """The requested counters a raw export has no column for; a regex or breakdown request is not checked, nor a report
  with no profiled launch."""
  rows = list(csv.reader(io.StringIO(raw)))
  if len(rows) < 3: return []
  return [m for m in metrics if ":" not in m and not any(_of_metric(c, m) for c in rows[0])]


# ---- import -------------------------------------------------------------------------------------------------------

_STALL_RE = re.compile(r"smsp__average_warps_issue_stalled_(\w+)_per_issue_active\.ratio")
_TIME_TO_US = {"ns": 1e-3, "us": 1.0, "usecond": 1.0, "msecond": 1e3, "ms": 1e3, "nsecond": 1e-3, "s": 1e6, "second": 1e6}
_BYTES_PER_SEC = {"byte/s": 1.0, "kbyte/s": 1e3, "mbyte/s": 1e6, "gbyte/s": 1e9, "tbyte/s": 1e12}
# ncu's byte prefixes are decimal: cuBLAS's 16896-byte arena reads "16.896 Kbyte/block".
_SHARED_BYTES = {"byte/block": 1.0, "kbyte/block": 1e3, "mbyte/block": 1e6}
_NVTX_COLUMN = "thread Domain:Push/Pop_Range"
_CENSUS = re.compile(r"([A-Z][A-Z0-9_]*):\s*([0-9]+)")
_NVTX_RANGE = re.compile(r":(?P<role>[A-Za-z_]\w*)/(?P<m>\d+):")


def _f(value:Any, default:float | None=0.0) -> float | None:
  """A scalar cell; an instance-exported cell ("158 (0: 158)") contributes its leading aggregate."""
  try: return float(str(value).split(" (", 1)[0].replace(",", ""))
  except (TypeError, ValueError): return default


def _wide_fields() -> None:
  """Let the csv module read ncu's longest cells (a launch's full demangled name and argument list can pass csv's
  128 KiB default): as large as the platform's C long holds (sys.maxsize overflows it on some, e.g. Windows)."""
  limit = sys.maxsize
  while True:
    try:
      csv.field_size_limit(limit)
      return
    except OverflowError:
      limit //= 2


def read_raw_csv(text:str) -> tuple[list[dict[str, str]], dict[str, str]]:
  """``ncu --page raw --csv``: header row, unit row, then one row per profiled kernel launch."""
  _wide_fields()
  rows = list(csv.reader(io.StringIO(text)))
  if len(rows) < 2: raise ValueError("ncu raw CSV needs a header and a unit row")
  header = rows[0]
  return [dict(zip(header, r)) for r in rows[2:] if r], dict(zip(header, rows[1]))


def _scaled(raw:Mapping[str, str], units:Mapping[str, str], column:str, table:Mapping[str, float], what:str,
            absent:float | None=0.0) -> float | None:
  value = _f(raw.get(column))
  unit = (units.get(column) or "").strip().lower()
  if column not in raw: return absent
  if value is None: return 0.0
  if unit not in table: raise ValueError(f"unknown {what} unit {unit!r} for {column}")
  return value * table[unit]


def top_stall_reasons(raw:Mapping[str, str], top:int=3) -> list[dict[str, Any]]:
  """Each stall reason's share (%) of the stalls this kernel reports, largest first."""
  stalls = sorted(((_f(v), m.group(1)) for c, v in raw.items() if (m := _STALL_RE.match(c)) and v not in ("", None)
                   and "selected" not in c), reverse=True)
  total = sum(v for v, _ in stalls) or 1.0
  return [{"reason": name, "pct": round(value / total * 100.0, 3)} for value, name in stalls[:top]]


def parse_kernel_row(raw:Mapping[str, str], units:Mapping[str, str], metrics:Iterable[str]=()) -> dict[str, Any]:
  """One launch. A counter column the report does not hold (a --metrics collection) reads None, never a measured 0."""
  got = lambda c: _f(raw[c]) if c in raw else None
  nvtx = next((v for k, v in raw.items() if k.startswith(_NVTX_COLUMN)), "")
  row = {"kernel": raw.get("Kernel Name"), "grid": raw.get("Grid Size"), "block": raw.get("Block Size"),
         "registers_per_thread": int(_f(raw.get("launch__registers_per_thread")) or 0),
         "static_shared_bytes": _scaled(raw, units, "launch__shared_mem_per_block_static", _SHARED_BYTES, "shared memory"),
         "dynamic_shared_bytes": _scaled(raw, units, "launch__shared_mem_per_block_dynamic", _SHARED_BYTES, "shared memory"),
         "duration_us": _scaled(raw, units, "gpu__time_duration.sum", _TIME_TO_US, "time"),
         "achieved_occupancy_pct": got("sm__warps_active.avg.pct_of_peak_sustained_active"),
         "tensor_pipe_util_pct": got("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
         "dram_throughput_bytes_per_sec": _scaled(raw, units, "dram__bytes.sum.per_second", _BYTES_PER_SEC, "throughput", None),
         "sm_throughput_pct": got("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
         "top_stall_reasons": top_stall_reasons(raw)}
  conflicts = {k: _f(v) for k, v in raw.items() if "bank_conflict" in k.lower() and _f(v, None) is not None}
  if conflicts: row["bank_conflicts"] = conflicts
  if picked := {c: _f(v, None) for c, v in raw.items() if any(_of_metric(c, m) for m in metrics)}: row["metrics"], row["metric_units"] = picked, {c: units.get(c, "") for c in picked}
  census = {op: int(n) for op, n in _CENSUS.findall(raw.get("sass__inst_executed_per_opcode") or "")}
  if census: row["opcode_census"] = census
  if (m := _NVTX_RANGE.search(nvtx)): row["_nvtx"] = (m["role"], int(m["m"]))
  return row


def mark_gemm(group:list[dict[str, Any]]) -> None:
  """In one shape's launches, the longest kernel that uses the tensor pipe (not a split-K reduction) is the GEMM.
  Every launch of that same kernel is GEMM too: a row-chunked op (ours prefill runs a 1024-token piece as 4 launches
  of the 512-row kernel) is one GEMM made of several launches, not one GEMM plus aux."""
  if not group: return
  cands = [r for r in group if "splitKreduce" not in (r["kernel"] or "") and (r["tensor_pipe_util_pct"] or 0) > 0.5]
  gemm = max(cands or group, key=lambda r: r["duration_us"])
  for r in group: r["aux"] = r["kernel"] != gemm["kernel"]


def _shape_lines(stdout:str) -> list[tuple[str, int, int]]:
  return [(p[1], int(p[2]), int(p[3])) for line in stdout.splitlines() if (p := line.split()) and p[0] == "SHAPE" and len(p) == 4]


def import_raw_csv(text:str, *, side:str, target_stdout:str | None=None, source_report:str | None=None,
                   provenance:Mapping[str, Any] | None=None, instances_text:str | None=None, metrics:Iterable[str]=()) -> dict[str, Any]:
  """Raw CSV -> counters document.  Launches are labelled by NVTX range when present, else by the target's
  ``SHAPE role M kernels`` lines (launch order); a mismatch between the two counts is an error."""
  side = _SIDE_ALIASES.get(side, side)
  if side not in SIDES: raise ValueError(f"side must be one of {SIDES}")
  raws, units = read_raw_csv(text)
  if instances_text is not None:   # the per-opcode census, joined by launch ID
    census_by_id = {r.get("ID"): r.get("sass__inst_executed_per_opcode") for r in read_raw_csv(instances_text)[0]}
    raws = [{**r, "sass__inst_executed_per_opcode": census_by_id.get(r.get("ID")) or r.get("sass__inst_executed_per_opcode", "")} for r in raws]
  rows = [parse_kernel_row(r, units, metrics) for r in raws]
  groups: list[list[dict[str, Any]]] = []
  if rows and all("_nvtx" in r for r in rows):
    for r in rows:
      role, m = r.pop("_nvtx")
      if not groups or (groups[-1][0]["role"], groups[-1][0]["m"]) != (role, m): groups.append([])
      groups[-1].append({"side": side, "role": role, "m": m, **r})
  elif target_stdout is not None:
    i = 0
    for role, m, count in _shape_lines(target_stdout):
      groups.append([{"side": side, "role": role, "m": m, **{k: v for k, v in r.items() if k != "_nvtx"}} for r in rows[i:i + count]])
      i += count
    if i != len(rows): raise ValueError(f"SHAPE lines cover {i} launches, the report has {len(rows)}")
  else:
    groups = [[{"side": side, "role": None, "m": None, **{k: v for k, v in r.items() if k != "_nvtx"}}] for r in rows]
  for g in groups: mark_gemm(g)
  first = raws[0] if raws else {}
  prov = {"device_name": first.get("device__attribute_display_name"), "compute_capability": first.get("CC"),
          "cache_control": "all", "clock_control": "none", "source_report": source_report, **dict(provenance or {})}
  return {"schema": SCHEMA, "provenance": prov, "rows": [r for g in groups for r in g]}


def load_counters(doc:Mapping[str, Any]) -> dict[str, Any]:
  """A counters document in this schema, or the audit's legacy tinygrad one (``side`` tinygrad -> ours,
  ``shape`` -> ``m``)."""
  schema = doc.get("schema")
  if schema == SCHEMA: return dict(doc)
  if schema not in LEGACY_SCHEMAS: raise ValueError(f"not an ncu counters document: {schema!r}")
  # That importer scaled shared memory by assumed units (static Kbyte, dynamic byte) where ncu reported static in byte
  # and dynamic in Kbyte; those two fields are dropped rather than carried wrong -- re-import the raw CSV for them.
  rows = []
  for r in doc["rows"]:
    r = dict(r); r["side"] = _SIDE_ALIASES[r["side"]]; r["m"] = r.pop("shape")
    r["static_shared_bytes"] = r["dynamic_shared_bytes"] = None
    rows.append(r)
  return {"schema": SCHEMA, "provenance": {**doc.get("provenance", {}), "imported_from": schema,
          "dropped": ["static_shared_bytes", "dynamic_shared_bytes"]}, "rows": rows}


def to_hw_trace(doc:Mapping[str, Any], *, model_id:str, target_id:str, workload:str, provider_id:str) -> dict[str, Any]:
  """Counters -> ``boltbeam.hw_trace.v1`` kernel rows (so the kernel-evidence adapters can read them)."""
  rows = []
  for r in load_counters(doc)["rows"]:
    counters = {k: float(r[k]) for k in ("achieved_occupancy_pct", "tensor_pipe_util_pct", "sm_throughput_pct") if r.get(k) is not None}
    if r.get("dram_throughput_bytes_per_sec") is not None: counters["dram_bytes_per_sec"] = float(r["dram_throughput_bytes_per_sec"])
    counters.update({f"stall_{s['reason']}_pct": float(s["pct"]) for s in r.get("top_stall_reasons", ())})
    rows.append({"scope": "kernel", "kernel": r["kernel"], "role": r.get("role") or "unknown", "wall_us": float(r["duration_us"]),
                 "calls": 1, "kind": "gemm" if not r.get("aux") else "aux", "counters": counters,
                 "resources": {"registers": r["registers_per_thread"],
                               **({"lds_bytes": r["static_shared_bytes"] + r["dynamic_shared_bytes"]} if r.get("static_shared_bytes") is not None else {})},
                 "sources": {"side": r["side"], "m": r.get("m"), "grid": r.get("grid"), "block": r.get("block")}})
  return {"schema": SCHEMA_HW_TRACE, "model_id": model_id, "target_id": target_id, "workload": workload,
          "provider_id": provider_id, "source_schema": SCHEMA, "trace_source": "ncu_raw_csv", "rows": rows}


# ---- dry run -------------------------------------------------------------------------------------------------------
# ncu says how many passes a counter set takes only when it runs (its stdout: "- N passes" a kernel under kernel replay,
# "Application replay pass N" under application replay), so a dry run takes the count from a prior run of the same
# counters (ncu-collect keeps passes and wall_s in its record's provenance; an older record's count from its stdout log)
# and says unknown otherwise. P1-N2 12-04: application replay relaunched session-ab into the --out pass 1 had filled.

_PASSES = re.compile(r"- (\d+) pass(?:es)?\s*$|Application replay pass (\d+)", re.M)
_FILTERS = ("--kernel-name-base", "--kernel-name", "--launch-skip", "--launch-count", "--replay-mode","--filter-mode","--graph-profiling","--target-processes-filter")


def passes_said(text:str) -> int | None:
  """The most passes an ncu stdout says any profiled kernel took; None when it says none."""
  got = [int(a or b) for a, b in _PASSES.findall(text or "")]
  return max(got) if got else None


def request(argv:Sequence[str]) -> dict[str, Any]:
  """What an ncu argv BoltBeam built asks for: its sections, its counters, its launch filters and replay mode, and the
  target (after -o OUT; a pass-numbering wrapper and the values of --out / --report taken out: they name where, not what)."""
  argv = list(argv)
  i = argv.index("-o") if "-o" in argv else len(argv) - 1
  opts, target = argv[:i], argv[i + 2:]
  if target[:2] == ["sh", "-c"]: target = target[4:]   # ncu-collect's application-replay pass counter: sh -c SCRIPT FILE TARGET...
  val = lambda f: [opts[k + 1] for k, x in enumerate(opts[:-1]) if x == f]  # noqa: E731
  return {"sections": tuple(val("--section")), "metrics": frozenset(m for x in val("--metrics") for m in x.split(",") if m),
          "filters": {f: (val(f) or [None])[-1] for f in _FILTERS},
          "target": [x for k, x in enumerate(target) if not (k and target[k - 1] in ("--out", "--report"))]}


def pass_targets(target_cmd:Sequence[str], passes:int | None, replay_mode:str | None) -> list[list[str]]:
  """The target each pass runs: under application replay {pass} in an argument becomes the pass number (1..passes, or
  passes 1 and 2 when the count is unknown); under kernel replay the target runs once."""
  n = (passes or 2) if replay_mode == "application" else 1
  return [[a.replace("{pass}", str(k)) for a in target_cmd] for k in range(1, n + 1)]


def _after(argv:Sequence[str], flag:str, start:int = 0) -> str | None:
  return next((argv[k + 1] for k in range(start, len(argv) - 1) if argv[k] == flag), None)


def pass_refusal(target_cmd:Sequence[str], replay_mode:str | None) -> str | None:
  """Application replay relaunches the target a pass: a session-ab in it needs {pass} in its --out (P1-N2 12-04: pass 2
  refused the first pass's record). The one rule for collect and its dry run; None when it holds."""
  at = next((k for k, a in enumerate(target_cmd) if a == "session-ab"), None)
  if replay_mode != "application" or at is None or "{pass}" in (_after(target_cmd, "--out", at) or ""):
    return None
  return f"application replay relaunches session-ab every pass into one --out {_after(target_cmd, '--out', at)}: pass 2 refuses it (P1-N2 12-04); put {{pass}} in its --out"


def dry_run(target_cmd:Sequence[str], *, out:str | pathlib.Path, ncu:str="ncu", sudo_mem_max:str | None=MEM_MAX, user_mem_max:str | None=None,
            env:Mapping[str, str] | None=None, nvtx:bool=False, kernel_name:str | None=None, launch_skip:int | None=None,
            launch_count:int | None=None, kernel_name_base:str | None=None, from_start:bool=False, metrics:Sequence[str]=(),
            allow_replay:bool=False, replay_mode:str | None=None, priors:Sequence[str | pathlib.Path]=(),
            target_dry_run:bool=True, source_counters:bool=False, per_config:bool=False, cache_control:str="all") -> dict[str, Any]:
  """collect's checks and plan on CPU, nothing profiled: the ncu argv, the replay mode, the passes and the time a prior
  run of the same counters measured (else unknown), each pass's target, and the problems: a from-start kernel replay
  collect refuses, a session-ab target whose --out every application pass would share (pass 2 refuses it) or that holds
  a record already (no --resume), and the session-ab target's own --dry-run verdict (target_dry_run). priors: earlier
  ncu-collect records (--out JSON) of this step; the first whose counters and replay mode match gives the passes."""
  import os
  problems: list[str] = []
  if from_start and replay_mode != "application" and not allow_replay:
    problems.append("from_start under kernel replay is refused by collect (a target that fills the card fills host memory): --replay-mode application, or --allow-replay")
  try:
    cmd = ncu_command(list(target_cmd), out=str(out), ncu=ncu, nvtx=nvtx, sudo_mem_max=sudo_mem_max, user_mem_max=user_mem_max, env=env,
                      kernel_name=kernel_name, launch_skip=launch_skip, launch_count=launch_count, kernel_name_base=kernel_name_base,
                      profile_from_start="on" if from_start else "off", replay_mode=replay_mode, cache_control=cache_control,
                      per_config=per_config, **_counters(metrics, source_counters))
  except ValueError as e:
    cmd = []
    problems.append(str(e))
  want = request(cmd) if cmd else None
  prior: dict[str, Any] = {"from": None, "why": "no prior run given (--prior, or a record at --out)"}
  for path in priors:
    try:
      prov = json.loads(pathlib.Path(path).read_text()).get("provenance") or {}
      had = request(prov.get("command") or [])
    except (OSError, ValueError) as e:
      prior = {"from": str(path), "why": f"not readable: {e}"}
      continue
    if want is None or (had["sections"], had["metrics"], had["filters"]["--replay-mode"]) != (want["sections"], want["metrics"], want["filters"]["--replay-mode"]):
      prior = {"from": str(path), "why": "its counters or replay mode differ from this request's: its pass count is not this one's"}
      continue
    log = pathlib.Path(prov.get("source_report") or "").with_suffix(".stdout.log") if prov.get("source_report") else None
    n = prov.get("passes") or (passes_said(log.read_text(errors="replace")) if log and log.is_file() else None)
    same = had["filters"] == want["filters"] and had["target"] == want["target"]
    prior = {"from": str(path), "passes": n, "wall_s": prov.get("wall_s"), "same_target_and_filters": same,
             "why": None if n else f"its record keeps no pass count and {log or 'no report'} says none"}
    break
  passes = prior.get("passes")
  wall = prior.get("wall_s") if prior.get("same_target_and_filters") else None
  per_pass = round(wall / passes, 1) if wall and passes and replay_mode == "application" else None
  estimate = round(passes * per_pass, 1) if per_pass else (wall if wall and replay_mode != "application" else None)
  why_unknown = (prior["why"] if not passes else "the prior run kept no wall time (ncu-collect records wall_s since this field was added)"
                 if prior.get("wall_s") is None else "the prior run profiled another target or other launches: its time is not this one's")
  targets = pass_targets(target_cmd, passes, replay_mode)
  sab = [k for k, a in enumerate(target_cmd) if a == "session-ab"]
  verdict = None
  if sab:
    at = sab[0]
    outs = [_after(t, "--out", at) for t in targets]
    resume = "--resume" in target_cmd[at:]
    if why := pass_refusal(target_cmd, replay_mode):
      problems.append(why)
    from boltbeam.collectors.session_ab import FILE as SAB_FILE
    for o in dict.fromkeys(o for o in outs if o):
      if (pathlib.Path(o).expanduser() / SAB_FILE).exists() and not resume:
        problems.append(f"{pathlib.Path(o) / SAB_FILE} exists: the pass running session-ab into it refuses (no --resume); a new --out")
    lead = [os.path.basename(x) for x in target_cmd[:at]]
    ours = lead[-1:] == ["boltbeam"] or (lead[-2:] == ["-m", "boltbeam.cli"] and lead[0].startswith("python")
                                         and all(x in ("-P", "-s", "-I", "-u", "-B", "-E") for x in lead[1:-2]))
    if target_dry_run and not ours:   # only BoltBeam's own command runs here, never a wrapper (gpu_run, sudo, a shell)
      verdict = f"not run: {' '.join(target_cmd[:at])} is not `boltbeam` or `python -m boltbeam.cli`"
      problems.append(f"the target's own session-ab --dry-run: {verdict}")
    elif target_dry_run:
      argv = [*targets[0][:at + 1], "--dry-run", *targets[0][at + 1:]]
      try:
        got = subprocess.run(argv, capture_output=True, text=True, timeout=600, env={**os.environ, **(env or {})})
        verdict = next((ln for ln in reversed(got.stdout.splitlines()) if ln.startswith("RESULT:")), f"no RESULT line (exit {got.returncode}): {got.stderr.strip()[-300:]}")
      except (OSError, subprocess.SubprocessError) as e:
        verdict = f"not run: {type(e).__name__}: {e}"
      if verdict != "RESULT: OK":
        problems.append(f"the target's own session-ab --dry-run (pass 1): {verdict}")
  return {"kind": "ncu-collect dry run", "ncu_argv": cmd, "replay_mode": replay_mode or "kernel",
          "counters": {"sections": list(want["sections"]) if want else [], "metrics": sorted(want["metrics"]) if want else []},
          "passes": passes, "prior": prior, "per_pass_s": per_pass, "estimate_s": estimate,
          "estimate": (f"{estimate} s" + (f" = {passes} passes x {per_pass} s measured a pass" if per_pass else " (the prior run's wall time)") + f" ({prior['from']})")
                      if estimate else f"unknown: {why_unknown}",
          "pass_targets": targets if replay_mode == "application" else targets[:1],
          "pass_targets_note": None if passes or replay_mode != "application" else "pass count unknown: passes 1 and 2 shown",
          "target_dry_run": verdict, "problems": problems, "ok": not problems}


__all__ = ["LEGACY_SCHEMAS", "NCU_SECTIONS", "SCHEMA", "collect", "export_raw_csv", "import_raw_csv", "load_counters",
           "mark_gemm", "missing_metrics", "CACHE_CONTROLS", "CLOCK_CONTROL", "MEM_MAX", "cap_failure", "capped", "mem_bytes", "ncu_command", "parse_kernel_row", "read_raw_csv", "to_hw_trace", "top_stall_reasons",
           "dry_run", "pass_targets", "passes_said", "request"]
