"""A timing arm's page-cache state, set before its start gate and recorded (cachestate-20261125; docs/session-ab.md).

Why: a server's room is not only its cap. Measured 2026-11-25: 14.4 GiB of other files cached by a live, uncapped
cgroup (the terminal's tmux scope) held a 256k server under memcap to a 12.4 GiB peak and it read 865 MiB back while its
turns ran, no cgroup limit hit (the host's own reclaim); 13.5 GiB of exited memcap jobs' cache did not (the load
reclaims those first). The cold step, engine-blind and without root:
- the files the server's command names (its arguments and its switches' values that are files of at least 1 MiB, with
  their split parts by the engine's adapter row `split_files`) dropped from the page cache (posix_fadvise DONTNEED): the server reads them itself, charged to its own cgroup;
- the page cache of every program of this user reclaimed through memory.reclaim of the highest cgroup the user may
  write (user@UID.service), not on a box with swap;
- what a limited parent of the wrap's cgroup (memcap.slice, found by running the wrap once with a probe) still holds
  for no live child (exited jobs' cache) reclaimed the same way.
What was done, each file's resident MiB before and after, and each limit's room after is the arm's `cache_step`."""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

CGROUP_ROOT = "/sys/fs/cgroup"
MIB = 1 << 20
FILE_MIN = 1 << 20   # a named file under this is no page-cache factor worth a syscall
MODES = ("cold", "cold-release", "cold-prime", "as-left")
PROBE = "import sys; sys.stdout.write(open('/proc/self/cgroup').read())"
_LOW_BIT = bytes(v & 1 for v in range(256))


def resident_mib(path:str) -> float | None:
  """The MiB of a file in the page cache now (mincore over a read-only shared map; no root). None when unreadable."""
  try:
    size = os.path.getsize(path)
    if size == 0:
      return 0.0
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    libc.mmap.restype, libc.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    page = os.sysconf("SC_PAGE_SIZE")
    fd = os.open(path, os.O_RDONLY)
    try:
      addr = libc.mmap(None, size, 1, 1, fd, 0)   # PROT_READ, MAP_SHARED: maps without reading a page
      if addr in (None, ctypes.c_void_p(-1).value):
        return None
      try:
        vec = (ctypes.c_ubyte * ((size + page - 1) // page))()
        if libc.mincore(addr, size, vec) != 0:
          return None
        return round(bytes(vec).translate(_LOW_BIT).count(1) * page / MIB, 1)   # bit 0: resident (macOS sets others too)
      finally:
        libc.munmap(addr, size)
    finally:
      os.close(fd)
  except (OSError, ValueError, AttributeError, TypeError):
    return None


def split_parts(path:pathlib.Path, row:dict[str, Any] | None) -> list[pathlib.Path]:
  """A split model's other parts (the engine's adapter row split_files: a regex with groups stem, i, n, ext, the part
  number zero-padded to the width it is written in): the engine loads them from the first part's name."""
  m = re.fullmatch(row["pattern"], path.name) if row and row.get("pattern") else None
  if not m:
    return []
  w, n = len(m["i"]), int(m["n"])
  return [p for k in range(1, n + 1) if (p := path.with_name(f"{m['stem']}-{k:0{w}d}-of-{m['n']}{m['ext']}")).is_file()]


def command_files(argv:list[str], env:dict[str, str], switches:list[str], row:dict[str, Any] | None,
                  mapped:list[dict[str, Any]] | None = None) -> list[str]:
  """The files the server reads that a cache state covers: every argument after the program and every value of the
  arm's switches that is a regular file of at least FILE_MIN (relative paths are the server's: it runs in this
  process's folder), their split parts, and the files the run's earlier servers mapped (memory.files): absolute, once."""
  got: dict[str, None] = {}
  for v in [*argv[1:], *(env.get(k) or "" for k in switches)]:
    v = v.partition("=")[2] if v.startswith("-") else v   # --model=PATH
    p = pathlib.Path(v).expanduser() if v else None
    try:
      if p is None or not p.is_file() or p.stat().st_size < FILE_MIN:
        continue
    except OSError:
      continue
    for q in [p, *split_parts(p, row)]:
      got[os.path.abspath(q)] = None
  for files in mapped or []:
    for f in files or {}:
      if f.startswith("/") and not f.startswith("/dev/") and pathlib.Path(f).is_file():
        got[f] = None
  return list(got)


def _v2(text:str) -> str:
  return next((x[3:] for x in text.splitlines() if x.startswith("0::")), "")


ROOM_WAIT_S = 60.0   # how long room that may come free by itself is waited for before a server start is refused
_REFUSED = re.compile(r"cap would be (-?\d+)M \(total (\d+)M - others (\d+)M - headroom (\d+)M - reserved by live jobs (\d+)M\); need (\d+)M")


def _memcap(wrap:list[str]) -> tuple[int, int] | None:
  """Where the wrap's memcap and its `--` stand, or None: no memcap in the wrap."""
  i = next((i for i, x in enumerate(wrap) if os.path.basename(x) == "memcap"), None)
  return None if i is None or "--" not in wrap[i:] else (i, wrap.index("--", i))


def no_wait(wrap:list[str]) -> list[str]:
  """The wrap with its memcap refusing instead of queueing: a probe must never sit in the queue."""
  at = _memcap(wrap)
  return [x for i, x in enumerate(wrap) if not (at and at[0] < i < at[1] and x == "--wait")]


def _ancestors(pid:int, proc:str = "/proc") -> set[int]:
  out:set[int] = set()
  while pid > 0 and pid not in out:
    out.add(pid)
    st = _read(pathlib.Path(proc, str(pid), "stat"))
    pid = int(st[st.rindex(")") + 2:].split()[1]) if st else 0
  return out


def reservations(proc:str = "/proc", pid:int | None = None) -> list[dict[str, Any]]:
  """memcap's live reservations (its own files), each with who holds it as this run sees it: `own` a memcap around this
  process, `gap` one under the GPU lock's holder while that is not around this process (this run sits in its gap): both
  outlive the run. `other`: may end."""
  home = pathlib.Path.home()
  mine = _ancestors(pid or os.getpid(), proc)
  from boltbeam.core.refused import box
  lock = os.environ.get("GPU_RUN_LOCK") or box("gpu_run_lock")   # the GPU lock's file where a gpu_run-style wrapper names it; none: no holder, no gap
  holder = _int(((_read(pathlib.Path(lock + ".holder")) or "").split() or [""])[0]) if lock else 0
  out = []
  for f in sorted(pathlib.Path(os.environ.get("GPU_RUN_MEMCAP_RES_DIR") or home / ".cache/memcap/res").glob("[0-9]*")):
    kb, up = _int(_read(f)), _ancestors(int(f.name), proc)
    if not kb or not pathlib.Path(proc, f.name).exists(): continue
    held = "own" if int(f.name) in mine else "gap" if holder and holder not in mine and holder in up else "other"
    out.append({"pid": int(f.name), "mib": kb // 1024, "held": held, "holder": holder if held == "gap" else None})
  return out


def room(wrap:list[str]) -> dict[str, Any] | None:
  """Whether memcap would admit the wrap's server now, by memcap's own admission: the same memcap and --max without --wait
  on `true`. None: the wrap has no memcap. A refusal's numbers (MiB) are memcap's words; another failure is said."""
  if (at := _memcap(wrap)) is None: return None
  cut = no_wait(wrap[at[0]:at[1] + 1])
  try: got = subprocess.run([*cut, "true"], capture_output=True, text=True, timeout=ROOM_WAIT_S, check=False)
  except (OSError, subprocess.SubprocessError) as e: return {"fits": None, "why": str(e)}
  if got.returncode == 0: return {"fits": True}
  if not (m := _REFUSED.search(got.stderr)): return {"fits": None, "why": (got.stderr.strip() or f"exit {got.returncode}")[-300:]}
  return {"fits": False, **dict(zip(("room", "total", "others", "headroom", "reserved", "need"), map(int, m.groups())))}


def require_room(wrap:list[str], say:Any, wait_s:float = ROOM_WAIT_S, poll_s:float = 5.0) -> str | None:
  """Why the wrap's server cannot start, or None: it fits (or the wrap has no memcap). Refused at once when the room is
  short even with every reservation that may end gone: this run's own outer cap, or the job whose gap it runs in, is in
  the way and outlives it. Else waited for, wait_s at most, saying what for."""
  end, said = time.monotonic() + wait_s, False
  while (r := room(wrap)) is not None and not r["fits"]:
    if r["fits"] is None: return f"memcap did not answer whether the server fits: {r['why']}"
    held = reservations()
    stay = {k: sum(x["mib"] for x in held if x["held"] == k) for k in ("own", "gap")}
    short = r["need"] - r["room"]
    numbers = (f"the server's memcap needs {r['need']} MiB and would get {r['room']}: total {r['total']} - other programs {r['others']} - headroom {r['headroom']} "
               f"- reserved {r['reserved']} (this run's own outer memcap {stay['own']}, the job whose gap it runs in {stay['gap']}); short by {short} MiB")
    lasting = short - max(0, r["reserved"] - sum(stay.values()))
    if lasting > 0:
      fix = [f"lower this run's outer memcap --max to at most {stay['own'] - lasting}M"] if stay["own"] > lasting else []
      if stay["gap"]: fix.append(f"run it outside the gap of gpu_run {next(x['holder'] for x in held if x['held'] == 'gap')}, or give that job an outer cap at least {lasting} MiB lower")
      return f"{numbers}. It cannot clear while this run lives. " + " or ".join([*fix, f"lower the server's --max to at most {r['need'] - lasting}M"])
    if time.monotonic() >= end: return f"{numbers}. Waited {wait_s:.0f} s and it did not clear"
    if not said:
      say(f"waiting at most {wait_s:.0f} s for memory room: {numbers}; may end: " + (", ".join(f"memcap {x['pid']} {x['mib']} MiB" for x in held if x["held"] == "other") or "none seen"))
      said = True
    time.sleep(poll_s)
  return None


def probe_cgroup(wrap:list[str], timeout_s:float = 60.0) -> str | None:
  """The cgroup (v2) the wrap puts a command in: the wrap run once with a probe that prints its own (a memcap scope;
  without a wrap, this process's). None when the probe fails. Never queued (no_wait): with --wait and no room it sat in
  memcap's queue until its time ran out, and the run went on without a room check (2026-12-22, 14 min of a GPU slot)."""
  if not wrap:
    try:
      return _v2(pathlib.Path("/proc/self/cgroup").read_text())
    except OSError:
      return None
  try:
    out = subprocess.run([*no_wait(wrap), sys.executable, "-I", "-c", PROBE], capture_output=True, text=True, timeout=timeout_s, check=False)
  except (OSError, subprocess.SubprocessError):
    return None
  return _v2(out.stdout) or None if out.returncode == 0 else None


def _read(p:pathlib.Path) -> str | None:
  try:
    return p.read_text()
  except OSError:
    return None


def _int(text:str | None) -> int | None:
  try:
    return int(text.strip()) if text is not None and text.strip() != "max" else None
  except ValueError:
    return None


def _kv(text:str | None) -> dict[str, int]:
  out = {}
  for line in (text or "").splitlines():
    k, _, v = line.partition(" ")
    if v.strip().lstrip("-").isdigit():
      out[k] = int(v)
  return out


def limits(path:str | None, root:str = CGROUP_ROOT) -> list[dict[str, Any]]:
  """The cgroup and each ancestor of it (root excluded) with a memory.max: its limit, memory.current, the part of it no
  live child holds (others_mib: its own pages and its dead children's, which stay charged after a job exits), how many
  times it hit its limit (memory.events.local max: this level's own reclaim, not a child's), its dying children
  (cgroup.stat nr_dying_descendants), MiB."""
  out = []
  parts = [p for p in (path or "").split("/") if p]
  for k in range(len(parts), 0, -1):
    base = pathlib.Path(root, *parts[:k])
    lim = _int(_read(base / "memory.max"))
    if lim is None and k != len(parts):
      continue
    cur = _int(_read(base / "memory.current"))
    if cur is None:
      continue
    live = sum(_int(_read(c / "memory.current")) or 0 for c in base.iterdir() if c.is_dir()) if base.is_dir() else 0
    out.append({"path": "/" + "/".join(parts[:k]), "limit_mib": round(lim / MIB, 1) if lim is not None else None,
                "current_mib": round(cur / MIB, 1), "others_mib": round(max(0, cur - live) / MIB, 1),
                "inactive_file_mib": round(_kv(_read(base / "memory.stat")).get("inactive_file", 0) / MIB, 1),
                "hits": _kv(_read(base / "memory.events.local")).get("max"),
                "dying": (st := _kv(_read(base / "cgroup.stat"))).get("nr_dying_descendants"), "live": st.get("nr_descendants")})
  return out


def reclaim_dead(path:str | None, root:str = CGROUP_ROOT) -> list[dict[str, Any]]:
  """In each limited ancestor of the probe's cgroup with no live child cgroup (nr_descendants 0: everything it holds is
  exited jobs' page cache): that reclaimed through memory.reclaim (cgroup v2, Linux 5.19+; the owner of a delegated
  subtree may write it). memory.reclaim takes from the whole subtree, live jobs included, so with a live child nothing
  is done (said). Before and after, and why not when it could not (live jobs, not writable, EAGAIN: less than asked)."""
  done = []
  for row in [r for r in limits(path, root) if r["path"] != path]:   # the probe's own cgroup is gone or empty: its ancestors hold the dead
    base = pathlib.Path(root + row["path"])
    want = int(row["others_mib"] * MIB)
    got: dict[str, Any] = {"path": row["path"], "limit_mib": row["limit_mib"], "before_mib": row["current_mib"],
                           "others_before_mib": row["others_mib"], "dying": row["dying"], "asked_mib": row["others_mib"], "why": None}
    if row.get("live"):
      got["why"] = f"{row['live']} live jobs in it: memory.reclaim would take from them too; not done"
    elif want >= MIB:
      try:
        (base / "memory.reclaim").write_text(str(want))
      except OSError as e:
        got["why"] = e.strerror or str(e)
    after = next((r for r in limits(path, root) if r["path"] == row["path"]), {})
    got["after_mib"], got["others_after_mib"] = after.get("current_mib"), after.get("others_mib")
    done.append(got)
  return done


def _meminfo(proc:str = "/proc") -> dict[str, float]:
  got = _kv((_read(pathlib.Path(proc, "meminfo")) or "").replace(":", "").replace(" kB", ""))
  return {k: round(got[k] / 1024, 1) for k in ("MemFree", "MemAvailable", "Cached", "SwapTotal") if k in got}


def reclaim_owned(path:str | None, root:str = CGROUP_ROOT, proc:str = "/proc") -> dict[str, Any] | None:
  """The page cache of every program this user runs, reclaimed: memory.reclaim of the highest ancestor of the probe's
  cgroup that this user may write (a systemd user manager's user@UID.service: the tmux and terminal scopes, every memcap
  job, live and dead). Measured 2026-11-25 (cachestate-20261125 R2): 14.4 GiB of other files cached by a live, uncapped
  scope held a server to a 12.4 GiB peak with 865 MiB read back while no cgroup limit was hit (the host's own reclaim):
  dropping only the server's files and the dead jobs' charges does not reach it. Asks for its file pages less shmem;
  not done on a box with swap (memory.reclaim would swap live programs' memory out too: said). None: nothing writable."""
  parts = [x for x in (path or "").split("/") if x]
  if not hasattr(os, "geteuid") or os.geteuid() == 0:   # root may write every cgroup's reclaim: it would take every user's cache
    return None
  mine = f"user@{os.geteuid()}.service"   # the user's own manager and below, never a parent shared with other users
  top = next((pathlib.Path(root, *parts[:k]) for k in range(1, len(parts) + 1) if mine in parts[:k] and os.access(pathlib.Path(root, *parts[:k], "memory.reclaim"), os.W_OK)), None)
  if top is None:
    return None
  st, box = _kv(_read(top / "memory.stat")), _meminfo(proc)
  want = max(0, st.get("file", 0) - st.get("shmem", 0))
  got = {"path": "/" + str(top.relative_to(root)), "asked_mib": round(want / MIB, 1), "before_mib": round((_int(_read(top / "memory.current")) or 0) / MIB, 1),
         "box_before": box, "why": None}
  live = sum(r.get("live") or 0 for r in limits(path, root) if r["path"] != path and r.get("limit_mib") is not None)
  if box.get("SwapTotal"):
    got["why"] = "swap present: memory.reclaim would swap live programs out; not done"
  elif live:   # a live job in the wrap's limited parent (another server under memcap): its cache is not ours to take
    got["why"] = f"{live} live jobs in the wrap's limited parent: their page cache would go too; not done"
  elif want >= MIB:
    try:
      (top / "memory.reclaim").write_text(str(want))
    except OSError as e:   # EAGAIN: reclaimed less than asked (pages in use, dirty, mapped by a live program)
      got["why"] = e.strerror or str(e)
  got["after_mib"], got["box_after"] = round((_int(_read(top / "memory.current")) or 0) / MIB, 1), _meminfo(proc)
  return got


def set_cold(files:list[str], wrap:list[str], root:str = CGROUP_ROOT) -> dict[str, Any]:
  """The cold state before an arm: each file's pages dropped (posix_fadvise DONTNEED; pages a live process maps stay,
  and stay counted in after_mib), the user's own page cache reclaimed (reclaim_owned), then any dead jobs' charges left
  in the wrap's limited ancestors. The record."""
  t0 = time.monotonic()
  rows = {}
  for f in files:
    before = resident_mib(f)
    try:
      fd = os.open(f, os.O_RDONLY)
      try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
      finally:
        os.close(fd)
      why = None
    except (OSError, AttributeError) as e:   # macOS has no posix_fadvise
      why = str(e)
    rows[f] = {"before_mib": before, "after_mib": resident_mib(f), **({"why": why} if why else {})}
  cg = probe_cgroup(wrap)
  return {"mode": "cold", "files": rows, "probe_cgroup": cg, "owned": reclaim_owned(cg, root) if cg else None, "reclaimed": reclaim_dead(cg, root) if cg else [],
          "limits": [r for r in limits(cg, root) if r["path"] != cg] if cg else [], "seconds": round(time.monotonic() - t0, 2)}


def headroom(step:dict[str, Any] | None, need_mib:float | None) -> str | None:
  """Why an arm cannot start: the memory its server cannot give back (need_mib: anon + shmem + kernel + mapped file pages
  of a run with nothing read back) does not fit in a limited parent of the wrap's cgroup (its limit less what it holds
  now that is not cache the load reclaims first: inactive file pages count as room) or in the host (MemAvailable after
  the step). None: it fits, or unknown (no limit, no need)."""
  if not step or not need_mib:
    return None
  for r in step.get("limits") or []:
    room = r["limit_mib"] - r["current_mib"] + (r.get("inactive_file_mib") or 0) if r.get("limit_mib") is not None else None
    if room is not None and room < need_mib:
      return (f"{r['path']}: limit {r['limit_mib'] / 1024:.1f} GiB holds {r['current_mib'] / 1024:.1f} GiB now ({r['others_mib'] / 1024:.1f} GiB of it no live "
              f"job's, {r.get('dying') or 0} dead cgroups), room {room / 1024:.1f} GiB < {need_mib / 1024:.1f} GiB")
  avail = ((step.get("owned") or {}).get("box_after") or {}).get("MemAvailable") or _meminfo().get("MemAvailable")
  if avail is not None and avail < need_mib:
    return f"the host: MemAvailable {avail / 1024:.1f} GiB < {need_mib / 1024:.1f} GiB"
  return None


def refault_cause(memory:dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
  """Which limit reclaimed a server that read file pages back while its turns ran, from its memory.limits (each limited
  cgroup's hits at load and after the turns): (plain-words key, its fields). refaulted_parent: an ancestor hit its limit
  (the server's own cap did not: room taken by others); refaulted: its own cap hit; refaulted_host: no limit hit (the
  host's own reclaim); refaulted_unknown: not recorded (an old record)."""
  m = memory or {}
  kw = {"mib": m.get("refaults_mib") or 0.0, "peak": f"{(m.get('peak_mib') or 0) / 1024:.1f} GiB",
        "cap": f"{(m.get('max_limit_mib') or 0) / 1024:.1f} GiB" if m.get("max_limit_mib") else "none",
        "by": "; its pages taken over the turns: by kswapd {kswapd:.0f} MiB, by direct reclaim {direct:.0f} MiB".format(**m["reclaimed_mib"]) if m.get("reclaimed_mib") else ""}
  rows=m.get("refault_pages") or []
  kw["span"]=""
  if rows and all(isinstance(v,int) for _,_,v in rows):
    spans=[f"{i}:{a} to {j}:{b} +{y-x}" for (i,a,x),(j,b,y) in zip(rows,rows[1:]) if y>x]
    if spans: kw["span"]=" (pages, a before and b after request: "+", ".join(spans)+")"
  lim = m.get("limits")
  if not lim or any(r.get("hits_during") is None for r in lim if r.get("limit_mib") is not None):   # a limit whose hits were not read: not said which
    return "refaulted_unknown", kw
  hit = [r for r in lim if (r.get("hits_during") or 0) > 0]
  if any(r.get("own") for r in hit):
    return "refaulted", kw
  if hit:
    r = hit[0]
    return "refaulted_parent", kw | {"parent": r["path"], "limit": f"{(r.get('limit_mib') or 0) / 1024:.1f} GiB", "hits": r["hits_during"],
                                     "others": f"{(r.get('others_mib') or 0) / 1024:.1f} GiB", "dying": r.get("dying") or 0}
  return "refaulted_host", kw


def limits_over(at_load:list[dict[str, Any]], at_end:list[dict[str, Any]], own:str) -> list[dict[str, Any]]:
  """The limited cgroups over the turns: per cgroup its row at the load and the times it hit its limit since (hits_during)."""
  end = {r["path"]: r for r in at_end}
  return [r | {"own": r["path"] == own, "hits_during": None if (e := end.get(r["path"])) is None or r.get("hits") is None or e.get("hits") is None
               else e["hits"] - r["hits"], "others_end_mib": (end.get(r["path"]) or {}).get("others_mib")} for r in at_load]
