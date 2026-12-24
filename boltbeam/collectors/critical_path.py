"""What removing a kernel could save on the device's critical path, from a trace: neighbours, overlap and launch times only.

    order      every launch in start order, all streams together; "before" is the union end of everything started earlier
               (u): a launch another stream's longer kernel covers is off the critical path, as the device sees it.
    ready      a launch's ready time is the start of the host call that launched it (its correlation id; a graph's kernels
               share their graph launch): the lenient bound (a call that returns after the kernel ends still counts as on
               time). A launch whose call starts at or after the work before it ended was launched late (host_late).
    gap        the typical gap g0 is the median of start(b) - u over consecutive launches b that are not late; below 0
               under PDL. Derived from the trace, no cutoff.
    ceiling    for a launch k with union end u before it and successor n: 0 when n was launched late (its call started at or
               after max(u, end(k))); else max(0, start(n) - max(u + g0, ready(n))): how much
               earlier n would start if k vanished. k's duration is not used: an overlapped kernel can be long and free. An
               upper bound per launch: removals do not add past a shared neighbour (measure the candidate's own trace);
               copies are left out (most run inside the graph on device work, so a removal moves them too).
Engine-blind: no kernel or engine is named here."""
from __future__ import annotations

import itertools, statistics
from typing import Any


def ready_of(tl:Any) -> list[int | None]:
  """Each kernel's launch call start (aligned with tl.kernels), None when the export has no call for it."""
  kc = tl.kernel_correlations
  start = dict(zip(tl.call_correlations, (c[0] for c in tl.calls)))
  return [start.get(c) for c in kc] if len(kc) == len(tl.kernels) else [None] * len(tl.kernels)


def host_late(ready:int | None, before_end:int) -> bool:
  """The launch's call started at or after the work before it ended: the host held it back."""
  return ready is not None and ready >= before_end


def _before(ks:list[tuple]) -> list[int]:
  """The union end of the launches started before each one (its own start for the first)."""
  return [ks[0][0] if ks else 0, *itertools.accumulate((k[1] for k in ks[:-1]), max)]


def typical_gap(ks:list[tuple], ready:list[int | None]) -> int | float | None:
  """g0, ns: the median of start - union end before, over launches (ks in start order, (start, end, ...)) not launched
  late; None with none."""
  u = _before(ks)
  gaps = [k[0] - b for k, b, r in zip(ks[1:], u[1:], ready[1:]) if r is not None and not host_late(r, b)]
  return statistics.median(gaps) if gaps else None


def ceilings(ks:list[tuple], ready:list[int | None], g0:int | float) -> list[float | None]:
  """Each launch's ceiling, ns (ks in start order). None for the first and last launch and when the successor's ready time
  is unknown."""
  u = _before(ks)
  out: list[float | None] = [None] * len(ks)
  for i in range(1, len(ks) - 1):
    k, n, r = ks[i], ks[i + 1], ready[i + 1]
    if r is not None:
      out[i] = 0.0 if host_late(r, max(u[i], k[1])) else float(max(0, n[0] - max(u[i] + g0, r)))
  return out
