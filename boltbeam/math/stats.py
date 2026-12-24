"""Small-sample statistics with no dependency: Student's t quantile, a mean's t interval, Welch's test, a robust
outlier bound. Exact enough for a 95% interval (Simpson's rule on the t density, bisection on its CDF)."""
from __future__ import annotations

import functools
import math
import statistics


def _t_cdf(x:float, df:int) -> float:
  """P(T <= x) for x >= 0: one half plus the density integrated from 0 to x."""
  c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
  f = lambda u: c * (1 + u * u / df) ** (-(df + 1) / 2)  # noqa: E731
  n = 2000
  h = x / n
  s = f(0) + f(x) + sum((4 if k % 2 else 2) * f(k * h) for k in range(1, n))
  return 0.5 + s * h / 3


@functools.lru_cache(maxsize=None)
def t_quantile(p:float, df:int) -> float:
  """The p quantile (p > 0.5) of Student's t with df degrees of freedom."""
  if df < 1:
    raise ValueError("t needs at least one degree of freedom")
  lo, hi = 0.0, 1.0
  while _t_cdf(hi, df) < p:
    hi *= 2
  for _ in range(60):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if _t_cdf(mid, df) < p else (lo, mid)
  return (lo + hi) / 2


def mean_ci(xs:list[float], level:float = 0.95) -> dict[str, float | int | None]:
  """The mean and its two-sided t interval; no interval from one value."""
  n = len(xs)
  mu = statistics.fmean(xs) if xs else None
  if n < 2:
    return {"mean": mu, "lo": None, "hi": None, "n": n}
  h = t_quantile(0.5 + level / 2, n - 1) * statistics.stdev(xs) / math.sqrt(n)
  return {"mean": mu, "lo": mu - h, "hi": mu + h, "n": n}


def welch_differs(a:list[float], b:list[float], floor:float = 0.0, level:float = 0.95) -> bool | None:
  """Whether two groups' means differ beyond Welch's two-sided interval and beyond floor (a sensor's step); None
  when a group has fewer than two values."""
  if len(a) < 2 or len(b) < 2:
    return None
  va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
  d = abs(statistics.fmean(b) - statistics.fmean(a))
  if va + vb == 0:
    return d > floor
  df = (va + vb) ** 2 / ((va ** 2 / (len(a) - 1)) + (vb ** 2 / (len(b) - 1)))
  return d > t_quantile(0.5 + level / 2, max(1, int(df))) * math.sqrt(va + vb) and d > floor


MAD_SIGMA = 1.4826  # a normal sample's sigma over its median absolute deviation


def outlier_bound(xs:list[float], family:float = 0.05, resolution:float = 0.0) -> float | None:
  """The value above which one of len(xs) samples is an outlier at the family-wise level: the median plus the
  normal quantile for family / n times the MAD's sigma (never under the measure's resolution)."""
  if len(xs) < 3:
    return None
  med = statistics.median(xs)
  sigma = max(MAD_SIGMA * statistics.median(abs(x - med) for x in xs), resolution)
  return med + statistics.NormalDist().inv_cdf(1 - family / len(xs)) * sigma


@functools.lru_cache(maxsize=None)
def bias_shift(alpha:float, alpha_max:float) -> float:
  """The shift c (in standard errors) at which a two-sided normal test at level alpha rejects a true null with
  probability alpha_max: P(|Z + c| > z) = alpha_max, z its 1 - alpha/2 quantile. A bias of at most c SE raises the
  test's false-positive rate from alpha to at most alpha_max (bisection: the rate rises with c)."""
  nd = statistics.NormalDist()
  z = nd.inv_cdf(1 - alpha / 2)
  rate = lambda c: (1 - nd.cdf(z - c)) + nd.cdf(-z - c)  # noqa: E731
  lo, hi = 0.0, 10.0
  for _ in range(80):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if rate(mid) < alpha_max else (lo, mid)
  return (lo + hi) / 2


def median_ci(xs:list[float], level:float = 0.95) -> dict[str, float | int] | None:
  """A sample's median and its distribution-free interval: the order statistics x(k) and x(n+1-k), k the largest with
  P(Binomial(n, 1/2) < k) <= (1 - level) / 2 (at least `level` coverage whatever the distribution: bursty idle CPU is not
  normal). With too few samples for any such k, the sample's range. None without samples."""
  if not xs:
    return None
  s, n = sorted(xs), len(xs)
  tail, k, cdf = (1 - level) / 2, 0, 0.0
  while k < n // 2 and (nxt := cdf + math.comb(n, k) / 2 ** n) <= tail:   # nxt = P(B <= k)
    cdf, k = nxt, k + 1
  lo, hi = (s[k - 1], s[n - k]) if k else (s[0], s[-1])
  return {"median": statistics.median(s), "lo": lo, "hi": hi, "n": n}


def wilson(k:int, n:int, level:float = 0.95) -> tuple[float, float]:
  """The Wilson score interval of a rate k/n at a two-sided level."""
  z = statistics.NormalDist().inv_cdf(0.5 + level / 2)
  p, d = k / n, 1 + z * z / n
  c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return max(0.0, c - h), min(1.0, c + h)
