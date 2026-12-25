"""The statistics behind "keep it only if it is really better"."""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_p(gains) -> float:
    """One-sided paired t-test of H0: mean gain <= 0 against H1: mean gain > 0.
    `gains` are per-seed differences (candidate minus champion, signed so that positive is better),
    measured on the same seeds, so data and initialisation noise shared by both cancel."""
    g = np.asarray(gains, float)
    if len(g) < 2:
        return 1.0
    if np.allclose(g, g[0]):
        return 0.0 if g[0] > 0 else 1.0
    return float(stats.ttest_1samp(g, 0.0, alternative="greater").pvalue)


def mean_ci(x, level=0.95):
    """Mean and a t-based confidence interval."""
    x = np.asarray(x, float)
    m = float(x.mean())
    if len(x) < 2:
        return m, m, m
    h = float(stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def wilson(k: int, n: int, level=0.95):
    """Wilson score interval for a proportion k/n (used for false-acceptance rates)."""
    if n == 0:
        return 0.0, 0.0, 1.0
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)
