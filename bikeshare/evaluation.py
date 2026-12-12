"""Forecast accuracy metrics and the statistics used to compare forecasts and policies."""
from __future__ import annotations

import numpy as np
from scipy import stats


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|e| / sum(y). Robust to the many zero hours."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = np.abs(y).sum()
    return float(np.abs(y - yhat).sum() / denom) if denom > 0 else float("nan")


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def newey_west_variance(d: np.ndarray, lags: int) -> float:
    """Long-run variance of a series with Bartlett weights (Newey-West)."""
    d = np.asarray(d, float) - np.mean(d)
    n = len(d)
    v = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        v += 2 * w * (d[k:] @ d[:-k]) / n
    return float(v)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int = 7) -> dict:
    """Diebold-Mariano test that forecasts A and B have equal expected loss.

    ``loss_*`` are per-period losses (here: daily sums of absolute errors), so serial
    correlation is handled with a Newey-West variance and the Harvey-Leybourne-Newbold
    small-sample correction. Negative ``mean_diff`` means A is better.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    var = newey_west_variance(d, lags)
    dm = d.mean() / np.sqrt(var / n)
    h = 1
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"mean_diff": float(d.mean()), "stat": float(stat), "p_value": float(p), "n": int(n)}


def block_bootstrap_ci(values_a: np.ndarray, values_b: np.ndarray, block: int = 7, reps: int = 2000,
                       seed: int = 7, alpha: float = 0.05) -> dict:
    """Moving-block bootstrap over days for the relative reduction 1 - sum(b)/sum(a).

    ``values_a`` (baseline) and ``values_b`` (candidate) are paired daily totals in time order.
    Blocks of consecutive days keep the weekly pattern and weather spells together.
    """
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    n = len(a)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts_max = n - block + 1
    out = np.empty(reps)
    for r in range(reps):
        starts = rng.integers(0, starts_max, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out[r] = 1 - b[idx].sum() / a[idx].sum()
    point = 1 - b.sum() / a.sum()
    lo, hi = np.quantile(out, [alpha / 2, 1 - alpha / 2])
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi), "reps": reps, "block_days": block}
