"""Turning forecasts into an overnight plan: how many bikes (or empty docks) each station
should hold at 04:00 when the operator can only position a fixed number in total.

The core idea is a multi-station newsvendor. If station s needs N_s bikes during the day,
the k-th bike placed there is used only if N_s >= k, which happens with probability
P(N_s >= k). Those probabilities fall as k grows, so giving each of the B available bikes
to whichever station has the highest remaining P(N_s >= k) maximises the expected number of
departures served. That is what ``allocate_greedy`` does, using predictive distributions.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------- distributions
def negbin_survival(mu: np.ndarray, alpha: np.ndarray, k_max: int) -> np.ndarray:
    """P(N >= k) for k = 1..k_max under a negative binomial with mean mu and Var = mu + alpha*mu^2.

    alpha -> 0 gives the Poisson. Returns an array of shape (len(mu), k_max).
    """
    mu = np.maximum(np.asarray(mu, float), 1e-9)
    alpha = np.maximum(np.asarray(alpha, float), 1e-6)
    n = 1.0 / alpha
    p = n / (n + mu)
    k = np.arange(1, k_max + 1)
    # sf(k-1) = P(N > k-1) = P(N >= k)
    return stats.nbinom.sf(k[None, :] - 1, n[:, None], p[:, None])


def estimate_dispersion(y: np.ndarray, mu: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Method-of-moments NB dispersion per bin of predicted mean.

    Returns (bin_edges, alpha_per_bin). Var(y|mu) = mu + alpha*mu^2  =>
    alpha = (E[(y-mu)^2] - E[mu]) / E[mu^2], floored at 0 (Poisson).
    """
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    edges = np.unique(np.quantile(mu, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    which = np.clip(np.searchsorted(edges, mu, side="right") - 1, 0, len(edges) - 2)
    alphas = np.zeros(len(edges) - 1)
    for b in range(len(edges) - 1):
        m = which == b
        if m.sum() < 30:
            alphas[b] = np.nan
            continue
        num = np.mean((y[m] - mu[m]) ** 2) - np.mean(mu[m])
        alphas[b] = max(0.0, num / np.mean(mu[m] ** 2))
    # Fill sparse bins with the overall estimate.
    overall = max(0.0, (np.mean((y - mu) ** 2) - np.mean(mu)) / np.mean(mu ** 2))
    alphas = np.where(np.isnan(alphas), overall, alphas)
    return edges, alphas


def lookup_dispersion(mu: np.ndarray, edges: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    which = np.clip(np.searchsorted(edges, np.asarray(mu, float), side="right") - 1, 0, len(alphas) - 1)
    return alphas[which]


def negbin_quantile(q: float, mu: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    mu = np.maximum(np.asarray(mu, float), 1e-9)
    n = 1.0 / np.maximum(np.asarray(alpha, float), 1e-6)
    return stats.nbinom.ppf(q, n, n / (n + mu))


def pit_values(y: np.ndarray, mu: np.ndarray, alpha: np.ndarray, seed: int = 0) -> np.ndarray:
    """Randomised probability integral transform for a discrete forecast (uniform if calibrated)."""
    mu = np.maximum(np.asarray(mu, float), 1e-9)
    n = 1.0 / np.maximum(np.asarray(alpha, float), 1e-6)
    p = n / (n + mu)
    y = np.asarray(y, float)
    f_lo = stats.nbinom.cdf(y - 1, n, p)
    f_hi = stats.nbinom.cdf(y, n, p)
    u = np.random.default_rng(seed).uniform(size=len(y))
    return f_lo + u * (f_hi - f_lo)


# ----------------------------------------------------------------------------- allocation rules
def allocate_proportional(weights: np.ndarray, budget: int) -> np.ndarray:
    """Split an integer budget in proportion to weights (largest-remainder rounding)."""
    w = np.maximum(np.asarray(weights, float), 0)
    if budget <= 0 or w.sum() == 0:
        return np.zeros(len(w), dtype=int)
    raw = w / w.sum() * budget
    base = np.floor(raw).astype(int)
    rest = budget - base.sum()
    if rest > 0:
        base[np.argsort(-(raw - base))[:rest]] += 1
    return base


def allocate_greedy(survival: np.ndarray, budget: int) -> np.ndarray:
    """Optimal integer allocation given P(N_s >= k) (rows = stations, cols = k = 1..K).

    Because each row is non-increasing in k, picking the ``budget`` largest entries of the
    whole matrix always picks a prefix of each row, so the count per row is a valid plan.
    Ties are broken towards stations with fewer bikes already (stable order).
    """
    s = np.asarray(survival, float)
    n, k = s.shape
    budget = int(min(budget, n * k))
    if budget <= 0:
        return np.zeros(n, dtype=int)
    flat = s.ravel()
    # Order by value desc, then by k asc, so a prefix of each row is always taken.
    order = np.lexsort((np.tile(np.arange(k), n), -flat))
    chosen = order[:budget]
    return np.bincount(chosen // k, minlength=n).astype(int)


def allocate_oracle(need: np.ndarray, budget: int) -> np.ndarray:
    """Best possible plan with perfect hindsight: any plan that covers min(need, budget) works."""
    need = np.maximum(np.asarray(need, int), 0)
    if need.sum() <= budget:
        return need.copy()
    # Shortfall equals sum(need) - budget for any plan that never over-stocks; give it all away.
    return allocate_proportional(need, budget)


def shortfall(need: np.ndarray, plan: np.ndarray) -> np.ndarray:
    """Units of demand a plan fails to cover at each station (bikes short or docks short)."""
    return np.maximum(np.asarray(need, int) - np.asarray(plan, int), 0)


def expected_served(survival: np.ndarray, plan: np.ndarray) -> float:
    """Expected units served by a plan under the given predictive distributions."""
    k = np.arange(survival.shape[1])[None, :]
    return float((survival * (k < np.asarray(plan)[:, None])).sum())
