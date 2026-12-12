import itertools

import numpy as np
import pytest
from scipy import stats

from bikeshare.allocation import (
    allocate_greedy, allocate_oracle, allocate_proportional, estimate_dispersion, expected_served,
    lookup_dispersion, negbin_survival, shortfall,
)


def test_proportional_allocation_hits_budget_exactly():
    rng = np.random.default_rng(1)
    for _ in range(50):
        w = rng.gamma(1, 5, 30)
        b = int(rng.integers(0, 500))
        plan = allocate_proportional(w, b)
        assert plan.sum() == b and (plan >= 0).all()


def test_greedy_is_optimal_against_brute_force():
    rng = np.random.default_rng(2)
    for _ in range(25):
        mu = rng.uniform(0.5, 6, 3)
        alpha = rng.uniform(0.05, 1.0, 3)
        surv = negbin_survival(mu, alpha, 12)
        budget = int(rng.integers(1, 12))
        greedy = allocate_greedy(surv, budget)
        assert greedy.sum() == budget
        best = max(expected_served(surv, np.array(p))
                   for p in itertools.product(range(budget + 1), repeat=3) if sum(p) == budget)
        assert expected_served(surv, greedy) == pytest.approx(best, rel=1e-9)


def test_negbin_survival_tends_to_poisson():
    mu = np.array([3.0, 7.5])
    s = negbin_survival(mu, np.array([1e-8, 1e-8]), 20)
    expected = stats.poisson.sf(np.arange(20)[None, :], mu[:, None])
    np.testing.assert_allclose(s, expected, atol=1e-5)
    assert (np.diff(s, axis=1) <= 1e-12).all()   # non-increasing in k


def test_dispersion_estimate_recovers_true_alpha():
    rng = np.random.default_rng(3)
    mu = rng.uniform(2, 30, 40000)
    alpha = 0.4
    n = 1 / alpha
    y = rng.negative_binomial(n, n / (n + mu))
    edges, alphas = estimate_dispersion(y, mu, n_bins=5)
    assert np.allclose(alphas, alpha, atol=0.08)
    assert lookup_dispersion(np.array([5.0]), edges, alphas).shape == (1,)


def test_oracle_and_shortfall():
    need = np.array([5, 0, 3])
    assert shortfall(need, allocate_oracle(need, 10)).sum() == 0
    assert shortfall(need, allocate_oracle(need, 6)).sum() == 2
    assert shortfall(need, np.array([9, 9, 0])).tolist() == [0, 0, 3]
