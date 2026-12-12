import numpy as np

from bikeshare.evaluation import block_bootstrap_ci, coverage, diebold_mariano, wape


def test_wape_and_coverage():
    assert wape([10, 0, 10], [5, 0, 15]) == 0.5
    assert coverage([1, 5, 9], [0, 0, 0], [4, 6, 8]) == 2 / 3


def test_diebold_mariano_detects_better_forecast_and_is_antisymmetric():
    rng = np.random.default_rng(4)
    a = rng.gamma(2, 1, 200)
    b = a + 0.5 + rng.normal(0, 0.3, 200)
    r = diebold_mariano(a, b)
    assert r["mean_diff"] < 0 and r["p_value"] < 1e-6
    assert np.isclose(diebold_mariano(b, a)["stat"], -r["stat"])


def test_diebold_mariano_no_difference():
    rng = np.random.default_rng(5)
    a = rng.gamma(2, 1, 300)
    b = a[rng.permutation(300)]
    assert diebold_mariano(a, b)["p_value"] > 0.01


def test_block_bootstrap_interval_contains_point():
    rng = np.random.default_rng(6)
    base = rng.poisson(100, 120).astype(float)
    cand = base * 0.8
    r = block_bootstrap_ci(base, cand, reps=500)
    assert np.isclose(r["point"], 0.2)
    assert r["ci_low"] <= r["point"] <= r["ci_high"]
