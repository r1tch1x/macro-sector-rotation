"""Bootstrap tests (DESIGN.md §11.2).

Every headline number in this project depends on `bootstrap_ci`, so its
properties are checked directly rather than inferred from downstream output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import bootstrap_ci, ols_coefficients, stationary_bootstrap_indices


def test_indices_are_in_range_and_correctly_shaped():
    rng = np.random.default_rng(0)
    indices = stationary_bootstrap_indices(n=50, n_boot=100, block_len=6, rng=rng)

    assert indices.shape == (100, 50)
    assert indices.min() >= 0
    assert indices.max() < 50


def test_blocks_are_contiguous_and_wrap_around():
    """Consecutive draws should usually advance by one, modulo n."""
    rng = np.random.default_rng(1)
    n = 40
    indices = stationary_bootstrap_indices(n=n, n_boot=200, block_len=6, rng=rng)

    steps = (indices[:, 1:] - indices[:, :-1]) % n
    continuation_rate = (steps == 1).mean()
    # With block_len=6 the continuation probability is 5/6; allow sampling slack.
    assert 0.75 < continuation_rate < 0.90


def test_block_length_one_approximates_iid():
    rng = np.random.default_rng(2)
    indices = stationary_bootstrap_indices(n=30, n_boot=300, block_len=1, rng=rng)

    steps = (indices[:, 1:] - indices[:, :-1]) % 30
    assert (steps == 1).mean() < 0.15


def test_bootstrap_is_reproducible_given_a_seed():
    data = np.random.default_rng(3).normal(size=120)

    first = bootstrap_ci(data, np.mean, n_boot=200, seed=7)
    second = bootstrap_ci(data, np.mean, n_boot=200, seed=7)
    assert (first.lower, first.upper) == (second.lower, second.upper)

    different = bootstrap_ci(data, np.mean, n_boot=200, seed=8)
    assert different.lower != first.lower


def test_interval_brackets_the_point_estimate():
    data = np.random.default_rng(4).normal(loc=0.5, scale=1.0, size=200)
    result = bootstrap_ci(data, np.mean, n_boot=500, seed=0)

    assert result.lower < result.point < result.upper


def test_interval_covers_the_true_mean_for_a_known_process():
    data = np.random.default_rng(5).normal(loc=0.0, scale=1.0, size=400)
    result = bootstrap_ci(data, np.mean, n_boot=1000, seed=0)

    assert result.lower < 0.0 < result.upper


def test_accepts_2d_input_and_resamples_rows_jointly():
    """The v2.1 signature change: joint resampling of y and X.

    If rows were resampled independently the estimated slope would collapse
    toward zero, so recovering it is the check that they move together.
    """
    rng = np.random.default_rng(6)
    x = rng.normal(size=300)
    y = 2.5 * x + rng.normal(scale=0.1, size=300)
    data = pd.DataFrame({"y": y, "x": x})

    result = bootstrap_ci(data, ols_coefficients, n_boot=400, seed=0)

    assert np.asarray(result.point).shape == (2,)  # intercept and slope
    assert result.point[1] == pytest.approx(2.5, abs=0.05)
    assert result.lower[1] < 2.5 < result.upper[1]
    assert bool(result.excludes_zero[1])


def test_wider_interval_for_noisier_data():
    rng = np.random.default_rng(7)
    tight = bootstrap_ci(rng.normal(scale=0.1, size=200), np.mean, n_boot=400, seed=0)
    loose = bootstrap_ci(rng.normal(scale=2.0, size=200), np.mean, n_boot=400, seed=0)

    assert (loose.upper - loose.lower) > (tight.upper - tight.lower)


def test_rejects_degenerate_input():
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(n=1, n_boot=10, block_len=6, rng=np.random.default_rng(0))
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(n=10, n_boot=10, block_len=0, rng=np.random.default_rng(0))
