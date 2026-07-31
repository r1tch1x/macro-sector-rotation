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


# --------------------------------------------------------------------------
# Vector-valued statistics (added Phase 2)
# --------------------------------------------------------------------------


def test_multi_target_solve_matches_solving_each_target_separately():
    """The whole point of `ols_coefficients_multi` is that it is not an approximation.

    It exists to collapse nine per-sector bootstraps into one joint bootstrap
    per rolling window. That is only legitimate if the coefficients it returns
    are bit-comparable to the one-at-a-time solve.
    """
    from src.metrics import ols_coefficients_multi

    rng = np.random.default_rng(3)
    x = rng.normal(size=(80, 4))
    y = np.column_stack([x @ rng.normal(size=4) + rng.normal(0, 0.3, 80) for _ in range(3)])

    stacked = ols_coefficients_multi(3)(np.column_stack([y, x])).reshape(3, -1)
    for target in range(3):
        separate = ols_coefficients(np.column_stack([y[:, target], x]))
        np.testing.assert_allclose(stacked[target], separate, rtol=1e-10)


def test_multi_target_output_is_target_major():
    """`reshape(n_targets, -1)` must recover each target's [intercept, *slopes]."""
    from src.metrics import ols_coefficients_multi

    x = np.arange(20.0).reshape(20, 1)
    y = np.column_stack([3.0 + 2.0 * x[:, 0], -1.0 + 0.5 * x[:, 0]])

    coefficients = ols_coefficients_multi(2)(np.column_stack([y, x])).reshape(2, 2)
    np.testing.assert_allclose(coefficients[0], [3.0, 2.0], atol=1e-9)
    np.testing.assert_allclose(coefficients[1], [-1.0, 0.5], atol=1e-9)


def test_multi_target_rejects_a_nonpositive_target_count():
    from src.metrics import ols_coefficients_multi

    with pytest.raises(ValueError, match="n_targets"):
        ols_coefficients_multi(0)


def test_correlation_flat_reshapes_back_into_the_correlation_matrix():
    from src.metrics import correlation_flat

    rng = np.random.default_rng(5)
    data = rng.normal(size=(60, 4))

    flat = correlation_flat(data)
    np.testing.assert_allclose(flat.reshape(4, 4), np.corrcoef(data, rowvar=False))


def test_mean_median_share_positive_stacks_the_three_statistics_in_order():
    from src.metrics import mean_median_share_positive

    data = np.array([[-1.0, 2.0], [1.0, 4.0], [3.0, -6.0]])
    means, medians, shares = mean_median_share_positive(data).reshape(3, 2)

    np.testing.assert_allclose(means, [1.0, 0.0])
    np.testing.assert_allclose(medians, [1.0, 2.0])
    np.testing.assert_allclose(shares, [2 / 3, 2 / 3])


def test_a_vector_statistic_gets_an_elementwise_interval():
    """`bootstrap_ci` must not collapse a vector statistic to a scalar interval."""
    from src.metrics import correlation_flat

    rng = np.random.default_rng(9)
    data = rng.normal(size=(120, 3))

    result = bootstrap_ci(data, correlation_flat, n_boot=300, block_len=6)
    assert np.shape(result.point) == (9,)
    assert np.shape(result.lower) == (9,)
    assert np.all(np.asarray(result.lower) <= np.asarray(result.upper))
