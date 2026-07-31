"""Statistical machinery, chiefly the bootstrap (DESIGN.md §11.2).

Every headline number in this project carries an interval. With ~115 test
months the standard error on an annualized Sharpe is roughly 0.32, so a point
estimate reported alone is not a result.

Intervals come from the **stationary bootstrap** (Politis & Romano 1994) rather
than an i.i.d. bootstrap, because resampling individual months destroys the
autocorrelation structure of a monthly return series. Blocks of geometrically
distributed length preserve it while keeping the resampled series stationary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BootstrapResult:
    """Point estimate and percentile interval. Fields are scalars or arrays."""

    point: np.ndarray | float
    lower: np.ndarray | float
    upper: np.ndarray | float
    n_boot: int
    block_len: int
    alpha: float

    @property
    def excludes_zero(self) -> np.ndarray | bool:
        """Whether the interval excludes zero — elementwise if vector-valued."""
        return (np.sign(self.lower) == np.sign(self.upper)) & (np.asarray(self.lower) != 0)


def stationary_bootstrap_indices(
    n: int,
    n_boot: int,
    block_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Row indices for `n_boot` stationary-bootstrap resamples of `n` rows.

    Each step either continues the current block (probability `1 - 1/block_len`)
    or starts a new one at a uniformly random position. Block lengths are
    therefore geometric with mean `block_len`, and indices wrap around the end
    of the sample so every observation is equally likely to appear.
    """
    if n < 2:
        raise ValueError(f"Need at least 2 observations to bootstrap, got {n}.")
    if block_len < 1:
        raise ValueError(f"block_len must be >= 1, got {block_len}.")

    p_new_block = 1.0 / block_len
    starts = rng.integers(0, n, size=(n_boot, n))
    new_block = rng.random((n_boot, n)) < p_new_block

    indices = np.empty((n_boot, n), dtype=np.int64)
    indices[:, 0] = starts[:, 0]
    for t in range(1, n):
        continued = (indices[:, t - 1] + 1) % n
        indices[:, t] = np.where(new_block[:, t], starts[:, t], continued)
    return indices


def bootstrap_ci(
    data,
    stat_fn,
    n_boot: int = 10_000,
    block_len: int = 6,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile confidence interval via the stationary bootstrap.

    `data` may be 1-D (a return series) or 2-D (DataFrame / ndarray). Rows are
    resampled **jointly**, which is what lets regression statistics be
    bootstrapped — notably the alpha t-statistic of §10.2, where strategy and
    factor returns must be drawn together (v2.1; the signature originally
    specified in §11.2 took a single series and could not express this).

    `stat_fn` receives a resample shaped like `data` and may return a scalar or
    a fixed-length vector; the interval is computed elementwise.
    """
    values = data.to_numpy() if isinstance(data, (pd.Series, pd.DataFrame)) else np.asarray(data)
    n = values.shape[0]

    rng = np.random.default_rng(seed)
    indices = stationary_bootstrap_indices(n, n_boot, block_len, rng)

    replicates = np.array([np.asarray(stat_fn(values[idx]), dtype=float) for idx in indices])

    lower = np.percentile(replicates, 100 * alpha / 2, axis=0)
    upper = np.percentile(replicates, 100 * (1 - alpha / 2), axis=0)
    point = np.asarray(stat_fn(values), dtype=float)

    if point.ndim == 0:
        point, lower, upper = float(point), float(lower), float(upper)

    return BootstrapResult(
        point=point,
        lower=lower,
        upper=upper,
        n_boot=n_boot,
        block_len=block_len,
        alpha=alpha,
    )


def ols_coefficients(matrix: np.ndarray) -> np.ndarray:
    """Least-squares coefficients for `[y | X]`, with an intercept prepended.

    Written for `bootstrap_ci`: it takes one array so that y and X resample
    together, and uses `lstsq` rather than statsmodels because it runs once per
    replication.
    """
    y = matrix[:, 0]
    x = np.column_stack([np.ones(len(matrix)), matrix[:, 1:]])
    coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
    return coefficients
