"""The faster Fama-MacBeth helpers give the same output as the 0.9.0 code they replace."""
import numpy as np
import pandas as pd
import pytest

import assayinganomalies.analytics.results as R
from assayinganomalies.analytics.sorts import _matlab_prctile


def _winsorize_090(x, pct=1.0):
    out = x.astype(float).copy()
    for col in out.columns:
        s = out[col]
        if s.notna().sum() == 0:
            continue
        lo, hi = _matlab_prctile(s.to_numpy(dtype=float), [pct, 100.0 - pct])
        out[col] = s.clip(lower=lo, upper=hi)
    return out


def _drop_090(x, threshold):
    if x.shape[1] < 2:
        return []
    x_cc = x.dropna(how="any")
    if x_cc.shape[0] < 2:
        return []
    lower = np.nan_to_num(np.tril(x_cc.corr().abs().to_numpy(), k=-1), nan=0.0)
    return [c for c, drop in zip(x.columns, (lower > threshold).any(axis=0)) if drop]


def _frame(seed):
    rng = np.random.default_rng(seed)
    n = 400
    base = rng.normal(size=n)
    cols = {
        "noise": rng.normal(size=n),
        "base": base,
        "near_copy": base + 0.05 * rng.normal(size=n),   # |corr| > 0.9 with "base"
        "copy": base.copy(),                              # corr exactly 1
        "holes": np.where(rng.random(n) < 0.05, np.nan, rng.normal(size=n)),
        "all_nan": np.full(n, np.nan),
        "constant": np.full(n, 0.1),
        "ties": np.round(rng.normal(size=n)),
        "mostly_zero": np.where(rng.random(n) < 0.02, rng.normal(size=n), 0.0),
        "outliers": rng.standard_t(1.5, size=n),
    }
    return pd.DataFrame(cols)


@pytest.mark.parametrize("seed", range(5))
def test_winsorize_equals_090(seed):
    x = _frame(seed)
    before = x.copy()
    pd.testing.assert_frame_equal(R._winsorize_xs_1pct(x), _winsorize_090(x), check_exact=True)
    pd.testing.assert_frame_equal(x, before, check_exact=True)  # input not modified


@pytest.mark.parametrize("seed", range(5))
def test_dropped_columns_equal_090(seed):
    x = _frame(seed).drop(columns="all_nan")
    for cols in (list(x.columns), ["noise", "base", "near_copy", "ties", "outliers"]):
        w = R._winsorize_xs_1pct(x[cols])
        assert R._drop_highly_correlated(w, 0.9) == _drop_090(w, 0.9)


def test_correlation_at_the_threshold_uses_the_original_calculation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    a = (a - a.mean()) / a.std()
    e = rng.normal(size=300)
    e -= e.mean() + a * (a @ e) / (a @ a)
    e = (e - e.mean()) / e.std()
    x = pd.DataFrame({"a": a, "b": 0.9 * a + np.sqrt(1 - 0.81) * e})  # corr = 0.9 up to rounding
    assert abs(x.corr().iloc[0, 1] - 0.9) < 1e-12
    assert R._drop_highly_correlated(x, 0.9) == _drop_090(x, 0.9)
