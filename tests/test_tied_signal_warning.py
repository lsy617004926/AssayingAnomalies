"""Error 6: a signal with few distinct values leaves the extreme portfolios empty.

On 0.9.0 a 0/1 signal with 70% zeros sorted into quintiles put every stock in portfolios 3 to 5; the
long-short portfolio had no return in any month, and nothing said why.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from assayinganomalies.analytics.sorts import run_univariate_sort


def _panel():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2000-01-31", periods=36, freq="ME")
    idx = pd.MultiIndex.from_product([dates, np.arange(1, 201)], names=["date", "permno"])
    ret = pd.Series(rng.normal(0.01, 0.08, len(idx)), index=idx, name="ret")
    me = pd.Series(np.exp(rng.normal(5, 1.5, len(idx))), index=idx, name="me")
    nyse = pd.Series(idx.get_level_values(1) % 2 == 0, index=idx)
    return rng, idx, ret, me, nyse


def test_indicator_signal_warns_that_extreme_portfolios_are_empty():
    rng, idx, ret, me, nyse = _panel()
    sig = pd.Series((rng.random(len(idx)) > 0.7).astype(float), index=idx, name="dummy")
    with pytest.warns(UserWarning, match=r"signal dummy: in 36 of 36 formation month\(s\) portfolio 1 or portfolio 5"):
        sr = run_univariate_sort(ret, sig, me, n_bins=5, breaks="nyse", nyse_flag=nyse, weighting="v")
    assert sr.long_short.notna().sum() == 0  # the result itself is as before


def test_continuous_signal_does_not_warn():
    rng, idx, ret, me, nyse = _panel()
    sig = pd.Series(rng.normal(size=len(idx)), index=idx, name="x")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sr = run_univariate_sort(ret, sig, me, n_bins=5, breaks="nyse", nyse_flag=nyse, weighting="v")
    assert sr.long_short.notna().sum() == 35
