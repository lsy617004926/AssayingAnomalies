"""Each basic sort is run once; every factor model's result equals a sort run with that model."""
import dataclasses

import numpy as np
import pandas as pd

import assayinganomalies.analytics.results as R
from assayinganomalies.analytics.sorts import run_univariate_sort


def _same(a, b):
    if isinstance(a, (pd.Series, pd.DataFrame)):
        return type(a) is type(b) and a.equals(b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and np.isnan(b)
    return a is b or a == b


def test_every_model_equals_its_own_sort():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2000-01-31", periods=48, freq="ME")
    index = pd.MultiIndex.from_product([dates, range(80)], names=["date", "permno"])
    n = len(index)
    returns = pd.Series(rng.normal(0.01, 0.1, n), index=index)
    mcap = pd.Series(rng.lognormal(size=n), index=index)
    signal = pd.Series(rng.normal(size=n), index=index)
    nyse = pd.Series(rng.random(n) < 0.5, index=index)
    tcosts = pd.Series(rng.uniform(0, 0.01, n), index=index)
    cols = ["mktrf", "smb", "hml", "umd", "smb2", "rmw", "cma"]
    factors = pd.DataFrame(rng.normal(0, 0.03, (48, len(cols))), index=dates, columns=cols)
    factors["rf"] = 0.001

    res = R.make_basic_sorts_results(
        signal, returns, mcap, nyse_flag=nyse, tcosts=tcosts, factors=factors,
        compute_gen_alpha=False, verbose=False,
    )
    kwargs = {
        "vw_nyse_5": dict(n_bins=5, breaks="nyse", nyse_flag=nyse, weighting="v"),
        "ew_nyse_5": dict(n_bins=5, breaks="nyse", nyse_flag=nyse, weighting="e"),
        "vw_name_5": dict(n_bins=5, breaks="name", weighting="v"),
        "vw_cap_5": dict(n_bins=5, breaks="cap", portfolio_mass=mcap, weighting="v"),
        "vw_nyse_10": dict(n_bins=10, breaks="nyse", nyse_flag=nyse, weighting="v"),
    }
    assert list(res.basic) == [(label, f) for f in R.FACTOR_MODELS for label in kwargs]
    for (label, f), got in res.basic.items():
        want = run_univariate_sort(
            returns, signal, mcap, factor_model=f, factors=factors, tcosts=tcosts, **kwargs[label]
        )
        for fld in dataclasses.fields(want):
            assert _same(getattr(got, fld.name), getattr(want, fld.name)), (label, f, fld.name)
    assert res.basic[("vw_nyse_5", 6)].alphas.notna().any().any()
