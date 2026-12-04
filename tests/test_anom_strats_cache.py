"""The anomaly strategies are computed once and reused for the next signal."""
import pickle

import numpy as np
import pandas as pd

import assayinganomalies.analytics.results as R


def _inputs(seed=0, n_months=40, n_stocks=60, n_anoms=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-31", periods=n_months, freq="ME")
    index = pd.MultiIndex.from_product([dates, range(n_stocks)], names=["date", "permno"])
    returns = pd.Series(rng.normal(0, 0.1, len(index)), index=index)
    mcap = pd.Series(rng.lognormal(size=len(index)), index=index)
    anoms = pd.DataFrame(rng.normal(size=(len(index), n_anoms)), index=index, columns=list("abc"))
    kwargs = dict(
        tcosts=pd.Series(rng.uniform(0, 0.01, len(index)), index=index),
        nyse_flag=pd.Series(rng.random(len(index)) < 0.5, index=index),
        factors=pd.DataFrame({"mktrf": rng.normal(0, 0.04, n_months), "rf": 0.001}, index=dates),
        time_period=(200001, 200304),
        verbose=False,
    )
    return anoms, returns, mcap, kwargs


def test_strategies_are_reused_and_unchanged(tmp_path, monkeypatch):
    anoms, returns, mcap, kwargs = _inputs()
    want = R.make_anom_strat_results(anoms, returns, mcap, n_jobs=1, **kwargs)
    calls = []
    real = R.make_anom_strat_results
    monkeypatch.setattr(
        R, "make_anom_strat_results", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    first = R.cached_anom_strat_results(tmp_path, anoms, returns, mcap, n_jobs=1, **kwargs)
    again = R.cached_anom_strat_results(tmp_path, anoms, returns, mcap, n_jobs=1, **kwargs)
    assert len(calls) == 1
    assert len(list(tmp_path.glob("anom_strats_*.pkl"))) == 1
    assert pickle.dumps(first) == pickle.dumps(want)
    # A loaded object pickles differently from a fresh one; compare like with like.
    assert pickle.dumps(again) == pickle.dumps(pickle.loads(pickle.dumps(want)))
    assert want.results["a"].long_short.notna().any()


def test_strategies_are_recomputed_when_an_input_changes(tmp_path):
    anoms, returns, mcap, kwargs = _inputs()
    R.cached_anom_strat_results(tmp_path, anoms, returns, mcap, **kwargs)
    changed = anoms.copy()
    changed.iloc[0, 0] += 1e-12
    R.cached_anom_strat_results(tmp_path, changed, returns, mcap, **kwargs)
    R.cached_anom_strat_results(tmp_path, anoms, returns, mcap, **{**kwargs, "convention": "capital"})
    assert len(list(tmp_path.glob("anom_strats_*.pkl"))) == 3
