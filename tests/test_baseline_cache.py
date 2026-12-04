"""The baseline forecast of a combination method is computed once and reused for another signal."""
import numpy as np
import pandas as pd

import assayinganomalies.analytics.results as R


def _panel(seed=0, n_months=30, n_stocks=40, n_anoms=4):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-31", periods=n_months, freq="ME")
    index = pd.MultiIndex.from_product([dates, range(n_stocks)], names=["date", "permno"])
    returns = pd.Series(rng.normal(0, 0.1, len(index)), index=index)
    anoms = {f"a{j}": pd.Series(rng.normal(size=len(index)), index=index) for j in range(n_anoms)}
    signals = [pd.Series(rng.normal(size=len(index)), index=index) for _ in range(2)]
    return returns, anoms, signals


def _run(anoms, signal, returns, **kw):
    out = R.make_comb_strats(anoms, signal, None, {}, None, returns, verbose=False, n_jobs=1, **kw)
    return out.strats["avg_rank"]


def test_baseline_is_reused_for_another_signal_and_unchanged(tmp_path, monkeypatch):
    returns, anoms, (sig1, sig2) = _panel()
    calls = []
    real = R.make_avg_rank
    monkeypatch.setattr(R, "make_avg_rank", lambda *a, **k: calls.append(1) or real(*a, **k))

    want1, want2 = _run(anoms, sig1, returns), _run(anoms, sig2, returns)
    calls.clear()
    got1 = _run(anoms, sig1, returns, baseline_cache_dir=tmp_path)
    assert len(calls) == 2  # baseline and enhanced
    got2 = _run(anoms, sig2, returns, baseline_cache_dir=tmp_path)
    assert len(calls) == 3  # enhanced only
    assert len(list(tmp_path.glob("comb_baseline_avg_rank_*.pkl"))) == 1
    for got, want in ((got1, want1), (got2, want2)):
        assert got.error is None
        pd.testing.assert_series_equal(got.eret, want.eret, check_exact=True)
        pd.testing.assert_series_equal(got.eret_enh, want.eret_enh, check_exact=True)
    assert got1.eret.notna().any()


def test_baseline_is_recomputed_when_an_input_changes(tmp_path):
    returns, anoms, (sig1, _) = _panel()
    _run(anoms, sig1, returns, baseline_cache_dir=tmp_path)
    changed = dict(anoms)
    changed["a0"] = changed["a0"] + 1e-12
    _run(changed, sig1, returns, baseline_cache_dir=tmp_path)
    assert len(list(tmp_path.glob("comb_baseline_avg_rank_*.pkl"))) == 2
