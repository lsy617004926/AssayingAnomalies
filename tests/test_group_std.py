"""_group_std_ddof1 gives exactly what Series.std(ddof=1) gives per group."""
import numpy as np
import pandas as pd

from assayinganomalies.transforms.tcosts import _group_std_ddof1, compute_kyle_obizhaeva


def test_group_std_equals_series_std_per_group():
    rng = np.random.default_rng(0)
    sizes = rng.integers(1, 40, 3000)                      # 1-day groups up to longer than a month
    key = rng.permutation(np.repeat(np.arange(sizes.size), sizes))   # groups interleaved, not contiguous
    values = rng.normal(0, 0.03, key.size) * 10.0 ** rng.integers(-3, 3, key.size)
    values[rng.random(key.size) < 0.05] = np.nan
    values[key == 7] = np.nan                               # a group with no data
    values[key == 8] = 0.01                                 # a constant group
    s = pd.Series(values)
    g = s.groupby(key, sort=False)
    want = g.agg(lambda x: x.std(ddof=1)).to_numpy()
    got = _group_std_ddof1(values, g.ngroup().to_numpy(), g.cumcount().to_numpy(), g.ngroups)
    assert np.array_equal(got, want, equal_nan=True)
    assert np.isfinite(got).sum() > 2500


def test_kyle_obizhaeva_runs_on_a_small_panel():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", "2020-06-30")
    daily = pd.DataFrame({
        "permno": np.repeat([10001, 10002, 10003], len(dates)),
        "date": np.tile(dates, 3),
        "ret": rng.normal(0, 0.02, 3 * len(dates)),
        "prc": 20.0,
        "vol": rng.integers(1000, 50000, 3 * len(dates)).astype(float),
    })
    out = compute_kyle_obizhaeva(daily, cpi=pd.Series(dtype="float64"))
    assert len(out) == 18 and out["vov"].notna().all()
