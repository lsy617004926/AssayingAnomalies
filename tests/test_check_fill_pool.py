"""check_fill_anomalies gives the same result in a worker pool as in one process."""
import numpy as np
import pandas as pd

from assayinganomalies.transforms.anomaly_fill import check_fill_anomalies


def _inputs(seed=0, n_months=60, n_stocks=50):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-31", periods=n_months, freq="ME")
    index = pd.MultiIndex.from_product([dates, range(n_stocks)], names=["date", "permno"])
    mcap = pd.Series(rng.lognormal(size=len(index)), index=index)
    mcap[rng.random(len(index)) < 0.05] = np.nan
    month = index.get_level_values("date").month
    anoms = pd.DataFrame(rng.normal(size=(len(index), 5)), index=index, columns=list("abcde"))
    anoms.loc[month != 6, "b"] = np.nan                    # annual signal
    anoms.loc[rng.random(len(index)) < 0.8, "c"] = np.nan  # too little coverage: dropped
    anoms["d"] = np.nan                                    # no values: dropped
    anoms["e"] = np.round(anoms["e"])                      # ties
    return anoms, mcap


def test_pool_equals_one_process():
    anoms, mcap = _inputs()
    args = (anoms, mcap, (200001, 200412))
    filled1, keep1, roll1 = check_fill_anomalies(*args, n_roll=12, n_jobs=1)
    filled2, keep2, roll2 = check_fill_anomalies(*args, n_roll=12, n_jobs=2)
    assert list(keep1[keep1].index) == ["a", "b", "e"]
    assert list(filled1) == list(filled2) == ["a", "b", "e"]
    pd.testing.assert_series_equal(keep1, keep2)
    pd.testing.assert_frame_equal(roll1, roll2)
    assert roll1.to_numpy().any()
    for name in filled1:
        pd.testing.assert_series_equal(filled1[name], filled2[name], check_exact=True)
