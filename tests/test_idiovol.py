"""compute_idiovol against one regression per stock-month window."""

import numpy as np
import pandas as pd

from assayinganomalies.transforms.crsp_daily import _nanols_resid_rms, compute_idiovol

CAPM = ["mktrf"]
FF3 = ["mktrf", "smb", "hml"]


def _panel():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", "2020-10-30")
    fac = pd.DataFrame({
        "date": days,
        "mktrf": rng.normal(0, 0.01, len(days)),
        "smb": rng.normal(0, 0.005, len(days)),
        "hml": rng.normal(0, 0.005, len(days)),
        "rf": 0.0001,
    })
    daily = pd.DataFrame({
        "permno": np.repeat(np.arange(1, 7), len(days)),
        "date": np.tile(days, 6),
    })
    daily["ret"] = rng.normal(0, 0.03, len(daily))
    month = daily["date"].dt.month
    daily.loc[daily["permno"] == 6, "ret"] = 0.0                           # never trades
    daily.loc[(daily["permno"] == 2) & (daily["date"] == days[30]), "ret"] = np.nan
    drop = (
        ((daily["permno"] == 3) & (daily["date"] == days[70]))              # one missing day
        | ((daily["permno"] == 4) & (month < 4))                            # listed in April
        | ((daily["permno"] == 5) & month.isin([5, 6, 7]))                  # three months absent
    )
    return daily[~drop].sample(frac=1, random_state=1), fac


def _one_window_at_a_time(daily, fac):
    m = daily.merge(fac, on="date").sort_values(["permno", "date"])
    m["xret"] = m["ret"] - m["rf"]
    m["ym"] = m["date"].dt.year * 12 + m["date"].dt.month
    days_in_month = (fac["date"].dt.year * 12 + fac["date"].dt.month).value_counts()

    def rms(d, cols):
        X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in cols])
        return _nanols_resid_rms(d["xret"].to_numpy(), X)

    rows = []
    for permno, g in m.groupby("permno"):
        for ym, one in g.groupby("ym"):
            three = g[(g["ym"] >= ym - 2) & (g["ym"] <= ym)]
            if len(one) == days_in_month[ym] and np.isfinite(one["xret"]).all():
                vals = [rms(one, CAPM), rms(three, CAPM), rms(one, FF3), rms(three, FF3)]
            else:
                vals = [np.nan] * 4
            rows.append([permno, ym, *vals])
    return np.array(rows)


def test_idiovol_matches_one_regression_per_window():
    daily, fac = _panel()
    out = compute_idiovol(daily, fac)
    ref = _one_window_at_a_time(daily, fac)

    assert out["permno"].to_list() == ref[:, 0].astype(int).tolist()
    ym = out["date"].dt.year * 12 + out["date"].dt.month
    assert ym.to_list() == ref[:, 1].astype(int).tolist()
    assert (out["date"] == out["date"] + pd.offsets.MonthEnd(0)).all()
    got = out[["idiovol", "idiovol_3m", "idiovol_ff", "idiovol_ff_3m"]].to_numpy()
    assert np.isfinite(ref[:, 2:]).sum() > 100
    np.testing.assert_allclose(got, ref[:, 2:], rtol=1e-9, atol=1e-10, equal_nan=True)


def test_idiovol_without_smb_hml_leaves_ff_columns_empty():
    daily, fac = _panel()
    out = compute_idiovol(daily, fac[["date", "mktrf", "rf"]])
    ref = _one_window_at_a_time(daily, fac)
    np.testing.assert_allclose(out["idiovol_3m"], ref[:, 3], rtol=1e-9, atol=1e-10, equal_nan=True)
    assert out[["idiovol_ff", "idiovol_ff_3m"]].isna().all().all()
