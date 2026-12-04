"""compute_corwin_schultz gives exactly the output of the 0.9.0 pandas implementation."""
import numpy as np
import pandas as pd
import pytest

from assayinganomalies.transforms.tcosts import _cs_spread, compute_corwin_schultz


def _corwin_schultz_090(daily, min_days=12):
    df = daily[["permno", "date", "prc", "askhi", "bidlo"]].copy()
    df["cfacpr"] = daily["cfacpr"] if "cfacpr" in daily.columns else 1.0
    df = df.sort_values(["permno", "date"]).reset_index(drop=True)
    neg_prc = df["prc"] < 0
    df.loc[neg_prc, "askhi"] = np.nan
    df.loc[neg_prc, "bidlo"] = np.nan
    df["prc"] = df["prc"].abs()
    hi, lo = df["askhi"].copy(), df["bidlo"].copy()
    df["prc_lag"] = df.groupby("permno")["prc"].shift(1)
    df["cfacpr_lag"] = df.groupby("permno")["cfacpr"].shift(1)
    lclose = df["prc_lag"] * df["cfacpr"] / df["cfacpr_lag"]
    pchg = pd.Series(0.0, index=df.index)
    up, down = df["bidlo"] > lclose, df["askhi"] < lclose
    pchg[up] = df.loc[up, "bidlo"] - lclose[up]
    pchg[down] = df.loc[down, "askhi"] - lclose[down]
    lo, hi = lo - pchg, hi - pchg
    df["hi_adj"], df["lo_adj"] = hi, lo
    lhi = df.groupby("permno")["hi_adj"].shift(1) * df["cfacpr"] / df["cfacpr_lag"]
    llo = df.groupby("permno")["lo_adj"].shift(1) * df["cfacpr"] / df["cfacpr_lag"]
    hi_np, lo_np = hi.to_numpy(dtype="float64"), lo.to_numpy(dtype="float64")
    lhi_np, llo_np = lhi.to_numpy(dtype="float64"), llo.to_numpy(dtype="float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        s = _cs_spread(hi_np, lo_np, lhi_np, llo_np)
        s_finite = np.isfinite(s)
        neg_ratio = ((hi_np / lo_np) < 0) | ((lhi_np / llo_np) < 0)
    if neg_ratio.any():
        rows = df["permno"].isin(set(df.loc[neg_ratio, "permno"].unique())).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            s_c = _cs_spread(*(x[rows].astype(np.complex128) for x in (hi_np, lo_np, lhi_np, llo_np)))
        s[rows] = s_c.real
        s_finite[rows] = np.isfinite(s_c)
    df["s"] = np.where(s_finite, s, np.nan)
    df["ym"] = df["date"].dt.to_period("M")
    df["s_valid"] = s_finite
    counts = df.groupby(["permno", "ym"])["s_valid"].sum()
    means = df.groupby(["permno", "ym"])["s"].mean()
    monthly = pd.DataFrame({"hl": means, "n_days": counts}).reset_index()
    monthly.loc[monthly["n_days"] < min_days, "hl"] = np.nan
    monthly["date"] = monthly["ym"].dt.to_timestamp(how="end").dt.normalize()
    monthly["date"] = monthly["date"] + pd.offsets.MonthEnd(0)
    return monthly[["permno", "date", "hl"]].copy()


def _daily(seed, n_stocks=40):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", "2020-12-31")
    frames = []
    for k in range(n_stocks):
        d = dates[rng.integers(0, 150): len(dates) - rng.integers(0, 150)]
        d = d[rng.random(len(d)) > 0.03]                        # missing days
        close = 20 * np.exp(np.cumsum(rng.normal(0, 0.03, len(d))))
        spread = rng.uniform(0.001, 0.04, len(d))
        f = pd.DataFrame({
            "permno": 10000 + k, "date": d, "prc": close,
            "askhi": close * (1 + spread), "bidlo": close * (1 - spread), "cfacpr": 1.0,
        })
        f.loc[rng.random(len(d)) < 0.05, "prc"] *= -1            # bid/ask average days
        f.loc[rng.random(len(d)) < 0.02, ["askhi", "bidlo"]] = np.nan
        if k % 5 == 0:                                           # a 2:1 split half way
            f.loc[: len(d) // 2, "cfacpr"] = 2.0
        if k % 7 == 0:                                           # bad ticks: non-positive low
            f.loc[rng.choice(len(d), 3), "bidlo"] = [-1.0, 0.0, 1e-9]
        if k % 11 == 0:                                          # a jump overnight
            f.loc[len(d) // 3:, ["prc", "askhi", "bidlo"]] *= 3.0
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("variant", ["sorted", "shuffled", "no_cfacpr"])
def test_equals_090(seed, variant):
    daily = _daily(seed)
    if variant == "shuffled":
        daily = daily.sample(frac=1.0, random_state=seed)        # also a non-default index
    if variant == "no_cfacpr":
        daily = daily.drop(columns="cfacpr")
    before = daily.copy()
    got, want = compute_corwin_schultz(daily), _corwin_schultz_090(daily)
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    pd.testing.assert_frame_equal(daily, before, check_exact=True)   # input untouched
    assert got["hl"].notna().sum() > 300


def test_empty_input():
    empty = _daily(0).iloc[:0]
    assert len(compute_corwin_schultz(empty)) == 0
