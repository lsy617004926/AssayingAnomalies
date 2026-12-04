"""
Anomaly-signal coverage checks and rank-filling.

Python ports of the MATLAB helpers used by the combination-strategy protocol:

- ``fill_var``             : ``fillVar.m`` — cross-sectional rank in
  [-0.5, 0.5], median-filled for stocks with market cap but no signal.
- ``check_fill_anomalies`` : ``checkFillAnomalies.m`` — keep anomalies whose
  market-cap coverage exceeds a threshold and fill the kept signals.
"""

from __future__ import annotations

import logging
import os
import pickle
import tempfile
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..analytics.sorts import _calendar_ffill, _to_month_end
from ..logging_utils import emit
from ..tiebreak import anomaly_noise_rng

LOGGER = logging.getLogger("assayinganomalies.transforms.anomaly_fill")

__all__ = ["fill_var", "check_fill_anomalies"]


def fill_var(var: pd.Series, mcap: pd.Series) -> pd.Series:
    """Port of ``fillVar.m``: cross-sectional rank in [-0.5, 0.5], median-filled.

    Both inputs are (date, permno)-indexed Series. Annual (quarterly) signals
    are first carried forward 11 (2) calendar months per stock, like MATLAB
    ``FillMonths``; monthly signals are left alone. The limit is in calendar
    months, so months a stock has no row for count toward it and a value
    cannot outlive its window. Stocks with a market cap
    but no signal get the cross-sectional median rank (0.0); stocks without a
    market cap are NaN.
    """
    obs = var.groupby(level="date").count()
    months_with_obs = obs.index[obs > 0]
    if len(months_with_obs) > 1:
        gaps = pd.Series(months_with_obs).diff().dt.days.dropna()
        step = float(gaps.mode().iloc[0]) if not gaps.empty else 30.0
        # MATLAB FillMonths carries an annual value 11 months forward, a quarterly
        # value 2 months forward; monthly data is left alone.
        limit = {12: 11, 6: 5, 3: 2}.get(int(round(step / 30.4)), 0)
        if limit:
            var = _calendar_ffill(var, limit)

    rk = var.groupby(level="date").rank(method="average")
    mx = rk.groupby(level="date").transform("max")
    out = (rk - 1) / (mx - 1) - 0.5
    out = out.mask(out.isna() & mcap.notna(), 0.0)
    return out.where(mcap.notna())


def _check_fill_one(
    name: str,
    var: pd.Series,
    *,
    mcap: pd.Series,
    all_dates: pd.Index,
    n_finite_me: pd.Series,
    time_period: tuple[Any, Any],
    mcap_thresh: float,
    n_roll: int,
    seed: int,
) -> tuple[pd.Series, np.ndarray] | None:
    """One anomaly of :func:`check_fill_anomalies`.

    Returns the filled signal and the anomaly's ``keep_roll`` column, or None
    if the anomaly is not kept.
    """
    var = var.reindex(mcap.index).astype(float)
    # One independent stream per anomaly, keyed on its name. A
    # single shared cursor would advance by `len(var)` per anomaly, so
    # lengthening the panel -- extra months, or extra stocks in later
    # months -- would hand every anomaly after the first a different slice
    # of the stream and move the ranks of *earlier* months. The noise
    # carries no information, but a rank at month t still must not depend
    # on how much data follows t, nor
    # on which other anomalies are in the list.
    rng = anomaly_noise_rng(seed, name)
    var = var + rng.standard_normal(len(var)) * 1e-12
    var = var.where(mcap.notna())      # kick out stock-months with no market cap

    n_obs = var.groupby(level="date").count().reindex(all_dates).fillna(0)
    has_obs = n_obs > 0
    if not has_obs.any():
        return None
    obs_dates = all_dates[has_obs.to_numpy()]
    s = max(_to_month_end(time_period[0]), obs_dates.min())
    e = min(_to_month_end(time_period[1]), obs_dates.max())
    if len(all_dates[(all_dates > s) & (all_dates <= e)]) <= n_roll:
        return None

    pct = n_obs / n_finite_me.replace(0, np.nan)
    in_sample = has_obs.to_numpy() & (all_dates >= s) & (all_dates <= e)
    if not (pct[in_sample].mean() > mcap_thresh):
        return None

    roll = (pct.rolling(n_roll, min_periods=n_roll).mean() > mcap_thresh).to_numpy()
    return fill_var(var, mcap), roll & (all_dates >= s) & (all_dates <= e)


def _packed(
    out: tuple[pd.Series, np.ndarray] | None,
) -> tuple[np.ndarray, Any, np.ndarray] | None:
    """The filled signal as values and name: its index is that of ``mcap``."""
    if out is None:
        return None
    filled, roll = out
    return filled.to_numpy(), filled.name, roll


# What a worker process needs for every anomaly, set once when it starts.
_POOL_SHARED: dict[str, Any] = {}


def _init_pool_worker(shared_path: str) -> None:
    with open(shared_path, "rb") as fh:
        _POOL_SHARED.update(pickle.load(fh))


def _pool_task(
    name: str, values: np.ndarray, series_name: Any
) -> tuple[str, tuple[np.ndarray, Any, np.ndarray] | None]:
    ctx = dict(_POOL_SHARED)
    var = pd.Series(values, index=ctx.pop("anom_index"), name=series_name)
    return name, _packed(_check_fill_one(name, var, **ctx))


def check_fill_anomalies(
    anoms: Mapping[str, pd.Series] | pd.DataFrame,
    mcap: pd.Series,
    time_period: tuple[Any, Any],
    mcap_thresh: float = 0.40,
    n_roll: int = 120,
    seed: int = 0,
    n_jobs: int | None = 1,
) -> tuple[dict[str, pd.Series], pd.Series, pd.DataFrame]:
    """Port of ``checkFillAnomalies.m``.

    Parameters
    ----------
    anoms : mapping or DataFrame
        Anomaly signals, one (date, permno)-indexed Series per name.
    mcap : pd.Series
        Market capitalization, (date, permno)-indexed.
    time_period : tuple
        (start, end) sample bounds as YYYYMM integers or Timestamps.
    mcap_thresh : float
        Minimum average share of market-cap observations covered by the signal.
    n_roll : int
        Rolling window (months) for the time-varying coverage check.
    seed : int
        Seed for the infinitesimal tie-breaking noise MATLAB adds. Each
        anomaly draws from the stream of its name
        (:func:`assayinganomalies.tiebreak.anomaly_noise_rng`), so a signal's
        noise depends neither on the panel's size nor on the other anomalies
        or its place among them.
    n_jobs : int
        Worker processes. The anomalies are independent of each other, so the
        result does not depend on it. Above 1 needs every anomaly on one index.

    Returns
    -------
    (filled, keep, keep_roll)
        A dict of filled signals for the kept anomalies, a bool Series over
        anomaly names, and a (date x anomaly) bool frame.
    """
    emit(LOGGER, f"\nNow working on checking the anomalies. Run started at "
         f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}.\n")
    all_dates = mcap.index.get_level_values("date").unique().sort_values()
    n_finite_me = mcap.groupby(level="date").count().reindex(all_dates).fillna(0)

    names = list(anoms)
    keep = pd.Series(False, index=names)
    keep_roll = pd.DataFrame(False, index=all_dates, columns=names)
    filled: dict[str, pd.Series] = {}

    ctx = dict(
        mcap=mcap, all_dates=all_dates, n_finite_me=n_finite_me, time_period=time_period,
        mcap_thresh=mcap_thresh, n_roll=n_roll, seed=seed,
    )

    def progress(i: int) -> None:
        if i % 10 == 0:
            emit(LOGGER, f"Done with {i}/{len(names)} anomalies @ {pd.Timestamp.now():%H:%M:%S}.")

    n_workers = 1 if n_jobs is None else max(1, int(n_jobs))
    series = [anoms[name] for name in names]
    one_index = all(x.index is series[0].index or x.index.equals(series[0].index) for x in series)
    if n_workers > 1 and len(names) > 1 and one_index:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        from ..analytics.results import spawn_context
        from ..config import pool_worker_count

        n_workers = min(pool_worker_count(n_workers, what="anomaly check"), len(names))
    else:
        n_workers = 1

    done: dict[str, tuple[np.ndarray, Any, np.ndarray] | None] = {}
    if n_workers > 1:
        # The workers read what they share from one file: handed over as an
        # argument, it would be pickled again for every worker that starts.
        with tempfile.TemporaryDirectory(prefix="aa_fill_") as tmpdir:
            shared_path = os.path.join(tmpdir, "shared.pkl")
            with open(shared_path, "wb") as fh:
                pickle.dump(
                    dict(ctx, anom_index=series[0].index), fh, protocol=pickle.HIGHEST_PROTOCOL
                )
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=spawn_context(),
                initializer=_init_pool_worker,
                initargs=(shared_path,),
            ) as pool:
                futures = [
                    pool.submit(_pool_task, name, x.to_numpy(), x.name)
                    for name, x in zip(names, series)
                ]
                del series
                for i, fut in enumerate(as_completed(futures), start=1):
                    name, out = fut.result()
                    done[name] = out
                    progress(i)
    else:
        for i, (name, x) in enumerate(zip(names, series), start=1):
            progress(i)
            done[name] = _packed(_check_fill_one(name, x, **ctx))

    for name in names:
        if done[name] is None:
            continue
        values, series_name, roll = done.pop(name)
        keep[name] = True
        filled[name] = pd.Series(values, index=mcap.index, name=series_name)
        keep_roll[name] = roll

    emit(LOGGER, f"\nDone with checking the anomalies at {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}. "
         f"Kept {int(keep.sum())}/{len(names)}.\n")
    return filled, keep, keep_roll
