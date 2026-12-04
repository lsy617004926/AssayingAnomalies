"""_lasso_fit_month against the 0.9.0 preparation of a window, written out step by step."""

import os

import numpy as np
import pytest

from assayinganomalies.analytics import results as R

ROLL = 3
N_PER_MONTH = 400
N_MONTHS = 5
N_ANOMS = 8


def _panel(kind):
    rng = np.random.default_rng(0)
    n = N_PER_MONTH * N_MONTHS
    month = np.repeat(np.arange(N_MONTHS), N_PER_MONTH)
    x = rng.random((n, N_ANOMS))
    y = 0.05 * (x[:, 0] - x[:, 1]) + rng.normal(0, 0.1, n)
    if kind in ("dropped_column", "holes"):
        x[:, 3] = 0.0                                   # a column with no information
    if kind == "holes":
        x[rng.random(x.shape) < 0.05] = np.nan          # missing values
        x[:, 5] = np.nan                                # a column that is missing throughout
    starts = np.searchsorted(month, np.arange(N_MONTHS), side="left")
    ends = np.searchsorted(month, np.arange(N_MONTHS), side="right")
    x_now = x + 0.0
    if kind == "holes":
        x_now[month == 4, 2] = np.nan                   # forecast month lacks one signal
    return dict(
        x_train=x, y_train=y, x_now=x_now, train_start=starts, train_end=ends,
        now_start=starts, now_end=ends, roll_window=ROLL, random_state=0,
        n_anoms=N_ANOMS, cv_mode="shuffled", train_month=month,
    )


def _as_in_0_9_0(i, kw):
    """The window preparation of 0.9.0, then the same LassoCV call."""
    lo, hi = int(kw["train_start"][i - ROLL + 1]), int(kw["train_end"][i])
    y = np.asarray(kw["y_train"][lo:hi], dtype=float)
    X = np.asarray(kw["x_train"][lo:hi], dtype=float)
    col_ok = []
    for j in range(N_ANOMS):
        col = X[:, j]
        finite = col[np.isfinite(col)]
        if finite.size > 0 and np.nansum(np.abs(finite)) != 0:
            col_ok.append(j)
    col_ok = np.asarray(col_ok, dtype=np.intp)
    X_raw = X[:, col_ok]
    col_means = np.nanmean(X_raw, axis=0)
    X_use = X_raw
    inds = np.where(~np.isfinite(X_use))
    if inds[0].size:
        X_use = X_use.copy()
        X_use[inds] = np.take(col_means, inds[1])
    row_ok = np.isfinite(y) & np.isfinite(X_use).all(axis=1)
    coef = R._lasso_coef_shuffled(X_use[row_ok], y[row_ok], 0)
    beta = np.full(N_ANOMS, np.nan)
    beta[col_ok] = coef
    ns, ne = int(kw["now_start"][i]), int(kw["now_end"][i])
    X_now = np.asarray(kw["x_now"][ns:ne][:, col_ok], dtype=float)
    inds = np.where(~np.isfinite(X_now))
    if inds[0].size:
        X_now = X_now.copy()
        means = np.nanmean(X_now, axis=0)
        means = np.where(~np.isfinite(means), col_means, means)
        X_now[inds] = np.take(means, inds[1])
    return beta, X_now @ coef


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", ["clean", "dropped_column", "holes"])
def test_fit_month_is_unchanged(kind):
    kw = _panel(kind)
    for i in (2, 4):
        _, beta, eret = R._lasso_fit_month(i, **kw)
        ref_beta, ref_eret = _as_in_0_9_0(i, kw)
        assert np.array_equal(beta, ref_beta, equal_nan=True)
        assert np.array_equal(eret, ref_eret, equal_nan=True)
        assert np.isfinite(beta).sum() >= 6 and np.nansum(np.abs(beta)) > 0


def test_spawn_context_turns_off_numpy_huge_pages_unless_set(monkeypatch):
    monkeypatch.delenv("NUMPY_MADVISE_HUGEPAGE", raising=False)
    R.spawn_context()
    assert os.environ["NUMPY_MADVISE_HUGEPAGE"] == "0"
    monkeypatch.setenv("NUMPY_MADVISE_HUGEPAGE", "1")
    R.spawn_context()
    assert os.environ["NUMPY_MADVISE_HUGEPAGE"] == "1"
