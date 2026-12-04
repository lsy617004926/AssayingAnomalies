"""Error 14: what 0.9.0 did with signal files and in-memory signals that are not quite right.

ISO dates, YYYYMMDD dates and blank dates gave tracebacks that named neither file nor row; repeated rows and
values that are not numbers were dropped without a word; an in-memory signal dated on last trading days lost
every month whose last trading day is not the last calendar day.
"""
import numpy as np
import pandas as pd
import pytest

from assayinganomalies.analytics.protocol import _resolve_test_signal
from assayinganomalies.signal_io import default_mpe_signal_info, get_anomaly_signals


def _load(tmp_path, text):
    path = tmp_path / "x.csv"
    path.write_text(text)
    return get_anomaly_signals(path, "permno", "dates")[0]


@pytest.mark.parametrize(
    "row, shown",
    [("10001,2020-01-31,1.0", "'2020-01-31'"), ("10001,20200131,1.0", "20200131"), ("10001,,1.0", "blank")],
)
def test_bad_date_names_file_line_and_value(tmp_path, row, shown):
    with pytest.raises(ValueError, match=rf"x\.csv: 1 of 2 row\(s\).*line 3, {shown}.*YYYYMM"):
        _load(tmp_path, f"permno,dates,x\n10001,202001,1.0\n{row}\n")


def test_repeated_row_is_reported_and_last_kept(tmp_path):
    with pytest.warns(UserWarning, match=r"1 row\(s\) repeat .*permno 10001, 202001"):
        panel = _load(tmp_path, "permno,dates,x\n10001,202001,1.0\n10001,202001,9.0\n")
    assert panel["x"].to_list() == [9.0]


def test_value_that_is_not_a_number_is_reported(tmp_path):
    with pytest.warns(UserWarning, match=r"1 value\(s\) of x are not numbers.*'abc'"):
        panel = _load(tmp_path, "permno,dates,x\n10001,202001,1.0\n10001,202002,abc\n")
    assert panel["x"].iloc[0] == 1.0 and np.isnan(panel["x"].iloc[1])


def test_clean_file_gives_no_warning(tmp_path, recwarn):
    panel = _load(tmp_path, "permno,dates,x\n10001,202001,1.0\n10001,202002,\n10002,202001,2.5\n")
    assert len(recwarn) == 0 and panel["x"].notna().sum() == 2


def test_in_memory_signal_on_last_trading_days_keeps_every_month():
    month_ends = pd.date_range("2019-01-31", periods=24, freq="ME")
    panel_index = pd.MultiIndex.from_product([month_ends, [10001]], names=["date", "permno"])
    trading_days = pd.date_range("2019-01-31", periods=24, freq="BME")
    assert (trading_days != month_ends).sum() == 7
    signal = pd.Series(1.0, index=pd.MultiIndex.from_product([trading_days, [10001]]))
    s = _resolve_test_signal(signal, default_mpe_signal_info(), panel_index=None, signal_column=None)
    assert s.reindex(panel_index).notna().all()
    assert len(signal) == 24 and signal.index.get_level_values(0).equals(trading_days.repeat(1))  # input untouched
