"""Error 7: with several value columns and none named, 0.9.0 silently tested the first one.

A file written by ``df.to_csv(path)`` (pandas writes the row index by default) was tested on its index
column ``Unnamed: 0``, and the report was labelled MPE with the example's authors.
"""
import pandas as pd
import pytest

from assayinganomalies.analytics.protocol import _resolve_test_signal
from assayinganomalies.cli import _SIGNAL_INFO_FLAGS, _cli_signal_info

DF = pd.DataFrame(
    {"permno": [10001, 10002, 10001, 10002], "dates": [202001, 202001, 202002, 202002],
     "mysig": [0.5, -0.5, 0.7, -0.7]}
)


def _resolve(path, **given):
    info = _cli_signal_info(path, {k: given.get(k) for k in _SIGNAL_INFO_FLAGS})
    return _resolve_test_signal(path, info, panel_index=None, signal_column=None)


def test_file_with_index_column_is_refused_with_a_hint(tmp_path):
    path = tmp_path / "mysig.csv"
    DF.to_csv(path)  # header: ,permno,dates,mysig
    with pytest.raises(ValueError, match=r"2 value columns .*Unnamed: 0, mysig.*index=False"):
        _resolve(path)


def test_same_file_works_when_the_column_is_named(tmp_path):
    path = tmp_path / "mysig.csv"
    DF.to_csv(path)
    s = _resolve(path, SignalAcronym="mysig")
    assert s.name == "mysig" and s.to_list() == [0.5, -0.5, 0.7, -0.7]


def test_single_value_column_needs_no_name(tmp_path):
    path = tmp_path / "mysig.csv"
    DF.to_csv(path, index=False)
    s = _resolve(path)
    assert s.name == "mysig" and s.to_list() == [0.5, -0.5, 0.7, -0.7]
