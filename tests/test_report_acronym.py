"""Error 8: an acronym that is not upper-case, or has a LaTeX special character, used to break the report.

On 0.9.0 the .tex asked for ``MYRD_AT_figure*.pdf`` while the PDFs were written as ``myRd_at_figure*.pdf``
(so the figures were not found), and the acronym went into the text unescaped (``_`` stops pdflatex).
"""
from pathlib import Path
from types import SimpleNamespace

import assayinganomalies.reporting.latex as L


def _results(label):
    # make_res_to_print stores the acronym upper-cased (analytics/res_to_print.py)
    return SimpleNamespace(Text={"signalChar": label.upper()})


def test_figures_are_written_under_the_name_the_report_includes(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(L, "emit_all_figures", lambda results, out_dir, signal_char: seen.update(sc=signal_char) or {})
    for name in dir(L):
        if name.startswith("print_") and name not in ("print_tex_file", "print_signal_description_figure"):
            monkeypatch.setattr(L, name, lambda *a, **k: "")
    results = _results("myRd_at")
    tex_path = L.print_tex_file(results, tmp_path, signal_acronym="myRd_at")
    included = L.print_signal_description_figure(results).split("keepaspectratio]{")[1].split("}")[0]
    assert Path(tex_path).name == "myRd_at.tex"
    assert included == f"{seen['sc']}_figureSignalDescription" == "MYRD_AT_figureSignalDescription"


def test_acronym_is_escaped_in_text_but_not_in_file_names():
    tex = L.print_signal_description_figure(_results("myRd_at"))
    caption = next(line for line in tex.splitlines() if line.startswith("\\caption"))
    assert "MYRD\\_AT" in caption and "MYRD_AT" not in caption
    assert "{MYRD_AT_figureSignalDescription}" in tex


def test_plain_acronym_is_unchanged():
    tex = L.print_signal_description_figure(_results("MOM"))
    assert "{MOM_figureSignalDescription}" in tex and "Time series of MOM percentiles" in tex
