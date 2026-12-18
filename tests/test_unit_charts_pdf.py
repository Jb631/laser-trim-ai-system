"""A model's units as one PDF, a page each (2026-12-17).

V6's Model page saved the checked units' charts as one multi-page PDF ("Export charts (PDF)"; James,
2026-07-14: pick a subset, and PDF not image). The new screens saved one unit at a time, from its
window. "Charts to PDF" on the Units and Final test lists brings it back: the rows picked in the
list, else every row it shows, each drawn by the unit window's own function -- so a page and the
window never disagree. A row with nothing to draw is never dropped silently: a last page names it and
says why, and so does the line at the bottom of the window.
"""
import re
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from PySide6 import QtCore, QtWidgets

from test_model_parts import _trim
from test_qt_pages import DAY, _click, _settle, _track, qapp, win  # noqa: F401  (qapp, win: fixtures)


def pages(path) -> int:
    """The pages in a PDF matplotlib wrote (its page objects are never compressed)."""
    return len(re.findall(rb"/Type\s*/Page(?![s\w])", Path(path).read_bytes()))


def _db(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    db = DatabaseManager(tmp_path / "charts.db")
    for n in range(1, 5):                                # units 1-3 carry a sweep, unit 4 does not
        _track(db, _trim(db, "6607", n, "PASS", day=DAY + timedelta(days=n)), sweep=n < 4)
    return db


def _records(db, key="units"):
    from laser_trim_analyzer.gui.qt.model_data import ModelData
    s = ModelData(db, "6607").sheets[key]
    return [s.record[id(r)] for r in s.rows]


# ---- the file --------------------------------------------------------------------------------

def test_many_units_go_into_one_pdf_a_page_each(tmp_path):
    from laser_trim_analyzer.gui.qt.unit_chart import save_charts_pdf
    db = _db(tmp_path)
    recs = [r for r in _records(db) if r["serial"] != "4"]
    out = tmp_path / "three.pdf"
    assert save_charts_pdf(db, recs, out) == (3, [])
    assert pages(out) == 3                               # nothing left out: no closing page


def test_a_row_with_nothing_to_draw_is_named_on_a_last_page_with_why(tmp_path):
    from laser_trim_analyzer.gui.qt.unit_chart import save_charts_pdf
    db = _db(tmp_path)
    out, seen = tmp_path / "four.pdf", []
    written, left_out = save_charts_pdf(db, _records(db), out, progress=lambda d, n: seen.append((d, n)))
    assert written == 3 and len(left_out) == 1
    who, why = left_out[0]
    assert who == "Unit 4, 9 May 2026" and why == "This trim file has no stored sweep to draw."
    assert pages(out) == 4 and seen[-1] == (4, 4)


def test_the_last_page_says_how_many_were_left_out_and_each_ones_reason():
    from laser_trim_analyzer.gui.qt.unit_chart import left_out_pages
    figs = left_out_pages([("Unit 4, 9 May 2026", "This trim file has no stored sweep to draw.")], asked=4,
                          model="6607")
    text = " ".join(t.get_text() for f in figs for t in f.texts)
    assert len(figs) == 1 and "1 of the 4 rows asked for is not in this file" in text
    assert "Unit 4, 9 May 2026" in text and "This trim file has no stored sweep to draw." in text
    many = left_out_pages([(f"Unit {i}", "why") for i in range(95)], asked=100, model="6607")
    text = " ".join(t.get_text() for f in many for t in f.texts)
    assert len(many) == 3 and "95 of the 100 rows asked for are not in this file" in text
    assert all(f"Unit {i} " in text + " " for i in range(95))       # every one named, none cut off


def test_a_unit_whose_drawing_fails_is_left_out_and_named_never_the_whole_file(tmp_path, monkeypatch):
    import laser_trim_analyzer.gui.qt.unit_chart as uc
    db = _db(tmp_path)
    recs = [r for r in _records(db) if r["serial"] != "4"]
    real = uc.unit_figure

    def flaky(db_, rec, track_id=None):
        if rec["serial"] == "2":
            raise ValueError("a torn sweep")
        if rec["serial"] == "3":
            raise RuntimeError("x" * 300)
        return real(db_, rec, track_id)
    monkeypatch.setattr(uc, "unit_figure", flaky)
    out = tmp_path / "flaky.pdf"
    written, left_out = uc.save_charts_pdf(db, recs, out)
    why = dict(left_out)                                 # in the list's order: newest first
    assert written == 1 and [w for w, _ in left_out] == ["Unit 3, 8 May 2026", "Unit 2, 7 May 2026"]
    assert why["Unit 2, 7 May 2026"] == "It could not be drawn: ValueError: a torn sweep"
    long = why["Unit 3, 8 May 2026"]                     # a long error: one line on the page, the rest in the log
    assert len(long) <= 100 and long.endswith("… (see the log)")
    assert pages(out) == 2


# ---- the Model page ------------------------------------------------------------------------------

def _model(win, qapp, view):
    page = win.pages["model"]
    win.open_model("6607")
    assert _settle(qapp, lambda: page.data is not None and page.data.model == "6607")
    page.show_view(view)
    return page


def _pick(page, serials):
    g, sm = page.table.model(), page.table.selectionModel()
    for i, r in enumerate(g.view):
        if r[0] in serials:
            sm.select(g.index(i, 0), QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows)


def _save_to(monkeypatch, out, asked):
    def pick(_parent, _title, start, _filter):
        asked.append(start)
        return str(out), ""
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", pick)


def test_charts_to_pdf_sits_only_on_the_lists_that_open_a_units_chart(win, qapp):
    page = _model(win, qapp, 1)
    for view, has in ((1, False), (2, True), (3, True), (4, False)):     # Summary, Units, Final test, Smoothness
        page.show_view(view)
        page.repaint()
        assert any(k == "pdf" for _r, k, _a in page.hits) is has, view


def test_the_rows_picked_in_the_units_list_go_into_one_pdf(win, qapp, tmp_path, monkeypatch):
    page = _model(win, qapp, 2)
    _pick(page, {"12", "1"})
    out, asked = tmp_path / "picked.pdf", []
    _save_to(monkeypatch, out, asked)
    _click(qapp, page, "pdf")
    assert _settle(qapp, lambda: "Saved" in win.status.text()), win.status.text()
    assert asked and Path(asked[0]).name == "6607_units_charts_2.pdf"
    assert pages(out) == 2                               # unit 12's chart, then the page naming unit 1
    assert "Saved 1 chart to" in win.status.text() and "1 could not be drawn" in win.status.text()


def test_with_no_row_picked_every_row_the_list_shows_goes_in(win, qapp, tmp_path, monkeypatch):
    page = _model(win, qapp, 2)
    page.search.setText("fail")                          # the six failing files; unit 12 among them
    out, asked = tmp_path / "shown.pdf", []
    _save_to(monkeypatch, out, asked)
    _click(qapp, page, "pdf")
    assert _settle(qapp, lambda: "Saved" in win.status.text()), win.status.text()
    assert Path(asked[0]).name == "6607_units_charts_6.pdf" and pages(out) == 2
    assert "5 could not be drawn" in win.status.text()


def test_a_final_test_list_with_nothing_to_draw_says_so_and_lists_why(win, qapp, tmp_path, monkeypatch):
    page = _model(win, qapp, 3)
    out, asked = tmp_path / "ft.pdf", []
    _save_to(monkeypatch, out, asked)
    _click(qapp, page, "pdf")
    assert _settle(qapp, lambda: str(out) in win.status.text()), win.status.text()
    assert Path(asked[0]).name == "6607_final_tests_charts_12.pdf" and pages(out) == 1
    assert win.status.text().startswith("None of the 12 rows has a chart to draw")


def test_too_many_rows_for_one_file_asks_for_a_pick_and_writes_nothing(win, qapp, monkeypatch):
    import laser_trim_analyzer.gui.qt.unit_chart as uc
    page = _model(win, qapp, 2)
    monkeypatch.setattr(uc, "MAX_PDF_PAGES", 5)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *a, **k: pytest.fail("no file is asked for"))
    _click(qapp, page, "pdf")
    assert "13 rows" in win.status.text() and "up to 5" in win.status.text()


def test_no_button_of_a_list_is_hidden_under_its_search_box(win, qapp):
    """The search box is a real widget drawn over the page: a button it covers cannot be seen or
    clicked (Charts to PDF sat under it on the first render, 2026-12-17)."""
    page = _model(win, qapp, 1)
    for view in (1, 2, 3, 4):
        page.show_view(view)
        page.repaint()
        box, z = page.search.geometry(), page.zoom()
        for r, kind, _a in page.hits:
            if kind in ("copy", "export", "pdf"):
                at = QtCore.QRectF(r.topLeft() * z, r.bottomRight() * z).toRect()
                assert not box.intersects(at), (view, kind, box, at)
