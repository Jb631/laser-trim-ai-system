"""The new screens (gui/qt), driven WITHOUT a window: Qt's offscreen platform draws into memory,
so nothing appears on the screen and nothing takes the keyboard. A scratch database only.

What is pinned here: the window's pages show the app's own figures, a list is the export's rows
(sorted by value, narrowed by the search and by a drill-down), slow work comes back from its thread
and a result that arrives late is dropped, a run reads new files through the one pipeline, and
there is one app in the code.
"""
import os
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

os.environ["QT_QPA_PLATFORM"] = "offscreen"          # before PySide6 is imported: no window, ever
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from test_ft_unit_yield import _ft
from test_model_parts import _trim

DAY = datetime(2026, 5, 5, 9, 0)
NOW = datetime(2026, 6, 1)
PACKAGE = Path(__file__).resolve().parents[1] / "src" / "laser_trim_analyzer"


@pytest.fixture(scope="module")
def qapp():
    from laser_trim_analyzer.gui.qt import theme
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.load_fonts()
    app.setStyleSheet(theme.QSS)
    return app


def _settle(app, cond, seconds=30.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end and not cond():
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    return bool(cond())


class FakeConfig:
    """What the pages read from the config, and a save() that only counts."""
    def __init__(self, path):
        from laser_trim_analyzer.config import ActiveModelsConfig, IngestConfig, QualityLogsConfig
        self.ingest = IngestConfig()
        self.quality_logs = QualityLogsConfig()
        self.database = SimpleNamespace(path=str(path))
        self.active_models = ActiveModelsConfig(model_prices={}, cost_ratio=0.5)
        self.ml = SimpleNamespace(drift_sensitivity="standard", min_samples_for_training=20)
        self.saved = 0

    def save(self):
        self.saved += 1


def _track(db, analysis_id, *, r=1000.0, lin_pass=True, sweep=False):
    from laser_trim_analyzer.database.models import StatusType, TrackResult as DBTR
    arrays = {}
    if sweep:
        xs = [float(i) for i in range(11)]
        arrays = dict(position_data=xs, error_data=[0.001 * (i - 5) for i in range(11)],
                      upper_limits=[0.05] * 11, lower_limits=[-0.05] * 11, optimal_offset=0.0)
    with db.session() as s:
        s.add(DBTR(analysis_id=analysis_id, track_id="TRK1", sigma_gradient=0.01, sigma_threshold=0.05,
                   status=StatusType.PASS if lin_pass else StatusType.FAIL, sigma_pass=True,
                   linearity_pass=lin_pass, final_linearity_error_shifted=0.01, untrimmed_resistance=r * 0.8,
                   trimmed_resistance=r, resistance_change_percent=25.0, linearity_spec=0.05,
                   linearity_fail_points=0 if lin_pass else 3, **arrays))
        s.commit()


def _seeded(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    db = DatabaseManager(tmp_path / "qt_pages.db")
    for n in range(1, 13):                               # 6607: twelve units, the even ones fail
        ok = n % 2 == 1
        _track(db, _trim(db, "6607", n, "PASS" if ok else "FAIL", day=DAY + timedelta(days=n)),
               r=100.0 * n, lin_pass=ok, sweep=(n == 12))
        _ft(db, "6607", str(n), "PASS", when=DAY + timedelta(days=n, hours=3))
    # ...and unit 2 was cut again the same day and passed: first-pass and final yield now differ.
    _track(db, _trim(db, "6607", 2, "PASS", at="10-00 AM", day=DAY + timedelta(days=2, hours=2)), r=200.0)
    for letter, status in zip("AB", ("PASS", "FAIL")):   # 7953: two cups
        _track(db, _trim(db, f"7953-{letter}", 1, status), lin_pass=status == "PASS")
    return db


@pytest.fixture
def win(qapp, tmp_path):
    from laser_trim_analyzer.gui.qt.app import MainWindow
    db = _seeded(tmp_path)
    w = MainWindow(FakeConfig(tmp_path / "qt_pages.db"), db, now=NOW)
    w.resize(1500, 950)
    w.show()                                             # offscreen: shown to Qt, not to the screen
    assert _settle(qapp, lambda: w.pages["overview"].data is not None)
    yield w
    w.close()


def test_a_model_with_two_lots_charts_both_of_them():
    """2026-12-17, the QA render on the work data: a model with two lots (2,700 and 4,749 Ω) drew
    one lot on a scale a fraction of an ohm tall and the other "off the scale" -- the 10th and 90th
    percentile both picked the first lot. Both lots are on the scale now; with many lots, one far
    out still falls off it (the arrow), as before. Invented values."""
    from laser_trim_analyzer.gui.qt.model_page import lot_scale
    lo, hi, _spec = lot_scale([2700.0, 4749.0])
    assert lo < 2700.0 and hi > 4749.0
    lo, hi, _spec = lot_scale(sorted([100.0 + 0.1 * k for k in range(20)] + [1000.0]))
    assert lo < 100.0 and 102.0 < hi < 1000.0
    lo, hi, _spec = lot_scale([2700.0])                  # one lot: a scale around it, not a sliver
    assert hi - lo > 100.0


def test_a_lot_chart_says_when_far_out_lots_are_left_out_of_its_limits():
    """The limits leave a lot far out of family out of "normal" (ml/spc, 2026-12-17); the chart
    says how many, so the line under it never hides a lot from the reader."""
    from types import SimpleNamespace
    from laser_trim_analyzer.gui.qt.model_page import lot_note
    one = lot_note(SimpleNamespace(judged=True, baseline_left_out=1), 0)
    assert "limits are ±3σ of this model's own lots (1 outlying lot left out)" in one
    assert "(3 outlying lots left out)" in lot_note(SimpleNamespace(judged=True, baseline_left_out=3), 0)
    assert "left out" not in lot_note(SimpleNamespace(judged=True, baseline_left_out=0), 0)
    unjudged = lot_note(SimpleNamespace(judged=False, baseline_left_out=0), 2)
    assert "too few lots for limits (needs 8)" in unjudged and "2 off the scale (arrow)" in unjudged


def test_axis_labels_never_repeat_one_number():
    """The same render: the lot chart's axis read "2,700" three times -- ticks finer than the
    measurement's rounding. When the chart's own format would repeat a label, the ticks get the
    decimals their spacing needs; otherwise they read as the chart writes numbers."""
    from laser_trim_analyzer.gui.qt.theme import tick_texts
    whole = lambda v: f"{v:,.0f}"
    assert tick_texts([2699.95, 2700.0, 2700.05], whole) == ["2,699.95", "2,700.00", "2,700.05"]
    assert tick_texts([0.25, 0.5, 0.75], whole) == ["0.25", "0.50", "0.75"]
    assert tick_texts([2500.0, 3000.0, 3500.0], whole) == ["2,500", "3,000", "3,500"]


def test_every_module_of_the_new_screens_imports():
    """Every module of the app's screens imports."""
    import importlib
    names = sorted(p.stem for p in (PACKAGE / "gui" / "qt").glob("*.py") if p.stem != "__init__")
    assert {"app", "theme", "grid", "model_data", "model_page", "overview_data", "overview_page",
            "process_page", "settings_page", "unit_chart"} <= set(names)
    for name in names:
        importlib.import_module(f"laser_trim_analyzer.gui.qt.{name}")


def test_there_is_one_app_in_the_code():
    """James, 2026-12-17: "i dont want 2 or 3 apps living inside each other", and "no coworker ever
    got the app" -- the one reason the V6 screens and the packaging stayed. They are gone, and
    nothing in the app imports a Tk toolkit or depends on one."""
    import re
    root = PACKAGE.parents[1]
    gone = [p for p in ("src/laser_trim_analyzer/gui/v6", "src/laser_trim_analyzer/gui/widgets",
                        "src/laser_trim_analyzer/gui/pages", "src/laser_trim_analyzer/app.py",
                        "packaging", "scripts/build_exe.ps1") if (root / p).exists()]
    assert gone == [], gone
    tk = [p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*.py")
          if re.search(r"^\s*(import|from)\s+(_?tkinter|customtkinter)\b", p.read_text(encoding="utf-8"), re.M)]
    assert tk == [], tk
    for name in ("requirements-pinned.txt", "pyproject.toml"):
        assert "customtkinter" not in (root / name).read_text(encoding="utf-8").lower(), name


def test_the_launcher_and_the_pinned_set_carry_the_new_screens_library():
    root = PACKAGE.parents[1]
    pinned = (root / "requirements-pinned.txt").read_text()
    import PySide6
    assert f"PySide6-Essentials=={PySide6.__version__}" in pinned       # home and work run the same Qt
    bat = (root / "run_new.bat").read_text()
    starts = [ln.strip() for ln in bat.splitlines() if ln.strip().startswith(".venv\\Scripts\\python -m src")]
    assert f"PySide6-Essentials=={PySide6.__version__}" in bat and starts == [".venv\\Scripts\\python -m src"]
    assert bat.isascii()
    # One app, one launcher a system (James, 2026-12-17: "i dont want 2 or 3 apps living inside each other").
    # (launch_app.command is a local, git-ignored file on the Mac; it runs `python -m src`, so the app.)
    gone = [n for n in ("run_v6.bat", "run_v5.bat", "launch_v6.command") if (root / n).exists()]
    assert gone == [], gone


def test_the_overview_shows_the_apps_unit_yields_and_one_row_per_model(win):
    from laser_trim_analyzer.core.yield_stats import compute_ft_unit_yield, compute_unit_yield
    page = win.pages["overview"]
    d = page.data
    assert d.failed == {}
    u, f = compute_unit_yield(win.db, d.cutoff), compute_ft_unit_yield(win.db, d.cutoff)
    assert d.tiles["trim"]["big"] == f"{u['final_yield']:.1f}" == "57.1"            # 8 of 14 units, not 7 (first pass)
    assert "14 units" in d.tiles["trim"]["small"] and "first-pass 50.0%" in d.tiles["trim"]["small"]
    assert d.tiles["ft"]["big"] == f"{f['final_yield']:.1f}" == "100.0"
    sheet = d.sheet
    assert sorted(r[0] for r in sheet.rows) == ["6607", "7953"]          # the cups are under their model
    row = next(r for r in sheet.rows if r[0] == "7953")
    assert row[sheet.col("Units trimmed")] == 2 and row[sheet.col("Stored under")] == "7953-A, 7953-B"
    assert page.table.model().rowCount() == 2
    image = page.grab().toImage()
    assert not image.isNull() and image.pixelColor(5, 5) != image.pixelColor(image.width() // 2, 150)


def test_the_overview_list_switches_between_models_stations_and_months(win, qapp):
    page = win.pages["overview"]
    assert page.grid.sheet.key == "models"
    page.clicked("view", 1)
    assert page.grid.sheet.key == "line" and page.grid.sheet.cols[0].title == "Model"
    assert sorted(r[0] for r in page.grid.sheet.rows) == ["6607", "7953"]     # every model along the line
    page.clicked("view", 2)
    assert page.grid.sheet.key == "months" and page.grid.sheet.rows[0][0].startswith("May 2026")
    page._open_row(page.table.model().index(0, 0))          # a month is not a model: nothing opens
    assert win.pages["model"].data is None
    page.clicked("period", 2)                                # a new period keeps the list chosen
    assert _settle(qapp, lambda: page.data is not None and page.data.days == 365)
    assert page.grid.sheet.key == "months"


def test_the_overview_drift_watch_says_which_empty_an_empty_list_is(win, qapp):
    """The pages' database has no trained drift watch: the list is empty, and the line under it says
    the watch was never trained -- never a blank that reads as "nothing is drifting"."""
    page = win.pages["overview"]
    page.clicked("view", 3)
    assert page.grid.sheet.key == "drift" and page.grid.sheet.rows == []
    assert page.data.drift_note.startswith("The drift watch has not been trained yet")
    shown = []
    real = page.list_head
    page.list_head = lambda p, W, H, title, hint, **k: (shown.append(hint), real(p, W, H, title, hint, **k))
    page.grab()
    assert shown and shown[-1].startswith("The drift watch has not been trained yet")


def test_a_model_opens_from_the_overview_with_its_lists_and_figures(win, qapp):
    page = win.pages["model"]
    win.pages["overview"]._open_row(win.pages["overview"].table.model().index(0, 0))
    assert _settle(qapp, lambda: page.data is not None)
    assert page.data.model in ("6607", "7953")
    win.open_model("6607")
    assert _settle(qapp, lambda: page.data is not None and page.data.model == "6607")
    assert win.stack.currentWidget() is page and win.rail.current == "model"
    assert page.tiles["trim"]["big"] == "58.3" and "12 units" in page.tiles["trim"]["small"]      # 7 of 12
    assert len(page.grids["units"].view) == 13 and len(page.grids["final_test"].view) == 12       # 13 files, 12 units
    assert [it["m"].name for it in page.items][page.sel] == "Trimmed resistance"
    assert not page.grab().toImage().isNull()


def test_a_list_opens_in_its_own_order_newest_first_until_a_heading_is_clicked(win, qapp):
    """Switching sorting on makes Qt ask for a sort by column -1 ("none"). That is the list's own
    order -- newest first -- not a sort by the last column (the file path), which is what it was."""
    page = win.pages["model"]
    win.open_model("6607")
    assert _settle(qapp, lambda: page.data is not None)
    for view, first in ((2, ["12", "11", "10"]), (3, ["12", "11", "10"])):       # Units, Final test
        page.show_view(view)
        g = page.table.model()
        assert [r[0] for r in g.view][:3] == first, view
    page.show_view(2)
    g = page.table.model()
    page.table.sortByColumn(g.sheet.col("Serial"), Qt.AscendingOrder)
    assert [r[0] for r in g.view][:2] == ["1", "10"]                             # a heading was clicked
    page.table.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)        # ...and un-clicked
    assert [r[0] for r in g.view][:3] == ["12", "11", "10"]
    page.search.setText("pass")                                                  # narrowing keeps the order
    assert [r[0] for r in g.view][:3] == ["11", "9", "7"]


def test_a_list_is_sorted_by_value_narrowed_by_the_search_and_copied_with_its_headings(win, qapp):
    page = win.pages["model"]
    win.open_model("6607")
    assert _settle(qapp, lambda: page.data is not None)
    page.show_view(2)                                    # Units
    g = page.table.model()
    col = g.sheet.col("Trimmed resistance")
    page.table.sortByColumn(col, Qt.DescendingOrder)
    assert [r[col] for r in g.view][:3] == [1200.0, 1100.0, 1000.0]     # as numbers: as text, 900 would lead
    page.search.setText("fail")
    assert len(g.view) == 6 and all(r[g.sheet.col("Status")] == "FAIL" for r in g.view)
    lines = g.tsv().split("\n")
    assert lines[0].split("\t")[:3] == ["Serial", "Date", "Status"] and len(lines) == 7
    page.search.setText("")
    assert len(g.view) == 13


def _heading_px(text) -> int:
    from PySide6 import QtGui
    from laser_trim_analyzer.gui.qt import theme
    fm = QtGui.QFontMetrics(theme.font(11.5))
    return max(fm.horizontalAdvance(line) for line in text.split("\n"))


def test_a_long_heading_takes_two_lines_so_a_column_of_numbers_is_not_as_wide_as_its_title(qapp):
    """A column was as wide as its heading on one line, so nine columns of short numbers ran off the
    right of every screen and the plant list's dollars sat behind a sideways scroll."""
    from laser_trim_analyzer.gui.qt.grid import Grid, make_table, show_grid, two_lines
    from laser_trim_analyzer.gui.qt.model_data import Col, Sheet
    long = "Final test first-pass yield %"
    sheet = Sheet("x", "x", [Col("Model"), Col(long, "pct"), Col("Units", "int"),
                             Col("Stored under"), Col("Unbreakable_heading_of_one_word", "int")],
                  [["8232-1", 60.3, 184, "four names a good deal longer than the heading", 1], ["7458", 32.7, 49, "", 2]])
    table, grid = make_table(None), Grid(sheet)
    show_grid(table, grid)
    shown = [grid.headerData(k, Qt.Horizontal, Qt.DisplayRole) for k in range(5)]
    assert shown[1].count("\n") == 1 and shown[1].replace("\n", " ") == long        # the same words, on two lines
    assert _heading_px(shown[1]) < _heading_px(long) * 0.75                           # ...broken near the middle
    assert _heading_px(shown[1]) + 16 <= table.columnWidth(1) < _heading_px(long)     # both lines fit; narrower than one line
    assert shown[0] == "Model" and shown[2] == "Units"
    assert shown[3] == "Stored under"                    # two words that FIT their column stay on one line
    assert shown[4] == "Unbreakable_heading_of_one_word"                              # one word cannot be broken...
    assert table.columnWidth(4) >= _heading_px(shown[4]) + 16                         # ...so its column keeps its width
    assert table.columnWidth(3) >= _heading_px("four names a good deal longer than the heading")   # contents still set the width
    from PySide6 import QtGui
    from laser_trim_analyzer.gui.qt import theme
    two = 2 * QtGui.QFontMetrics(theme.font(11.5)).lineSpacing()
    assert table.horizontalHeader().minimumHeight() >= two + 18                       # room for both lines
    assert grid.tsv().splitlines()[0].split("\t")[1] == long                      # a copy keeps the title on one line
    # a list whose headings all fit keeps the one-line heading row
    short = Sheet("y", "y", [Col("Model"), Col("Units", "int")], [["8232-1", 184]])
    show_grid(table, Grid(short))
    assert table.horizontalHeader().minimumHeight() < two
    # the break is the one that makes the longer line shortest
    width = lambda t: len(t)
    assert two_lines("Lost at final test, 90 days ($, every failed test)", width) == "Lost at final test, 90\ndays ($, every failed test)"
    assert two_lines("Units trimmed", width) == "Units\ntrimmed" and two_lines("Model", width) == "Model"


def test_the_plant_list_shows_every_figure_through_the_dollars_without_scrolling_sideways(win, qapp):
    """The app's own figures, through the dollars, fit at every size. The quality logs' figures come
    right after them (K7, 2026-12-17) -- all in view on a 1920 screen, a short scroll on a laptop --
    and only words come after those."""
    from laser_trim_analyzer.gui.qt.overview_data import LOG_COLUMNS
    page = win.pages["overview"]
    sheet = page.data.sheet
    last = next(i for i, c in enumerate(sheet.cols) if c.title.startswith("Lost at final test"))
    logs = [t for _s, t in LOG_COLUMNS]
    assert [c.title for c in sheet.cols[last + 1:]] == logs + ["Stored under", "Note"]
    for size in ((1920, 1080), (1472, 899), (1366, 768), (1280, 720)):
        win.resize(*size)
        qapp.processEvents()
        room = page.table.viewport().width()
        need = sum(page.table.columnWidth(k) for k in range(last + 1))
        assert 300 < need <= room, f"{size}: the figures need {need} px and the list has {room}"
        if size == (1920, 1080):
            every = sum(page.table.columnWidth(k) for k in range(last + 1 + len(logs)))
            assert every <= room, f"{size}: every figure needs {every} px and the list has {room}"


def test_a_bar_of_the_spread_opens_the_readings_in_it_and_clearing_brings_the_rest_back(win, qapp):
    page = win.pages["model"]
    win.open_model("6607")
    assert _settle(qapp, lambda: page.data is not None)
    item = page.items[page.sel]
    k = max(range(len(item["hist"]["bins"])), key=lambda i: item["hist"]["bins"][i])
    page.drill_bin(k)
    g = page.grids["units"]
    assert page.view == 2 and page.focus["label"].startswith("readings")
    assert len(g.view) == item["hist"]["bins"][k] < 13
    page.clicked("clear", 0)
    assert page.focus is None and len(g.view) == 13


def test_a_result_that_arrives_after_another_model_was_asked_for_is_dropped(win, qapp, monkeypatch):
    import laser_trim_analyzer.gui.qt.app as qt_app
    real, late = qt_app.ModelData, threading.Event()

    def first_one_is_slow(db, name, **kw):
        if name == "6607":
            time.sleep(0.4)                              # ...so it comes back AFTER the model asked for second
        data = real(db, name, **kw)
        if name == "6607":
            late.set()
        return data
    monkeypatch.setattr(qt_app, "ModelData", first_one_is_slow)
    page = win.pages["model"]
    win.open_model("6607")
    win.open_model("7953")                               # asked for before the first has come back
    assert _settle(qapp, lambda: page.data is not None and page.data.model == "7953")
    assert _settle(qapp, late.is_set)
    _settle(qapp, lambda: False, 0.3)                    # let the late result be delivered
    assert page.data.model == "7953" and page.data.part_choices == ["7953-A", "7953-B"]
    win.open_model("7953", "7953-B")                     # one cup alone
    assert _settle(qapp, lambda: page.data.part == "7953-B")
    assert page.tiles["trim"]["big"] == "0.0" and "7953-B alone" in page.tiles["trim"]["small"]


def _click(qapp, page, kind, arg=None):
    """A real mouse press where the page drew something clickable -- through Qt's own event, at
    window pixels, so the scaling of a page drawn smaller than its layout is exercised too."""
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    page.repaint()                                       # what can be clicked is what was last drawn
    rect = next(r for r, k, a in page.hits if k == kind and (arg is None or a == arg))
    at = rect.center() * page.zoom()
    QTest.mouseClick(page, Qt.LeftButton, Qt.NoModifier, QPoint(int(at.x()), int(at.y())))
    qapp.processEvents()


def test_the_overview_exports_its_summary_for_the_period_on_screen(win, qapp, tmp_path, monkeypatch):
    """"Export summary…" on the Overview writes the plant summary workbook of the period shown --
    off the window's thread -- and the status bar says where it went."""
    openpyxl = pytest.importorskip("openpyxl")
    page = win.pages["overview"]
    asked = []
    out = tmp_path / "plant summary.xlsx"

    def pick(_parent, _title, start, _filter):
        asked.append(start)
        return str(out), ""
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", pick)
    _click(qapp, page, "export")
    assert _settle(qapp, lambda: out.exists() and "Saved" in win.status.text())
    assert asked and asked[0].endswith(".xlsx") and "90 days" in Path(asked[0]).name
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["Summary", "Model by model", "Stations along the line", "Station by station",
                             "Month by month", "Drift watch"]
    summary = " ".join(str(v) for r in wb["Summary"].iter_rows(values_only=True) for v in r if v is not None)
    assert page.data.span in summary


def test_the_mouse_reaches_what_is_drawn_on_a_window_smaller_than_the_layout(win, qapp):
    page = win.pages["model"]
    win.resize(1180, 760)                                # smaller than the layout: the page is drawn scaled down
    win.open_model("6607")
    assert _settle(qapp, lambda: page.data is not None)
    assert page.zoom() < 1.0
    assert page.view == 0
    _click(qapp, page, "view", 2)                        # the Units tab
    assert page.view == 2 and page.table.isVisible()
    _click(qapp, page, "view", 0)
    assert page.view == 0 and not page.table.isVisible()
    before = page.period
    other = next(a for _r, k, a in page.hits if k == "period" and a != before)
    _click(qapp, page, "period", other)
    assert page.period == other
    overview = win.pages["overview"]                     # ...and on the plant page: the period control
    win.show_page("overview")
    assert _settle(qapp, lambda: overview.data is not None)
    _click(qapp, overview, "period", 3)                  # All
    assert overview.period == 3
    assert _settle(qapp, lambda: overview.data is not None and overview.data.days is None)
    from PySide6.QtTest import QTest
    QTest.mouseClick(win.rail, Qt.LeftButton, Qt.NoModifier, win.rail._rect(4).center().toPoint())   # Settings
    assert win.rail.current == "settings" and win.stack.currentWidget() is win.pages["settings"]


def test_slow_work_runs_off_the_windows_thread_and_its_result_comes_back_on_it(win, qapp):
    seen = {}

    def work():
        seen["work"] = threading.current_thread()
        return 7

    def then(result, error):
        seen["then"] = threading.current_thread()
        seen["got"] = (result, error)
    win.background(work, then)
    assert _settle(qapp, lambda: "then" in seen)
    assert seen["work"] is not threading.main_thread()
    assert seen["then"] is threading.main_thread()       # a widget may only be touched from here
    assert seen["got"] == (7, None)
    seen.clear()
    win.background(lambda: 1 / 0, then)                  # a failure is handed back, never swallowed
    assert _settle(qapp, lambda: "then" in seen)
    assert seen["got"][0] is None and isinstance(seen["got"][1], ZeroDivisionError)


def test_a_name_with_nothing_on_record_says_so(win, qapp):
    page = win.pages["model"]
    win.open_model("0000")
    assert _settle(qapp, lambda: "Nothing is on record" in page.message)
    assert page.data is None


def test_typing_part_of_a_model_number_finds_it():
    from laser_trim_analyzer.gui.qt.app import match_models
    models = [("6607", 900), ("8232-1", 500), ("7660", 40), ("8660", 7)]
    assert [m for m, _n in match_models(models, "66")] == ["6607", "7660", "8660"]     # starts-with first
    assert match_models(models, "  ") == models and match_models(models, "zz") == []


def test_a_units_document_is_the_apps_own_chart_and_a_row_without_a_sweep_says_so(win, qapp):
    from laser_trim_analyzer.gui.qt.unit_chart import figure_image, unit_figure
    page = win.pages["model"]
    win.open_model("6607")
    assert _settle(qapp, lambda: page.data is not None)
    g = page.grids["units"]
    by_serial = {r[0]: g.sheet.record[id(r)] for r in g.sheet.rows}
    fig, data, said = unit_figure(win.db, by_serial["12"])
    assert fig is not None and len(data["error_data"]) == 11 and "final test" in said.lower()
    image = figure_image(fig)
    assert image.width() > 800 and image.height() > 600
    fig2, data2, said2 = unit_figure(win.db, by_serial["1"])
    assert (fig2, data2, said2) == (None, None, "This trim file has no stored sweep to draw.")
    ft = page.grids["final_test"]
    assert unit_figure(win.db, ft.record(0)) == (None, None, "This final test has no stored sweep to draw.")


def test_process_new_files_runs_the_one_pipeline_and_the_figures_reload(win, qapp, tmp_path, monkeypatch):
    import laser_trim_analyzer.database as dbpkg
    import laser_trim_analyzer.database.manager as mgr
    from laser_trim_analyzer.config import Config
    monkeypatch.setattr(mgr, "_db_manager", win.db)      # anything that asks for "the" database gets this one
    monkeypatch.setattr(dbpkg, "_db_manager", win.db, raising=False)
    cfg = Config()                                       # the processor's settings; never saved
    cfg.database.path = Path(win.config.database.path)
    win.config = cfg
    page = win.pages["process"]
    win.show_page("process")
    assert page.start() is False                         # no folders remembered: nothing to run
    empty = tmp_path / "share"
    empty.mkdir()
    reloads = []
    monkeypatch.setattr(win, "data_changed", lambda: reloads.append(1))
    assert page.start([str(empty)]) is True
    assert page.running and not page.go.isEnabled() and win.rail.busy
    assert page.start([str(empty)]) is False             # one run at a time
    assert _settle(qapp, lambda: not page.running, 60)
    assert page.go.isEnabled() is False and page.one.isEnabled() and not win.rail.busy     # still no remembered folders
    assert "1 folder" in page.summary.text() and reloads == [1]


def test_a_run_that_breaks_says_so_gives_the_buttons_back_and_the_next_run_starts_clean(win, qapp, tmp_path, monkeypatch):
    import laser_trim_analyzer.gui.qt.process_page as pp
    from laser_trim_analyzer.core.ingest_run import IngestReport
    page = win.pages["process"]
    win.show_page("process")
    folder = tmp_path / "share"
    folder.mkdir()
    monkeypatch.setattr(win, "data_changed", lambda: None)

    def breaks(*a, **k):
        raise OSError("invented: the share went away")
    monkeypatch.setattr(pp.ingest_run, "run_folders", breaks)
    assert page.start([str(folder)]) is True
    assert _settle(qapp, lambda: not page.running)
    assert page.summary.text() == "Stopped: OSError: invented: the share went away"
    assert page.summary.property("role") == "bad"                    # drawn as a failure, not as a result
    assert page.one.isEnabled() and not page.stop_btn.isEnabled() and not win.rail.busy
    assert "error" in win.status.text()
    monkeypatch.setattr(pp.ingest_run, "run_folders", lambda *a, **k: IngestReport())
    assert page.start([str(folder)]) is True
    assert page.summary.text() == "" and page.summary.property("role") in (None, "")     # the old failure is gone
    assert _settle(qapp, lambda: not page.running)
    assert page.summary.property("role") in (None, "") and not page.summary.text().startswith("Stopped")


def test_the_folder_list_is_the_configs_and_every_change_is_saved(win, tmp_path):
    page = win.pages["settings"]
    win.show_page("settings")
    a, b = tmp_path / "laser", tmp_path / "final test"
    a.mkdir()
    b.mkdir()
    assert page.add_folder(str(a)) and page.add_folder(str(b)) and not page.add_folder(str(a))
    assert win.config.ingest.folders == [str(a), str(b)] and win.config.saved == 2
    page.folders.setCurrentRow(1)
    page.move(-1)
    assert win.config.ingest.folders == [str(b), str(a)] and win.config.saved == 3
    page.folders.setCurrentRow(0)
    page.remove()
    assert win.config.ingest.folders == [str(a)] and page.folders.count() == 1
    page.show_section("copy")
    assert "Database:" in page.facts.text() and "PySide6" in page.facts.text()


def test_the_entry_point_starts_the_new_screens_on_the_apps_own_database(monkeypatch):
    import laser_trim_analyzer.database.manager as mgr
    import laser_trim_analyzer.gui.qt.app as qt_app
    from laser_trim_analyzer.__main__ import main
    seen = {}

    def fake_run(config):
        seen["allowed"] = mgr._default_database_allowed
        seen["config"] = config
        return 0
    monkeypatch.setattr(mgr, "_default_database_allowed", False)     # put back after the test, whatever main() does
    monkeypatch.setattr(qt_app, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["laser_trim_analyzer"])                # no flag: the new screens
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 0 and seen["allowed"] is True and seen["config"] is not None


def test_a_words_cell_shows_in_full_on_hover_and_a_figure_does_not_need_to(qapp):
    from laser_trim_analyzer.gui.qt.grid import Grid
    from laser_trim_analyzer.gui.qt.model_data import Col, Sheet
    long = "RMA list: units returned for a problem with the unit · not counted: 110 cause not decided yet"
    g = Grid(Sheet("x", "x", [Col("Station"), Col("Units lost", "int"), Col("Counted from")], [["Returns", 286, long]]))
    assert g.data(g.index(0, 2), Qt.ToolTipRole) == long
    assert g.data(g.index(0, 1), Qt.ToolTipRole) is None
    g2 = Grid(Sheet("x", "x", [Col("Counted from")], [[None]]))
    assert g2.data(g2.index(0, 0), Qt.ToolTipRole) is None


def test_month_by_month_draws_each_stations_yield_over_the_list_and_a_bar_finds_its_row(win, qapp):
    """V6's company trend chart and its mini trends, on the unit rule: a panel a station over the
    Month by month list, the list pushed down below it -- never under it -- and only on that list."""
    page = win.pages["overview"]
    page.clicked("view", 0)
    page.repaint()
    assert not any(k == "month" for _r, k, _a in page.hits)
    normal_top = page.table.geometry().top()
    page.clicked("view", 2)
    page.repaint()
    bars = [(r, a) for r, k, a in page.hits if k == "month"]
    months = len(page.data.views["months"].rows)
    assert len(bars) == months * len(page.data.month_trends) and months >= 1
    lowest = max(r.bottom() for r, _a in bars) * page.zoom()
    assert page.table.geometry().top() > lowest > normal_top
    label, tip = bars[-1][1]
    assert label == "May 2026" and tip.startswith("Final test, May 2026")
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    at = bars[-1][0].center() * page.zoom()
    QTest.mouseClick(page, Qt.LeftButton, Qt.NoModifier, QPoint(int(at.x()), int(at.y())))
    assert page.search.text() == "May 2026" and len(page.grid.view) == 1
    page.clicked("view", 0)                                  # a list with nothing drawn over it
    assert page.table.geometry().top() == normal_top


def test_station_by_station_draws_a_card_a_station_over_every_model_and_a_card_ranks_its_station(win, qapp):
    """The screen James saw on 2026-12-16, in the app (he looked for it at work on 2026-12-18): the
    line in his order as seven cards over every model, each cell lost of checked with its rate; a
    card clicked ranks the models by that station. Only on that list: the others keep their rows."""
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    from laser_trim_analyzer.gui.qt.grid import LossCell
    page = win.pages["overview"]
    page.clicked("view", 0)
    page.repaint()
    assert not any(k == "station" for _r, k, _a in page.hits)
    normal_top, normal_row = page.table.geometry().top(), page.table.verticalHeader().defaultSectionSize()
    page.clicked("view", 1)
    page.repaint()
    cards = [(r, a) for r, k, a in page.hits if k == "station"]
    heads = [c.title for c in page.grid.sheet.cols]
    assert [heads[col] for _r, (col, _tip) in cards] == ["Element plate", "Element machined", "Laser trim",
                                                         "Sub-assembly", "Final test", "Final inspection", "Returns"]
    assert all(a.left() < b.left() for (a, _x), (b, _y) in zip(cards, cards[1:]))      # left to right, in order
    lowest = max(r.bottom() for r, _a in cards) * page.zoom()
    assert page.table.geometry().top() > lowest > normal_top                            # the list is below them
    assert all(isinstance(page.table.itemDelegateForColumn(k), LossCell) for k in range(1, 8))
    assert page.table.verticalHeader().defaultSectionSize() > normal_row                # room for the rate bar
    trim_tip = cards[2][1][1]
    assert "Laser trim" in trim_tip and "unit rule" in trim_tip
    at = cards[2][0].center() * page.zoom()
    QTest.mouseClick(page, Qt.LeftButton, Qt.NoModifier, QPoint(int(at.x()), int(at.y())))
    header = page.table.horizontalHeader()
    assert header.sortIndicatorSection() == 3 and header.sortIndicatorOrder() == Qt.DescendingOrder
    lost = [r[3].lost for r in page.grid.view if r[3] is not None]
    assert lost == sorted(lost, reverse=True) and lost
    page.clicked("view", 0)
    assert page.table.geometry().top() == normal_top
    assert page.table.verticalHeader().defaultSectionSize() == normal_row
    assert not any(isinstance(page.table.itemDelegateForColumn(k), LossCell) for k in range(page.grid.columnCount()))
