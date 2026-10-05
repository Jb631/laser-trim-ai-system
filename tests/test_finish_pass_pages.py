"""The finish pass on the pages (option B, 2026-10-04): names, dates, numbers, buttons, the Model
page's top, the charts and the Process page.

James, with Task Manager TMOG open: "now this is an example of a finished peice of solftware". The
screenshots taken that day (docs/superpowers/specs/2026-10-04-option-b-design.md, "The finish list")
found three date formats, a page called two names, 0.005201 beside 0.011, flat text dressed as
buttons, bright blue dropdown arrows, four lines of red and grey before a chart, a fail-rate axis to
125% and a run-on line of network paths. Each test here pins one of those gone. Every example value
is invented.
"""
import ast
import pathlib
import re
from datetime import datetime

import pytest

V6 = pathlib.Path(__file__).resolve().parents[1] / "src/laser_trim_analyzer/gui/v6"


def _walk(widget):
    """Every widget Tk has under `widget` -- tkinter's own winfo_children (CustomTkinter's hides a
    tab view's tabs and a widget's internal parts)."""
    import tkinter
    yield widget
    for child in tkinter.Misc.winfo_children(widget):
        yield from _walk(child)


def _texts(widget):
    out = []
    for w in _walk(widget):
        try:
            text = w.cget("text")
        except Exception:
            continue
        if isinstance(text, str) and text:
            out.append(text)
    return out


def _shown_literals(path: pathlib.Path):
    """Every string literal in `path` a person could be SHOWN: not a docstring, and not the message
    of a logging call (a log line is never on screen -- "Dashboard: yield query failed" stays a
    log key)."""
    tree = ast.parse(path.read_text())
    hidden = {id(node.value) for node in ast.walk(tree)
              if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("debug", "info", "warning", "error", "exception")):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant):
                    hidden.add(id(sub))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in hidden:
            yield node.lineno, node.value


# ---- 1. "Company trends" everywhere (the page the Overview's link opens) ---------------------

def test_the_company_trends_page_is_called_company_trends(make_app):
    """The Overview's link says "Company trends" and the page it opened was titled "Dashboard". The
    key stays "dashboard" (every deep link navigates by key); what a person reads changes."""
    app = make_app()
    page = app.page_container.get_page("dashboard")
    assert page.page_title == "Company trends"
    app.show_page("dashboard")
    page.reload_now()
    assert not [t for t in _texts(page) if "Dashboard" in t]


def test_no_screen_in_the_app_says_dashboard():
    """Every string a V6 screen can show -- the stats table's note about where unit yield lives, the
    database clean-up's "open it again" line -- names the page "Company trends".

    app.py is left out: it registers the page under its key and passes it the key's old word as a
    title, which the page no longer reads (it names itself -- the test above)."""
    offenders = [f"{p.relative_to(V6)}:{line}: {text[:60]!r}"
                 for p in V6.rglob("*.py") if p.name != "app.py"
                 for line, text in _shown_literals(p)
                 if "Dashboard" in text]
    assert not offenders, offenders


def test_the_scan_for_shown_text_skips_log_lines_and_docstrings_only(tmp_path):
    src = tmp_path / "x.py"
    src.write_text('"""Dashboard docstring."""\n'
                   'logger.exception("Dashboard: yield query failed")\n'
                   'label = "see the Dashboard"\n')
    assert [text for _line, text in _shown_literals(src)] == ["see the Dashboard"]


# ---- 2. "Settings → Backlog", never the Pricing card that merged into it (2026-09-20) ---------

def test_the_money_table_sends_you_to_settings_backlog(tk_root):
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.priorities_panel import PrioritiesPanel
    panel = PrioritiesPanel(tk_root, theme=ThemeManager(), on_row_click=lambda m: None)
    panel.set_rows([
        {"model": "INV-1", "ft_total": 40, "ft_fails": 4, "ft_fail_rate": 10.0,
         "price": 12.5, "dollar_impact": 25.0},
        {"model": "INV-2", "ft_total": 30, "ft_fails": 3, "ft_fail_rate": 10.0,
         "price": None, "dollar_impact": None}])
    said = " ".join(_texts(panel))
    assert "Settings → Backlog" in said
    assert "Pricing" not in said


def test_the_cost_priorities_docstring_names_the_backlog_card():
    from laser_trim_analyzer.core import cost_priorities
    doc = cost_priorities.__doc__
    assert not re.search(r"Settings\s*→\s*Pricing", doc)
    assert "Settings → Backlog" in doc


# ---- 3. One way to write a date: gui/v6/formats (320e2b6) -------------------------------------
# The app said "29 Sep 2026", "Jun 26, 2026" and "2026-07-07" on three pages, and its charts said
# "09/19/25" and a rotated "2025-10". An ISO or slashed date anywhere on screen is the old way.

_OLD_DATE = re.compile(r"\d{4}-\d{2}(-\d{2})?|\d{1,2}/\d{1,2}(/\d{2,4})?")


def test_an_axis_says_the_year_where_it_changes_or_once_up_front():
    """The year on January (the brief: "year on January ticks"); an axis that never reaches a new
    year says it on its first label. Never on both: "Nov 2025" beside "Jan 2026" collided on a
    narrow chart (test_spec3c_model's collision guard)."""
    from laser_trim_analyzer.gui.v6 import formats
    days = [datetime(2025, 12, 22), datetime(2025, 12, 29), datetime(2026, 1, 5), None]
    assert formats.axis_labels(days) == ["22 Dec", "29 Dec", "5 Jan 2026", "—"]
    months = [datetime(2025, 10, 1), datetime(2025, 11, 1), datetime(2026, 1, 1), "2026-02-01"]
    assert formats.axis_labels(months, "month") == ["Oct", "Nov", "Jan 2026", "Feb"]
    assert formats.axis_labels([datetime(2026, 7, 1), datetime(2026, 8, 1)], "month") == [
        "Jul 2026", "Aug"]
    assert formats.axis_labels([datetime(2026, 9, 1), datetime(2026, 9, 8)]) == ["1 Sep 2026", "8 Sep"]
    assert formats.axis_labels([datetime(2016, 1, 1), datetime(2018, 1, 1)], "year") == ["2016", "2018"]


def test_the_stats_tables_line_dates_its_window_the_apps_way():
    """"238 track measurements since Jun 26, 2026" (the Units tab, 2026-10-04). core/model_stats
    writes it -- the Excel sheet prints the same words -- so it keeps its own copy of the day rule,
    pinned here to the one in gui/v6/formats."""
    from laser_trim_analyzer.core import model_stats
    from laser_trim_analyzer.core.model_stats import ModelStats
    from laser_trim_analyzer.gui.v6 import formats
    for d in (datetime(2026, 6, 26), datetime(2026, 1, 5, 17, 22), datetime(2019, 12, 31)):
        assert model_stats.day_text(d) == formats.day(d)
        assert model_stats.day_short_text(d) == formats.day_short(d)
    stats = ModelStats(model="INV-1", rows=[], tracks=238, records=238,
                       cutoff=datetime(2026, 6, 26), lot=None, future_dated=0, note="")
    assert model_stats.summary_line(stats) == "238 track measurements since 26 Jun 2026"


def test_a_lots_name_in_the_run_menu_is_written_the_apps_way():
    from laser_trim_analyzer.core.model_stats import _lot_label
    label = _lot_label(datetime(2025, 9, 19, 8), datetime(2025, 9, 28, 16), 34, False)
    assert label == "19 Sep–28 Sep 2025 · 34 units"
    assert _lot_label(datetime(2025, 9, 19), datetime(2025, 9, 19, 9), 1, True) == \
        "19 Sep 2025 · 1 unit · current lot"


def test_the_unit_lists_date_their_rows_the_apps_way(tk_root):
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.ft_units_tab import FtUnitsTab
    from laser_trim_analyzer.gui.v6.widgets.smoothness_tab import SmoothnessTab
    from laser_trim_analyzer.gui.v6.widgets.units_tab import UnitsTab
    t = ThemeManager()
    when = datetime(2026, 6, 26, 14, 5)
    units = UnitsTab(tk_root, theme=t, on_unit_click=lambda u: None, on_export=lambda: None)
    units.set_units([{"analysis_id": 1, "serial": "S-1", "file_date": when,
                      "overall_status": "Pass", "sigma_gradient": 0.0052,
                      "linearity_error": 0.012, "track_status": "PASS"}])
    ft = FtUnitsTab(tk_root, theme=t)
    ft.set_units([{"serial": "S-1", "file_date": when, "result": "PASS", "linked": True,
                   "match": 97, "id": 1}])
    smooth = SmoothnessTab(tk_root, theme=t)
    smooth.set_records([{"serial": "S-1", "file_date": when, "max_smoothness_value": 0.12,
                         "smoothness_spec": 0.5, "smoothness_pass": True, "overall_status": "Pass"}])
    for widget in (units, ft, smooth):
        texts = " | ".join(_texts(widget))
        assert "26 Jun 2026" in texts, texts
        assert not _OLD_DATE.search(texts), texts


def test_the_unit_chart_windows_are_titled_with_the_apps_date(make_app):
    from laser_trim_analyzer.gui.v6.widgets.unit_chart_modal import FtUnitChartModal, UnitChartModal
    app = make_app()
    trim = UnitChartModal(app, app.theme, app.db, {
        "serial": "S1", "overall_status": "PASS", "file_date": datetime(2026, 1, 5, 9, 30),
        "analysis_id": None, "model": "M1", "system": "B"})
    final = FtUnitChartModal(app, app.theme, app.db, {
        "serial": "S1", "result": "FAIL", "file_date": datetime(2026, 1, 6, 11),
        "id": None, "model": "M1", "system": "B"})
    try:
        assert trim.title() == "Unit S1 — 5 Jan 2026 — PASS"
        assert final.title() == "Final test — S1 — 6 Jan 2026 — FAIL"
    finally:
        trim.destroy()
        final.destroy()


# A unit chart saved on its own printed its day as 2026-01-05 while the bulk PDF printed "5 Jan
# 2026" (review of option B, #3). Both build the document's words in ONE place now, the app's way;
# the FILE NAME keeps the ISO day -- it is not a screen date, and it sorts in a folder.

def test_a_saved_unit_document_says_its_day_the_apps_way_and_its_file_name_keeps_iso():
    from laser_trim_analyzer.gui.v6.widgets import unit_chart_modal as ucm
    unit = {"serial": "S1", "file_date": datetime(2026, 1, 5, 9, 30), "model": "INV-1",
            "system": "B"}
    data = {"model": "INV-1", "system": "B", "track_id": "TRK2", "n_tracks": 2}
    assert ucm.unit_chart_file_name(unit) == "unit_S1_2026-01-05.png"
    assert ucm.unit_document_meta(unit, data) == {
        "model": "INV-1", "serial": "S1", "system": "B", "trim_date": "5 Jan 2026",
        "track_id": "TRK2", "n_tracks": 2}
    # A row of the Units tab carries no model or laser; the track's own record does.
    assert ucm.unit_document_meta({"serial": "S1", "file_date": "2026-01-05 09:30:00"},
                                  data)["trim_date"] == "5 Jan 2026"
    # No day on record: the app's dash in the document, and a name with no date -- never "None".
    assert ucm.unit_document_meta({"serial": "S2", "file_date": None}, {})["trim_date"] == "—"
    assert ucm.unit_chart_file_name({"serial": "S2", "file_date": None}) == "unit_S2.png"


def test_a_saved_final_test_document_says_its_test_day_the_apps_way():
    from laser_trim_analyzer.gui.v6.widgets import unit_chart_modal as ucm
    row = {"serial": "S1", "file_date": datetime(2026, 1, 6, 11), "id": 7}     # a Final-test row
    data = {"model": "INV-1", "serial": "S1", "date": "2026-01-06", "track_id": "TRK1",
            "n_tracks": 1}                                                      # load_ft_track's
    assert ucm.ft_document_meta(row, data) == {
        "model": "INV-1", "serial": "S1", "system": "", "trim_date": "6 Jan 2026",
        "track_id": "TRK1", "n_tracks": 1}
    assert ucm.ft_document_meta({"serial": "S2"}, {"date": ""})["trim_date"] == "—"
    assert ucm.ft_document_meta({"serial": "S2"}, {"date": ""})["serial"] == "S2"


def test_a_saved_documents_footer_says_its_day_as_the_page_does():
    """ "Exported 2026-10-04 17:22" sat under a trim date of "5 Jan 2026": one page, two ways."""
    from laser_trim_analyzer.export.unit_chart import build_unit_export_figure
    data = {"position_data": [0, 1, 2], "error_data": [0.0, 0.01, 0.0],
            "upper_limits": [0.05] * 3, "lower_limits": [-0.05] * 3, "optimal_offset": 0.0,
            "linearity_pass": True, "sigma_pass": True}
    fig = build_unit_export_figure({"model": "INV-1", "serial": "S1", "n_tracks": 1,
                                    "trim_date": "5 Jan 2026"}, data, [])
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    (footer,) = [t for t in texts if t.startswith("Exported ")]
    assert re.fullmatch(r"Exported \d{1,2} [A-Z][a-z]{2} \d{4} \d{2}:\d{2}", footer), footer


# The final-test overlay on a unit chart kept the old way after the rest had moved (seen in the QA
# renders, 2026-10-04): its legend said "Final test 2026-04-03 (newest of 3) — corrected" and the
# saved document's Unit Information "Final test: 2026-04-03 (match 0.93)", under a trim date of
# "1 Mar 2026". core/ft_overlay now writes that day ONCE, the app's way, and every line that prints
# it reads that one string: the legend on screen and on paper, the document's line, and the reason
# an overlay cannot be drawn. The key code reads (`date`, the ISO day) is as it was. Every value
# here is INVENTED.

_TRAVEL = [float(i) for i in range(8)]


def _linked_final_tests(tmp_path, tested=(datetime(2026, 4, 1, 14, 5), datetime(2026, 4, 2, 14, 5),
                                          datetime(2026, 4, 3, 14, 5)), ft_positions=_TRAVEL):
    """A database holding one unit trimmed on 1 Mar 2026 and one final test linked to it for each
    moment in `tested` (None: a record with no date at all). `ft_positions` None stores a final
    test with no sweep. Returns (the database, the unit's analysis id)."""
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.database.models import (
        AnalysisResult, FinalTestResult, FinalTestTrack, StatusType, SystemType, TrackResult)
    db = DatabaseManager(tmp_path / "overlay.db")
    trimmed = datetime(2026, 3, 1, 9, 30)
    flat = None if ft_positions is None else len(ft_positions)
    with db.session() as s:
        unit = AnalysisResult(filename="inv.xls", file_path="/inv/inv.xls",
                              file_hash="inv".ljust(64, "0"), model="INV-1", serial="S1",
                              system=SystemType.B, file_date=trimmed, timestamp=trimmed,
                              overall_status=StatusType.PASS, has_multi_tracks=False,
                              processing_time=0.1)
        s.add(unit)
        s.flush()
        s.add(TrackResult(analysis_id=unit.id, track_id="Track A", status=StatusType.PASS,
                          position_data=_TRAVEL, error_data=[0.001] * 8,
                          upper_limits=[0.025] * 8, lower_limits=[-0.025] * 8,
                          optimal_offset=0.0, optimal_slope=0.0, linearity_pass=True,
                          linearity_fail_points=0))
        for n, when in enumerate(tested):
            ft = FinalTestResult(filename=f"inv_ft{n}.xls", model="INV-1", serial="S1",
                                 test_date=when, file_date=when, timestamp=datetime(2026, 4, 9),
                                 overall_status=StatusType.PASS, linked_trim_id=unit.id,
                                 match_confidence=0.93)
            s.add(ft)
            s.flush()
            s.add(FinalTestTrack(
                final_test_id=ft.id, track_id="default", status=StatusType.PASS,
                position_data=ft_positions, error_data=flat and [0.010] * flat,
                upper_limits=flat and [0.025] * flat, lower_limits=flat and [-0.025] * flat,
                optimal_offset=0.0, optimal_slope=0.0, linearity_pass=True))
        s.commit()
        return db, unit.id


def test_the_final_test_overlay_on_a_unit_chart_says_its_day_the_apps_way(tmp_path):
    """On screen. The chart draws the overlay with export.unit_chart.draw_ft_overlay, and the line
    under the chart in its window prints the overlay's own label."""
    from matplotlib.figure import Figure
    from laser_trim_analyzer.core.ft_overlay import load_ft_overlay
    from laser_trim_analyzer.export.unit_chart import draw_ft_overlay
    db, unit_id = _linked_final_tests(tmp_path)
    overlay = load_ft_overlay(db, unit_id)
    assert overlay["label"] == "Final test 3 Apr 2026 (newest of 3)"
    ax = Figure().add_subplot()
    draw_ft_overlay(ax, overlay)
    legend = ax.get_legend_handles_labels()[1]
    assert "Final test 3 Apr 2026 (newest of 3) — corrected" in legend, legend
    assert not _OLD_DATE.search(" | ".join(legend)), legend
    assert overlay["date"] == "2026-04-03"          # what code reads: the ISO day, as it was


def test_a_saved_unit_document_says_its_final_tests_day_the_apps_way(tmp_path):
    """On paper, built as the chart window's Save builds it with the overlay switched on."""
    from laser_trim_analyzer.core.ft_overlay import load_ft_overlay
    from laser_trim_analyzer.export.unit_chart import build_unit_export_figure
    from laser_trim_analyzer.gui.v6.widgets import unit_chart_modal as ucm
    db, unit_id = _linked_final_tests(tmp_path)
    data = ucm.load_unit_track(db, unit_id)
    overlay = load_ft_overlay(db, unit_id, trim_track_id=data["track_id"],
                              trim_positions=data["position_data"])
    row = {"analysis_id": unit_id, "serial": "S1", "file_date": datetime(2026, 3, 1, 9, 30)}
    fig = build_unit_export_figure(ucm.unit_document_meta(row, data), data,
                                   ucm.document_fail_points(data), ft_overlay=overlay)
    legend = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    words = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert "Final test 3 Apr 2026 (newest of 3) — corrected" in legend, legend
    assert "Final test: 3 Apr 2026 (match 0.93)" in words, words
    assert "Trim Date: 1 Mar 2026" in words, words
    assert not _OLD_DATE.search(" | ".join(legend + words)), legend + words


@pytest.mark.parametrize("ft_positions, why", [
    (None, "stored no point-by-point sweep"),
    ([0.0, -0.02, 0.03, -0.01, 0.02, -0.03, 0.01, 0.0], "stored no usable position column"),
], ids=["no sweep", "a column that does not sweep"])
def test_a_final_test_that_cannot_be_overlaid_is_named_by_its_day_the_apps_way(
        tmp_path, ft_positions, why):
    """The chart window prints this reason under the chart in place of the overlay."""
    from laser_trim_analyzer.core.ft_overlay import load_ft_overlay
    db, unit_id = _linked_final_tests(tmp_path, tested=(datetime(2026, 4, 7, 8),),
                                      ft_positions=ft_positions)
    refused = load_ft_overlay(db, unit_id)
    assert refused["available"] is False
    assert refused["reason"].startswith(f"The linked final test (7 Apr 2026) {why}"), refused


def test_a_linked_final_test_with_no_date_on_record_says_so(tmp_path):
    """Neither a test date nor a file date: the legend names no day and the document says "no
    date" -- never "None", and never a failed overlay."""
    from laser_trim_analyzer.core.ft_overlay import load_ft_overlay
    from laser_trim_analyzer.export.unit_chart import build_unit_export_figure
    from laser_trim_analyzer.gui.v6.widgets import unit_chart_modal as ucm
    db, unit_id = _linked_final_tests(tmp_path, tested=(None,))
    data = ucm.load_unit_track(db, unit_id)
    overlay = load_ft_overlay(db, unit_id)
    assert overlay["label"] == "Final test"
    fig = build_unit_export_figure({"model": "INV-1", "serial": "S1", "n_tracks": 1,
                                    "trim_date": "1 Mar 2026"}, data, [], ft_overlay=overlay)
    words = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert "Final test: no date (match 0.93)" in words, words


# scripts/chart_qa_render_all.py draws a unit's chart and its saved document for the QA sweep, and
# wrote the unit's day itself -- an ISO day cut from the stored timestamp -- so its render said
# "Trim Date: 2026-03-01" on a chart the app prints as "1 Mar 2026": not what the app shows. It
# takes a unit's printed words from where the app takes them now. Run in ANOTHER process: as it
# loads, the script puts stand-ins for tkinter and customtkinter into sys.modules, which would
# poison every other test in this one (tests/test_chart_tokens.py reads it as text for the same
# reason). No window: with the stand-ins in place, Tk is never loaded.

_QA_RENDER_A_UNIT = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import chart_qa_render_all as harness                   # first: it installs the stand-ins
from matplotlib.figure import Figure
from laser_trim_analyzer.database.manager import DatabaseManager

said, save = {}, Figure.savefig

def save_and_note_the_words(fig, path, *args, **kwargs):
    save(fig, path, *args, **kwargs)
    legends = [t.get_text() for ax in fig.axes if ax.get_legend()
               for t in ax.get_legend().get_texts()]
    said[Path(path).name] = legends + [t.get_text() for ax in fig.axes for t in ax.texts]

Figure.savefig = save_and_note_the_words
harness.render_unit_charts(DatabaseManager(Path(sys.argv[2])), Path(sys.argv[3]), [])
print("SAID " + json.dumps(said))
"""


def _printed(fig):
    """Every word a figure shows off its axes: its legends, then its text."""
    legends = [t.get_text() for ax in fig.axes if ax.get_legend()
               for t in ax.get_legend().get_texts()]
    return legends + [t.get_text() for ax in fig.axes for t in ax.texts]


def test_the_qa_render_of_a_unit_says_what_the_app_says(tmp_path):
    import json
    import subprocess
    import sys
    from laser_trim_analyzer.database.models import StatusType, TrackResult
    from laser_trim_analyzer.export.unit_chart import build_unit_export_figure
    from laser_trim_analyzer.gui.v6.widgets import unit_chart_modal as ucm
    from laser_trim_analyzer.core.ft_overlay import load_ft_overlay
    repo = pathlib.Path(__file__).resolve().parents[1]
    db, unit_id = _linked_final_tests(tmp_path)
    # The harness looks for a unit with fail points and for one with two tracks: a second track,
    # two points out of its limits, makes this unit both.
    with db.session() as s:
        s.add(TrackResult(analysis_id=unit_id, track_id="Track B", status=StatusType.FAIL,
                          position_data=_TRAVEL, error_data=[0.001] * 6 + [0.04, 0.05],
                          upper_limits=[0.025] * 8, lower_limits=[-0.025] * 8,
                          optimal_offset=0.0, optimal_slope=0.0, linearity_pass=False,
                          linearity_fail_points=2))
        s.commit()
    # The two documents the APP saves for this unit from its row in the Units tab: plain, and
    # with the final-test overlay switched on.
    row = {"analysis_id": unit_id, "serial": "S1", "file_date": datetime(2026, 3, 1, 9, 30)}
    data = ucm.load_unit_track(db, unit_id)
    meta, fails = ucm.unit_document_meta(row, data), ucm.document_fail_points(data)
    overlay = load_ft_overlay(db, unit_id, trim_track_id=data["track_id"],
                              trim_positions=data["position_data"])
    app_says = {"unit_export": _printed(build_unit_export_figure(meta, data, fails)),
                "unit_ft_overlay_export": _printed(build_unit_export_figure(
                    meta, data, fails, ft_overlay=overlay))}
    db.close()

    (tmp_path / "out").mkdir()
    run = subprocess.run([sys.executable, "-c", _QA_RENDER_A_UNIT, str(repo / "scripts"),
                          str(tmp_path / "overlay.db"), str(tmp_path / "out")],
                         capture_output=True, text=True, cwd=repo, timeout=180)
    assert run.returncode == 0, run.stderr[-3000:]
    said = json.loads(run.stdout.rsplit("SAID ", 1)[1])
    assert sorted(said) == [f"unit_export_{unit_id}.png", f"unit_ft_overlay_export_{unit_id}.png",
                            f"unit_ft_overlay_screen_{unit_id}.png", f"unit_screen_{unit_id}.png"]
    for name, words in said.items():
        day = "Trim Date: 1 Mar 2026" if "export" in name else "SN: S1\nTrim Date: 1 Mar 2026"
        assert day in words, (name, words)
        assert not _OLD_DATE.search(" | ".join(words)), (name, words)

    # And each document it renders is the one the app saves, word for word (but for the minute
    # it was exported).
    def but_the_footer(words):
        return [w for w in words if not w.startswith("Exported ")]
    for name, words in app_says.items():
        assert but_the_footer(said[f"{name}_{unit_id}.png"]) == but_the_footer(words), name


# The Model page's PDF of many graded each unit on its stored offset alone. On a unit the analyzer
# rotated (a stored slope on theory) its X markers and its PASS/FAIL stamp could contradict the
# same unit saved from its chart window -- 8415-1 SN 26's phantom fails again. ONE function grades
# both documents now (found while fixing the review of option B, 2026-10-04). Values INVENTED.

_ROTATED = {    # raw errors climb out of band along the travel; the stored slope brings them back
    "error_data": [0.0, 0.02, 0.04, 0.06, 0.08], "theory_data": [0.0, 1.0, 2.0, 3.0, 4.0],
    "upper_limits": [0.05] * 5, "lower_limits": [-0.05] * 5,
    "optimal_offset": 0.0, "optimal_slope": -0.02}


def test_a_saved_document_grades_a_rotated_unit_as_the_analyzer_did():
    from laser_trim_analyzer.gui.v6.widgets import unit_chart_modal as ucm
    d = _ROTATED
    # What the offset alone marks -- the phantom fails the PDF of many drew:
    assert ucm.compute_fail_points(d["error_data"], d["upper_limits"], d["lower_limits"],
                                   offset=d["optimal_offset"]) == [3, 4]
    assert ucm.document_fail_points(d) == []
    # A final test stores no slope and no theory: graded on its offset alone, as it always was.
    ft = {k: v for k, v in d.items() if k not in ("optimal_slope", "theory_data")}
    assert ucm.document_fail_points(ft) == [3, 4]


def test_the_pdf_of_many_marks_the_fail_points_a_single_save_marks(monkeypatch, tmp_path):
    """No window: the Model page's own export, run on a stand-in for the page."""
    import time
    from tkinter import filedialog
    from types import SimpleNamespace as NS
    from matplotlib.figure import Figure
    import laser_trim_analyzer.export.unit_chart as export_mod
    import laser_trim_analyzer.gui.v6.pages.model_page as mp
    from laser_trim_analyzer.gui.v6.widgets import unit_chart_modal as ucm

    marked = []

    def figure(meta, data, fail_points, **kw):
        marked.append(list(fail_points))
        fig = Figure()
        fig.add_subplot(111)
        return fig
    monkeypatch.setattr(export_mod, "build_unit_export_figure", figure)
    monkeypatch.setattr(ucm, "load_unit_track", lambda db, analysis_id: dict(_ROTATED, model="INV-1"))
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **kw: str(tmp_path / "many.pdf"))
    said = []
    tab = NS(get_selected_units=lambda: [{"serial": "S1", "analysis_id": 1,
                                          "file_date": datetime(2026, 1, 5)}],
             set_caption=said.append)
    page = NS(_current_model="INV-1", _units_tab=tab, _ft_units_tab=None, app=NS(db=None),
              safe_after=lambda work: work())
    mp.ModelPage._export_charts_pdf(page, kind="trim")
    until = time.time() + 30
    while time.time() < until and not any(s.startswith("Export") and "…" not in s for s in said):
        time.sleep(0.02)                              # the export runs on its own thread
    assert said and said[-1].startswith("Exported 1 chart(s)"), said
    assert marked == [[]], marked                     # the rotated unit: no phantom fail point
    assert (tmp_path / "many.pdf").stat().st_size > 0


def test_the_two_chart_windows_save_and_draw_their_day_the_apps_way(make_app, monkeypatch, tmp_path):
    """Both windows' Save, with the save dialog and the document builder stood in for: the name
    the dialog offers keeps the ISO day, the document is handed the app's. And the final-test
    window's own chart said "Test Date: 2026-01-06" on screen."""
    import tkinter.filedialog
    from laser_trim_analyzer.export import unit_chart
    from laser_trim_analyzer.gui.v6.widgets.unit_chart_modal import FtUnitChartModal, UnitChartModal
    offered, handed = [], []

    class _Figure:
        def savefig(self, *args, **kwargs):
            pass
    monkeypatch.setattr(tkinter.filedialog, "asksaveasfilename",
                        lambda **kw: offered.append(kw["initialfile"]) or str(tmp_path / "x.pdf"))
    monkeypatch.setattr(unit_chart, "build_unit_export_figure",
                        lambda meta, data, fp, **kw: handed.append(meta) or _Figure())
    sweep = {"position_data": [0.0, 1.0], "error_data": [0.01, 0.02],
             "upper_limits": [0.05, 0.05], "lower_limits": [-0.05, -0.05], "optimal_offset": 0.0,
             "untrimmed_positions": [], "untrimmed_errors": [], "track_id": "TRK1", "n_tracks": 1}
    app = make_app()
    trim = UnitChartModal(app, app.theme, app.db, {
        "serial": "S1", "overall_status": "PASS", "file_date": datetime(2026, 1, 5, 9, 30),
        "analysis_id": None, "model": "INV-1", "system": "B"})
    final = FtUnitChartModal(app, app.theme, app.db, {
        "serial": "S1", "result": "PASS", "file_date": datetime(2026, 1, 6, 11), "id": None})
    try:
        drawn = []
        for window in (trim, final):
            monkeypatch.setattr(window._chart, "plot_error_vs_position",
                                lambda **kw: drawn.append(kw["trim_date"]))
        trim._render(dict(sweep, model="INV-1", system="B"), None)
        final._render(dict(sweep, model="INV-1", serial="S1", date="2026-01-06", result="PASS"))
        trim._save_chart()
        final._save()
    finally:
        trim.destroy()
        final.destroy()
    assert drawn == ["5 Jan 2026", "6 Jan 2026"]                      # on screen
    assert offered == ["unit_S1_2026-01-05.png", "final_test_S1.pdf"]  # the file names
    assert [meta["trim_date"] for meta in handed] == ["5 Jan 2026", "6 Jan 2026"]   # printed


def test_the_drift_tab_dates_its_baseline_the_apps_way(tk_root):
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.drift_metrics_tab import DriftMetricsTab
    tab = DriftMetricsTab(tk_root, theme=ThemeManager(), on_metric_select=lambda m: None,
                          on_requalify=lambda: None)
    tab.set_baseline_info(("2026-03-01", "new ink", "2026-03-02 10:15:00"))
    assert tab._baseline_lbl.cget("text") == (
        "Baseline period: data since 1 Mar 2026 (requalified 2 Mar 2026 — new ink)")


def test_the_findings_tab_dates_its_facts_the_apps_way(tk_root):
    from test_findings_tab import FACTS, _tab
    tab = _tab(tk_root)
    tables = [{"system": "B", "track": "Track A", "rows": 111, "graded": 89, "n": 1649,
               "first": "2023-09-22", "last": "2026-01-12", "trim_pass_pct": 34.0},
              {"system": "B", "track": "Track A", "rows": 57, "graded": 45, "n": 823,
               "first": "2023-10-05", "last": "2026-09-11", "trim_pass_pct": 41.0}]
    cuts = {"B": {"n": 40, "window": "2025-01-06 .. 2025-06-30", "current_setting": 2950,
                  "days_with_more_than_one_setting_pct": None,
                  "settings": [{"setting": 2950, "n": 40, "pass_pct": 34.0,
                                "median_incoming_resistance": 4600.0,
                                "window": "2025-02-03 .. 2025-06-30"}]}}
    tab.set_data({"facts": dict(FACTS, limit_tables=tables, cut_setting=cuts), "findings": []})
    text = " | ".join(_texts(tab))
    assert "22 Sep 2023 → 12 Jan 2026" in text                  # a limit table's first and last
    assert "6 Jan 2025 – 30 Jun 2025" in text and "3 Feb 2025 – 30 Jun 2025" in text   # cut windows
    assert "22 Sep 2023 → 30 Jun 2024" in text                  # the recipe history (FACTS)
    assert not _OLD_DATE.search(text), text


def test_the_yield_panels_sparkline_dates_its_ends_the_apps_way(tk_root):
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.mini_trend_chart import MiniTrendChart
    chart = MiniTrendChart(tk_root, theme=ThemeManager())
    chart.set_points([("2026-07-07", 90.0), ("2026-07-08", 80.0), ("2026-07-09", 95.0)])
    said = [x.get_text() for x in chart._ax.texts]
    assert "7 Jul 2026" in said and "9 Jul 2026" in said
    assert not [s for s in said if _OLD_DATE.search(s)], said


def _drawn_xticks(fig, ax):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig).draw()
    return [lbl for lbl in ax.get_xticklabels() if lbl.get_text()]


def test_the_lot_chart_labels_its_lots_the_apps_way(tk_root):
    """It read "09/19/25" (2026-10-04). The first label carries the year, and so does the first
    lot of a new year -- never a month/day pair that reads backwards across January."""
    from datetime import timedelta
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.focus_chart import FocusChart
    from laser_trim_analyzer.ml.spc import build_fraction_series
    samples = []
    for k in range(14):
        day = datetime(2025, 10, 6) + timedelta(days=14 * k)
        samples += [(day, 1.0 if i < 2 else 0.0) for i in range(20)]
    series = build_fraction_series("INV-1", "linearity_fail_fraction", samples,
                                   anchor=samples[-1][0])
    chart = FocusChart(tk_root, theme=ThemeManager())
    chart.set_spc_series(series)
    labels = [lbl.get_text() for lbl in _drawn_xticks(chart._fig, chart._ax)]
    assert labels and not re.search(r"\d{4}$", labels[0]), labels      # 2025 told by the 2026 one
    said = [lb for lb in labels if re.search(r"\d{4}$", lb)]
    assert said and said[0].endswith(" 2026") and said[0].split()[1] == "Jan", labels
    assert not [lb for lb in labels if _OLD_DATE.search(lb)], labels
    assert all(re.fullmatch(r"\d{1,2} [A-Z][a-z]{2}( \d{4})?", lb) for lb in labels), labels
    # Lots inside one year say it on the first lot instead.
    one_year = build_fraction_series("INV-1", "linearity_fail_fraction",
                                     [(d, f) for d, f in samples if d.year == 2026],
                                     anchor=samples[-1][0])
    chart.set_spc_series(one_year)
    labels = [lbl.get_text() for lbl in _drawn_xticks(chart._fig, chart._ax)]
    assert labels[0].endswith(" 2026") and not [lb for lb in labels[1:] if " 20" in lb], labels


@pytest.mark.parametrize("days", (45, 400, 15 * 365))
def test_the_units_view_labels_its_dates_the_apps_way(tk_root, days):
    from datetime import timedelta
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.focus_chart import FocusChart
    end = datetime(2026, 9, 29)
    dates = [end - timedelta(days=days * i / 60) for i in range(60, -1, -1)]
    chart = FocusChart(tk_root, theme=ThemeManager())
    chart.set_series(metric="untrimmed_sigma_gradient", dates=dates,
                     values=[0.01 + 0.0001 * (i % 7) for i in range(len(dates))],
                     baseline_mean=0.0103, baseline_std=0.0002)
    labels = [lbl.get_text() for lbl in _drawn_xticks(chart._fig, chart._ax)]
    assert len(labels) >= 2, labels
    assert not [lb for lb in labels if _OLD_DATE.search(lb)], labels
    assert [lb for lb in labels if re.search(r"\d{4}$", lb)], labels    # the year is said
    word = r"(\d{1,2} [A-Z][a-z]{2}|[A-Z][a-z]{2})( \d{4})?|\d{4}"
    assert all(re.fullmatch(word, lb) for lb in labels), labels


def _trend(periods, by_month=True):
    rows = [{"period": p, "total": 100, "accepted": 80, "linearity_yield": 80.0} for p in periods]
    return {"periods": periods, "company": rows, "by_system": {"B": rows},
            "partial_last": False, "data_through": datetime(2026, 9, 29, 17, 22)}


def test_the_company_chart_names_its_months_and_never_tilts_them(tk_root):
    """A rotated "2025-10" under every month (2026-10-04) -> "Oct", "Nov", ... "Jan 2026": month
    names, flat, the year on January."""
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.company_trend_chart import CompanyTrendChart
    chart = CompanyTrendChart(tk_root, theme=ThemeManager())
    months = [f"{y}-{m:02d}" for y, m in [(2025, 10), (2025, 11), (2025, 12), (2026, 1),
                                          (2026, 2), (2026, 3)]]
    chart.set_data(_trend(months), period_label="month")
    ticks = _drawn_xticks(chart._fig, chart._ax)
    assert [lbl.get_text() for lbl in ticks] == ["Oct", "Nov", "Dec", "Jan 2026", "Feb", "Mar"]
    assert all(lbl.get_rotation() == 0 for lbl in ticks)
    said = [x.get_text() for x in chart._ax.texts]
    assert "Data through 29 Sep 2026" in said, said


def test_the_company_chart_names_its_weeks_by_their_monday(tk_root):
    """SQLite's %W weeks start on Monday; week 00 holds a year's days before its first Monday, so
    it is named by 1 January -- never by the Monday of the year before, which week 52 already is."""
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.company_trend_chart import CompanyTrendChart
    chart = CompanyTrendChart(tk_root, theme=ThemeManager())
    chart.set_data(_trend(["2025-W51", "2025-W52", "2026-W00", "2026-W01"]), period_label="week")
    labels = [lbl.get_text() for lbl in _drawn_xticks(chart._fig, chart._ax)]
    assert labels == ["22 Dec", "29 Dec", "1 Jan 2026", "5 Jan"]


def test_a_long_company_chart_puts_its_ticks_on_whole_months_with_january_named(tk_root):
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.company_trend_chart import CompanyTrendChart
    chart = CompanyTrendChart(tk_root, theme=ThemeManager())
    months = [f"{2020 + i // 12}-{i % 12 + 1:02d}" for i in range(4, 70)]       # May 2020 ..
    chart.set_data(_trend(months), period_label="month")
    labels = [lbl.get_text() for lbl in _drawn_xticks(chart._fig, chart._ax)]
    assert len(labels) <= 13, labels
    assert labels[0] == "Jul"                        # July 2020: the year is January's to say
    assert [lb for lb in labels if lb.startswith("Jan")] == [
        "Jan 2021", "Jan 2022", "Jan 2023", "Jan 2024", "Jan 2025"]


def test_the_history_tab_names_its_months(tk_root):
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.history_tab import HistoryTab
    tab = HistoryTab(tk_root, theme=ThemeManager())
    series = [(datetime(2025, 11, 3) + (datetime(2025, 11, 4) - datetime(2025, 11, 3)) * i, 344.0 + i % 3)
              for i in range(90)]
    tab.set_data({"series": {"measured_electrical_angle": series},
                  "stats": {"measured_electrical_angle": {"n": 90, "mean": 345.0, "std": 0.8,
                                                          "min": 344.0, "max": 346.0, "last": 345.0}},
                  "passrate_periods": [("2025-11", 8, 10, 80.0), ("2025-12", 9, 10, 90.0),
                                       ("2026-01", 7, 10, 70.0)]})
    bottom = [lbl.get_text() for lbl in _drawn_xticks(tab._fig, tab._ax_pr)]
    assert bottom == ["Nov", "Dec", "Jan 2026"], bottom
    top = [lbl.get_text() for lbl in _drawn_xticks(tab._fig, tab._ax_val)]
    assert top and not [lb for lb in top if _OLD_DATE.search(lb)], top


# ---- 4. Numbers: one rule per kind ------------------------------------------------------------
# The Units tab printed one sigma gradient as 0.005201 and the next as 0.011 (2026-10-04): each
# number chose its own precision. A row of the stats table, a column of the unit list and a row of
# the drift table now share theirs -- enough for three significant digits on the largest, and one
# on the smallest that is not zero, so nothing real is ever shown as a zero.

def _decimals(text):
    number = re.search(r"-?[\d,]+(\.(\d+))?", text)
    return len(number.group(2) or "") if number else None


def test_numbers_shown_together_share_their_decimals():
    from laser_trim_analyzer.core.model_stats import decimals_for, fixed
    assert decimals_for([0.005201, 0.002509, 0.011]) == 4
    assert [fixed(v, 4) for v in (0.005201, 0.002509, 0.011)] == ["0.0052", "0.0025", "0.0110"]
    # 8340-1's failed units carry sigma gradients above 1.0 beside ~0.0003: the small one keeps a
    # digit rather than read 0.00.
    assert decimals_for([0.05, 0.0003, 1.5]) == 4
    assert decimals_for([344.2, 330.1, 352.9]) == 0 and fixed(29576.0, 0) == "29,576"
    assert decimals_for([None, 0.0, None]) == 0 and fixed(None, 3) == "—"
    assert fixed(-0.00004, 2) == "0.00"                           # never "-0.00"


def test_a_stats_table_row_shares_one_precision_across_both_groups():
    from laser_trim_analyzer.core.model_stats import Cell, StatRow, cell_texts, lot_line
    every = Cell(n=238, excluded=0, missing=0, avg=0.005201, low=0.002509, high=0.011)
    passing = Cell(n=200, excluded=0, missing=0, avg=0.0049, low=0.002509, high=0.0081)
    row = StatRow(key="sigma_gradient", label="Sigma gradient", unit="", kind="distribution",
                  all_=every, lin_passing=passing)
    assert cell_texts(row, row.all_) == ["238", "0.0052", "0.0025", "0.0110"]
    assert cell_texts(row, row.lin_passing) == ["200", "0.0049", "0.0025", "0.0081"]
    lot = Cell(n=12, excluded=0, missing=0, avg=0.0061, low=0.0040, high=0.0092)
    assert lot_line(row, lot, None) == "this lot: 12 readings · avg 0.0061 · 0.0040 to 0.0092"


def test_every_percentage_in_the_stats_table_has_one_decimal():
    from laser_trim_analyzer.core.model_stats import Cell, StatRow, cell_texts
    margin = Cell(n=50, excluded=0, missing=0, avg=45.26, low=-12.0, high=150.0)
    row = StatRow(key="margin_to_spec", label="Margin to spec limit", unit="%",
                  kind="distribution", all_=margin, lin_passing=margin)
    assert cell_texts(row, row.all_)[1:] == ["45.3%", "-12.0%", "150.0%"]
    rate = Cell(n=9934, excluded=0, missing=10, count=6325, pct=63.67)
    rate_row = StatRow(key="trim_passed_linearity", label="Tracks that passed linearity",
                       unit="%", kind="rate", all_=rate, lin_passing=rate)
    assert cell_texts(rate_row, rate)[2] == "63.7%"


def test_a_column_of_the_unit_list_shares_one_precision(tk_root):
    """The screenshot's own three sigma gradients -- and a failed track's 999.999 marker, shown as
    "—", never counted in its column's precision."""
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.units_tab import UnitsTab
    from test_error_reason import _cell_texts
    tab = UnitsTab(tk_root, theme=ThemeManager(), on_unit_click=lambda u: None, on_export=lambda: None)
    rows = [(0.005201, 0.0123), (0.002509, 0.00417), (0.011, 0.0081), (999.999, 999.999)]
    tab.set_units([{"analysis_id": i, "serial": f"S-{i}", "file_date": datetime(2026, 6, 26),
                    "overall_status": "Error" if s > 1 else "Pass", "sigma_gradient": s,
                    "linearity_error": e, "error_reason": None,
                    "track_status": "ERROR" if s > 1 else "PASS"} for i, (s, e) in enumerate(rows)])
    cells = {row.unit["analysis_id"]: _cell_texts(row) for row in tab._rows}
    assert [cells[i]["sigma_gradient"] for i in range(4)] == ["0.0052", "0.0025", "0.0110", "—"]
    assert [cells[i]["linearity_error"] for i in range(4)] == ["0.0123", "0.0042", "0.0081", "—"]


def test_a_drift_table_row_shares_one_precision(tk_root):
    """"0.003235 ± 0.0007776" beside a last lot of 0.0035 (8232-1's untrimmed sigma gradient row)."""
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.drift_metrics_tab import _MetricRow
    from laser_trim_analyzer.ml.drift_types import DriftTier, MetricStatus
    ms = MetricStatus(metric="untrimmed_sigma_gradient", tier=DriftTier.WARNING, alert_type=None,
                      magnitude=1.0, baseline_mean=0.003235, baseline_std=0.0007776,
                      recent_mean=0.0035, recent_count=5, is_trained=True)
    row = _MetricRow(tk_root, ms=ms, theme=ThemeManager(), on_click=lambda m: None)
    cells = [w.cget("text") for w in row.winfo_children() if hasattr(w, "cget")
             and isinstance(w.cget("text"), str)]
    assert "0.00324 ± 0.00078" in cells and "0.00350" in cells, cells


def test_the_history_tabs_figures_share_one_precision(tk_root):
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.history_tab import HistoryTab
    tab = HistoryTab(tk_root, theme=ThemeManager())
    tab.set_data({"series": {"untrimmed_resistance": [(datetime(2026, 1, 5), 4281.8)]},
                  "stats": {"untrimmed_resistance": {"n": 120, "mean": 4281.8, "std": 61.25,
                                                     "min": 4102.0, "max": 4499.9, "last": 4300.0}},
                  "passrate_periods": []})
    assert tab._stats.cget("text") == (
        "n=120   mean=4,282   σ=61   min=4,102   max=4,500   last=4,300")


# ---- 5. Real buttons, quiet dropdowns ----------------------------------------------------------
# "Copy summary" and "Export model to Excel" were flat card-coloured text with no border; the model
# picker, "90d" and the run menu each had a bright blue square for an arrow (2026-10-04). The ONE
# blue button is the top bar's.

def test_an_icon_survives_a_new_tk_root():
    """A Tk image belongs to the interpreter that made it -- theme.font()'s own lesson. The icon
    cache handed the second root a CTkImage whose picture lived in the first: "image "pyimage1"
    doesn't exist". The app has one root; the tests build one each."""
    import customtkinter as ctk
    from laser_trim_analyzer.gui.v6 import icons
    for _ in range(2):
        root = ctk.CTk()
        try:
            root.withdraw()
            button = ctk.CTkButton(root, text="Copy summary", compound="left",
                                   image=icons.icon("copy", "#8b8b93", 16))
            button.pack()
            root.update_idletasks()
        finally:
            root.destroy()


def test_a_secondary_button_is_a_real_button(tk_root):
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets import blocks
    t = ThemeManager()
    b = blocks.secondary_button(tk_root, t, "Copy summary", lambda: None, icon="copy")
    assert (b.cget("fg_color"), b.cget("border_width"), b.cget("border_color")) == (t.CARD, 1, t.BORDER)
    assert (b.cget("text_color"), b.cget("hover_color")) == (t.TEXT_PRIMARY, t.ELEVATED)
    assert b.cget("image") is not None and b.cget("height") == 32
    plain = blocks.secondary_button(tk_root, t, "Browse…", lambda: None)
    assert plain.cget("image") is None
    danger = blocks.secondary_button(tk_root, t, "Clear selected", lambda: None, tone="check")
    assert danger.cget("text_color") == t.CHECK and danger.cget("fg_color") == t.CARD


def test_the_model_pages_two_actions_are_buttons_with_their_icons(make_app):
    app = make_app()
    page = app.page_container.get_page("model")
    t = page.theme
    import customtkinter as ctk
    buttons = {w.cget("text"): w for w in _walk(page) if isinstance(w, ctk.CTkButton)}
    for name in ("Copy summary", "Export model to Excel"):
        b = buttons[name]
        assert (b.cget("fg_color"), b.cget("border_width")) == (t.CARD, 1), name
        assert b.cget("image") is not None, name


def test_a_dropdown_paints_its_arrow_quietly_after_every_draw(tk_root):
    """CustomTkinter repaints the arrow in the value's colour on every draw; the dropdown repaints
    it TEXT_SECONDARY after each one -- the value itself stays TEXT_PRIMARY."""
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets import blocks
    t = ThemeManager()
    menus = (blocks.dropdown(tk_root, t, ["30d", "90d"], width=80),
             blocks.combo_box(tk_root, t, ["INV-1", "INV-2"], width=200))
    for w in menus:
        w.pack()
        for _ in range(2):
            w._draw()                                     # CustomTkinter's own redraw
            assert w._canvas.itemcget("dropdown_arrow", "fill") == t.TEXT_SECONDARY
        assert w.cget("text_color") == t.TEXT_PRIMARY
        assert (w.cget("button_color"), w.cget("button_hover_color")) == (t.ELEVATED, t.BORDER)
        w.configure(state="disabled")
        assert w._canvas.itemcget("dropdown_arrow", "fill") != t.TEXT_SECONDARY   # greyed with it


def test_the_findings_page_opens_a_model_with_a_secondary_button(tk_root):
    """Opening a row was the Findings page's one teal-filled button -- drawn beside the top bar's,
    two blue buttons on one screen since the Graphite bar (2026-10-02)."""
    import customtkinter as ctk
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.findings_view import FindingsView
    from test_findings_view import cut
    t = ThemeManager()
    view = FindingsView(tk_root, t, on_open=lambda m: None)
    view.set_findings([cut("6607", 182.0)])
    view.toggle(next(iter(view.row_widgets)))
    (button,) = [b for b in view._detail.winfo_children() if isinstance(b, ctk.CTkButton)]
    assert button.cget("text") == "Open 6607"
    assert (button.cget("fg_color"), button.cget("border_width")) == (t.CARD, 1)


# ---- 6. The Model page: tabs on the left, two lines before the chart ----------------------------

def test_the_model_tabs_sit_on_the_left_and_are_easier_to_hit(make_app):
    """"Small centred tabs" (2026-10-04): CustomTkinter centres a 26 px strip, each tab only as wide
    as its word."""
    app = make_app()
    page = app.page_container.get_page("model")
    tabs, t = page._tabs, page.theme
    strip = tabs._segmented_button
    assert tabs.cget("anchor") == "nw"
    sticky = strip.grid_info()["sticky"]
    assert "w" in sticky and "e" not in sticky, sticky
    assert strip.cget("font").cget("size") == t.SIZE_BODY
    assert strip.cget("height") >= 32
    assert {name: b.cget("width") >= 96 for name, b in strip._buttons_dict.items()} == {
        "Summary": True, "Units": True, "Final test": True, "History": True}


def test_summary_says_two_lines_before_its_chart(make_app, monkeypatch):
    """A red headline, a grey detail line and the Lots/Units caption stood under a full-width red
    banner before the chart (2026-10-04). Now: the headline, then ONE line of facts with the
    chart's own view switch at its end."""
    import customtkinter as ctk
    from test_spec3c_model import _worth_app
    app, page = _worth_app(make_app, finding=False)
    monkeypatch.setattr(page, "_compute_verdict", lambda *a, **k: (
        "Drifting — an invented verdict  ·  an invented fact  ·  another one", page.theme.CHECK))
    page.reload_now()
    slaves = page._summary.pack_slaves()
    before_chart = slaves[:slaves.index(page._focus_chart)]
    texts = [w.cget("text") for part in before_chart for w in _walk(part)
             if isinstance(w, ctk.CTkLabel) and w.cget("text")]
    assert texts == ["Drifting — an invented verdict", "an invented fact  ·  another one"], texts
    assert str(page._chart_toggle).startswith(str(page._headline_box) + ".")
    assert page._chart_toggle.master is page._headline_detail.master       # the facts line


def test_the_station_spec_notice_is_one_quiet_line_that_opens_on_a_click(make_app):
    from laser_trim_analyzer.core.spec_alignment import SpecComparison
    app = make_app()
    page = app.page_container.get_page("model")
    t = page.theme
    note = ("100% of the positions both stations measure are graded to different limits "
            "(trim ±0.030 V, final test ±0.100 V)")
    page._set_spec_banner(SpecComparison(
        status="differs", pct_positions_differing=1.0, matched_positions=200,
        trim_typ_band=0.03, ft_typ_band=0.10, note=note))
    line = page._spec_banner
    assert line.winfo_manager() == "pack"
    assert (line.cget("text_color"), line.cget("fg_color")) == (t.CHECK, "transparent")
    short = line.cget("text")
    assert note not in short and "\n" not in short and short.endswith("▸")
    assert line._label.bind("<Button-1>"), "a click must open it"
    page._toggle_spec_notice()                       # what that click runs
    assert note in line.cget("text") and "(escapes, Gap)" in line.cget("text")
    page._toggle_spec_notice()
    assert line.cget("text") == short
    # The load banner -- a failure -- stays loud, above the tabs.
    page._set_load_banner(["unit list"])
    assert page._load_banner.cget("fg_color") == t.CHECK_TINT
    assert page._load_banner.master is page._body


# ---- 7. A fail-rate axis stops at 100% ----------------------------------------------------------

def _visible_ytick_labels(chart):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(chart._fig).draw()
    y0, y1 = chart._ax.get_ylim()
    return [lbl.get_text() for loc, lbl in zip(chart._ax.yaxis.get_majorticklocs(),
                                                chart._ax.get_yticklabels())
            if y0 <= loc <= y1 and lbl.get_text()]


def test_the_lot_charts_fail_rate_axis_stops_at_100_percent(tk_root):
    """The headroom for a flagged lot's sentence ran the axis to 125% (2026-10-04)."""
    from datetime import timedelta
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.focus_chart import FocusChart
    from laser_trim_analyzer.ml.spc import build_fraction_series
    samples = []
    for k in range(14):
        day = datetime(2026, 1, 5) + timedelta(days=7 * k)
        fails = 20 if k == 13 else 2                       # the newest lot: every unit failed
        samples += [(day, 1.0 if i < fails else 0.0) for i in range(20)]
    series = build_fraction_series("INV-1", "linearity_fail_fraction", samples,
                                   anchor=samples[-1][0])
    chart = FocusChart(tk_root, theme=ThemeManager())
    chart.set_spc_series(series)
    assert chart._ax.get_ylim()[1] <= 1.05
    labels = _visible_ytick_labels(chart)
    assert labels and all(lbl.endswith("%") for lbl in labels), labels
    assert max(int(lbl.rstrip("%")) for lbl in labels) <= 100, labels


def test_a_fail_rate_in_the_units_view_stops_at_100_percent_too(tk_root):
    from datetime import timedelta
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets.focus_chart import FocusChart
    chart = FocusChart(tk_root, theme=ThemeManager())
    dates = [datetime(2026, 9, 1) + timedelta(days=i) for i in range(30)]
    chart.set_series(metric="linearity_fail_fraction", dates=dates,
                     values=[1.0 if i % 3 == 0 else 0.9 for i in range(30)],
                     baseline_mean=0.9, baseline_std=0.08)      # a band reaching past 100%
    y0, y1 = chart._ax.get_ylim()
    assert y1 <= 1.05 and y0 >= -0.05
    labels = _visible_ytick_labels(chart)
    assert labels and max(int(lbl.rstrip("%")) for lbl in labels) <= 100, labels


# ---- 8. The Process page: one row per folder, no run button of its own --------------------------

def test_the_remembered_folders_are_one_row_each_name_over_path(make_app):
    app = make_app()
    t = app.theme
    for folder in (r"\\192.0.2.9\Laser1\Trim Data", r"\\192.0.2.9\Laser2\Test Data",
                   "/Volumes/Invented Share/Final Test"):
        app.config.ingest.add(folder)
    run = app.page_container.get_page("process")._new_files
    run.refresh_folders()
    assert run._folders_label.cget("text") == "3 folders, in this order:"
    assert [r.name_label.cget("text") for r in run._folder_rows] == [
        "Trim Data", "Test Data", "Final Test"]
    assert [r.path_label.cget("text") for r in run._folder_rows] == list(app.config.ingest.folders)
    assert all(r.path_label.cget("text_color") == t.TEXT_SECONDARY for r in run._folder_rows)
    assert all(r.name_label.cget("text_color") == t.TEXT_PRIMARY for r in run._folder_rows)
    assert not [x for x in _texts(run) if "→" in x]        # never the run-on line again


def test_a_folders_name_is_the_last_part_of_its_path():
    from laser_trim_analyzer.gui.v6.pages.process_page import folder_name
    assert folder_name(r"\\192.0.2.9\Public\LaserTrim") == "LaserTrim"
    assert folder_name("/Users/someone/Trim Data/") == "Trim Data"
    assert folder_name("C:\\") == "C:\\"


def test_the_process_page_has_no_run_button_the_top_bars_starts_it(make_app, monkeypatch, tmp_path):
    import customtkinter as ctk
    from test_spec3e_process import _NoThread, _no_threads
    _no_threads(monkeypatch)
    app = make_app()
    app.config.ingest.add(str(tmp_path))
    page = app.page_container.get_page("process")
    page.on_show()
    assert "Process new files" not in [w.cget("text") for w in _walk(page)
                                       if isinstance(w, ctk.CTkButton)]
    app.process_new_files()                         # what the top bar's blue button runs
    run = page._new_files
    assert run._running and run._stop_button.winfo_manager() == "pack"
    assert run._progress.winfo_manager() == "pack"
    assert [args for target, args in _NoThread.started if target == run._run]


def test_the_database_line_names_the_file_not_its_whole_path(make_app):
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR, StatusType, SystemType
    app = make_app()
    page = app.page_container.get_page("process")
    assert "EMPTY database" in page._database_line()
    with app.db.session() as s:
        s.add(DBAR(filename="x.xls", file_path="/f/x.xls", file_hash="hx", model="INV-1",
                   serial="1", system=SystemType.A, file_date=datetime(2026, 9, 29, 17, 22),
                   timestamp=datetime(2026, 9, 29, 17, 22), overall_status=StatusType.PASS,
                   has_multi_tracks=False, processing_time=0.1))
        s.commit()
    path = app.db.database_path
    said = page._database_line()
    assert said == f"Database {path.name} · 1 trim unit on record · newest file 29 Sep 2026", said
    assert str(path.parent) not in said


def test_a_database_check_that_fails_says_so(make_app, monkeypatch):
    app = make_app()
    page = app.page_container.get_page("process")

    def boom():
        raise RuntimeError("database is locked")
    monkeypatch.setattr(app.db, "session", boom)
    assert page._database_line() == "Database check failed: database is locked"
