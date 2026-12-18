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

SCREENS = pathlib.Path(__file__).resolve().parents[1] / "src/laser_trim_analyzer/gui/qt"      # the app's screens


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


def test_no_screen_in_the_app_says_dashboard():
    """No string a screen can show calls a page "Dashboard" -- the classic screens' word, retired
    with them. (Until 2026-12-17 this scanned the V6 screens; it scans the app's screens now, and
    refuses to pass on an empty folder.)"""
    files = sorted(SCREENS.rglob("*.py"))
    assert len(files) >= 10, files
    offenders = [f"{p.relative_to(SCREENS)}:{line}: {text[:60]!r}"
                 for p in files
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


def test_the_cost_priorities_docstring_names_the_backlog_card():
    from laser_trim_analyzer.core import cost_priorities
    doc = cost_priorities.__doc__
    assert not re.search(r"Settings\s*→\s*Pricing", doc)
    assert "Settings → Backlog" in doc


# ---- 3. One way to write a date: core/formats (320e2b6; moved from gui/v6 2026-12-17) ----------
# The app said "29 Sep 2026", "Jun 26, 2026" and "2026-07-07" on three pages, and its charts said
# "09/19/25" and a rotated "2025-10". An ISO or slashed date anywhere on screen is the old way.

_OLD_DATE = re.compile(r"\d{4}-\d{2}(-\d{2})?|\d{1,2}/\d{1,2}(/\d{2,4})?")


def test_a_lots_name_in_the_run_menu_is_written_the_apps_way():
    from laser_trim_analyzer.core.model_stats import _lot_label
    label = _lot_label(datetime(2025, 9, 19, 8), datetime(2025, 9, 28, 16), 34, False)
    assert label == "19 Sep–28 Sep 2025 · 34 units"
    assert _lot_label(datetime(2025, 9, 19), datetime(2025, 9, 19, 9), 1, True) == \
        "19 Sep 2025 · 1 unit · current lot"


# A unit chart saved on its own printed its day as 2026-01-05 while the bulk PDF printed "5 Jan
# 2026" (review of option B, #3). Both build the document's words in ONE place now, the app's way;
# the FILE NAME keeps the ISO day -- it is not a screen date, and it sorts in a folder.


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


# scripts/chart_qa_render_all.py draws units for the QA sweep. It used to draw them its own way --
# it cut an ISO day from the stored timestamp, so its render said "Trim Date: 2026-03-01" on a chart
# the app prints as "1 Mar 2026": not what the app shows. Since 2026-12-17 it calls the unit window's
# own function (gui/qt/unit_chart.unit_figure), and this holds it to that: the same units, and the
# same line under each chart. Run in another process: the harness sets the database globals.

_QA_RENDER_UNITS = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import chart_qa_render_all as harness
from laser_trim_analyzer.database.manager import DatabaseManager
drawn = harness.render_unit_charts(DatabaseManager(Path(sys.argv[2])), Path(sys.argv[3]), [])
print("DRAWN " + json.dumps(drawn))
"""


def test_the_qa_render_of_a_unit_is_the_unit_windows_own_chart(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from laser_trim_analyzer.database.models import FinalTestTrack, StatusType, TrackResult
    from laser_trim_analyzer.gui.qt.unit_chart import unit_figure
    repo = pathlib.Path(__file__).resolve().parents[1]
    db, unit_id = _linked_final_tests(tmp_path)
    # The harness looks for the unit with the most fail points, for one with two tracks and for a
    # failing final test: a second track three points out of its limits -- one low, two high, so
    # no single offset clears them -- makes this unit the first two, and the newest final test two
    # points out makes it the third.
    with db.session() as s:
        s.add(TrackResult(analysis_id=unit_id, track_id="Track B", status=StatusType.FAIL,
                          position_data=_TRAVEL, error_data=[-0.04] + [0.001] * 5 + [0.04, 0.05],
                          upper_limits=[0.025] * 8, lower_limits=[-0.025] * 8,
                          optimal_offset=0.0, optimal_slope=0.0, linearity_pass=False,
                          linearity_fail_points=3))
        newest = s.query(FinalTestTrack).order_by(FinalTestTrack.final_test_id.desc()).first()
        newest.error_data = [0.010] * 6 + [0.04, 0.05]
        newest.linearity_fail_points, newest.linearity_pass = 2, False
        ft_id = newest.final_test_id
        s.commit()
    row = {"kind": "trim", "analysis_id": unit_id, "model": "INV-1", "serial": "S1",
           "date": datetime(2026, 3, 1, 9, 30)}
    app_says = {f"unit_{unit_id}.png": unit_figure(db, row)[2],
                f"unit_{unit_id}_track_1.png": unit_figure(db, row)[2],
                f"unit_{unit_id}_track_2.png": unit_figure(db, row, "Track B")[2],
                f"unit_{unit_id}_with_final_test.png": unit_figure(db, row)[2],
                f"final_test_{ft_id}.png": unit_figure(
                    db, {"kind": "final_test", "final_test_id": ft_id, "model": "INV-1",
                         "serial": "S1"})[2]}
    db.close()

    (tmp_path / "out").mkdir()
    run = subprocess.run([sys.executable, "-c", _QA_RENDER_UNITS, str(repo / "scripts"),
                          str(tmp_path / "overlay.db"), str(tmp_path / "out")],
                         capture_output=True, text=True, cwd=repo, timeout=180,
                         env=dict(os.environ, QT_QPA_PLATFORM="offscreen",
                                  PYTHONPATH=str(repo / "src")))
    assert run.returncode == 0, run.stderr[-3000:]
    drawn = dict(json.loads(run.stdout.rsplit("DRAWN ", 1)[1]))
    assert drawn == app_says
    assert "Why offset can't fix this" in drawn[f"unit_{unit_id}_track_2.png"]
    assert drawn[f"unit_{unit_id}_with_final_test.png"].startswith("Its linked final test is drawn")
    for name in drawn:
        assert (tmp_path / "out" / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name


# The Model page's PDF of many graded each unit on its stored offset alone. On a unit the analyzer
# rotated (a stored slope on theory) its X markers and its PASS/FAIL stamp could contradict the
# same unit saved from its chart window -- 8415-1 SN 26's phantom fails again. ONE function grades
# every document now (found while fixing the review of option B, 2026-10-04). Values INVENTED.

_ROTATED = {    # raw errors climb out of band along the travel; the stored slope brings them back
    "error_data": [0.0, 0.02, 0.04, 0.06, 0.08], "theory_data": [0.0, 1.0, 2.0, 3.0, 4.0],
    "upper_limits": [0.05] * 5, "lower_limits": [-0.05] * 5,
    "optimal_offset": 0.0, "optimal_slope": -0.02}


def test_a_saved_document_grades_a_rotated_unit_as_the_analyzer_did():
    from laser_trim_analyzer.core import unit_track as ucm
    d = _ROTATED
    # What the offset alone marks -- the phantom fails the PDF of many drew:
    assert ucm.compute_fail_points(d["error_data"], d["upper_limits"], d["lower_limits"],
                                   offset=d["optimal_offset"]) == [3, 4]
    assert ucm.document_fail_points(d) == []
    # A final test stores no slope and no theory: graded on its offset alone, as it always was.
    ft = {k: v for k, v in d.items() if k not in ("optimal_slope", "theory_data")}
    assert ucm.document_fail_points(ft) == [3, 4]


# ---- 4. Numbers: one rule per kind ------------------------------------------------------------
# The Units tab printed one sigma gradient as 0.005201 and the next as 0.011 (2026-10-04): each
# number chose its own precision. A row of the stats table, a column of the unit list and a row of
# the drift table now share theirs -- enough for three significant digits on the largest, and one
# on the smallest that is not zero, so nothing real is ever shown as a zero.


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


_QA_RENDER_PAGES = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import chart_qa_render_all as harness
import laser_trim_analyzer.database.manager as _m, laser_trim_analyzer.database as _d
db = _m.DatabaseManager(Path(sys.argv[2])); _m._db_manager = db; _d._db_manager = db
harness.VARIANTS = json.loads(sys.argv[4])
harness.SETTLE_SECONDS = 60
missed = harness.render_pages(db, Path(sys.argv[2]), Path(sys.argv[3]), [])
print("MISSED " + json.dumps(missed))
"""


def test_the_qa_render_draws_a_model_stored_under_a_lettered_name_and_names_one_it_could_not(tmp_path):
    """2026-12-17, first run on the work data: the sparse variant is stored under a lettered name
    ("5409B"), its page opens as the model ("5409"), and the harness waited ten minutes for a page
    named "5409B", then called it "not drawn" -- and still exited 0. A lettered name must be drawn,
    a model with nothing on record must be named at once, and render_pages must return it so the
    run can fail. Invented models: 9123-A (cup A of 9123) and 0000."""
    import json
    import os
    import subprocess
    import sys
    from test_model_parts import _trim
    from laser_trim_analyzer.database.manager import DatabaseManager
    repo = pathlib.Path(__file__).resolve().parents[1]
    db = DatabaseManager(tmp_path / "pages.db")
    for n in (1, 2, 3):
        _trim(db, "9123-A", n, "PASS" if n % 2 else "FAIL", day=datetime(2026, 3, n + 1))
    db.close()
    (tmp_path / "out").mkdir()
    run = subprocess.run([sys.executable, "-c", _QA_RENDER_PAGES, str(repo / "scripts"),
                          str(tmp_path / "pages.db"), str(tmp_path / "out"), json.dumps(["9123-A", "0000"])],
                         capture_output=True, text=True, cwd=repo, timeout=240,
                         env=dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(repo / "src")))
    assert run.returncode == 0, run.stderr[-3000:]
    missed = json.loads(next(ln for ln in run.stdout.splitlines() if ln.startswith("MISSED "))[len("MISSED "):])
    assert missed == ["0000"]
    for view in ("overview", "units", "months"):
        assert (tmp_path / "out" / f"page_model_9123-A_{view}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
