"""The new model page as DATA (gui/qt/model_data.py): no window, no Qt -- a scratch database only.

What the page promises: one page per MODEL (its lettered tracks and cups under it), the export's
lists live, every figure the app's own rule (core/yield_stats, ml/spc), and a part that failed to
load NAMED -- never an empty list.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from test_ft_unit_yield import _ft
from test_model_parts import _trim

DAY = datetime(2026, 5, 5, 9, 0)
NOW = datetime(2026, 6, 1)


def _db(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    return DatabaseManager(tmp_path / "qt_model.db")


def _track(db, analysis_id, *, r=1000.0, err=0.01, lin_pass=True):
    from laser_trim_analyzer.database.models import StatusType, TrackResult as DBTR
    with db.session() as s:
        s.add(DBTR(analysis_id=analysis_id, track_id="TRK1", sigma_gradient=0.01, sigma_threshold=0.05,
                   status=StatusType.PASS if lin_pass else StatusType.FAIL,
                   sigma_pass=True, linearity_pass=lin_pass, final_linearity_error_shifted=err,
                   untrimmed_resistance=r * 0.8, trimmed_resistance=r, resistance_change_percent=25.0,
                   linearity_spec=0.05, linearity_fail_points=0 if lin_pass else 3))
        s.commit()


def _page(db, model, part=None):
    from laser_trim_analyzer.gui.qt.model_data import ModelData
    return ModelData(db, model, part=part, now=NOW)


def test_the_module_needs_no_qt():
    import subprocess
    code = ("import sys; import laser_trim_analyzer.gui.qt.model_data, laser_trim_analyzer.gui.qt.overview_data;"
            "print(sorted(m for m in sys.modules if m.startswith(('PySide6', 'tkinter', 'customtkinter'))))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "PATH": ""})
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def test_a_model_is_listed_once_with_its_letters_under_it(tmp_path):
    from laser_trim_analyzer.gui.qt.model_data import all_models
    db = _db(tmp_path)
    for letter in "AB":
        _trim(db, f"7953-{letter}", 1, "PASS")
    _trim(db, "6607", 1, "PASS")
    _ft(db, "7953", "1A", "PASS")
    assert dict(all_models(db)) == {"7953": 3, "6607": 1}


def test_a_lettered_model_shows_every_stored_name_and_one_can_be_picked(tmp_path):
    db = _db(tmp_path)
    _track(db, _trim(db, "7953-A", 1, "PASS"))
    _track(db, _trim(db, "7953-B", 1, "FAIL"), lin_pass=False)
    whole = _page(db, "7953-B")                      # opened by any of its names: the whole model
    assert (whole.model, whole.part, whole.part_choices) == ("7953", None, ["7953-A", "7953-B"])
    units = whole.sheets["units"]
    assert units.cols[1].title == "Stored name" and len(units.rows) == 2
    one = _page(db, "7953", part="7953-B")
    assert [r[one.sheets["units"].col("Status")] for r in one.sheets["units"].rows] == ["FAIL"]
    assert "Stored name" not in [c.title for c in one.sheets["units"].cols]


def test_the_trim_tile_is_the_apps_unit_yield_and_says_what_it_left_out(tmp_path):
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield
    db = _db(tmp_path)
    _track(db, _trim(db, "6607", 1, "FAIL", at="8-00 AM"), lin_pass=False)
    _track(db, _trim(db, "6607", 1, "PASS", at="9-00 AM"))          # the same unit, re-trimmed
    _track(db, _trim(db, "6607", 2, "PASS"))
    page = _page(db, "6607")
    tile = page.tiles(None)["trim"]
    u = compute_unit_yield(db, None, model="6607")
    assert tile["big"] == f"{u['final_yield']:.1f}" == "100.0" and tile["unit"] == "%"
    assert "2 units" in tile["small"] and "first-pass 50.0%" in tile["small"] and "1 re-trimmed" in tile["small"]


def test_a_first_pass_figure_above_the_final_one_says_how_many_units_did_it(tmp_path):
    """A unit that passes and then fails a re-test is a failed unit, so first-pass can sit ABOVE
    final yield -- which reads as a mistake unless the line under the figure counts those units
    (the work data, 90 days to 11 Dec 2026: final test first-pass 87.1%, final 86.2%)."""
    from laser_trim_analyzer.core.yield_stats import compute_ft_unit_yield, compute_unit_yield, fell_back_note
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    db = _db(tmp_path)
    _track(db, _trim(db, "6607", 1, "PASS", at="8-00 AM"))
    _track(db, _trim(db, "6607", 1, "FAIL", at="9-00 AM"), lin_pass=False)     # passed, cut again, failed
    _track(db, _trim(db, "6607", 2, "PASS"))
    _track(db, _trim(db, "6607", 3, "FAIL"), lin_pass=False)                    # failed outright: not one of them
    _ft(db, "6607", 1, "PASS")
    _ft(db, "6607", 1, "FAIL", when=DAY + timedelta(days=1))                    # passed, tested again, failed
    _ft(db, "6607", 2, "PASS")
    _ft(db, "6607", 3, "FAIL")                                                  # failed outright: not one of them
    u, f = compute_unit_yield(db, None, model="6607"), compute_ft_unit_yield(db, None, model="6607")
    rates = lambda y: (round(y["first_pass_yield"], 1), round(y["final_yield"], 1), y["passed_then_failed_units"])
    assert rates(u) == (66.7, 33.3, 1) == rates(f), (u, f)       # three units: two pass first, one in the end
    tiles = _page(db, "6607").tiles(None)
    assert "1 passed, then failed a re-trim" in tiles["trim"]["small"], tiles["trim"]["small"]
    assert "1 passed, then failed a re-test" in tiles["ft"]["small"], tiles["ft"]["small"]
    plant = OverviewData(db, days=90, now=NOW)
    assert not plant.failed, plant.failed
    assert "1 passed, then failed a re-trim" in plant.tiles["trim"]["small"], plant.tiles["trim"]["small"]
    assert "1 passed, then failed a re-test" in plant.tiles["ft"]["small"], plant.tiles["ft"]["small"]
    assert fell_back_note({"passed_then_failed_units": 1234}, "re-trim") == "1,234 passed, then failed a re-trim"
    assert fell_back_note({"passed_then_failed_units": 0}, "re-test") == "" == fell_back_note(None, "re-test")


def test_a_unit_its_re_test_rescued_is_not_one_that_passed_and_then_failed(tmp_path):
    from laser_trim_analyzer.core.yield_stats import compute_ft_unit_yield, compute_unit_yield
    db = _db(tmp_path)
    _track(db, _trim(db, "6607", 3, "FAIL", at="8-00 AM"), lin_pass=False)
    _track(db, _trim(db, "6607", 3, "PASS", at="9-00 AM"))                      # failed, cut again, passed
    _ft(db, "6607", 3, "FAIL")
    _ft(db, "6607", 3, "PASS", when=DAY + timedelta(hours=2))                   # failed, tested again, passed
    u, f = compute_unit_yield(db, None, model="6607"), compute_ft_unit_yield(db, None, model="6607")
    assert (u["first_pass_yield"], u["final_yield"], u["passed_then_failed_units"]) == (0.0, 100.0, 0)
    assert (f["first_pass_yield"], f["final_yield"], f["passed_then_failed_units"]) == (0.0, 100.0, 0)
    tiles = _page(db, "6607").tiles(None)
    assert "then failed" not in tiles["trim"]["small"] and "then failed" not in tiles["ft"]["small"], tiles


def _units_that_count(sheet):
    unit, counts = sheet.col("Unit"), sheet.counts_col
    return {r[unit] for r in sheet.rows if r[counts] == "yes"}


def test_the_units_behind_the_trim_figure_are_named_on_the_lists_own_rows(tmp_path):
    """The tile says N units; the list says which files count and which unit each one is -- so the
    figure can be re-counted from the rows it opens to, on screen or pasted into Excel."""
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield
    db = _db(tmp_path)
    _trim(db, "6607", 7, "FAIL")                                  # unit 7: cut twice the same day
    _trim(db, "6607", 7, "PASS", at="10-00 AM", day=DAY + timedelta(hours=2))
    _trim(db, "6607", "7", "PASS", day=DAY + timedelta(days=1))   # the same shop number next day: another unit
    _trim(db, "6607", "9A", "PASS")                               # a serial with a letter after it: shop number 9
    _trim(db, "6607", 30, "UNTRIMMED")                            # never cut: a row, not a unit
    page = _page(db, "6607")
    sheet = page.sheets["units"]
    assert _units_that_count(sheet) == {"6607 · 7 · 2026-05-05", "6607 · 7 · 2026-05-06", "6607 · 9 · 2026-05-05"}
    never_cut = next(r for r in sheet.rows if r[sheet.counts_col] == "no: never cut")
    assert never_cut[sheet.col("Unit")] == "6607 · 30 · 2026-05-05"          # named, though it does not count
    u = compute_unit_yield(db, datetime(2000, 1, 1), model="6607")
    assert u["gradeable_units"] == 3 == len(_units_that_count(sheet))
    assert "3 units" in page.tiles(None)["trim"]["small"]


def test_tracks_cut_together_are_one_unit_on_the_list_and_cups_are_each_their_own(tmp_path):
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield
    db = _db(tmp_path)
    for i, letter in enumerate("ABCD"):                           # 8508: four files, one unit
        _trim(db, f"8508-{letter}", 12 if letter != "C" else "12C", "PASS", at=f"{8 + i}-00 AM")
    for letter in "AB":                                           # 7953's cups: the same shop number, two units
        _trim(db, f"7953-{letter}", 4, "PASS")
    together, cups = _page(db, "8508").sheets["units"], _page(db, "7953").sheets["units"]
    assert _units_that_count(together) == {"8508 · 12 · 2026-05-05"}
    assert _units_that_count(cups) == {"7953-A · 4 · 2026-05-05", "7953-B · 4 · 2026-05-05"}
    far = datetime(2000, 1, 1)
    assert compute_unit_yield(db, far, model="8508")["gradeable_units"] == 1
    assert compute_unit_yield(db, far, model="7953")["gradeable_units"] == 2


def test_one_track_of_a_model_cut_together_says_its_yield_is_the_whole_models(tmp_path):
    db = _db(tmp_path)
    for letter, status in zip("ABCD", ("PASS", "PASS", "FAIL", "PASS")):
        _track(db, _trim(db, f"8508-{letter}", 7, status), lin_pass=status == "PASS")
    tile = _page(db, "8508", part="8508-A").tiles(None)["trim"]
    assert tile["big"] == "0.0" and "counted for 8508 as a whole" in tile["small"]


def test_final_tests_are_listed_by_unit_and_kind_and_the_tile_counts_units(tmp_path):
    db = _db(tmp_path)
    _trim(db, "8397-2", 4, "PASS")
    _ft(db, "8397-2", "4", "PASS")
    _ft(db, "8397-2", "4", "FAIL", words="Section 3.0", when=DAY + timedelta(hours=1))
    _ft(db, "8397-2", "Golden", "PASS")
    page = _page(db, "8397-2")
    ft = page.sheets["final_test"]
    got = sorted((r[ft.col("Unit")], r[ft.col("Kind of test")], r[ft.col("Result")]) for r in ft.rows)
    assert got == [("4", "section 3.0", "FAIL"), ("4", "standard", "PASS"), ("not a unit's number", "standard", "PASS")]
    tile = page.tiles(None)["ft"]
    assert tile["big"] == "0.0"                      # one unit, and it needs BOTH of its tests
    assert "1 unit ·" in tile["small"] and "1 file with no unit number left out" in tile["small"]


def test_month_by_month_leads_with_units_at_both_stations(tmp_path):
    db = _db(tmp_path)
    _track(db, _trim(db, "6607", 1, "FAIL", at="8-00 AM"), lin_pass=False)
    _track(db, _trim(db, "6607", 1, "PASS", at="9-00 AM"))
    _ft(db, "6607", "1", "PASS")
    months = _page(db, "6607").sheets["months"]
    row = months.rows[0]
    assert [c.title for c in months.cols[:4]] == ["Month", "Units trimmed", "Trim first-pass yield %", "Trim final yield %"]
    assert (row[0], row[months.col("Units trimmed")], row[months.col("Trim files")]) == (datetime(2026, 5, 1), 1, 2)
    assert row[months.col("Units final-tested")] == 1 and row[months.col("Final test final yield %")] == 100.0


def test_a_part_that_fails_to_load_is_named_never_an_empty_list(tmp_path, monkeypatch):
    from laser_trim_analyzer.gui.qt import model_data
    db = _db(tmp_path)
    _track(db, _trim(db, "6607", 1, "PASS"))

    def boom(self):
        raise RuntimeError("no such table")
    monkeypatch.setattr(model_data.ModelData, "_load_smoothness", boom)
    page = _page(db, "6607")
    assert page.failed == {"smoothness": "RuntimeError: no such table"}
    assert len(page.sheets["units"].rows) == 1       # the rest of the page still loads


def test_a_measurement_is_summarised_against_its_spec_and_drawn_as_a_spread(tmp_path):
    from laser_trim_analyzer.gui.qt.model_data import Measure
    m = Measure("After trim", "Trimmed resistance", 1, " Ω", ("units", "Trimmed resistance"))
    m.kept = [(DAY + timedelta(days=i), 1000.0 + i) for i in range(10)]
    m.limits = [(1002.0, "spec min"), (1020.0, "spec max")]
    s = m.summary(None)
    assert (s["n"], s["mean"], s["lowest"], s["highest"], s["outside"]) == (10, "1,004.5", "1,000.0", "1,009.0", "20.0")
    assert s["ppk"] == "0.28"                        # (1004.5 - 1002) / (3 x 3.03)
    assert m.summary(DAY + timedelta(days=5))["n"] == 5
    spread = m.spread(None)
    assert sum(spread["bins"]) == 10 and spread["lo"] < 1000.0 and spread["hi"] > 1020.0
    assert m.spread(DAY + timedelta(days=5)) is None     # too few readings to draw


def test_readings_of_a_file_that_failed_to_read_or_is_suspect_are_not_measurements(tmp_path):
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR
    db = _db(tmp_path)
    _track(db, _trim(db, "6607", 1, "PASS"), r=1000.0)
    _track(db, _trim(db, "6607", 2, "ERROR"), r=999.999)
    bad = _trim(db, "6607", 3, "PASS")
    _track(db, bad, r=5000.0)
    with db.session() as s:
        s.query(DBAR).filter(DBAR.id == bad).update({"data_quality": "suspect"})
        s.commit()
    page = _page(db, "6607")
    m = next(x for x in page.measures if x.name == "Trimmed resistance")
    assert [v for _d, v in m.kept] == [1000.0] and m.left == {"suspect": 1}
    units = page.sheets["units"]
    counts = {r[units.col("Serial")]: r[units.col("Counts in yield")] for r in units.rows}
    assert counts == {"1": "yes", "2": "no: failed to read", "3": "no: suspect reading"}
    failed_row = next(r for r in units.rows if r[units.col("Serial")] == "2")
    assert failed_row[units.col("Trimmed resistance")] is None      # never the 999.999 marker


def test_a_file_that_failed_to_read_says_why_on_the_unit_list(tmp_path):
    """"no: failed to read" alone hid the reason the database holds (a failure is named, never
    just counted). The file's own reason first; files stored before that column existed are
    explained by their track's warning or anomaly, as the processed-files views do. Invented."""
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR, TrackResult as DBTR
    db = _db(tmp_path)
    own = _trim(db, "6607", 4, "ERROR")
    _track(db, own, r=999.999)
    old = _trim(db, "6607", 5, "ERROR")
    _track(db, old, r=999.999)
    with db.session() as s:
        s.query(DBAR).filter(DBAR.id == own).update({"error_reason": "no Lin Error sheet in the workbook"})
        s.query(DBAR).filter(DBAR.id == old).update({"error_reason": "  "})        # blank: not a reason
        s.query(DBTR).filter(DBTR.analysis_id == old).update({"linearity_spec_warning": "spec column holds text"})
        s.commit()
    units = _page(db, "6607").sheets["units"]
    counts = {r[units.col("Serial")]: r[units.col("Counts in yield")] for r in units.rows}
    assert counts == {"4": "no: failed to read — no Lin Error sheet in the workbook",
                      "5": "no: failed to read — spec column holds text"}


def test_a_period_ends_on_the_newest_files_day(tmp_path):
    from laser_trim_analyzer.gui.qt.model_data import period_cutoff
    assert period_cutoff(datetime(2026, 5, 5, 14, 30), 30) == datetime(2026, 4, 6)
    assert period_cutoff(datetime(2026, 5, 5), None) is None and period_cutoff(None, 30) is None
