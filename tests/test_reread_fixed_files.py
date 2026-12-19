"""Settings > Re-read files the grading fixes change: the stored rows three fixes left behind.

Three fixes of 2026-12-18 change what a file is READ as, so nothing already stored moves until
the file is read again:

  * a laser 1 (LTS) file with no cut and no read voltage is an untrimmed unit, not a failed trim;
  * a laser 2/3 point past the unit's angle (a theory above the test voltage) is not a sweep
    point -- James, 2026-12-18: "i would only drop points that are past the angle or 10v";
  * the best offset (and angle, where the model allows one) is always found.

`core/reread` picks those files out of the STORED data, and only those, and hands them to the
same ingest the Process page runs. These tests store files the way the old code stored them,
then check the selection is exactly the affected ones and that a re-read leaves nothing selected.

Every workbook is invented and built under tmp_path.
"""
import json
import shutil
from pathlib import Path

import pytest
from sqlalchemy import text

import save_rows
from test_no_cut_template import _make_workbook as laser1_workbook
from test_rows_past_the_sweep import OFF_THE_END, _COUNT, _workbook as laser2_workbook

from laser_trim_analyzer.core import reread as rr
from laser_trim_analyzer.core import trim_passes as tp
from laser_trim_analyzer.core.parser import ExcelParser

FT_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "final_test"


# --------------------------------------------------------------------------
# the three tests on stored numbers
# --------------------------------------------------------------------------

_STORED = [0.0, 2.5, 5.0, 7.5, 10.0]


@pytest.mark.parametrize("theory, test_volts, expected", [
    (_STORED + [10.06, 10.12], 10.0, 2),         # two points past the test voltage
    (_STORED[:-1] + [10.04], 10.0, 1),           # the last counted point is the one past it
    (_STORED + [10.06] * 8, 10.0, 8),
    (_STORED, 10.0, 0),                          # ends at the test voltage
    (_STORED + [10.00003], 10.0, 0),             # rounding at the end of the angle
    (_STORED + [10.06] * 9, 10.0, 0),            # nine: the parser leaves such a sheet alone, so does this
    (_STORED[:-1], 10.0, 0),                     # stops short of the end
    (_STORED + [10.06], None, 0), (_STORED + [10.06], 0, 0), (_STORED + [10.06], float("nan"), 0),
    (_STORED + [10.06], 10.06, 0),               # no test voltage on the sheet: the largest theory was stored
    (None, 10.0, 0), ([], 10.0, 0),
])
def test_points_past_the_stored_test_voltage(theory, test_volts, expected):
    assert rr.rows_past_angle(theory, test_volts) == expected


def test_the_stored_rule_is_the_parsers_own():
    """One rule: what the selection finds on stored numbers is what the parser drops from a sheet."""
    theory = _STORED + [10.06, 10.12]
    assert len(theory) - rr.rows_past_angle(theory, 10.0) == tp.rows_in_angle(theory, 10.0)


def test_a_sweep_with_no_read_voltage_is_error_equal_to_minus_theory():
    theory = [i * 0.25 for i in range(40)]
    assert rr.no_read_voltage([-t for t in theory], theory) is True
    assert rr.no_read_voltage([-t for t in theory[:-1]] + [0.004], theory) is False       # one real reading
    assert rr.no_read_voltage([-t for t in theory[:9]], theory[:9]) is False               # too few to say
    assert rr.no_read_voltage([None] * 3 + [-t for t in theory[3:]], theory) is True       # ungraded ends
    assert rr.no_read_voltage([-t for t in theory], None) is False
    assert rr.no_read_voltage([0.001] * 40, [0.0] * 40) is False
    assert rr.no_read_voltage([0.0] * 40, [0.0] * 40) is False, "an all-zero sweep is not this"


def test_can_pass_is_the_apps_own_exact_test():
    n = 21
    errors = [0.013 + 0.004 * ((i % 5) - 2) for i in range(n)]         # needs an offset of about -0.013
    upper, lower = [0.01] * n, [-0.01] * n
    assert rr.can_pass(errors, upper, lower, None, (), (0.0, 0.0)) is True
    out = list(errors); out[7] += 0.05
    assert rr.can_pass(out, upper, lower, None, (), (0.0, 0.0)) is False
    assert rr.can_pass(out, upper, lower, None, (7,), (0.0, 0.0)) is True               # an excluded point
    blank = list(errors); blank[4] = None
    assert rr.can_pass(blank, upper, lower, None, (), (0.0, 0.0)) is False              # graded, no reading
    ungraded = list(blank); up2 = list(upper); up2[4] = None
    assert rr.can_pass(ungraded, up2, lower, None, (), (0.0, 0.0)) is True
    # a slope only an angle adjustment removes
    theory = [i * 0.5 for i in range(n)]
    tilted = [0.004 * t for t in theory]
    assert rr.can_pass(tilted, upper, lower, theory, (), (0.0, 0.0)) is False
    assert rr.can_pass(tilted, upper, lower, theory, (), (-0.01, 0.01)) is True


# --------------------------------------------------------------------------
# on a database: store as the old code did, select, re-read
# --------------------------------------------------------------------------

@pytest.fixture
def db(tmp_path, monkeypatch):
    from laser_trim_analyzer.database.manager import DatabaseManager
    d = DatabaseManager(tmp_path / "run.db")
    save_rows.inject(d, monkeypatch)
    return d


def _ingest(db, folder, *, incremental=True):
    from laser_trim_analyzer.core.ingest_run import run_folder
    res = run_folder(str(folder), db=db, config=None, incremental=incremental)
    assert res.ok, res.error
    return res


def _as_the_old_code_stored_them(monkeypatch):
    """Undo the two parse fixes for one ingest, so the database holds what it holds at work."""
    m = pytest.MonkeyPatch()
    m.setattr(tp, "rows_in_angle", lambda theory, test_volts: len(theory))
    m.setattr(ExcelParser, "_lin_error_has_no_read_voltage", staticmethod(lambda df: False))
    return m


@pytest.fixture
def stored(db, tmp_path, monkeypatch):
    """Three laser files stored the old way: one with rows past the test voltage, one with no
    read voltage, one that is neither."""
    folder = tmp_path / "laser"
    folder.mkdir()
    past = laser2_workbook(folder, past=[OFF_THE_END, OFF_THE_END], before={"past": [OFF_THE_END, OFF_THE_END]})
    plain = laser2_workbook(folder, filename="9999_8_TEST DATA_1-2-2026_9-30 AM.xlsx")
    blank = folder / "7777_5_TA_Test Data_1-2-2026_10-00 AM.xlsx"
    laser1_workbook(blank, lin_error="no_reading")
    old = _as_the_old_code_stored_them(monkeypatch)
    try:
        _ingest(db, folder)
    finally:
        old.undo()
    return {"folder": folder, "past": past, "plain": plain, "blank": blank}


def _tracks(db, filename):
    with db.session() as s:
        return [dict(r._mapping) for r in s.execute(text(
            "SELECT t.status, t.linearity_pass, json_array_length(t.position_data) AS n, "
            "json_array_length(t.untrimmed_positions) AS n_before, "
            # a JSON column that holds nothing holds the TEXT null, not SQL NULL
            "(t.error_data IS NOT NULL AND t.error_data <> 'null') AS has_error, "
            "a.overall_status FROM track_results t JOIN analysis_results a ON a.id = t.analysis_id "
            "WHERE a.filename = :f"), {"f": filename})]


def test_the_fixture_really_is_stored_the_old_way(db, stored):
    past, = _tracks(db, stored["past"].name)
    assert past["n"] == _COUNT + 2 and past["linearity_pass"] == 0
    blank, = _tracks(db, stored["blank"].name)
    assert blank["has_error"] == 1 and blank["linearity_pass"] == 0 and blank["overall_status"] != "UNTRIMMED"
    plain, = _tracks(db, stored["plain"].name)
    assert plain["n"] == _COUNT and plain["linearity_pass"] == 1


def test_the_selection_is_the_affected_files_and_says_why(db, stored):
    sel = rr.select(db)
    by_name = {c.filename: c.reasons for c in sel.files}
    assert by_name == {stored["past"].name: (rr.PAST_ANGLE,), stored["blank"].name: (rr.NO_READING,)}
    assert sel.count(rr.PAST_ANGLE) == 1 and sel.count(rr.NO_READING) == 1 and sel.count(rr.BETTER_FIT) == 0
    assert sel.final_test_ids == [] and len(sel) == 2
    assert all(c.file_path and Path(c.file_path).exists() for c in sel.files)


def test_a_re_read_stores_what_the_fixed_code_reads_and_leaves_nothing_selected(db, stored):
    report = rr.reread(db, None, rr.select(db))
    assert report.ok, report.error
    assert (report.selected, report.read, report.unreachable) == (2, 2, 0)

    past, = _tracks(db, stored["past"].name)
    assert past["n"] == _COUNT and past["n_before"] == _COUNT
    assert past["linearity_pass"] == 1, "it failed only on the rows past its angle"
    blank, = _tracks(db, stored["blank"].name)
    assert blank["overall_status"] == "UNTRIMMED" and blank["linearity_pass"] is None
    assert blank["has_error"] == 0, "an untrimmed unit has no trimmed sweep"
    assert (report.now_pass, report.now_untrimmed, report.unchanged) == (1, 1, 0)

    assert len(rr.select(db)) == 0, "starting again must find nothing left to do"
    with db.session() as s:
        assert s.execute(text("SELECT COUNT(*) FROM analysis_results")).scalar() == 3, "updated in place"


def test_the_summary_says_what_moved(db, stored):
    report = rr.reread(db, None, rr.select(db))
    line = report.summary()
    assert "2 files read again" in line
    assert "1 that failed now passes" in line and "1 is now recorded as not trimmed" in line
    assert "unreachable" not in line and "could not" not in line


def test_a_file_that_cannot_be_reached_is_named_and_nothing_of_it_changes(db, stored):
    stored["past"].unlink()
    before = _tracks(db, stored["past"].name)
    report = rr.reread(db, None, rr.select(db))
    assert report.ok, report.error
    assert (report.selected, report.read, report.unreachable) == (2, 1, 1)
    assert _tracks(db, stored["past"].name) == before
    assert "1 file could not be reached" in report.summary() and "work network" in report.summary()
    assert [c.filename for c in rr.select(db).files] == [stored["past"].name], "still waiting for its file"


def test_a_file_that_is_there_but_cannot_be_read_is_said_so_never_called_the_same_verdict(db, stored):
    """Found on the share, but no longer a workbook (cut short by a copy, say). Whatever the ingest
    stores for it, the line the user reads must not count it among the files that "read the same"."""
    stored["past"].write_bytes(b"this is not a workbook")
    report = rr.reread(db, None, rr.select(db))
    assert report.ok, report.error
    assert (report.selected, report.unreachable) == (2, 0)
    assert report.unreadable == 1 and report.now_untrimmed == 1 and report.unchanged == 0
    assert report.read + report.unreadable == 2
    line = report.summary()
    assert "1 file was found but could not be read" in line and "same verdict" not in line
    now, = _tracks(db, stored["past"].name)
    assert now["linearity_pass"] != 1, "a file nobody could read never becomes a pass"


def test_nothing_selected_is_said_plainly_and_touches_nothing(db, tmp_path):
    folder = tmp_path / "laser"
    folder.mkdir()
    laser2_workbook(folder)
    _ingest(db, folder)
    sel = rr.select(db)
    assert len(sel) == 0
    report = rr.reread(db, None, sel)
    assert report.ok and report.selected == 0 and "Nothing" in report.summary()


def test_a_stored_fail_that_an_allowed_offset_passes_is_selected_and_regraded(db, tmp_path):
    """The old search could miss a passing offset; such a row is stored FAIL. Emulated here by
    storing a passing file and writing FAIL over its verdict."""
    folder = tmp_path / "laser"
    folder.mkdir()
    path = laser2_workbook(folder)
    _ingest(db, folder)
    with db.session() as s:
        s.execute(text("UPDATE track_results SET linearity_pass = 0, linearity_fail_points = 3, status = 'FAIL'"))
        s.execute(text("UPDATE analysis_results SET overall_status = 'FAIL'"))
        s.commit()
    sel = rr.select(db)
    assert [(c.filename, c.reasons) for c in sel.files] == [(path.name, (rr.BETTER_FIT,))]
    report = rr.reread(db, None, sel)
    assert report.ok and report.now_pass == 1
    assert _tracks(db, path.name)[0]["linearity_pass"] == 1
    assert len(rr.select(db)) == 0


def test_a_stored_fail_nothing_allowed_can_pass_is_left_alone(db, tmp_path):
    from test_rows_past_the_sweep import _COUNT as n   # noqa: F401
    folder = tmp_path / "laser"
    folder.mkdir()
    laser2_workbook(folder)
    _ingest(db, folder)
    with db.session() as s:
        row = s.execute(text("SELECT id, error_data FROM track_results")).one()
        errors = json.loads(row.error_data) if isinstance(row.error_data, str) else list(row.error_data)
        errors[20] += 0.5                                   # ten bands out, in the middle of the sweep
        s.execute(text("UPDATE track_results SET error_data = :e, linearity_pass = 0, status = 'FAIL' WHERE id = :i"),
                  {"e": json.dumps(errors), "i": row.id})
        s.commit()
    assert len(rr.select(db)) == 0


def test_a_final_test_stored_fail_that_an_allowed_offset_passes_is_regraded(db, tmp_path):
    folder = tmp_path / "ft"
    folder.mkdir()
    for p in FT_FIXTURES.glob("*.xls"):
        shutil.copy2(p, folder / p.name)
    _ingest(db, folder)
    with db.session() as s:
        passing = s.execute(text(
            "SELECT f.id, f.filename FROM final_test_results f JOIN final_test_tracks t ON t.final_test_id = f.id "
            "GROUP BY f.id HAVING MIN(t.linearity_pass) = 1 ORDER BY f.id LIMIT 1")).first()
        assert passing is not None, "a final-test fixture that passes is needed for this test"
        s.execute(text("UPDATE final_test_tracks SET linearity_pass = 0, linearity_fail_points = 2 WHERE final_test_id = :i"),
                  {"i": passing.id})
        s.execute(text("UPDATE final_test_results SET linearity_pass = 0 WHERE id = :i"), {"i": passing.id})
        s.commit()
    sel = rr.select(db)
    assert sel.final_test_ids == [passing.id] and sel.files == []
    report = rr.reread(db, None, sel)
    assert report.ok, report.error
    assert report.final_tests_regraded == 1 and "1 final test" in report.summary()
    with db.session() as s:
        assert s.execute(text("SELECT linearity_pass FROM final_test_results WHERE id = :i"), {"i": passing.id}).scalar() == 1
    assert len(rr.select(db)) == 0


def test_a_row_past_the_sheets_count_but_inside_the_angle_is_not_selected(db, tmp_path):
    """The sheet says 40 points and holds 41, the last at the test voltage: nothing to change, so
    nothing to read again (the first version of this selection picked such files by the count)."""
    folder = tmp_path / "laser"
    folder.mkdir()
    path = laser2_workbook(folder, count=_COUNT - 1)
    _ingest(db, folder)
    assert _tracks(db, path.name)[0]["n"] == _COUNT
    assert len(rr.select(db)) == 0


def test_a_last_counted_point_past_the_angle_is_selected_and_dropped_by_the_re_read(db, tmp_path):
    """The unit's length is a little short of the sweep, so the sheet's own last counted point has
    a theory of 10.10 V. Stored the old way it is a sweep point; the re-read drops it."""
    folder = tmp_path / "laser"
    folder.mkdir()
    path = laser2_workbook(folder, length=79.2, before={"length": 79.2})
    old = _as_the_old_code_stored_them(None)
    try:
        _ingest(db, folder)
    finally:
        old.undo()
    assert _tracks(db, path.name)[0]["n"] == _COUNT
    sel = rr.select(db)
    assert [(c.filename, c.reasons) for c in sel.files] == [(path.name, (rr.PAST_ANGLE,))]
    report = rr.reread(db, None, sel)
    assert report.ok and report.read == 1
    now, = _tracks(db, path.name)
    assert now["n"] == _COUNT - 1 and now["n_before"] == _COUNT - 1
    assert len(rr.select(db)) == 0


def test_an_untrimmed_unit_with_points_past_the_angle_is_selected_too(db, tmp_path):
    """A file with no cut holds only its first sweep; that sweep is what is looked at."""
    from openpyxl import load_workbook
    folder = tmp_path / "laser"
    folder.mkdir()
    path = laser2_workbook(folder, before={"past": [OFF_THE_END]})
    wb = load_workbook(path)
    del wb["SEC1 TRK1 1 TRM1"]                       # no trimmed sheet: an untrimmed unit
    wb.save(path)
    old = _as_the_old_code_stored_them(None)
    try:
        _ingest(db, folder)
    finally:
        old.undo()
    before, = _tracks(db, path.name)
    assert before["overall_status"] == "UNTRIMMED" and before["n_before"] == _COUNT + 1
    sel = rr.select(db)
    assert [(c.filename, c.reasons) for c in sel.files] == [(path.name, (rr.PAST_ANGLE,))]
    assert rr.reread(db, None, sel).ok
    assert _tracks(db, path.name)[0]["n_before"] == _COUNT
    assert len(rr.select(db)) == 0


def test_the_question_names_only_what_there_is_to_do():
    files = [rr.Candidate(i, f"f{i}.xls", None, "9999", (rr.NO_READING,)) for i in range(1, 1301)]
    both = rr.Selection(files=files, final_test_ids=[1]).question()
    assert both.startswith("Read 1,300 laser files again and re-grade 1 final test?")
    assert "1,300  laser 1 files with no cut and no read voltage" in both and "past the" not in both
    assert rr.Selection(final_test_ids=[1, 2]).question().startswith("Re-grade 2 final tests?")
    assert rr.Selection(files=files[:1]).question().startswith("Read 1 laser file again?")


def test_an_empty_list_of_final_tests_is_nothing_never_everything(db, tmp_path):
    """`only_ids=[]` reaching "no filter" would re-grade every final test in the database."""
    from laser_trim_analyzer.core.ft_regrade import regrade_final_tests
    folder = tmp_path / "ft"
    folder.mkdir()
    for p in list(FT_FIXTURES.glob("*.xls"))[:2]:
        shutil.copy2(p, folder / p.name)
    _ingest(db, folder)
    assert len(db.get_final_tests_for_regrade(only_legacy=False)) == 2
    assert db.get_final_tests_for_regrade(only_legacy=False, only_ids=[]) == []
    assert regrade_final_tests(db, only_legacy=False, only_ids=[], apply=True).examined == 0
    one = db.get_final_tests_for_regrade(only_legacy=False)[1]["id"]
    assert [r["id"] for r in db.get_final_tests_for_regrade(only_legacy=False, only_ids=[one])] == [one]
    assert [r["id"] for r in db.get_final_tests_for_regrade(only_legacy=False, only_ids=range(1, 2000))] \
        == [r["id"] for r in db.get_final_tests_for_regrade(only_legacy=False)], "a long list keeps the order"


def test_stop_before_the_run_changes_nothing(db, stored):
    import threading
    stop = threading.Event()
    stop.set()
    before = _tracks(db, stored["past"].name)
    report = rr.reread(db, None, rr.select(db), cancel=stop)
    assert report.stopped and report.read == 0
    assert _tracks(db, stored["past"].name) == before
    assert "Stopped" in report.summary()
