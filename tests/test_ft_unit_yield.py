"""Final-test yield per UNIT (James, 2026-12-16).

"the section 3.0 is a customer specific test that needs to be run on every unit in addition to our
standard lin test"; "pre and post cycle is pre and post run-in so thats 1 unit ... both must pass".

Until now the app counted final-test FILES: a unit that failed and passed its re-test read as 50%,
and a unit that passed its standard test and failed Section 3.0 read as one pass and one fail.

The rule (core/yield_stats._ft_unit_tests):
  * a unit is a model and a shop number, with its tests chained while the next one comes within
    FT_UNIT_GAP_DAYS of the one before -- shop numbers are used again months later;
  * a unit's KINDS of test are the letter after its shop number (a track or a cup) and the words
    in the file's name: Section 3.0, pre cycle, post cycle, primary, redundant, inner, outer;
  * first-pass = the FIRST test of every kind passed; final = the LAST test of every kind passed.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

DAY = datetime(2026, 5, 5, 9, 0)
_n = [0]


def _db(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    return DatabaseManager(tmp_path / "ft_units.db")


def _ft(db, model, serial, status, *, when=DAY, words="", future=False):
    """One final-test file as the station names it: <model>-sn<serial>[_<words>]_<date>_<time>."""
    from laser_trim_analyzer.database.models import FinalTestResult as DBFT, StatusType
    _n[0] += 1
    extra = f"_{words}" if words else ""
    hour = when.hour % 12 or 12
    name = (f"{model}-sn{serial}{extra}_{when.month}-{when.day}-{when.year}_"
            f"{hour}-{when.minute:02d} {'AM' if when.hour < 12 else 'PM'}.xls")
    with db.session() as s:
        s.add(DBFT(filename=name, file_path=f"/ft/{_n[0]}", file_hash=f"u{_n[0]}".ljust(64, "0"),
                   model=model, serial=str(serial), test_date=when,
                   file_date=when.replace(hour=0, minute=0), timestamp=when,
                   overall_status=getattr(StatusType, status)))
        s.commit()


def _yield(db, model=None, cutoff=None):
    from laser_trim_analyzer.core.yield_stats import compute_ft_unit_yield
    return compute_ft_unit_yield(db, cutoff, model=model)


@pytest.mark.parametrize("serial,name,expected", [
    ("12", "8508-sn12_5-5-2026_9-00 AM.xls", ("12", "")),
    ("0012", "", ("12", "")),                       # the same unit, written with zeros
    ("12B", "", ("12", "B")),                       # a track or a cup
    ("3P", "", ("3", "P")),                         # primary / redundant by letter
    ("12RC", "", ("12", "RC")),
    ("shop12", "", ("12", "")),                     # the station's own labels
    ("serial 3", "", ("3", "")),
    ("sn7B", "", ("7", "B")),
    ("AB86", "", ("AB86", "")),                     # a model's own short code: still one unit
    ("9Final", "", ("9", "")),                      # a note after the number is not a part
    ("4", "8397-2-sn4_Section 3_0 Test_5-5-2026_9-00 AM.xls", ("4", "section 3.0")),
    ("4", "8071-8-sn4_Post-Cycle_Redundant_5-5-2026.xls", ("4", "post cycle redundant")),
    ("4A", "8071-8-sn4A_pre cycle_5-5-2026.xls", ("4", "A pre cycle")),
    ("Golden", "", (None, "")),                     # not production units
    ("Golden2", "", (None, "")),
    ("TRIAL3", "", (None, "")),
    ("TEST", "", (None, "")),
    ("", "", (None, "")),
    (None, "", (None, "")),
])
def test_how_a_final_test_file_names_its_unit_and_its_kind_of_test(serial, name, expected):
    from laser_trim_analyzer.core.yield_stats import _ft_shop_and_section
    assert _ft_shop_and_section(name, serial) == expected


def test_a_unit_that_fails_then_passes_its_retest_is_one_unit_that_passed(tmp_path):
    db = _db(tmp_path)
    _ft(db, "8232-1", 7, "FAIL")
    _ft(db, "8232-1", 7, "PASS", when=DAY + timedelta(days=3), words="final")
    _ft(db, "8232-1", 8, "PASS")
    u = _yield(db, "8232-1")
    assert u["gradeable_units"] == 2                    # three files, two units
    assert u["first_pass_yield"] == pytest.approx(50.0)
    assert u["final_yield"] == pytest.approx(100.0)
    assert u["retested_units"] == 1
    assert u["tests_per_section"] == pytest.approx(3 / 2)


def test_a_unit_needs_its_standard_test_and_its_section_3_test(tmp_path):
    db = _db(tmp_path)
    _ft(db, "8397-2", 4, "PASS")
    _ft(db, "8397-2", 4, "FAIL", when=DAY + timedelta(hours=1), words="Section 3_0 Test")
    _ft(db, "8397-2", 5, "PASS")
    _ft(db, "8397-2", 5, "PASS", when=DAY + timedelta(hours=1), words="Section 3_0 Test")
    u = _yield(db, "8397-2")
    assert u["gradeable_units"] == 2                    # four files, two units
    assert u["final_yield"] == pytest.approx(50.0)      # unit 4 failed the customer's test


def test_pre_cycle_and_post_cycle_are_one_unit_and_both_must_pass(tmp_path):
    db = _db(tmp_path)
    _ft(db, "8878", 2, "PASS", words="Pre Cycle")
    _ft(db, "8878", 2, "FAIL", when=DAY + timedelta(days=2), words="Post Cycle")
    u = _yield(db, "8878")
    assert u["gradeable_units"] == 1 and u["final_yield"] == pytest.approx(0.0)


def test_primary_and_redundant_and_inner_and_outer_are_kinds_of_their_own(tmp_path):
    db = _db(tmp_path)
    for words, status in (("Primary", "PASS"), ("Redundant", "PASS"), ("Inner", "PASS"),
                          ("Outer", "FAIL")):
        _ft(db, "8492", 9, status, words=words)
    _ft(db, "8492", 9, "PASS", when=DAY + timedelta(days=1), words="Outer")     # the re-test
    u = _yield(db, "8492")
    assert u["gradeable_units"] == 1
    assert u["first_pass_yield"] == pytest.approx(0.0)
    assert u["final_yield"] == pytest.approx(100.0)
    assert u["tests_per_section"] == pytest.approx(5 / 4)


def test_the_letter_after_the_shop_number_is_a_track_of_the_same_unit(tmp_path):
    """8508: one final-test file per track, the letter after the shop number."""
    db = _db(tmp_path)
    for letter, status in (("A", "PASS"), ("B", "PASS"), ("C", "FAIL"), ("D", "PASS")):
        _ft(db, "8508", f"12{letter}", status)
    u = _yield(db, "8508")
    assert u["gradeable_units"] == 1 and u["final_yield"] == pytest.approx(0.0)


def test_a_shop_number_used_again_months_later_is_another_unit(tmp_path):
    db = _db(tmp_path)
    _ft(db, "6607", 15, "FAIL")
    _ft(db, "6607", 15, "PASS", when=DAY + timedelta(days=90))
    u = _yield(db, "6607")
    assert u["gradeable_units"] == 2 and u["final_yield"] == pytest.approx(50.0)


def test_a_retest_within_the_gap_stays_the_same_unit_however_long_the_chain(tmp_path):
    """Hand-trim rework: tests three weeks apart, twice -- still one unit, judged on its last."""
    db = _db(tmp_path)
    _ft(db, "8340-1", 3, "FAIL")
    _ft(db, "8340-1", 3, "FAIL", when=DAY + timedelta(days=21))
    _ft(db, "8340-1", 3, "PASS", when=DAY + timedelta(days=42))
    u = _yield(db, "8340-1")
    assert u["gradeable_units"] == 1 and u["final_yield"] == pytest.approx(100.0)


def test_a_file_with_no_shop_number_is_left_out_and_counted(tmp_path):
    """The station's golden unit and its trial runs are not production units."""
    db = _db(tmp_path)
    _ft(db, "6607", "Golden", "FAIL")
    _ft(db, "6607", "TEST", "FAIL")
    _ft(db, "6607", 1, "PASS")
    u = _yield(db, "6607")
    assert u["gradeable_units"] == 1 and u["final_yield"] == pytest.approx(100.0)
    assert u["no_shop_number_files"] == 2


def test_a_file_dated_in_the_future_is_left_out_and_counted(tmp_path):
    db = _db(tmp_path)
    _ft(db, "6607", 1, "PASS")
    _ft(db, "6607", 2, "FAIL", when=datetime.now() + timedelta(days=40))
    u = _yield(db, "6607")
    assert u["gradeable_units"] == 1 and u["future_dated_files"] == 1


def test_a_window_keeps_the_unit_first_tested_inside_it(tmp_path):
    db = _db(tmp_path)
    _ft(db, "6607", 1, "FAIL", when=DAY - timedelta(days=10))       # first tested before...
    _ft(db, "6607", 1, "PASS", when=DAY + timedelta(days=1))        # ...re-tested inside
    _ft(db, "6607", 2, "PASS", when=DAY + timedelta(days=1))
    u = _yield(db, "6607", cutoff=DAY)
    assert u["gradeable_units"] == 1                                # unit 2 only
    assert u["final_yield"] == pytest.approx(100.0)


def test_final_tests_filed_with_a_leading_zero_count_under_their_model(tmp_path):
    db = _db(tmp_path)
    _ft(db, "2475-08", 1, "PASS")
    _ft(db, "2475-8", 2, "FAIL")
    u = _yield(db, "2475-8")
    assert u["gradeable_units"] == 2 and u["counted_model"] == "2475-8"


def test_the_whole_fleet_counts_every_model(tmp_path):
    db = _db(tmp_path)
    _ft(db, "6607", 1, "PASS")
    _ft(db, "8232-1", 1, "FAIL")
    u = _yield(db)
    assert u["gradeable_units"] == 2 and u["counted_model"] is None


def test_the_units_that_failed_are_counted_per_model(tmp_path):
    """What the dollars lost at final test are counted from: units, not files."""
    from laser_trim_analyzer.core.yield_stats import ft_units_by_model
    db = _db(tmp_path)
    _ft(db, "8232-1", 7, "FAIL")
    _ft(db, "8232-1", 7, "FAIL", when=DAY + timedelta(days=3))      # the same unit, failing again
    _ft(db, "8232-1", 8, "FAIL")
    _ft(db, "8232-1", 8, "PASS", when=DAY + timedelta(days=3))      # recovered on its re-test
    _ft(db, "6607", 1, "PASS")
    by = ft_units_by_model(db, None)
    assert by["8232-1"] == {"units": 2, "first_ok": 0, "final_ok": 1, "failed": 1}
    assert by["6607"] == {"units": 1, "first_ok": 1, "final_ok": 1, "failed": 0}


def test_the_worst_models_list_reads_final_test_per_unit(tmp_path):
    from laser_trim_analyzer.database.manager import compute_unit_id
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR, StatusType, SystemType
    from laser_trim_analyzer.core.yield_stats import worst_models_by_yield
    db = _db(tmp_path)
    day = DAY.replace(hour=0)
    with db.session() as s:
        for shop in range(1, 7):
            s.add(DBAR(filename=f"8232-1_{shop}_TEST DATA_5-5-2026_8-00 AM.xls",
                       file_path=f"/t/{shop}", file_hash=f"w{shop}".ljust(64, "0"), model="8232-1",
                       serial=str(shop), system=SystemType.B, file_date=day, timestamp=day,
                       overall_status=StatusType.PASS, has_multi_tracks=False, processing_time=0.1,
                       unit_id=compute_unit_id("8232-1", str(shop), day)))
        s.commit()
    _ft(db, "8232-1", 1, "FAIL")
    _ft(db, "8232-1", 1, "FAIL", when=DAY + timedelta(days=2))
    _ft(db, "8232-1", 1, "PASS", when=DAY + timedelta(days=4))      # three files, one unit: passed
    _ft(db, "8232-1", 2, "PASS")
    rows, _total = worst_models_by_yield(db, None)
    assert rows[0]["model"] == "8232-1"
    assert rows[0]["ft_units"] == 2
    assert rows[0]["ft_rate"] == pytest.approx(100.0)               # was 50% counted by file
    assert rows[0]["ft_first_pass"] == pytest.approx(50.0)
