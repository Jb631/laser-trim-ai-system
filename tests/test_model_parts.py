"""A letter ending a model name is a track or a cup, never the model (James, 2026-12-16).

"our models use -1,-2 ect not A/B/C we use that for track desination" and "that could be cup A
cup B ect, because some models have multiple cups (decks)". The trim files name each lettered part
as if it were a model of its own (`8508-A`, `7953-1B`, `8506A`); final test files it under the
model and puts the letter after the shop number (`sn12B`).

What these tests hold the app to:
  * the name rule itself (core/model_names.split_part / model_of);
  * yield per unit counts by MODEL: 8508's four tracks are cut on one element in one visit to the
    laser, so they are ONE unit that passes only when all four do; everywhere else each letter is
    an element of its own, trimmed under its own shop numbers;
  * a final test is linked to the trim of ITS letter, never to another letter's.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from laser_trim_analyzer.core.model_names import (
    TRACKS_ON_ONE_ELEMENT, model_of, part_label, split_part)

DAY = datetime(2026, 5, 5)


# ---- the name rule ------------------------------------------------------------------------------

@pytest.mark.parametrize("name,model,letter", [
    ("8508-A", "8508", "A"),          # hyphen + letter
    ("8506A", "8506", "A"),           # letter glued to the number
    ("7953-1B", "7953-1", "B"),       # glued to a dash-number variant
    ("7270-10C", "7270-10", "C"),
    ("7286-10c", "7286-10", "C"),     # the files write it both ways
    ("8747E", "8747", "E"),
    ("7953A", "7953", "A"),           # the old glued spelling of 7953-A (MODEL_ALIASES)
    ("6607", "6607", None),
    ("8340-1", "8340-1", None),       # a number is a variant of the model, never a track
    ("8340", "8340", None),
    ("7302-CT", "7302-CT", None),     # two letters: something else, left alone
    ("8711-S", "8711-S", None),       # a letter outside A-E: left alone
    ("7513-Lin", "7513-Lin", None),
    ("Unknown", "Unknown", None),
    ("2475-08", "2475-8", None),      # final test writes the variant with a leading zero
    ("", "", None),
    (None, None, None),
])
def test_a_trailing_letter_is_a_part_of_the_model_named_by_the_rest(name, model, letter):
    assert split_part(name) == (model, letter)
    assert model_of(name) == model


def test_8508_is_the_model_whose_tracks_are_cut_together():
    assert "8508" in TRACKS_ON_ONE_ELEMENT
    assert part_label("8508", "A") == "track A"
    assert part_label("7953", "A") == "A"          # a cup or a track: the files do not say which
    assert part_label("6607", None) == ""


# ---- yield per unit, by model ------------------------------------------------------------------

def _db(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    return DatabaseManager(tmp_path / "parts.db")


_n = [0]


def _trim(db, name, serial, status, *, at="8-00 AM", day=DAY, system="A"):
    """One trim file as the lasers write it: the lettered name is the file's "model"."""
    from laser_trim_analyzer.database.manager import compute_unit_id
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR, StatusType, SystemType
    _n[0] += 1
    with db.session() as s:
        row = DBAR(
            filename=f"{name}_{serial}_TEST DATA_{day.month}-{day.day}-{day.year}_{at}.xls",
            file_path=f"/f/{_n[0]}", file_hash=f"p{_n[0]}".ljust(64, "0"),
            model=name, serial=str(serial), system=getattr(SystemType, system), file_date=day,
            timestamp=day, overall_status=getattr(StatusType, status), has_multi_tracks=False,
            processing_time=0.1, unit_id=compute_unit_id(name, str(serial), day))
        s.add(row)
        s.commit()
        return row.id


def test_four_tracks_cut_together_are_one_unit_that_passes_only_when_all_four_do(tmp_path):
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield
    db = _db(tmp_path)
    for letter, status in (("A", "PASS"), ("B", "PASS"), ("C", "FAIL"), ("D", "PASS")):
        _trim(db, f"8508-{letter}", 12, status)                 # unit 12: track C failed
    for letter in "ABCD":
        _trim(db, f"8508-{letter}", 13, "PASS")                 # unit 13: all four passed
    u = compute_unit_yield(db, None, model="8508")
    assert u["gradeable_units"] == 2                            # two units, not eight
    assert u["final_yield"] == pytest.approx(50.0)
    assert u["counted_model"] == "8508" and u["parts"] == ["A", "B", "C", "D"]


def test_a_track_retrimmed_under_a_lettered_serial_is_still_that_track(tmp_path):
    """The lasers write track A's serial as '12' on one file and '12A' on the next. The re-trim
    replaces the first attempt; it is not a fifth section whose early FAIL is never superseded."""
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield
    db = _db(tmp_path)
    _trim(db, "8508-A", "12", "FAIL", at="8-00 AM")
    _trim(db, "8508-A", "12A", "PASS", at="9-30 AM")
    for letter in "BCD":
        _trim(db, f"8508-{letter}", "12", "PASS", at="8-10 AM")
    u = compute_unit_yield(db, None, model="8508")
    assert u["gradeable_units"] == 1
    assert u["first_pass_yield"] == pytest.approx(0.0)          # track A failed its first cut
    assert u["final_yield"] == pytest.approx(100.0)             # ...and passed its last
    assert u["attempts_per_section"] == pytest.approx(5 / 4)
    assert u["rework_units"] == 1


def test_a_cup_is_an_element_of_its_own_even_with_the_same_shop_number(tmp_path):
    """Cups are trimmed apart, each under its own shop numbers, so cup A number 5 and cup B number
    5 are two elements: two units at 50%, never one unit that failed."""
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield
    db = _db(tmp_path)
    _trim(db, "7953-A", 5, "PASS")
    _trim(db, "7953-B", 5, "FAIL")
    u = compute_unit_yield(db, None, model="7953")
    assert u["gradeable_units"] == 2
    assert u["final_yield"] == pytest.approx(50.0)
    assert u["parts"] == ["A", "B"]


def test_asking_for_one_track_of_8508_answers_for_the_whole_unit(tmp_path):
    """A track on its own has no unit yield: the unit is the element with all four tracks."""
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield
    db = _db(tmp_path)
    for letter, status in (("A", "PASS"), ("B", "PASS"), ("C", "FAIL"), ("D", "PASS")):
        _trim(db, f"8508-{letter}", 12, status)
    whole = compute_unit_yield(db, None, model="8508")
    one = compute_unit_yield(db, None, model="8508-A")
    assert one == whole
    assert one["counted_model"] == "8508"


def test_asking_for_one_cup_answers_for_that_cup(tmp_path):
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield
    db = _db(tmp_path)
    _trim(db, "7953-A", 5, "PASS")
    _trim(db, "7953-A", 6, "PASS")
    _trim(db, "7953-B", 5, "FAIL")
    a = compute_unit_yield(db, None, model="7953-A")
    assert a["gradeable_units"] == 2 and a["final_yield"] == pytest.approx(100.0)
    assert a["counted_model"] == "7953" and a["parts"] == ["A"]


def test_a_model_with_no_letters_counts_as_it_always_did(tmp_path):
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield
    db = _db(tmp_path)
    _trim(db, "6607", 1, "PASS")
    _trim(db, "6607", 2, "FAIL")
    u = compute_unit_yield(db, None, model="6607")
    assert u["gradeable_units"] == 2 and u["final_yield"] == pytest.approx(50.0)
    assert u["counted_model"] == "6607" and u["parts"] == []


def test_the_worst_models_list_has_one_row_per_model_not_per_letter(tmp_path):
    from laser_trim_analyzer.core.yield_stats import worst_models_by_yield
    db = _db(tmp_path)
    for shop in range(1, 7):                                    # six 8508 units, track C fails on two
        for letter in "ABCD":
            _trim(db, f"8508-{letter}", shop, "FAIL" if (letter == "C" and shop <= 2) else "PASS")
    for shop in range(1, 6):                                    # five cups of each letter
        _trim(db, "8506A", shop, "PASS")
        _trim(db, "8506B", 100 + shop, "FAIL" if shop == 1 else "PASS")
    rows, total = worst_models_by_yield(db, None)
    by_model = {r["model"]: r for r in rows}
    assert set(by_model) == {"8508", "8506"} and total == 2
    assert by_model["8508"]["units"] == 6
    assert by_model["8508"]["final_yield"] == pytest.approx(100.0 * 4 / 6)
    assert by_model["8506"]["units"] == 10
    assert by_model["8506"]["final_yield"] == pytest.approx(90.0)
    assert by_model["8508"]["names"] == ["8508-A", "8508-B", "8508-C", "8508-D"]
    assert by_model["8506"]["names"] == ["8506A", "8506B"]


def test_the_monthly_cohorts_count_by_model_too(tmp_path):
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield_monthly
    db = _db(tmp_path)
    for letter, status in (("A", "PASS"), ("B", "PASS"), ("C", "FAIL"), ("D", "PASS")):
        _trim(db, f"8508-{letter}", 12, status)
    months = compute_unit_yield_monthly(db, "8508")
    assert months == {"2026-05": {"units": 1, "first_pass_yield": 0.0, "final_yield": 0.0,
                                  "attempts_per_section": 1.0, "rework_units": 0}}


# ---- a final test is linked to the trim of its own letter ------------------------------------

def _ft(db, model, serial, when, status="PASS"):
    from laser_trim_analyzer.database.models import FinalTestResult as DBFT, StatusType
    _n[0] += 1
    with db.session() as s:
        row = DBFT(filename=f"{model}-sn{serial}_{when.month}-{when.day}-{when.year}_1-00 PM.xls",
                   file_path=f"/ft/{_n[0]}", file_hash=f"q{_n[0]}".ljust(64, "0"), model=model,
                   serial=str(serial), test_date=when, file_date=when, timestamp=when,
                   overall_status=getattr(StatusType, status))
        s.add(row)
        s.commit()
        return row.id


def _link_of(db, ft_id):
    from laser_trim_analyzer.database.models import FinalTestResult as DBFT
    with db.session() as s:
        ft = s.get(DBFT, ft_id)
        return ft.linked_trim_id, ft.match_method


@pytest.mark.parametrize("matcher", ["at_save", "in_bulk"])
def test_a_final_test_of_track_b_links_to_track_bs_trim_not_the_newest_letter(tmp_path, matcher):
    """Before: the letter was stripped from the final test's serial and the newest trim with that
    shop number won -- track D's, cut last. Of 406 linked A/B/C final tests of 8508, 256 pointed at
    D's trim (work data, Dec 2026)."""
    db = _db(tmp_path)
    ids = {letter: _trim(db, f"8508-{letter}", 12, "PASS", at=f"{8 + i}-00 AM")
           for i, letter in enumerate("ABCD")}
    test_day = DAY + timedelta(days=3)
    fts = {letter: _ft(db, "8508", f"12{letter}", test_day) for letter in "ABCD"}
    if matcher == "at_save":
        for letter, ft_id in fts.items():
            with db.session() as s:
                trim_id, _conf, _days, method = db._find_matching_trim(
                    s, "8508", f"12{letter}", test_day)
            assert trim_id == ids[letter], letter
            assert method == "part_letter"
    else:
        db.rematch_unlinked_final_tests()
        for letter, ft_id in fts.items():
            assert _link_of(db, ft_id) == (ids[letter], "part_letter"), letter


@pytest.mark.parametrize("matcher", ["at_save", "in_bulk"])
def test_a_final_test_never_links_to_another_letters_trim(tmp_path, matcher):
    """Only track D was trimmed. Track B's final test has no trim on file: it stays unlinked."""
    db = _db(tmp_path)
    _trim(db, "8508-D", 12, "PASS")
    test_day = DAY + timedelta(days=3)
    ft_id = _ft(db, "8508", "12B", test_day)
    if matcher == "at_save":
        with db.session() as s:
            assert db._find_matching_trim(s, "8508", "12B", test_day)[0] is None
    else:
        db.rematch_unlinked_final_tests()
        assert _link_of(db, ft_id) == (None, None)


@pytest.mark.parametrize("matcher", ["at_save", "in_bulk"])
def test_a_final_test_with_no_letter_still_links_by_shop_number(tmp_path, matcher):
    """A final test that names no letter cannot say which part it tested: the newest trim with its
    shop number is still the best link there is (unchanged)."""
    db = _db(tmp_path)
    _trim(db, "8506A", 7, "PASS", at="8-00 AM")
    newest = _trim(db, "8506B", 7, "PASS", at="9-00 AM")
    test_day = DAY + timedelta(days=2)
    ft_id = _ft(db, "8506", "7", test_day)
    if matcher == "at_save":
        with db.session() as s:
            trim_id, _c, _d, method = db._find_matching_trim(s, "8506", "7", test_day)
        assert (trim_id, method) == (newest, "model_variant")
    else:
        db.rematch_unlinked_final_tests()
        assert _link_of(db, ft_id) == (newest, "model_variant")


def test_links_made_to_the_wrong_letter_are_put_right_once(tmp_path):
    """The start-up repair: a final test of a lettered model linked to another letter's trim is
    re-linked to its own letter's, or unlinked when that letter has no trim; one that had no link
    gets its own letter's. Links of models with no lettered parts are not touched."""
    from laser_trim_analyzer.database.models import FinalTestResult as DBFT
    db = _db(tmp_path)
    a = _trim(db, "8508-A", 12, "PASS", at="8-00 AM")
    c = _trim(db, "8508-C", 12, "PASS", at="8-30 AM")
    d = _trim(db, "8508-D", 12, "PASS", at="9-00 AM")
    plain = _trim(db, "6607", 30, "PASS")
    test_day = DAY + timedelta(days=3)
    ft_a = _ft(db, "8508", "12A", test_day)
    ft_b = _ft(db, "8508", "12B", test_day)
    ft_c = _ft(db, "8508", "12C", test_day)         # never linked: the old matcher kept the "c"
    ft_d = _ft(db, "8508", "12D", test_day)
    ft_plain = _ft(db, "6607", "30", test_day)
    with db.session() as s:                         # as the old matcher left them
        for ft_id, trim_id in ((ft_a, d), (ft_b, d), (ft_d, d), (ft_plain, plain)):
            ft = s.get(DBFT, ft_id)
            ft.linked_trim_id, ft.match_method, ft.match_confidence = trim_id, "model_variant", 0.7
        s.commit()
    stats = db.relink_final_tests_of_lettered_models()
    assert _link_of(db, ft_a) == (a, "part_letter")
    assert _link_of(db, ft_b) == (None, None)
    assert _link_of(db, ft_c) == (c, "part_letter")
    assert _link_of(db, ft_d)[0] == d
    assert _link_of(db, ft_plain) == (plain, "model_variant")
    assert stats == {"checked": 4, "relinked": 1, "unlinked": 1, "linked": 1, "unchanged": 1}


# ---- the V6 screens that read these numbers (no window is opened) --------------------------------

@pytest.mark.parametrize("row,opens", [
    ({"model": "6607", "names": ["6607"]}, "6607"),
    ({"model": "8508", "names": ["8508-A", "8508-B"]}, "8508-A"),    # no file is named "8508"
    ({"model": "7953", "names": ["7953", "7953-A", "7953-B"]}, "7953"),
    ({"model": "6607"}, "6607"),                                     # a row from older code
])
def test_a_worst_models_row_opens_a_name_the_model_page_has_files_for(row, opens):
    from laser_trim_analyzer.gui.v6.widgets.worst_models_list import row_target
    assert row_target(row) == opens


def test_the_model_page_says_when_its_yield_is_the_whole_models():
    from laser_trim_analyzer.core.yield_stats import counted_as_note
    assert counted_as_note("8508-A", {"counted_model": "8508", "parts": ["A", "B", "C", "D"]}) == \
        "counted for 8508 as a whole: tracks A, B, C, D are one unit"
    assert counted_as_note("7953-A", {"counted_model": "7953", "parts": ["A"]}) == ""
    assert counted_as_note("6607", {"counted_model": "6607", "parts": []}) == ""
