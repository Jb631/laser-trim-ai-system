"""The sweep's checks of yield per unit by MODEL are made to fail first (CLAUDE.md: a check that
cannot fail proves nothing).

scripts/app_qa_sweep.check_units_by_model_on_database holds the letters rule, the final-test links
and final-test units to its own SQL and its own statement of the rules. Each test below breaks ONE
rule in the app and asserts the check that owns it turns red. The sweep sets the app's
database globals and matplotlib's backend at import, so it runs in a subprocess
(tests/test_sweep_db_checks.py's runner); no window is opened.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_ft_unit_yield import _ft
from test_model_parts import _trim
from test_sweep_db_checks import _run_code

NOW = datetime.now().replace(hour=9, minute=0, second=0, microsecond=0)
TRIM_DAY = (NOW - timedelta(days=40)).replace(hour=0)


def _scratch(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    db = DatabaseManager(tmp_path / "units.db")
    for shop in (11, 12):                                   # 8508: four tracks, one unit
        for i, letter in enumerate("ABCD"):
            _trim(db, f"8508-{letter}", shop, "PASS", at=f"{8 + i}-00 AM", day=TRIM_DAY)
    _trim(db, "7953-A", 3, "PASS", day=TRIM_DAY)            # cups: each its own unit
    _trim(db, "7953-B", 4, "FAIL", day=TRIM_DAY)
    for shop in range(1, 7):
        _trim(db, "6607", shop, "PASS", day=TRIM_DAY)
    for letter in "ABCD":                                   # linked by letter as they are saved
        _ft(db, "8508", f"11{letter}", "PASS", when=NOW - timedelta(days=30))
    # 6607: the busiest at final test -- a re-test a week later (one unit), and the same shop
    # number used again 100 days on (another unit)
    _ft(db, "6607", 1, "FAIL", when=NOW - timedelta(days=200))
    _ft(db, "6607", 1, "PASS", when=NOW - timedelta(days=193))
    _ft(db, "6607", 1, "PASS", when=NOW - timedelta(days=93))
    for shop in (2, 3, 4):
        _ft(db, "6607", shop, "PASS", when=NOW - timedelta(days=20))
    stats = db.relink_final_tests_of_lettered_models()      # the app's own matcher makes the links
    assert stats["linked"] == 4, stats
    return db


def _run(db, patch="", sql=""):
    db.close()
    code = (
        "import sqlite3\n"
        "import laser_trim_analyzer.database.manager as _m, laser_trim_analyzer.database as _d\n"
        f"_db = _m.DatabaseManager(r'{db.database_path}'); _m._db_manager = _db; _d._db_manager = _db\n"
        f"_w = sqlite3.connect(r'{db.database_path}'); _w.executescript({sql!r}); _w.commit(); _w.close()\n"
        f"{patch}\n"
        f"raw = sqlite3.connect('file:{db.database_path}?mode=ro', uri=True)\n"
        "sweep.check_units_by_model_on_database(_db, raw)\n")
    r, results = _run_code(code)
    assert r.returncode == 0 and results is not None, r.stdout[-3000:] + r.stderr[-3000:]
    return results


def _failed(results):
    return [n for v, n, _d in results if v == "FAIL"]


def test_the_checks_pass_on_a_database_counted_by_the_rules(tmp_path):
    results = _run(_scratch(tmp_path))
    assert not _failed(results), results
    assert not [r for r in results if r[0] == "WARN"], results      # every check had something
    passed = [n for v, n, _d in results if v == "PASS"]
    assert len(passed) == 5, results
    said = " ".join(d for _v, _n, d in results)
    assert "4 lettered links, 0 to another letter" in said, results
    assert "app 5 units, this file's count 5" in said, results     # 6 files of 6607 in the year


def test_the_letter_check_fails_when_a_lettered_name_is_counted_as_a_model(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "import laser_trim_analyzer.core.yield_stats as ys\n"
        "ys.model_of = lambda n: n\nys.split_part = lambda n: (n, None)\n"))
    assert any("never as a row of its own" in n for n in _failed(results)), results


def test_the_units_check_fails_when_8508s_tracks_are_counted_apart(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "import laser_trim_analyzer.core.yield_stats as ys\n"
        "ys.TRACKS_ON_ONE_ELEMENT = frozenset()\n"))
    assert any("8508's tracks are one unit" in n for n in _failed(results)), results
    assert any("('8508', 8, 2)" in d for _v, _n, d in results), results


def test_the_link_check_fails_when_a_final_test_points_at_another_letters_trim(tmp_path):
    results = _run(_scratch(tmp_path), sql=(
        "UPDATE final_test_results SET linked_trim_id = (SELECT id FROM analysis_results "
        "WHERE model = '8508-D' AND serial = '11') WHERE serial = '11A';"))
    assert any("another letter's trim" in n for n in _failed(results)), results
    assert any("4 lettered links, 1 to another letter" in d for _v, _n, d in results), results


def test_the_final_test_units_check_fails_when_the_gap_rule_is_widened(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "import laser_trim_analyzer.core.yield_stats as ys\nys.FT_UNIT_GAP_DAYS = 3650\n"))
    assert any("chains of tests" in n for n in _failed(results)), results


def test_the_final_test_units_check_fails_when_files_are_counted_as_units(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "import laser_trim_analyzer.core.yield_stats as ys\nys.FT_UNIT_GAP_DAYS = -1\n"))
    assert any("chains of tests" in n for n in _failed(results)), results
