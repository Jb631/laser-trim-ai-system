"""The sweep's check of the quality logs and the plant page's station and month lists (TRACKER K7)
is made to fail first (CLAUDE.md: a check that cannot fail proves nothing).

scripts/app_qa_sweep.check_quality_lines_on_database holds the log reader to the files, the
Station-by-station list to this file's own SQL and to the unit rule, and the Month-by-month list
to the unit rule. Each test below breaks ONE thing and asserts the check that owns it turns red.
The sweep sets the app's database globals and matplotlib's backend at import, so it runs in a
subprocess (tests/test_sweep_db_checks.py's runner); no window is opened. Everything here is invented: models, shop numbers and log rows.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_overview_line import _seed
from test_quality_logs import inspection_file, returns_file
from test_sweep_db_checks import _run_code


def _scratch(tmp_path):
    from laser_trim_analyzer.core import quality_logs as QL
    from laser_trim_analyzer.database.manager import DatabaseManager
    db = DatabaseManager(tmp_path / "lines.db")
    _seed(db)                                     # trim on lasers 1 and 2 in April-May 2026; final test in May
    QL.read_into(db, "inspection", str(inspection_file(tmp_path)))     # March 2026
    QL.read_into(db, "returns", str(returns_file(tmp_path)))           # April 2026
    return db


def _run(db, patch="", sql=""):
    db.close()
    code = (
        "import sqlite3\n"
        "import laser_trim_analyzer.database.manager as _m, laser_trim_analyzer.database as _d\n"
        f"_w = sqlite3.connect(r'{db.database_path}')\n"
        + "".join(f"_w.execute({q!r})\n" for q in ([sql] if sql else []))
        + "_w.commit(); _w.close()\n"
        f"_db = _m.DatabaseManager(r'{db.database_path}'); _m._db_manager = _db; _d._db_manager = _db\n"
        "import laser_trim_analyzer.core.yield_stats as ys\n"
        "import laser_trim_analyzer.gui.qt.overview_data as od\n"
        f"{patch}\n"
        f"raw = sqlite3.connect('file:{db.database_path}?mode=ro', uri=True)\n"
        "sweep.check_quality_lines_on_database(_db, raw)\n")
    r, results = _run_code(code)
    assert r.returncode == 0 and results is not None, r.stdout[-3000:] + r.stderr[-3000:]
    return results


def _failed(results):
    return [n for v, n, _d in results if v == "FAIL"]


def test_the_checks_pass_on_lists_that_show_the_logs_and_the_rule(tmp_path):
    results = _run(_scratch(tmp_path))
    assert not _failed(results), results
    assert not [n for v, n, _d in results if v == "WARN"], results          # nothing went unchecked
    said = " ".join(d for _v, _n, d in results)
    assert "file 8 rows, 5 counted; copy 8 rows, 5 counted" in said, results              # 101-105; 106-108 are not
    assert "row 7 checked, 2 lost; rule 7 units, 2 not passed in the end" in said, results  # laser trim
    assert "2 months: 7 units, 5 passed in the end; rule 7 and 5" in said, results
    # the reader twice, then per window: the order, trim, final test, the log stations; then the months three times
    assert len([n for v, n, _d in results if v == "PASS"]) == 2 + 2 * 4 + 3, results


def test_the_reader_check_fails_when_a_row_is_missing_from_the_copy(tmp_path):
    results = _run(_scratch(tmp_path), sql=(
        "DELETE FROM quality_log_rows WHERE id = (SELECT MIN(id) FROM quality_log_rows WHERE log = 'inspection')"))
    assert [n for n in _failed(results) if "is what its file gives now" in n] == [
        "quality logs: the Inspection reports in the copy is what its file gives now"], results


def test_the_station_check_fails_when_a_stations_losses_are_not_the_logs(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = od.OverviewData._log_losses\n"
        "def _more(self):\n"
        "    d = _real(self)\n"
        "    for v in d.get('plate', {}).values():\n"
        "        v[0] += 1\n"
        "    return d\n"
        "od.OverviewData._log_losses = _more\n"))
    failed = [n for n in _failed(results) if "every station from the logs" in n]
    assert len(failed) == 2, results                                        # both windows
    assert any("Element plate: row" in d for _v, _n, d in results), results


def test_the_station_check_fails_when_laser_trim_shows_the_first_pass_losses(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = od.OverviewData._line\n"
        "def _first_pass(self):\n"
        "    _real(self)\n"
        "    u = self._trim_u\n"
        "    for r in self.views['line'].rows:\n"
        "        if r[0] == 'Laser trim':\n"
        "            r[2] = r[1] - round(u['first_pass_yield'] * r[1] / 100.0)\n"
        "od.OverviewData._line = _first_pass\n"))
    assert len([n for n in _failed(results) if "laser trim is the rule's units" in n]) == 2, results


def test_the_month_check_fails_when_a_laser_is_left_out(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = ys.unit_yield_by_month\n"
        "def _no_laser_1(db, cutoff):\n"
        "    out = _real(db, cutoff)\n"
        "    for m in out.values():\n"
        "        m.pop('B', None)\n"
        "    return out\n"
        "ys.unit_yield_by_month = _no_laser_1\n"))
    assert [n for n in _failed(results) if "month by month" in n] == [
        "month by month: every month's lasers add up to its all-lasers units"], results


def test_the_month_check_fails_when_a_month_of_final_test_is_lost(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = ys.ft_unit_yield_by_month\n"
        "def _lose_newest(db, cutoff):\n"
        "    out = _real(db, cutoff)\n"
        "    out.pop(max(out), None)\n"
        "    return out\n"
        "ys.ft_unit_yield_by_month = _lose_newest\n"))
    assert [n for n in _failed(results) if "month by month" in n] == [
        "month by month: the months add up to the rule's final-tested units and final passes"], results
