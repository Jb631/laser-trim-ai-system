"""The sweep's checks of the new screens (gui/qt) are made to fail first (CLAUDE.md: a check that
cannot fail proves nothing).

scripts/app_qa_sweep.check_new_screens_on_database holds the plant page, a model's page and the
findings list to the unit rule, to each other and to its own SQL. Each test below breaks ONE thing
in the screens' data and asserts the check that owns it turns red. The sweep sets the app's
database globals and matplotlib's backend at import, so it runs in a subprocess
(tests/test_sweep_db_checks.py's runner); no window is opened, and the screens' data needs no Qt.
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
    db = DatabaseManager(tmp_path / "screens.db")
    for shop in range(1, 9):                                # 6607: the most trim rows; even units fail first
        _trim(db, "6607", shop, "PASS" if shop % 2 else "FAIL", day=TRIM_DAY - timedelta(days=shop * 9))
    _trim(db, "6607", 2, "PASS", at="10-00 AM", day=TRIM_DAY - timedelta(days=18) + timedelta(hours=2))   # cut again: passes
    _trim(db, "6607", 77, "PASS", day=TRIM_DAY)             # marked suspect below: a row, never a unit
    _trim(db, "6607", 78, "UNTRIMMED", day=TRIM_DAY)        # never cut: a row, never a unit
    bad = _trim(db, "6607", 79, "ERROR", day=TRIM_DAY)      # failed to read: a row that says why
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR
    with db.session() as s:
        s.query(DBAR).filter(DBAR.id == bad).update({"error_reason": "no Lin Error sheet in the workbook"})
        s.commit()
    for shop in (11, 12):                                   # 8508: four tracks, one unit
        for i, letter in enumerate("ABCD"):
            _trim(db, f"8508-{letter}", shop, "PASS", at=f"{8 + i}-00 AM", day=TRIM_DAY)
    _trim(db, "7953-A", 3, "PASS", day=TRIM_DAY)            # cups: each its own unit
    _trim(db, "7953-B", 3, "FAIL", day=TRIM_DAY)
    for shop in (1, 2, 3):
        _ft(db, "6607", shop, "PASS", when=NOW - timedelta(days=20))
    _ft(db, "6607", 4, "FAIL", when=NOW - timedelta(days=20))
    _ft(db, "6607", 4, "PASS", when=NOW - timedelta(days=13))      # re-tested: one unit, passes in the end
    _ft(db, "6607", 5, "FAIL", when=NOW - timedelta(days=150))
    for shop in (6, 7):                                     # passed, tested again the next day, failed
        _ft(db, "6607", shop, "PASS", when=NOW - timedelta(days=20))
        _ft(db, "6607", shop, "FAIL", when=NOW - timedelta(days=19))
    return db


def _run(db, patch=""):
    db.close()
    code = (
        "import sqlite3\n"
        "import laser_trim_analyzer.database.manager as _m, laser_trim_analyzer.database as _d\n"
        f"_w = sqlite3.connect(r'{db.database_path}')\n"
        "_w.execute(\"UPDATE analysis_results SET data_quality = 'suspect' WHERE serial = '77'\")\n"
        "_w.commit(); _w.close()\n"
        f"_db = _m.DatabaseManager(r'{db.database_path}'); _m._db_manager = _db; _d._db_manager = _db\n"
        "import laser_trim_analyzer.core.yield_stats as ys\n"
        "import laser_trim_analyzer.gui.qt.model_data as md\n"
        "import laser_trim_analyzer.gui.qt.overview_data as od\n"
        f"{patch}\n"
        f"raw = sqlite3.connect('file:{db.database_path}?mode=ro', uri=True)\n"
        "sweep.check_new_screens_on_database(_db, raw)\n")
    r, results = _run_code(code)
    assert r.returncode == 0 and results is not None, r.stdout[-3000:] + r.stderr[-3000:]
    return results


def _failed(results):
    return [n for v, n, _d in results if v == "FAIL"]


def test_the_checks_pass_on_screens_that_show_the_rules(tmp_path):
    results = _run(_scratch(tmp_path))
    assert not _failed(results), results
    warned = [n for v, n, _d in results if v == "WARN"]
    assert len(warned) == 1 and "no finding on this copy" in warned[0], results    # nothing else went unchecked
    said = " ".join(d for _v, _n, d in results)
    # 6607: 8 units (unit 2 cut twice), 5 pass in the end, 4 the first time; the suspect, the uncut and
    # the file that failed to read are rows only
    assert "figure says 8 units; distinct units of the list's rows marked yes 8; this file's SQL 8" in said, results
    assert "list 12, SQL 12" in said, results
    assert "1 failed rows (1 with a reason on file), 1 say it" in said, results
    assert "figure says 2 units; distinct units of the list's rows marked yes 2; this file's SQL 2" in said, results   # 8508
    # the plant: 12 units (8 + 8508's 2 + the 2 cups); 8 pass in the end (5 + 2 + 1), 7 the first time
    assert "rule final 66.7% (first pass 58.3%) of 12; the list's models add up to 12" in said, results
    # final test, 90 days: units 1-4, 6 and 7 -- five passed the first time, four in the end, and the
    # page says which way that went: two passed and then failed a re-test (one failed and then passed)
    assert "final test: line says 2; rule 2; first-pass minus final = 1 unit(s)" in said, results
    # the dollars (invented prices): 6607's two failed units are charged once each, never its three
    # failed tests in the 90 days; priced in one half, named as unpriced in the other
    assert ("half 1: 2 priced, the tile charges 2 failed units and names 0 more, the list 2 and 0; rows "
            "that differ []; half 2: 1 priced, the tile charges 0 failed units and names 2 more") in said, results
    # 5 plant checks x 2 windows, 5 checks x 3 models, the shape of every list
    assert len([n for v, n, _d in results if v == "PASS"]) == 27, results   # 26 + a failed file says why (12-17)


def test_the_check_fails_when_the_units_that_passed_and_then_failed_are_left_unsaid(tmp_path):
    results = _run(_scratch(tmp_path), patch="ys.fell_back_note = lambda u, later: ''\n")
    failed = [n for n in _failed(results) if "passed and then failed" in n]
    assert len(failed) == 3, results                        # the plant page twice, and 6607's own page
    assert any("final test: line says 0; rule 2" in d for _v, _n, d in results), results


def test_the_check_fails_when_the_line_names_more_units_than_the_rule_counts(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = ys.fell_back_note\n"
        "ys.fell_back_note = lambda u, later: _real(dict(u, passed_then_failed_units=u['passed_then_failed_units'] + 5), later)\n"))
    failed = [n for n in _failed(results) if "passed and then failed" in n]
    assert len(failed) == 5, results                        # every page checked: the plant twice, three models
    assert any("final test: line says 7; rule 2" in d for _v, _n, d in results), results


def test_the_check_fails_when_fewer_units_are_named_than_first_pass_exceeds_final_by(tmp_path):
    """The count on the line is not only compared with the function that made it: a first-pass
    figure above the final one needs at least that many units named."""
    results = _run(_scratch(tmp_path), patch=(
        "_real = ys.compute_ft_unit_yield\n"
        "def _none_fell_back(db, cutoff, model=None):\n"
        "    return dict(_real(db, cutoff, model=model), passed_then_failed_units=0)\n"
        "ys.compute_ft_unit_yield = _none_fell_back\n"))
    failed = [n for n in _failed(results) if "passed and then failed" in n]
    assert len(failed) == 3, results
    assert any("final test: line says 0; rule 0; first-pass minus final = 1 unit(s)" in d for _v, _n, d in results), results


def test_the_plant_check_fails_when_first_pass_is_shown_as_the_final_yield(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = od.OverviewData._trim\n"
        "def _first_pass(self):\n"
        "    _real(self)\n"
        "    self.tiles['trim']['big'] = '58.3'\n"
        "od.OverviewData._trim = _first_pass\n"))
    assert len([n for n in _failed(results) if "trim figure is final yield per unit" in n]) == 2, results


def test_the_plant_check_fails_when_the_model_list_leaves_a_model_out(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = ys.worst_models_by_yield\n"
        "ys.worst_models_by_yield = lambda db, cutoff, min_units=1, limit=10: _real(db, cutoff, min_units=5, limit=limit)\n"))
    failed = _failed(results)
    assert any("its model list adds up to its units" in n for n in failed), results
    assert any("the list's models add up to 8" in d for _v, _n, d in results), results      # 6607 alone


def test_the_plant_check_fails_when_a_failed_unit_is_missing_from_the_final_test_figure(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = ys.ft_units_by_model\n"
        "def _none_failed(db, cutoff, until=None):\n"
        "    return {m: dict(v, failed=0) for m, v in _real(db, cutoff, until).items()}\n"
        "ys.ft_units_by_model = _none_failed\n"))
    assert any("its failed units (whole record)" in n for n in _failed(results)), results


def test_the_units_check_fails_when_the_list_and_the_yield_key_a_unit_apart_from_the_rule(tmp_path):
    results = _run(_scratch(tmp_path), patch="ys.trim_unit_key = lambda stored, uid: (ys.model_of(stored), uid, None)\n")
    failed = [n for n in _failed(results) if "8508's trim figure" in n]
    assert failed, results
    assert any("figure says 8 units; distinct units of the list's rows marked yes 8; this file's SQL 2" in d
               for _v, _n, d in results), results


def test_the_units_check_fails_when_the_list_counts_a_suspect_file(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = md.ModelData._load_units\n"
        "def _counts_suspect(self):\n"
        "    _real(self)\n"
        "    s = self.sheets['units']\n"
        "    for r in s.rows:\n"
        "        if r[s.counts_col] == 'no: suspect reading':\n"
        "            r[s.counts_col] = 'yes'\n"
        "md.ModelData._load_units = _counts_suspect\n"))
    assert any("6607's trim figure" in n for n in _failed(results)), results
    assert any("rows marked yes 9; this file's SQL 8" in d for _v, _n, d in results), results


def test_the_months_check_fails_when_a_month_of_units_is_lost(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = ys.compute_unit_yield_monthly\n"
        "def _a_month_short(db, model):\n"
        "    out = _real(db, model)\n"
        "    out.pop(sorted(out)[0], None)\n"
        "    return out\n"
        "ys.compute_unit_yield_monthly = _a_month_short\n"))
    assert any("6607's month-by-month units add up" in n for n in _failed(results)), results


def test_a_part_of_a_page_that_fails_to_load_is_a_fail_never_a_pass(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "def _boom(self):\n"
        "    raise RuntimeError('invented failure')\n"
        "md.ModelData._load_final_tests = _boom\n"))
    failed = _failed(results)
    assert any("6607's page loaded every part" in n for n in failed), results
    assert any("invented failure" in d or "RuntimeError" in d for _v, _n, d in results), results


def test_a_row_of_the_wrong_width_is_caught(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = md.ModelData._load_units\n"
        "def _ragged(self):\n"
        "    _real(self)\n"
        "    self.sheets['units'].rows[0].append('extra')\n"
        "md.ModelData._load_units = _ragged\n"))
    assert any("one cell per column heading" in n for n in _failed(results)), results


# ---- the dollars lost at final test: each failed unit once (James, 2026-12-17) ----------------------

def _dollars_failed(results):
    return [n for n in _failed(results) if "dollars lost at final test" in n]


def test_the_dollars_check_fails_when_every_failed_test_is_charged(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = od.charge\n"
        "od.charge = lambda units, p, r: _real({m: dict(u, failed=u['failed'] + 1 if u['failed'] else 0)"
        " for m, u in units.items()}, p, r)\n"))
    assert len(_dollars_failed(results)) == 2, results           # the 90 days and the whole record


def test_the_dollars_check_fails_when_the_cost_ratio_is_ignored(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = od.charge\n"
        "od.charge = lambda units, p, r: _real(units, p, 1.0)\n"))
    assert len(_dollars_failed(results)) == 2, results


def test_the_dollars_check_fails_when_the_units_with_no_price_go_unsaid(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = od.charge\n"
        "def _quiet(units, p, r):\n"
        "    lost = _real(units, p, r)\n"
        "    lost['failed_units'] = lost['priced_failed_units']\n"
        "    return lost\n"
        "od.charge = _quiet\n"))
    assert len(_dollars_failed(results)) == 2, results
    assert any("half 2: 1 priced, the tile charges 0 failed units and names 0 more, the list 0 and 2" in d
               for _v, _n, d in results), results


def test_the_dollars_check_fails_when_a_model_with_no_price_reads_as_nothing_lost(tmp_path):
    results = _run(_scratch(tmp_path), patch=(
        "_real = od.charge\n"
        "def _zero(units, p, r):\n"
        "    lost = _real(units, p, r)\n"
        "    for v in lost['models'].values():\n"
        "        if v['dollars'] is None:\n"
        "            v['dollars'] = 0.0\n"
        "    return lost\n"
        "od.charge = _zero\n"))
    assert len(_dollars_failed(results)) == 2, results
    assert any("rows that differ ['6607']" in d for _v, _n, d in results), results


# ---- the plant summary workbook (export/overview_summary, 2026-12-17)

def _run_summary(db, patch=""):
    db.close()
    code = (
        "import laser_trim_analyzer.database.manager as _m, laser_trim_analyzer.database as _d\n"
        f"_db = _m.DatabaseManager(r'{db.database_path}'); _m._db_manager = _db; _d._db_manager = _db\n"
        "import laser_trim_analyzer.export.overview_summary as osum\n"
        "import laser_trim_analyzer.gui.qt.overview_data as od\n"
        f"{patch}\n"
        "sweep.check_summary_workbook_on_database(_db)\n")
    r, results = _run_code(code)
    assert r.returncode == 0 and results is not None, r.stdout[-3000:] + r.stderr[-3000:]
    return results


def test_the_summary_workbook_check_passes_on_the_overviews_own_figures(tmp_path):
    results = _run_summary(_scratch(tmp_path))
    assert not _failed(results) and not [n for v, n, _d in results if v == "WARN"], results
    assert sum(v == "PASS" for v, _n, _d in results) >= 4, results


def test_the_summary_workbook_check_fails_when_a_row_is_left_out(tmp_path):
    # the check compares against the Overview it built BEFORE writing: dropping a row in the
    # writer's copy must show up as a list that is not the screen's
    patch = ("_real = osum.export_overview_summary\n"
             "def _short(data, out, **k):\n"
             "    import copy\n"
             "    d = copy.copy(data); d.views = dict(data.views)\n"
             "    s = copy.copy(data.views['models']); s.rows = s.rows[:-1]; d.views['models'] = s\n"
             "    return _real(d, out, **k)\n"
             "osum.export_overview_summary = _short\n")
    assert any("Model by model" in n for n in _failed(_run_summary(_scratch(tmp_path), patch)))


def test_the_summary_workbook_check_fails_when_numbers_are_written_as_words(tmp_path):
    patch = ("osum._cell = lambda col, v: None if v is None else col.show(v)\n")
    assert any("numbers" in n for n in _failed(_run_summary(_scratch(tmp_path), patch)))


def test_the_summary_workbook_check_fails_when_a_station_cells_numbers_are_swapped(tmp_path):
    # Station by station writes each cell as lost, checked, rate: written the other way round, the
    # sheet is not the screen's
    patch = ("_real = osum._columns\n"
             "def _swapped(cols):\n"
             "    out = _real(cols)\n"
             "    titles = [o[0] for o in out]\n"
             "    for i, (t, kind, dec, get) in enumerate(out):\n"
             "        if t.endswith(' lost') and t + ' %' in titles:\n"
             "            out[i] = (t, kind, dec, lambda v: None if v is None else v.checked)\n"
             "    return out\n"
             "osum._columns = _swapped\n")
    failed = _failed(_run_summary(_scratch(tmp_path), patch))
    assert any("Station by station is the screen's list" in n for n in failed), failed
    assert not any("Model by model is the screen's list" in n for n in failed), failed


def test_the_summary_workbook_check_fails_when_a_figure_is_left_off_the_summary(tmp_path):
    patch = "osum.FIGURES = osum.FIGURES[:-1]\n"
    assert any("Summary" in n for n in _failed(_run_summary(_scratch(tmp_path), patch)))


# ---- a lot chart's limits (ml/spc._in_family, 2026-12-17)

def _lots_db(tmp_path, high_lot=False):
    """6607 with 40 weekly lots of three units near 4,900 Ω and, among the older lots, one lot at
    32,800 Ω -- the shape that stretched the real chart's limits; with `high_lot`, one honest lot at
    5,100 Ω too, which a second round of trimming would peel off. Invented values."""
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.database.models import StatusType, TrackResult as DBTR
    db = DatabaseManager(tmp_path / "lots.db")
    first = NOW - timedelta(days=7 * 40)
    for k in range(40):
        day = (first + timedelta(days=7 * k)).replace(hour=0)
        ohms = (32800.0 if k == 6 else 5100.0 if high_lot and k == 12
                else 4900.0 + 20.0 * ((k * 7) % 5 - 2))
        for unit in range(3):
            rid = _trim(db, "6607", 1000 + 3 * k + unit, "PASS", day=day)
            with db.session() as s:
                s.add(DBTR(analysis_id=rid, track_id="TRK1", status=StatusType.PASS,
                           trimmed_resistance=ohms + unit))
                s.commit()
    return db


def _run_lots(db, patch=""):
    db.close()
    code = (
        "import laser_trim_analyzer.database.manager as _m, laser_trim_analyzer.database as _d\n"
        f"_db = _m.DatabaseManager(r'{db.database_path}'); _m._db_manager = _db; _d._db_manager = _db\n"
        "import laser_trim_analyzer.ml.spc as spc\n"
        f"{patch}\n"
        "sweep.check_lot_limits_on_database(_db)\n")
    r, results = _run_code(code)
    assert r.returncode == 0 and results is not None, r.stdout[-3000:] + r.stderr[-3000:]
    return results


def test_the_lot_limit_check_passes_when_the_far_lot_is_left_out_and_said(tmp_path):
    results = _run_lots(_lots_db(tmp_path))
    assert not _failed(results) and not [n for v, n, _d in results if v == "WARN"], results
    assert any(v == "PASS" and "trimmed resistance" in n for v, n, _d in results), results


def test_the_lot_limit_check_fails_when_a_far_lot_sets_the_limits(tmp_path):
    patch = "spc._in_family = lambda centers: list(centers)\n"
    assert any("trimmed resistance" in n for n in _failed(_run_lots(_lots_db(tmp_path), patch)))


def test_the_lot_limit_check_fails_when_the_chart_hides_a_lot_it_left_out(tmp_path):
    patch = ("_real = spc.build_continuous_series\n"
             "def _quiet(*a, **k):\n"
             "    s = _real(*a, **k)\n"
             "    s.baseline_left_out = 0\n"
             "    return s\n"
             "spc.build_continuous_series = _quiet\n")
    assert any("trimmed resistance" in n for n in _failed(_run_lots(_lots_db(tmp_path), patch)))


def test_the_lot_limit_check_fails_when_the_tail_is_peeled_off(tmp_path):
    patch = ("_once = spc._in_family\n"
             "def _again(centers):\n"
             "    kept = list(centers)\n"
             "    while True:\n"
             "        nxt = _once(kept)\n"
             "        if len(nxt) == len(kept):\n"
             "            return kept\n"
             "        kept = nxt\n"
             "spc._in_family = _again\n")
    assert not _failed(_run_lots(_lots_db(tmp_path / "once", high_lot=True)))
    assert any("trimmed resistance" in n for n in _failed(_run_lots(_lots_db(tmp_path, high_lot=True), patch)))


def test_the_new_screens_check_fails_when_a_failed_file_does_not_say_why(tmp_path):
    patch = ("_real = md.ModelData._load_units\n"
             "def _bare(self):\n"
             "    _real(self)\n"
             "    sh = self.sheets['units']\n"
             "    for r in sh.rows:\n"
             "        if str(r[sh.counts_col]).startswith('no: failed to read'):\n"
             "            r[sh.counts_col] = 'no: failed to read'\n"
             "md.ModelData._load_units = _bare\n")
    assert any("says why" in n for n in _failed(_run(_scratch(tmp_path), patch)))


# ---- Overview ▸ Drift watch (2026-12-17)

def _run_drift(db, patch=""):
    db.close()
    code = (
        "import sqlite3\n"
        "import laser_trim_analyzer.database.manager as _m, laser_trim_analyzer.database as _d\n"
        f"_db = _m.DatabaseManager(r'{db.database_path}'); _m._db_manager = _db; _d._db_manager = _db\n"
        "import laser_trim_analyzer.gui.qt.overview_data as od\n"
        f"{patch}\n"
        f"raw = sqlite3.connect('file:{db.database_path}?mode=ro', uri=True)\n"
        "sweep.check_drift_watch_on_database(_db, raw)\n")
    r, results = _run_code(code)
    assert r.returncode == 0 and results is not None, r.stdout[-3000:] + r.stderr[-3000:]
    return results


def test_the_drift_watch_check_passes_on_the_watchs_own_answer(tmp_path):
    from test_overview_drift_watch import _db as _drift_db
    results = _run_drift(_drift_db(tmp_path))
    assert not _failed(results) and not [n for v, n, _d in results if v == "WARN"], results
    assert sum(v == "PASS" for v, _n, _d in results) == 2, results


def test_the_drift_watch_check_fails_when_a_flagged_model_is_left_off(tmp_path):
    from test_overview_drift_watch import _db as _drift_db
    patch = ("_real = od.OverviewData._drift\n"
             "def _short(self):\n"
             "    _real(self)\n"
             "    self.views['drift'].rows = self.views['drift'].rows[1:]\n"
             "od.OverviewData._drift = _short\n")
    assert any("every model the watch flags" in n for n in _failed(_run_drift(_drift_db(tmp_path), patch)))


def test_the_drift_watch_check_fails_when_a_watch_never_trained_reads_as_calm(tmp_path):
    from test_overview_drift_watch import _db as _drift_db
    patch = ("_real = od.OverviewData._drift\n"
             "def _calm(self):\n"
             "    _real(self)\n"
             "    self.drift_note = 'No model is flagged now'\n"
             "od.OverviewData._drift = _calm\n")
    results = _run_drift(_drift_db(tmp_path, train=False), patch)
    assert any("never trained says so" in n for n in _failed(results))


def test_the_summary_workbook_check_fails_when_the_drift_watch_line_is_left_off(tmp_path):
    patch = ("_real = osum.export_overview_summary\n"
             "def _no_drift_line(data, out, **k):\n"
             "    from openpyxl import load_workbook\n"
             "    path = _real(data, out, **k)\n"
             "    wb = load_workbook(path); ws = wb['Summary']\n"
             "    for row in ws.iter_rows():\n"
             "        if row[0].value == 'Drift watch':\n"
             "            ws.delete_rows(row[0].row)\n"
             "            break\n"
             "    wb.save(path)\n"
             "    return path\n"
             "osum.export_overview_summary = _no_drift_line\n")
    assert any("Summary sheet has the period" in n for n in _failed(_run_summary(_scratch(tmp_path), patch)))


# ---- Model ▸ Charts to PDF (2026-12-17)

def _run_charts(db, patch=""):
    db.close()
    code = (
        "import sqlite3\n"
        "import laser_trim_analyzer.database.manager as _m, laser_trim_analyzer.database as _d\n"
        f"_db = _m.DatabaseManager(r'{db.database_path}'); _m._db_manager = _db; _d._db_manager = _db\n"
        "import laser_trim_analyzer.gui.qt.unit_chart as uc\n"
        f"{patch}\n"
        f"raw = sqlite3.connect('file:{db.database_path}?mode=ro', uri=True)\n"
        "sweep.check_charts_pdf_on_database(_db, raw)\n")
    r, results = _run_code(code)
    assert r.returncode == 0 and results is not None, r.stdout[-3000:] + r.stderr[-3000:]
    return results


def _charts_db(tmp_path):
    from test_model_parts import _trim
    from test_unit_charts_pdf import _db as _charts
    db = _charts(tmp_path)                               # 6607: units 1-3 with a sweep, unit 4 without
    _trim(db, "6607", 5, "ERROR")                        # ...and a file that failed to read
    return db


def test_the_charts_pdf_check_passes_on_the_apps_own_writer(tmp_path):
    results = _run_charts(_charts_db(tmp_path))
    assert not _failed(results), results
    passed = {n.split(" -- ")[0]: d for v, n, d in results if v == "PASS"}
    assert set(passed) == {"charts to PDF: 6607's Units",
                           "charts to PDF: 6607's Units and its newest trim file whose track has no sweep",
                           "charts to PDF: 6607's Units and its newest file that failed to read"}
    assert all(d.startswith("5 rows asked, 3 with a sweep (SQL); 3 charts written, 2 named as left out; "
                            "4 pages in the file, 4 expected") for d in passed.values()), passed
    assert sorted(n for v, n, _d in results if v == "WARN") == [
        "charts to PDF: 6607's Final test list has no rows -- checked on nothing",
        "charts to PDF: no final test with no track on this copy -- that kind of row is checked on nothing"]


def test_the_charts_pdf_check_fails_when_a_row_is_left_out_silently(tmp_path):
    patch = ("_real = uc.save_charts_pdf\n"
             "def _quiet(db, recs, path, progress=None):\n"
             "    written, left_out = _real(db, recs, path, progress)\n"
             "    return written, left_out[1:]\n"
             "uc.save_charts_pdf = _quiet\n")
    assert any("every other row named" in n for n in _failed(_run_charts(_charts_db(tmp_path), patch)))


def test_the_charts_pdf_check_fails_when_a_row_with_a_sweep_gets_no_chart(tmp_path):
    patch = ("_real = uc.unit_figure\n"
             "def _blank(db, rec, track_id=None):\n"
             "    if rec.get('serial') == '2':\n"
             "        return None, None, 'nothing to draw'\n"
             "    return _real(db, rec, track_id)\n"
             "uc.unit_figure = _blank\n")
    assert any("every other row named" in n for n in _failed(_run_charts(_charts_db(tmp_path), patch)))


# ---- Overview ▸ Month by month's chart (2026-12-17)

def _month_db(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from test_overview_line import _seed
    db = DatabaseManager(tmp_path / "months.db")
    _seed(db)                                            # April on laser 2, May on laser 1, final test in May
    return db


def _run_months(db, patch=""):
    db.close()
    code = (
        "import laser_trim_analyzer.database.manager as _m, laser_trim_analyzer.database as _d\n"
        f"_db = _m.DatabaseManager(r'{db.database_path}'); _m._db_manager = _db; _d._db_manager = _db\n"
        "import laser_trim_analyzer.gui.qt.overview_data as od\n"
        f"{patch}\n"
        "sweep.check_month_chart_on_database(_db)\n")
    r, results = _run_code(code)
    assert r.returncode == 0 and results is not None, r.stdout[-3000:] + r.stderr[-3000:]
    return results


def test_the_month_chart_check_passes_on_the_apps_own_chart(tmp_path):
    results = _run_months(_month_db(tmp_path))
    assert not _failed(results), results
    passed = [d for v, _n, d in results if v == "PASS"]
    assert len(passed) == 2 and all("panels drawn: ['Laser trim, all lasers', 'Laser 1 (LTS)', 'Laser 2 (DLTS)', "
                                    "'Final test']" in d for d in passed), results
    assert not [n for v, n, _d in results if v == "WARN"], results    # the list reaches back a year either way


def test_the_month_chart_check_fails_when_a_lasers_panel_is_dropped(tmp_path):
    patch = ("_real = od.month_trends\n"
             "od.month_trends = lambda sheet: [p for p in _real(sheet) if p['title'] != 'Laser 1 (LTS)']\n")
    assert any("a panel for every station" in n for n in _failed(_run_months(_month_db(tmp_path), patch)))


def test_the_month_chart_check_fails_when_the_months_run_newest_first(tmp_path):
    patch = ("_real = od.month_trends\n"
             "od.month_trends = lambda sheet: [dict(p, points=p['points'][::-1]) for p in _real(sheet)]\n")
    assert any("a panel for every station" in n for n in _failed(_run_months(_month_db(tmp_path), patch)))
