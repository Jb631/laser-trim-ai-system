"""The model export counts UNITS and says so (2026-12-16).

The Monthly summary's "Units" column was the number of trim FILES, and its "Linearity yield %" a
share of files: a unit trimmed three times counted three times. The unit numbers were on the sheet
too, twelve columns to the right, under other names. James reads this sheet for his yield reports.

Now: the unit columns lead (laser trim, then final test), and every file count says "files".
A model with lettered parts is exported whole -- every track or cup, each row saying which.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import pytest

from test_ft_unit_yield import _ft
from test_model_parts import _trim

DAY = datetime(2026, 5, 5)


def _export(tmp_path, db, model):
    from laser_trim_analyzer.export.evidence import export_evidence_pack
    out = export_evidence_pack(db, model, tmp_path / f"{model}.xlsx")
    return pd.read_excel(out, sheet_name=None)


def _db(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    return DatabaseManager(tmp_path / "pack.db")


def test_the_monthly_summary_counts_units_and_calls_files_files(tmp_path):
    db = _db(tmp_path)
    _trim(db, "6607", 1, "FAIL", at="8-00 AM")
    _trim(db, "6607", 1, "FAIL", at="9-00 AM")
    _trim(db, "6607", 1, "PASS", at="10-00 AM")           # one unit, trimmed three times
    _trim(db, "6607", 2, "PASS")
    _ft(db, "6607", 1, "FAIL", when=DAY + timedelta(days=1, hours=9))
    _ft(db, "6607", 1, "PASS", when=DAY + timedelta(days=2, hours=9))       # its re-test
    monthly = _export(tmp_path, db, "6607")["Monthly summary"]
    row = monthly[monthly["Month"].astype(str) == "2026-05"].iloc[0]
    assert row["Units trimmed"] == 2
    assert row["Trim first-pass yield %"] == pytest.approx(50.0)
    assert row["Trim final yield %"] == pytest.approx(100.0)
    assert row["Units reworked at trim"] == 1
    assert row["Units final-tested"] == 1
    assert row["Final test first-pass yield %"] == pytest.approx(0.0)
    assert row["Final test final yield %"] == pytest.approx(100.0)
    assert row["Units re-tested"] == 1
    assert row["Trim files"] == 4
    assert row["Files that passed linearity %"] == pytest.approx(50.0)
    # the unit columns come first, and nothing on the sheet calls a file a unit
    cols = list(monthly.columns)
    assert cols[:3] == ["Month", "Units trimmed", "Trim first-pass yield %"]
    assert cols.index("Final test final yield %") < cols.index("Trim files")
    assert "Units" not in cols and "Linearity yield %" not in cols


def test_a_model_with_lettered_parts_is_exported_whole(tmp_path):
    db = _db(tmp_path)
    for letter in "ABCD":
        _trim(db, f"8508-{letter}", 12, "PASS", at=f"{8 + 'ABCD'.index(letter)}-00 AM")
    _ft(db, "8508", "12A", "PASS", when=DAY + timedelta(days=2, hours=9))
    sheets = _export(tmp_path, db, "8508")
    history = sheets["Unit history"]
    assert sorted(history["Stored name"]) == ["8508-A", "8508-B", "8508-C", "8508-D"]
    assert len(sheets["Final test units"]) == 1
    row = sheets["Monthly summary"].iloc[0]
    assert row["Units trimmed"] == 1 and row["Trim files"] == 4       # four tracks, one unit


def test_one_track_of_8508_exports_the_whole_model(tmp_path):
    """Asking for a track by its stored name answers for its model, as the yield does."""
    db = _db(tmp_path)
    for letter in "AB":
        _trim(db, f"8508-{letter}", 12, "PASS")
    history = _export(tmp_path, db, "8508-A")["Unit history"]
    assert sorted(history["Stored name"]) == ["8508-A", "8508-B"]


def test_a_cup_is_exported_on_its_own_when_asked_for_by_name(tmp_path):
    db = _db(tmp_path)
    _trim(db, "7953-A", 3, "PASS")
    _trim(db, "7953-B", 4, "FAIL")
    history = _export(tmp_path, db, "7953-A")["Unit history"]
    assert len(history) == 1 and str(history["Filename"].iloc[0]).startswith("7953-A")
    assert "Stored name" not in history.columns     # one name: nothing to tell apart


def test_the_export_carries_the_models_inspections_mrb_and_returns(tmp_path):
    """K7 (2026-12-17): the same list as the Model page's "Inspections & returns" tab -- one body,
    core/quality_logs.model_table -- so the workbook James reads has it too."""
    from laser_trim_analyzer.core import quality_logs as QL
    from laser_trim_analyzer.gui.qt.model_data import LOGS_TITLE, ModelData
    from test_quality_logs import inspection_file
    db = _db(tmp_path)
    _trim(db, "6607", 1, "PASS", day=DAY)
    QL.read_into(db, "inspection", inspection_file(tmp_path, rows=[
        [21, datetime(2026, 5, 2), "Element Plate", "6607", "6607", None, 50, 5, "None", None, None, None],
        [22, datetime(2026, 5, 3), "Element Plate", "4444", "4444", None, 9, 1, "None", None, None, None]]))
    sheets = _export(tmp_path, db, "6607")
    df = sheets[LOGS_TITLE]
    page = ModelData(db, "6607", now=DAY + timedelta(days=1)).sheets["logs"]
    assert list(df.columns) == [c.title for c in page.cols]
    assert df["Number"].astype(str).tolist() == ["21"] and df["Units lost"].tolist() == [5]
    empty = _export(tmp_path, _db(tmp_path / "e"), "6607")[LOGS_TITLE]       # none on file: the headings stay
    assert list(empty.columns) == [c.title for c in page.cols] and empty.empty


EVIL = '=HYPERLINK("http://invented.test","x")'


def _formula_serials(tmp_path):
    """Invented model INV whose serials look like formulas."""
    from laser_trim_analyzer.database.models import (
        AnalysisResult as DBAR, StatusType, SystemType, TrackResult as DBTR)
    db = _db(tmp_path)
    with db.session() as s:
        for i, serial in enumerate((EVIL, "+cmd", "@SUM(A1)")):
            ar = DBAR(model="INV", serial=serial, system=SystemType.A, filename=f"INV_{i}.xls",
                      file_date=DAY + timedelta(hours=i), overall_status=StatusType.PASS)
            s.add(ar)
            s.flush()
            s.add(DBTR(analysis_id=ar.id, track_id="T1", status=StatusType.PASS,
                       untrimmed_resistance=1000.0 + i))
        s.commit()
    return db


def _formulas(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        sheets = [n for n in z.namelist() if n.startswith("xl/worksheets/")]
        assert sheets
        return [n for n in sheets if b"<f>" in z.read(n) or b"<f " in z.read(n)]


def test_text_that_looks_like_a_formula_stays_text(tmp_path):
    """A serial, a model name, a log's words come from files. One that starts with "=" must read as
    its text in Excel, never run as a formula (openpyxl, under pandas, stores such text as a
    formula unless told otherwise). Invented model and serials."""
    from laser_trim_analyzer.export.evidence import export_evidence_pack
    db = _formula_serials(tmp_path)
    out = export_evidence_pack(db, "INV", tmp_path / "INV.xlsx")
    assert not _formulas(out)
    serials = pd.read_excel(out, sheet_name="Unit history")["Serial"].tolist()
    assert EVIL in serials and "+cmd" in serials and "@SUM(A1)" in serials


def test_an_export_that_breaks_partway_leaves_no_formula_behind(tmp_path, monkeypatch):
    """pandas saves what it has when its writer closes, an error or not: a model export that
    breaks after the serials are written must not leave a file that runs one (security review of
    fb18aec). Invented: the logs' list raises."""
    import laser_trim_analyzer.core.quality_logs as ql
    from laser_trim_analyzer.export.evidence import export_evidence_pack
    db = _formula_serials(tmp_path)

    def broken(_db, _model):
        raise RuntimeError("invented: the logs could not be read")
    monkeypatch.setattr(ql, "model_table", broken)
    out = tmp_path / "INV.xlsx"
    with pytest.raises(RuntimeError, match="invented"):
        export_evidence_pack(db, "INV", out)
    assert not out.exists() or not _formulas(out)
