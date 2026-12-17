"""Task 3b: reading a stored record back never invents a verdict or a number.

`database/manager.py::_map_db_to_track` turns stored rows back into `TrackData`
for `db.get_analysis()` / `db.get_historical_data()`. Before this fix it turned a
NULL `linearity_pass` into False, recomputed a NULL `sigma_pass` from the
analyzer's 999.999 saturation marker (999.999 <= threshold -> False), and turned
a NULL `final_linearity_error_shifted` into 0.0 -- so a track that FAILED
PROCESSING (core.model_stats.failed_processing) came back looking like a graded
FAIL. CLAUDE.md, "What must never be stored": a blank measurement is ungraded,
never 0.0; a record that failed processing is not a measurement; a failure must
never look like a result.

This file pins the read-back itself, plus the Excel export that reads
linearity_pass/sigma_pass/linearity_error/sigma_gradient off a TrackData
(export/excel.py: _create_tracks_sheet, via export_single_result). The V5 Analyze
and Export pages it also covered went with the V5 screens on 2026-12-17.

gui/v6/widgets/unit_chart_modal.py queries DBTrackResult directly (never through
_map_db_to_track) and is unaffected -- not covered here. export/excel.py's _create_summary_sheet and
_create_all_results_sheet were already None-safe before this fix and are only
smoke-checked in passing.
"""
from datetime import datetime
from pathlib import Path

import pytest

from laser_trim_analyzer.core.analyzer import Analyzer
from laser_trim_analyzer.core.models import (
    AnalysisResult,
    AnalysisStatus,
    FileMetadata,
    RiskCategory,
    SystemType,
    TrackData,
)

MODEL = "TESTMODEL-3B"


def _error_track() -> TrackData:
    """The real shape `_create_failed_track` writes (< 10 points -> ERROR):
    status ERROR, sigma_gradient/linearity_error 999.999 (the analyzer's
    saturation marker, not a reading), sigma_pass/linearity_pass NULL."""
    t = Analyzer().analyze_track({
        "track_id": "default",
        "positions": [float(i) for i in range(5)],
        "errors": [0.001] * 5,
        "upper_limits": [0.01] * 5,
        "lower_limits": [-0.01] * 5,
        "travel_length": 1.0,
        "linearity_spec": 0.01,
    })
    assert t.status == AnalysisStatus.ERROR
    assert t.linearity_pass is None and t.sigma_pass is None  # sanity: Task 1's shape
    return t


def _legacy_error_track() -> TrackData:
    """The shape on the REAL work database's 94 pre-Task-1 ERROR rows: written
    before b4f640f changed what _create_failed_track stores, they hold
    linearity_pass=0 and sigma_pass=0 -- not NULL. Task 1 only changed what gets
    written GOING FORWARD; it did not backfill the rows already on disk. A track
    that failed processing is not a measurement and needs no backfill either --
    _map_db_to_track must return None/None for these regardless of what is
    stored, the same as for a post-Task-1 row."""
    return TrackData(
        track_id="default",
        status=AnalysisStatus.ERROR,
        travel_length=0.001,
        linearity_spec=0.01,
        sigma_gradient=999.999,
        sigma_threshold=0.001,
        sigma_pass=False,
        optimal_offset=0.0,
        linearity_error=999.999,
        linearity_pass=False,
        linearity_fail_points=0,
        failure_probability=1.0,
        risk_category=RiskCategory.UNKNOWN,
        is_anomaly=True,
        anomaly_reason="Insufficient data points",
    )


def _graded_track(status, sigma_gradient, sigma_threshold, sigma_pass,
                   linearity_error, linearity_pass, fail_points=0) -> TrackData:
    """A normally-graded track with real measurement arrays behind its verdict."""
    n = 12
    return TrackData(
        track_id="default",
        status=status,
        travel_length=1.0,
        linearity_spec=0.01,
        sigma_gradient=sigma_gradient,
        sigma_threshold=sigma_threshold,
        sigma_pass=sigma_pass,
        optimal_offset=0.0,
        linearity_error=linearity_error,
        linearity_pass=linearity_pass,
        linearity_fail_points=fail_points,
        position_data=[float(i) for i in range(n)],
        error_data=[0.001] * n,
        upper_limits=[0.01] * n,
        lower_limits=[-0.01] * n,
        risk_category=RiskCategory.LOW,
    )


def _wrap(track: TrackData, status: AnalysisStatus, serial: str) -> AnalysisResult:
    return AnalysisResult(
        metadata=FileMetadata(
            filename=f"{serial}.xls",
            file_path=Path(f"/fake/{serial}.xls"),
            file_date=datetime.now(),
            model=MODEL,
            serial=serial,
            system=SystemType.B,
        ),
        overall_status=status,
        processing_time=0.1,
        tracks=[track],
    )


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A throwaway DatabaseManager with BOTH _db_manager globals injected --
    get_database() (used by several call sites) ignores whatever manager a
    test builds and constructs its own at the config default otherwise."""
    from laser_trim_analyzer.database import manager as mgr
    import laser_trim_analyzer.database as dbpkg
    d = mgr.DatabaseManager(tmp_path / "read_back.db")
    monkeypatch.setattr(mgr, "_db_manager", d, raising=False)
    monkeypatch.setattr(dbpkg, "_db_manager", d, raising=False)
    return d


# ---------------------------------------------------------------------------
# _map_db_to_track itself, via get_analysis() and get_historical_data()
# ---------------------------------------------------------------------------

def test_get_analysis_error_track_has_no_invented_verdict_or_number(db):
    error_id = db.save_analysis(_wrap(_error_track(), AnalysisStatus.ERROR, "ERR-1"))

    err = db.get_analysis(error_id).tracks[0]
    assert err.linearity_pass is None
    assert err.sigma_pass is None
    assert err.linearity_error is None
    assert err.sigma_gradient is None
    assert err.sigma_threshold is None


def test_get_analysis_graded_tracks_are_unchanged(db):
    fail_id = db.save_analysis(_wrap(
        _graded_track(AnalysisStatus.FAIL, 0.05, 0.03, False, 0.02, False, fail_points=3),
        AnalysisStatus.FAIL, "FAIL-1"))
    pass_id = db.save_analysis(_wrap(
        _graded_track(AnalysisStatus.PASS, 0.01, 0.03, True, 0.005, True),
        AnalysisStatus.PASS, "PASS-1"))

    fail = db.get_analysis(fail_id).tracks[0]
    assert fail.linearity_pass is False
    assert fail.sigma_pass is False
    assert fail.linearity_error == pytest.approx(0.02)
    assert fail.sigma_gradient == pytest.approx(0.05)
    assert fail.sigma_threshold == pytest.approx(0.03)

    passed = db.get_analysis(pass_id).tracks[0]
    assert passed.linearity_pass is True
    assert passed.sigma_pass is True
    assert passed.linearity_error == pytest.approx(0.005)
    assert passed.sigma_gradient == pytest.approx(0.01)
    assert passed.sigma_threshold == pytest.approx(0.03)


def test_get_historical_data_error_track_has_no_invented_verdict_or_number(db):
    db.save_analysis(_wrap(_error_track(), AnalysisStatus.ERROR, "ERR-2"))
    db.save_analysis(_wrap(
        _graded_track(AnalysisStatus.FAIL, 0.05, 0.03, False, 0.02, False, fail_points=3),
        AnalysisStatus.FAIL, "FAIL-2"))
    db.save_analysis(_wrap(
        _graded_track(AnalysisStatus.PASS, 0.01, 0.03, True, 0.005, True),
        AnalysisStatus.PASS, "PASS-2"))

    by_serial = {r.metadata.serial: r for r in
                 db.get_historical_data(model=MODEL, days_back=3650, limit=10)}
    assert set(by_serial) == {"ERR-2", "FAIL-2", "PASS-2"}

    err = by_serial["ERR-2"].tracks[0]
    assert err.linearity_pass is None
    assert err.sigma_pass is None
    assert err.linearity_error is None
    assert err.sigma_gradient is None
    assert err.sigma_threshold is None

    fail = by_serial["FAIL-2"].tracks[0]
    assert fail.linearity_pass is False and fail.sigma_pass is False
    assert fail.sigma_gradient == pytest.approx(0.05)

    passed = by_serial["PASS-2"].tracks[0]
    assert passed.linearity_pass is True and passed.sigma_pass is True
    assert passed.sigma_gradient == pytest.approx(0.01)


def test_get_analysis_legacy_error_track_verdict_is_never_trusted_as_stored(db):
    """Review fix, round 1 (2026-09-24): the 94 real pre-Task-1 ERROR rows on the
    work database stored linearity_pass=0/sigma_pass=0, not NULL. "Left exactly
    as stored" (the first version of this fix) read those back as an invented
    FAIL. Controller ruling: a failed-processing track's verdict is None
    WHATEVER is stored -- no backfill needed, because "a record that failed
    processing is not a measurement" in the first place."""
    error_id = db.save_analysis(_wrap(_legacy_error_track(), AnalysisStatus.ERROR, "ERR-LEGACY-1"))

    err = db.get_analysis(error_id).tracks[0]
    assert err.linearity_pass is None
    assert err.sigma_pass is None
    assert err.linearity_error is None
    assert err.sigma_gradient is None
    assert err.sigma_threshold is None


def test_get_historical_data_legacy_error_track_verdict_is_never_trusted_as_stored(db):
    db.save_analysis(_wrap(_legacy_error_track(), AnalysisStatus.ERROR, "ERR-LEGACY-2"))

    err = db.get_historical_data(model=MODEL, days_back=3650, limit=10)[0].tracks[0]
    assert err.linearity_pass is None
    assert err.sigma_pass is None
    assert err.linearity_error is None
    assert err.sigma_gradient is None
    assert err.sigma_threshold is None


# ---------------------------------------------------------------------------
# export/excel.py (Excel export)
# ---------------------------------------------------------------------------

def test_excel_export_single_result_error_track_is_not_graded(db, tmp_path):
    from laser_trim_analyzer.export.excel import export_single_result
    import openpyxl

    error_id = db.save_analysis(_wrap(_error_track(), AnalysisStatus.ERROR, "ERR-4"))
    analysis = db.get_analysis(error_id)

    out = tmp_path / "error_track.xlsx"
    export_single_result(analysis, out)  # must not raise

    ws = openpyxl.load_workbook(out)["Track Details"]
    values = [c.value for row in ws.iter_rows() for c in row if c.value is not None]

    assert not any(v == 999.999 for v in values if isinstance(v, (int, float)))
    assert not any(isinstance(v, str) and v.strip().upper() == "NO" for v in values)
    assert any(isinstance(v, str) and "not graded" in v.lower() for v in values)


def test_excel_export_single_result_legacy_error_track_is_not_graded(db, tmp_path):
    """Same as above, but the pre-Task-1 stored shape (linearity_pass=0,
    sigma_pass=0) -- must render the same "not graded" note, never "NO"."""
    from laser_trim_analyzer.export.excel import export_single_result
    import openpyxl

    error_id = db.save_analysis(_wrap(_legacy_error_track(), AnalysisStatus.ERROR, "ERR-LEGACY-6"))
    analysis = db.get_analysis(error_id)

    out = tmp_path / "legacy_error_track.xlsx"
    export_single_result(analysis, out)  # must not raise

    ws = openpyxl.load_workbook(out)["Track Details"]
    values = [c.value for row in ws.iter_rows() for c in row if c.value is not None]

    assert not any(v == 999.999 for v in values if isinstance(v, (int, float)))
    assert not any(isinstance(v, str) and v.strip().upper() == "NO" for v in values)
    assert any(isinstance(v, str) and "not graded" in v.lower() for v in values)


def test_excel_export_batch_results_error_track_renders_as_dash_not_fail(db, tmp_path):
    """The brief's ~1773 reference (analyze.py::_export_model_results) fetches a
    model's history via get_historical_data() and hands it straight to
    export_batch_results() -> _create_batch_summary_sheet / _create_all_results_sheet.
    Both were already None-safe (render "—") before this fix; pin that with a real
    mixed batch rather than relying on reading the code."""
    from laser_trim_analyzer.export.excel import export_batch_results
    import openpyxl

    db.save_analysis(_wrap(_error_track(), AnalysisStatus.ERROR, "ERR-5"))
    db.save_analysis(_wrap(
        _graded_track(AnalysisStatus.FAIL, 0.05, 0.03, False, 0.02, False, fail_points=3),
        AnalysisStatus.FAIL, "FAIL-5"))
    results = db.get_historical_data(model=MODEL, days_back=3650, limit=10)
    assert len(results) == 2

    out = tmp_path / "batch.xlsx"
    export_batch_results(results, out)  # must not raise

    ws = openpyxl.load_workbook(out)["All Results"]
    rows = [[c.value for c in row] for row in ws.iter_rows(min_row=2)]
    by_serial = {r[1]: r for r in rows}  # column B = Serial

    err_row = by_serial["ERR-5"]
    assert not any(v == 999.999 for v in err_row if isinstance(v, (int, float)))
    assert "PASS" not in err_row and "FAIL" not in err_row
    assert err_row.count("—") >= 2  # Sigma Pass and Linearity Pass columns

    fail_row = by_serial["FAIL-5"]
    assert "FAIL" in fail_row
    assert any(isinstance(v, (int, float)) and abs(v - 0.05) < 1e-9 for v in fail_row)


def test_excel_export_single_result_graded_fail_track_still_shows_numbers(db, tmp_path):
    from laser_trim_analyzer.export.excel import export_single_result
    import openpyxl

    fail_id = db.save_analysis(_wrap(
        _graded_track(AnalysisStatus.FAIL, 0.05, 0.03, False, 0.02, False, fail_points=3),
        AnalysisStatus.FAIL, "FAIL-4"))
    analysis = db.get_analysis(fail_id)

    out = tmp_path / "fail_track.xlsx"
    export_single_result(analysis, out)

    ws = openpyxl.load_workbook(out)["Track Details"]
    values = [c.value for row in ws.iter_rows() for c in row if c.value is not None]
    assert any(isinstance(v, str) and "0.050000" in v for v in values)
    assert any(isinstance(v, str) and v.strip().upper() == "NO" for v in values)  # Sigma/Linearity Pass: NO
