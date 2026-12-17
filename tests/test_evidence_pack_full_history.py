"""Evidence pack v2 (2026-07-06): full unit history + monthly summary.

James' workflow: analyze units on screen, export the MODEL to Excel to read
its full history and judge process direction, unit charts for the team. The
old pack exported a 365-day window with 7 columns and labeled the alert-scaled
magnitude 'Delta_sigma' (contradicting the UI's honest σ-shift).
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _seed_units(db, model, n=8, start=datetime(2024, 1, 15)):
    from laser_trim_analyzer.database.models import (
        AnalysisResult as DBAR, TrackResult as DBTR, SystemType, StatusType)
    with db.session() as s:
        for i in range(n):
            when = start + timedelta(days=40 * i)  # spans multiple months/years
            ar = DBAR(filename=f"{model}-{i}.xls", file_path=f"/f/{model}/{i}",
                      file_hash=f"{model}h{i}".ljust(64, "0"), model=model,
                      serial=f"sn{i}", system=SystemType.A, file_date=when,
                      timestamp=when,
                      overall_status=StatusType.PASS if i % 4 else StatusType.FAIL,
                      has_multi_tracks=False, processing_time=0.1)
            s.add(ar); s.flush()
            s.add(DBTR(analysis_id=ar.id, track_id="T1", status=StatusType.PASS,
                       sigma_gradient=0.01 + i * 0.001,
                       untrimmed_sigma_gradient=0.02 + i * 0.001,
                       untrimmed_resistance=1000 + i,
                       resistance_change_percent=1.5,
                       measured_electrical_angle=340.0,
                       trim_pass_count=1 + (i % 2),
                       sigma_pass=True, linearity_pass=bool(i % 4)))
        s.commit()


def test_export_full_history_and_monthly(tmp_path):
    import pandas as pd
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.export.evidence import export_evidence_pack

    db = DatabaseManager(tmp_path / "e.db")
    _seed_units(db, "EXP-1", n=8)

    out = export_evidence_pack(db, "EXP-1", tmp_path / "pack.xlsx")
    sheets = pd.read_excel(out, sheet_name=None)

    # Stable workbook shape: all seven sheets ALWAYS exist (empty = headers
    # only) so "no records" can't be mistaken for a broken export. Exact set,
    # never a subset: a subset check would let a dropped sheet pass silently.
    # "Stats table" joined in 2026-08-30 — the INVESTIGATE screen's own table,
    # so what James shows an engineer equals what the page said. "Inspections, MRB and returns"
    # joined in 2026-12-17 (K7) -- the model's rows from the quality logs.
    assert set(sheets) == {"Drift evidence", "Lots (SPC)", "Unit history",
                           "Monthly summary", "Final test units", "Smoothness",
                           "Stats table", "Inspections, MRB and returns"}

    # Lots (SPC) is the paper trail behind a FOCUS-list verdict: one row per
    # production lot, the limit for a lot THAT SIZE, and whether it broke it.
    lots = sheets["Lots (SPC)"]
    for col in ("Lot start", "Lot end", "Units", "Fail rate",
                "Expected max (UCL)", "Out of control", "Open lot", "Note"):
        assert col in lots.columns, f"missing column {col}"
    assert int(lots["Units"].sum()) == 8      # every seeded unit lands in a lot

    units = sheets["Unit history"]
    # FULL record: oldest row is from 2024 — the old 365-day window would drop it.
    assert len(units) == 8
    for col in ("Serial", "Date", "Status", "System", "Track", "Sigma gradient",
                "Trimmed resistance", "Sigma threshold", "Linearity spec",
                "Fail points", "Optimal offset", "Trim improvement %", "Filename",
                "Untrimmed sigma", "Untrimmed resistance", "Resistance change %",
                "Trim passes", "Sigma pass", "Linearity pass",
                "FT result", "FT date", "FT match %"):
        assert col in units.columns, f"missing column {col}"

    monthly = sheets["Monthly summary"]
    assert len(monthly) >= 6  # 8 units spaced 40 days apart span many months
    # Linearity (the customer's requirement) AND the internal clean pass, both labelled, and
    # both said to be shares of FILES -- the unit yields lead the sheet under their own names
    # (tests/test_evidence_pack_units.py).
    assert "Files that passed linearity %" in monthly.columns
    assert "Files with a clean pass %" in monthly.columns
    assert "Mean sigma gradient" in monthly.columns
    # File counts across months must total the seeded files.
    assert int(monthly["Trim files"].sum()) == 8


def test_summary_text_uses_honest_sigma_shift(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.export.evidence import build_summary_text, compute_recent_means
    from laser_trim_analyzer.ml.drift_training import train_drift_detector
    from laser_trim_analyzer.ml.manager import get_model_drift_status
    from test_drift_live_advance import _seed

    db = DatabaseManager(tmp_path / "t.db")
    _seed(db, "TXT", [0.010 + (i % 3) * 0.0002 for i in range(60)])
    train_drift_detector(db, sensitivity_preset="standard")

    status = get_model_drift_status(db, "TXT")
    text = build_summary_text("TXT", status, recent_means=compute_recent_means(db, "TXT"))
    assert "shift" in text  # honest σ-shift wording, not the alert-scaled 'Δ'
    assert "Drift summary — model TXT" in text


def _seed_sentinel_month(db, model):
    """Three real units and one that FAILED PROCESSING, all in 2024-07. The failed one carries the
    analyser's 999.999 saturation marker in its numeric columns, as all 94 ERROR rows in the work
    database do. It is not a measurement and must not be averaged."""
    from laser_trim_analyzer.database.models import (
        AnalysisResult as DBAR, TrackResult as DBTR, SystemType, StatusType)
    with db.session() as s:
        for i, (status, sigma, lin) in enumerate([(StatusType.PASS, 0.0010, 0.004), (StatusType.PASS, 0.0012, 0.005),
                                                  (StatusType.WARNING, 0.0014, 0.006), (StatusType.ERROR, 999.999, 999.999)]):
            when = datetime(2024, 7, 3 + i)
            ar = DBAR(filename=f"{model}-{i}.xls", file_path=f"/f/{model}/{i}", file_hash=f"{model}s{i}".ljust(64, "0"),
                      model=model, serial=f"sn{i}", system=SystemType.B, file_date=when, timestamp=when,
                      overall_status=status, has_multi_tracks=False, processing_time=0.1)
            s.add(ar); s.flush()
            s.add(DBTR(analysis_id=ar.id, track_id="T1", status=status, sigma_gradient=sigma,
                       final_linearity_error_shifted=lin, sigma_pass=True, linearity_pass=True))
        s.commit()


def test_a_record_that_failed_processing_is_not_averaged_into_the_monthly_means(tmp_path):
    import pandas as pd
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.export.evidence import export_evidence_pack
    db = DatabaseManager(tmp_path / "sentinel.db")
    _seed_sentinel_month(db, "SENT-1")
    out = export_evidence_pack(db, "SENT-1", tmp_path / "sentinel.xlsx")
    monthly = pd.read_excel(out, sheet_name="Monthly summary")
    row = monthly[monthly.iloc[:, 0].astype(str) == "2024-07"].iloc[0]
    assert abs(row["Mean sigma gradient"] - 0.0012) < 1e-9           # (0.0010+0.0012+0.0014)/3, NOT ~250
    assert abs(row["Mean linearity error"] - 0.005) < 1e-9


def test_the_drift_detector_is_never_fed_the_failed_processing_marker(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.ml.drift_training import _load_samples_with_dates
    db = DatabaseManager(tmp_path / "sentinel2.db")
    _seed_sentinel_month(db, "SENT-2")
    for metric, want in (("sigma_gradient", [0.0010, 0.0012, 0.0014]), ("linearity_error", [0.004, 0.005, 0.006])):
        got = [v for _d, v, _rid in _load_samples_with_dates(db, "SENT-2", metric)]
        assert got == want, (metric, got)
