"""Verification tests for bug fixes from the 2026-05-08 work-day report.

Each test maps to one issue from "Work Files/5-8-2026/app errors.txt":
  #1 export crash from defer() misuse  → light_load query path
  (#2 and #4 were fixes to the V5 Compare and Analyze pages, removed with the
   V5 screens on 2026-12-17.)
  #5 chart axis stretches to include excluded outlier
                                         → chart constrains ylim to the
                                           non-excluded data range
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# ---------------------------------------------------------------------------
# #1: defer() chaining no longer crashes the light_load export path.
# ---------------------------------------------------------------------------
def test_light_load_query_does_not_crash():
    """Build the same loader option chain the fixed code uses and confirm
    SQLAlchemy accepts it. Reproduces the exact API call that crashed in
    production with `_AbstractLoad.defer() takes from 2 to 3 positional
    arguments but 9 were given`.
    """
    from sqlalchemy.orm import joinedload
    from laser_trim_analyzer.database.models import (
        AnalysisResult as DBAnalysisResult,
        TrackResult as DBTrackResult,
    )

    tracks_loader = joinedload(DBAnalysisResult.tracks)
    # The pre-fix code passed all 8 columns positionally to a single
    # defer() call, which raises TypeError. The fix chains them.
    for col in (
        DBTrackResult.position_data,
        DBTrackResult.error_data,
        DBTrackResult.upper_limits,
        DBTrackResult.lower_limits,
        DBTrackResult.theory_data,
        DBTrackResult.test_volts,
        DBTrackResult.untrimmed_positions,
        DBTrackResult.untrimmed_errors,
    ):
        tracks_loader = tracks_loader.defer(col)

    # If we got here without TypeError, the chained API call works.
    assert tracks_loader is not None


def test_get_historical_data_light_load_returns_rows(tmp_path):
    """End-to-end: hit the actual fixed function against a real SQLite file and
    confirm the deferred-column query returns usable rows.

    This used to open `<repo>/data/analysis.db` — the real multi-GB work
    database — by explicit path, skipping only when that file was absent, which
    in a normal checkout it never is. Constructing a DatabaseManager runs
    PRAGMA journal_mode=WAL, so the test WROTE to production every run. The two
    rows it actually needs cost nothing to make, so it makes its own.
    """
    from datetime import datetime

    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.database.models import (
        AnalysisResult as DBAnalysisResult,
        TrackResult as DBTrackResult,
        SystemType as DBSystemType,
        StatusType as DBStatusType,
        RiskCategory as DBRiskCategory,
    )

    db = DatabaseManager(tmp_path / "light_load.db")
    trimmed_on = datetime.now()
    with db.session() as session:
        for serial in ("0001", "0002"):
            analysis = DBAnalysisResult(
                filename=f"7965_{serial}_20260508.xls",
                file_path=f"/fake/7965_{serial}.xls",
                file_hash=f"hash-7965-{serial}",
                model="7965",
                serial=serial,
                system=DBSystemType.B,
                file_date=trimmed_on,
                timestamp=trimmed_on,
                overall_status=DBStatusType.PASS,
                has_multi_tracks=False,
                processing_time=0.1,
            )
            session.add(analysis)
            session.flush()
            session.add(DBTrackResult(
                analysis_id=analysis.id,
                track_id="TRK1",
                status=DBStatusType.PASS,
                sigma_gradient=0.012,
                sigma_threshold=0.02,
                sigma_pass=True,
                travel_length=1.0,
                linearity_spec=0.01,
                risk_category=DBRiskCategory.LOW,
                # The blob columns light_load defers. Populated so that
                # deferring them is doing real work, not skipping empties.
                position_data=[0.0, 0.5, 1.0],
                error_data=[0.001, 0.002, 0.001],
                upper_limits=[0.01, 0.01, 0.01],
                lower_limits=[-0.01, -0.01, -0.01],
            ))
        session.commit()

    rows = db.get_historical_data(
        model="7965", days_back=36500, limit=10, light_load=True
    )
    assert isinstance(rows, list)
    assert len(rows) == 2
    # The scalar metrics the summary export reads must survive the defer().
    track = rows[0].tracks[0]
    assert track.sigma_gradient == 0.012
    assert track.linearity_spec == 0.01


# ---------------------------------------------------------------------------
# #5: chart constrains y-axis to the non-excluded data range.
# ---------------------------------------------------------------------------
def test_chart_ylim_excludes_outlier_at_zero_volts():
    """Reproduces the 8492 case: the last data point drops to 0V and is
    excluded. The chart should NOT scale to include it — pre-fix it did,
    compressing the real data into an unreadable thin band.
    """
    from laser_trim_analyzer.gui.widgets.chart import ChartWidget
    import customtkinter as ctk

    root = ctk.CTk()
    try:
        chart = ChartWidget(root)
        n = 50
        positions = [i * 0.1 for i in range(n)]
        # Real data oscillates in ±0.001 — tiny.
        trimmed_errors = [0.001 if i % 2 else -0.001 for i in range(n)]
        # Last point is the outlier at -10V (a "drops to 0 volts" failure
        # that's been excluded by spec).
        trimmed_errors[-1] = -10.0

        upper = [0.005] * n
        lower = [-0.005] * n

        chart.plot_error_vs_position(
            positions=positions,
            trimmed_errors=trimmed_errors,
            upper_limits=upper,
            lower_limits=lower,
            offset=0.0,
            k=0.0,
            excluded_points=[n - 1],
        )

        ax = chart.figure.axes[0]
        y_lo, y_hi = ax.get_ylim()
        # The outlier sits at -10V. If the axis extends below -1V the
        # autoscale included the excluded point — bug not fixed.
        assert y_lo > -1.0, (
            f"y-axis lower bound {y_lo:.4f} reaches the excluded outlier "
            f"at -10V — chart is still autoscaling over excluded points"
        )
        # Real data + spec is ±0.005; allow generous headroom but not
        # multiple orders of magnitude.
        assert y_hi - y_lo < 0.1, (
            f"y-range {y_hi - y_lo:.4f} is too wide for ±0.005 spec data"
        )
    finally:
        root.destroy()
