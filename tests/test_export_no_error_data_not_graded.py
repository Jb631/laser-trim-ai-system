"""A track with no error data is ungraded, never a linearity PASS (2026-09-25).

The V5 chart exports (gui/pages/export.py and analyze.py, removed with the V5 screens on
2026-12-17) each counted fail points with their own copy of one loop that started at 0 and only
added inside `if upper_limits and lower_limits and track.error_data:` -- so a track with no error
data (a blank measurement) read as 0 fails, a PASS. The fix lifted the computation into
`core.analyzer.linearity_verdict_from_limits`, which returns
`{'fail_points': None, 'linearity_pass': None}` when there is nothing to grade. These tests pin
that helper. A blank measurement is ungraded, never a pass (CLAUDE.md).
"""
from datetime import datetime
from pathlib import Path


from laser_trim_analyzer.core.models import (
    AnalysisResult, AnalysisStatus, FileMetadata, RiskCategory, SystemType, TrackData,
)

MODEL = "NODATA-1"


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def _no_error_data_track(status=AnalysisStatus.PASS, **overrides) -> TrackData:
    """A track carrying a real (non-UNTRIMMED, non-failed-processing) status,
    real sigma numbers, but NO measured error curve -- the shape the bug
    mishandles. sigma_pass=True is deliberate: pre-fix, this is the setup
    that makes the chart render 'STATUS: PASS' on a track with nothing to
    grade (sigma_pass and (bug's) linearity_pass=True)."""
    fields = dict(
        track_id="default",
        status=status,
        travel_length=1.0,
        linearity_spec=0.01,
        sigma_gradient=0.01,
        sigma_threshold=0.03,
        sigma_pass=True,
        optimal_offset=0.0,
        linearity_error=None,
        linearity_pass=None,
        linearity_fail_points=0,
        risk_category=RiskCategory.LOW,
        # The bug's trigger: no measured curve at all.
        position_data=None,
        error_data=None,
        upper_limits=None,
        lower_limits=None,
    )
    fields.update(overrides)
    return TrackData(**fields)


def _graded_track(status, sigma_pass, linearity_pass, fail_points=0) -> TrackData:
    """A normally-graded track with a real measured curve -- the regression
    guard population (must still show a real verdict after the fix)."""
    n = 12
    return TrackData(
        track_id="default",
        status=status,
        travel_length=1.0,
        linearity_spec=0.01,
        sigma_gradient=0.01,
        sigma_threshold=0.03,
        sigma_pass=sigma_pass,
        optimal_offset=0.0,
        linearity_error=0.005,
        linearity_pass=linearity_pass,
        linearity_fail_points=fail_points,
        position_data=[float(i) for i in range(n)],
        error_data=[0.001] * n,
        upper_limits=[0.01] * n,
        lower_limits=[-0.01] * n,
        risk_category=RiskCategory.LOW,
    )


# ---------------------------------------------------------------------------
# the shared pure helper -- core.analyzer.linearity_verdict_from_limits
# ---------------------------------------------------------------------------

def test_no_error_data_is_ungraded_not_a_pass():
    from laser_trim_analyzer.core.analyzer import linearity_verdict_from_limits
    track = _no_error_data_track()
    result = linearity_verdict_from_limits(track)
    assert result == {"fail_points": None, "linearity_pass": None}


def test_empty_error_data_list_is_ungraded_too():
    """[] is falsy, same as None -- must not slip past an `is None` check."""
    from laser_trim_analyzer.core.analyzer import linearity_verdict_from_limits
    track = _no_error_data_track(error_data=[], position_data=[],
                                 upper_limits=[0.01] * 3, lower_limits=[-0.01] * 3)
    result = linearity_verdict_from_limits(track)
    assert result == {"fail_points": None, "linearity_pass": None}


def test_graded_track_with_all_points_in_band_passes():
    from laser_trim_analyzer.core.analyzer import linearity_verdict_from_limits
    track = _graded_track(AnalysisStatus.PASS, True, True)
    result = linearity_verdict_from_limits(track)
    assert result == {"fail_points": 0, "linearity_pass": True}


def test_graded_track_with_out_of_band_points_fails_and_counts_them():
    from laser_trim_analyzer.core.analyzer import linearity_verdict_from_limits
    track = _graded_track(AnalysisStatus.FAIL, False, False, fail_points=3)
    # Push 3 of the 12 points outside the +/-0.01 band.
    track.error_data = [0.001] * 9 + [0.05, -0.05, 0.05]
    result = linearity_verdict_from_limits(track)
    assert result == {"fail_points": 3, "linearity_pass": False}


def test_falls_back_to_flat_spec_band_when_no_per_point_limits():
    from laser_trim_analyzer.core.analyzer import linearity_verdict_from_limits
    track = _graded_track(AnalysisStatus.FAIL, False, False)
    track.upper_limits = None
    track.lower_limits = None
    track.error_data = [0.001] * 11 + [0.5]      # one point way outside +/-0.01
    result = linearity_verdict_from_limits(track)
    assert result == {"fail_points": 1, "linearity_pass": False}


def test_theory_and_slope_shift_errors_before_grading():
    """Regression pin for the existing (correct) k-rotation behaviour: with
    theory_volts and a nonzero optimal_slope, points are shifted by
    theory[i]*k + offset before comparison, not just by the flat offset."""
    from laser_trim_analyzer.core.analyzer import linearity_verdict_from_limits
    n = 5
    track = TrackData(
        track_id="default", status=AnalysisStatus.PASS, travel_length=1.0,
        linearity_spec=0.01, optimal_offset=0.0, optimal_slope=1.0,
        theory_volts=[0.0, 0.0, 0.0, 0.0, 0.02],   # last point: +0.02*k = +0.02
        position_data=[float(i) for i in range(n)],
        error_data=[0.0, 0.0, 0.0, 0.0, -0.015],   # -0.015 + 0.02 = 0.005: back in band
        upper_limits=[0.01] * n, lower_limits=[-0.01] * n,
    )
    result = linearity_verdict_from_limits(track)
    assert result == {"fail_points": 0, "linearity_pass": True}
