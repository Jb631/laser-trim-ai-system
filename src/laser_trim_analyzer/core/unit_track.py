"""One unit's track as the app grades and draws it: the stored sweep, the analyzer's grading of record
(offset AND slope on theory), why an offset cannot clear a failing sweep, and what a saved document
says about its unit.

Moved out of the V6 chart window (gui/v6/widgets/unit_chart_modal.py) on 2026-12-17, unchanged, when
the V6 screens were retired: the app's unit chart (gui/qt/unit_chart.py), the model export and the QA
sweeps all read it, and none of them is a window.
"""
from typing import List, Optional

from laser_trim_analyzer.core import formats


def compute_offset_feasibility(errors, upper_limits, lower_limits):
    """Could ANY offset make every point pass? (James, 2026-07-14: a 7845
    unit showed one fail point that 'looked adjustable' — the app said FAIL
    but never showed WHY the offset couldn't fix it, which reads as a quirk
    and erodes trust.)

    For each valid point i, a clearing offset o must satisfy
    lower[i] <= error[i] + o <= upper[i], i.e. o >= lower[i]-error[i] and
    o <= upper[i]-error[i]. Intersecting all points gives a window
    [need_at_least, need_at_most]; the unit is offset-fixable iff the window
    is non-empty. Returns (need_at_least, need_at_most, idx_low, idx_high)
    where idx_low is the point forcing the lower bound and idx_high the
    point forcing the upper bound — the two BINDING points. None when no
    valid points.
    """
    lo_b, hi_b = float("-inf"), float("inf")
    idx_lo = idx_hi = None
    n = min(len(errors or []),
            len(upper_limits or []), len(lower_limits or []))
    for i in range(n):
        e, up, lo = errors[i], upper_limits[i], lower_limits[i]
        if e is None or up is None or lo is None:
            continue
        if lo - e > lo_b:
            lo_b, idx_lo = lo - e, i
        if up - e < hi_b:
            hi_b, idx_hi = up - e, i
    if idx_lo is None or idx_hi is None:
        return None
    return lo_b, hi_b, idx_lo, idx_hi


# A "clearing" offset window narrower than this is boundary-riding — the
# offset would park points exactly ON the spec limit with zero margin.
# Found live on the first invariant run (7965 SN 367, 2016: window width
# exactly 0.0): mathematically feasible, practically meaningless, and the
# analyzer rightly grades it FAIL.
_FEAS_EPS = 1e-9


def _offset_verdict_note(fail_points, errors, upper_limits, lower_limits,
                         k: float = 0.0, theory=None):
    """Plain-language WHY for a failing sweep: name the opposing constraints
    that make the fail unfixable by offset, call out zero-margin boundary
    riding, or flag loudly that a WORKABLE clearing offset exists (verdict
    inconsistent with data — reprocess). Returns (note, binding_point_
    indices) — (None, None) when not failing or when limits are absent.

    The rotation term is applied FIRST: k is fixed by the analyzer, so the
    only free variable left is the offset, and the feasibility window must be
    solved against the rotated residual or the note quotes offsets that do
    not correspond to the trace actually being graded."""
    if not fail_points:
        return None, None
    from laser_trim_analyzer.export.unit_chart import corrected_errors

    # Unmeasured points come first: no offset can clear a point that was never
    # measured, and the feasibility solver below cannot see them (every NaN
    # comparison is False). Without this branch a track failing ONLY on
    # unmeasured points fell through to the "an offset WOULD clear every point
    # — reprocess" note, which is both wrong and alarming.
    unmeasured = unmeasured_points(errors, upper_limits, lower_limits,
                                   0.0, k, theory)
    if unmeasured:
        n = len(unmeasured)
        others = len(fail_points) - n
        return (f"{n} point{'s' if n != 1 else ''} could not be measured "
                f"(position recorded, no error value). A zero-tolerance spec "
                f"cannot show an unmeasured point is in spec, so "
                f"{'they are' if n != 1 else 'it is'} counted as "
                f"{'failures' if n != 1 else 'a failure'} — no offset can "
                f"clear {'them' if n != 1 else 'it'}."
                + (f" {others} further point{'s' if others != 1 else ''} "
                   "measured out of band." if others > 0 else ""),
                None)

    errors = corrected_errors(errors, 0.0, k, theory)
    fz = compute_offset_feasibility(errors, upper_limits, lower_limits)
    if fz is None:
        return None, None
    lo_b, hi_b, i_lo, i_hi = fz
    if lo_b > hi_b:
        return (f"Why offset can't fix this: clearing point #{i_lo} needs an offset "
                f"≥ {lo_b:+.4f}, but point #{i_hi} only allows ≤ {hi_b:+.4f}. "
                "Opposing constraints — no single offset passes every point "
                "(zero-tolerance).", [i_lo, i_hi])
    if hi_b - lo_b <= _FEAS_EPS:
        return (f"Why offset can't fix this: only ONE exact offset ({lo_b:+.4f}) "
                f"could pass — and it parks points #{i_lo} and #{i_hi} exactly ON "
                "their limits with zero margin. Boundary-riding is graded FAIL "
                "(zero-tolerance).", [i_lo, i_hi])
    return (f"⚠ Data inconsistency: an offset of {((lo_b + hi_b) / 2):+.4f} WOULD "
            "clear every point, yet fail points are recorded. Reprocess this "
            "file and report it.", [i_lo, i_hi])


def trim_verdict_note(data) -> Optional[str]:
    """The sentence under a trim unit's chart: why no offset clears its failing points (or that
    some point was never measured), on the analyzer's grading of record -- the stored offset and
    the stored slope on theory, as document_fail_points grades it. None when the unit passes."""
    note, _binding = _offset_verdict_note(
        document_fail_points(data), data.get("error_data"), data.get("upper_limits"),
        data.get("lower_limits"), k=data.get("optimal_slope") or 0.0, theory=data.get("theory_data"))
    return note


def ft_reconciled_verdict(data):
    """Reconcile the final-test CHART grade with the STORED station disposition
    (James, 2026-07-14: "best-fit, but reconciled").

    FT sweeps are drawn on an applied offset (a genuine stored one, or the
    best-fit fabricated by ft_best_fit_offset when the station stored none). The
    chart's fail markers, fail-count, Linearity-Pass line and PASS/FAIL stamp all
    derive from THIS single re-grade so they can never contradict each other.

    But the station's own PASS/FAIL (data['result'] / data['linearity_pass'],
    graded at offset 0) is the customer disposition and must not be silently
    laundered away. When the applied offset clears a sweep the station recorded
    as FAIL, we return an explicit reconciliation note instead of showing a
    clean chart with no explanation — so the FAIL stays visible and traceable.

    Returns (fail_points, recomputed_pass, note, binding_points):
      * fail_points     — indices failing at the applied offset (drives markers)
      * recomputed_pass — True iff no fail points at the applied offset
      * note/binding    — the offset-can't-fix explanation (when failing), OR the
        station-disagreement reconciliation note (when the offset clears a stored
        FAIL), else (None, None).
    """
    errs = data.get("error_data")
    uls = data.get("upper_limits")
    lls = data.get("lower_limits")
    off = data.get("optimal_offset") or 0.0
    fp = compute_fail_points(errs, uls, lls, offset=off)
    recomputed_pass = not fp
    station_fail = (str(data.get("result") or "").upper() == "FAIL"
                    or data.get("linearity_pass") is False)
    if fp:
        note, binding = _offset_verdict_note(fp, errs, uls, lls)
        return fp, recomputed_pass, note, binding
    if station_fail:
        if data.get("offset_source") == "best_fit" and abs(off) > _FEAS_EPS:
            note = (f"Shown at a best-fit offset ({off:+.4f}) the final-test station "
                    "did not apply; under it every point is in spec. As-tested "
                    "station result: FAIL — reprocess and confirm the disposition.")
        else:
            note = ("Corrected trace is in spec, yet the final-test station recorded "
                    "FAIL — reprocess and confirm the disposition.")
        return fp, recomputed_pass, note, None
    return fp, recomputed_pass, None, None


def compute_fail_points(errors, upper_limits, lower_limits,
                        offset: float = 0.0, k: float = 0.0,
                        theory=None, exclude_indices=None) -> List[int]:
    """Every graded index the analyzer counts as a fail — out-of-band
    measurements AND unmeasured points (zero-tolerance, Q1).

    The adjustment is `error + theory*k + offset` — the analyzer's grading of
    record. `offset` is the stored optimal_offset and `k` the stored
    optimal_slope (theory rotation factor). Checking raw errors marked 'fail
    points' on units whose corrected trace is in spec (X markers contradicting
    'Linearity Pass: YES', found by the 2026-07-07 QA sweep on unit 8074-1/30).
    Dropping k re-introduced that same contradiction from the other side —
    18 phantom fail points on a passing 8415-1 SN 26 (2026-08-31).

    A point with NO measured error is counted here, exactly as the analyzer
    counts it: the returned list is the count of record, so callers that only
    take len() stay right. Renderers must ALSO ask unmeasured_points() to draw
    those indices with their own marker — there is no y to put an X at.
    Grading now lives in ONE place (export.unit_chart.classify_graded_points)
    so the count and the markers cannot drift apart again."""
    from laser_trim_analyzer.export.unit_chart import classify_graded_points

    out_of_band, unmeasured = classify_graded_points(
        errors, upper_limits, lower_limits, offset, k, theory, exclude_indices)
    return sorted(out_of_band + unmeasured)


def document_fail_points(data) -> List[int]:
    """The fail points a saved document marks, from a load_unit_track / load_ft_track dict: the
    analyzer's grading of record -- the stored offset AND the stored slope on theory (a final
    test stores neither slope nor theory, and is graded on its offset alone).

    ONE function for a unit saved from its chart window and for the Model page's PDF of many. The
    PDF passed the offset only, so on a rotated unit its X markers and its PASS/FAIL stamp could
    contradict the single save and the analyzer -- 8415-1 SN 26's phantom fail points again
    (compute_fail_points says how that went the first time). Found 2026-10-04."""
    return compute_fail_points(
        data.get("error_data"), data.get("upper_limits"), data.get("lower_limits"),
        offset=data.get("optimal_offset") or 0.0, k=data.get("optimal_slope") or 0.0,
        theory=data.get("theory_data"))


def unmeasured_points(errors, upper_limits, lower_limits,
                      offset: float = 0.0, k: float = 0.0,
                      theory=None, exclude_indices=None) -> List[int]:
    """The graded indices with no error value — the subset of
    compute_fail_points() that must be drawn WITHOUT a y coordinate."""
    from laser_trim_analyzer.export.unit_chart import classify_graded_points

    return classify_graded_points(
        errors, upper_limits, lower_limits, offset, k, theory, exclude_indices)[1]


def ft_best_fit_offset(errors, upper_limits, lower_limits) -> float:
    """Best-fit DC offset for a final-test sweep.

    James (2026-07-14): the offset dialed in at the FT station is a real
    equipment-variance adjustment, so FT is graded on the corrected error like
    trim — absolute units included. FT records arrive with no offset stored, so
    we compute the minimax offset here: the shift that best centers the
    corrected error in the spec band (midpoint of the intersected per-point
    clearing window). Guarded — a physically implausible result (rows where the
    error/limit columns aren't linearity at all, e.g. resistance mixed in,
    produced offsets in the tens of volts) drops to 0 rather than shoving the
    whole trace off-screen."""
    fz = compute_offset_feasibility(errors, upper_limits, lower_limits)
    if fz is None:
        return 0.0
    lo_b, hi_b, _, _ = fz
    off = (lo_b + hi_b) / 2.0
    # Real linearity offsets are small (well under a volt). Anything larger is a
    # non-linearity column, not a genuine adjustment — ignore it.
    return off if abs(off) <= 1.0 else 0.0


def load_unit_track(db, analysis_id: int,
                    track_id: Optional[str] = None) -> Optional[dict]:
    """Materialize ONE track's arrays for an analysis INSIDE the session
    (I8-safe). track_id None = first track. Returns all track ids so the
    modal can offer a selector on multi-track units (2026-07-07 — the modal
    used to hard-lock to track 1, hiding the other elements of exactly the
    units most worth investigating)."""
    from laser_trim_analyzer.database.models import (
        AnalysisResult as DBAR, TrackResult as DBTR)
    with db.session() as s:
        tracks = s.query(DBTR).filter(DBTR.analysis_id == analysis_id).order_by(DBTR.track_id).all()
        if not tracks:
            return None
        ar = s.query(DBAR.model, DBAR.system).filter(DBAR.id == analysis_id).first()
        model = ar[0] if ar else ""
        system = getattr(ar[1], "value", str(ar[1])) if ar and ar[1] is not None else ""
        track_ids = [t.track_id for t in tracks]
        tr = tracks[0]
        if track_id is not None:
            for t in tracks:
                if t.track_id == track_id:
                    tr = t
                    break
        return {
            "model": model, "system": system,
            "track_id": tr.track_id, "n_tracks": len(tracks),
            "track_ids": track_ids,
            "position_data": list(tr.position_data or []),
            "error_data": list(tr.error_data or []),
            "upper_limits": list(tr.upper_limits or []),
            "lower_limits": list(tr.lower_limits or []),
            "untrimmed_positions": list(tr.untrimmed_positions or []),
            "untrimmed_errors": list(tr.untrimmed_errors or []),
            # Context v5's Analyze chart always showed (v6 parity, 2026-07-07):
            # corrected trace offset + how much the trim improved the unit.
            "optimal_offset": tr.optimal_offset,
            # The OTHER half of the analyzer's adjustment: theory rotation
            # factor k + the theory column it multiplies. Without these the
            # renderers re-grade on `error + offset` and invent fail points
            # at the end of travel (2026-08-31, 8415-1 SN 26). V5's pages
            # always read optimal_slope; V6 dropped it.
            "optimal_slope": tr.optimal_slope,
            "theory_data": list(tr.theory_data or []),
            "trim_improvement_percent": tr.trim_improvement_percent,
            # Detail metrics for the print-ready export (export/unit_chart.py).
            "sigma_gradient": tr.sigma_gradient,
            "sigma_threshold": tr.sigma_threshold,
            "sigma_pass": tr.sigma_pass,
            "linearity_error": tr.final_linearity_error_shifted,
            "linearity_pass": tr.linearity_pass,
            "untrimmed_resistance": tr.untrimmed_resistance,
            "trimmed_resistance": getattr(tr, "trimmed_resistance", None),
            "resistance_change_percent": tr.resistance_change_percent,
            "measured_electrical_angle": tr.measured_electrical_angle,
        }


def _day_or_none(value) -> Optional[str]:
    """The day in the app's words (core/formats), or None when there is no readable date."""
    text = formats.day(value)
    return None if text == formats.NONE else text


def _window_title(lead: str, when, verdict: str) -> str:
    """"Unit S1 — 5 Jan 2026 — PASS": the lead, the day when there is one, the verdict when known."""
    parts = [lead]
    day = _day_or_none(when)
    if day:
        parts.append(day)
    if verdict:
        parts.append(verdict.upper())
    return " — ".join(parts)


# What a saved document says about its unit. ONE place for a unit saved from its chart window and
# for the Model page's PDF of many (review of option B, 2026-10-04: the first printed its day as
# 2026-01-05, the second as "5 Jan 2026"). The day is the app's (core/formats); "—" when none.

def unit_document_meta(unit: dict, data: dict) -> dict:
    """A trimmed unit: `unit` is its row (the Units tab's), `data` its track (load_unit_track)."""
    return {"model": data.get("model") or unit.get("model", ""),
            "serial": unit.get("serial", ""),
            "system": data.get("system") or unit.get("system", ""),
            "trim_date": formats.day(unit.get("file_date")),
            "track_id": data.get("track_id"),
            "n_tracks": data.get("n_tracks", 1)}


def ft_document_meta(ft_unit: dict, data: dict) -> dict:
    """A final test: `ft_unit` is its row (the Final test tab's), `data` its track (load_ft_track,
    whose "date" is the test's own day -- else the file's)."""
    return {"model": data.get("model") or ft_unit.get("model", ""),
            "serial": data.get("serial") or str(ft_unit.get("serial", "ft_unit")),
            "system": ft_unit.get("system", ""),
            "trim_date": formats.day(data.get("date")),
            "track_id": data.get("track_id"),
            "n_tracks": data.get("n_tracks", 1)}


def unit_chart_file_name(unit: dict) -> str:
    """"unit_S1_2026-01-05.png", the name a saved unit chart is offered under. It keeps the ISO
    day: a file name is not a screen date, and 2026-01-05 sorts in a folder where "5 Jan 2026"
    would not (review of option B, 2026-10-04). No day on record, no day in the name."""
    serial = str(unit.get("serial", "unit"))
    day = str(unit.get("file_date") or "").split(" ")[0]
    return f"unit_{serial}{('_' + day) if day else ''}.png"


def load_ft_track(db, final_test_id: int,
                  track_id: Optional[str] = None) -> Optional[dict]:
    """Materialize ONE final-test track's arrays (James 2026-07-14: 'if you
    click on a final test unit it does not show a chart'). final_test_tracks
    stores the full sweep: position/error arrays, per-point limits, offset."""
    from laser_trim_analyzer.database.models import (
        FinalTestResult as DBFT, FinalTestTrack as DBFTT)
    with db.session() as s:
        tracks = (s.query(DBFTT).filter(DBFTT.final_test_id == final_test_id)
                  .order_by(DBFTT.track_id).all())
        if not tracks:
            return None
        ft = s.query(DBFT.model, DBFT.serial, DBFT.overall_status,
                     DBFT.test_date, DBFT.file_date)\
              .filter(DBFT.id == final_test_id).first()
        tr = tracks[0]
        if track_id is not None:
            for t in tracks:
                if t.track_id == track_id:
                    tr = t
                    break
        when = (ft[3] or ft[4]) if ft else None
        errs = list(tr.error_data or [])
        uls = list(tr.upper_limits or [])
        lls = list(tr.lower_limits or [])
        # FT records store no offset (no trim ran). The FT-station operator makes
        # a real manual offset adjustment, so compute the best-fit and grade the
        # corrected error on it, same as trim (James 2026-07-14). Use `is not
        # None` — a genuine STORED offset of exactly 0.0 must be respected, not
        # treated as "absent" and overwritten by the fabricated best-fit.
        if tr.optimal_offset is not None:
            off, offset_source = tr.optimal_offset, "stored"
        else:
            off, offset_source = ft_best_fit_offset(errs, uls, lls), "best_fit"
        return {
            "model": ft[0] if ft else "",
            "serial": ft[1] if ft else "",
            # `result` / `linearity_pass` are the FT STATION's stored disposition
            # (graded at offset 0 by the parser). The chart/export re-grade on the
            # applied offset and reconcile against these — see ft_reconciled_verdict.
            "result": getattr(ft[2], "name", str(ft[2])) if ft else "",
            "date": str(when).split(" ")[0] if when else "",
            "track_id": tr.track_id, "n_tracks": len(tracks),
            "track_ids": [t.track_id for t in tracks],
            "position_data": list(tr.position_data or []),
            "error_data": errs,
            "upper_limits": uls,
            "lower_limits": lls,
            "optimal_offset": off,
            "offset_source": offset_source,
            "linearity_error": tr.linearity_error,
            "linearity_spec": tr.linearity_spec,
            "linearity_pass": tr.linearity_pass,
        }
