"""
Analysis module for Laser Trim Analyzer v3.

Combines sigma, linearity, and resistance analysis into one clean module.
Simplified from v2's multiple analyzer classes (~800 lines -> ~400 lines).

ML Integration:
- Per-model thresholds loaded from database (via Processor)
- Falls back to formula when ML threshold not available
"""

from typing import Dict, List, Optional, Any, Tuple, Set
import logging
import numpy as np
from scipy.signal import butter, filtfilt
from scipy import optimize

from laser_trim_analyzer.utils.constants import (
    DEFAULT_SIGMA_SCALING_FACTOR,
    MATLAB_GRADIENT_STEP,
    END_POINT_FILTER_COUNT,
    BUTTERWORTH_CUTOFF,
    BUTTERWORTH_ORDER,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
)
from laser_trim_analyzer.core.models import TrackData, AnalysisStatus, RiskCategory

logger = logging.getLogger(__name__)


def parse_exclude_points(raw: Optional[str]) -> Set[int]:
    """Parse exclude_points JSON string into a set of integer indices.

    Accepts JSON like: {"exclude": [0, 1, [48, 50]]}
    Individual ints become single indices. [start, end] ranges are inclusive.
    Returns empty set for None/empty/invalid input.
    """
    if not raw:
        return set()
    try:
        import json
        data = json.loads(raw)
        items = data.get("exclude", []) if isinstance(data, dict) else []
        indices = set()
        for item in items:
            if isinstance(item, int):
                indices.add(item)
            elif isinstance(item, list) and len(item) == 2:
                start, end = int(item[0]), int(item[1])
                indices.update(range(start, end + 1))
        return indices
    except (json.JSONDecodeError, TypeError, ValueError):
        return set()


def format_exclude_points(indices: Set[int]) -> str:
    """Convert a set of indices back to human-friendly string like '0-2, 48-50'.

    Groups consecutive indices into ranges.
    """
    if not indices:
        return ""
    sorted_idx = sorted(indices)
    ranges = []
    start = prev = sorted_idx[0]
    for idx in sorted_idx[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = idx
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(ranges)


def fill_missing_theory_volts(values: List[Any]) -> List[float]:
    """Fill None/NaN gaps in a theory voltage series.

    Theory voltages ramp 0V → 10V across a track's positions (potentiometer
    reference output). Domain rules:
      - Missing first index  → 0.0  (start of ramp)
      - Missing last index   → 10.0 (end of ramp)
      - Missing interior     → linear interpolation between nearest valid neighbours
    """
    n = len(values)
    if n == 0:
        return []

    def _is_valid(v: Any) -> bool:
        # np.floating needed for numpy 2.x where np.float64 is no longer a
        # subclass of Python float — without it, np.float64(nan) slips through.
        return v is not None and not (isinstance(v, (float, np.floating)) and np.isnan(v))

    work: List[Optional[float]] = [float(v) if _is_valid(v) else None for v in values]
    if work[0] is None:
        work[0] = 0.0
    if work[-1] is None:
        work[-1] = 10.0

    valid_idx = [i for i, v in enumerate(work) if v is not None]
    if len(valid_idx) == n:
        return [v for v in work]  # type: ignore[misc]
    valid_vals = [work[i] for i in valid_idx]
    return list(np.interp(np.arange(n), valid_idx, valid_vals))


def human_to_exclude_json(text: str) -> Optional[str]:
    """Parse human-friendly '0-2, 48-50' into JSON storage format.

    Returns JSON string or None if input is empty.
    """
    if not text or not text.strip():
        return None
    import json
    items = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            pieces = part.split("-", 1)
            try:
                start, end = int(pieces[0].strip()), int(pieces[1].strip())
                items.append([start, end])
            except ValueError:
                continue
        else:
            try:
                items.append(int(part))
            except ValueError:
                continue
    if not items:
        return None
    return json.dumps({"exclude": items})


def max_abs_measured(values: Optional[List[Any]]) -> Optional[float]:
    """Largest |value| over the points that were actually MEASURED.

    Returns None when nothing was measured — never 0.0, which on a
    zero-tolerance metric reads as a flawless part.

    Why this exists (2026-08-31): the magnitude used to be
    `max(abs(e) for e in errors)`. Python's max() seeds with the first
    element and every later comparison against NaN is False, so one NaN at
    index 0 propagated straight to the result while a NaN anywhere else was
    skipped and the answer came out right. Model 8232-1's files open with a
    six-point unmeasured lead-in, so its magnitude was NaN on every track,
    coerced to None by BaseAnalysisModel._nan_means_missing, and stored as
    NULL — 3,108 tracks on the #1 FOCUS model, with pass/fail intact so
    nothing looked wrong. Position must not decide whether a number
    survives; this filters first, then takes the max.
    """
    if not values:
        return None
    measured = [abs(v) for v in values
                if v is not None and not np.isnan(v) and not np.isinf(v)]
    return max(measured) if measured else None


def linearity_verdict_from_limits(track: TrackData) -> Dict[str, Optional[Any]]:
    """Recount fail points against a track's OWN per-point spec limits, and
    say whether it passes -- the computation three V5 chart exports each
    carried their own copy of ("RECALCULATE fail points using actual spec
    limits"; the V5 screens, removed 2026-12-17).

    The stored `linearity_fail_points`/`linearity_pass` may have been graded
    against a flat scalar spec, so this re-shifts the measured errors by the
    track's own optimal offset/slope (matching `core/analyzer.py`'s own
    theory-rotation rule) and re-checks them against the full per-point
    (bowtie) limit arrays, falling back to a flat +/-linearity_spec band when
    the file stored no per-point limits.

    Returns `{'fail_points': None, 'linearity_pass': None}` when there is no
    error data to grade. Before this helper existed, each copy of this loop
    started `actual_fail_count = 0` and only entered the comparison loop
    `if upper_limits and lower_limits and track.error_data:` -- so a track
    with no `error_data` left that accumulator untouched, and
    `fail_count == 0` read as a PASS. A blank measurement is ungraded, never a
    pass (CLAUDE.md).
    """
    upper_limits = track.upper_limits
    lower_limits = track.lower_limits

    # Fallback to a flat +/-linearity_spec band if no per-point limits stored.
    if not upper_limits or not lower_limits:
        if track.linearity_spec and track.linearity_spec > 0 and track.error_data:
            upper_limits = [track.linearity_spec] * len(track.error_data)
            lower_limits = [-track.linearity_spec] * len(track.error_data)

    if not (upper_limits and lower_limits and track.error_data):
        return {"fail_points": None, "linearity_pass": None}

    k = getattr(track, "optimal_slope", 0.0) or 0.0
    theory = getattr(track, "theory_volts", None)
    if theory and k != 0:
        shifted_errors = [track.error_data[i] + theory[i] * k + track.optimal_offset
                          for i in range(len(track.error_data))]
    else:
        shifted_errors = [e + track.optimal_offset for e in track.error_data]

    fail_count = 0
    for i, e in enumerate(shifted_errors):
        if i < len(upper_limits) and i < len(lower_limits):
            if upper_limits[i] is not None and lower_limits[i] is not None:
                if e > upper_limits[i] or e < lower_limits[i]:
                    fail_count += 1

    return {"fail_points": fail_count, "linearity_pass": fail_count == 0}


def corrected_errors(errors, offset=0.0, k=0.0, theory=None):
    """The GRADED trace: `error + theory*k + offset`.

    Single definition of the adjustment, shared by the print export, the V6
    unit modal's fail-point count and its on-screen chart, the trim-vs-FT
    overlay and the findings (rework_load), so none of them can disagree about
    which curve is being judged. Lives in core, not in export/unit_chart where
    it was written: a matplotlib module is no place for grading arithmetic,
    and the findings engine imported plotting code to reach it (fix round 2,
    2026-09-25). export/unit_chart re-exports it, so its callers are unchanged.

    k (stored as TrackResult.optimal_slope) is the theory ROTATION factor;
    dropping it re-grades the unit on a curve the analyzer never judged and
    invents fail points at the end of travel, where theory is largest —
    the 2026-08-31 "Fail Points: 18 / Linearity Pass: YES" contradiction on
    8415-1 SN 26. Mirrors analyzer._calculate_linearity, including its
    `if theory_volts and optimal_k != 0` guard: no theory column or no k
    means offset-only, exactly as the analyzer graded it.
    """
    errs = list(errors or [])
    off = float(offset or 0.0)
    k = float(k or 0.0)
    if not k or not theory or len(theory) < len(errs):
        return [None if e is None else e + off for e in errs]
    return [None if e is None else e + (theory[i] or 0.0) * k + off
            for i, e in enumerate(errs)]


class Analyzer:
    """
    Combined analyzer for laser trim data.

    Performs:
    - Sigma gradient analysis (measures trim quality)
    - Linearity analysis (optimal offset, fail points)
    - Resistance analysis (change percentage)
    - Risk assessment (failure probability)

    ML integration:
    - Per-model thresholds from database (passed as dictionary)
    - Automatic fallback to formula when ML not available
    """

    def __init__(
        self,
        scaling_factor: float = DEFAULT_SIGMA_SCALING_FACTOR,
        model_thresholds: Optional[Dict[str, float]] = None,
    ):
        self.scaling_factor = scaling_factor
        # Per-model thresholds from ML training (model_name -> threshold)
        self._model_thresholds = model_thresholds or {}

    def analyze_track(
        self,
        track_data: Dict[str, Any],
        model: Optional[str] = None,
        linearity_type: Optional[str] = None,
        station_compensation: Optional[float] = None,
        angle_spec: Optional[float] = None,
        angle_tol: Optional[float] = None,
        angle_tol_type: Optional[str] = None,
    ) -> TrackData:
        """
        Perform complete analysis on a track.

        Args:
            track_data: Dictionary from parser containing:
                - track_id, positions, errors, upper_limits, lower_limits
                - travel_length, linearity_spec, unit_length
                - untrimmed_resistance, trimmed_resistance
            model: Model number (for ML threshold lookup)

        Returns:
            TrackData object with all analysis results
        """
        track_id = track_data["track_id"]
        positions = track_data["positions"]
        errors = track_data["errors"]
        upper_limits = track_data.get("upper_limits", [])
        lower_limits = track_data.get("lower_limits", [])
        travel_length = track_data.get("travel_length", 0.0)
        linearity_spec = track_data.get("linearity_spec", 0.01)
        linearity_spec_warning = track_data.get("linearity_spec_warning")
        unit_length = track_data.get("unit_length")
        untrimmed_resistance = track_data.get("untrimmed_resistance")
        trimmed_resistance = track_data.get("trimmed_resistance")
        measured_electrical_angle = track_data.get("measured_electrical_angle")
        theory_volts = track_data.get("theory_volts")
        if theory_volts:
            theory_volts = fill_missing_theory_volts(theory_volts)
        test_volts = track_data.get("test_volts")
        exclude_indices = parse_exclude_points(track_data.get("exclude_points"))

        logger.debug(f"Analyzing track {track_id}: {len(positions)} points")

        # Validate data
        if len(positions) < 10 or len(errors) < 10:
            logger.warning(f"Insufficient data points for track {track_id}")
            return self._create_failed_track(
                track_id, "Insufficient data points",
                trim_pass_count=track_data.get("trim_pass_count"),
            )

        # Sigma analysis (with optional ML threshold)
        sigma_gradient, sigma_threshold = self._calculate_sigma(
            positions, errors, linearity_spec, travel_length, unit_length,
            model=model
        )

        # Untrimmed (upstream) sigma -- the RAW element's noise. This is the signal
        # the per-model threshold is now calibrated on (D-SIGMA): a noisier raw
        # element is harder to trim to spec, so this is the meaningful "trim-risk"
        # screen. Computed BEFORE sigma_pass so the gate can use it. Exception-safe
        # because the per-track save must still proceed if the arrays are malformed.
        untrimmed_sigma_gradient: Optional[float] = None
        _untrimmed_positions = track_data.get("untrimmed_positions") or []
        _untrimmed_errors = track_data.get("untrimmed_errors") or []
        if _untrimmed_positions and _untrimmed_errors:
            try:
                _valid_pairs = [
                    (p, e)
                    for p, e in zip(_untrimmed_positions, _untrimmed_errors)
                    if p is not None and e is not None
                    and not np.isnan(p) and not np.isnan(e)
                ]
                if len(_valid_pairs) > 2 * END_POINT_FILTER_COUNT + 3:
                    _up = [p for p, _ in _valid_pairs]
                    _ue = [e for _, e in _valid_pairs]
                    _sig, _ = self._calculate_sigma(
                        _up, _ue, linearity_spec, travel_length, unit_length, model
                    )
                    untrimmed_sigma_gradient = _sig
            except Exception as e:
                logger.warning(
                    f"Untrimmed sigma calculation failed for track "
                    f"{track_id!r}: {e}; storing NULL"
                )
                untrimmed_sigma_gradient = None

        # sigma_pass = per-model TRIM-RISK screen on the untrimmed (raw-element)
        # sigma vs the per-model threshold. Fall back to post-trim sigma only when
        # the untrimmed sweep is unavailable so older/edge records still gate.
        _gate_sigma = (untrimmed_sigma_gradient
                       if untrimmed_sigma_gradient is not None else sigma_gradient)
        sigma_pass = _gate_sigma <= sigma_threshold

        # Linearity analysis (spec-aware). angle_spec/tol/tol_type drive the
        # rotation rule: k stays at 0 unless an angle tolerance exists.
        (optimal_offset, optimal_k, linearity_error, linearity_pass,
         fail_points, raw_linearity_error, raw_fail_points) = self._calculate_linearity(
            positions, errors, upper_limits, lower_limits, linearity_spec,
            linearity_type=linearity_type,
            angle_spec=angle_spec,
            angle_tol=angle_tol,
            angle_tol_type=angle_tol_type,
            exclude_indices=exclude_indices,
            theory_volts=theory_volts,
        )

        # An unmeasurable magnitude must SAY so. A bare NULL on the
        # zero-tolerance customer metric is indistinguishable from "not
        # analysed yet", and manager.py reads the column back as
        # `abs(... or 0.0)` — so silence re-enters the app as a flawless
        # part. Route it through the same "cannot grade" channel a corrupt
        # limit column uses, so the track lands as ERROR with a reason.
        if linearity_error is None and not linearity_spec_warning:
            linearity_spec_warning = (
                "linearity error not measured — the sweep carries no valid "
                "error reading, so no magnitude could be computed"
            )

        # A corrupt limit column cannot grade a zero-tolerance disposition.
        # The measurement data is kept (positions/errors are fine — only the
        # limit columns are bad), but the verdict becomes indeterminate
        # rather than a PASS manufactured by a meaningless spec.
        if linearity_spec_warning:
            logger.warning(
                f"Track {track_id!r}: linearity NOT graded — {linearity_spec_warning}"
            )
            linearity_pass = None

        # Risk assessment
        failure_probability, risk_category = self._assess_risk(
            sigma_gradient, sigma_threshold, linearity_pass
        )

        # Anomaly detection (linear slope pattern = trim failure)
        is_anomaly, anomaly_reason = self._detect_anomaly(
            positions, errors, sigma_gradient, sigma_threshold, fail_points
        )

        # Determine overall status
        # Linearity is zero-tolerance: any linearity failure = FAIL
        # WARNING = linearity passed but sigma is concerning (process health signal)
        if linearity_spec_warning:
            # Not a measured failure — the file never provided a usable spec.
            status = AnalysisStatus.ERROR
        elif not linearity_pass:
            status = AnalysisStatus.FAIL
        elif sigma_pass:
            status = AnalysisStatus.PASS
        else:
            status = AnalysisStatus.WARNING

        # Calculate trim effectiveness metrics
        trim_metrics = self._calculate_trim_effectiveness(
            errors, track_data.get("untrimmed_errors", []),
            untrimmed_resistance, trimmed_resistance
        )

        # Calculate failure margin metrics
        if theory_volts and optimal_k != 0:
            shifted_errors = [errors[i] + theory_volts[i] * optimal_k + optimal_offset
                              for i in range(len(errors))]
        else:
            shifted_errors = [e + optimal_offset for e in errors]
        margin_metrics = self._calculate_failure_margins(
            shifted_errors, upper_limits, lower_limits, exclude_indices
        )

        # Calculate max deviation position and uniformity. Respect exclude_indices
        # (an intentionally-excluded dead-zone point must not define the reported
        # "worst" deviation or skew uniformity) and skip NaN (an equipment dropout
        # must not crash statistics.stdev).
        max_deviation = linearity_error  # Already max(abs(e)) from shifted errors
        max_deviation_position = None
        deviation_uniformity = None
        if shifted_errors and positions:
            excl = exclude_indices or set()
            graded = [
                (i, abs(e)) for i, e in enumerate(shifted_errors)
                if i not in excl and e is not None and not np.isnan(e)
            ]
            if graded:
                max_idx = max(graded, key=lambda t: t[1])[0]
                if max_idx < len(positions):
                    max_deviation_position = positions[max_idx]
                # Deviation uniformity: std/mean of |error| (0=uniform, higher=concentrated)
                abs_vals = [v for _, v in graded]
                if len(abs_vals) > 1:
                    import statistics
                    mean_abs = statistics.mean(abs_vals)
                    if mean_abs > 0:
                        deviation_uniformity = statistics.stdev(abs_vals) / mean_abs

        return TrackData(
            track_id=track_id,
            status=status,
            travel_length=travel_length,
            linearity_spec=linearity_spec,
            # Sigma results
            sigma_gradient=sigma_gradient,
            sigma_threshold=sigma_threshold,
            sigma_pass=sigma_pass,
            untrimmed_sigma_gradient=untrimmed_sigma_gradient,
            # Linearity results
            optimal_offset=optimal_offset,
            optimal_slope=optimal_k,  # k factor (theory rotation); field name kept for compat
            linearity_error=linearity_error,
            linearity_pass=linearity_pass,
            linearity_fail_points=fail_points,
            linearity_spec_warning=linearity_spec_warning,
            # Spec-aware optimization
            station_compensation=station_compensation,
            linearity_type=linearity_type,
            raw_linearity_error=raw_linearity_error,
            optimized_linearity_error=linearity_error,
            raw_fail_points=raw_fail_points,
            # Unit properties (sanitize invalid values)
            unit_length=unit_length if unit_length and unit_length >= 0 else None,
            untrimmed_resistance=untrimmed_resistance,
            trimmed_resistance=trimmed_resistance,
            measured_electrical_angle=measured_electrical_angle,
            # Risk
            failure_probability=failure_probability,
            risk_category=risk_category,
            # Anomaly detection
            is_anomaly=is_anomaly,
            anomaly_reason=anomaly_reason,
            # Max deviation metrics
            max_deviation=max_deviation,
            max_deviation_position=max_deviation_position,
            deviation_uniformity=deviation_uniformity,
            # Failure margin metrics
            **margin_metrics,
            # Trim effectiveness
            **trim_metrics,
            # Theory/test voltage data
            theory_volts=theory_volts,
            test_volts=test_volts,
            # Raw data (for plotting)
            position_data=positions,
            error_data=errors,
            upper_limits=upper_limits,
            lower_limits=lower_limits,
            untrimmed_positions=track_data.get("untrimmed_positions"),
            untrimmed_errors=track_data.get("untrimmed_errors"),
            # Number of laser-trim passes the equipment ran (from sheet count)
            trim_pass_count=track_data.get("trim_pass_count"),
            # Per-pass sweep + recipe capture (parser -> model, Task 7 wiring).
            # This is the analyzed (graded) track's constructor -- the one at
            # processor.py's untrimmed-only branch handles the other case.
            trim_passes=track_data.get("trim_passes") or [],
        )

    def _calculate_sigma(
        self,
        positions: List[float],
        errors: List[float],
        linearity_spec: float,
        travel_length: float,
        unit_length: Optional[float],
        model: Optional[str] = None,
    ) -> Tuple[float, float]:
        """
        Calculate sigma gradient and threshold.

        The sigma gradient measures the standard deviation of error gradients,
        indicating trim quality and stability.

        Threshold is determined by:
        1. Per-model ML threshold from database (if trained)
        2. Formula-based calculation (fallback)
        """
        # Apply Butterworth filter to smooth errors
        filtered_errors = self._apply_butterworth_filter(errors)

        # Remove endpoints (only if enough points remain for meaningful gradient calc)
        # Need at least 2*END_POINT_FILTER_COUNT + 3 points so that after removal
        # we still have >= 3 points for gradient calculation
        if len(positions) >= 2 * END_POINT_FILTER_COUNT + 3:
            positions = positions[END_POINT_FILTER_COUNT:-END_POINT_FILTER_COUNT]
            filtered_errors = filtered_errors[END_POINT_FILTER_COUNT:-END_POINT_FILTER_COUNT]
        elif len(positions) > 2 * END_POINT_FILTER_COUNT:
            logger.debug(f"Track too short after endpoint removal ({len(positions)} points, "
                        f"need {2 * END_POINT_FILTER_COUNT + 3}), skipping endpoint filter")

        # Calculate gradients
        gradients = []
        step_size = MATLAB_GRADIENT_STEP

        # Use the minimum length to avoid index errors
        min_len = min(len(positions), len(filtered_errors))
        if min_len <= step_size:
            logger.warning(f"Array too short for gradient: {min_len} points")
            return 0.0, self._get_threshold(model, unit_length, linearity_spec, travel_length)

        # Reject near-coincident point pairs: a tiny dx (well below the typical
        # sample spacing) yields a huge dy/dx that would swamp np.std and spuriously
        # inflate sigma. Floor at 10% of the median spacing (and never below 1e-6).
        dxs = [positions[i + step_size] - positions[i] for i in range(min_len - step_size)]
        abs_dxs = [abs(d) for d in dxs if abs(d) > 1e-6]
        median_dx = float(np.median(abs_dxs)) if abs_dxs else 0.0
        min_dx = max(1e-6, 0.1 * median_dx)

        for i in range(min_len - step_size):
            dx = dxs[i]
            dy = filtered_errors[i + step_size] - filtered_errors[i]

            if abs(dx) >= min_dx:
                gradient = dy / dx
                if not (np.isnan(gradient) or np.isinf(gradient)):
                    gradients.append(gradient)

        # Calculate sigma (standard deviation of gradients)
        if len(gradients) < 2:
            logger.warning("Insufficient gradients for sigma calculation")
            sigma_gradient = 0.0
        else:
            sigma_gradient = float(np.std(gradients, ddof=1))

        # Determine threshold
        sigma_threshold = self._get_threshold(
            model, unit_length, linearity_spec, travel_length
        )

        logger.debug(f"Sigma: gradient={sigma_gradient:.6f}, threshold={sigma_threshold:.6f}")

        return sigma_gradient, sigma_threshold

    def _get_threshold(
        self,
        model: Optional[str],
        unit_length: Optional[float],
        linearity_spec: float,
        travel_length: float,
    ) -> float:
        """
        Get sigma threshold, using per-model ML threshold if available.

        Priority:
        1. Per-model ML threshold (from database training)
        2. Formula-based calculation (fallback)
        """
        # Try per-model threshold from ML training
        if model and model in self._model_thresholds:
            ml_threshold = self._model_thresholds[model]
            logger.debug(f"Using ML threshold for {model}: {ml_threshold:.6f}")
            return ml_threshold

        # Fall back to formula-based calculation
        return self._formula_threshold(linearity_spec, travel_length)

    def _formula_threshold(self, linearity_spec: float, travel_length: float) -> float:
        """
        Calculate threshold using formula (fallback).

        Formula: threshold = linearity_spec / (scaling_factor * travel_factor)
        """
        if travel_length > 0 and linearity_spec > 0:
            travel_factor = max(1.0, travel_length / 100.0)  # Normalize to 100 degrees
            sigma_threshold = linearity_spec / (self.scaling_factor * travel_factor)
        else:
            sigma_threshold = 0.001  # Fallback

        # Ensure threshold is reasonable
        return max(sigma_threshold, 0.0001)

    def _apply_butterworth_filter(self, errors: List[float]) -> List[float]:
        """Apply Butterworth low-pass filter to smooth errors."""
        try:
            if len(errors) < 10:
                return errors

            # filtfilt on NaN input produces all-NaN output, which then masks
            # every fail-point comparison (NaN > limit is always False).
            # Bypass the filter when any NaN is present so the raw values
            # reach _count_fail_points where NaN is treated as a fail.
            if any(e is None or (isinstance(e, float) and np.isnan(e)) for e in errors):
                logger.warning("Butterworth bypassed: NaN values present in error series")
                return errors

            b, a = butter(BUTTERWORTH_ORDER, BUTTERWORTH_CUTOFF, btype='low')
            filtered = filtfilt(b, a, errors)
            return list(filtered)
        except Exception as e:
            logger.warning(f"Butterworth filter failed: {e}")
            return errors

    def _calculate_linearity(
        self,
        positions: List[float],
        errors: List[float],
        upper_limits: List[float],
        lower_limits: List[float],
        linearity_spec: float,
        linearity_type: Optional[str] = None,
        angle_spec: Optional[float] = None,
        angle_tol: Optional[float] = None,
        angle_tol_type: Optional[str] = None,
        exclude_indices: Optional[Set[int]] = None,
        theory_volts: Optional[List[float]] = None,
    ) -> Tuple[float, float, Optional[float], bool, int, Optional[float], int]:
        """
        Calculate linearity metrics with spec-aware optimal adjustment.

        The two error magnitudes are None — never 0.0 — when the sweep holds
        no measured point to take them from. Callers must disclose that
        rather than store a bare NULL; see analyze_track.

        Returns:
            (optimal_offset, optimal_k, linearity_error, linearity_pass,
             fail_points, raw_linearity_error, raw_fail_points)
        """
        # Calculate raw results (no adjustment)
        raw_fail_points = self._count_fail_points(errors, upper_limits, lower_limits, exclude_indices)
        raw_linearity_error = max_abs_measured(errors)

        # Calculate optimal adjustment. k bounds are driven by the model
        # spec's angle tolerance — no tolerance means k stays at 0.0.
        optimal_offset, optimal_k = self._calculate_optimal_adjustment(
            positions, errors, upper_limits, lower_limits, linearity_type,
            angle_spec=angle_spec,
            angle_tol=angle_tol,
            angle_tol_type=angle_tol_type,
            exclude_indices=exclude_indices,
            theory_volts=theory_volts,
        )

        # Apply adjustment: adjusted = error + theory * k + offset
        if theory_volts and optimal_k != 0:
            shifted_errors = [errors[i] + theory_volts[i] * optimal_k + optimal_offset
                              for i in range(len(errors))]
        else:
            shifted_errors = [e + optimal_offset for e in errors]

        # Calculate optimized max error
        linearity_error = max_abs_measured(shifted_errors)

        # Count fail points after adjustment
        fail_points = self._count_fail_points(shifted_errors, upper_limits, lower_limits, exclude_indices)

        # Linearity passes only if ALL points are within limits (zero tolerance)
        linearity_pass = fail_points == 0

        logger.debug(
            f"Linearity: type={linearity_type}, offset={optimal_offset:.6f}, "
            f"k={optimal_k:.6f}, "
            f"error={'unmeasured' if linearity_error is None else f'{linearity_error:.6f}'}, "
            f"fail_points={fail_points} (raw={raw_fail_points}), pass={linearity_pass}"
        )

        return (optimal_offset, optimal_k, linearity_error, linearity_pass,
                fail_points, raw_linearity_error, raw_fail_points)

    def _calculate_optimal_adjustment(
        self,
        positions: List[float],
        errors: List[float],
        upper_limits: List[float],
        lower_limits: List[float],
        linearity_type: Optional[str] = None,
        angle_spec: Optional[float] = None,
        angle_tol: Optional[float] = None,
        angle_tol_type: Optional[str] = None,
        exclude_indices: Optional[Set[int]] = None,
        theory_volts: Optional[List[float]] = None,
    ) -> Tuple[float, float]:
        """
        Calculate optimal offset and k (theory rotation factor) adjustment.

        k bounds come from the model spec's ANGLE TOLERANCE, not from
        linearity_type. The physical meaning: k = 1 - B8_old/B8_new.
        Adjusting the angle/length on the equipment recalculates the
        theoretical reference, changing errors by an amount proportional
        to the THEORY value at each position, not the error itself.

        Rule:
          - angle_tol is None         -> k locked at 0.0 (no allowance)
          - tol_type 'symmetric' |
                     'range' |
                     'bilateral'      -> k bounded by angle tolerance
          - tol_type 'min'            -> k in [0.0, headroom]
          - tol_type 'max'            -> k in [-headroom, 0.0]

        Offset is ALWAYS allowed. It compensates for test-station noise and
        fixturing bias, not for gaming the part's trim. Locking offset to 0
        would falsely fail in-spec parts reading with a systematic station
        offset.

        Returns:
            (optimal_offset, optimal_k) tuple
        """
        # Determine k bounds from angle tolerance.
        k_lo, k_hi = self._k_bounds_from_angle_tol(
            angle_spec, angle_tol, angle_tol_type
        )
        k_locked = (k_lo == 0.0 and k_hi == 0.0)

        if k_locked or not theory_volts:
            # No k allowance or no theory data — offset only.
            offset = self._calculate_optimal_offset(
                errors, upper_limits, lower_limits,
                exclude_indices=exclude_indices,
            )
            return offset, 0.0

        # Have k headroom and theory data — optimize offset and k together.
        return self._optimize_offset_and_k(
            errors, upper_limits, lower_limits, theory_volts,
            k_bounds=(k_lo, k_hi),
            exclude_indices=exclude_indices,
        )

    def _k_bounds_from_angle_tol(
        self,
        angle_spec: Optional[float],
        angle_tol: Optional[float],
        angle_tol_type: Optional[str],
    ) -> Tuple[float, float]:
        """Compute bounds on k (theory rotation factor) from angle tolerance.

        k = 1 - B8_old/B8_new
        Positive k: longer travel (rotates error curve one way)
        Negative k: shorter travel (rotates other way)
        """
        if angle_spec is None or angle_spec == 0:
            return 0.0, 0.0

        tol_type = (angle_tol_type or "").strip().lower()
        ONE_SIDED_HEADROOM = 0.05

        if tol_type in ("symmetric", "range", "bilateral"):
            if angle_tol is None or angle_tol <= 0:
                return 0.0, 0.0
            if angle_tol >= angle_spec:
                # Tolerance >= spec would mean division by zero or nonsensical bounds
                return -0.5, 0.5  # Cap at generous range
            # k = 1 - A/(A±T)
            # 1 - A/(A-T) = -T/(A-T) < 0 (shorter travel)
            # 1 - A/(A+T) =  T/(A+T) > 0 (longer travel)
            return -angle_tol / (angle_spec - angle_tol), angle_tol / (angle_spec + angle_tol)

        if tol_type == "min":
            return 0.0, ONE_SIDED_HEADROOM

        if tol_type == "max":
            return -ONE_SIDED_HEADROOM, 0.0

        return 0.0, 0.0


    def _optimize_offset_and_k(
        self,
        errors: List[float],
        upper_limits: List[float],
        lower_limits: List[float],
        theory_volts: List[float],
        k_bounds: Tuple[float, float] = (-0.01, 0.01),
        exclude_indices: Optional[Set[int]] = None,
    ) -> Tuple[float, float]:
        """
        Optimize offset and k (theory rotation factor) within bounds.

        This matches what the equipment does when changing B8: the theoretical
        reference recalculates and errors change proportionally to the theory
        value at each position.

        adjusted_error = error + theory * k + offset
        """
        n = min(len(errors), len(upper_limits), len(lower_limits), len(theory_volts))
        if n == 0:
            return 0.0, 0.0

        # NaN in the theory column would propagate into the objective via
        # `error + theory * k + offset`, masking violations (NaN > limit is
        # False) and producing a NaN-corrupted max_err.  Replace with 0.0
        # at those points so rotation is effectively skipped there.
        theory_clean = [
            (float(v) if v is not None and not (isinstance(v, (float, np.floating)) and np.isnan(v)) else 0.0)
            for v in theory_volts[:n]
        ]

        k_lo, k_hi = k_bounds
        if k_hi - k_lo < 1e-12:
            offset = self._calculate_optimal_offset(
                errors, upper_limits, lower_limits, exclude_indices)
            return offset, 0.0

        # Initial offset guess from band centers
        differences = []
        for i in range(n):
            if exclude_indices and i in exclude_indices:
                continue
            ul, ll = upper_limits[i], lower_limits[i]
            if ul is not None and ll is not None and not (np.isnan(ul) or np.isnan(ll)):
                differences.append((ul + ll) / 2 - errors[i])
        initial_offset = float(np.median(differences)) if differences else 0.0

        def objective(params):
            offset, k = params
            if k < k_lo or k > k_hi:
                return 1e12
            violations = 0
            max_err = 0.0
            for i in range(n):
                if exclude_indices and i in exclude_indices:
                    continue
                adjusted = errors[i] + theory_clean[i] * k + offset
                ul, ll = upper_limits[i], lower_limits[i]
                if ul is not None and ll is not None and not (np.isnan(ul) or np.isnan(ll)):
                    if adjusted > ul or adjusted < ll:
                        violations += 1
                    max_err = max(max_err, abs(adjusted))
            return violations * 1e6 + max_err

        try:
            # Stage 1: coarse grid search over allowed k range
            best_params = (initial_offset, 0.0)
            best_cost = objective(best_params)
            offset_range = abs(initial_offset) + 0.02
            k_grid = np.linspace(k_lo, k_hi, 11)
            for k_candidate in k_grid:
                for offset_factor in np.linspace(-offset_range, offset_range, 11):
                    cost = objective((offset_factor, k_candidate))
                    if cost < best_cost:
                        best_cost = cost
                        best_params = (offset_factor, float(k_candidate))

            # Stage 2: Nelder-Mead refinement (bounds enforced via objective)
            result = optimize.minimize(
                objective, x0=best_params, method='Nelder-Mead',
                options={'xatol': 1e-7, 'fatol': 1e-7, 'maxiter': 500}
            )
            fo = float(result.x[0])
            fk = float(max(k_lo, min(k_hi, result.x[1])))
        except Exception:
            fo, fk = initial_offset, 0.0

        # The search above walks a step function (a count of points out of limits) and can stop
        # one point short of a pass -- even on a track a plain offset passes. Whether a passing
        # pair exists is exact (`_passing_offset_and_k`), so ask only when the search left a point
        # out: an answer that already passes is returned exactly as it always was, and no stored
        # figure of a passing track moves.
        if objective((fo, fk)) >= 1e6:
            exact = self._passing_offset_and_k(
                errors, upper_limits, lower_limits, theory_volts, k_bounds, exclude_indices)
            if exact is not None:
                return exact
        return fo, fk

    def _passing_offset_and_k(
        self,
        errors: List[float],
        upper_limits: List[float],
        lower_limits: List[float],
        theory_volts: List[float],
        k_bounds: Tuple[float, float],
        exclude_indices: Optional[Set[int]] = None,
    ) -> Optional[Tuple[float, float]]:
        """An (offset, k) that puts EVERY graded point inside its limits, or None if there is none.

        Exact, not a search over a step function. With k fixed, the offsets that pass are

            [ max_i(lower_i - error_i - theory_i*k) ,  min_i(upper_i - error_i - theory_i*k) ]

        and the width of that interval is a concave function of k (a minimum of straight lines
        minus a maximum of straight lines). Its largest value over the allowed k range is found by
        golden section; if it is positive a pass exists, and the answer is that k with the offset
        in the middle of its interval -- as much room on both sides as the track has. A graded
        point with no reading can never pass (`_count_fail_points` counts it), so such a track has
        no passing pair. Measured 2026-12-18: 98 laser-trim and 78 final-test tracks in the work
        database were stored FAIL although this returns a pair for them.
        """
        n = min(len(errors), len(upper_limits), len(lower_limits), len(theory_volts))
        low, high, theory = [], [], []
        for i in range(n):
            if exclude_indices and i in exclude_indices:
                continue
            ul, ll = upper_limits[i], lower_limits[i]
            if ul is None or ll is None or np.isnan(ul) or np.isnan(ll):
                continue
            e = errors[i]
            if e is None or np.isnan(e):
                return None                      # graded, and no reading: nothing passes it
            t = theory_volts[i]
            low.append(ll - e)
            high.append(ul - e)
            theory.append(0.0 if t is None or np.isnan(t) else float(t))
        if not low:
            return None
        low_a, high_a, theory_a = np.array(low), np.array(high), np.array(theory)

        def room(k: float) -> float:
            return float(np.min(high_a - theory_a * k) - np.max(low_a - theory_a * k))

        k_lo, k_hi = k_bounds
        candidates = [k for k in (k_lo, k_hi, 0.0) if k_lo <= k <= k_hi]
        a, b = k_lo, k_hi
        golden = (np.sqrt(5.0) - 1.0) / 2.0
        x1, x2 = b - golden * (b - a), a + golden * (b - a)
        f1, f2 = room(x1), room(x2)
        for _ in range(80):
            if f1 < f2:
                a, x1, f1 = x1, x2, f2
                x2 = a + golden * (b - a)
                f2 = room(x2)
            else:
                b, x2, f2 = x2, x1, f1
                x1 = b - golden * (b - a)
                f1 = room(x1)
        candidates += [float(x1), float(x2)]
        best_k = max(candidates, key=room)
        # Less room than rounding can be trusted with is no pass: `_count_fail_points` compares
        # with strict > and <, and an interval this thin would turn on the last bit of a float.
        if room(best_k) <= 1e-9:
            return None
        offset = (float(np.max(low_a - theory_a * best_k)) + float(np.min(high_a - theory_a * best_k))) / 2.0
        return offset, float(best_k)

    def _calculate_optimal_offset(
        self,
        errors: List[float],
        upper_limits: List[float],
        lower_limits: List[float],
        exclude_indices: Optional[Set[int]] = None,
    ) -> float:
        """
        Calculate optimal offset to center errors within limits.

        Uses a two-phase approach:
        1. Compute the feasible offset range for each point (the offset values
           that would bring that point within spec).
        2. Find the offset that minimizes violations via interval intersection,
           then center within the best band for maximum margin.

        The old approach used scipy minimize_scalar with Brent's method, which
        fails on integer step-function objectives (violation count) because
        Brent's method needs gradient information and can converge to the wrong
        plateau.  A grid search + centering approach is more reliable here.
        """
        if not upper_limits or not lower_limits:
            return 0.0

        # Ensure same length
        n = min(len(errors), len(upper_limits), len(lower_limits))
        if n == 0:
            return 0.0

        # Build list of valid (non-excluded, has-limits) indices and their
        # per-point feasible offset intervals: lower_limit - error <= offset <= upper_limit - error
        intervals = []
        for i in range(n):
            if exclude_indices and i in exclude_indices:
                continue
            if upper_limits[i] is not None and lower_limits[i] is not None:
                if not (np.isnan(upper_limits[i]) or np.isnan(lower_limits[i])):
                    # errors[i] needs the same NaN guard the limits get: an
                    # unmeasured point inside the graded band yields a
                    # (NaN, NaN) interval, and one of those poisons the
                    # boundary list and the offset chosen from it. Measured
                    # 2026-08-31: every one of the 1,842 tracks with a NULL
                    # optimal_offset has a NaN error at a limited index, and
                    # all 1,842 were recorded FAIL on the strength of that
                    # failed computation. The point still counts as a fail
                    # in _count_fail_points — it is just no longer allowed
                    # to decide the offset for every OTHER point too.
                    if errors[i] is None or np.isnan(errors[i]):
                        continue
                    lo = lower_limits[i] - errors[i]
                    hi = upper_limits[i] - errors[i]
                    intervals.append((lo, hi))

        if not intervals:
            return 0.0

        # Violation count helper
        def violation_count(offset: float) -> int:
            count = 0
            for lo, hi in intervals:
                if offset < lo or offset > hi:
                    count += 1
            return count

        # Collect all interval boundaries — violations can only change at these points
        boundaries = sorted(set(
            val for lo, hi in intervals for val in (lo, hi)
        ))

        if not boundaries:
            return 0.0

        # Evaluate violation count at each boundary and at midpoints between
        # consecutive boundaries (to catch plateaus)
        best_offset = 0.0
        best_violations = len(intervals)  # worst case: everything fails
        best_margin = -1.0

        candidates = []
        for b in boundaries:
            candidates.append(b)
        for i in range(len(boundaries) - 1):
            candidates.append((boundaries[i] + boundaries[i + 1]) / 2)

        for candidate in candidates:
            v = violation_count(candidate)
            if v < best_violations:
                best_violations = v
                best_offset = candidate
                best_margin = -1.0  # reset
            elif v == best_violations and v < len(intervals):
                # Same violation count — prefer the one with more margin
                pass  # will be handled by centering below

        # If we found a 0-violation band, center within it for maximum margin
        if best_violations == 0:
            # Find the intersection of all intervals (the feasible band)
            band_lo = max(lo for lo, hi in intervals)
            band_hi = min(hi for lo, hi in intervals)
            if band_lo <= band_hi:
                best_offset = (band_lo + band_hi) / 2
        elif best_violations > 0:
            # Find the offset band that achieves the minimum violation count
            # by testing which intervals are satisfied at the best offset
            # and intersecting those
            satisfied = [
                (lo, hi) for lo, hi in intervals
                if best_offset >= lo and best_offset <= hi
            ]
            if satisfied:
                band_lo = max(lo for lo, hi in satisfied)
                band_hi = min(hi for lo, hi in satisfied)
                if band_lo <= band_hi:
                    best_offset = (band_lo + band_hi) / 2

        return float(best_offset)

    def _count_fail_points(
        self,
        errors: List[float],
        upper_limits: List[float],
        lower_limits: List[float],
        exclude_indices: Optional[Set[int]] = None,
    ) -> int:
        """Count points outside specification limits, skipping excluded indices."""
        if not upper_limits or not lower_limits:
            return 0

        n = min(len(errors), len(upper_limits), len(lower_limits))
        count = 0

        for i in range(n):
            if exclude_indices and i in exclude_indices:
                continue
            if upper_limits[i] is not None and lower_limits[i] is not None:
                if not (np.isnan(upper_limits[i]) or np.isnan(lower_limits[i])):
                    e = errors[i]
                    # NaN compared with > or < always returns False, which
                    # would silently mark the point as in-spec.  Treat NaN
                    # error as a fail (conservative on a zero-tolerance spec).
                    if e is None or (isinstance(e, float) and np.isnan(e)):
                        count += 1
                        continue
                    if e > upper_limits[i] or e < lower_limits[i]:
                        count += 1

        return count

    def _calculate_failure_margins(
        self,
        shifted_errors: List[float],
        upper_limits: List[float],
        lower_limits: List[float],
        exclude_indices: Optional[Set[int]] = None,
    ) -> Dict[str, Optional[float]]:
        """
        Calculate how far points are from spec limits.

        For failed tracks: max_violation and avg_violation (how far out of spec)
        For passing tracks: margin_to_spec (how close to the nearest limit, as % of spec width)

        Returns:
            Dict with max_violation, avg_violation, margin_to_spec
        """
        result = {"max_violation": None, "avg_violation": None, "margin_to_spec": None}

        if not upper_limits or not lower_limits:
            return result

        n = min(len(shifted_errors), len(upper_limits), len(lower_limits))
        if n == 0:
            return result

        violations = []
        margins = []

        for i in range(n):
            ul = upper_limits[i]
            ll = lower_limits[i]
            if exclude_indices and i in exclude_indices:
                continue
            if ul is None or ll is None:
                continue
            if np.isnan(ul) or np.isnan(ll):
                continue

            e = shifted_errors[i]
            spec_width = ul - ll
            if spec_width <= 0:
                continue

            # Check if point is outside limits
            if e > ul:
                violations.append(e - ul)
            elif e < ll:
                violations.append(ll - e)
            else:
                # Point is within limits — calculate margin to nearest limit
                margin_upper = ul - e
                margin_lower = e - ll
                nearest_margin = min(margin_upper, margin_lower)
                margins.append(nearest_margin / spec_width * 100)  # As % of spec width

        if violations:
            result["max_violation"] = max(violations)
            result["avg_violation"] = sum(violations) / len(violations)
        elif margins:
            # Only set margin_to_spec for passing tracks (no violations)
            result["margin_to_spec"] = min(margins)

        return result

    def _assess_risk(
        self,
        sigma_gradient: float,
        sigma_threshold: float,
        linearity_pass: bool
    ) -> Tuple[float, RiskCategory]:
        """
        Assess failure risk based on sigma margin and linearity.

        Returns:
            (failure_probability, risk_category)
        """
        # Calculate sigma ratio (gradient / threshold)
        if sigma_threshold > 0:
            sigma_ratio = sigma_gradient / sigma_threshold
        else:
            sigma_ratio = 1.0

        # Base probability on sigma ratio
        # ratio >= 1.0 means fail, ratio near 0 means very safe
        if sigma_ratio >= 1.0:
            base_probability = 0.9 + min(0.1, (sigma_ratio - 1.0) * 0.1)
        else:
            base_probability = sigma_ratio * 0.8

        # Adjust for linearity
        if not linearity_pass:
            base_probability = min(1.0, base_probability + 0.2)

        failure_probability = min(1.0, max(0.0, base_probability))

        # Categorize risk
        if failure_probability >= HIGH_RISK_THRESHOLD:
            risk_category = RiskCategory.HIGH
        elif failure_probability >= MEDIUM_RISK_THRESHOLD:
            risk_category = RiskCategory.MEDIUM
        else:
            risk_category = RiskCategory.LOW

        return failure_probability, risk_category

    def _detect_anomaly(
        self,
        positions: List[float],
        errors: List[float],
        sigma_gradient: float,
        sigma_threshold: float,
        fail_points: int,
    ) -> Tuple[bool, Optional[str]]:
        """
        Detect anomalous units (likely trim failures).

        Characteristics of trim failures:
        - Error data forms a highly linear pattern (high R² when fitting line)
        - Often shows monotonic decrease/increase (steep slope)
        - Very high sigma gradient (>>threshold)
        - Many fail points

        Returns:
            (is_anomaly, reason) tuple
        """
        if len(positions) < 10 or len(errors) < 10:
            return False, None

        try:
            # Fit linear regression to error data
            # For normal trimmed data, R² should be low (random errors around 0)
            # For trim failures, R² will be high (linear slope pattern)
            x = np.array(positions[:len(errors)])
            y = np.array(errors)

            # Simple linear regression
            n = len(x)
            x_mean = np.mean(x)
            y_mean = np.mean(y)

            numerator = np.sum((x - x_mean) * (y - y_mean))
            denominator = np.sum((x - x_mean) ** 2)

            if abs(denominator) < 1e-10:
                return False, None

            slope = numerator / denominator
            intercept = y_mean - slope * x_mean

            # Calculate R² (coefficient of determination)
            y_pred = slope * x + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - y_mean) ** 2)

            if ss_tot < 1e-10:
                return False, None

            r_squared = 1 - (ss_res / ss_tot)

            # Calculate error range (max - min)
            error_range = np.max(y) - np.min(y)

            # Anomaly detection: Focus on linear slope pattern (trim failure signature)
            #
            # Normal trimmed data should have random errors around 0 (low R²)
            # Trim failures show a perfect linear slope (very high R²) because
            # the trimmer didn't actually cut/adjust the resistor
            #
            # Criteria: High R² AND significant error range (not just noise)
            # R² > 0.95 is very strict - only catches truly linear patterns
            # Error range threshold is spec-relative: 10x the sigma threshold
            # catches truly anomalous data while working for normalized errors
            # (typically 0.001-0.01 range). Floor of 0.02 (2% of full scale)
            # is a reasonable anomaly threshold for normalized data.

            if r_squared > 0.95 and error_range > max(sigma_threshold * 10, 0.02):
                return True, f"Linear slope pattern (R²={r_squared:.3f}, range={error_range:.2f})"

            return False, None

        except Exception as e:
            logger.debug(f"Anomaly detection error: {e}")
            return False, None

    def _calculate_trim_effectiveness(
        self,
        trimmed_errors: List[float],
        untrimmed_errors: List[float],
        untrimmed_resistance: Optional[float],
        trimmed_resistance: Optional[float],
    ) -> Dict[str, Any]:
        """
        Calculate trim effectiveness metrics by comparing pre/post trim data.

        Returns dict of metrics to unpack into TrackData.
        """
        result: Dict[str, Any] = {}

        # Resistance change
        if untrimmed_resistance is not None and trimmed_resistance is not None and untrimmed_resistance > 0:
            result["resistance_change"] = trimmed_resistance - untrimmed_resistance

        # Linearity improvement from trim
        if untrimmed_errors and len(untrimmed_errors) > 0:
            valid_untrimmed = [e for e in untrimmed_errors
                               if e is not None and not np.isnan(e)]
            valid_trimmed = [e for e in trimmed_errors
                             if e is not None and not np.isnan(e)]

            # Worst single point on the raw sweep -- governs zero-tolerance
            # linearity; the strongest single upstream-drift signal. Guarded by
            # valid_untrimmed ALONE so untrimmed-only test-sweep tracks still get
            # it. Matches the existing max(abs(...)) idiom used a few lines below.
            if valid_untrimmed:
                result["untrimmed_error_max"] = float(max(abs(e) for e in valid_untrimmed))

            if valid_untrimmed and valid_trimmed:
                untrimmed_rms = float(np.sqrt(np.mean(np.array(valid_untrimmed) ** 2)))
                trimmed_rms = float(np.sqrt(np.mean(np.array(valid_trimmed) ** 2)))

                result["untrimmed_rms_error"] = untrimmed_rms
                result["trimmed_rms_error"] = trimmed_rms

                if untrimmed_rms > 0:
                    result["trim_improvement_percent"] = (
                        (untrimmed_rms - trimmed_rms) / untrimmed_rms
                    ) * 100

                    max_untrimmed = max(abs(e) for e in valid_untrimmed)
                    max_trimmed = max(abs(e) for e in valid_trimmed)
                    if max_untrimmed > 0:
                        result["max_error_reduction_percent"] = (
                            (max_untrimmed - max_trimmed) / max_untrimmed
                        ) * 100

        return result

    def _create_failed_track(
        self, track_id: str, reason: str,
        trim_pass_count: Optional[int] = None,
    ) -> TrackData:
        """Create a failed track result."""
        return TrackData(
            track_id=track_id,
            status=AnalysisStatus.ERROR,
            travel_length=0.001,
            linearity_spec=0.01,
            sigma_gradient=999.999,
            sigma_threshold=0.001,
            # No verdict: nothing was graded. False here was counted as a linearity FAIL by
            # every consumer that reads `linearity_pass is not None` (2026-09-23: 8856 laser 2
            # read 27.7% instead of 49.0%). Same call enforce_measurement_backed_verdict makes.
            sigma_pass=None,
            optimal_offset=0.0,
            linearity_error=999.999,
            linearity_pass=None,
            linearity_fail_points=0,
            failure_probability=1.0,
            risk_category=RiskCategory.UNKNOWN,
            is_anomaly=True,
            anomaly_reason=reason,
            trim_pass_count=trim_pass_count,
        )
