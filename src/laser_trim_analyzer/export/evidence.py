"""Spec 3c — Evidence export. The daily 'what I hand engineers' payoff (foundations Q8)."""
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from laser_trim_analyzer.ml.drift_types import WATCHED_METRICS, metric_label
from laser_trim_analyzer.core.model_stats import failed_processing_statuses

logger = logging.getLogger(__name__)

# "Recent" window length (days of DATA, anchored to the model's latest file_date).
RECENT_DAYS = 30


# Shared with the drift engine (single source): values beyond this many
# baseline-σ are suspect data, not process signal. Evidence displays EXCLUDE
# and disclose them; the detector winsorizes them (drift_training).
from laser_trim_analyzer.ml.drift_types import SUSPECT_SIGMA_GATE  # noqa: E402,F401


def compute_recent_means(db, model: str, recent_days: int = RECENT_DAYS,
                         with_meta: bool = False):
    """LAST CLOSED LOT median per watched metric (lot mode, 2026-07-13).

    'Recent' used to be an outlier-gated mean over the newest days of units;
    with the detector observing LOTS, every surface (pills, drift table,
    triage shift, verdict, Excel pack) must compare baseline vs the SAME
    observation the detector saw — the last closed lot's median. Returns
    metric -> float|None; with_meta=True returns (means, meta) where
    meta[metric] = {"n": lot size, "excluded": None, "lot_end": date} —
    'excluded' is retained for column compatibility (medians need no gate).
    `recent_days` is accepted for API compatibility and unused.
    """
    from laser_trim_analyzer.ml.lots import get_model_lots
    from laser_trim_analyzer.ml.drift_types import WATCHED_METRICS

    out: dict = {}
    meta: dict = {}
    floor = None
    try:
        req = db.get_baseline_requalification(model)
        if req:
            floor = datetime.fromisoformat(str(req[0])[:19])
    except Exception:
        pass
    for metric in WATCHED_METRICS:
        try:
            lots = [l for l in get_model_lots(db, model, metric, after=floor)
                    if not l.is_open()]
        except Exception:
            lots = []
        if lots:
            last = lots[-1]
            out[metric] = last.median
            meta[metric] = {"n": last.n, "excluded": None,
                            "lot_end": last.end}
        else:
            out[metric] = None
            meta[metric] = {"n": 0, "excluded": None, "lot_end": None}
    return (out, meta) if with_meta else out

def _sigma_shift(ms, recent_val) -> Optional[float]:
    """Honest (recent − baseline) / baseline_std — the SAME number the Triage
    cards and Model-page pills show. MetricStatus.magnitude is alert-type
    scaled (step: √N·shift/σ; slow drift: cusum/h) and is NOT comparable
    across metrics; labeling it 'Δσ' made exports contradict the screen."""
    if recent_val is None or ms.baseline_std is None or ms.baseline_std <= 0:
        return None
    return (recent_val - ms.baseline_mean) / ms.baseline_std


def build_summary_text(model: str, status, recent_means: Optional[dict] = None,
                       recent_meta: Optional[dict] = None) -> str:
    """Paste-ready text: model + per-metric baseline-vs-recent + alert. Q8 traceable.

    `recent_means` (metric -> float|None) supplies the data-derived recent values; the
    hydrated detector's own recent_mean is always None, so without this the summary
    reads 'recent n/a' for every metric.
    """
    recent_means = recent_means or {}
    lines = [f"Drift summary — model {model}",
             f"Overall: {status.overall_tier.name.replace('_', ' ').title()}"
             + (f" (worst: {metric_label(status.worst_metric)})" if status.worst_metric else ""), ""]
    for m in WATCHED_METRICS:
        ms = status.per_metric.get(m)
        if ms is None:
            continue
        recent_val = recent_means.get(m) if recent_means.get(m) is not None else ms.recent_mean
        # Fraction metrics (fail/escape rates) read as percent, matching the UI.
        from laser_trim_analyzer.ml.drift_types import format_metric_value
        _f = lambda v, _m=m: format_metric_value(_m, v, lambda x: f"{x:.4g}")  # noqa: E731
        recent = _f(recent_val) if recent_val is not None else "n/a"
        tier = ms.tier.name.replace("_", " ").title()
        shift = _sigma_shift(ms, recent_val)
        shift_txt = f"shift {shift:+.2f}σ" if shift is not None else "shift n/a"
        lot_n = (recent_meta or {}).get(m, {}).get("n") if recent_meta else None
        lot_txt = f" (lot of {lot_n})" if lot_n else ""
        lines.append(f"- {metric_label(m)}: baseline lots {_f(ms.baseline_mean)} ± {_f(ms.baseline_std)}, "
                     f"last lot {recent}{lot_txt}, {shift_txt} [{tier}]")
    return "\n".join(lines)


STATS_SHEET = "Stats table"


def build_stats_sheet(db, model: str, cutoff=None, lot=None):
    """The INVESTIGATE stats table, as rows for Excel: (context, rows).

    Spec §2, 2026-08-29: "The Excel pack gains a sheet mirroring the stats
    table + lot verdicts — what he shows people equals what the screen says."

    So this writes NO numbers of its own. Every cell is a string produced by
    `core/model_stats.py`'s own display helpers — the exact ones the on-screen
    zone renders — which is what makes the parity structural instead of a
    promise. The same reason the "Lots (SPC)" sheet merely transcribes an
    `SpcSeries`: a sheet that did its own arithmetic would put a second story
    in front of an engineer.

    `lot` (start, end) picks the run to compare against; omitted, it takes the
    page's own default — the CURRENT lot when one is open, otherwise no lot
    comparison at all, exactly as the screen opens.
    """
    from laser_trim_analyzer.core.model_stats import (
        cell_texts, compute_lot_verdicts, compute_model_stats, default_lot_index,
        disclosure_text, model_lots, row_unit, summary_line)

    stats = compute_model_stats(db, model, cutoff=cutoff)
    lot_stats = None
    verdicts: dict = {}
    lot_label = "No lot selected — the columns below are this model's history."
    if lot is None:
        lots = model_lots(db, model)
        index = default_lot_index(lots)
        chosen = lots[index] if index is not None else None
    else:
        chosen = next((l_ for l_ in model_lots(db, model)
                       if l_.window == tuple(lot)), None)
    if chosen is not None:
        lot_label = f"Lot: {chosen.label}"
        lot_stats = compute_model_stats(db, model, lot=chosen.window)
        verdicts = compute_lot_verdicts(db, model, chosen.window)
    lot_rows = {r.key: r for r in (lot_stats.rows if lot_stats else [])}

    rows = []
    for row in stats.rows:
        shown_all = cell_texts(row, row.all_)
        shown_lin = cell_texts(row, row.lin_passing)
        lot_row = lot_rows.get(row.key)
        lot_cells = cell_texts(row, lot_row.all_) if lot_row is not None else None
        verdict = verdicts.get(row.key)
        rows.append({
            "Metric": row.label,
            "Kind": row.kind,
            "Unit": row_unit(row),
            # Distribution rows read n / avg / min / max; rate rows read
            # n / count / %. One column set, named for both, so the sheet
            # stays one filterable table instead of two stacked ones.
            "ALL n": row.all_.n,
            "ALL avg / count": shown_all[1],
            "ALL min / %": shown_all[2],
            "ALL max": shown_all[3] if len(shown_all) > 3 else "",
            "LIN-PASSING n": row.lin_passing.n,
            "LIN-PASSING avg / count": shown_lin[1],
            "LIN-PASSING min / %": shown_lin[2],
            "LIN-PASSING max": shown_lin[3] if len(shown_lin) > 3 else "",
            "Left out": disclosure_text(row.all_),
            "This lot n": lot_row.all_.n if lot_row is not None else "",
            "This lot avg / count": lot_cells[1] if lot_cells else "",
            "This lot min / %": lot_cells[2] if lot_cells else "",
            "This lot max": (lot_cells[3] if lot_cells and len(lot_cells) > 3
                             else ""),
            "Lot vs history": verdict.text if verdict else "",
        })
    return [summary_line(stats), lot_label], rows


def export_evidence_pack(db, model: str, out_path, window_days: Optional[int] = None,
                         lot=None) -> Path:
    """Write a traceable evidence workbook for `model`.

    Sheets:
      * Drift evidence — per-metric baseline vs recent, honest σ-shift, tier
      * Stats table   — the INVESTIGATE screen's own table, character for
        character, with the lot-vs-history verdicts beside it. `lot` is the
        (start, end) run to compare; the Model page passes whatever the user
        has selected, so the sheet answers the question he was looking at.
      * Lots (SPC)    — the model's production lots with the control limits
        the Model page draws: rate, the limit for a lot THAT SIZE, and which
        lots broke it. The paper trail behind a FOCUS-list verdict.
      * Unit history  — one row per unit/track over the FULL record (default;
        pass window_days to restrict), every watched metric + pass flags.
        This is the 'export the model to Excel and read its whole history'
        workflow — judging whether the process is moving for better or worse.
      * Monthly summary — units, pass rate, and metric means per month
      * Inspections, MRB and returns — the model's rows from the quality logs (core/quality_logs)
    """
    import pandas as pd
    from math import isfinite
    from sqlalchemy import func, case
    from laser_trim_analyzer.database.models import (
        AnalysisResult as DBAR, TrackResult as DBTR, StatusType)
    from laser_trim_analyzer.ml.manager import get_model_drift_status
    from laser_trim_analyzer.ml.lots import MIN_LOTS_TRAIN
    from laser_trim_analyzer.ml.spc import compute_spc_series

    # A model is exported WHOLE (2026-12-16): the lasers file each lettered track or cup under a
    # name of its own ("8508-A"), final test files it under the model. Every row of a model stored
    # under several names says which one it came from; the per-name analyses (drift, the stats
    # table, the lots) are written once per name, stacked.
    from laser_trim_analyzer.core.yield_stats import stored_names
    names = stored_names(db, model)
    trim_names = names["trim"] or [model]
    ft_names = names["final_test"] or [model]
    smooth_names = names["smoothness"] or [model]
    several = len(trim_names) > 1

    def _named(name, row):
        return {"Stored name": name, **row} if several else row

    metric_rows = []
    for name in trim_names:
        status = get_model_drift_status(db, name)
        recent_means, recent_meta = compute_recent_means(db, name, with_meta=True)
        try:
            _req = db.get_baseline_requalification(name)
        except Exception:
            _req = None
        baseline_since = str(_req[0])[:10] if _req else "full history"
        # Same three-section order the UI shows (process / trim outcome / FT
        # outcome), with the group name as a column for filtering in Excel.
        from laser_trim_analyzer.ml.drift_types import METRIC_GROUPS
        _group_of = {m: title for title, _gl, ms_ in METRIC_GROUPS for m in ms_}
        _first = len(metric_rows)
        for m in [m for _t, _g, ms_ in METRIC_GROUPS for m in ms_ if m in WATCHED_METRICS]:
            ms = status.per_metric.get(m)
            if ms is None:
                # An absent row was ambiguous between "fine" and "never checked"
                # (work convo 2026-07-10) — say NOT TRAINED and still show the
                # recent mean, which needs no baseline.
                metric_rows.append({"Group": _group_of.get(m, ""),
                                    "Metric": metric_label(m), "Tier": "NOT TRAINED",
                                    "Baseline since": baseline_since,
                                    "Alert": "", "Baseline mean": None,
                                    "Baseline std": None,
                                    "Last lot median": recent_means.get(m),
                                    "Lot size": recent_meta.get(m, {}).get("n"),
                                    "Suspect excluded": None, "Shift (σ)": None,
                                    "Alert magnitude (scaled)": None})
                continue
            recent_val = recent_means.get(m) if recent_means.get(m) is not None else ms.recent_mean
            mm = recent_meta.get(m, {})
            metric_rows.append({"Group": _group_of.get(m, ""),
                                "Metric": metric_label(m), "Tier": ms.tier.name,
                                "Baseline since": baseline_since,
                                "Alert": ms.alert_type.value if ms.alert_type else "",
                                "Baseline mean": ms.baseline_mean, "Baseline std": ms.baseline_std,
                                "Last lot median": recent_val,
                                "Lot size": mm.get("n"),
                                # Traceability: how many recent values were gated
                                # out as suspect (scale anomalies) before the mean.
                                "Suspect excluded": mm.get("excluded"),
                                # Matches the UI (Triage cards / pills). The old
                                # 'Delta_sigma' column exported alert-scaled
                                # magnitude, which contradicted the screen.
                                "Shift (σ)": _sigma_shift(ms, recent_val),
                                "Alert magnitude (scaled)": ms.magnitude})
        metric_rows[_first:] = [_named(name, r) for r in metric_rows[_first:]]

    cutoff = datetime.now() - timedelta(days=window_days) if window_days else None
    with db.session() as s:
        # Final-test outcome per trim unit (the other half of the trim-vs-FT
        # workflow — "did this unit pass at final test"; user request 2026-07-08).
        from laser_trim_analyzer.database.models import FinalTestResult as DBFT
        ft_by_trim: dict = {}
        for ft in (s.query(DBFT.linked_trim_id, DBFT.overall_status,
                           DBFT.file_date, DBFT.match_confidence)
                   .filter(DBFT.model.in_(ft_names), DBFT.linked_trim_id.isnot(None)).all()):
            # Keep the newest FT per trim record.
            prev = ft_by_trim.get(ft[0])
            # NULL date sorts OLDEST: a dated FT record always displaces a
            # dateless one (work convo 2026-07-10 — the old comparison kept
            # the stale record whenever prev had no date).
            if (prev is None or prev[1] is None
                    or (ft[2] is not None and ft[2] > prev[1])):
                ft_by_trim[ft[0]] = (getattr(ft[1], "value", str(ft[1])), ft[2], ft[3])

        # OUTER join (work convo 2026-07-10): an inner join silently dropped
        # every analysis with no track rows (ERROR files) from the history —
        # Monthly counted them, Unit history didn't, and the mismatch read as
        # missing data. ERROR rows now appear with blank metrics.
        q = (s.query(DBAR.id, DBAR.serial, DBAR.file_date, DBAR.overall_status, DBAR.system,
                     DBTR.track_id, DBTR.sigma_gradient, DBTR.untrimmed_sigma_gradient,
                     DBTR.final_linearity_error_shifted, DBTR.untrimmed_error_max,
                     DBTR.untrimmed_resistance, DBTR.resistance_change_percent,
                     DBTR.measured_electrical_angle, DBTR.trim_pass_count,
                     DBTR.composite_trim_risk_score, DBTR.sigma_pass, DBTR.linearity_pass,
                     DBTR.trimmed_resistance, DBTR.sigma_threshold, DBTR.linearity_spec,
                     DBTR.linearity_fail_points, DBTR.optimal_offset,
                     DBTR.trim_improvement_percent, DBAR.filename, DBAR.model)
             .outerjoin(DBTR, DBTR.analysis_id == DBAR.id).filter(DBAR.model.in_(trim_names)))
        if cutoff is not None:
            q = q.filter(DBAR.file_date >= cutoff)
        def _d(v):
            # Day-granularity data: '2026-05-27 00:00:00' in a cell is noise
            # (work finding #6, 2026-07-10).
            return v.strftime("%Y-%m-%d") if v is not None else None

        unit_rows = []
        for r in q.order_by(DBAR.file_date.desc()).all():
            ft = ft_by_trim.get(r[0])
            unit_rows.append(_named(r[24], {
                "Serial": r[1], "Date": _d(r[2]),
                "Status": getattr(r[3], "value", str(r[3])),
                "System": getattr(r[4], "value", str(r[4])),
                "Track": r[5],
                "Sigma gradient": r[6], "Untrimmed sigma": r[7],
                "Linearity error": r[8], "Untrimmed error max": r[9],
                "Untrimmed resistance": r[10],
                # Side-by-side untrimmed vs trimmed (user question 2026-07-10:
                # "no way to look at the untrimmed vs trimmed resistance").
                "Trimmed resistance": r[17],
                "Resistance change %": r[11],
                "Electrical angle": r[12], "Trim passes": r[13],
                "Composite risk": r[14],
                "Sigma pass": r[15], "Linearity pass": r[16],
                "Sigma threshold": r[18], "Linearity spec": r[19],
                "Fail points": r[20], "Optimal offset": r[21],
                "Trim improvement %": r[22], "Filename": r[23],
                "FT result": ft[0] if ft else None,
                "FT date": _d(ft[1]) if ft else None,
                "FT match %": (round(ft[2] * 100) if ft and ft[2] is not None
                               else None)}))

        # Final-test units sheet (work findings #3/#8, 2026-07-10): every FT
        # record for the model — the "did it pass at the last station" list.
        ft_rows_sheet = []
        ftq = s.query(DBFT.serial, DBFT.file_date, DBFT.overall_status,
                      DBFT.linked_trim_id, DBFT.match_confidence)\
               .filter(DBFT.model.in_(ft_names))
        if cutoff is not None:
            ftq = ftq.filter(DBFT.file_date >= cutoff)
        for r in ftq.order_by(DBFT.file_date.desc()).all():
            ft_rows_sheet.append({
                "Serial": r[0], "Test date": _d(r[1]),
                "Result": getattr(r[2], "value", str(r[2])),
                "Linked to trim record": "yes" if r[3] is not None else "no",
                "Match %": (round(r[4] * 100) if r[4] is not None else None)})

        # Output smoothness sheet (work finding #16): the model's smoothness
        # records with spec and verdict.
        smooth_rows = []
        try:
            from laser_trim_analyzer.database.models import SmoothnessResult as DBSR
            sq = s.query(DBSR.serial, DBSR.file_date, DBSR.max_smoothness_value,
                         DBSR.smoothness_spec, DBSR.smoothness_pass)\
                  .filter(DBSR.model.in_(smooth_names))
            if cutoff is not None:
                sq = sq.filter(DBSR.file_date >= cutoff)
            for r in sq.order_by(DBSR.file_date.desc()).all():
                smooth_rows.append({
                    "Serial": r[0], "Date": _d(r[1]),
                    "Max smoothness": r[2], "Spec": r[3],
                    "Pass": r[4]})
        except Exception:
            pass

        # Monthly rollup: UNIT-level counts/pass rate (overall_status is the
        # per-unit verdict; UNTRIMMED test-sweeps excluded from the rate), plus
        # track-metric means for the better-or-worse read.
        month = func.strftime("%Y-%m", DBAR.file_date)
        unit_q = (s.query(
                    month.label("month"),
                    func.count(DBAR.id).label("units"),
                    func.sum(case((DBAR.overall_status == StatusType.PASS, 1), else_=0)).label("passed"),
                    func.sum(case((DBAR.overall_status == StatusType.FAIL, 1), else_=0)).label("failed"),
                    func.sum(case((DBAR.overall_status == StatusType.WARNING, 1), else_=0)).label("warned"),
                  )
                  .filter(DBAR.model.in_(trim_names),
                          DBAR.overall_status != StatusType.UNTRIMMED)
                  .group_by(month).order_by(month).all())
        mean_q = (s.query(
                    month.label("month"),
                    func.avg(DBTR.sigma_gradient), func.avg(DBTR.untrimmed_sigma_gradient),
                    func.avg(DBTR.final_linearity_error_shifted), func.avg(DBTR.untrimmed_error_max),
                    func.avg(DBTR.resistance_change_percent), func.avg(DBTR.measured_electrical_angle),
                    func.avg(DBTR.untrimmed_resistance), func.avg(DBTR.trimmed_resistance),
                  )
                  .join(DBTR, DBTR.analysis_id == DBAR.id)
                  # A record that FAILED PROCESSING is not a measurement: its columns hold the
                  # analyser's 999.999 marker. Averaged in, 8856's "Mean sigma gradient" for
                  # 2024-07 read 432.99 against a true 0.0012 (core/model_stats has the rule).
                  .filter(DBAR.model.in_(trim_names),
                          DBAR.overall_status.notin_(failed_processing_statuses()))
                  .group_by(month).all())
        means_by_month = {r[0]: r[1:] for r in mean_q}

        # Smoothness rollup per month (user question 2026-07-10: "no way to
        # tell the average output smoothness / if we struggle with it").
        smooth_by_month: dict = {}
        try:
            smonth = func.strftime("%Y-%m", DBSR.file_date)
            sm_q = (s.query(smonth.label("month"),
                            func.count(DBSR.id),
                            func.avg(DBSR.max_smoothness_value),
                            func.avg(case((DBSR.smoothness_pass == True, 1.0), else_=0.0)))
                    .filter(DBSR.model.in_(smooth_names)).group_by(smonth).all())
            smooth_by_month = {r[0]: (r[1], r[2],
                                      (r[3] * 100.0 if r[3] is not None else None))
                               for r in sm_q if r[0]}
        except Exception:
            pass

        # UNIT cohorts per month, laser trim and final test (core/yield_stats): a unit is counted
        # in the month of its FIRST trim / first final test, and passes when every section of it
        # (every kind of test it needs) did -- first-pass on the first attempts, final on the last.
        try:
            from laser_trim_analyzer.core.yield_stats import (
                compute_ft_unit_yield_monthly, compute_unit_yield_monthly)
            unit_cohorts = compute_unit_yield_monthly(db, model)
            ft_cohorts = compute_ft_unit_yield_monthly(db, model)
        except Exception:
            logger.exception("evidence pack: unit yields failed for %s", model)
            unit_cohorts, ft_cohorts = {}, {}

        # Iterate the UNION of months — a month of pure test sweeps or
        # smoothness-only tests used to vanish from the sheet entirely.
        files_by_month = {r.month: r for r in unit_q if r.month}
        all_months = sorted(set(files_by_month) | set(means_by_month)
                            | set(smooth_by_month) | set(unit_cohorts) | set(ft_cohorts))
        monthly_rows = []
        for mo in all_months:
            r = files_by_month.get(mo)
            mm = means_by_month.get(mo, (None,) * 8)
            sm = smooth_by_month.get(mo, (None, None, None))
            uc = unit_cohorts.get(mo, {})
            fc = ft_cohorts.get(mo, {})
            files = (r.units or 0) if r else 0
            passed = (r.passed or 0) if r else 0
            warned = (r.warned or 0) if r else 0
            failed = (r.failed or 0) if r else 0
            accepted = passed + warned
            monthly_rows.append({
                "Month": mo,
                # UNITS FIRST (2026-12-16). Until then this sheet's "Units" was the number of trim
                # FILES and its "Linearity yield %" a share of files -- a unit trimmed three times
                # counted three times -- with the unit numbers twelve columns to the right.
                "Units trimmed": uc.get("units"),
                "Trim first-pass yield %": uc.get("first_pass_yield"),
                "Trim final yield %": uc.get("final_yield"),
                "Trims per section": uc.get("attempts_per_section"),
                "Units reworked at trim": uc.get("rework_units"),
                "Units final-tested": fc.get("units"),
                "Final test first-pass yield %": fc.get("first_pass_yield"),
                "Final test final yield %": fc.get("final_yield"),
                "Tests per kind of test": fc.get("tests_per_section"),
                "Units re-tested": fc.get("retested_units"),
                # FILES: one per trip through the laser, re-trims included. Linearity is the
                # zero-tolerance requirement; a Watch file passed it (sigma is a drift flag only).
                "Trim files": files,
                "Files passed": passed, "Files on watch (sigma)": warned,
                "Files failed": failed,
                "Files that passed linearity %": (accepted / files * 100) if files else None,
                "Files with a clean pass %": (passed / files * 100) if files else None,
                "Mean sigma gradient": mm[0], "Mean untrimmed sigma": mm[1],
                "Mean linearity error": mm[2], "Mean untrimmed error max": mm[3],
                "Mean resistance change %": mm[4], "Mean electrical angle": mm[5],
                "Mean untrimmed resistance": mm[6], "Mean trimmed resistance": mm[7],
                "Smoothness tests": sm[0], "Mean max smoothness": sm[1],
                "Smoothness pass %": sm[2],
            })

    # ---- Lot control chart (SPC) -------------------------------------------
    # THE SAME SpcSeries the Model page draws and the FOCUS list ranks from —
    # computed once in ml/spc.py and merely transcribed here. An export that
    # did its own lot arithmetic would put a third story in front of the
    # engineer, which is the exact failure the 2026-08-29 redesign ended.
    # Unjudged means NO limits exist, so no lot can be flagged. Said on every
    # row: a reader who sorts or filters this sheet must not be able to lose
    # the disclosure and read a column of FALSE as an all-clear.
    unjudged_note = (f"not judged — needs {MIN_LOTS_TRAIN} production lots of "
                     "history, so no lot can be flagged")
    lot_rows = []
    for name in trim_names:
        spc = compute_spc_series(db, name)
        lot_rows += [_named(name, {
            "Lot start": _d(pt.start), "Lot end": _d(pt.end), "Units": pt.n,
            "Fail rate": pt.value,
            # The limit is recomputed from each lot's OWN size — 2 fails out of 5
            # units is noise, 2 out of 200 is a signal (ml/spc.py). DISPLAY ONLY:
            # a tiny lot's binomial band runs past 1.0, and "expected at most 125%"
            # of a lot is nonsense on the page. The OOC comparison upstream uses
            # the UNCLAMPED value and must stay exact — clamping the math would
            # silently un-flag a small lot that really did fail 100%.
            "Expected max (UCL)": min(pt.ucl, 1.0) if isfinite(pt.ucl) else None,
            "Out of control": pt.ooc,
            # An open lot may still be receiving units: a preview, not a verdict.
            "Open lot": pt.is_open,
            "Note": pt.note if spc.judged else unjudged_note,
        }) for pt in spc.points]

    # The INVESTIGATE stats table, as the screen shows it (spec §2). Built
    # AFTER the queries above so a failure here cannot cost the rest of the
    # pack — the sheet is new, the pack is the daily artifact.
    try:
        # `lot` is the run selected on the page of the name that was asked for; any other
        # stored name of the model takes its own default.
        blocks = [(name, *build_stats_sheet(db, name, cutoff=cutoff,
                                            lot=lot if name == model else None))
                  for name in trim_names]
        if several:
            stats_context = [
                f"{names['model']} is stored under {len(trim_names)} names (a track or a cup "
                "each): one table per name below, and column A says which.",
                "   |   ".join(f"{n}: {ctx[0]}" for n, ctx, _rows in blocks)]
            stats_rows = [_named(n, r) for n, _ctx, rows in blocks for r in rows]
        else:
            stats_context, stats_rows = blocks[0][1], blocks[0][2]
    except Exception:
        logger.exception("evidence pack: stats sheet failed for %s", model)
        stats_context, stats_rows = ["stats table unavailable", ""], []

    out_path = Path(out_path)
    from laser_trim_analyzer.export.excel import keep_text_as_text
    with pd.ExcelWriter(out_path, engine="openpyxl") as xl:
        # Serials, names and the logs' words come from files: text that starts with "=" stays text.
        # In a finally: pandas saves what it has when the writer closes, an error or not.
        try:
            pd.DataFrame(metric_rows).to_excel(xl, sheet_name="Drift evidence", index=False)
            # Two context lines above the table: a column of numbers with no window
            # and no lot on it is not evidence, it is a screenshot of arithmetic.
            _lead = ["Stored name"] if several else []
            _stats_cols = _lead + ["Metric", "Kind", "Unit", "ALL n", "ALL avg / count",
                           "ALL min / %", "ALL max", "LIN-PASSING n",
                           "LIN-PASSING avg / count", "LIN-PASSING min / %",
                           "LIN-PASSING max", "Left out", "This lot n",
                           "This lot avg / count", "This lot min / %",
                           "This lot max", "Lot vs history"]
            pd.DataFrame(stats_rows, columns=(None if stats_rows else _stats_cols))\
                .to_excel(xl, sheet_name=STATS_SHEET, index=False, startrow=2)
            _ws = xl.book[STATS_SHEET]
            _ws["A1"], _ws["A2"] = stats_context[0], stats_context[1]
            _lot_cols = _lead + ["Lot start", "Lot end", "Units", "Fail rate",
                         "Expected max (UCL)", "Out of control", "Open lot", "Note"]
            pd.DataFrame(lot_rows, columns=(None if lot_rows else _lot_cols))\
                .to_excel(xl, sheet_name="Lots (SPC)", index=False)
            udf = pd.DataFrame(unit_rows)
            udf.to_excel(xl, sheet_name="Unit history", index=False)
            _ft_cols = ["Serial", "Test date", "Result", "Linked to trim record", "Match %"]
            pd.DataFrame(ft_rows_sheet, columns=(None if ft_rows_sheet else _ft_cols))\
                .to_excel(xl, sheet_name="Final test units", index=False)
            _sm_cols = ["Serial", "Date", "Max smoothness", "Spec", "Pass"]
            pd.DataFrame(smooth_rows, columns=(None if smooth_rows else _sm_cols))\
                .to_excel(xl, sheet_name="Smoothness", index=False)
            pd.DataFrame(monthly_rows).to_excel(xl, sheet_name="Monthly summary", index=False)
            # The model's quality-log rows: the Model page's "Inspections & returns" list, one body.
            from laser_trim_analyzer.core.quality_logs import MODEL_TABLE_TITLE, model_table
            log_heads, log_rows = model_table(db, model)
            pd.DataFrame(log_rows, columns=log_heads).to_excel(xl, sheet_name=MODEL_TABLE_TITLE, index=False)

            # Color the disposition columns (work finding #7): linearity is the
            # zero-tolerance customer rule — red/green beats True/False on a page
            # of 2,000 rows. Status + FT result get the same treatment.
            try:
                from openpyxl.styles import PatternFill
                red = PatternFill("solid", start_color="FFC7CE")
                green = PatternFill("solid", start_color="C6EFCE")
                amber = PatternFill("solid", start_color="FFEB9C")
                ws = xl.book["Unit history"]
                cols = {c: i + 1 for i, c in enumerate(udf.columns)}
                for row in range(2, ws.max_row + 1):
                    lp = ws.cell(row=row, column=cols["Linearity pass"])
                    if lp.value is True or lp.value == 1:
                        lp.fill = green
                    elif lp.value is False or lp.value == 0:
                        lp.fill = red
                    st = ws.cell(row=row, column=cols["Status"])
                    if st.value == "FAIL":
                        st.fill = red
                    elif st.value == "WARNING":
                        st.fill = amber
                    elif st.value == "PASS":
                        st.fill = green
                    if "FT result" in cols:
                        ftc = ws.cell(row=row, column=cols["FT result"])
                        if ftc.value == "FAIL":
                            ftc.fill = red
                        elif ftc.value == "PASS":
                            ftc.fill = green
            except Exception:
                pass   # styling is best-effort; the data itself is already written
        finally:
            keep_text_as_text(xl.book)
    return out_path
