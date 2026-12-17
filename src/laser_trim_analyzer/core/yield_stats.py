"""Windowed production-yield aggregation for the Dashboard.

Pure helpers: given a DatabaseManager and an ORM model class that has
`overall_status` + `file_date` (analysis_results or final_test_results), return
status-bucket counts, a pass-rate, and a per-day pass-rate trend. No Tk.
"""
import re
from datetime import datetime, timedelta
from typing import Optional

from laser_trim_analyzer.core.model_stats import _status_name, is_lin_passing

# overall_status (StatusType) name -> yield bucket.
_BUCKET = {
    "PASS": "passed", "WARNING": "warnings", "FAIL": "failed",
    "ERROR": "errors", "PROCESSING_FAILED": "errors", "UNTRIMMED": "untrimmed",
}


# A trim file that carries a linearity verdict. UNTRIMMED (a sweep before the laser ran) and a
# file that failed to read carry none, so they are never an "attempt".
_GRADED = ("PASS", "WARNING", "FAIL")


def _bucket(status) -> str:
    name = getattr(status, "name", None) or str(status)
    return _BUCKET.get(str(name).upper(), "errors")


def compute_yield(db, model_cls, cutoff: Optional[datetime]) -> dict:
    """Yield over `model_cls` rows with file_date >= cutoff (cutoff None = all time).

    TWO rates, two meanings (domain rule, 2026-07-07):
      * linearity_yield — the CUSTOMER basis: (passed + warnings) / gradeable.
        Linearity is the zero-tolerance customer requirement; WARNING units
        passed linearity (sigma is only an internal drift-watch flag), so they
        are accepted product. THIS is the headline yield.
      * pass_rate — the clean-pass rate: passed / gradeable. Internal process-
        health view (how many units also raised no sigma watch).
    ERROR/UNTRIMMED are excluded from both denominators. trend carries both
    rates per day; "rate" mirrors linearity_yield for the headline sparkline.
    """
    counts = {"passed": 0, "warnings": 0, "failed": 0, "errors": 0, "untrimmed": 0}
    per_day: dict = {}
    # Future-dated records are DATA ERRORS (a mistyped filename date put one
    # FT record five months ahead, stretching the dashboard trend and setting
    # its 'last day' value). Exclude beyond a 1-day clock-skew allowance and
    # DISCLOSE the count so the bad file gets fixed, not hidden.
    horizon = datetime.now() + timedelta(days=1)
    future_dated = 0
    with db.session() as s:
        q = s.query(model_cls.file_date, model_cls.overall_status)
        if cutoff is not None:
            q = q.filter(model_cls.file_date >= cutoff)
        rows = q.all()
    for file_date, status in rows:
        if file_date is not None and file_date > horizon:
            future_dated += 1
            continue
        b = _bucket(status)
        counts[b] += 1
        if b in ("passed", "warnings", "failed") and file_date is not None:
            slot = per_day.setdefault(file_date.strftime("%Y-%m-%d"), [0, 0, 0])
            slot[0] += 1                      # gradeable
            if b == "passed":
                slot[1] += 1                  # clean pass
            if b in ("passed", "warnings"):
                slot[2] += 1                  # linearity-accepted
    gradeable = counts["passed"] + counts["warnings"] + counts["failed"]
    pass_rate = (counts["passed"] / gradeable * 100.0) if gradeable else None
    accepted = counts["passed"] + counts["warnings"]
    linearity_yield = (accepted / gradeable * 100.0) if gradeable else None
    trend = [{"date": d,
              "pass_rate": (p / t * 100.0 if t else 0.0),
              "linearity_yield": (a / t * 100.0 if t else 0.0),
              "rate": (a / t * 100.0 if t else 0.0)}
             for d, (t, p, a) in sorted(per_day.items())]
    return {**counts, "gradeable": gradeable, "total": sum(counts.values()),
            "pass_rate": pass_rate, "linearity_yield": linearity_yield,
            "trend": trend, "future_dated": future_dated}


_SECTION_RE = re.compile(r"^(.*?)_?te?st[ _]?data", re.IGNORECASE)
_FILETIME_RE = re.compile(
    r"(\d{1,2})-(\d{1,2})-(\d{4})_(\d{1,2})-(\d{2})\s?(AM|PM)", re.IGNORECASE)


def _section_of(filename: str, serial) -> str:
    """Section identity within a unit. Real conventions (verified 2026-07-13):
    8895 encodes sections in the SERIAL (1P/1R); 6607 encodes them in the
    FILENAME (_TA_/_TB_ with one serial); 8895 also uses _primary_/_REDUNDANT_
    tokens with one serial. The prefix before 'TEST DATA' captures all three;
    retrims differ only by the trailing timestamp, so they share it."""
    m = _SECTION_RE.match(filename or "")
    prefix = m.group(1).strip("_ ").lower() if m else ""
    return f"{serial}|{prefix}"


def _attempt_time(filename: str, file_date, row_id):
    """Ordering key for attempts. file_date is often day-only (00:00) while
    the filename carries '5-5-2026_10-07 AM' — parse it so first/last per
    section reflect the actual trim order, not processing order."""
    m = _FILETIME_RE.search(filename or "")
    if m:
        mo, d, y, hh, mm, ap = m.groups()
        h = int(hh) % 12 + (12 if ap.upper() == "PM" else 0)
        try:
            return (datetime(int(y), int(mo), int(d), h, int(mm)), row_id)
        except ValueError:
            pass
    return (file_date or datetime.min, row_id)


# ---- ONE per-unit yield rule ------------------------------------------------------------------
# Every per-unit yield the app shows reads the grouping below: the Dashboard's unit line and its
# worst-models list, the Model page's "first-pass -> final" clause, the export's monthly cohorts.
# Until 2026-12-15 they did not: the worst-models list counted FILES (a unit trimmed three times was
# three "units": 6607 read 59% where its units were 39%), and this module counted files marked
# suspect that the Overview leaves out (8340: 83 units at 55% final against 63 units at 73%).

def _unit_attempts(db, model: Optional[str] = None, cutoff: Optional[datetime] = None):
    """Trim files grouped into units, then sections, then attempts in the order they were made.

    Identity (the tested unit-id rule): unit_id = model + shop number + DAY. Within a unit, rows
    group into SECTIONS via serial + filename section marker (see _section_of): 1P/1R, _TA_/_TB_,
    primary/REDUNDANT are parallel elements of one unit; repeats within a section are RE-TRIMS.

    Which files count is the Overview's rule (gui/v6/overview_data._trim_filters): not dated more
    than a day ahead of now (core/activity.trusted_until -- a mistyped filename date), and not
    marked suspect (an impossible reading is not a failed unit). What is left out is COUNTED.

    Returns (by_unit, left_out):
      by_unit  = {(model, unit_id): {section: [(attempt_time, STATUS), ...]}}
      left_out = {"no_unit_id": n, "suspect": n, "future_dated": n} -- files inside the window.

    `cutoff` only spares loading history that no window can use (the whole table is 100,000+ rows;
    a 90-day question needs a few thousand). A unit is one day's work, so every file of a unit that
    can belong to the window is dated on or after the day before the cutoff. Whether a unit BELONGS
    to the window is still decided by the caller, on the unit's first attempt (_first_seen).
    """
    from laser_trim_analyzer.core.activity import trusted_until
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR

    horizon = trusted_until()
    with db.session() as s:
        q = s.query(DBAR.model, DBAR.unit_id, DBAR.serial, DBAR.file_date,
                    DBAR.overall_status, DBAR.id, DBAR.filename, DBAR.data_quality)
        if model is not None:
            q = q.filter(DBAR.model == model)
        if cutoff is not None:
            since = (cutoff - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            q = q.filter(DBAR.file_date >= since)
        rows = q.all()

    left_out = {"no_unit_id": 0, "suspect": 0, "future_dated": 0}
    by_unit: dict = {}
    for mdl, uid, serial, fdate, status, rid, fname, quality in rows:
        when = _attempt_time(fname, fdate, rid)
        if fdate is not None and fdate > horizon:
            reason = "future_dated"
        elif quality == "suspect":
            reason = "suspect"
        elif not uid:
            reason = "no_unit_id"        # no shop number in the serial, or no model / date
        else:
            reason = None
        if reason is not None:
            if cutoff is None or when[0] >= cutoff:
                left_out[reason] += 1
            continue
        by_unit.setdefault((mdl, uid), {}).setdefault(_section_of(fname, serial), []).append(
            (when, _status_name(status)))
    return by_unit, left_out


def _first_seen(sections: dict) -> datetime:
    """When a unit's first attempt was made, whatever it was -- the unit's place in time."""
    return min(a[0][0] for grp in sections.values() for a in grp)


def _unit_outcome(sections: dict) -> Optional[dict]:
    """One unit's result, zero-tolerance like its tracks: accepted only when EVERY section is.

    first_ok = every section's FIRST graded attempt was linearity-accepted (PASS or WARNING);
    final_ok = every section's LAST one was. attempts / sections count graded attempts only, so
    reworked is "some section needed more than one trim". None when nothing in the unit was graded
    (only untrimmed sweeps, or files that failed to read): such a unit is outside yield.
    """
    first, last, attempts = [], [], 0
    for grp in sections.values():
        graded = sorted((a for a in grp if a[1] in _GRADED), key=lambda a: a[0])
        if not graded:
            continue
        attempts += len(graded)
        first.append(graded[0][1])
        last.append(graded[-1][1])
    if not first:
        return None
    return {"first_ok": all(is_lin_passing(st) for st in first),
            "final_ok": all(is_lin_passing(st) for st in last),
            "attempts": attempts, "sections": len(first), "reworked": attempts > len(first)}


def left_out_note(u: Optional[dict]) -> str:
    """What a per-unit yield left out, in words -- "" when nothing was. One wording for the
    Dashboard's unit line and the Model page's clause, so neither can leave it unsaid."""
    u = u or {}
    parts = []
    for key, word in (("suspect_files", "suspect"), ("future_dated_files", "future-dated")):
        n = int(u.get(key) or 0)
        if n:
            parts.append(f"{n} {word} file{'' if n == 1 else 's'}")
    return (" and ".join(parts) + " left out") if parts else ""


def compute_unit_yield(db, cutoff: Optional[datetime], model: Optional[str] = None) -> dict:
    """UNIT-basis yield: first-pass, final, and rework -- the numbers the attempt-basis yield
    hides (QA audit, 2026-07-13). Units, sections and which files count: _unit_attempts.

    * first_pass_yield: all sections' FIRST attempts linearity-accepted.
    * final_yield:      all sections' LAST attempts linearity-accepted.
    * attempts_per_section: 1.00 = first-time-right (immune to dual-element inflation).
    * rework_units: units where ANY section needed >1 attempt.
    * suspect_files / future_dated_files / no_unit_id_rows: files in the window left out.
    Cohort = units whose first attempt falls in the window. Attempt order inside a day comes
    from the filename timestamp where present. Yields in %, None when no gradeable units.
    """
    by_unit, left_out = _unit_attempts(db, model=model, cutoff=cutoff)
    units = gradeable = first_ok = final_ok = rework = 0
    attempts_total = sections_total = 0
    for sections in by_unit.values():
        if cutoff is not None and _first_seen(sections) < cutoff:
            continue                 # cohort membership: the unit's FIRST attempt is in the window
        units += 1
        o = _unit_outcome(sections)
        if o is None:
            continue
        gradeable += 1
        attempts_total += o["attempts"]
        sections_total += o["sections"]
        rework += o["reworked"]
        first_ok += o["first_ok"]
        final_ok += o["final_ok"]
    return {
        "units": units,
        "gradeable_units": gradeable,
        "first_pass_yield": (first_ok / gradeable * 100.0) if gradeable else None,
        "final_yield": (final_ok / gradeable * 100.0) if gradeable else None,
        "attempts_per_section": (attempts_total / sections_total) if sections_total else None,
        "rework_units": rework,
        "no_unit_id_rows": left_out["no_unit_id"],
        "suspect_files": left_out["suspect"],
        "future_dated_files": left_out["future_dated"],
    }


def compute_unit_yield_monthly(db, model: str) -> dict:
    """Per-month unit cohorts for the evidence pack: month of a unit's FIRST attempt ->
    {units, first_pass_yield, final_yield, attempts_per_section, rework_units}. The same units,
    sections and files as compute_unit_yield -- it is the same grouping, split by month."""
    by_unit, _left_out = _unit_attempts(db, model=model)
    out: dict = {}
    for sections in by_unit.values():
        o = _unit_outcome(sections)
        if o is None:
            continue
        b = out.setdefault(_first_seen(sections).strftime("%Y-%m"),
                           {"units": 0, "first_ok": 0, "final_ok": 0,
                            "attempts": 0, "sections": 0, "rework": 0})
        b["units"] += 1
        b["attempts"] += o["attempts"]
        b["sections"] += o["sections"]
        b["rework"] += o["reworked"]
        b["first_ok"] += o["first_ok"]
        b["final_ok"] += o["final_ok"]
    return {mo: {"units": b["units"],
                 "first_pass_yield": b["first_ok"] / b["units"] * 100.0,
                 "final_yield": b["final_ok"] / b["units"] * 100.0,
                 "attempts_per_section": (b["attempts"] / b["sections"]) if b["sections"] else None,
                 "rework_units": b["rework"]}
            for mo, b in out.items()}


def worst_models_by_yield(db, cutoff: Optional[datetime], min_units: int = 5, limit: int = 10):
    """Rank models by FINAL yield per unit (worst first) over the window.

    'units' = units with a graded trim, by the one unit rule above -- so the number here is the
    number the Model page shows for the same model and window. Only models with units >= min_units
    are ranked (so a 1-unit 0% model can't dominate). Each row:
      {model, units, first_pass_yield, final_yield, trim_rate, ft_rate}
    trim_rate IS final_yield under the key the list widget reads; ft_rate is the share of the
    model's final-test FILES in the window that passed (None when it has none). All % or None.
    Returns (rows[:limit], total_qualifying) so the caller can disclose the cap.
    """
    from laser_trim_analyzer.database.models import FinalTestResult as DBFT

    by_unit, _left_out = _unit_attempts(db, cutoff=cutoff)
    trim: dict = {}                                  # model -> [units, first ok, final ok]
    for (mdl, _uid), sections in by_unit.items():
        if cutoff is not None and _first_seen(sections) < cutoff:
            continue
        o = _unit_outcome(sections)
        if o is None:
            continue
        slot = trim.setdefault(mdl, [0, 0, 0])
        slot[0] += 1
        slot[1] += o["first_ok"]
        slot[2] += o["final_ok"]

    ft: dict = {}                                    # model -> [graded tests, accepted]
    with db.session() as s:
        q = s.query(DBFT.model, DBFT.overall_status)
        if cutoff is not None:
            q = q.filter(DBFT.file_date >= cutoff)
        ft_rows = q.all()
    for mdl, status in ft_rows:
        b = _bucket(status)
        if not mdl or b not in ("passed", "warnings", "failed"):
            continue
        slot = ft.setdefault(mdl, [0, 0])
        slot[0] += 1
        if b in ("passed", "warnings"):
            # Customer basis: WARNING = linearity-accepted, sigma-watch only.
            slot[1] += 1

    rows = []
    for mdl, (units, first_ok, final_ok) in trim.items():
        if units < min_units:
            continue
        ftv = ft.get(mdl)
        final = final_ok / units * 100.0
        rows.append({
            "model": mdl,
            "units": units,
            "first_pass_yield": first_ok / units * 100.0,
            "final_yield": final,
            "trim_rate": final,
            "ft_rate": (ftv[1] / ftv[0] * 100.0) if ftv and ftv[0] else None,
        })
    rows.sort(key=lambda r: (r["final_yield"], r["model"]))
    return rows[:limit], len(rows)


def compute_trim_necessity(db, model: str,
                           cutoff: Optional[datetime] = None) -> Optional[dict]:
    """Did these units NEED the laser for linearity at all?

    James's question (2026-07-14): "can i tell if a model is passing
    linearity on its test run and we are only trimming the unit to bring
    the resistance into specification?" — wasted laser time when the
    as-fired resistance target is set too low.

    A unit counts as already-passing when EVERY track's raw pre-trim sweep
    worst point is inside the linearity spec (untrimmed_error_max <=
    linearity_spec — conservative: no offset correction even applied, so
    these are definite cases). Only units that were actually TRIMMED
    (any track with trim_pass_count >= 1) enter the denominator.

    Every pre-linearity-pass trim is avoidable (James, 2026-07-14): the fix is
    to adjust the model's as-fired resistance target, not to keep trimming. We
    split them by WHICH fix applies, using the model's resistance spec:
      * resistance-driven — as-fired resistance sits below R-min, so the trim
        exists only to raise it; recommend an as-fired target at the spec
        centre so the unit lands in [R-min, R-max] without the laser.
      * both-in-spec — linearity AND resistance already met before trim; these
        should not be trimmed at all (no target to change).
      * unknown — the model has no resistance spec loaded.

    Returns {trimmed_units, prepass_units, prepass_share (%),
             avg_resistance_change_prepass, res_driven_units, wasted_both_units,
             unknown_res_units, recommendation} or None on no data.
    `recommendation` is None unless resistance-driven units exist with a spec:
             {res_driven_units, asfired_median, res_min, res_max,
              recommended_target}.
    """
    from sqlalchemy import text
    import statistics

    where_date = "AND a.file_date >= :cutoff" if cutoff is not None else ""
    # One row per unit: pre-trim linearity pass, whether it was trimmed, its
    # resistance change, its as-fired resistance, and the model's R spec.
    sql = text(f"""
        SELECT MIN(CASE WHEN t.untrimmed_error_max <= t.linearity_spec
                        THEN 1 ELSE 0 END)          AS prepass,
               MAX(t.trim_pass_count)               AS passes,
               AVG(t.resistance_change_percent)     AS rchg,
               AVG(t.untrimmed_resistance)          AS ur,
               ms.total_resistance_min              AS rmin,
               ms.total_resistance_max              AS rmax
        FROM analysis_results a
        JOIN track_results t ON t.analysis_id = a.id
        LEFT JOIN model_specs ms ON ms.model = a.model
        WHERE a.model = :model
          AND a.overall_status IN ('PASS','WARNING','FAIL')
          AND t.untrimmed_error_max IS NOT NULL
          AND t.linearity_spec IS NOT NULL
          {where_date}
        GROUP BY a.id""")
    params = {"model": model}
    if cutoff is not None:
        # Bound as a string, not a raw datetime: text() does not apply SQLAlchemy's own
        # DATETIME bind_processor (that only fires for ORM-typed columns), so a bare datetime
        # falls back to sqlite3's own adapter registry -- deprecated since 3.12. file_date is
        # stored in exactly this format ("%Y-%m-%d %H:%M:%S.%f", fixed-width and zero-padded,
        # SQLAlchemy's sqlite DATETIME default), so a plain string comparison sorts
        # identically to a chronological one (same fix as findings/engine.py's _fleet_latest).
        params["cutoff"] = f"{cutoff:%Y-%m-%d %H:%M:%S.%f}"
    with db.session() as s:
        rows = s.execute(sql, params).fetchall()

    trimmed = [r for r in rows if (r[1] or 0) >= 1]      # passes >= 1
    n = len(trimmed)
    if not n:
        return None
    prepass = [r for r in trimmed if r[0] == 1]          # met linearity pre-trim
    pre = len(prepass)

    rchgs = [r[2] for r in prepass if r[2] is not None]
    avg_rchg = (sum(rchgs) / len(rchgs)) if rchgs else None

    # Split the avoidable trims by which fix applies.
    res_driven = []
    wasted_both = unknown = 0
    for r in prepass:
        ur, rmin = r[3], r[4]
        if rmin is None or ur is None:
            unknown += 1
        elif ur < rmin:
            res_driven.append(r)     # trim exists only to raise resistance
        else:
            wasted_both += 1         # both specs already met — pure over-trim

    rec = None
    if res_driven:
        rmin, rmax = res_driven[0][4], res_driven[0][5]
        asfired_med = statistics.median(sorted(r[3] for r in res_driven))
        rec = {"res_driven_units": len(res_driven),
               "asfired_median": float(asfired_med),
               "res_min": float(rmin) if rmin is not None else None,
               "res_max": float(rmax) if rmax is not None else None,
               "recommended_target": (float(rmin + rmax) / 2.0
                                      if (rmin is not None and rmax is not None) else None)}

    return {"trimmed_units": int(n),
            "prepass_units": int(pre),
            "prepass_share": 100.0 * pre / n,
            "avg_resistance_change_prepass": (float(avg_rchg) if avg_rchg is not None else None),
            "res_driven_units": len(res_driven),
            "wasted_both_units": int(wasted_both),
            "unknown_res_units": int(unknown),
            "recommendation": rec}

