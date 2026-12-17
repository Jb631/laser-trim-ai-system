"""Windowed production-yield aggregation for the Dashboard.

Pure helpers: given a DatabaseManager and an ORM model class that has
`overall_status` + `file_date` (analysis_results or final_test_results), return
status-bucket counts, a pass-rate, and a per-day pass-rate trend. No Tk.
"""
import re
from datetime import datetime, timedelta
from typing import Optional

from laser_trim_analyzer.core.model_names import TRACKS_ON_ONE_ELEMENT, model_of, split_part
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
#
# It counts by MODEL (2026-12-16): a letter ending a stored name is a track or a cup of the model
# named by the rest (core/model_names). 8508's four tracks are cut on one element in one visit to
# the laser, so they are ONE unit that passes only when all four do -- counted as four "models"
# its tracks read 70-93% where its units were 50%. Everywhere else each letter is an element of
# its own, trimmed under its own shop numbers, so it stays a unit of its own, under its model.

def _trim_names(db, model: str):
    """(the model counted, the stored trim names that belong to it, their part letters).

    `model` is a model ("8508", "7953") or a stored name ("8508-A", "7953-A"). A stored name of
    one CUP answers for that cup alone -- it is an element. A stored name of one TRACK of a model
    whose tracks are cut together answers for the whole model: a track on its own has no unit."""
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR

    base, letter = split_part(model)
    with db.session() as s:
        stored = [n for (n,) in s.query(DBAR.model).filter(
            DBAR.model.like(f"{base.split('-')[0]}%")).distinct() if n]
    family = sorted(n for n in stored if model_of(n) == base)
    if letter is not None and base not in TRACKS_ON_ONE_ELEMENT:
        family = [n for n in family if split_part(n)[1] == letter]
    parts = sorted({split_part(n)[1] for n in family} - {None})
    return base, family, parts


def counted_as_note(asked: str, unit_yield: dict) -> str:
    """Words for a yield that was asked for one stored name and answers for its whole model --
    one track of a model whose tracks are cut together has no unit of its own. "" otherwise."""
    counted = unit_yield.get("counted_model")
    if counted in (None, asked) or counted not in TRACKS_ON_ONE_ELEMENT:
        return ""
    return (f"counted for {counted} as a whole: tracks {', '.join(unit_yield.get('parts') or [])} "
            "are one unit")


def stored_names(db, model: str) -> dict:
    """Every name `model` is stored under: {"model", "trim", "final_test", "smoothness", "parts"}.

    The lasers file each lettered track or cup as a "model" of its own; final test files it under
    the model. Anything that shows a MODEL (the export, a model's page) reads all of them through
    this, so a model is one thing wherever it is looked at. Asked for one cup by its stored name,
    "trim" is that cup alone (see _trim_names)."""
    from laser_trim_analyzer.database.models import SmoothnessResult as DBSR

    base, trim, parts = _trim_names(db, model)
    _base, final_test = _ft_names(db, model)
    letter = split_part(model)[1] if base not in TRACKS_ON_ONE_ELEMENT else None
    with db.session() as s:
        stored = [n for (n,) in s.query(DBSR.model).filter(
            DBSR.model.like(f"{base.split('-')[0]}%")).distinct() if n]
    smoothness = sorted(n for n in stored if model_of(n) == base
                        and (letter is None or split_part(n)[1] in (None, letter)))
    return {"model": base, "trim": trim, "final_test": final_test,
            "smoothness": smoothness, "parts": parts}


def trim_unit_key(stored: str, unit_id: str) -> tuple:
    """(model, unit key, track letter or None): the unit a trim file belongs to.

    The key is the file's stored unit id, "<stored name>/<shop number>/<day>" -- except for a
    model whose lettered tracks are cut together (TRACKS_ON_ONE_ELEMENT), where it is
    "<model>/<shop number>/<day>" and the letter is returned as the file's section. The ONE place
    this is decided: the yields group by it (_unit_attempts) and the new Model page's unit list
    shows it (gui/qt/model_data), so a figure can be re-counted from the rows it opens to."""
    mdl, letter = split_part(stored)
    if letter is not None and mdl in TRACKS_ON_ONE_ELEMENT:
        shop_day = unit_id.rsplit("/", 2)[1:]            # "<name>/<shop>/<day>" -> shop, day
        if len(shop_day) == 2:
            return mdl, f"{mdl}/{shop_day[0]}/{shop_day[1]}", letter
    return mdl, unit_id, None


def _unit_attempts(db, model: Optional[str] = None, cutoff: Optional[datetime] = None, laser: bool = False):
    """Trim files grouped into units, then sections, then attempts in the order they were made.

    Identity (the tested unit-id rule): unit_id = stored name + shop number + DAY. Within a unit,
    rows group into SECTIONS via serial + filename section marker (see _section_of): 1P/1R,
    _TA_/_TB_, primary/REDUNDANT are parallel elements of one unit; repeats within a section are
    RE-TRIMS. For a model whose lettered tracks are cut together (TRACKS_ON_ONE_ELEMENT) the unit
    is model + shop number + day and its sections are the track letters -- the letter alone,
    because the lasers write track A's serial as "12" on one file and "12A" on the next.

    Which files count is the Overview's rule (gui/v6/overview_data._trim_filters): not dated more
    than a day ahead of now (core/activity.trusted_until -- a mistyped filename date), and not
    marked suspect (an impossible reading is not a failed unit). What is left out is COUNTED.

    Returns (by_unit, left_out, names):
      by_unit  = {(model, unit key): {section: [(attempt_time, STATUS), ...]}}
      left_out = {"no_unit_id": n, "suspect": n, "future_dated": n} -- files inside the window.
      names    = {model: {stored names read for it}}
    With `laser`, each attempt carries a third field: the laser's stored letter (core/models.laser_label
    says it the shop's way) -- (attempt_time, STATUS, "A").

    `cutoff` only spares loading history that no window can use (the whole table is 100,000+ rows;
    a 90-day question needs a few thousand). A unit is one day's work, so every file of a unit that
    can belong to the window is dated on or after the day before the cutoff. Whether a unit BELONGS
    to the window is still decided by the caller, on the unit's first attempt (_first_seen).
    """
    from laser_trim_analyzer.core.activity import trusted_until
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR

    horizon = trusted_until()
    family = None
    if model is not None:
        _counted, family, _parts = _trim_names(db, model)
    with db.session() as s:
        q = s.query(DBAR.model, DBAR.unit_id, DBAR.serial, DBAR.file_date,
                    DBAR.overall_status, DBAR.id, DBAR.filename, DBAR.data_quality, DBAR.system)
        if family is not None:
            q = q.filter(DBAR.model.in_(family))
        if cutoff is not None:
            since = (cutoff - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            q = q.filter(DBAR.file_date >= since)
        rows = q.all() if family is None or family else []

    left_out = {"no_unit_id": 0, "suspect": 0, "future_dated": 0}
    by_unit: dict = {}
    names: dict = {}
    for stored, uid, serial, fdate, status, rid, fname, quality, system in rows:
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
        mdl, uid, track = trim_unit_key(stored, uid)
        section = track if track is not None else _section_of(fname, serial)
        names.setdefault(mdl, set()).add(stored)
        attempt = (when, _status_name(status))
        if laser:
            attempt += (str(getattr(system, "value", system) or "Unknown"),)
        by_unit.setdefault((mdl, uid), {}).setdefault(section, []).append(attempt)
    return by_unit, left_out, names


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


def fell_back_note(u: Optional[dict], later: str) -> str:
    """The units that passed and then failed a later attempt, in words -- "" when there are none.

    A unit's result is its LAST attempt, so one that passes and is then cut or tested again and
    fails is a failed unit: first-pass yield can sit ABOVE final yield (work data, 90 days to
    11 Dec 2026: final test first-pass 87.1%, final 86.2% -- 46 units passed and then failed a
    re-test, 25 failed and then passed). Unsaid, that reads as a mistake. `later` is the screen's
    own word for the second attempt: "re-trim" or "re-test"."""
    n = int((u or {}).get("passed_then_failed_units") or 0)
    return f"{n:,} passed, then failed a {later}" if n else ""


def compute_unit_yield(db, cutoff: Optional[datetime], model: Optional[str] = None) -> dict:
    """UNIT-basis yield: first-pass, final, and rework -- the numbers the attempt-basis yield
    hides (QA audit, 2026-07-13). Units, sections and which files count: _unit_attempts.

    * first_pass_yield: all sections' FIRST attempts linearity-accepted.
    * final_yield:      all sections' LAST attempts linearity-accepted.
    * attempts_per_section: 1.00 = first-time-right (immune to dual-element inflation).
    * rework_units: units where ANY section needed >1 attempt.
    * passed_then_failed_units: accepted on every first attempt, not on every last (fell_back_note).
    * suspect_files / future_dated_files / no_unit_id_rows: files in the window left out.
    * counted_model / parts: what `model` was counted as (see _trim_names) -- "8508" with
      ["A", "B", "C", "D"] when asked for "8508-A"; None and [] for the whole fleet.
    Cohort = units whose first attempt falls in the window. Attempt order inside a day comes
    from the filename timestamp where present. Yields in %, None when no gradeable units.
    """
    counted, parts = None, []
    if model is not None:
        counted, _family, parts = _trim_names(db, model)
    by_unit, left_out, _names = _unit_attempts(db, model=model, cutoff=cutoff)
    units = gradeable = first_ok = final_ok = rework = fell_back = 0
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
        fell_back += o["first_ok"] and not o["final_ok"]
    return {
        "units": units,
        "gradeable_units": gradeable,
        "first_pass_yield": (first_ok / gradeable * 100.0) if gradeable else None,
        "final_yield": (final_ok / gradeable * 100.0) if gradeable else None,
        "attempts_per_section": (attempts_total / sections_total) if sections_total else None,
        "rework_units": rework,
        "passed_then_failed_units": fell_back,
        "no_unit_id_rows": left_out["no_unit_id"],
        "suspect_files": left_out["suspect"],
        "future_dated_files": left_out["future_dated"],
        "counted_model": counted,
        "parts": parts,
    }


def compute_unit_yield_monthly(db, model: str) -> dict:
    """Per-month unit cohorts for the evidence pack: month of a unit's FIRST attempt ->
    {units, first_pass_yield, final_yield, attempts_per_section, rework_units}. The same units,
    sections and files as compute_unit_yield -- it is the same grouping, split by month."""
    by_unit, _left_out, _names = _unit_attempts(db, model=model)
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


def _tally(slot: dict, o: dict) -> None:
    slot["units"] += 1
    slot["first_ok"] += o["first_ok"]
    slot["final_ok"] += o["final_ok"]


def unit_yield_by_month(db, cutoff: Optional[datetime]) -> dict:
    """The fleet's trim units month by month, all lasers and each laser:
    {"2026-05": {"all": {units, first_ok, final_ok}, "B": {...}, "A": {...}}}.

    The same units, sections and files as compute_unit_yield. A unit belongs to the month of its
    first attempt, and to the laser that made that attempt -- a unit started on laser 1 and re-cut
    on laser 2 is laser 1's (the laser that cut it first is the one whose yield it tells)."""
    by_unit, _left_out, _names = _unit_attempts(db, cutoff=cutoff, laser=True)
    out: dict = {}
    for sections in by_unit.values():
        first = _first_seen(sections)
        if cutoff is not None and first < cutoff:
            continue
        o = _unit_outcome(sections)
        if o is None:
            continue
        started = min((a for grp in sections.values() for a in grp), key=lambda a: a[0])
        month = out.setdefault(first.strftime("%Y-%m"), {})
        for key in ("all", started[2]):
            _tally(month.setdefault(key, {"units": 0, "first_ok": 0, "final_ok": 0}), o)
    return out


def ft_unit_yield_by_month(db, cutoff: Optional[datetime]) -> dict:
    """The fleet's final-tested units month by month: {"2026-05": {units, first_ok, final_ok}} --
    the unit rule of compute_ft_unit_yield, by the month of a unit's first test."""
    units, _left_out = _ft_unit_tests(db, cutoff=cutoff)
    out: dict = {}
    for sections in units.values():
        first = _first_seen(sections)
        if cutoff is not None and first < cutoff:
            continue
        o = _unit_outcome(sections)
        if o is None:
            continue
        _tally(out.setdefault(first.strftime("%Y-%m"), {"units": 0, "first_ok": 0, "final_ok": 0}), o)
    return out


def worst_models_by_yield(db, cutoff: Optional[datetime], min_units: int = 5, limit: int = 10):
    """Rank models by FINAL yield per unit (worst first) over the window.

    'units' = units with a graded trim, by the one unit rule above -- so the number here is the
    number the Model page shows for the same model and window. One row per MODEL: its lettered
    tracks or cups are counted under it, and `names` lists the stored names behind the row. Only
    models with units >= min_units are ranked (so a 1-unit 0% model can't dominate). Each row:
      {model, names, units, first_pass_yield, final_yield, trim_rate,
       ft_units, ft_first_pass, ft_rate}
    trim_rate IS final_yield under the key the list widget reads. ft_rate is the model's
    final-test yield per UNIT (the last test of every kind passed; ft_first_pass the first),
    over the ft_units first tested in the window -- None when it has none. All % or None.
    Returns (rows[:limit], total_qualifying) so the caller can disclose the cap.
    """
    by_unit, _left_out, names = _unit_attempts(db, cutoff=cutoff)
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

    ft = ft_units_by_model(db, cutoff)               # final test, per unit (the same windows)

    rows = []
    for mdl, (units, first_ok, final_ok) in trim.items():
        if units < min_units:
            continue
        ftv = ft.get(mdl)
        final = final_ok / units * 100.0
        rows.append({
            "model": mdl,
            "names": sorted(names.get(mdl, ())),
            "units": units,
            "first_pass_yield": first_ok / units * 100.0,
            "final_yield": final,
            "trim_rate": final,
            "ft_units": ftv["units"] if ftv else 0,
            "ft_first_pass": (ftv["first_ok"] / ftv["units"] * 100.0) if ftv else None,
            "ft_rate": (ftv["final_ok"] / ftv["units"] * 100.0) if ftv else None,
        })
    rows.sort(key=lambda r: (r["final_yield"], r["model"]))
    return rows[:limit], len(rows)


# ---- final test, per unit ---------------------------------------------------------------------
# James, 2026-12-16: "the section 3.0 is a customer specific test that needs to be run on every
# unit in addition to our standard lin test"; "pre and post cycle is pre and post run-in so thats
# 1 unit ... both must pass". Until then every final-test number in the app counted FILES: a unit
# that failed and passed its re-test read as 50%, and a unit that passed its standard test and
# failed Section 3.0 read as one pass and one fail.

# A shop number's tests belong to one unit while the next test comes within this many days of the
# one before. Measured on 18,950 gaps between one test and the next of the same model and shop
# number (work data, Dec 2023 - Dec 2026): 63% fall within 30 days (re-tests, most the same week),
# 32% beyond 60 (the shop number used again); the valley between is 15-60 days.
FT_UNIT_GAP_DAYS = 30

# The kinds of test one unit needs ALL of, as the station writes them in the file's name. Every
# other word ("final", "updated", "open", a date) leaves a file in the unit's main sequence.
_FT_KINDS = (
    ("section 3.0", re.compile(r"section", re.IGNORECASE)),
    ("pre cycle", re.compile(r"pre[\s_-]*cycle", re.IGNORECASE)),
    ("post cycle", re.compile(r"post[\s_-]*cycle", re.IGNORECASE)),
    ("primary", re.compile(r"primary", re.IGNORECASE)),
    ("redundant", re.compile(r"redundant", re.IGNORECASE)),
    ("inner", re.compile(r"inner", re.IGNORECASE)),
    ("outer", re.compile(r"outer", re.IGNORECASE)),
)
# How the station writes a unit's number: "12", "012", "12B", and with a label in front --
# "shop12" (1,100 files on the work data), "serial 3", "sn7". A few models carry their own short
# code before the number ("AB86"); that is still one unit's identity. A word with no number, or a
# longer word before one ("Golden", "Golden2", "TRIAL3", "TEST"), is not a production unit.
_FT_LABEL_RE = re.compile(r"^\s*(?:shop|serial|ser|sn|s/n|s\.n\.|#)[\s#:._-]*", re.IGNORECASE)
_FT_SERIAL_RE = re.compile(r"^([A-Za-z]{0,3})[-_ ]?0*(\d+)(.*)$", re.ASCII)


def _ft_shop_and_section(filename: str, serial) -> tuple:
    """(unit number, section) of a final-test file, or (None, "") when its serial is not a
    unit's number (the station's golden unit, a trial run).

    The section is what makes two files of one unit two tests it needs BOTH of, not a test and
    its re-test: the letter after the number ("12B" -- a track or a cup; one or two letters, so
    "3P"/"3R" too) and the kinds of test named in the file (_FT_KINDS). A longer word after the
    number ("9Final", "12test") is a note, not a part."""
    text = _FT_LABEL_RE.sub("", str(serial) if serial is not None else "")
    m = _FT_SERIAL_RE.match(text.strip())
    if not m:
        return None, ""
    rest = m.group(3).strip(" -_")
    letter = rest.upper() if re.fullmatch(r"[A-Za-z]{1,2}", rest) else ""
    kinds = [name for name, rx in _FT_KINDS if rx.search(filename or "")]
    return m.group(1).upper() + m.group(2), " ".join(([letter] if letter else []) + kinds)


def ft_unit_and_kind(filename: str, serial) -> tuple:
    """(unit number, kind of test) of a final-test file, as the unit rule reads it -- for a screen
    that lists the tests and says which unit and which kind each one is. (None, "") when the
    serial is not a unit's number."""
    return _ft_shop_and_section(filename, serial)


def _ft_names(db, model: str):
    """(the model counted, the stored final-test names that belong to it). Final test files a
    lettered part under its model already; this also brings in the leading-zero spelling
    ("2475-08" beside "2475-8") and any final test filed under a lettered name."""
    from laser_trim_analyzer.database.models import FinalTestResult as DBFT

    base = model_of(model)
    with db.session() as s:
        stored = [n for (n,) in s.query(DBFT.model).filter(
            DBFT.model.like(f"{base.split('-')[0]}%")).distinct() if n]
    return base, sorted(n for n in stored if model_of(n) == base)


def _ft_unit_tests(db, model: Optional[str] = None, cutoff: Optional[datetime] = None):
    """Final tests grouped into units, then sections, then tests in the order they were made.

    Returns (units, left_out):
      units    = {(model, shop number, first test's time): {section: [(test_time, STATUS), ...]}}
      left_out = {"no_shop_number": n, "future_dated": n, "no_date": n} -- files in the window.

    The grade is the app's own (overall_status: the corrected per-point grade, CLAUDE.md), never
    the sheet's. A file dated more than a day ahead is not believed (core/activity.trusted_until).
    `cutoff` only spares loading history: a test at or after it can only chain to tests within
    FT_UNIT_GAP_DAYS before it, so nothing older can change which unit it belongs to or whether
    that unit began inside the window. The caller decides membership, on _first_seen.
    """
    from sqlalchemy import func
    from laser_trim_analyzer.core.activity import trusted_until
    from laser_trim_analyzer.database.models import FinalTestResult as DBFT

    horizon = trusted_until()
    family = None
    if model is not None:
        _counted, family = _ft_names(db, model)
    with db.session() as s:
        q = s.query(DBFT.model, DBFT.serial, DBFT.file_date, DBFT.test_date,
                    DBFT.overall_status, DBFT.id, DBFT.filename)
        if family is not None:
            q = q.filter(DBFT.model.in_(family))
        if cutoff is not None:
            since = (cutoff - timedelta(days=FT_UNIT_GAP_DAYS + 1)).replace(
                hour=0, minute=0, second=0, microsecond=0)
            q = q.filter(func.coalesce(DBFT.file_date, DBFT.test_date) >= since)
        rows = q.all() if family is None or family else []

    left_out = {"no_shop_number": 0, "future_dated": 0, "no_date": 0}
    by_shop: dict = {}
    for stored, serial, fdate, tdate, status, rid, fname in rows:
        if not stored:
            continue
        # The time in the file's name orders a day's tests; test_date carries one too.
        when = _attempt_time(fname, None, rid)[0]
        if when == datetime.min:
            when = tdate or fdate
        if when is None:
            left_out["no_date"] += 1
            continue
        in_window = cutoff is None or when >= cutoff
        if when > horizon:
            left_out["future_dated"] += in_window
            continue
        shop, section = _ft_shop_and_section(fname, serial)
        if shop is None:
            left_out["no_shop_number"] += in_window
            continue
        by_shop.setdefault((model_of(stored), shop), []).append(
            (when, rid, section, _status_name(status)))

    units: dict = {}
    for (mdl, shop), tests in by_shop.items():
        tests.sort(key=lambda t: (t[0], t[1]))
        sections: dict = {}
        first = previous = None
        for when, rid, section, status in tests:
            if previous is not None and (when.date() - previous.date()).days > FT_UNIT_GAP_DAYS:
                units[(mdl, shop, first)] = sections
                sections, first = {}, None
            if first is None:
                first = when
            sections.setdefault(section, []).append(((when, rid), status))
            previous = when
        units[(mdl, shop, first)] = sections
    return units, left_out


def compute_ft_unit_yield(db, cutoff: Optional[datetime], model: Optional[str] = None) -> dict:
    """Final-test yield per UNIT: units, sections and which files count are _ft_unit_tests.

    * first_pass_yield: the FIRST test of every kind the unit has was accepted.
    * final_yield:      the LAST test of every kind was accepted.
    * tests_per_section: 1.00 = no re-tests.  * retested_units: any kind tested more than once.
    * failed_units: units whose last tests did not all pass.
    * passed_then_failed_units: passed every first test, not every last one (fell_back_note).
    * no_shop_number_files / future_dated_files / no_date_files: files in the window left out.
    * counted_model: what `model` was counted as (its lettered parts and spellings under it).
    Cohort = units whose first test falls in the window. Yields in %, None with no units.
    """
    counted = model_of(model) if model is not None else None
    units, left_out = _ft_unit_tests(db, model=model, cutoff=cutoff)
    n = gradeable = first_ok = final_ok = retested = fell_back = tests_total = sections_total = 0
    for sections in units.values():
        if cutoff is not None and _first_seen(sections) < cutoff:
            continue
        n += 1
        o = _unit_outcome(sections)
        if o is None:
            continue
        gradeable += 1
        tests_total += o["attempts"]
        sections_total += o["sections"]
        retested += o["reworked"]
        first_ok += o["first_ok"]
        final_ok += o["final_ok"]
        fell_back += o["first_ok"] and not o["final_ok"]
    return {
        "units": n,
        "gradeable_units": gradeable,
        "first_pass_yield": (first_ok / gradeable * 100.0) if gradeable else None,
        "final_yield": (final_ok / gradeable * 100.0) if gradeable else None,
        "tests_per_section": (tests_total / sections_total) if sections_total else None,
        "retested_units": retested,
        "passed_then_failed_units": fell_back,
        "failed_units": gradeable - final_ok,
        "no_shop_number_files": left_out["no_shop_number"],
        "future_dated_files": left_out["future_dated"],
        "no_date_files": left_out["no_date"],
        "counted_model": counted,
    }


def ft_units_by_model(db, cutoff: Optional[datetime], until: Optional[datetime] = None) -> dict:
    """{model: {"units", "first_ok", "final_ok", "failed"}} for every model with a graded final
    test -- units first tested at or after `cutoff` (and before `until`, when given). One read of
    the table, for the lists and for the dollars lost at final test (failed units, not files)."""
    units, _left_out = _ft_unit_tests(db, cutoff=cutoff)
    out: dict = {}
    for (mdl, _shop, _first), sections in units.items():
        first = _first_seen(sections)
        if (cutoff is not None and first < cutoff) or (until is not None and first >= until):
            continue
        o = _unit_outcome(sections)
        if o is None:
            continue
        slot = out.setdefault(mdl, {"units": 0, "first_ok": 0, "final_ok": 0, "failed": 0})
        slot["units"] += 1
        slot["first_ok"] += o["first_ok"]
        slot["final_ok"] += o["final_ok"]
        slot["failed"] += not o["final_ok"]
    return out


def compute_ft_unit_yield_monthly(db, model: str) -> dict:
    """Per-month final-test unit cohorts: month of a unit's FIRST test ->
    {units, first_pass_yield, final_yield, tests_per_section, retested_units}."""
    units, _left_out = _ft_unit_tests(db, model=model)
    out: dict = {}
    for sections in units.values():
        o = _unit_outcome(sections)
        if o is None:
            continue
        b = out.setdefault(_first_seen(sections).strftime("%Y-%m"),
                           {"units": 0, "first_ok": 0, "final_ok": 0,
                            "tests": 0, "sections": 0, "retested": 0})
        b["units"] += 1
        b["tests"] += o["attempts"]
        b["sections"] += o["sections"]
        b["retested"] += o["reworked"]
        b["first_ok"] += o["first_ok"]
        b["final_ok"] += o["final_ok"]
    return {mo: {"units": b["units"],
                 "first_pass_yield": b["first_ok"] / b["units"] * 100.0,
                 "final_yield": b["final_ok"] / b["units"] * 100.0,
                 "tests_per_section": (b["tests"] / b["sections"]) if b["sections"] else None,
                 "retested_units": b["retested"]}
            for mo, b in out.items()}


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

