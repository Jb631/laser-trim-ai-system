"""A model's page as DATA: every list, measurement and figure the screen shows. No Qt in here, so
all of it is tested against a database without a window (tests/test_qt_model_data.py).

A MODEL is everything stored under its name and under its lettered tracks or cups
(core/model_names; core/yield_stats.stored_names): "8508" is 8508-A, -B, -C and -D at the laser and
"8508" at final test. The page shows the whole model, or ONE stored name alone when a part is
picked. Nothing here decides a rule: yield per unit is core/yield_stats at both stations, the
control charts are ml/spc, a reading left out is ml/drift_training's rule, the findings are the
findings engine's own rows and words.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from statistics import fmean, stdev
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from sqlalchemy import bindparam, text

from laser_trim_analyzer.core import yield_stats as ys
from laser_trim_analyzer.core.activity import trusted_until
from laser_trim_analyzer.core.model_names import HAND_TRIM_MODELS, split_part

logger = logging.getLogger(__name__)

LASER = {"A": "Laser 2 (DLTS)", "B": "Laser 1 (LTS)", "C": "Laser 3 (LTS3)"}   # the shop's numbers
FAILED = ("ERROR", "PROCESSING_FAILED")
PERIODS: Tuple[Tuple[str, Optional[int]], ...] = (
    ("All", None), ("12 months", 365), ("90 days", 90), ("30 days", 30))
HIST_BINS = 26


def _n(n: int, word: str) -> str:
    """"1 unit", "2 units", "1,204 tests"."""
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def when(value) -> Optional[datetime]:
    """A stored date as a datetime (raw SQL hands back text), or None."""
    if value is None or isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


class Loss(NamedTuple):
    """One model at one station (the Overview's Station by station): what it lost there, of what
    was checked (None for a return: nothing is checked, so there is no rate), and where it ranks
    among the models by count lost (1 = lost the most; None = lost nothing)."""
    lost: int
    checked: Optional[int]
    rank: Optional[int]

    @property
    def rate(self) -> Optional[float]:
        return 100.0 * self.lost / self.checked if self.checked else None

    @property
    def rate_words(self) -> Optional[str]:
        """The rate as the list says it: whole per cent, and "<1%" for a loss under one per cent --
        never "0%" for a model that lost something. None when nothing was checked."""
        rate = self.rate
        if rate is None:
            return None
        return ("<1" if self.lost and rate < 1 else f"{rate:.0f}") + "%"

    @property
    def worst(self) -> bool:
        """One of the LOSS_WORST models that lose the most at this station (drawn red)."""
        return self.rank is not None and self.rank <= LOSS_WORST


LOSS_WORST = 3


@dataclass(frozen=True)
class Col:
    title: str
    kind: str = "text"            # text date int num pct flag status cell loss
    dec: Optional[int] = None

    @property
    def numeric(self) -> bool:
        return self.kind in ("int", "num", "pct")

    @property
    def right(self) -> bool:
        return self.numeric or self.kind in ("cell", "loss")

    def show(self, v) -> str:
        if v is None or v == "":
            return "—" if self.numeric or self.kind in ("flag", "date", "loss") else ""
        if self.kind == "loss":
            if v.checked is None:
                return f"{v.lost:,} units"
            words = v.rate_words
            return f"{v.lost:,} of {v.checked:,}" + (f" · {words}" if words else "")
        if self.kind == "date":
            return v.strftime("%Y-%m-%d")
        if self.kind == "flag":
            return "yes" if v else "no"
        if self.kind == "int":
            return f"{int(v):,}"
        if self.kind == "pct":
            return f"{v:.{1 if self.dec is None else self.dec}f}"
        if self.kind == "num":
            return f"{v:,.{3 if self.dec is None else self.dec}f}"
        return str(v)


@dataclass
class Sheet:
    """One list of the page: the rows of the export's sheet of the same name, and more columns."""
    key: str
    title: str
    cols: List[Col]
    rows: List[list]
    date_col: Optional[int] = None
    counts_col: Optional[int] = None        # the column that says whether a row counts in yield
    record: Dict[int, Any] = field(default_factory=dict)     # id(row) -> what opens its chart

    def col(self, title: str) -> int:
        return next(i for i, c in enumerate(self.cols) if c.title == title)

    def in_period(self, cutoff: Optional[datetime]) -> List[list]:
        if cutoff is None or self.date_col is None:
            return list(self.rows)
        k = self.date_col
        return [r for r in self.rows if r[k] is not None and r[k] >= cutoff]


# station, name, where it is stored, column, the app's metric name (its impossible-reading rule),
# decimals, unit, (sheet, column title) holding its readings
MEASURES = (
    ("As received", "Untrimmed resistance", "track", "untrimmed_resistance", "untrimmed_resistance", 1, " Ω",
     ("units", "Untrimmed resistance")),
    ("As received", "Untrimmed error max", "track", "untrimmed_error_max", "untrimmed_error_max", 4, "",
     ("units", "Untrimmed error max")),
    ("After trim", "Trimmed resistance", "track", "trimmed_resistance", "trimmed_resistance", 1, " Ω",
     ("units", "Trimmed resistance")),
    ("After trim", "Resistance change %", "track", "resistance_change_percent", "resistance_change_percent", 2, "",
     ("units", "Resistance change %")),
    ("After trim", "Electrical angle", "track", "measured_electrical_angle", "measured_electrical_angle", 2, "°",
     ("units", "Electrical angle")),
    ("After trim", "Linearity error", "track", "final_linearity_error_shifted", "linearity_error", 4, "",
     ("units", "Linearity error")),
    ("After trim", "Trim passes", "track", "trim_pass_count", "trim_pass_count", 2, "",
     ("units", "Trim passes")),
    ("Final test", "Linearity error", "ft", "linearity_error", None, 4, "", ("final_test", "Linearity error")),
    ("Final test", "Worst deviation", "ft", "max_deviation", None, 4, "", ("final_test", "Worst deviation")),
    ("Smoothness", "Max smoothness", "sm", "max_smoothness_value", None, 4, "", ("smoothness", "Max smoothness")),
)


@dataclass
class Measure:
    station: str
    name: str
    dec: int
    unit: str
    where: Tuple[str, str]                                   # (sheet key, column title) of its readings
    kept: List[Tuple[datetime, float]] = field(default_factory=list)
    left: Dict[str, int] = field(default_factory=dict)       # why readings were left out -> how many
    series: Any = None                                       # ml/spc.SpcSeries, or None
    limits: List[Tuple[float, str]] = field(default_factory=list)   # [(value, "spec min"), (value, "spec max")]
    spec_text: str = ""

    @property
    def unit_note(self) -> str:
        return {" Ω": " (ohms)", "°": " (deg)"}.get(self.unit, "")

    def fmt(self, v: float) -> str:
        return f"{v:,.{self.dec}f}"

    def values(self, cutoff: Optional[datetime]) -> List[float]:
        return [v for d, v in self.kept if cutoff is None or d >= cutoff]

    def summary(self, cutoff: Optional[datetime]) -> dict:
        """The measurement's line for a period: how many readings, mean, spread, against its spec
        and its own control chart. Every figure is a string as the screen shows it; "" = none."""
        vals = self.values(cutoff)
        n = len(vals)
        mean = fmean(vals) if n else None
        sd = stdev(vals) if n > 1 else None
        outside = ppk = ""
        if n and len(self.limits) == 2:
            lo, hi = self.limits[0][0], self.limits[1][0]
            outside = f"{100 * sum(1 for v in vals if v < lo or v > hi) / n:.1f}"
            if sd:
                ppk = f"{min(hi - mean, mean - lo) / (3 * sd):.2f}"
        s, control, latest, out_lots, lots = self.series, "", "", None, 0
        if s is not None and s.points:
            lots = len(s.points)
            if s.judged:
                out_lots = sum(1 for pt in s.points if pt.ooc)
                control = (f"all {lots} recent lots inside limits" if not out_lots
                           else f"{out_lots} of {lots} recent lots outside limits")
            else:
                control = f"not judged: {lots} lots, needs 8"
            latest = self.fmt(s.points[-1].value)
        return {"n": n, "mean": self.fmt(mean) if n else "", "sd": self.fmt(sd) if sd is not None else "",
                "lowest": self.fmt(min(vals)) if n else "", "highest": self.fmt(max(vals)) if n else "",
                "outside": outside, "ppk": ppk, "control": control, "latest": latest,
                "lots": lots, "lots_out": out_lots,
                "left": ", ".join(f"{k:,} {why}" for why, k in sorted(self.left.items()))}

    def spread(self, cutoff: Optional[datetime]) -> Optional[dict]:
        """Where the period's readings fall: HIST_BINS bars over the middle 96%, widened to show a
        spec limit that is near. None with too few readings to draw. The end bars hold the rest."""
        vals = sorted(self.values(cutoff))
        if len(vals) < 8:
            return None
        lo, hi = vals[int(0.02 * (len(vals) - 1))], vals[int(0.98 * (len(vals) - 1))]
        span = (hi - lo) or abs(hi) or 1.0
        for v, _name in self.limits:
            if lo - 2 * span <= v <= hi + 2 * span:
                lo, hi = min(lo, v), max(hi, v)
        pad = 0.06 * ((hi - lo) or 1.0)
        lo, hi = lo - pad, hi + pad
        bins = [0] * HIST_BINS
        for v in vals:
            bins[min(HIST_BINS - 1, max(0, int((v - lo) / (hi - lo) * HIST_BINS)))] += 1
        return {"lo": lo, "hi": hi, "bins": bins, "n": len(vals),
                "below": sum(1 for v in vals if v < lo), "above": sum(1 for v in vals if v > hi)}


def finding_worth(group_key: str, row) -> str:
    """A finding's size in the findings page's own words (findings/presentation.value_text), with
    its unit said: "~120 tracks a year", never a bare 120."""
    from laser_trim_analyzer.findings import presentation as P
    worth = P.value_text(group_key, row.value, row.findings)
    if worth != "—" and not worth[-1].isalpha():
        worth += {"yield": " tracks a year", "history": " points", "laser_time": " tracks",
                  "check": " tracks"}.get(group_key, "")
    return worth


def _expanding(sql: str, params: dict):
    stmt = text(sql)
    lists = [k for k, v in params.items() if isinstance(v, (list, tuple))]
    return stmt.bindparams(*[bindparam(k, expanding=True) for k in lists]) if lists else stmt


def newest_trim_day(db, now: Optional[datetime] = None) -> Optional[datetime]:
    """The newest graded, believed, not-suspect trim file in the database: the clock every period
    on these screens counts back from."""
    with db.session() as s:
        v = s.execute(text(
            "SELECT MAX(file_date) FROM analysis_results WHERE overall_status IN ('PASS','WARNING','FAIL') "
            "AND model IS NOT NULL AND (data_quality IS NULL OR data_quality != 'suspect') "
            "AND file_date <= :h"), {"h": trusted_until(now).strftime("%Y-%m-%d %H:%M:%S.%f")}).scalar()
    return when(v)


def period_cutoff(newest: Optional[datetime], days: Optional[int]) -> Optional[datetime]:
    """The first moment of a period of `days` calendar days ending on the newest file's day."""
    if days is None or newest is None:
        return None
    return (newest - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)


def all_models(db) -> List[Tuple[str, int]]:
    """[(model, files on record)], busiest first: every model with a trim file, a final test or a
    smoothness test, its lettered tracks and cups counted under it."""
    counts: Dict[str, int] = {}
    with db.session() as s:
        for table in ("analysis_results", "final_test_results", "smoothness_results"):
            for name, n in s.execute(text(
                    f"SELECT model, COUNT(*) FROM {table} WHERE model IS NOT NULL AND model != '' GROUP BY model")):
                counts[ys.model_of(name)] = counts.get(ys.model_of(name), 0) + int(n)
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


LOGS_TITLE = "Inspections, MRB and returns"      # core/quality_logs.MODEL_TABLE_TITLE


class ModelData:
    """Everything one model's page shows. `part` = one stored name (a track or a cup) to show
    alone; None = the whole model."""

    def __init__(self, db, model: str, part: Optional[str] = None, now: Optional[datetime] = None):
        self.db = db
        self.horizon = trusted_until(now)
        self.newest = newest_trim_day(db, now) or (now or datetime.now())
        names = ys.stored_names(db, ys.model_of(model))
        self.model: str = names["model"]
        self.stored = names
        self.part: Optional[str] = part if part in names["trim"] and len(names["trim"]) > 1 else None
        self.trim_names: List[str] = [self.part] if self.part else list(names["trim"])
        self.ft_names: List[str] = list(names["final_test"])
        self.smooth_names: List[str] = [
            n for n in names["smoothness"]
            if self.part is None or split_part(n)[1] in (None, split_part(self.part)[1])]
        self.hand_trim = self.model in HAND_TRIM_MODELS
        self.failed: Dict[str, str] = {}                 # part of the page -> why it could not load
        self.sheets: Dict[str, Sheet] = {}
        self.measures: List[Measure] = []
        self.findings: List[dict] = []
        self.findings_note = ""
        for name, step in (("unit history", self._load_units), ("final tests", self._load_final_tests),
                           ("smoothness", self._load_smoothness), ("month by month", self._load_months),
                           ("measurements", self._load_measures), ("findings", self._load_findings),
                           ("inspections and returns", self._load_logs)):
            try:
                step()
            except Exception as exc:             # a failed part is NAMED, never an empty list
                logger.exception("model page: %s failed for %s", name, self.model)
                self.failed[name] = f"{type(exc).__name__}: {exc}"
        for key, title in (("units", "Unit history"), ("final_test", "Final test units"),
                           ("smoothness", "Smoothness tests"), ("months", "Month by month"),
                           ("findings", "What the data says"), ("logs", LOGS_TITLE)):
            self.sheets.setdefault(key, Sheet(key, title, [], []))

    # ---- reading ---------------------------------------------------------------------------
    def _q(self, sql: str, **params):
        with self.db.session() as s:
            return s.execute(_expanding(sql, params), params).fetchall()

    @property
    def _hz(self) -> str:
        return self.horizon.strftime("%Y-%m-%d %H:%M:%S.%f")

    @property
    def part_choices(self) -> List[str]:
        """The stored names a part can be picked from; [] when the model is stored under one."""
        return list(self.stored["trim"]) if len(self.stored["trim"]) > 1 else []

    def cutoff(self, days: Optional[int]) -> Optional[datetime]:
        return period_cutoff(self.newest, days)

    # ---- the lists -------------------------------------------------------------------------
    def _load_units(self) -> None:
        """The export's 'Unit history' sheet: one row per trim file / track, the same columns in
        the same order -- plus whether the file counts in yield (and why not), WHICH UNIT it is by
        the yield's own rule (core/yield_stats.trim_unit_key: name, shop number, day), which stored
        name it came from when the model has several, and where the file is. The units behind the
        trim figure are the distinct "Unit" of the rows that count."""
        ft: Dict[int, tuple] = {}
        for tid, st, fd, conf in self._q(
                "SELECT linked_trim_id, overall_status, file_date, match_confidence FROM final_test_results "
                "WHERE model IN :names AND linked_trim_id IS NOT NULL", names=self.ft_names):
            d, prev = when(fd), ft.get(tid)
            if prev is None or prev[1] is None or (d is not None and d > prev[1]):
                ft[tid] = (st, d, conf)
        several = len(self.trim_names) > 1
        cols = [Col("Serial"), Col("Date", "date"), Col("Status", "status"), Col("Counts in yield"),
                Col("Unit"), Col("Laser"), Col("Track"),
                Col("Sigma gradient", "num", 5), Col("Untrimmed sigma", "num", 5),
                Col("Linearity error", "num", 4), Col("Untrimmed error max", "num", 4),
                Col("Untrimmed resistance", "num", 1), Col("Trimmed resistance", "num", 1),
                Col("Resistance change %", "pct", 2), Col("Electrical angle", "num", 2),
                Col("Trim passes", "int"), Col("Composite risk", "num", 3),
                Col("Sigma pass", "flag"), Col("Linearity pass", "flag"),
                Col("Sigma threshold", "num", 5), Col("Linearity spec", "num", 4),
                Col("Fail points", "int"), Col("Optimal offset", "num", 4),
                Col("Trim improvement %", "pct", 1), Col("FT result", "status"), Col("FT date", "date"),
                Col("FT match %", "int"), Col("Filename"), Col("File path")]
        if several:
            cols.insert(1, Col("Stored name"))
        sheet = Sheet("units", "Unit history", cols, [], date_col=2 if several else 1,
                      counts_col=4 if several else 3)
        for r in self._q(
                "SELECT a.id, a.serial, a.file_date, a.overall_status, a.system, t.track_id,"
                " t.sigma_gradient, t.untrimmed_sigma_gradient, t.final_linearity_error_shifted,"
                " t.untrimmed_error_max, t.untrimmed_resistance, t.trimmed_resistance,"
                " t.resistance_change_percent, t.measured_electrical_angle, t.trim_pass_count,"
                " t.composite_trim_risk_score, t.sigma_pass, t.linearity_pass, t.sigma_threshold,"
                " t.linearity_spec, t.linearity_fail_points, t.optimal_offset, t.trim_improvement_percent,"
                " a.filename, a.data_quality, a.file_path, a.unit_id, a.model,"
                " COALESCE(NULLIF(TRIM(a.error_reason), ''), NULLIF(TRIM(t.linearity_spec_warning), ''),"
                " NULLIF(TRIM(t.anomaly_reason), '')) "
                "FROM analysis_results a LEFT JOIN track_results t ON t.analysis_id = a.id "
                "WHERE a.model IN :names ORDER BY a.file_date DESC, a.id DESC", names=self.trim_names):
            d, status = when(r[2]), r[3]
            failed = status in FAILED
            if d is not None and d > self.horizon:
                counts = "no: dated in the future"
            elif failed:      # and why, when the database knows (the older rows: their track's words)
                counts = "no: failed to read" + (f" — {r[28]}" if r[28] else "")
            elif r[24] == "suspect":
                counts = "no: suspect reading"
            elif status == "UNTRIMMED":
                counts = "no: never cut"
            elif not r[26]:
                counts = "no: no shop number"
            else:
                counts = "yes"
            m = [None] * 17 if failed else list(r[6:23])     # a file that failed to read holds no readings
            f = ft.get(r[0])
            unit = " · ".join(ys.trim_unit_key(r[27], r[26])[1].rsplit("/", 2)) if r[26] else None
            row = [r[1], d, status, counts, unit, LASER.get(r[4], r[4]), r[5], *m[:10],
                   None if m[10] is None else bool(m[10]), None if m[11] is None else bool(m[11]),
                   *m[12:17],
                   f[0] if f else None, f[1] if f else None,
                   round(f[2] * 100) if f and f[2] is not None else None, r[23], r[25]]
            if several:
                row.insert(1, r[27])
            sheet.rows.append(row)
            sheet.record[id(row)] = {"kind": "trim", "analysis_id": r[0], "track_id": r[5],
                                     "serial": r[1], "model": r[27], "date": d}
        self.sheets["units"] = sheet

    def _load_final_tests(self) -> None:
        """Every final test: the export's five columns, then which unit and which kind of test it
        is (core/yield_stats), and the measurements the export never showed."""
        cols = [Col("Serial"), Col("Test date", "date"), Col("Result", "status"),
                Col("Unit"), Col("Kind of test"),
                Col("Linked to trim record", "flag"), Col("Match %", "int"),
                Col("Linearity error", "num", 4), Col("Linearity spec", "num", 4),
                Col("Fail points", "int"), Col("Worst deviation", "num", 4),
                Col("Worst position", "num", 2), Col("Optimal offset", "num", 4),
                Col("Station's own verdict"), Col("Electrical angle pass", "flag"),
                Col("Days since trim", "int"), Col("Filename"), Col("File path")]
        sheet = Sheet("final_test", "Final test units", cols, [], date_col=1)
        for r in self._q(
                "SELECT f.serial, f.file_date, f.overall_status, f.linked_trim_id, f.match_confidence,"
                " t.linearity_error, t.linearity_spec, t.linearity_fail_points, t.max_deviation,"
                " t.max_deviation_position, t.optimal_offset, f.station_linearity_pass,"
                " f.electrical_angle_pass, f.days_since_trim, f.filename, f.file_path, f.id, f.test_date "
                "FROM final_test_results f LEFT JOIN final_test_tracks t ON t.final_test_id = f.id "
                "WHERE f.model IN :names ORDER BY f.file_date DESC, f.id DESC", names=self.ft_names):
            unit, kind = ys.ft_unit_and_kind(r[14], r[0])
            station = None if r[11] is None else ("PASSED" if r[11] else "FAILED")
            row = [r[0], when(r[1]) or when(r[17]), r[2], unit or "not a unit's number", kind or "standard",
                   r[3] is not None, round(r[4] * 100) if r[4] is not None else None,
                   r[5], r[6], r[7], r[8], r[9], r[10], station,
                   None if r[12] is None else bool(r[12]), r[13], r[14], r[15]]
            sheet.rows.append(row)
            sheet.record[id(row)] = {"kind": "final_test", "final_test_id": r[16], "serial": r[0],
                                     "model": self.model, "date": row[1]}
        self.sheets["final_test"] = sheet

    def _load_logs(self) -> None:
        """Every quality-log row counted under this model (core/quality_logs, read in on Process new
        files), newest first: its inspection rejects, its MRB scrap and rework, its returns, its
        element turnbacks -- core/quality_logs.model_table, the export's sheet of the same name."""
        from laser_trim_analyzer.core import quality_logs as QL
        _titles, rows = QL.model_table(self.db, self.model)
        for r in rows:
            r[0] = when(r[0])
        self.sheets["logs"] = Sheet("logs", LOGS_TITLE, [Col(t, k) for t, k in QL.MODEL_TABLE], rows, date_col=0)

    def _load_smoothness(self) -> None:
        cols = [Col("Serial"), Col("Date", "date"), Col("Result", "status"),
                Col("Max smoothness", "num", 4), Col("Average smoothness", "num", 4),
                Col("Spec", "num", 4), Col("Pass", "flag"), Col("Linked to trim record", "flag"),
                Col("Days since trim", "int"), Col("Filename"), Col("File path")]
        rows = [[r[0], when(r[1]), r[2], r[3], r[4], r[5], None if r[6] is None else bool(r[6]),
                 r[7] is not None, r[8], r[9], r[10]]
                for r in self._q(
                    "SELECT serial, file_date, overall_status, max_smoothness_value, avg_smoothness_value,"
                    " smoothness_spec, smoothness_pass, linked_trim_id, days_since_trim, filename, file_path "
                    "FROM smoothness_results WHERE model IN :names ORDER BY file_date DESC, id DESC",
                    names=self.smooth_names)]
        self.sheets["smoothness"] = Sheet("smoothness", "Smoothness tests", cols, rows, date_col=1)

    def _load_months(self) -> None:
        """Month by month, UNITS first -- the export's Monthly summary, with the same unit rule at
        both stations (core/yield_stats) and every file count called files."""
        cols = [Col("Month", "date"), Col("Units trimmed", "int"), Col("Trim first-pass yield %", "pct"),
                Col("Trim final yield %", "pct"), Col("Units reworked at trim", "int"),
                Col("Units final-tested", "int"), Col("Final test first-pass yield %", "pct"),
                Col("Final test final yield %", "pct"), Col("Units re-tested", "int"),
                Col("Trim files", "int"), Col("Mean linearity error", "num", 4),
                Col("Mean untrimmed resistance", "num", 1), Col("Mean trimmed resistance", "num", 1),
                Col("Mean resistance change %", "pct", 2), Col("Final-test files", "int"),
                Col("Smoothness tests", "int"), Col("Smoothness passed %", "pct")]
        trim = ys.compute_unit_yield_monthly(self.db, self.part or self.model)
        ft = ys.compute_ft_unit_yield_monthly(self.db, self.model)
        files = dict(tuple(r) for r in self._q(
            "SELECT strftime('%Y-%m', file_date), COUNT(*) FROM analysis_results WHERE model IN :names "
            "AND overall_status != 'UNTRIMMED' AND file_date <= :hz GROUP BY 1", names=self.trim_names, hz=self._hz))
        means = {r[0]: tuple(r[1:]) for r in self._q(
            "SELECT strftime('%Y-%m', a.file_date), AVG(t.final_linearity_error_shifted),"
            " AVG(t.untrimmed_resistance), AVG(t.trimmed_resistance), AVG(t.resistance_change_percent) "
            "FROM analysis_results a JOIN track_results t ON t.analysis_id = a.id WHERE a.model IN :names "
            "AND a.overall_status NOT IN ('ERROR','PROCESSING_FAILED') "
            "AND (a.data_quality IS NULL OR a.data_quality != 'suspect') AND a.file_date <= :hz GROUP BY 1",
            names=self.trim_names, hz=self._hz)}
        ft_files: Dict[str, int] = {}
        fts = self.sheets.get("final_test")
        for r in (fts.rows if fts else []):
            if r[1] is not None and r[1] <= self.horizon:
                ft_files[r[1].strftime("%Y-%m")] = ft_files.get(r[1].strftime("%Y-%m"), 0) + 1
        smm = {r[0]: tuple(r[1:]) for r in self._q(
            "SELECT strftime('%Y-%m', file_date), COUNT(*), 100.0 * SUM(smoothness_pass = 1) / COUNT(*) "
            "FROM smoothness_results WHERE model IN :names AND file_date <= :hz GROUP BY 1",
            names=self.smooth_names, hz=self._hz)}
        rows = []
        for mo in sorted(set(files) | set(means) | set(ft_files) | set(smm) | set(trim) | set(ft), reverse=True):
            if not mo:
                continue
            u, f = trim.get(mo, {}), ft.get(mo, {})
            mm, s = means.get(mo, (None,) * 4), smm.get(mo, (None, None))
            rows.append([datetime.strptime(mo, "%Y-%m"), u.get("units"), u.get("first_pass_yield"),
                         u.get("final_yield"), u.get("rework_units"), f.get("units"),
                         f.get("first_pass_yield"), f.get("final_yield"), f.get("retested_units"),
                         files.get(mo), *mm, ft_files.get(mo), *s])
        self.sheets["months"] = Sheet("months", "Month by month", cols, rows, date_col=0)

    # ---- every measurement, station by station ------------------------------------------------
    def _samples(self, source: str, column: str):
        """[(date, value, data_quality, untrimmed R, trimmed R)], oldest first -- the app's own
        sample rule (ml/drift_training): never a file that failed to read, never one dated ahead."""
        if source == "track":
            rows = self._q(
                f"SELECT a.file_date, t.{column}, a.data_quality, t.untrimmed_resistance, t.trimmed_resistance "
                "FROM analysis_results a JOIN track_results t ON t.analysis_id = a.id "
                f"WHERE a.model IN :names AND t.{column} IS NOT NULL "
                "AND a.overall_status NOT IN ('ERROR','PROCESSING_FAILED') AND a.file_date <= :hz ORDER BY 1",
                names=self.trim_names, hz=self._hz)
        elif source == "ft":
            rows = self._q(
                f"SELECT COALESCE(f.test_date, f.file_date), t.{column}, NULL, NULL, NULL "
                "FROM final_test_results f JOIN final_test_tracks t ON t.final_test_id = f.id "
                f"WHERE f.model IN :names AND t.{column} IS NOT NULL "
                "AND COALESCE(f.test_date, f.file_date) > '2000-01-01' "
                "AND COALESCE(f.test_date, f.file_date) <= :hz ORDER BY 1", names=self.ft_names, hz=self._hz)
        else:
            rows = self._q(
                f"SELECT file_date, {column}, NULL, NULL, NULL FROM smoothness_results "
                f"WHERE model IN :names AND {column} IS NOT NULL AND file_date <= :hz ORDER BY 1",
                names=self.smooth_names, hz=self._hz)
        return [(when(r[0]), float(r[1]), r[2], r[3], r[4]) for r in rows if when(r[0])]

    def _spec(self) -> Optional[tuple]:
        """(R min, R max, angle, angle tolerance) on file for the names shown -- None when they
        have none, or when the stored names of the model do not share one."""
        found = {tuple(r) for r in self._q(
            "SELECT total_resistance_min, total_resistance_max, electrical_angle, electrical_angle_tol "
            "FROM model_specs WHERE model IN :names", names=sorted(set(self.trim_names) | {self.model}))}
        found = {f for f in found if any(v is not None for v in f)}
        if len(found) == 1:
            return next(iter(found))
        return None if not found else ()

    def _load_measures(self) -> None:
        from laser_trim_analyzer.ml.drift_training import _left_out_reason
        from laser_trim_analyzer.ml.spc import build_continuous_series, series_anchor
        spec = self._spec()
        differs = spec == ()
        spec = spec or (None,) * 4
        for station, name, source, column, metric, dec, unit, where in MEASURES:
            m = Measure(station, name, dec, unit, where)
            for d, v, dq, ru, rt in self._samples(source, column):
                why = _left_out_reason(metric or column, v, dq, ru, rt)
                if why:
                    m.left[why] = m.left.get(why, 0) + 1
                else:
                    m.kept.append((d, v))
            if m.kept:
                try:
                    m.series = build_continuous_series(
                        self.model, metric or column, m.kept,
                        anchor=series_anchor(self.db, (d for d, _v in m.kept)))
                except Exception:
                    logger.exception("model page: control chart failed for %s %s", self.model, name)
            if column in ("trimmed_resistance", "measured_electrical_angle") and differs:
                m.spec_text = "differs between this model's stored names: pick one"
            elif column == "trimmed_resistance" and spec[0] is not None and spec[1] is not None:
                mid = sorted(v for _d, v in m.kept)[len(m.kept) // 2] if m.kept else None
                if mid is not None and (spec[1] < mid / 20 or spec[0] > mid * 20):
                    m.spec_text = f"{spec[0]:g} to {spec[1]:g} on file: not the readings' unit"
                else:
                    m.limits = [(spec[0], "spec min"), (spec[1], "spec max")]
                    m.spec_text = f"{spec[0]:,.0f} to {spec[1]:,.0f}"
            elif column == "measured_electrical_angle" and spec[2] is not None:
                if spec[3]:
                    m.limits = [(spec[2] - spec[3], "spec min"), (spec[2] + spec[3], "spec max")]
                    m.spec_text = f"{spec[2]:g} ± {spec[3]:g}"
                else:
                    m.spec_text = f"{spec[2]:g} on file, with no tolerance"
            elif column in ("final_linearity_error_shifted", "linearity_error", "max_deviation"):
                m.spec_text = "graded point by point"
            elif column == "max_smoothness_value":
                m.spec_text = "each test carries its own"
            self.measures.append(m)

    # ---- what the app has learned about this model: its own findings, in its own words -----------
    def _load_findings(self) -> None:
        from laser_trim_analyzer.database.manager import DatabaseManager
        from laser_trim_analyzer.findings import presentation as P
        found: List[dict] = []
        for name in sorted(set(self.trim_names) | ({self.model} if self.part is None else set())):
            found += DatabaseManager.get_process_findings(self.db, name)
        newest = max((str(f.get("computed_at") or "")[:10] for f in found), default="")
        self.findings_note = (f"{len(found)} findings on file for {self.part or self.model}, last worked out {newest}."
                              if found else f"No findings on file for {self.part or self.model}.")
        for g in P.arrange(found, include_empty=False):
            for r in g.rows:
                worth = finding_worth(g.spec.key, r)
                tags = list(r.tags)                     # the app marks advice from a retired setup
                if any((f.get("evidence") or {}).get("superseded") for f in r.findings):
                    tags.append("from a setup no longer run")
                self.findings.append({"kind": g.spec.title, "key": g.spec.key, "meaning": g.spec.meaning,
                                      "statement": r.statement, "worth": worth, "tags": tags,
                                      "when": (r.when or "")[:10], "findings": list(r.findings)})
        cols = [Col("Kind"), Col("What the data says"), Col("Worth"), Col("Notes"), Col("What to change"),
                Col("How soon it shows"), Col("In full")]
        rows = []
        for f in self.findings:
            f0 = f["findings"][0] if f["findings"] else {}
            rows.append([f["kind"], f["statement"], f["worth"], ", ".join(f["tags"]),
                         str(f0.get("lever_label") or ""), str(f0.get("lead_time") or ""),
                         str(f0.get("summary") or "")])
        self.sheets["findings"] = Sheet("findings", "What the data says", cols, rows)

    def summary_sheet(self, cutoff: Optional[datetime]) -> Sheet:
        """Every measurement's line for the period, as a list: what a yield report quotes."""
        cols = [Col("Station"), Col("Measurement"), Col("Readings", "int"), Col("Mean", "cell"),
                Col("Std dev", "cell"), Col("Lowest", "cell"), Col("Highest", "cell"), Col("Spec"),
                Col("% outside spec", "cell"), Col("Ppk", "cell"), Col("Latest lot", "cell"),
                Col("Recent lots against their own limits"), Col("Readings left out")]
        rows = []
        for m in self.measures:
            s = m.summary(cutoff)
            rows.append([m.station, m.name + m.unit_note, s["n"], s["mean"], s["sd"], s["lowest"], s["highest"],
                         m.spec_text, s["outside"], s["ppk"], s["latest"], s["control"], s["left"]])
        return Sheet("summary", "Summary of every measurement", cols, rows)

    # ---- the four stations, for a period ----------------------------------------------------------
    def tiles(self, cutoff: Optional[datetime]) -> Dict[str, dict]:
        """{"recv" | "trim" | "ft" | "sm": {"big", "unit", "word", "small"}} -- each station's
        headline for the period and the line under it. A figure that could not be worked out says
        so; it is never a zero."""
        since = "0000" if cutoff is None else cutoff.strftime("%Y-%m-%d %H:%M:%S.%f")
        out: Dict[str, dict] = {}

        def tile(key, step):
            try:
                out[key] = step()
            except Exception as exc:
                logger.exception("model page: the %s tile failed for %s", key, self.model)
                out[key] = {"big": "—", "unit": "", "word": "", "small": f"could not be worked out ({type(exc).__name__})"}

        def recv():
            n_unt = self._q("SELECT COUNT(*) FROM analysis_results WHERE model IN :names AND overall_status = "
                            "'UNTRIMMED' AND file_date >= :since AND file_date <= :hz",
                            names=self.trim_names, since=since, hz=self._hz)[0][0]
            n_pre = self._q(
                "SELECT COUNT(t.untrimmed_error_max) FROM analysis_results a JOIN track_results t "
                "ON t.analysis_id = a.id WHERE a.model IN :names AND a.overall_status NOT IN "
                "('ERROR','PROCESSING_FAILED') AND (a.data_quality IS NULL OR a.data_quality != 'suspect') "
                "AND a.file_date >= :since AND a.file_date <= :hz",
                names=self.trim_names, since=since, hz=self._hz)[0][0]
            return {"big": f"{n_pre or 0:,}", "unit": "", "word": "tracks",
                    "small": f"measured before the first cut · {_n(n_unt, 'file')} with no cut at all"}

        def trim():
            u = ys.compute_unit_yield(self.db, cutoff, model=self.part or self.model)
            if not u["gradeable_units"]:
                return {"big": "—", "unit": "", "word": "", "small": "no trimmed units in this period"}
            bits = [_n(u["gradeable_units"], "unit"), f"first-pass {u['first_pass_yield']:.1f}%",
                    f"{u['rework_units']:,} re-trimmed"]
            back = ys.fell_back_note(u, "re-trim")       # why first-pass can sit above final
            if back:
                bits.append(back)
            left = ys.left_out_note(u)
            if left:
                bits.append(left)
            whole = ys.counted_as_note(self.part, u) if self.part else ""
            if whole:
                bits.append(whole)
            elif self.part:
                bits.append(f"{self.part} alone")
            elif len(self.trim_names) > 1:
                bits.append(f"{len(self.trim_names)} stored names" + (
                    ": one unit needs every track" if self.model in ys.TRACKS_ON_ONE_ELEMENT else ""))
            return {"big": f"{u['final_yield']:.1f}", "unit": "%", "word": "final yield", "small": " · ".join(bits)}

        def ft():
            f = ys.compute_ft_unit_yield(self.db, cutoff, model=self.model)
            tests = [r for r in self.sheets["final_test"].in_period(cutoff)
                     if r[1] is not None and r[1] <= self.horizon]
            if not f["gradeable_units"]:
                return {"big": "—", "unit": "", "word": "",
                        "small": ("no final tests in this period" if not tests
                                  else f"{len(tests):,} tests, none with a unit's number")}
            linked = sum(1 for r in tests if r[5])
            bits = [_n(f["gradeable_units"], "unit"), f"first-pass {f['first_pass_yield']:.1f}%",
                    f"{f['retested_units']:,} re-tested", f"{_n(len(tests), 'test')}, {linked:,} matched to a trim file"]
            back = ys.fell_back_note(f, "re-test")
            if back:
                bits.insert(3, back)                     # beside "re-tested"
            if f["no_shop_number_files"]:
                bits.append(f"{_n(f['no_shop_number_files'], 'file')} with no unit number left out")
            if f["future_dated_files"]:
                bits.append(f"{f['future_dated_files']:,} future-dated left out")
            if self.part:
                bits.append(f"the whole of {self.model}: a unit needs every test")
            return {"big": f"{f['final_yield']:.1f}", "unit": "%", "word": "final yield", "small": " · ".join(bits)}

        def sm():
            rows = [r for r in self.sheets["smoothness"].in_period(cutoff) if r[1] is not None and r[1] <= self.horizon]
            judged = [r for r in rows if r[6] is not None]
            if not rows:
                return {"big": "—", "unit": "", "word": "", "small": "no smoothness tests in this period"}
            if not judged:
                return {"big": "—", "unit": "", "word": "", "small": f"{len(rows):,} tests, none with a verdict"}
            return {"big": f"{100 * sum(1 for r in judged if r[6]) / len(judged):.1f}", "unit": "%", "word": "passed",
                    "small": f"{len(rows):,} tests"}

        for key, step in (("recv", recv), ("trim", trim), ("ft", ft), ("sm", sm)):
            tile(key, step)
        return out

    def month_bars(self, months: int = 12) -> List[list]:
        """The last `months` months on record (oldest first) of the month-by-month list, for the
        small bars on each station's tile."""
        rows = sorted((r for r in self.sheets["months"].rows if r[0] is not None), key=lambda r: r[0])
        return [r for r in rows if r[0] >= self.newest - timedelta(days=366)][-months:]
