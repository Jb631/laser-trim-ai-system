"""The plant's page as DATA: where the loss is, station by station, model by model and month by
month. No Qt.

Nothing here is a rule of its own. Units and yields at both stations are core/yield_stats (the one
unit rule: a lettered track or cup is counted under its model, a unit passes final test only when
every test it needs passes). The dollars are core/cost_priorities.lost_at_final_test: each failed
UNIT once (James, 2026-12-17), over the page's own period -- so a row's dollars are its own
"Units failed at final test" x the model's price x the cost ratio, and can be checked by hand.

The stations the test files do not see -- element plate, element machined, sub-assembly, final
inspection, returns -- are the quality logs James keeps (core/quality_logs, read in on Process new
files): what the inspection reports say was checked and rejected, and the returns that came back
for a problem with the unit. They sit in his station order beside the app's own trim and final test.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy import text

from laser_trim_analyzer.core import quality_logs as QL
from laser_trim_analyzer.core import yield_stats as ys
from laser_trim_analyzer.core.activity import trusted_until
from laser_trim_analyzer.core.cost_priorities import charge
from laser_trim_analyzer.core.model_names import HAND_TRIM_MODELS
from laser_trim_analyzer.core.models import LASER_ORDER, laser_label
from laser_trim_analyzer.gui.qt.model_data import (Col, Loss, Sheet, _n, all_models, finding_worth,
                                                       newest_trim_day, period_cutoff)

logger = logging.getLogger(__name__)

PERIODS = (("30 days", 30), ("90 days", 90), ("12 months", 365), ("All", None))
MONEY_COLUMN = "Lost at final test ($, each failed unit once)"
VIEWS = (("models", "Model by model"), ("line", "Station by station"), ("months", "Month by month"),
         ("drift", "Drift watch"))
DRIFT_STATE = {1: "On watch", 2: "Drifting", 3: "Out of control"}      # ml/drift_types.DriftTier
DRIFT_HOW = {"step_change": "a step change", "slow_drift": "a slow drift"}   # ml/drift_types.AlertType


TREND_FEW_UNITS = 10       # a month with fewer units is drawn faint: one unit moves its yield a lot


def month_trends(sheet: Sheet) -> List[dict]:
    """The chart over Month by month -- V6's company trend and its mini trends, carried over on the
    unit rule (2026-12-17): one panel per station (every laser together, each laser, final test),
    each month's final yield and its units, OLDEST first. Read from the list's own cells, so the chart
    can never disagree with the list. A station with nothing in any month gets no panel."""
    if not sheet.cols:
        return []
    titles = [c.title for c in sheet.cols]
    panels = [("Laser trim, all lasers", "Units trimmed, all lasers", "Trim final yield %, all lasers")]
    for t in titles:                                       # each laser: "<laser> units" + "<laser> final yield %"
        name = t[:-len(" final yield %")] if t.endswith(" final yield %") else None
        if name and f"{name} units" in titles and name not in ("Trim", "Final test"):
            panels.append((name, f"{name} units", t))
    panels.append(("Final test", "Units final-tested", "Final test final yield %"))
    month = sheet.col("Month")
    out = []
    for title, units, pct in panels:
        if units not in titles or pct not in titles:
            continue
        iu, ip = sheet.col(units), sheet.col(pct)
        points = [(r[month], r[ip], r[iu]) for r in reversed(sheet.rows)]
        if any(v is not None for _m, v, _u in points):
            out.append({"title": title, "points": points})
    return out


def trend_tip(title: str, point) -> str:
    """What one bar of the month chart is, in words (its hover text)."""
    month, pct, units = point
    if pct is None or not units:
        return f"{title}, {month}: no units this month"
    few = f" — fewer than {TREND_FEW_UNITS}, so one unit moves it a lot" if units < TREND_FEW_UNITS else ""
    return f"{title}, {month}: {pct:.1f}% final yield of {_n(units, 'unit')}{few}"


def drift_level(metric: str, value) -> str:
    """A drift watch level in its own unit: a fail rate as a percentage (drift_types), a resistance in
    ohms, a resistance change as a percentage, an angle in degrees, the rest to four figures."""
    from laser_trim_analyzer.ml.drift_types import format_metric_value
    if metric == "untrimmed_resistance":
        fmt = lambda v: f"{v:,.0f} Ω" if abs(v) >= 100 else f"{v:.4g} Ω"
    elif metric == "resistance_change_percent":
        fmt = lambda v: f"{v:.1f}%"
    elif metric == "measured_electrical_angle":
        fmt = lambda v: f"{v:.2f}°"
    elif metric == "trim_pass_count":
        fmt = lambda v: f"{v:.2f}"
    else:
        fmt = lambda v: f"{v:.4g}"
    return format_metric_value(metric, value, fmt)
# The model list's columns from the quality logs: (station, column title).
LOG_COLUMNS = (("plate", "Lost at element plate"), ("machined", "Lost at element machined"),
               ("subassembly", "Lost at sub-assembly"), ("final_inspection", "Lost at final inspection"),
               ("returns", "Returned for a problem with the unit"))
MONTHS_AT_LEAST = 365          # the month-by-month list covers the period, and never less than a year

# Station by station (the screen James saw on 2026-12-16): a card a station, then every model across
# the line. What each station's count is counted in, and what "lost" means there.
STATION_UNIT = {"plate": "elements", "machined": "elements", "trim": "units", "subassembly": "pieces",
                "final_test": "units", "final_inspection": "units", "returns": "units"}
STATION_MEANING = {"plate": "rejected at inspection", "machined": "rejected at inspection",
                   "trim": "not accepted at the last trim", "subassembly": "rejected at inspection",
                   "final_test": "failed at final test", "final_inspection": "rejected at inspection",
                   "returns": "came back with a unit problem"}
# The returns not counted, in the words the Returns card has room for (the list says them in full).
RETURN_WHY_SHORT = {QL.UNDECIDED: "undecided", QL.PAPERWORK: "paperwork", QL.CUSTOMER_SIDE: "customer side",
                    QL.NEVER_RECEIVED: "never received"}
STATION_WORD = {"plate": "plate", "machined": "machined", "trim": "laser", "subassembly": "sub-assembly",
                "final_test": "final test", "final_inspection": "final inspection", "returns": "returns"}
RANK_TITLE = "Where it ranks (by count lost)"
RANK_TOP = 5                   # "where it ranks" names a station when the model is in its top five there


def _none(big="—", small="") -> dict:
    return {"big": big, "unit": "", "word": "", "small": small}


class OverviewData:
    """Everything the Overview shows for one period. A part that could not be worked out is named
    in `failed` and its tile says so -- it is never a zero."""

    def __init__(self, db, *, days: Optional[int] = 90, prices: Optional[Dict[Any, Any]] = None,
                 cost_ratio: Optional[float] = None, now: Optional[datetime] = None):
        self.db, self.days, self.now = db, days, now
        self.horizon = trusted_until(now)
        self.newest = newest_trim_day(db, now)
        self.cutoff = period_cutoff(self.newest, days)
        self.failed: Dict[str, str] = {}
        self.tiles: Dict[str, dict] = {k: _none(small="could not be worked out") for k in ("trim", "ft", "sm", "money")}
        self.money_by_model: Dict[str, Optional[float]] = {}
        self.lost: Optional[dict] = None         # cost_priorities.charge's answer, for the sweep
        self._ft_by_model: Optional[dict] = None
        self._trim_u: Optional[dict] = None
        self._ft_u: Optional[dict] = None
        self._ranked: Optional[list] = None
        self._logs: Optional[dict] = None
        self.views: Dict[str, Sheet] = {key: Sheet(key, title, [], []) for key, title in VIEWS}
        self.stations = Sheet("stations", "Stations along the line", [], [])   # a row a station: the cards
        self.line_cards: List[dict] = []                                         # the cards over Station by station
        self.drift_note = "The drift watch could not be read"   # which empty an empty Drift watch is
        self.month_trends: List[dict] = []                       # the chart over Month by month
        for name, step in (("laser trim", self._trim), ("final test", self._ft), ("smoothness", self._sm),
                           ("dollars at final test", lambda: self._money(prices, cost_ratio)),
                           ("model by model", self._models), ("station by station", self._line),
                           ("month by month", self._months), ("drift watch", self._drift)):
            try:
                step()
            except Exception as exc:                 # named, never rendered as "no data"
                logger.exception("overview: %s failed", name)
                self.failed[name] = f"{type(exc).__name__}: {exc}"

    @property
    def sheet(self) -> Sheet:
        """The list the page opens on: model by model."""
        return self.views["models"]

    @property
    def span(self) -> str:
        if self.newest is None:
            return "no trim files on record"
        if self.cutoff is None:
            return f"whole record, to {self.newest:%d %b %Y}"
        return f"{self.cutoff:%d %b %Y} to {self.newest:%d %b %Y}"

    # ---- the stations ----------------------------------------------------------------------
    def _trim(self) -> None:
        u = self._trim_u = ys.compute_unit_yield(self.db, self.cutoff)
        if not u["gradeable_units"]:
            self.tiles["trim"] = _none(small="no trimmed units in this period")
            return
        bits = [_n(u["gradeable_units"], "unit"), f"first-pass {u['first_pass_yield']:.1f}%",
                f"{u['rework_units']:,} re-trimmed"]
        back = ys.fell_back_note(u, "re-trim")           # why first-pass can sit above final
        if back:
            bits.append(back)
        left = ys.left_out_note(u)
        if left:
            bits.append(left)
        if u["no_unit_id_rows"]:
            bits.append(f"{_n(u['no_unit_id_rows'], 'file')} with no shop number left out")
        self.tiles["trim"] = {"big": f"{u['final_yield']:.1f}", "unit": "%", "word": "final yield",
                              "small": " · ".join(bits), "lost": u["gradeable_units"] - round(
                                  u["final_yield"] * u["gradeable_units"] / 100.0)}

    def _ft(self) -> None:
        f = self._ft_u = ys.compute_ft_unit_yield(self.db, self.cutoff)
        if not f["gradeable_units"]:
            self.tiles["ft"] = _none(small="no final-tested units in this period")
            return
        bits = [_n(f["gradeable_units"], "unit"), f"first-pass {f['first_pass_yield']:.1f}%",
                f"{f['retested_units']:,} re-tested", f"{f['failed_units']:,} failed"]
        back = ys.fell_back_note(f, "re-test")
        if back:
            bits.insert(3, back)                         # beside "re-tested", before "failed"
        if f["no_shop_number_files"]:
            bits.append(f"{_n(f['no_shop_number_files'], 'file')} with no unit number left out")
        if f["future_dated_files"]:
            bits.append(f"{f['future_dated_files']:,} future-dated left out")
        self.tiles["ft"] = {"big": f"{f['final_yield']:.1f}", "unit": "%", "word": "final yield",
                            "small": " · ".join(bits), "lost": f["failed_units"]}

    def _sm(self) -> None:
        since = "0000" if self.cutoff is None else self.cutoff.strftime("%Y-%m-%d %H:%M:%S.%f")
        with self.db.session() as s:
            n, judged, ok = s.execute(text(
                "SELECT COUNT(*), SUM(smoothness_pass IS NOT NULL), SUM(smoothness_pass = 1) "
                "FROM smoothness_results WHERE file_date >= :since AND file_date <= :hz"),
                {"since": since, "hz": self.horizon.strftime("%Y-%m-%d %H:%M:%S.%f")}).one()
        if not n:
            self.tiles["sm"] = _none(small="no smoothness tests in this period")
        elif not judged:
            self.tiles["sm"] = _none(small=f"{_n(n, 'test')}, none with a verdict")
        else:
            self.tiles["sm"] = {"big": f"{100.0 * (ok or 0) / judged:.1f}", "unit": "%", "word": "passed",
                                "small": f"{_n(n, 'test')} · {judged - (ok or 0):,} failed",
                                "lost": judged - (ok or 0)}

    def _ft_units(self) -> dict:
        """The period's final-tested units, model by model (one read, for the dollars and the list)."""
        if self._ft_by_model is None:
            self._ft_by_model = ys.ft_units_by_model(self.db, self.cutoff)
        return self._ft_by_model

    def _money(self, prices, cost_ratio) -> None:
        lost = self.lost = charge(self._ft_units(), prices, cost_ratio)
        self.money_by_model = {m: v["dollars"] for m, v in lost["models"].items()}
        if lost["no_prices"]:
            self.tiles["money"] = _none(small="no unit prices loaded: upload the backlog in Settings ▸ Prices and active models")
            return
        # The units the total charges, then the ones it cannot: together, the final-test card's
        # own "failed" count.
        small = f"{_n(lost['priced_failed_units'], 'failed unit')} × unit price × cost ratio"
        more = lost["failed_units"] - lost["priced_failed_units"]
        if more:
            small += f" · {more:,} more on {_n(lost['unpriced'], 'model')} with no price"
        self.tiles["money"] = {"big": f"${lost['total']:,.0f}", "unit": "", "word": "lost", "small": small}

    def _ranked_trim(self) -> list:
        """The period's trimmed units, model by model (one read, for the model list and the line)."""
        if self._ranked is None:
            self._ranked, _total = ys.worst_models_by_yield(self.db, self.cutoff, min_units=1, limit=1_000_000)
        return self._ranked

    def _log_losses(self) -> dict:
        """{station: {model: [lost, checked]}} from the quality logs, over the period."""
        if self._logs is None:
            self._logs = self.db.quality_losses(self.cutoff, None)
        return self._logs

    # ---- model by model ----------------------------------------------------------------------
    def _models(self) -> None:
        ranked = self._ranked_trim()
        trim = {r["model"]: r for r in ranked}
        ft = self._ft_units()
        cols = [Col("Model"), Col("Units trimmed", "int"), Col("Trim first-pass yield %", "pct"),
                Col("Trim final yield %", "pct"), Col("Units final-tested", "int"),
                Col("Final test first-pass yield %", "pct"), Col("Final test final yield %", "pct"),
                Col("Units failed at final test", "int"),
                Col(MONEY_COLUMN, "num", 0)] + [Col(title, "int") for _st, title in LOG_COLUMNS] + [
                Col("Stored under"), Col("Note")]
        try:
            logs = self._log_losses()
        except Exception as exc:                     # the trim and test figures still stand; named
            logger.exception("overview: the quality logs could not be read")
            self.failed["quality logs"] = f"{type(exc).__name__}: {exc}"
            logs = {}
        # A model in a log is listed only when the app has a trim file or a test of it: the logs
        # also carry housings, shafts and other part numbers that are not models here.
        known = {m for m, _n_files in all_models(self.db)}
        in_logs = {m for st, _t in LOG_COLUMNS for m in logs.get(st, {}) if m in known}
        rows: List[list] = []
        for model in sorted(set(trim) | set(ft) | in_logs):
            t, f = trim.get(model), ft.get(model)
            lost = [(logs.get(st, {}).get(model) or [None])[0] for st, _t in LOG_COLUMNS]
            names = (t or {}).get("names") or []
            rows.append([
                model, t["units"] if t else None, t["first_pass_yield"] if t else None,
                t["final_yield"] if t else None,
                f["units"] if f else None,
                (100.0 * f["first_ok"] / f["units"]) if f and f["units"] else None,
                (100.0 * f["final_ok"] / f["units"]) if f and f["units"] else None,
                f["failed"] if f else None, self.money_by_model.get(model), *lost,
                ", ".join(names) if len(names) > 1 else "",
                "hand-trimmed after the laser" if model in HAND_TRIM_MODELS else ""])
        rows.sort(key=lambda r: (-(r[7] or 0), -(r[1] or 0), r[0]))      # most units lost at final test first
        self.views["models"] = Sheet("models", "Model by model", cols, rows)

    # ---- station by station --------------------------------------------------------------------
    def _line(self) -> None:
        """The line in James's order (2026-12-15): element plate, element machined, laser trim,
        sub-assembly, final test, final inspection, returns -- then the inspections that are not a
        station on it (receiving, material, in-process, unclassified)."""
        logs = self._log_losses()
        files = self.db.quality_log_files()

        def read_in(station: str) -> bool:               # each station's own log: one read does not vouch for another
            rec = files.get("returns" if station == "returns" else "inspection")
            return rec is not None and rec.get("read_at") is not None
        trim = {r["model"]: r["units"] - round((r["final_yield"] or 0) * r["units"] / 100.0)
                for r in self._ranked_trim() if r.get("final_yield") is not None}
        ft = {m: v["failed"] for m, v in self._ft_units().items()}
        cols = [Col("Station"), Col("Units checked", "int"), Col("Units lost", "int"), Col("Lost %", "pct"),
                Col("Models losing the most"), Col("Counted from")]
        rows: List[list] = []

        def top(by_model: dict) -> str:
            worst = sorted(((n, m) for m, n in by_model.items() if m is not None and n), key=lambda x: (-x[0], x[1]))
            return ", ".join(f"{m} ({n:,})" for n, m in worst[:3])

        def from_logs(station: str, title: str, source: str) -> list:
            d = logs.get(station, {})
            checked = sum(v[1] for v in d.values())
            lost = sum(v[0] for v in d.values())
            said = [source]
            no_model = (d.get(None) or [0])[0]
            if no_model:
                said.append(f"{no_model:,} lost on rows that name no model")
            if not d:
                said.append("nothing in this period" if read_in(station) else "the log is not read in yet (Settings ▸ Files to read)")
            return [title, checked or None, lost if d else None,
                    (100.0 * lost / checked) if checked else None, top({m: v[0] for m, v in d.items()}),
                    " · ".join(said)]

        inspection = "inspection reports"
        u, f = self._trim_u or {}, self._ft_u or {}
        returns_note = ""
        for station, title in QL.STATIONS:
            if station == "trim":
                n = u.get("gradeable_units") or 0
                lost = n - round((u.get("final_yield") or 0) * n / 100.0) if n else None
                rows.append([title, n or None, lost, (100.0 * lost / n) if n else None, top(trim),
                             "trim files, by the app's unit rule (a unit's last cut stands)"])
            elif station == "final_test":
                n = f.get("gradeable_units") or 0
                rows.append([title, n or None, f.get("failed_units") if n else None,
                             (100.0 * f["failed_units"] / n) if n else None, top(ft),
                             "final-test files, by the app's unit rule (a unit's last test of each kind stands)"])
            elif station == "returns":
                row = from_logs("returns", title, "RMA list: units returned for a problem with the unit")
                row[1] = row[3] = None                   # a return is not checked: there is no rate
                not_counted = {k: v for k, v in self.db.quality_return_reasons(self.cutoff, None).items()
                               if k is not None and v}
                if not_counted:
                    worst = sorted(not_counted.items(), key=lambda kv: (-kv[1], kv[0]))
                    row[5] += " · not counted: " + ", ".join(f"{v:,} {k}" for k, v in worst)
                    returns_note = "not counted: " + ", ".join(f"{v:,} {RETURN_WHY_SHORT.get(k, k)}" for k, v in worst)
                rows.append(row)
            else:
                rows.append(from_logs(station, title, inspection))
        rows.append(from_logs(QL.OTHER_INSPECTION, "Other inspections",
                              f"{inspection}: receiving, material, in-process and unclassified — not a station on the line"))
        self.stations = Sheet("stations", "Stations along the line", cols, rows)
        by_title = {r[0]: r for r in rows}
        self.line_cards = []
        for i, (st, title) in enumerate(QL.STATIONS):
            row = by_title[title]
            empty = None
            if row[2] is None:                           # why a card has nothing: never a zero
                empty = ("nothing in this period" if st in ("trim", "final_test") or read_in(st)
                         else "not read in yet (Settings ▸ Files to read)")
            self.line_cards.append({"key": st, "title": title, "unit": STATION_UNIT[st], "meaning": STATION_MEANING[st],
                                    "checked": row[1], "lost": row[2], "rate": row[3], "source": row[5], "col": 1 + i,
                                    "empty": empty, "note": returns_note if st == "returns" else ""})
        self.views["line"] = self._by_model_along_the_line(logs)

    def _by_model_along_the_line(self, logs: dict) -> Sheet:
        """Every model across the line, as James saw it on 2026-12-16: each cell what the model lost
        at that station of what was checked there, and its rank there by count lost. Models in the
        top five at the most stations first. A number in a log the app has no trim or test file of
        is not listed (the logs also carry housings and other part numbers) -- the cards count it."""
        per: Dict[str, Dict[str, tuple]] = {}
        per["trim"] = {r["model"]: (r["units"] - round((r["final_yield"] or 0) * r["units"] / 100.0), r["units"])
                       for r in self._ranked_trim() if r.get("final_yield") is not None and r["units"]}
        per["final_test"] = {m: (v["failed"], v["units"]) for m, v in self._ft_units().items() if v["units"]}
        known = {m for m, _n_files in all_models(self.db)}
        for st, _title in QL.STATIONS:
            if st not in per:
                per[st] = {m: (v[0], None if st == "returns" else v[1])
                           for m, v in logs.get(st, {}).items() if m in known}
        rank = {}
        for st, cells in per.items():
            order = sorted(((m, lost) for m, (lost, _c) in cells.items() if lost), key=lambda t: (-t[1], t[0]))
            rank[st] = {m: i + 1 for i, (m, _lost) in enumerate(order)}
        cols = [Col("Model")] + [Col(title, "loss") for _st, title in QL.STATIONS] + [Col(RANK_TITLE), Col("Note")]
        rows: List[list] = []
        for model in set().union(*(set(c) for c in per.values())):
            cells = [Loss(*per[st][model], rank[st].get(model)) if model in per[st] else None for st, _t in QL.STATIONS]
            top = [f"#{rank[st][model]} {STATION_WORD[st]}" for st, _t in QL.STATIONS
                   if rank[st].get(model, RANK_TOP + 1) <= RANK_TOP]
            rows.append([model, *cells, " · ".join(top) or "not in the top five anywhere",
                         "hand-trimmed after the laser" if model in HAND_TRIM_MODELS else ""])

        def order(row):
            cells = row[1:1 + len(QL.STATIONS)]
            in_house = sum(c.lost for c, (st, _t) in zip(cells, QL.STATIONS) if c is not None and st != "returns")
            tops = sum(1 for c in cells if c is not None and c.rank is not None and c.rank <= RANK_TOP)
            return (-tops, -in_house, row[0])
        rows.sort(key=order)
        return Sheet("line", "Station by station", cols, rows)

    # ---- month by month -----------------------------------------------------------------------
    def _months(self) -> None:
        cut = self.cutoff                  # at least the 365 calendar days to the newest file, from midnight
        if cut is not None and self.newest is not None:
            cut = min(cut, period_cutoff(self.newest, MONTHS_AT_LEAST))
        trim = ys.unit_yield_by_month(self.db, cut)
        ft = ys.ft_unit_yield_by_month(self.db, cut)
        lasers = [k for k in LASER_ORDER if any(k in m for m in trim.values())]
        lasers += sorted({k for m in trim.values() for k in m} - set(lasers) - {"all"})
        cols = [Col("Month"), Col("Units trimmed, all lasers", "int"), Col("Trim first-pass yield %, all lasers", "pct"),
                Col("Trim final yield %, all lasers", "pct")]
        for k in lasers:
            cols += [Col(f"{laser_label(k)} units", "int"), Col(f"{laser_label(k)} final yield %", "pct")]
        cols += [Col("Units final-tested", "int"), Col("Final test final yield %", "pct")]

        def pct(b, key):
            return (100.0 * b[key] / b["units"]) if b and b["units"] else None
        def name(month: str) -> str:
            """'May 2026', and '(to 13 May)' / '(from 11 Dec)' on a month the list has only part of."""
            first = datetime.strptime(month, "%Y-%m")
            said = first.strftime("%b %Y")
            end = self.newest
            if end is not None and (end.year, end.month) == (first.year, first.month):
                nxt = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
                if end.date() < (nxt - timedelta(days=1)).date():
                    said += f" (to {end.day} {end:%b})"
            if cut is not None and (cut.year, cut.month) == (first.year, first.month) and cut.day > 1:
                said += f" (from {cut.day} {cut:%b})"
            return said
        rows: List[list] = []
        for month in sorted(set(trim) | set(ft), reverse=True):
            t, a, f = trim.get(month, {}), trim.get(month, {}).get("all"), ft.get(month)
            row = [name(month), a["units"] if a else None,
                   pct(a, "first_ok"), pct(a, "final_ok")]
            for k in lasers:
                b = t.get(k)
                row += [b["units"] if b else None, pct(b, "final_ok")]
            row += [f["units"] if f else None, pct(f, "final_ok")]
            rows.append(row)
        self.views["months"] = Sheet("months", "Month by month", cols, rows)
        self.month_trends = month_trends(self.views["months"])

    # ---- the drift watch -----------------------------------------------------------------------
    def _drift(self) -> None:
        """The models the drift watch flags NOW (ml/manager.get_drifting_models), worst first, in
        words: the state, the measurement, how it moved, its trained level beside its recent one.
        Not the period's: the watch judges each model's recent lots against its normal when it was
        trained. Its work had no screen after V6's drift tab went (2026-12-17). An empty list says
        WHICH empty it is (`drift_note`): a watch never trained must never read as "nothing is
        drifting"."""
        from laser_trim_analyzer.database.models import ModelMetricState
        from laser_trim_analyzer.ml.drift_types import METRIC_LABELS
        from laser_trim_analyzer.ml.manager import (drift_reference_date, get_drifting_models,
                                                    get_model_drift_status)
        cols = [Col("Model"), Col("State"), Col("Measurement"), Col("How it moved"), Col("Normal level"),
                Col("Recent level"), Col("Which way"), Col("Recent lots averaged", "int"),
                Col("Newest lot judged", "date")]
        with self.db.session() as s:
            trained = s.query(ModelMetricState.model).filter(ModelMetricState.is_trained.is_(True)).first()
        rows: List[list] = []
        if trained is None:
            self.views["drift"] = Sheet("drift", "Drift watch", cols, rows)
            self.drift_note = ("The drift watch has not been trained yet (Settings ▸ Retrain the drift "
                               "watch), so an empty list here is not a result")
            return
        reference = drift_reference_date(self.db)
        for a in get_drifting_models(self.db):
            st = get_model_drift_status(self.db, a.model, reference_date=reference).per_metric.get(a.worst_metric)
            normal, recent = (st.baseline_mean, st.recent_mean) if st else (None, None)
            way = ("" if normal is None or recent is None or recent == normal
                   else "higher" if recent > normal else "lower")
            rows.append([a.model, DRIFT_STATE.get(int(a.tier), str(a.tier)),
                         METRIC_LABELS.get(a.worst_metric, a.worst_metric),
                         DRIFT_HOW.get(a.alert_type.value, a.alert_type.value) if a.alert_type else "",
                         drift_level(a.worst_metric, normal) if normal is not None else "",
                         drift_level(a.worst_metric, recent) if recent is not None else "",
                         way, st.recent_count if st else None, st.newest_lot if st else None])
        self.views["drift"] = Sheet("drift", "Drift watch", cols, rows)
        self.drift_note = (f"{_n(len(rows), 'model')} flagged now, worst first" if rows else
                           "No model is flagged now: every trained model's recent lots sit within its normal")


def findings_sheet(db) -> Sheet:
    """Every finding on file, plant-wide, as one list -- the findings engine's own rows, order and
    words (findings/presentation.arrange). Each row opens its model."""
    from laser_trim_analyzer.findings import presentation as P
    cols = [Col("Kind"), Col("Model"), Col("What the data says"), Col("Worth"), Col("Notes"),
            Col("What to change"), Col("How soon it shows"), Col("In full")]
    sheet = Sheet("findings", "What the data says", cols, [])
    for g in P.arrange(db.get_process_findings(), include_empty=False):
        for r in g.rows:
            f0 = r.findings[0] if r.findings else {}
            tags = list(r.tags)
            if any((f.get("evidence") or {}).get("superseded") for f in r.findings):
                tags.append("from a setup no longer run")
            row = [g.spec.title, r.model, r.statement, finding_worth(g.spec.key, r), ", ".join(tags),
                   str(f0.get("lever_label") or ""), str(f0.get("lead_time") or ""), str(f0.get("summary") or "")]
            sheet.rows.append(row)
            sheet.record[id(row)] = {"kind": "model", "model": r.model}
    return sheet
