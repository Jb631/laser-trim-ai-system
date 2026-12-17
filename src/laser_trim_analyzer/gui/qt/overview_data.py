"""The plant's page as DATA: where the loss is, station by station and model by model. No Qt.

Nothing here is a rule of its own. Units and yields at both stations are core/yield_stats (the one
unit rule: a lettered track or cup is counted under its model, a unit passes final test only when
every test it needs passes). The dollars are core/cost_priorities.lost_at_final_test: each failed
UNIT once (James, 2026-12-17), over the page's own period -- so a row's dollars are its own
"Units failed at final test" x the model's price x the cost ratio, and can be checked by hand.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import text

from laser_trim_analyzer.core import yield_stats as ys
from laser_trim_analyzer.core.activity import trusted_until
from laser_trim_analyzer.core.cost_priorities import charge
from laser_trim_analyzer.core.model_names import HAND_TRIM_MODELS
from laser_trim_analyzer.gui.qt.model_data import (Col, Sheet, _n, finding_worth, newest_trim_day,
                                                       period_cutoff)

logger = logging.getLogger(__name__)

PERIODS = (("30 days", 30), ("90 days", 90), ("12 months", 365), ("All", None))
MONEY_COLUMN = "Lost at final test ($, each failed unit once)"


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
        self.sheet = Sheet("models", "Model by model", [], [])
        for name, step in (("laser trim", self._trim), ("final test", self._ft), ("smoothness", self._sm),
                           ("dollars at final test", lambda: self._money(prices, cost_ratio)),
                           ("model by model", self._models)):
            try:
                step()
            except Exception as exc:                 # named, never rendered as "no data"
                logger.exception("overview: %s failed", name)
                self.failed[name] = f"{type(exc).__name__}: {exc}"

    @property
    def span(self) -> str:
        if self.newest is None:
            return "no trim files on record"
        if self.cutoff is None:
            return f"whole record, to {self.newest:%d %b %Y}"
        return f"{self.cutoff:%d %b %Y} to {self.newest:%d %b %Y}"

    # ---- the stations ----------------------------------------------------------------------
    def _trim(self) -> None:
        u = ys.compute_unit_yield(self.db, self.cutoff)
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
        f = ys.compute_ft_unit_yield(self.db, self.cutoff)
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

    # ---- model by model ----------------------------------------------------------------------
    def _models(self) -> None:
        ranked, _total = ys.worst_models_by_yield(self.db, self.cutoff, min_units=1, limit=1_000_000)
        trim = {r["model"]: r for r in ranked}
        ft = self._ft_units()
        cols = [Col("Model"), Col("Units trimmed", "int"), Col("Trim first-pass yield %", "pct"),
                Col("Trim final yield %", "pct"), Col("Units final-tested", "int"),
                Col("Final test first-pass yield %", "pct"), Col("Final test final yield %", "pct"),
                Col("Units failed at final test", "int"),
                Col(MONEY_COLUMN, "num", 0),
                Col("Stored under"), Col("Note")]
        rows: List[list] = []
        for model in sorted(set(trim) | set(ft)):
            t, f = trim.get(model), ft.get(model)
            names = (t or {}).get("names") or []
            rows.append([
                model, t["units"] if t else None, t["first_pass_yield"] if t else None,
                t["final_yield"] if t else None,
                f["units"] if f else None,
                (100.0 * f["first_ok"] / f["units"]) if f and f["units"] else None,
                (100.0 * f["final_ok"] / f["units"]) if f and f["units"] else None,
                f["failed"] if f else None, self.money_by_model.get(model),
                ", ".join(names) if len(names) > 1 else "",
                "hand-trimmed after the laser" if model in HAND_TRIM_MODELS else ""])
        rows.sort(key=lambda r: (-(r[7] or 0), -(r[1] or 0), r[0]))      # most units lost at final test first
        self.sheet = Sheet("models", "Model by model", cols, rows)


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
