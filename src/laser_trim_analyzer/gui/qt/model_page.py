"""A model's page: its four stations, every measurement against its limits, what the data says --
and every list of the export, live (Units, Final test, Smoothness, By month), one click away.

Only the drawing lives here. Every figure is `ModelData`'s (gui/qt/model_data.py), which works
nothing out for itself either: yield per unit is core/yield_stats, the lot chart is ml/spc.

Every figure opens to its rows: a dot on the lot chart opens that lot's units, a bar of the spread
opens the readings in it, "See the N readings" opens them all -- in the same list the export writes.
"""
from __future__ import annotations

import re
from datetime import timedelta
from typing import Dict, Optional

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt

from laser_trim_analyzer.core.model_names import split_part
from laser_trim_analyzer.gui.qt import theme
from laser_trim_analyzer.gui.qt.grid import Grid, make_table, show_grid
from laser_trim_analyzer.gui.qt.model_data import PERIODS, ModelData
from laser_trim_analyzer.gui.qt.theme import (ACCENT, BAD, BG1, BG3, C, DIM, FAINT, GOOD, LINE, TEXT, WARN, T, card,
                                              chip, nice_ticks, pill, tick_texts, width)

M, HEAD, TABS, TOP, STATION_H = 28, 22, 84, 134, 158
# station key, its label, the month-by-month column its small bars draw, their caption, a percent?
STATIONS = (("recv", "AS RECEIVED", "Units trimmed", "units trimmed a month", False),
            ("trim", "AFTER TRIM", "Trim final yield %", "final yield by month", True),
            ("ft", "FINAL TEST", "Final test final yield %", "final yield by month", True),
            ("sm", "OUTPUT SMOOTHNESS", "Smoothness tests", "tests a month", False))
SHORT = {"As received": "Received", "After trim": "Trim", "Final test": "Final test", "Smoothness": "Smoothness"}
VIEWS = (("Overview", None), ("Summary", "summary"), ("Units", "units"), ("Final test", "final_test"),
         ("Smoothness", "smoothness"), ("By month", "months"), ("Inspections & returns", "logs"),
         ("Findings", "findings"))
HAS_CHART = ("units", "final_test")


def pair_of(f: dict):
    """The two rates a finding compares, as [(label, percent, tracks)], from its own evidence."""
    ev = f.get("evidence") or {}
    before, after = ev.get("before") or {}, ev.get("after") or {}
    if "trim_pass_pct" in before and "trim_pass_pct" in after:
        return [("before", before["trim_pass_pct"], before.get("n")), ("after", after["trim_pass_pct"], after.get("n"))]
    if f.get("analyzer") == "cut_setting":
        m = re.search(r"left (\d+)% of ([\d,]+) tracks .*? against (\d+)% of ([\d,]+)", str(f.get("summary") or ""))
        if m and ev.get("best") is not None and ev.get("current") is not None:
            return [(f"cut {ev['best']:g}", float(m[1]), int(m[2].replace(",", ""))),
                    (f"cut {ev['current']:g}, running now", float(m[3]), int(m[4].replace(",", "")))]
    win = ev.get("window") or {}
    if f.get("analyzer") == "ink_target" and win.get("success_pct") is not None and ev.get("overall_pct") is not None:
        return [("in that window", win["success_pct"], win.get("n")), ("every unit", ev["overall_pct"], f.get("n_units"))]
    return None


def lot_note(series, off: int) -> str:
    """The line beside a lot chart: what a dot is, where the limits come from -- and how many lots
    far out of family were left out of them (ml/spc._in_family) -- and how many are off the scale."""
    if series.judged:
        k = getattr(series, "baseline_left_out", 0)
        limits = "limits are ±3σ of this model's own lots" + (
            f" ({k} outlying lot{'s' if k != 1 else ''} left out)" if k else "")
    else:
        limits = "too few lots for limits (needs 8)"
    return ("each dot is one lot's median · " + limits
            + (f" · {off} off the scale (arrow)" if off else "") + " · click a dot for its units")


def lot_scale(vals, limits=None, spec=()) -> tuple:
    """The lot chart's vertical scale: (lo, hi, the spec limits in view).

    `vals` are the lots' values, sorted; `limits` (lower, upper) when the lots are judged; `spec`
    the model's (value, name) limits. Without limits the scale spans the 10th to the 90th
    percentile lot -- ROUNDED to a lot, so two lots are both on it (2026-12-17: truncating put
    the 90th on the first of two, and the second was drawn "off the scale") -- then takes in the
    spec limits close by and the lots near it. A lot far out is drawn off the scale, with an arrow.
    """
    if limits is not None:
        lo, hi = limits
    else:
        last = len(vals) - 1
        lo, hi = vals[round(0.1 * last)], vals[round(0.9 * last)]
    span = (hi - lo) or abs(hi) or 1.0
    spec = [(v, n) for v, n in spec if lo - 3 * span <= v <= hi + 3 * span]
    lo, hi = min([lo] + [v for v, _n in spec]), max([hi] + [v for v, _n in spec])
    span = (hi - lo) or abs(hi) or 1.0
    near = [v for v in vals if lo - 0.6 * span <= v <= hi + 0.6 * span]
    lo, hi = min([lo] + near), max([hi] + near)
    pad = 0.08 * ((hi - lo) or abs(hi) or 1.0)          # one lot: a scale around it, not a sliver
    return lo - pad, hi + pad, spec


class ModelPage(theme.Painted):
    """`host` is the window: host.pick_model(), host.open_model(name, part), host.open_unit(record),
    host.export_model(model_data)."""

    def __init__(self, host, parent=None):
        super().__init__(parent)
        self.host = host
        self.data: Optional[ModelData] = None
        self.message = "Pick a model to open its page."
        self.period, self.view, self.sel = 1, 0, 0
        self.want: Optional[str] = None                  # the measurement to chart, by name
        self.focus: Optional[dict] = None                # the drill-down a list is narrowed to
        self.grids: Dict[str, Grid] = {}
        self.items, self.months, self.tiles = [], [], {}
        self.pts, self.hover = [], None
        self.table = make_table(self)
        self.table.hide()
        self.table.doubleClicked.connect(self._open_row)
        self.search = QtWidgets.QLineEdit(self, placeholderText="Find: serial, date, PASS, file name…")
        self.search.setClearButtonEnabled(True)
        self.search.hide()
        self.search.textChanged.connect(lambda _t: (self.apply_lists(), self.update()))

    # ---- data ------------------------------------------------------------------------------
    def set_message(self, text: str) -> None:
        """Nothing to show yet: say what is happening (loading, or why it could not load)."""
        self.data, self.message = None, text
        self.table.hide()
        self.search.hide()
        self.update()

    def set_data(self, data: ModelData) -> None:
        same = self.data is not None and self.data.model == data.model
        self.data = data
        self.grids = {key: Grid(sheet) for key, sheet in data.sheets.items()}
        self.focus, self.hover = None, None
        if not same:
            self.view, self.want = 0, None
            self.search.clear()
        self.table.setModel(None)
        self.refresh()

    def cutoff(self):
        return self.data.cutoff(PERIODS[self.period][1])

    def refresh(self) -> None:
        d, cut = self.data, self.cutoff()
        self.items = [{"m": m, "s": m.summary(cut), "hist": m.spread(cut)} for m in d.measures]
        names = [it["m"].name for it in self.items]
        if names:
            pick = self.want if self.want in names else next(
                (it["m"].name for it in self.items if it["m"].name == "Trimmed resistance" and it["s"]["n"]),
                next((it["m"].name for it in self.items if it["s"]["n"]), names[0]))
            self.sel = names.index(pick)
        self.months = d.month_bars()
        self.tiles = d.tiles(cut)
        self.grids["summary"] = Grid(d.summary_sheet(cut))
        self.hover = None
        self.apply_lists()
        self.show_view(self.view)

    def apply_lists(self) -> None:
        cut = self.cutoff() if self.data else None
        for key, g in self.grids.items():
            keep = self.focus["keep"] if self.focus and self.focus["key"] == key else None
            g.apply(self.search.text(), cut, keep)

    # ---- the lists -------------------------------------------------------------------------
    def show_view(self, i: int, sort_col: Optional[int] = None) -> None:
        self.view = i
        key = VIEWS[i][1]
        if key is None or self.data is None:
            self.table.hide()
            self.search.hide()
        else:
            g = self.grids[key]
            if self.table.model() is not g:
                show_grid(self.table, g)
            hdr = self.table.horizontalHeader()
            if sort_col is not None:
                for k in range(len(g.cols)):                     # back to the list's own order first
                    hdr.moveSection(hdr.visualIndex(k), k)
                if sort_col > 3:
                    hdr.moveSection(hdr.visualIndex(sort_col), 3)
                self.table.sortByColumn(sort_col, Qt.DescendingOrder)
                self.table.horizontalScrollBar().setValue(0)
                self.table.scrollToTop()
            self.place()
            self.table.show()
            self.search.show()
        self.update()

    def place(self) -> None:
        W, H = self.logical()
        self.table.setGeometry(self.box(M + 10, TOP + 66, W - 2 * M - 20, H - TOP - 66 - 44 - 12))
        pdf = 148 if VIEWS[self.view][1] in HAS_CHART else 0     # Charts to PDF sits left of Export
        self.search.setGeometry(self.box(W - M - 132 - 160 - pdf - 330, TOP + 10, 318, 36))

    def resizeEvent(self, _e):
        self.place()

    def drill(self, item, label: str, keep) -> None:
        """Open the list behind a measurement, narrowed to `keep` (None = every reading), biggest first."""
        key, title = item["m"].where
        g = self.grids.get(key)
        if g is None or not g.cols:
            return
        col = g.sheet.col(title)
        date_col = g.sheet.date_col
        self.focus = None if keep is None else {"key": key, "label": label,
                                                "keep": (lambda r: keep(r, col, date_col))}
        self.apply_lists()
        self.show_view(next(i for i, v in enumerate(VIEWS) if v[1] == key), sort_col=col)

    def drill_lot(self, pt) -> None:
        end = pt.end.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        start = pt.start.replace(hour=0, minute=0, second=0, microsecond=0)
        days = f"{pt.start:%d %b %Y}" + (f" to {pt.end:%d %b}" if pt.end.date() != pt.start.date() else "")
        self.drill(self.items[self.sel], f"lot of {days}",
                   lambda r, col, dc: r[col] is not None and r[dc] is not None and start <= r[dc] < end)

    def drill_bin(self, k: int) -> None:
        item = self.items[self.sel]
        h, m = item["hist"], item["m"]
        step = (h["hi"] - h["lo"]) / len(h["bins"])
        a = None if k == 0 else h["lo"] + k * step
        b = None if k == len(h["bins"]) - 1 else h["lo"] + (k + 1) * step
        label = (f"readings below {m.fmt(b)}" if a is None else f"readings above {m.fmt(a)}" if b is None
                 else f"readings from {m.fmt(a)} to {m.fmt(b)}")
        self.drill(item, label, lambda r, col, dc: r[col] is not None and (a is None or r[col] >= a)
                   and (b is None or r[col] < b))

    def _open_row(self, index) -> None:
        g = self.table.model()
        rec = g.record(index.row()) if isinstance(g, Grid) else None
        if rec:
            self.host.open_unit(rec)

    def copy_rows(self) -> int:
        g = self.table.model()
        picked = sorted(ix.row() for ix in self.table.selectionModel().selectedRows())
        QtWidgets.QApplication.clipboard().setText(g.tsv(picked or None))
        return len(picked) or len(g.view)

    def chart_rows(self) -> list:
        """What "Charts to PDF" draws: the rows picked, else every row the list shows -- Copy rows'
        rule -- in the list's order on screen."""
        g = self.table.model()
        picked = sorted(ix.row() for ix in self.table.selectionModel().selectedRows())
        return [rec for rec in (g.record(i) for i in (picked or range(len(g.view)))) if rec]

    # ---- drawing ---------------------------------------------------------------------------
    def paint(self, p, W, H) -> None:
        if self.data is None:
            T(p, QRectF(M, HEAD, 300, 14), "MODEL", 10.5, FAINT, medium=True, track=1.6)
            T(p, QRectF(M, HEAD + 14, W - 2 * M, 42), self.message, 26, DIM, medium=True)
            chip(p, M, HEAD + 70, "Open a model  ›", self.hits, "model")
            return
        d = self.data
        self.header(p, M, HEAD, W - 2 * M)
        foot = QRectF(M, H - 30, W - 2 * M, 18)
        if d.failed:
            T(p, foot, "Could not be loaded, so it is missing here, not empty: "
              + "; ".join(f"{k} ({v})" for k, v in d.failed.items()), 12, WARN, medium=True)
        if self.view:
            self.list_view(p, QRectF(M, TOP, W - 2 * M, H - TOP - 44))
            if not d.failed:
                T(p, foot, "These are the export's rows, live · click a heading to sort · Copy puts the rows on the "
                  "clipboard for Excel" + (" · double-click a row for its chart" if VIEWS[self.view][1] in HAS_CHART else ""),
                  11.5, FAINT)
            return
        gap = 34
        w = (W - 2 * M - 3 * gap) / 4
        for i, st in enumerate(STATIONS):
            x = M + i * (w + gap)
            self.station(p, QRectF(x, TOP, w, STATION_H), st)
            if i < 3:                                            # units flow left to right
                cx, cy = x + w + gap / 2, TOP + STATION_H / 2
                p.setPen(QtGui.QPen(C(FAINT), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.setBrush(Qt.NoBrush)
                p.drawPolyline(QtGui.QPolygonF([QPointF(cx - 4, cy - 8), QPointF(cx + 4, cy), QPointF(cx - 4, cy + 8)]))
        top, fh = TOP + STATION_H + 20, (214 if H >= 980 else 176)
        mh = H - top - fh - 20 - 44
        cw = (W - 2 * M - 20) * 0.57
        self.pts = []
        if self.items:
            self.chart(p, QRectF(M, top, cw, mh))
            self.measures(p, QRectF(M + cw + 20, top, W - 2 * M - cw - 20, mh))
        self.finding_cards(p, QRectF(M, top + mh + 20, W - 2 * M, fh))
        if not d.failed:
            T(p, foot, f"Every number is the app's own rule · periods end on the newest trim file's day, "
              f"{d.newest:%d %b %Y} · a unit is a model, a shop number and a day", 11.5, FAINT)

    def header(self, p, x, y, w) -> None:
        d = self.data
        T(p, QRectF(x, y, 200, 14), "MODEL", 10.5, FAINT, medium=True, track=1.6)
        nw = T(p, QRectF(x, y + 14, 420, 42), d.model, 34, TEXT, medium=True, elide=False)
        p.setPen(QtGui.QPen(C(DIM), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QtGui.QPolygonF([QPointF(x + nw + 10, y + 33), QPointF(x + nw + 16, y + 39),
                                        QPointF(x + nw + 22, y + 33)]))
        self.hits.append((QRectF(x - 4, y + 12, nw + 34, 46), "model", 0))
        cx = x + nw + 40
        if d.part_choices:                                       # the whole model, or one track or cup
            names = ["All"] + [split_part(n)[1] or n for n in d.part_choices]
            current = 0 if d.part is None else 1 + d.part_choices.index(d.part)
            r = theme.segments(p, names, current, self.hits, "part", left=cx, y=y + 16, strong=False, h=34)
            cx = r.right() + 12
        if d.hand_trim:
            cx += pill(p, cx, y + 23, "hand-trimmed after the laser", WARN) + 10
        cut = self.cutoff()
        span = "whole record" if cut is None else f"{cut:%d %b %Y} to {d.newest:%d %b %Y}"
        T(p, QRectF(cx, y + 23, 300, 20), span, 12.5, DIM)
        r = theme.segments(p, [n for n, _d in PERIODS], self.period, self.hits, "period", right=x + w, y=y + 14)
        T(p, QRectF(r.left() - 80, r.top(), 70, 38), "PERIOD", 10.5, FAINT, medium=True, track=1.6,
          align=(Qt.AlignRight, Qt.AlignVCenter))
        names = [n if key is None else f"{n}  {len(self.grids[key].view):,}" for n, key in VIEWS]
        theme.segments(p, names, self.view, self.hits, "view", left=x, y=TABS, strong=False)

    def list_view(self, p, r) -> None:
        key = VIEWS[self.view][1]
        g = self.grids[key]
        card(p, QRectF(r.left(), r.top() + 56, r.width(), r.height() - 56))
        x = r.left() + 2
        x += T(p, QRectF(x, r.top() + 8, 560, 36), g.sheet.title, 24, TEXT, medium=True, elide=False) + 14
        x += T(p, QRectF(x, r.top() + 16, 300, 24), f"{len(g.view):,} rows", 13, DIM, elide=False) + 16
        if self.focus and self.focus["key"] == key:
            chip(p, x, r.top() + 14, f"only the {self.focus['label']}   ×", self.hits, "clear")
        theme.button(p, QRectF(r.right() - 120, r.top() + 10, 120, 36), "Copy rows", self.hits, "copy")
        theme.button(p, QRectF(r.right() - 120 - 12 - 148, r.top() + 10, 148, 36), "Export to Excel",
                     self.hits, "export", primary=False)
        if key in HAS_CHART:                                     # its rows open a unit's chart
            theme.button(p, QRectF(r.right() - 120 - 12 - 148 - 12 - 136, r.top() + 10, 136, 36),
                         "Charts to PDF", self.hits, "pdf", primary=False)
        if not g.cols:
            T(p, QRectF(r.left() + 24, r.top() + 80, r.width() - 48, 24),
              "This list could not be loaded -- the line at the bottom of the page says why.", 13, WARN)

    def station(self, p, r, st) -> None:
        key, label, column, caption, is_pct = st
        card(p, r)
        tile = self.tiles.get(key) or {"big": "—", "unit": "", "word": "", "small": ""}
        x, y = r.left() + 20, r.top() + 16
        T(p, QRectF(x, y, r.width() - 40, 14), label, 10.5, DIM, medium=True, track=1.6)
        nw = T(p, QRectF(x, y + 20, 220, 46), tile["big"], 38, TEXT, medium=True, elide=False)
        if tile["unit"]:
            T(p, QRectF(x + nw + 3, y + 37, 20, 24), tile["unit"], 18, DIM, medium=True, elide=False)
        T(p, QRectF(x + nw + (24 if tile["unit"] else 9), y + 39, 120, 22), tile["word"], 13, DIM)
        mini_w = 132                                             # the words get the card's full width
        T(p, QRectF(x, y + 78, r.width() - 40, 60), tile["small"], 11.5, DIM, wrap=True,
          align=(Qt.AlignLeft, Qt.AlignTop))
        months = self.data.sheets["months"]
        mx = QRectF(r.right() - 20 - mini_w, r.top() + 14, mini_w, 76)
        T(p, QRectF(mx.left(), mx.top(), mini_w, 13), caption, 10, FAINT, align=(Qt.AlignRight, Qt.AlignVCenter))
        vals = [(m[0], m[months.col(column)]) for m in self.months] if months.cols else []
        have = [v for _d, v in vals if v is not None]
        if len(have) < 2:
            T(p, QRectF(mx.left(), mx.top() + 18, mini_w, 30), "not enough months to draw", 10.5, FAINT, wrap=True,
              align=(Qt.AlignRight, Qt.AlignTop))
            return
        rng = f"{min(have):.0f} to {max(have):.0f}%" if is_pct else f"{min(have):,.0f} to {max(have):,.0f}"
        T(p, QRectF(mx.left(), mx.top() + 14, mini_w, 13), rng, 10.5, DIM, mono=True,
          align=(Qt.AlignRight, Qt.AlignVCenter))
        area = QRectF(mx.left(), mx.top() + 32, mini_w, mx.height() - 32 - 14)
        top = 100.0 if is_pct else (max(have) or 1.0)
        n = len(vals)
        bw = (area.width() - (n - 1) * 4) / n
        p.setPen(Qt.NoPen)
        for i, (_d, v) in enumerate(vals):
            bx = area.left() + i * (bw + 4)
            if v is None:                                        # a month with none: a tick, not a zero bar
                p.setBrush(C(FAINT, 90))
                p.drawRoundedRect(QRectF(bx, area.bottom() - 2, bw, 2), 1, 1)
                continue
            h = max(3.0, area.height() * v / top)
            p.setBrush(C(ACCENT, 255 if i == n - 1 else 105))
            p.drawRoundedRect(QRectF(bx, area.bottom() - h, bw, h), 2.5, 2.5)
        T(p, QRectF(area.left(), area.bottom() + 3, 60, 12), f"{vals[0][0]:%b %y}", 9.5, FAINT)
        T(p, QRectF(area.right() - 60, area.bottom() + 3, 60, 12), f"{vals[-1][0]:%b %y}", 9.5, FAINT,
          align=(Qt.AlignRight, Qt.AlignVCenter))

    def chart(self, p, r) -> None:
        card(p, r)
        item = self.items[self.sel]
        m, s = item["m"], item["s"]
        f = lambda v: f"{v:,.{0 if (m.dec == 1 and abs(v) >= 1000) else m.dec}f}"
        x, y = r.left() + 24, r.top() + 18
        nw = T(p, QRectF(x, y, 500, 26), m.name, 19, TEXT, medium=True, elide=False)
        bx = x + nw + 12 + pill(p, x + nw + 12, y + 3, m.station.lower(), DIM) + 10
        if s["n"]:
            chip(p, bx, y + 1, f"See the {s['n']:,} readings  ›", self.hits, "readings", h=24)
        pts = m.series.points if m.series is not None else []
        chips = []
        if s["ppk"]:
            ppk = float(s["ppk"])
            chips.append((f"Ppk {s['ppk']}", BAD if ppk < 1.0 else WARN if ppk < 1.33 else GOOD))
        if s["outside"]:
            chips.append((f"{s['outside']}% outside spec", BAD if float(s["outside"]) > 0 else GOOD))
        cx = r.right() - 24
        for text, col in reversed(chips):
            cx -= width(text, 11, medium=True) + 18
            pill(p, cx, y + 3, text, col)
            cx -= 8
        if pts:
            T(p, QRectF(cx - 200, y - 4, 190, 16), "LATEST LOT", 10.5, FAINT, medium=True, track=1.6,
              align=(Qt.AlignRight, Qt.AlignVCenter))
            T(p, QRectF(cx - 200, y + 11, 190, 28), f(pts[-1].value) + m.unit, 22, TEXT, medium=True, mono=True,
              align=(Qt.AlignRight, Qt.AlignVCenter))
        top = r.top() + 62
        avail = r.bottom() - 12 - top
        self.trend(p, QRectF(r.left(), top, r.width(), avail * 0.57), item, f)
        self.spread_panel(p, QRectF(r.left(), top + avail * 0.57, r.width(), avail * 0.43), item, f)

    def trend(self, p, r, item, f) -> None:
        m = item["m"]
        s = m.series
        pts = s.points if s is not None else []
        x = r.left() + 24
        w = T(p, QRectF(x, r.top(), 300, 16), "LOT BY LOT, OVER TIME", 10.5, DIM, medium=True, track=1.5, elide=False)
        if not pts:
            T(p, QRectF(x, r.top() + 24, r.width() - 48, 20), "No lots to chart in this model's record.", 12, FAINT)
            return
        vals = sorted(pt.value for pt in pts)
        lines = []
        if s.judged:
            lines = [(pts[-1].ucl, "upper limit", "limit"), (pts[-1].center, "centre", "centre"),
                     (pts[-1].lcl, "lower limit", "limit")]
        lo, hi, spec = lot_scale(vals, (pts[-1].lcl, pts[-1].ucl) if s.judged else None, m.limits)
        off = sum(1 for v in vals if v < lo or v > hi)
        note = lot_note(s, off)
        T(p, QRectF(x + w + 12, r.top(), r.width() - w - 60, 16), note, 11.5, FAINT)
        plot = QRectF(r.left() + 78, r.top() + 26, r.width() - 78 - 176, r.height() - 26 - 28)
        t0, t1 = pts[0].start, pts[-1].start
        tspan = (t1 - t0).total_seconds() or 1.0
        X = lambda d: plot.left() + 10 + (plot.width() - 20) * (d - t0).total_seconds() / tspan
        Yraw = lambda v: plot.bottom() - plot.height() * (v - lo) / (hi - lo)
        Y = lambda v: min(max(Yraw(v), plot.top() + 7), plot.bottom() - 7)
        ticks = nice_ticks(lo, hi, 3)
        for t, label in zip(ticks, tick_texts(ticks, f)):
            p.setPen(QtGui.QPen(C(LINE), 1))
            p.drawLine(QPointF(plot.left(), Y(t)), QPointF(plot.right(), Y(t)))
            T(p, QRectF(r.left() + 8, Y(t) - 9, 62, 18), label, 11, FAINT, mono=True, align=(Qt.AlignRight, Qt.AlignVCenter))
        if len(spec) == 2:
            p.setPen(Qt.NoPen)
            p.setBrush(C(GOOD, 20))
            p.drawRect(QRectF(plot.left(), Y(spec[1][0]), plot.width(), Y(spec[0][0]) - Y(spec[1][0])))
        labels = [(v, f"{n} {f(v)}", GOOD, Qt.SolidLine) for v, n in spec]
        labels += [(v, f"{n} {f(v)}", DIM if k == "limit" else FAINT, Qt.DashLine if k == "limit" else Qt.SolidLine)
                   for v, n, k in lines]
        labels.sort(key=lambda a: -a[0])
        spots = []
        for v, _text, col, style in labels:
            p.setPen(QtGui.QPen(C(col, 150 if col == GOOD else 255), 1, style))
            p.drawLine(QPointF(plot.left(), Y(v)), QPointF(plot.right(), Y(v)))
            ty = Y(v)
            if spots and ty - spots[-1] < 14:
                ty = spots[-1] + 14
            spots.append(ty)
        if spots and spots[-1] > plot.bottom() + 4:
            spots = [t - (spots[-1] - plot.bottom() - 4) for t in spots]
        for (_v, text, col, _s), ty in zip(labels, spots):
            T(p, QRectF(plot.right() + 10, ty - 9, 162, 18), text, 11, col, mono=True)
        cut = self.cutoff()
        if cut is not None and t0 < cut <= t1:                   # lots before the chosen period are dimmed
            p.setPen(Qt.NoPen)
            p.setBrush(C(BG1, 175))
            p.drawRect(QRectF(plot.left(), plot.top(), X(cut) - plot.left(), plot.height()))
        months, last = [], None
        for pt in pts:
            if (pt.start.year, pt.start.month) != last:
                last = (pt.start.year, pt.start.month)
                months.append(pt.start.replace(day=1))
        last_x = None                                            # lots bunch up: a label only where it has room
        for d in months[::max(1, len(months) // 6)]:
            if d >= t0 and (last_x is None or X(d) - last_x >= 84):
                last_x = X(d)
                T(p, QRectF(X(d) - 40, plot.bottom() + 6, 80, 16), f"{d:%b %Y}", 11, FAINT, mono=True,
                  align=(Qt.AlignHCenter, Qt.AlignVCenter))
        path = QtGui.QPolygonF([QPointF(X(pt.start), Y(pt.value)) for pt in pts])
        p.setBrush(Qt.NoBrush)
        p.setPen(QtGui.QPen(C(ACCENT, 46), 7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(path)
        p.setPen(QtGui.QPen(C(ACCENT), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(path)
        for pt in pts:
            c = QPointF(X(pt.start), Y(pt.value))
            self.pts.append((c, pt))
            old = cut is not None and pt.end < cut
            if pt.value > hi or pt.value < lo:                   # off the scale: an arrow, the way it went
                d = -1 if pt.value > hi else 1
                p.setPen(Qt.NoPen)
                p.setBrush(C(BAD if pt.ooc else ACCENT, 50))
                p.drawEllipse(c, 13, 13)
                p.setBrush(C(BAD if pt.ooc else ACCENT))
                p.setPen(QtGui.QPen(C(BG1), 2))
                p.drawPolygon(QtGui.QPolygonF([QPointF(c.x(), c.y() + 8 * d), QPointF(c.x() - 7, c.y() - 5 * d),
                                               QPointF(c.x() + 7, c.y() - 5 * d)]))
            elif pt.ooc:
                p.setPen(Qt.NoPen)
                p.setBrush(C(BAD, 50))
                p.drawEllipse(c, 12, 12)
                p.setBrush(C(BAD))
                p.setPen(QtGui.QPen(C(BG1), 2))
                p.drawEllipse(c, 6, 6)
            elif pt.is_open:
                p.setBrush(C(BG1))
                p.setPen(QtGui.QPen(C(ACCENT), 2))
                p.drawEllipse(c, 4.5, 4.5)
            else:
                p.setBrush(C(ACCENT, 110 if old else 255))
                p.setPen(QtGui.QPen(C(BG1), 2))
                p.drawEllipse(c, 4.5, 4.5)
        if cut is not None and t0 < cut <= t1 and X(cut) - plot.left() > 150:
            T(p, QRectF(plot.left() + 8, plot.bottom() - 18, 220, 14), "before the chosen period", 10.5, FAINT)
        focus = self.hover or next(((c, pt) for c, pt in reversed(self.pts) if pt.ooc), None)
        if focus:
            c, pt = focus
            text = (f"{pt.start:%d %b %Y}" + (f" to {pt.end:%d %b}" if pt.end.date() != pt.start.date() else "")
                    + f" · median {f(pt.value)} · {pt.n:,} readings"
                    + (" · outside limits" if pt.ooc else " · still open" if pt.is_open else ""))
            bw = width(text, 12, medium=True) + 24
            bx = min(max(c.x() - bw / 2, plot.left()), plot.right() - bw)
            by = c.y() - 40 if c.y() - 40 > plot.top() - 2 else c.y() + 16
            br = QRectF(bx, by, bw, 26)
            p.setPen(QtGui.QPen(C(BAD if pt.ooc else ACCENT, 170), 1))
            p.setBrush(C(BG3))
            p.drawRoundedRect(br, 8, 8)
            T(p, br, text, 12, TEXT, medium=True, align=(Qt.AlignHCenter, Qt.AlignVCenter), elide=False)

    def spread_panel(self, p, r, item, f) -> None:
        """The strip from the list, enlarged: every reading in the period, against the spec."""
        m, s, h = item["m"], item["s"], item["hist"]
        x = r.left() + 24
        p.setPen(QtGui.QPen(C(LINE), 1))
        p.drawLine(QPointF(x, r.top() + 2), QPointF(r.right() - 24, r.top() + 2))
        w = T(p, QRectF(x, r.top() + 12, 420, 16), f"SPREAD OF THE {s['n']:,} READINGS IN THIS PERIOD", 10.5, DIM,
              medium=True, track=1.5, elide=False)
        T(p, QRectF(x + w + 12, r.top() + 12, r.width() - w - 60, 16),
          "the strip in the list, enlarged · click a bar for its units", 11.5, FAINT)
        if h is None:
            T(p, QRectF(x, r.top() + 40, r.width() - 48, 20), "Too few readings in this period to draw a spread.", 12, FAINT)
            return
        plot = QRectF(r.left() + 78, r.top() + 40, r.width() - 78 - 176, r.height() - 40 - 24)
        lo, hi, bins = h["lo"], h["hi"], h["bins"]
        X = lambda v: plot.left() + plot.width() * (v - lo) / (hi - lo)
        limits = m.limits
        inside = lambda v: len(limits) != 2 or limits[0][0] <= v <= limits[1][0]
        if len(limits) == 2:
            a, b = max(plot.left(), X(limits[0][0])), min(plot.right(), X(limits[1][0]))
            p.setPen(Qt.NoPen)
            p.setBrush(C(GOOD, 22))
            p.drawRect(QRectF(a, plot.top(), b - a, plot.height()))
            for edge, (v, n) in zip((a, b), limits):
                p.setPen(QtGui.QPen(C(GOOD, 190), 1))
                p.drawLine(QPointF(edge, plot.top() - 4), QPointF(edge, plot.bottom()))
                is_max = n.endswith("max")
                T(p, QRectF(edge - 126 if is_max else edge + 6, plot.top() - 2, 120, 14), f"{n} {f(v)}", 10.5, GOOD,
                  mono=True, align=((Qt.AlignRight if is_max else Qt.AlignLeft), Qt.AlignVCenter))
        p.setPen(QtGui.QPen(C(LINE), 1))
        p.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.right(), plot.bottom()))
        top = max(bins) or 1
        bw = plot.width() / len(bins)
        for k, n in enumerate(bins):
            br = QRectF(plot.left() + k * bw + 1.5, plot.top(), bw - 3, plot.height())
            if n:
                mid = lo + (k + 0.5) * (hi - lo) / len(bins)
                hgt = max(3.0, (plot.height() - 6) * n / top)
                p.setPen(Qt.NoPen)
                p.setBrush(C(ACCENT if inside(mid) else BAD, 240))
                p.drawRoundedRect(QRectF(br.left(), plot.bottom() - hgt, br.width(), hgt), 3, 3)
                self.hits.append((br, "bin", k))
        ticks = nice_ticks(lo, hi, 5)
        for t, label in zip(ticks, tick_texts(ticks, f)):
            T(p, QRectF(X(t) - 40, plot.bottom() + 5, 80, 16), label, 11, FAINT, mono=True,
              align=(Qt.AlignHCenter, Qt.AlignVCenter))
        side = [f"mean {s['mean']}{m.unit}", f"std dev {s['sd']}{m.unit}"]
        if s["outside"]:
            side.append(f"{s['outside']}% outside spec")
        tails = h["below"] + h["above"]
        if tails:
            side.append(f"end bars hold {tails:,} beyond")
        if s["left"]:
            side.append(f"left out: {s['left']}")
        for k, text in enumerate(side):
            T(p, QRectF(plot.right() + 10, plot.top() + 2 + k * 17, 164, 16), text, 11, DIM if k < 2 else FAINT, mono=True)

    def measures(self, p, r) -> None:
        card(p, r)
        x, y, w = r.left() + 20, r.top() + 18, r.width() - 40
        T(p, QRectF(x, y, 300, 24), "Every measurement", 17, TEXT, medium=True)
        T(p, QRectF(x, y, w, 24), "click one to chart it", 11.5, FAINT, align=(Qt.AlignRight, Qt.AlignVCenter))
        cols = [0, 78, w * 0.37, w * 0.585, w - 122]             # station, name, mean, spread, lots
        hy = y + 36
        for cx, name in zip(cols, ("STATION", "MEASUREMENT", "MEAN ± STD DEV", "SPREAD", "RECENT LOTS")):
            T(p, QRectF(x + cx, hy, 190, 14), name, 9.5, FAINT, medium=True, track=1.3)
        rh = min(40.0, (r.bottom() - 14 - (hy + 20)) / max(1, len(self.items)))
        for i, item in enumerate(self.items):
            m, s = item["m"], item["s"]
            rr = QRectF(r.left() + 8, hy + 20 + i * rh, r.width() - 16, rh - 3)
            self.hits.append((rr, "measure", i))
            if i == self.sel:
                p.setPen(Qt.NoPen)
                p.setBrush(C(BG3))
                p.drawRoundedRect(rr, 9, 9)
                p.setBrush(C(ACCENT))
                p.drawRoundedRect(QRectF(rr.left(), rr.top() + 7, 3, rr.height() - 14), 1.5, 1.5)
            cy = rr.top()
            T(p, QRectF(x + cols[0], cy, 80, rr.height()), SHORT.get(m.station, m.station), 11.5, DIM)
            T(p, QRectF(x + cols[1], cy, cols[2] - cols[1] - 8, rr.height()), m.name, 13, TEXT, medium=(i == self.sel))
            mean = (f"{s['mean']} ± {s['sd']}{m.unit}" if s["sd"] else f"{s['mean']}{m.unit}" if s["mean"]
                    else "no readings")
            T(p, QRectF(x + cols[2], cy, cols[3] - cols[2] - 8, rr.height()), mean, 11.5,
              TEXT if s["mean"] else FAINT, mono=True)
            self.spread(p, QRectF(x + cols[3], cy + 6, cols[4] - cols[3] - 16, rr.height() - 12), item)
            py = cy + (rr.height() - 20) / 2
            if s["lots_out"] == 0:
                pill(p, x + cols[4], py, "inside limits", GOOD)
            elif s["lots_out"]:
                pill(p, x + cols[4], py, f"{s['lots_out']} of {s['lots']} lots out", BAD)
            elif s["lots"]:
                pill(p, x + cols[4], py, "too few lots", FAINT)

    def spread(self, p, r, item) -> None:
        """Where the readings fall, with the spec window shaded and anything outside it in red."""
        hist, limits = item["hist"], item["m"].limits
        if hist is None:
            T(p, r, "too few readings", 10.5, FAINT)
            return
        lo, hi, bins = hist["lo"], hist["hi"], hist["bins"]
        X = lambda v: r.left() + r.width() * (v - lo) / (hi - lo)
        inside = lambda v: len(limits) != 2 or limits[0][0] <= v <= limits[1][0]
        if len(limits) == 2:
            a, b = max(r.left(), X(limits[0][0])), min(r.right(), X(limits[1][0]))
            p.setPen(Qt.NoPen)
            p.setBrush(C(GOOD, 30))
            p.drawRoundedRect(QRectF(a, r.top(), b - a, r.height()), 3, 3)
            p.setPen(QtGui.QPen(C(GOOD, 190), 1))
            for v in (a, b):
                p.drawLine(QPointF(v, r.top()), QPointF(v, r.bottom()))
        top = max(bins) or 1
        bw = r.width() / len(bins)
        p.setPen(Qt.NoPen)
        for k, n in enumerate(bins):
            if n:
                mid = lo + (k + 0.5) * (hi - lo) / len(bins)
                h = max(2.0, (r.height() - 2) * n / top)
                p.setBrush(C(ACCENT if inside(mid) else BAD, 235))
                p.drawRoundedRect(QRectF(r.left() + k * bw + 0.5, r.bottom() - h, bw - 1, h), 1.2, 1.2)
        if len(limits) != 2:
            p.setPen(QtGui.QPen(C(LINE), 1))
            p.drawLine(QPointF(r.left(), r.bottom()), QPointF(r.right(), r.bottom()))

    def finding_cards(self, p, r) -> None:
        found = self.data.findings
        T(p, QRectF(r.left() + 2, r.top(), 400, 24), "What the data says", 17, TEXT, medium=True)
        more = len(found) - 3
        note = self.data.findings_note
        if more > 0:
            tw = width(f"All {len(found)}  ›", 12, medium=True) + 24
            chip(p, r.right() - tw, r.top() - 1, f"All {len(found)}  ›", self.hits, "view", arg=len(VIEWS) - 1)
            T(p, QRectF(r.left(), r.top(), r.width() - tw - 12, 24), note, 11.5, FAINT, align=(Qt.AlignRight, Qt.AlignVCenter))
        else:
            T(p, QRectF(r.left(), r.top(), r.width() - 2, 24), note, 11.5, FAINT, align=(Qt.AlignRight, Qt.AlignVCenter))
        if not found:
            card(p, QRectF(r.left(), r.top() + 34, r.width(), r.height() - 34))
            T(p, QRectF(r.left() + 22, r.top() + 34, r.width() - 44, r.height() - 34),
              "Nothing found for this model yet. A finding appears when it ran two settings, two resistance windows or "
              "two lasers on the same test and one did clearly better.", 13, DIM, wrap=True)
            return
        gap = 18
        w = (r.width() - 2 * gap) / 3
        for i, fr in enumerate(found[:3]):
            cr = QRectF(r.left() + i * (w + gap), r.top() + 34, w, r.height() - 34)
            card(p, cr)
            x, y, cw = cr.left() + 20, cr.top() + 14, cr.width() - 40
            act = fr["key"] == "yield"
            kw = pill(p, x, y, fr["kind"], ACCENT if act else DIM)
            if fr["worth"] and fr["worth"] != "—":
                T(p, QRectF(x + kw + 10, y, cw - kw - 10, 20), fr["worth"].lstrip("~") + (" to gain" if act else ""), 12,
                  GOOD if act else DIM, mono=True, align=(Qt.AlignRight, Qt.AlignVCenter))
            T(p, QRectF(x, y + 28, cw, 22), fr["statement"], 14.5, TEXT, medium=True)
            f0 = fr["findings"][0] if fr["findings"] else {}
            pair = pair_of(f0)
            by = y + 60
            if pair:
                best = max(v for _l, v, _n in pair)
                lw = max(width(l, 11.5) for l, _v, _n in pair) + 12
                for k, (label, v, n) in enumerate(pair):
                    yy = by + k * 24
                    T(p, QRectF(x, yy, lw, 18), label, 11.5, DIM)
                    track = QRectF(x + lw, yy + 4, cw - lw - 138, 10)
                    p.setPen(Qt.NoPen)
                    p.setBrush(C(BG3))
                    p.drawRoundedRect(track, 5, 5)
                    p.setBrush(C(GOOD if v == best else FAINT))
                    p.drawRoundedRect(QRectF(track.left(), track.top(), max(6.0, track.width() * v / 100.0), 10), 5, 5)
                    T(p, QRectF(track.right() + 10, yy, 128, 18),
                      f"{v:.0f}%" + (f" of {int(n):,} tracks" if n else ""), 11.5, TEXT, mono=True)
                if cr.height() >= 170:
                    T(p, QRectF(x, by + 50, cw, 16), "share of tracks leaving the laser inside their limits", 10.5, FAINT)
            else:
                first = ". ".join(str(f0.get("summary") or "").split(". ")[:2]).rstrip(".") + "."
                T(p, QRectF(x, by - 4, cw, cr.bottom() - 36 - by), first, 12, DIM, wrap=True,
                  align=(Qt.AlignLeft, Qt.AlignTop))
            tx = x
            for tag in fr["tags"]:
                tx += pill(p, tx, cr.bottom() - 32, tag, WARN) + 6
            lever = " · ".join(str(v) for v in (f0.get("lever_label"), f0.get("lead_time")) if v)
            T(p, QRectF(tx, cr.bottom() - 32, cr.right() - 20 - tx, 20), lever, 11, FAINT,
              align=(Qt.AlignRight, Qt.AlignVCenter))

    # ---- interaction -----------------------------------------------------------------------
    def clicked(self, kind, i) -> None:
        if kind == "model":
            self.host.pick_model()
        elif self.data is None:
            return
        elif kind == "period":
            self.period = i
            self.refresh()
        elif kind == "part":
            self.host.open_model(self.data.model, None if i == 0 else self.data.part_choices[i - 1])
        elif kind == "view":
            self.show_view(i)
        elif kind == "readings":
            self.drill(self.items[self.sel], "", None)
        elif kind == "bin":
            self.drill_bin(i)
        elif kind == "clear":
            self.focus = None
            self.apply_lists()
            self.update()
        elif kind == "copy":
            n = self.copy_rows()
            self.host.say(f"{n:,} rows copied — paste them into Excel.")
        elif kind == "export":
            self.host.export_model(self.data)
        elif kind == "pdf":
            key = VIEWS[self.view][1]
            self.host.export_charts(self.chart_rows(), self.data.part or self.data.model,
                                    "final_tests" if key == "final_test" else "units")
        elif kind == "measure":
            self.sel, self.hover = i, None
            self.want = self.items[i]["m"].name
            self.update()

    def _near(self, pos):
        best = min(self.pts, key=lambda a: (a[0] - pos).manhattanLength(), default=None)
        return best if best and (best[0] - pos).manhattanLength() < 22 else None

    def mousePressEvent(self, e):
        pos = e.position() / self.zoom()
        hit = self.hit_at(pos)
        if hit:
            self.clicked(*hit)
        elif self.data is not None and not self.view:            # a dot on the trend: that lot's units
            near = self._near(pos)
            if near:
                self.drill_lot(near[1])

    def mouseMoveEvent(self, e):
        pos = e.position() / self.zoom()
        hit = None if (self.view or self.data is None) else self._near(pos)
        if hit is not self.hover:
            self.hover = hit
            self.update()
        self.setCursor(Qt.PointingHandCursor if hit or self.hit_at(pos) else Qt.ArrowCursor)
