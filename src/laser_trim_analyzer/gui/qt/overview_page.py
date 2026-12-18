"""The plant's page -- where the loss is -- and the page of every finding.

Both are a few headline figures over a list, and a row that names a model opens it. The figures
are `OverviewData`'s (gui/qt/overview_data.py): units at both stations by the one unit rule. The
plant's list can be had four ways: model by model, station by station along the line (the
quality logs beside trim and final test), month by month on each laser -- with each station's final
yield charted a bar a month over it -- and the models the drift watch flags now.
"""
from __future__ import annotations

from typing import Optional

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt

from laser_trim_analyzer.gui.qt import theme
from laser_trim_analyzer.gui.qt.grid import Grid, make_table, show_grid
from laser_trim_analyzer.gui.qt.model_data import Sheet
from laser_trim_analyzer.gui.qt.overview_data import PERIODS, TREND_FEW_UNITS, VIEWS, OverviewData, trend_tip
from laser_trim_analyzer.gui.qt.theme import ACCENT, DIM, FAINT, LINE, TEXT, WARN, C, T, card

M = 28
STATIONS = (("trim", "LASER TRIM"), ("ft", "FINAL TEST"), ("sm", "OUTPUT SMOOTHNESS"), ("money", "LOST AT FINAL TEST"))


class ListPage(theme.Painted):
    """A painted head over one list with a search box and Copy rows. Subclasses say where the
    list starts (`list_top`) and paint the head."""
    list_top = 150
    find_hint = "Find…"

    def __init__(self, host, parent=None):
        super().__init__(parent)
        self.host = host
        self.grid: Optional[Grid] = None
        self.message = ""
        self.table = make_table(self)
        self.table.hide()
        self.table.doubleClicked.connect(self._open_row)
        self.search = QtWidgets.QLineEdit(self, placeholderText=self.find_hint)
        self.search.setClearButtonEnabled(True)
        self.search.hide()
        self.search.textChanged.connect(lambda _t: self.narrow())

    def set_sheet(self, sheet: Sheet) -> None:
        self.grid = Grid(sheet)
        show_grid(self.table, self.grid, widest=560)
        self.narrow()
        self.place()
        self.table.show()
        self.search.show()
        self.update()

    def keep(self):
        return None

    def narrow(self) -> None:
        if self.grid is not None:
            self.grid.apply(self.search.text(), None, self.keep())
            self.update()

    export_label: Optional[str] = None                   # a second button beside Copy rows, if any
    EXPORT_W = 160

    def place(self) -> None:
        W, H = self.logical()
        top = self.list_top
        self.table.setGeometry(self.box(M + 10, top + 66, W - 2 * M - 20, H - top - 66 - 44 - 12))
        more = self.EXPORT_W + 12 if self.export_label else 0
        self.search.setGeometry(self.box(W - M - 132 - more - 330, top + 10, 318, 36))

    def resizeEvent(self, _e):
        self.place()

    def _open_row(self, index) -> None:
        row = self.grid.view[index.row()]
        rec = self.grid.record(index.row())
        has_model = any(c.title == "Model" for c in self.grid.sheet.cols)
        model = (rec or {}).get("model") or (row[self.grid.sheet.col("Model")] if has_model else None)
        if model:                                     # a station or a month is not a model: nothing opens
            self.host.open_model(model)

    def list_head(self, p, W, H, title: str, hint: str, views=None, view: int = 0) -> None:
        """The list's heading: its title -- or, with `views`, a switch between the lists -- the
        row count, Copy rows, and a line under the list saying how it is counted."""
        top = self.list_top
        r = QRectF(M, top, W - 2 * M, H - top - 44)
        card(p, QRectF(r.left(), r.top() + 56, r.width(), r.height() - 56))
        x = r.left() + 2
        if views:
            x = theme.segments(p, views, view, self.hits, "view", left=x, y=r.top() + 6, strong=False).right() + 14
        else:
            x += T(p, QRectF(x, r.top() + 8, 560, 36), title, 24, TEXT, medium=True, elide=False) + 14
        T(p, QRectF(x, r.top() + 16, 300, 24), f"{len(self.grid.view):,} rows" if self.grid else "", 13, DIM, elide=False)
        if self.grid is not None:
            theme.button(p, QRectF(r.right() - 120, r.top() + 10, 120, 36), "Copy rows", self.hits, "copy")
            if self.export_label:
                theme.button(p, QRectF(r.right() - 120 - 12 - self.EXPORT_W, r.top() + 10, self.EXPORT_W, 36),
                             self.export_label, self.hits, "export", primary=False)
        T(p, QRectF(M, H - 30, W - 2 * M, 18), hint, 11.5, FAINT)

    def clicked(self, kind, arg) -> None:
        if kind == "copy" and self.grid is not None:
            picked = sorted(ix.row() for ix in self.table.selectionModel().selectedRows())
            QtWidgets.QApplication.clipboard().setText(self.grid.tsv(picked or None))
            self.host.say(f"{len(picked) or len(self.grid.view):,} rows copied — paste them into Excel.")


class OverviewPage(ListPage):
    list_top = 262
    find_hint = "Find a model…"
    export_label = "Export summary"                      # the four figures and the lists, in Excel
    CHART_H = 214                                        # the month chart, over the Month by month list

    def __init__(self, host, parent=None):
        super().__init__(host, parent)
        self.data: Optional[OverviewData] = None
        self.period = 1                                  # 90 days
        self.view = 0                                    # model by model
        self.message = "Working out the plant's numbers…"

    def set_data(self, data: OverviewData) -> None:
        self.data, self.message = data, ""
        self.set_sheet(data.views[VIEWS[self.view][0]])

    def set_message(self, text: str) -> None:
        self.message = text
        self.update()

    def charted(self) -> bool:
        """Whether the month chart is drawn: on Month by month, when a station has a month to show."""
        return VIEWS[self.view][0] == "months" and self.data is not None and bool(self.data.month_trends)

    def place(self) -> None:
        super().place()
        if self.charted():                               # the list moves down below the chart, never under it
            W, H = self.logical()
            top = self.list_top + 66 + self.CHART_H
            self.table.setGeometry(self.box(M + 10, top, W - 2 * M - 20, H - top - 44 - 12))

    def month_chart(self, p, r) -> None:
        """V6's company trend and its mini trends, on the unit rule (2026-12-17): a panel a station,
        a bar a month, oldest on the left, one 0-100% scale for all of them. The newest month is solid,
        a month with fewer than TREND_FEW_UNITS units faint, a month with none a tick, never a zero.
        Hover a bar for its figures; click it to find its row in the list."""
        panels = self.data.month_trends
        T(p, QRectF(r.left(), r.top(), r.width(), 16),
          f"Final yield by month — a bar a month, oldest on the left, one 0–100% scale · faint: fewer than "
          f"{TREND_FEW_UNITS} units that month · hover a bar for its figures, click it for its row", 11, FAINT)
        gap = 22
        pw = (r.width() - gap * (len(panels) - 1)) / len(panels)
        for i, panel in enumerate(panels):
            self.trend_panel(p, QRectF(r.left() + i * (pw + gap), r.top() + 26, pw, r.height() - 26), panel)

    def trend_panel(self, p, pr, panel) -> None:
        title, pts = panel["title"], panel["points"]
        T(p, QRectF(pr.left(), pr.top(), pr.width(), 14), title.upper(), 10.5, DIM, medium=True, track=1.4)
        last = next(((m, v, u) for m, v, u in reversed(pts) if v is not None and u), None)
        if last:
            bw = T(p, QRectF(pr.left(), pr.top() + 16, 140, 30), f"{last[1]:.1f}%", 22, TEXT, medium=True, elide=False)
            T(p, QRectF(pr.left() + bw + 8, pr.top() + 25, pr.width() - bw - 8, 18), "final yield", 11.5, DIM)
            T(p, QRectF(pr.left(), pr.top() + 46, pr.width(), 14), f"{last[0]} · {last[2]:,} units", 10.5, DIM)
        area = QRectF(pr.left() + 30, pr.top() + 68, pr.width() - 30, pr.height() - 68 - 16)
        for v in (50, 100):                              # the shared scale, said on every panel
            y = area.bottom() - area.height() * v / 100
            p.setPen(QtGui.QPen(C(LINE), 1))
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            T(p, QRectF(pr.left(), y - 6, 26, 12), f"{v}%", 9, FAINT, align=(Qt.AlignRight, Qt.AlignVCenter))
        n = len(pts)
        slot = area.width() / n
        bw = max(1.5, min(slot * 0.72, 22.0))
        p.setPen(Qt.NoPen)
        for k, pt in enumerate(pts):
            month, pct, units = pt
            sx = area.left() + k * slot
            bx = sx + (slot - bw) / 2
            if pct is None or not units:                 # a month with none: a tick, not a zero bar
                p.setBrush(C(FAINT, 90))
                p.drawRoundedRect(QRectF(bx, area.bottom() - 2, bw, 2), 1, 1)
            else:
                h = max(2.0, area.height() * pct / 100)
                alpha = 60 if units < TREND_FEW_UNITS else (255 if k == n - 1 else 150)
                p.setBrush(C(ACCENT, alpha))
                p.drawRoundedRect(QRectF(bx, area.bottom() - h, bw, h), 2, 2)
            self.hits.append((QRectF(sx, area.top(), slot, area.height()), "month",
                              (month.split(" (")[0], trend_tip(title, pt))))
        T(p, QRectF(area.left(), area.bottom() + 3, 90, 12), pts[0][0].split(" (")[0], 9.5, FAINT)
        if n > 1:
            T(p, QRectF(area.right() - 90, area.bottom() + 3, 90, 12), pts[-1][0].split(" (")[0], 9.5, FAINT,
              align=(Qt.AlignRight, Qt.AlignVCenter))

    def mouseMoveEvent(self, e):
        super().mouseMoveEvent(e)
        hit = self.hit_at(e.position() / self.zoom())
        if hit and hit[0] == "month":
            QtWidgets.QToolTip.showText(e.globalPosition().toPoint(), hit[1][1], self)
        else:
            QtWidgets.QToolTip.hideText()

    def paint(self, p, W, H) -> None:
        d = self.data
        T(p, QRectF(M, 22, 300, 14), "THE PLANT", 10.5, FAINT, medium=True, track=1.6)
        nw = T(p, QRectF(M, 36, 600, 42), "Where the loss is", 34, TEXT, medium=True, elide=False)
        T(p, QRectF(M + nw + 18, 45, 500, 20), self.message or (d.span if d else ""), 12.5, DIM)
        r = theme.segments(p, [n for n, _d in PERIODS], self.period, self.hits, "period", right=W - M, y=36)
        T(p, QRectF(r.left() - 80, r.top(), 70, 38), "PERIOD", 10.5, FAINT, medium=True, track=1.6,
          align=(Qt.AlignRight, Qt.AlignVCenter))
        gap = 20
        w = (W - 2 * M - 3 * gap) / 4
        for i, (key, label) in enumerate(STATIONS):
            cr = QRectF(M + i * (w + gap), 96, w, 146)
            card(p, cr)
            tile = (d.tiles[key] if d else {"big": "…", "unit": "", "word": "", "small": ""})
            x, y = cr.left() + 20, cr.top() + 16
            T(p, QRectF(x, y, w - 40, 14), label, 10.5, DIM, medium=True, track=1.6)
            bw = T(p, QRectF(x, y + 20, w - 40, 46), tile["big"], 38, TEXT, medium=True, elide=False)
            if tile["unit"]:
                T(p, QRectF(x + bw + 3, y + 37, 20, 24), tile["unit"], 18, DIM, medium=True, elide=False)
            T(p, QRectF(x + bw + (24 if tile["unit"] else 9), y + 39, 160, 22), tile["word"], 13, DIM)
            T(p, QRectF(x, y + 74, w - 40, 50), tile["small"], 11.5, DIM, wrap=True, align=(Qt.AlignLeft, Qt.AlignTop))
        hint = HINTS[VIEWS[self.view][0]]
        if VIEWS[self.view][0] == "drift" and d is not None:
            hint = f"{d.drift_note} · {hint}"            # which empty an empty list is, always said
        self.list_head(p, W, H, VIEWS[self.view][1], hint, views=[t for _k, t in VIEWS], view=self.view)
        if self.charted():
            self.month_chart(p, QRectF(M + 18, self.list_top + 70, W - 2 * M - 36, self.CHART_H - 12))
        if d is not None and d.failed:
            T(p, QRectF(M, H - 30, W - 2 * M, 18), "Could not be worked out, so it is missing here, not zero: "
              + "; ".join(f"{k} ({v})" for k, v in d.failed.items()), 12, WARN, medium=True)

    def clicked(self, kind, arg) -> None:
        if kind == "period" and arg != self.period:
            self.period = arg
            self.host.load_overview(PERIODS[arg][1])
        elif kind == "view" and arg != self.view:
            self.view = arg
            if self.data is not None:
                self.search.clear()
                self.set_sheet(self.data.views[VIEWS[arg][0]])
            self.update()
        elif kind == "export" and self.data is not None:
            self.host.export_summary(self.data)
        elif kind == "month":                            # a bar of the month chart: its row in the list
            self.search.setText(arg[0])
        else:
            super().clicked(kind, arg)


HINTS = {
    "models": ("Units, not files: a unit is a model, a shop number and a day at the laser; at final test it passes "
               "only when every test it needs passes · the “Lost at …” columns are your quality logs · "
               "double-click a model to open its page"),
    "line": ("Laser trim and final test are the app's own unit counts; the other stations are your quality logs "
             "(Settings ▸ Files to read) · a return is counted only when it came back for a problem with the unit"),
    "months": ("A unit is counted in the month of its first cut, on the laser that cut it first; final test by the "
               "month of a unit's first test · at least the last 12 months, whatever the period"),
    "drift": ("whatever the period: the average of a model's last few lots (up to 5) against its normal when "
              "the watch was trained · Settings ▸ Drift alerts sets how readily it flags · double-click a model for its page"),
}


class FindingsPage(ListPage):
    list_top = 96
    find_hint = "Find a model, a setting, a word…"

    def __init__(self, host, parent=None):
        super().__init__(host, parent)
        self.kinds, self.kind = ["All"], 0
        self.message = "Reading the findings…"

    def set_sheet(self, sheet: Sheet) -> None:
        seen = []
        for r in sheet.rows:
            if r[0] not in seen:
                seen.append(r[0])
        self.kinds, self.kind, self.message = ["All"] + seen, 0, ""
        super().set_sheet(sheet)

    def keep(self):
        if self.kind == 0:
            return None
        want = self.kinds[self.kind]
        return lambda r: r[0] == want

    def paint(self, p, W, H) -> None:
        T(p, QRectF(M, 22, 300, 14), "THE PLANT", 10.5, FAINT, medium=True, track=1.6)
        nw = T(p, QRectF(M, 36, 600, 42), "What the data says", 34, TEXT, medium=True, elide=False)
        T(p, QRectF(M + nw + 18, 45, 420, 20), self.message, 12.5, DIM)
        if len(self.kinds) > 1:
            theme.segments(p, self.kinds, self.kind, self.hits, "kind", right=W - M, y=36, strong=False)
        self.list_head(p, W, H, "Findings" if self.kind == 0 else self.kinds[self.kind],
                       "Worked out from the data on file, and again for a model whenever new files of it are read "
                       "in · “Worth” says what it is counted in · double-click a row to open its model")

    def clicked(self, kind, arg) -> None:
        if kind == "kind":
            self.kind = arg
            self.narrow()
        else:
            super().clicked(kind, arg)
