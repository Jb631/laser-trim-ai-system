"""The plant's page -- where the loss is -- and the page of every finding.

Both are a few headline figures over a list, and a row that names a model opens it. The figures
are `OverviewData`'s (gui/qt/overview_data.py): units at both stations by the one unit rule. The
plant's list can be had three ways: model by model, station by station along the line (the
quality logs beside trim and final test), and month by month on each laser.
"""
from __future__ import annotations

from typing import Optional

from PySide6 import QtWidgets
from PySide6.QtCore import QRectF, Qt

from laser_trim_analyzer.gui.qt import theme
from laser_trim_analyzer.gui.qt.grid import Grid, make_table, show_grid
from laser_trim_analyzer.gui.qt.model_data import Sheet
from laser_trim_analyzer.gui.qt.overview_data import PERIODS, VIEWS, OverviewData
from laser_trim_analyzer.gui.qt.theme import DIM, FAINT, TEXT, WARN, T, card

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
