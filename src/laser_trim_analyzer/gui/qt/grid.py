"""One list: the table model every list on the new screens shares.

A list is a `Sheet` (gui/qt/model_data): columns that know how to show a value, and rows. The
model sorts by the VALUE (a date as a date, a number as a number, blanks always last), narrows to
the rows that contain every word typed in the search box, to a period, and to a drill-down -- and
hands the rows back as tab-separated text, the way Excel takes a paste.
"""
from __future__ import annotations

from datetime import datetime
from typing import Callable, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QRectF, Qt

from laser_trim_analyzer.gui.qt import theme
from laser_trim_analyzer.gui.qt.model_data import Sheet

_TONE = {"PASS": theme.GOOD, "PASSED": theme.GOOD, "yes": theme.GOOD,
         "FAIL": theme.BAD, "FAILED": theme.BAD, "ERROR": theme.BAD, "PROCESSING_FAILED": theme.BAD,
         "WARNING": theme.WARN, "UNTRIMMED": theme.DIM}


class Grid(QtCore.QAbstractTableModel):
    def __init__(self, sheet: Sheet, parent=None):
        super().__init__(parent)
        self.sheet = sheet
        self.cols = sheet.cols
        self.view: List[list] = list(sheet.rows)
        self._place = {id(r): i for i, r in enumerate(sheet.rows)}     # the list's own order (newest first)
        self._sort: Optional[tuple] = None
        self._hay: dict = {}
        self.headings: dict = {}          # column -> its title on two lines, where show_grid broke it

    # ---- Qt's side -------------------------------------------------------------------------
    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.view)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.cols)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return self.headings.get(section, self.cols[section].title)
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        col = self.cols[index.column()]
        v = self.view[index.row()][index.column()]
        if role == Qt.DisplayRole:
            return col.show(v)
        if role == Qt.UserRole:                       # what a drawn cell (LossCell) draws
            return v
        if role == Qt.ToolTipRole and col.kind == "loss" and v is not None:
            rank = f" · #{v.rank} here by count lost" if v.rank else ""
            what = "returned for a problem with the unit" if v.checked is None else "lost of checked, and the rate"
            return f"{self.view[index.row()][0]}, {col.title}: {col.show(v)} ({what}){rank}"
        if role == Qt.ToolTipRole:                    # words cut short by the column read in full on hover
            text = col.show(v)
            return text if (not col.numeric and text not in ("", "—")) else None
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignVCenter | (Qt.AlignRight if col.right else Qt.AlignLeft))
        if role == Qt.ForegroundRole:
            text = col.show(v)
            if col.kind in ("status", "flag") and text in _TONE:
                return QtGui.QColor(_TONE[text])
            if text.startswith("no:") or text in ("—", ""):
                return QtGui.QColor(theme.FAINT if text in ("—", "") else theme.WARN)
        if role == Qt.FontRole and col.right:
            return theme.font(12.5, mono=True)
        return None

    def sort(self, column, order=Qt.AscendingOrder):
        # Qt asks for column -1 when sorting is switched on and no heading is picked. That is the
        # list's own order -- never Python's "-1 = the last column", which sorted every list by
        # its file path the moment it opened.
        self._sort = None if column < 0 else (column, order)
        self.layoutAboutToBeChanged.emit()
        self._order()
        self.layoutChanged.emit()

    # ---- the list's side ---------------------------------------------------------------------
    def _order(self) -> None:
        if self._sort is None:
            self.view.sort(key=lambda r: self._place.get(id(r), 0))
            return
        k, order = self._sort
        have = [r for r in self.view if r[k] not in (None, "")]
        blank = [r for r in self.view if r[k] in (None, "")]
        kind = self.cols[k].kind

        def key(r):
            v = r[k]
            if kind == "loss":                     # by count lost, as the station's ranks are
                return (0, v.lost, v.rate or 0.0, "")
            if kind == "cell":                     # a figure already written out: "1,004.5"
                try:
                    return (0, float(str(v).replace(",", "").replace("$", "").replace("%", "")), "")
                except ValueError:
                    return (1, 0.0, str(v))
            if isinstance(v, (int, float, datetime)) and not isinstance(v, bool):
                return (0, v, "")
            return (1, 0, str(v).lower())
        try:
            have.sort(key=key, reverse=order == Qt.DescendingOrder)
        except TypeError:                          # a column of mixed kinds: as text
            have.sort(key=lambda r: str(r[k]).lower(), reverse=order == Qt.DescendingOrder)
        self.view = have + blank                   # blanks last, whichever way it is sorted

    def haystack(self, row) -> str:
        key = id(row)
        if key not in self._hay:
            self._hay[key] = " ".join(c.show(v) for c, v in zip(self.cols, row)).lower()
        return self._hay[key]

    def apply(self, words: str = "", cutoff: Optional[datetime] = None,
              keep: Optional[Callable[[list], bool]] = None) -> None:
        """Narrow to the period, to `keep` (a drill-down), and to the rows holding every word."""
        rows = self.sheet.in_period(cutoff)
        if keep is not None:
            rows = [r for r in rows if keep(r)]
        for w in words.lower().split():
            rows = [r for r in rows if w in self.haystack(r)]
        self.beginResetModel()
        self.view = rows
        self._order()
        self.endResetModel()

    def tsv(self, rows: Optional[List[int]] = None) -> str:
        """The rows shown (or the picked ones), with their headings, as tab-separated text."""
        picked = self.view if rows is None else [self.view[i] for i in rows]
        clean = lambda s: str(s).replace("\t", " ").replace("\n", " ")
        lines = ["\t".join(clean(c.title) for c in self.cols)]
        for r in picked:
            lines.append("\t".join("" if v is None else clean(c.show(v)).replace("—", "") for c, v in zip(self.cols, r)))
        return "\n".join(lines)

    def record(self, view_row: int):
        """What opens this row's chart (model_data's `record`), or None."""
        return self.sheet.record.get(id(self.view[view_row]))


class LossCell(QtWidgets.QStyledItemDelegate):
    """A Station by station cell, drawn as James saw it on 2026-12-16: what the model lost there of
    what was checked, the rate at the right, and a bar under them on one 0-100% scale (the same scale
    in every cell) -- red, on a red ground, for the three models that lose the most at that station."""

    def paint(self, painter, option, index):
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""                                  # the row's ground and selection, without the words
        style = opt.widget.style() if opt.widget is not None else QtWidgets.QApplication.style()
        style.drawControl(QtWidgets.QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        v = index.data(Qt.UserRole)
        r = QRectF(option.rect).adjusted(6, 3, -8, -3)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        if v is None:
            painter.setPen(QtGui.QColor(theme.FAINT))
            painter.setFont(theme.font(12.5))
            painter.drawText(r.adjusted(8, 0, 0, 0), int(Qt.AlignLeft | Qt.AlignVCenter), "—")
            painter.restore()
            return
        if v.worst:
            painter.setPen(Qt.NoPen)
            painter.setBrush(theme.C(theme.BAD, 30))
            painter.drawRoundedRect(r, 6, 6)
        line = QRectF(r.left() + 8, r.top() + 3, r.width() - 16, 18)
        big = theme.font(13, medium=True, mono=True)
        painter.setFont(big)
        painter.setPen(QtGui.QColor(theme.TEXT if v.lost else theme.DIM))
        lost = f"{v.lost:,}"
        painter.drawText(line, int(Qt.AlignLeft | Qt.AlignVCenter), lost)
        x = line.left() + QtGui.QFontMetrics(big).horizontalAdvance(lost) + 6
        painter.setFont(theme.font(11.5))
        painter.setPen(QtGui.QColor(theme.DIM))
        rest = "units" if v.checked is None else f"of {v.checked:,}"
        painter.drawText(QRectF(x, line.top(), line.right() - x, line.height()), int(Qt.AlignLeft | Qt.AlignVCenter), rest)
        rate = v.rate
        if rate is not None:
            text = v.rate_words
            painter.setFont(theme.font(11.5, mono=True))
            painter.setPen(QtGui.QColor(theme.TEXT if v.worst else theme.DIM))
            painter.drawText(line, int(Qt.AlignRight | Qt.AlignVCenter), text)
            bar = QRectF(line.left(), r.bottom() - 9, line.width(), 4)
            painter.setPen(Qt.NoPen)
            painter.setBrush(theme.C(theme.BG3))
            painter.drawRoundedRect(bar, 2, 2)
            if v.lost:
                painter.setBrush(theme.C(theme.BAD if v.worst else theme.ACCENT))
                painter.drawRoundedRect(QRectF(bar.left(), bar.top(), max(3.0, bar.width() * min(rate, 100.0) / 100.0), 4), 2, 2)
        painter.restore()


ROW_H, LOSS_ROW_H = 30, 44            # a list's rows; a list of loss cells has a bar under its words


def make_table(parent) -> QtWidgets.QTableView:
    """A list as every page shows it: whole-row selection, click a heading to sort, no grid lines."""
    t = QtWidgets.QTableView(parent)
    t.setAlternatingRowColors(True)
    t.setShowGrid(False)
    t.setWordWrap(False)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(ROW_H)
    t.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    t.horizontalHeader().setHighlightSections(False)
    t.setSortingEnabled(True)
    return t


def two_lines(title: str, width: Callable[[str], int]) -> str:
    """`title` broken at the space that leaves its longer line shortest; one word stays as it is.

    `width` measures a piece of text (the heading font's, on the screen). The words are never
    changed -- only where the line turns -- so "Units failed at final test" reads the same.
    """
    words = title.split(" ")
    best, best_w = title, width(title)
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        w = max(width(a), width(b))
        if w < best_w:
            best, best_w = f"{a}\n{b}", w
    return best


_HEAD_PAD = 30          # the heading's own padding (8 + 8) and room for the sort arrow
_HEAD_FRAME = 19        # above and below a heading's text: 9 + 9 padding and the 1px rule (theme.QSS)


def show_grid(table: QtWidgets.QTableView, grid: Grid, *, widest: int = 340) -> None:
    """Put `grid` in `table`, unsorted, each column as wide as its CONTENTS (up to `widest`).

    A heading longer than its column's contents turns onto a second line rather than widening the
    column: nine columns of four-digit numbers under one-line headings ran 1,400 px wide and put
    the plant list's last figures behind a sideways scroll on every screen (2026-12-17). A heading
    that already fits is left on one line, and a list with none broken keeps its one-line row.
    """
    fm = QtGui.QFontMetrics(theme.font(13))
    hm = QtGui.QFontMetrics(theme.font(11.5))
    sample = grid.view[:200]                       # measured from a sample: 30,000 rows must not stall the page
    widths, grid.headings = [], {}
    for k, col in enumerate(grid.cols):
        pad = 46 if col.kind == "loss" else 26     # a drawn cell's own margins and the gap after its count
        w = max([70] + [fm.horizontalAdvance(col.show(r[k])) + pad for r in sample])
        head = col.title
        if hm.horizontalAdvance(head) + _HEAD_PAD > w:
            head = two_lines(col.title, hm.horizontalAdvance)
            if head != col.title:
                grid.headings[k] = head
        w = max(w, max(hm.horizontalAdvance(line) for line in head.split("\n")) + _HEAD_PAD)
        widths.append(min(w, widest))
    table.setSortingEnabled(False)                 # or setModel re-sorts by the previous list's column
    table.setModel(grid)
    # A table keeps its per-column cell drawers across lists: the last list's go, this one's come.
    for k in getattr(table, "_loss_cols", []):
        table.setItemDelegateForColumn(k, None)
    table._loss_cols = [k for k, col in enumerate(grid.cols) if col.kind == "loss"]
    if table._loss_cols and getattr(table, "_loss_cell", None) is None:
        table._loss_cell = LossCell(table)        # kept on the table: Qt does not own a delegate
    for k in table._loss_cols:
        table.setItemDelegateForColumn(k, table._loss_cell)
    table.verticalHeader().setDefaultSectionSize(LOSS_ROW_H if table._loss_cols else ROW_H)
    header = table.horizontalHeader()
    header.setSortIndicator(-1, Qt.AscendingOrder)
    header.setMinimumHeight(hm.lineSpacing() * 2 + _HEAD_FRAME if grid.headings else 0)
    table.setSortingEnabled(True)
    for k, w in enumerate(widths):
        table.setColumnWidth(k, w)
