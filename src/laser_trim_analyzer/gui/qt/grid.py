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
from PySide6.QtCore import Qt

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

    # ---- Qt's side -------------------------------------------------------------------------
    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.view)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.cols)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return self.cols[section].title
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        col = self.cols[index.column()]
        v = self.view[index.row()][index.column()]
        if role == Qt.DisplayRole:
            return col.show(v)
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
    t.verticalHeader().setDefaultSectionSize(30)
    t.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    t.horizontalHeader().setHighlightSections(False)
    t.setSortingEnabled(True)
    return t


def show_grid(table: QtWidgets.QTableView, grid: Grid, *, widest: int = 340) -> None:
    """Put `grid` in `table` with columns as wide as their contents (up to `widest`), unsorted."""
    table.setSortingEnabled(False)                 # or setModel re-sorts by the previous list's column
    table.setModel(grid)
    table.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)
    table.setSortingEnabled(True)
    fm = QtGui.QFontMetrics(theme.font(13))
    hm = QtGui.QFontMetrics(theme.font(11.5))
    for k, col in enumerate(grid.cols):            # measured from a sample: 30,000 rows must not stall the page
        sample = grid.view[:200]
        w = max([hm.horizontalAdvance(col.title) + 30] + [fm.horizontalAdvance(col.show(r[k])) + 26 for r in sample])
        table.setColumnWidth(k, min(max(w, 70), widest))
