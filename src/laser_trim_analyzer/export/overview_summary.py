"""The plant summary workbook: the Overview's own figures, in Excel (2026-12-17).

V5's Dashboard had an "Export Summary" workbook built on per-FILE pass rates; it went with the V5
screens. This replaces it on the unit rule, and works nothing out itself: it writes what an
`OverviewData` already holds -- the four figures at the top of the Overview for its period, then its
lists (model by model, the stations along the line that its cards show, station by station, month by
month, the drift watch), cell for cell as the screen shows them. So the workbook can never disagree
with the screen.

Numbers stay numbers (Excel can add them): a Station by station cell that reads "530 of 600 · 88%"
is written as three -- lost, checked, lost % -- so the sheet can be added up and sorted. A part the
Overview could not work out is named on the Summary sheet and in its own sheet -- never written as an
empty list, which would read as "no loss".
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# The Overview's four figures, in the order the screen shows them, and its name for each.
FIGURES = (("trim", "Laser trim"), ("ft", "Final test"), ("sm", "Smoothness"),
           ("money", "Lost at final test"))
# Which Overview part fills each list, as OverviewData.failed names it.
PART_OF = {"models": "model by model", "line": "station by station", "months": "month by month",
           "drift": "drift watch"}


def _cell(col, value):
    """A list's value as Excel should hold it: numbers and dates as themselves, yes/no as a
    true/false, anything else as the words the screen shows."""
    if value is None or value == "":
        return None
    if col.numeric or col.kind == "date":
        return value
    if col.kind == "flag":
        return bool(value)
    return col.show(value)


def _columns(cols):
    """Each list column as the sheet's columns: a Station by station cell is three numbers."""
    out = []
    for c in cols:
        if c.kind == "loss":
            out += [(f"{c.title} lost", "int", None, lambda v: None if v is None else v.lost),
                    (f"{c.title} checked", "int", None, lambda v: None if v is None else v.checked),
                    (f"{c.title} lost %", "pct", None, lambda v: None if v is None else v.rate)]
        else:
            out.append((c.title, c.kind, c.dec, lambda v, c=c: _cell(c, v)))
    return out


def export_overview_summary(data, out_path, *, written: Optional[datetime] = None) -> Path:
    """Write `data` (an OverviewData) to `out_path` as the plant summary workbook."""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    from laser_trim_analyzer.export.excel import keep_text_as_text
    from laser_trim_analyzer.gui.qt.overview_data import VIEWS

    out = Path(out_path)
    bold = Font(bold=True)
    wb = Workbook()
    try:
        ws = wb.active
        ws.title = "Summary"
        ws.append(["Laser Trim Analyzer — where the loss is"])
        ws["A1"].font = Font(bold=True, size=14)
        ws.append(["Period", data.span])
        ws.append(["Written", f"{(written or datetime.now()):%Y-%m-%d %H:%M}"])
        ws.append(["Counted", "Units, not files: a unit's result is its last test of each kind. "
                              "These are the Overview's own figures for the same period."])
        ws.append([])
        ws.append(["Station", "Figure", "", "What it counts"])
        for c in ws[ws.max_row]:
            c.font = bold
        for key, name in FIGURES:
            tile = data.tiles[key]
            ws.append([name, f"{tile['big']}{tile['unit']}", tile["word"], tile["small"]])
        if data.failed:
            ws.append([])
            ws.append(["Could not be worked out, so it is missing here, not zero"])
            ws[f"A{ws.max_row}"].font = bold
            for part, why in data.failed.items():
                ws.append([part, why])
        ws.append([])
        ws.append(["Drift watch", data.drift_note])       # which empty an empty Drift watch sheet is
        ws.append(["The lists", "One sheet each, as the Overview shows them: " +
                   ", ".join(title for _k, title in VIEWS) + "; and the stations along the line, as the cards "
                   "over Station by station show them. A Station by station cell is three numbers: lost, "
                   "checked and the rate."])
        for letter, width in (("A", 22), ("B", 34), ("C", 14), ("D", 110)):
            ws.column_dimensions[letter].width = width

        lists = []
        for key, title in VIEWS:                  # the stations the cards show come before their list
            if key == "line":
                lists.append((data.stations, "Stations along the line", PART_OF[key]))
            lists.append((data.views[key], title, PART_OF[key]))
        for sheet, title, part in lists:
            w = wb.create_sheet(title)
            why = data.failed.get(part)
            if why is not None:
                w.append([f"{title} could not be worked out, so it is missing here, not zero: {why}"])
                continue
            cols = _columns(sheet.cols)
            spans = [len(_columns([c])) for c in sheet.cols]
            w.append([t for t, _k, _dec, _get in cols])
            for c in w[1]:
                c.font = bold
            for row in sheet.rows:
                cells, k = [], 0
                for v, n in zip(row, spans):
                    cells += [get(v) for _t, _kind, _dec, get in cols[k:k + n]]
                    k += n
                w.append(cells)
            for i, (t, kind, dec, _get) in enumerate(cols, start=1):
                letter = get_column_letter(i)
                if kind == "date":
                    fmt = "yyyy-mm-dd"
                elif kind == "int":
                    fmt = "#,##0"
                elif kind in ("num", "pct"):
                    dec = (1 if kind == "pct" else 3) if dec is None else dec
                    fmt = "#,##0" + ("." + "0" * dec if dec else "")
                else:
                    fmt = None
                if fmt:
                    for (cell,) in w.iter_rows(min_row=2, min_col=i, max_col=i):
                        cell.number_format = fmt
                w.column_dimensions[letter].width = min(max(len(t) + 2, 12), 48)
            w.freeze_panes = "A2"
        keep_text_as_text(wb)                   # text from files never becomes a formula
        wb.save(out)
    finally:
        wb.close()
    logger.info("plant summary written to %s", out)
    return out
