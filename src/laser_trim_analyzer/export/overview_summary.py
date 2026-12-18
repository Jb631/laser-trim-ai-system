"""The plant summary workbook: the Overview's own figures, in Excel (2026-12-17).

V5's Dashboard had an "Export Summary" workbook built on per-FILE pass rates; it went with the V5
screens. This replaces it on the unit rule, and works nothing out itself: it writes what an
`OverviewData` already holds -- the four figures at the top of the Overview for its period, then its
three lists (model by model, station by station, month by month), cell for cell as the screen shows
them. So the workbook can never disagree with the screen.

Numbers stay numbers (Excel can add them); a part the Overview could not work out is named on the
Summary sheet and in its own sheet -- never written as an empty list, which would read as "no loss".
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
PART_OF = {"models": "model by model", "line": "station by station", "months": "month by month"}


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


def _append(ws, values) -> None:
    """ws.append, with every piece of text kept as text. openpyxl stores a string that starts with
    "=" as a live formula, and model names, log words and error messages come from files -- a file
    named "=HYPERLINK(...)" must read as its name in Excel, never run."""
    ws.append(values)
    for cell in ws[ws.max_row]:
        if isinstance(cell.value, str) and cell.value.startswith("="):
            cell.data_type = "s"


def export_overview_summary(data, out_path, *, written: Optional[datetime] = None) -> Path:
    """Write `data` (an OverviewData) to `out_path` as the plant summary workbook."""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    from laser_trim_analyzer.gui.qt.overview_data import VIEWS

    out = Path(out_path)
    bold = Font(bold=True)
    wb = Workbook()
    try:
        ws = wb.active
        ws.title = "Summary"
        _append(ws, ["Laser Trim Analyzer — where the loss is"])
        ws["A1"].font = Font(bold=True, size=14)
        _append(ws, ["Period", data.span])
        _append(ws, ["Written", f"{(written or datetime.now()):%Y-%m-%d %H:%M}"])
        _append(ws, ["Counted", "Units, not files: a unit's result is its last test of each kind. "
                              "These are the Overview's own figures for the same period."])
        _append(ws, [])
        _append(ws, ["Station", "Figure", "", "What it counts"])
        for c in ws[ws.max_row]:
            c.font = bold
        for key, name in FIGURES:
            tile = data.tiles[key]
            _append(ws, [name, f"{tile['big']}{tile['unit']}", tile["word"], tile["small"]])
        if data.failed:
            _append(ws, [])
            _append(ws, ["Could not be worked out, so it is missing here, not zero"])
            ws[f"A{ws.max_row}"].font = bold
            for part, why in data.failed.items():
                _append(ws, [part, why])
        _append(ws, [])
        _append(ws, ["The lists", "One sheet each, as the Overview shows them: " +
                   ", ".join(title for _k, title in VIEWS) + "."])
        for letter, width in (("A", 22), ("B", 34), ("C", 14), ("D", 110)):
            ws.column_dimensions[letter].width = width

        for key, title in VIEWS:
            sheet, w = data.views[key], wb.create_sheet(title)
            why = data.failed.get(PART_OF[key])
            if why is not None:
                _append(w, [f"{title} could not be worked out, so it is missing here, not zero: {why}"])
                continue
            _append(w, [c.title for c in sheet.cols])
            for c in w[1]:
                c.font = bold
            for row in sheet.rows:
                _append(w, [_cell(c, v) for c, v in zip(sheet.cols, row)])
            for i, c in enumerate(sheet.cols, start=1):
                letter = get_column_letter(i)
                if c.kind == "date":
                    fmt = "yyyy-mm-dd"
                elif c.kind == "int":
                    fmt = "#,##0"
                elif c.numeric:
                    dec = (1 if c.kind == "pct" else 3) if c.dec is None else c.dec
                    fmt = "#,##0" + ("." + "0" * dec if dec else "")
                else:
                    fmt = None
                if fmt:
                    for (cell,) in w.iter_rows(min_row=2, min_col=i, max_col=i):
                        cell.number_format = fmt
                w.column_dimensions[letter].width = min(max(len(c.title) + 2, 12), 48)
            w.freeze_panes = "A2"
        wb.save(out)
    finally:
        wb.close()
    logger.info("plant summary written to %s", out)
    return out
