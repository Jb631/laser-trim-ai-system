"""A unit's document: the app's own print-ready chart (export/unit_chart.py), shown and saved.

One drawing for the screen, the saved file and the PDF -- one unit's, or many units' as one PDF
("Charts to PDF" on a model's Units and Final test lists); the track and its grading come from
core/unit_track. A trimmed unit carries its linked final test beside the trim trace when there is one.
`unit_figure` needs no window (tests/test_qt_pages.py); the dialog only shows what it returns.
"""
from __future__ import annotations

import logging
from typing import Callable, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

logger = logging.getLogger(__name__)


def unit_figure(db, rec: dict, track_id: Optional[str] = None) -> Tuple[Optional[object], Optional[dict], str]:
    """(figure, the track's data, a line saying what is drawn) for a row's record
    (gui/qt/model_data: {"kind": "trim" | "final_test", ...}). (None, None, why) when the row has
    no stored sweep to draw."""
    from laser_trim_analyzer.export.unit_chart import build_unit_export_figure
    from laser_trim_analyzer.core import unit_track as ucm
    if rec.get("kind") == "final_test":
        data = ucm.load_ft_track(db, rec["final_test_id"], track_id)
        if not data or not data.get("error_data"):
            return None, None, "This final test has no stored sweep to draw."
        fail_points, _passed, note, _binding = ucm.ft_reconciled_verdict(data)
        unit = {"model": rec.get("model", ""), "serial": rec.get("serial", "")}
        fig = build_unit_export_figure(ucm.ft_document_meta(unit, data), data, fail_points, kind="ft")
        return fig, data, _with(
            "The final test as the app grades it: its own correction, its own limits.", note)
    data = ucm.load_unit_track(db, rec["analysis_id"], track_id if track_id is not None else rec.get("track_id"))
    if not data or not data.get("error_data"):
        return None, None, "This trim file has no stored sweep to draw."
    overlay, said = None, "No final test is linked to this trim file."
    try:
        from laser_trim_analyzer.core.ft_overlay import load_ft_overlay
        found = load_ft_overlay(db, rec["analysis_id"], trim_track_id=data.get("track_id"),
                                trim_positions=data.get("position_data"))
        if found.get("available"):
            overlay, said = found, "Its linked final test is drawn beside the trim trace."
        elif found.get("reason"):
            said = f"No final test drawn: {found['reason']}"
    except Exception:
        logger.exception("unit chart: the final-test overlay could not be read")
        said = "The linked final test could not be read (see the log)."
    unit = {"model": rec.get("model", ""), "serial": rec.get("serial", ""), "file_date": rec.get("date")}
    fig = build_unit_export_figure(ucm.unit_document_meta(unit, data), data, ucm.document_fail_points(data),
                                   ft_overlay=overlay)
    return fig, data, _with(said, ucm.trim_verdict_note(data))


def _with(said: str, note: Optional[str]) -> str:
    """The line under a chart, and after it why a failing unit's offset cannot clear it (or, on a
    final test, that the station's verdict and the app's differ) -- core/unit_track's sentence, which
    the V6 unit window printed and these screens had dropped (2026-12-17)."""
    return f"{said} {note}" if note else said


def figure_image(fig, dpi: int = 110) -> QtGui.QImage:
    """The figure as an image, drawn without a window (matplotlib's Agg)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig.set_dpi(dpi)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    w, h = canvas.get_width_height()
    buf = bytes(canvas.buffer_rgba())
    return QtGui.QImage(buf, w, h, QtGui.QImage.Format_RGBA8888).copy()


def file_name(rec: dict) -> str:
    day = f"_{rec['date']:%Y-%m-%d}" if rec.get("date") else ""
    lead = "final_test" if rec.get("kind") == "final_test" else "unit"
    return f"{lead}_{rec.get('model', '')}_{rec.get('serial', '')}{day}.png".replace("/", "-").replace(" ", "_")


# ---- many units as one PDF -----------------------------------------------------------------------
# V6's Model page saved the checked units' charts as one PDF ("Export charts (PDF)"; James, 2026-07-14:
# pick a subset, and PDF not image). The new screens had dropped it (2026-12-17); the Units and Final
# test lists carry it again as "Charts to PDF".

MAX_PDF_PAGES = 500       # one file: ~0.08 s and ~11 KB a page on the 11 Dec copy -> under a minute, ~5 MB
LEFT_OUT_PER_PAGE = 40


def row_label(rec: dict) -> str:
    """"Unit 4, 9 May 2026" / "Final test 4 (track B), 9 May 2026": a row as a page names it."""
    from laser_trim_analyzer.core import formats
    what = "Final test" if rec.get("kind") == "final_test" else "Unit"
    track = rec.get("track_id")
    track = f" (track {track})" if track and str(track) != "TRK1" else ""
    when = f", {formats.day(rec['date'])}" if rec.get("date") else ""
    return f"{what} {rec.get('serial', '')}{track}{when}"


def left_out_pages(left_out: List[Tuple[str, str]], *, asked: int, model: str) -> list:
    """The last page(s) of a many-unit PDF: every row asked for that is not in it, and why -- so the
    file itself says what is missing, wherever it is sent. Landscape letter, like each unit's page."""
    from datetime import datetime
    from matplotlib.figure import Figure
    figs, n = [], len(left_out)
    verb = "is" if n == 1 else "are"
    for start in range(0, n, LEFT_OUT_PER_PAGE):
        fig = Figure(figsize=(11, 8.5), dpi=120, facecolor="white")
        fig.text(0.06, 0.93, f"{model} — not in this file" + (" (continued)" if start else ""),
                 fontsize=15, fontweight="bold")
        fig.text(0.06, 0.885, f"{n:,} of the {asked:,} rows asked for {verb} not in this file. "
                 "Each is named here with the reason the app gives.", fontsize=10.5)
        for k, (who, why) in enumerate(left_out[start:start + LEFT_OUT_PER_PAGE]):
            y = 0.835 - k * 0.019
            fig.text(0.06, y, who, fontsize=9, fontweight="bold")
            fig.text(0.36, y, why, fontsize=9)
        fig.text(0.94, 0.03, f"Written {datetime.now():%d %b %Y %H:%M}", fontsize=8, color="#666666",
                 ha="right", style="italic")
        figs.append(fig)
    return figs


def save_charts_pdf(db, recs: List[dict], path, progress: Optional[Callable[[int, int], None]] = None
                    ) -> Tuple[int, List[Tuple[str, str]]]:
    """Many rows' documents as one PDF, a page each in the order given, each drawn by `unit_figure`
    -- the unit window's own drawing, so a page and the window never disagree. Returns (pages of
    charts written, [(row, why)] for each row with nothing to draw). A row is never dropped silently:
    the reason the window would show (or the error that stopped its drawing) goes on a last page.
    `progress(done, total)` is called on the worker's thread and must not touch a widget."""
    from matplotlib.backends.backend_pdf import PdfPages
    written, left_out = 0, []
    model = next((r.get("model") for r in recs if r.get("model")), "")
    with PdfPages(str(path)) as pdf:
        for i, rec in enumerate(recs, start=1):
            try:
                fig, _data, said = unit_figure(db, rec)
            except Exception as exc:                     # this row out, named; never the whole file
                logger.exception("charts to PDF: %s could not be drawn", row_label(rec))
                why = f"{type(exc).__name__}: {exc}"
                if len(why) > 56:                        # one line on the page; all of it is in the log
                    why = why[:55] + "… (see the log)"
                fig, said = None, f"It could not be drawn: {why}"
            if fig is None:
                left_out.append((row_label(rec), said))
            else:
                pdf.savefig(fig, facecolor="white", bbox_inches="tight")
                written += 1
            if progress is not None:
                progress(i, len(recs))
        for fig in left_out_pages(left_out, asked=len(recs), model=model):
            pdf.savefig(fig, facecolor="white")
    return written, left_out


class UnitDialog(QtWidgets.QDialog):
    def __init__(self, db, rec: dict, parent=None):
        super().__init__(parent)
        self.db, self.rec, self.fig = db, rec, None
        what = "Final test" if rec.get("kind") == "final_test" else "Unit"
        self.setWindowTitle(f"{what} {rec.get('serial', '')} — {rec.get('model', '')}")
        self.resize(1180, 900)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        top = QtWidgets.QHBoxLayout()
        self.note = QtWidgets.QLabel("")
        self.note.setProperty("role", "dim")
        self.note.setWordWrap(True)                  # the offset sentence runs to two lines
        top.addWidget(self.note, 1)
        self.tracks = QtWidgets.QComboBox()
        self.tracks.hide()
        self.tracks.currentTextChanged.connect(lambda t: self.load(t) if t else None)
        top.addWidget(self.tracks)
        self.save_btn = QtWidgets.QPushButton("Save…")
        self.save_btn.clicked.connect(self.save)
        top.addWidget(self.save_btn)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.accept)
        top.addWidget(close)
        lay.addLayout(top)
        self.picture = QtWidgets.QLabel(alignment=Qt.AlignCenter)
        self.picture.setStyleSheet("background: white; border-radius: 10px;")
        self.picture.setMinimumSize(400, 300)
        lay.addWidget(self.picture, 1)
        self._image: Optional[QtGui.QImage] = None
        self.load(None)

    def load(self, track_id) -> None:
        try:
            fig, data, said = unit_figure(self.db, self.rec, track_id)
        except Exception as exc:                     # the reason is shown, never a blank chart
            logger.exception("unit chart failed")
            fig, data, said = None, None, f"The chart could not be drawn: {type(exc).__name__}: {exc}"
        self.fig = fig
        self.note.setText(said)
        self.save_btn.setEnabled(fig is not None)
        if fig is None:
            self._image = None
            self.picture.setText(said)
            self.picture.setStyleSheet("background: #111722; color: #93a0b4; border-radius: 10px;")
            return
        ids = [str(t) for t in (data.get("track_ids") or [])]
        if len(ids) > 1 and self.tracks.count() == 0:
            self.tracks.blockSignals(True)
            self.tracks.addItems(ids)
            self.tracks.setCurrentText(str(data.get("track_id")))
            self.tracks.blockSignals(False)
            self.tracks.show()
        self._image = figure_image(fig)
        self._fit()

    def _fit(self) -> None:
        if self._image is not None:
            pix = QtGui.QPixmap.fromImage(self._image)
            self.picture.setPixmap(pix.scaled(self.picture.size() - QtCore.QSize(12, 12), Qt.KeepAspectRatio,
                                              Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def save(self) -> None:
        path, _f = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save this unit's document", file_name(self.rec), "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path and self.fig is not None:
            self.fig.savefig(path, facecolor="white", bbox_inches="tight")
            self.note.setText(f"Saved {path}")
