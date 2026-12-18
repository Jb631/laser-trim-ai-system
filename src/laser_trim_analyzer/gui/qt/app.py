"""The window: a slim rail of five places, the page, and one line of status.

  Overview   where the loss is: units at both stations, model by model
  Model      one model's page (Ctrl+K, or click its name, to open another)
  Findings   everything the findings engine has on file
  Process    read new files in
  Settings   the files to read, prices, specs, alerts, training, the database

Nothing slow runs on the window's thread: a page's data is worked out on a worker thread
(`background`) and handed back through a Qt signal, and a result that arrives after the user has
moved on (another model, another period) is dropped, not drawn.

One long run at a time: Process new files, or a Settings job (a re-grade, a retrain, a repair,
a log read). Each refuses to start while another runs -- they write to the same database -- and
the window will not close until it has finished.
"""
from __future__ import annotations

import logging
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt

from laser_trim_analyzer.core.model_names import model_of
from laser_trim_analyzer.gui.qt import theme
from laser_trim_analyzer.gui.qt.model_data import ModelData, all_models, newest_trim_day
from laser_trim_analyzer.gui.qt.model_page import ModelPage
from laser_trim_analyzer.gui.qt.overview_data import PERIODS, OverviewData, findings_sheet
from laser_trim_analyzer.gui.qt.overview_page import FindingsPage, OverviewPage
from laser_trim_analyzer.gui.qt.process_page import ProcessPage
from laser_trim_analyzer.gui.qt.settings_page import SettingsPage
from laser_trim_analyzer.gui.qt.theme import ACCENT, BG1, BG3, C, DIM, FAINT, LINE, TEXT, WARN, T

logger = logging.getLogger(__name__)
PLACES = (("overview", "Overview"), ("model", "Model"), ("findings", "Findings"),
          ("process", "Process"), ("settings", "Settings"))
RAIL_W = 78


def _glyph(p, key: str, cx: float, cy: float, color) -> None:
    p.setPen(QtGui.QPen(C(color), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    L = lambda a, b, c, d: p.drawLine(QPointF(cx + a, cy + b), QPointF(cx + c, cy + d))
    P = lambda *pts: p.drawPolyline(QtGui.QPolygonF([QPointF(cx + a, cy + b) for a, b in pts]))
    if key == "overview":                                # bars
        L(-7, 7, -7, -1); L(0, 7, 0, -7); L(7, 7, 7, -4)
    elif key == "model":                                 # a lot chart
        P((-8, 4), (-3, -2), (2, 2), (8, -6))
    elif key == "findings":                              # a note
        p.drawEllipse(QPointF(cx, cy), 7.5, 7.5); L(0, -3.5, 0, 1); L(0, 4, 0, 4.2)
    elif key == "process":                               # into the tray
        L(0, -8, 0, 2); P((-4, -2), (0, 2), (4, -2)); P((-8, 3), (-8, 8), (8, 8), (8, 3))
    else:                                                # sliders
        for dy, knob in ((-6, -3), (0, 4), (6, -1)):
            L(-8, dy, 8, dy)
            p.setBrush(C(BG1)); p.drawEllipse(QPointF(cx + knob, cy + dy), 2.4, 2.4); p.setBrush(Qt.NoBrush)


class Rail(QtWidgets.QWidget):
    def __init__(self, host):
        super().__init__()
        self.host, self.current, self.busy = host, "overview", False
        self.setFixedWidth(RAIL_W)
        self.setMouseTracking(True)

    def _rect(self, i: int) -> QRectF:
        return QRectF(8, 62 + i * 66, RAIL_W - 16, 58)

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), C("#0c1018"))
        p.setPen(QtGui.QPen(C(LINE), 1))
        p.drawLine(QPointF(RAIL_W - 0.5, 0), QPointF(RAIL_W - 0.5, self.height()))
        p.setPen(Qt.NoPen)
        p.setBrush(C(ACCENT))
        p.drawRoundedRect(QRectF(RAIL_W / 2 - 15, 16, 30, 30), 9, 9)
        T(p, QRectF(RAIL_W / 2 - 15, 16, 30, 30), "LT", 12, theme.INK, medium=True, align=(Qt.AlignHCenter, Qt.AlignVCenter))
        for i, (key, name) in enumerate(PLACES):
            r = self._rect(i)
            on = key == self.current
            if on:
                p.setPen(Qt.NoPen)
                p.setBrush(C(BG3))
                p.drawRoundedRect(r, 12, 12)
            _glyph(p, key, r.center().x(), r.top() + 21, TEXT if on else DIM)
            T(p, QRectF(r.left(), r.top() + 36, r.width(), 16), name, 10.5, TEXT if on else DIM, medium=on,
              align=(Qt.AlignHCenter, Qt.AlignVCenter))
            if key == "process" and self.busy:            # a run is going
                p.setPen(Qt.NoPen)
                p.setBrush(C(WARN))
                p.drawEllipse(QPointF(r.right() - 12, r.top() + 12), 4, 4)
        p.end()

    def mousePressEvent(self, e):
        for i, (key, _n) in enumerate(PLACES):
            if self._rect(i).contains(e.position()):
                self.host.show_page(key)

    def mouseMoveEvent(self, e):
        over = any(self._rect(i).contains(e.position()) for i in range(len(PLACES)))
        self.setCursor(Qt.PointingHandCursor if over else Qt.ArrowCursor)


def match_models(models: List[Tuple[str, int]], typed: str) -> List[Tuple[str, int]]:
    """The models a typed fragment could mean: the ones that START with it first, then the ones
    that hold it; the busiest first inside each. Everything when nothing is typed."""
    t = typed.strip().lower()
    if not t:
        return list(models)
    starts = [m for m in models if m[0].lower().startswith(t)]
    holds = [m for m in models if t in m[0].lower() and not m[0].lower().startswith(t)]
    return starts + holds


class ModelPicker(QtWidgets.QDialog):
    def __init__(self, models: List[Tuple[str, int]], parent=None):
        super().__init__(parent)
        self.models, self.choice = models, None
        self.setWindowTitle("Open a model")
        self.resize(420, 560)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        self.box = QtWidgets.QLineEdit(placeholderText=f"Type a model number — {len(models):,} on record")
        self.list = QtWidgets.QListWidget()
        lay.addWidget(self.box)
        lay.addWidget(self.list, 1)
        self.box.textChanged.connect(self.fill)
        self.box.returnPressed.connect(self.take)
        self.list.itemActivated.connect(lambda _i: self.take())
        self.list.itemClicked.connect(lambda _i: self.take())
        self.fill("")

    def fill(self, typed: str) -> None:
        self.list.clear()
        for name, files in match_models(self.models, typed)[:400]:
            item = QtWidgets.QListWidgetItem(f"{name}      {files:,} files")
            item.setData(Qt.UserRole, name)
            self.list.addItem(item)
        self.list.setCurrentRow(0)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Down, Qt.Key_Up):          # arrows move the list while the box keeps the typing
            step = 1 if e.key() == Qt.Key_Down else -1
            self.list.setCurrentRow(max(0, min(self.list.count() - 1, self.list.currentRow() + step)))
        else:
            super().keyPressEvent(e)

    def take(self) -> None:
        item = self.list.currentItem()
        if item is not None:
            self.choice = item.data(Qt.UserRole)
            self.accept()


class _Bridge(QtCore.QObject):
    """How a worker thread hands its result to the window. The worker only EMITS; the slot belongs
    to this object, which lives on the window's thread, and the connection is queued -- so `then`
    always runs on the window's thread, where touching a widget is allowed."""
    done = QtCore.Signal(object, object, object)         # then, result, error

    def __init__(self):
        super().__init__()
        self.done.connect(self._deliver, Qt.QueuedConnection)

    @QtCore.Slot(object, object, object)
    def _deliver(self, then, result, error) -> None:
        then(result, error)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, config, db, now: Optional[datetime] = None):
        super().__init__()
        self.config, self.db, self.now = config, db, now
        self.models: List[Tuple[str, int]] = []
        self._tokens = {"model": 0, "overview": 0, "findings": 0}
        self._loaded = set()
        self._dialogs = []
        self._jobs: Dict[int, Tuple[str, threading.Event]] = {}     # the Settings job running, if any
        self._bridge = _Bridge()
        self.setWindowTitle("Laser Trim Analyzer")
        self.rail = Rail(self)
        self.stack = QtWidgets.QStackedWidget()
        self.pages = {"overview": OverviewPage(self), "model": ModelPage(self), "findings": FindingsPage(self),
                      "process": ProcessPage(self), "settings": SettingsPage(self)}
        for page in self.pages.values():
            self.stack.addWidget(page)
        self.status = QtWidgets.QLabel("")
        self.facts = QtWidgets.QLabel("")
        for w in (self.status, self.facts):
            w.setStyleSheet(f"color: {DIM}; font-size: 11.5px;")
        bar = QtWidgets.QWidget()
        bar.setFixedHeight(28)
        bar.setStyleSheet(f"background: #0c1018; border-top: 1px solid {LINE};")
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(14, 0, 14, 0)
        bl.addWidget(self.status, 1)
        bl.addWidget(self.facts)
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self.stack, 1)
        rl.addWidget(bar)
        central = QtWidgets.QWidget()
        cl = QtWidgets.QHBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(self.rail)
        cl.addWidget(right, 1)
        self.setCentralWidget(central)
        for keys in ("Ctrl+K", "Ctrl+O"):
            QtGui.QShortcut(QtGui.QKeySequence(keys), self, activated=self.pick_model)
        self.refresh_facts()
        self.show_page("overview")

    # ---- work off the window's thread ----------------------------------------------------------
    def background(self, work: Callable[[], object], then: Callable[[object, Optional[Exception]], None]) -> None:
        def run():
            try:
                res, err = work(), None
            except Exception as exc:                     # handed back and SAID by `then`, never swallowed
                logger.exception("background work failed")
                res, err = None, exc
            self._bridge.done.emit(then, res, err)
        threading.Thread(target=run, daemon=True).start()

    def _fresh(self, kind: str) -> int:
        self._tokens[kind] += 1
        return self._tokens[kind]

    # ---- the places ------------------------------------------------------------------------
    def show_page(self, key: str) -> None:
        self.rail.current = key
        self.rail.update()
        self.stack.setCurrentWidget(self.pages[key])
        if key == "overview" and "overview" not in self._loaded:
            self.load_overview(90)
        elif key == "findings" and "findings" not in self._loaded:
            self.load_findings()
        elif key in ("process", "settings"):
            self.pages[key].refresh()
        elif key == "model" and self.pages["model"].data is None and self._tokens["model"] == 0:
            QtCore.QTimer.singleShot(0, self.pick_model)

    def load_overview(self, days) -> None:
        page, token = self.pages["overview"], self._fresh("overview")
        self._loaded.add("overview")
        page.set_message("Working out the plant's numbers…")
        prices = dict(getattr(self.config.active_models, "model_prices", {}) or {})
        ratio = getattr(self.config.active_models, "cost_ratio", None)

        def then(data, err):
            if token != self._tokens["overview"]:
                return
            if err is not None:
                page.set_message(f"Could not be worked out — {type(err).__name__}: {err}")
            else:
                page.set_data(data)
        self.background(lambda: OverviewData(self.db, days=days, prices=prices, cost_ratio=ratio, now=self.now), then)

    def load_findings(self) -> None:
        page, token = self.pages["findings"], self._fresh("findings")
        self._loaded.add("findings")

        def then(sheet, err):
            if token != self._tokens["findings"]:
                return
            if err is not None:
                page.message = f"Could not be read — {type(err).__name__}: {err}"
                page.update()
            else:
                page.set_sheet(sheet)
        self.background(lambda: findings_sheet(self.db), then)

    def open_model(self, name: str, part: Optional[str] = None) -> None:
        page, token = self.pages["model"], self._fresh("model")
        self.rail.current = "model"
        self.rail.update()
        self.stack.setCurrentWidget(page)
        same = page.data is not None and page.data.model == model_of(name)
        if not same:
            page.set_message(f"Loading {model_of(name)}…")
        self.say(f"Loading {part or model_of(name)}…")

        def then(data, err):
            if token != self._tokens["model"]:
                return                                   # another model was asked for meanwhile
            if err is not None:
                page.set_message(f"{model_of(name)} could not be loaded — {type(err).__name__}: {err}")
                self.say("")
                return
            if not any(sheet.rows for sheet in data.sheets.values()) and not data.failed:
                page.set_message(f"Nothing is on record for “{name}”.")
                self.say("")
                return
            page.set_data(data)
            self.say(f"{data.part or data.model}: {len(data.sheets['units'].rows):,} trim rows, "
                     f"{len(data.sheets['final_test'].rows):,} final tests on record.")
        self.background(lambda: ModelData(self.db, name, part=part, now=self.now), then)

    def pick_model(self) -> None:
        if not self.models:
            self.models = all_models(self.db)
        dlg = ModelPicker(self.models, self)
        if dlg.exec() and dlg.choice:
            self.open_model(dlg.choice)

    def open_unit(self, rec: dict) -> None:
        if rec.get("kind") == "model":
            self.open_model(rec["model"])
            return
        from laser_trim_analyzer.gui.qt.unit_chart import UnitDialog
        dlg = UnitDialog(self.db, rec, self)
        self._dialogs = [d for d in self._dialogs if d.isVisible()] + [dlg]
        dlg.show()

    def export_model(self, data: ModelData) -> None:
        from laser_trim_analyzer.export.evidence import export_evidence_pack
        name = data.part or data.model
        start = str(Path.home() / "Documents" / f"{name}_evidence_{data.newest:%Y-%m-%d}.xlsx")
        path, _f = QtWidgets.QFileDialog.getSaveFileName(self, f"Export {name} to Excel", start, "Excel workbook (*.xlsx)")
        if not path:
            return
        self.say(f"Writing {Path(path).name}…")

        def then(out, err):
            self.say(f"Not written — {type(err).__name__}: {err}" if err is not None else f"Saved {out}")
        self.background(lambda: export_evidence_pack(self.db, name, path), then)

    def export_charts(self, recs: list, name: str, what: str) -> None:
        """A model list's "Charts to PDF": `recs` (the rows picked, else every row the list shows),
        a page each, as one PDF (gui/qt/unit_chart.save_charts_pdf). More rows than one file takes
        asks for a pick instead of writing a file nobody can page through."""
        from laser_trim_analyzer.gui.qt import unit_chart
        n, most = len(recs), unit_chart.MAX_PDF_PAGES
        if not n:
            self.say("No rows in this list to draw.")
            return
        if n > most:
            self.say(f"{n:,} rows are in the list: pick up to {most:,} (click, then Shift- or Ctrl-click) "
                     "or narrow it with the search, then Charts to PDF again.")
            return
        start = str(Path.home() / "Documents" / f"{name}_{what}_charts_{n}.pdf".replace("/", "-"))
        path, _f = QtWidgets.QFileDialog.getSaveFileName(self, f"Save {n:,} charts as one PDF", start, "PDF (*.pdf)")
        if not path:
            return
        self.say(f"Writing {n:,} charts to {Path(path).name}…")

        def progress(done: int, total: int) -> None:     # the worker's thread: emit only, never a widget
            if done % 10 == 0 and done < total:
                self._bridge.done.emit(lambda _r, _e: self.say(f"Writing charts… {done:,} of {total:,}"), None, None)

        def then(res, err):
            if err is not None:
                self.say(f"Not written — {type(err).__name__}: {err}")
                return
            written, left_out = res
            if not written:
                self.say(f"None of the {n:,} rows has a chart to draw — {path} lists them and why.")
                return
            self.say(f"Saved {written:,} chart{'' if written == 1 else 's'} to {path}"
                     + (f" · {len(left_out):,} could not be drawn; its last page names them and why"
                        if left_out else ""))
        self.background(lambda: unit_chart.save_charts_pdf(self.db, recs, path, progress), then)

    def export_summary(self, data: OverviewData) -> None:
        """The Overview's "Export summary": its four figures and its lists for the period on
        screen, as a workbook (export/overview_summary -- it works nothing out again)."""
        from laser_trim_analyzer.export.overview_summary import export_overview_summary
        period = next((name for name, days in PERIODS if days == data.days), "period")
        upto = f"{data.newest:%Y-%m-%d}" if data.newest else f"{datetime.now():%Y-%m-%d}"
        start = str(Path.home() / "Documents" / f"Plant summary, {period} to {upto}.xlsx")
        path, _f = QtWidgets.QFileDialog.getSaveFileName(self, "Export the plant summary to Excel", start,
                                                         "Excel workbook (*.xlsx)")
        if not path:
            return
        self.say(f"Writing {Path(path).name}…")

        def then(out, err):
            self.say(f"Not written — {type(err).__name__}: {err}" if err is not None else f"Saved {out}")
        self.background(lambda: export_overview_summary(data, path), then)

    # ---- what the pages tell the window -----------------------------------------------------------
    def say(self, text: str) -> None:
        self.status.setText(text)

    def refresh_facts(self) -> None:
        try:
            newest = newest_trim_day(self.db, self.now)
            self.models = all_models(self.db)
            self.facts.setText(f"{Path(str(self.config.database.path)).name} · {len(self.models):,} models · newest trim file "
                               + (f"{newest:%d %b %Y}" if newest else "none"))
        except Exception as exc:                         # said in the bar; the pages name their own failures
            logger.exception("status facts failed")
            self.facts.setText(f"The database could not be read — {type(exc).__name__}")

    def run_changed(self, on: bool) -> None:
        self.rail.busy = on
        self.rail.update()

    # ---- one long run at a time ------------------------------------------------------------------
    def busy(self) -> Optional[str]:
        """What long run is going, by name ("Process new files", "A final-test re-grade"), or None."""
        if self.pages["process"].running:
            return "Process new files"
        for name, _cancel in self._jobs.values():
            return name
        return None

    def job_started(self, name: str, cancel: threading.Event) -> None:
        self._jobs[id(cancel)] = (name, cancel)
        self.run_changed(True)

    def job_ended(self, cancel: threading.Event) -> None:
        self._jobs.pop(id(cancel), None)
        self.run_changed(self.busy() is not None)

    def settings_changed(self) -> None:
        self.pages["process"].refresh()

    def data_changed(self) -> None:
        """New files are in: every figure on screen may have moved."""
        self.refresh_facts()
        self._loaded.discard("findings")
        self.load_overview(self.pages["overview"].data.days if self.pages["overview"].data else 90)
        model = self.pages["model"].data
        if model is not None:
            self.open_model_quietly(model.model, model.part)

    def open_model_quietly(self, name: str, part) -> None:
        """Reload the open model's page without leaving the page the user is on."""
        page, token = self.pages["model"], self._fresh("model")

        def then(data, err):
            if token == self._tokens["model"] and err is None:
                page.set_data(data)
        self.background(lambda: ModelData(self.db, name, part=part, now=self.now), then)

    def closeEvent(self, e):
        if self.pages["process"].running:
            self.show_page("process")
            self.say("New files are still being read in — press Stop and let it finish the file in hand before closing.")
            e.ignore()
        elif self._jobs:
            self.show_page("settings")
            self.say(f"{self.busy()} is still running — let it finish before closing (a re-grade can be stopped "
                     "on Settings ▸ Database).")
            e.ignore()
        else:
            e.accept()


def run(config) -> int:
    """Start the new screens on the app's configured database (the entry point has already allowed
    it: database.manager.allow_default_database)."""
    from laser_trim_analyzer.database import get_database
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Laser Trim Analyzer")
    if not theme.load_fonts():
        logger.warning("The IBM Plex fonts did not load from %s; Qt will use its own.", theme.FONT_DIR)
    app.setStyleSheet(theme.QSS)
    win = MainWindow(config, get_database())
    area = app.primaryScreen().availableGeometry()       # fit the screen it opens on
    win.resize(min(1600 + RAIL_W, area.width() - 40), min(1000, area.height() - 50))
    win.move(area.center() - win.rect().center())
    win.show()
    return app.exec()
