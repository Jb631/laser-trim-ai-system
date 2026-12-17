"""Process new files: the remembered folders, in order, through the app's ONE pipeline.

core/ingest_run is the only place a run is driven (the V6 Process page calls the same functions);
this page is the button, the progress and the hand-over between the worker and the window.

Thread discipline: the worker never touches a widget. It writes into a ProgressCoalescer; a timer
on the window's own thread reads that four times a second; the worker's result comes back through
a Qt signal, which Qt delivers on the window's thread.
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from typing import List, Optional

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from laser_trim_analyzer.core import ingest_run
from laser_trim_analyzer.core import quality_logs as QL
from laser_trim_analyzer.core.ingest_run import (BUCKETS, TICK_SECONDS, EtaEstimator, IngestReport,
                                                 ProgressCoalescer, format_ingest_summary, format_progress_line)

logger = logging.getLogger(__name__)
WORDS = {"passed": "passed", "warnings": "on watch", "failed": "failed", "skipped": "skipped", "errors": "could not be read"}


def label(text="", role=None, wrap=False) -> QtWidgets.QLabel:
    w = QtWidgets.QLabel(text)
    if role:
        w.setProperty("role", role)
    w.setWordWrap(wrap)
    w.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return w


def set_role(w: QtWidgets.QWidget, role) -> None:
    """Change which style a label wears ("bad" = a failure). A style sheet reads the property only
    when the widget is polished, so it is polished again -- or the colour would not change."""
    w.setProperty("role", role)
    w.style().unpolish(w)
    w.style().polish(w)


def primary(text: str) -> QtWidgets.QPushButton:
    b = QtWidgets.QPushButton(text)
    b.setProperty("primary", True)
    return b


class ProcessPage(QtWidgets.QWidget):
    finished = QtCore.Signal(object)                 # an IngestReport, or the exception that stopped the run
    phase = QtCore.Signal(str)

    def __init__(self, host, parent=None):
        super().__init__(parent)
        self.host = host
        self._cancel: Optional[threading.Event] = None
        self._thread: Optional[threading.Thread] = None
        self._coalescer: Optional[ProgressCoalescer] = None
        self._eta: Optional[EtaEstimator] = None
        self._state = {"n": 0, "folder": 0, "folders": 0}
        self._counts = {k: 0 for k in BUCKETS}
        self._reasons: deque = deque(maxlen=8)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 22)
        lay.setSpacing(10)
        lay.addWidget(label("NEW DATA", "eyebrow"))
        lay.addWidget(label("Process new files", "title"))
        self.where = label("", "dim", wrap=True)
        lay.addWidget(self.where)
        lay.addSpacing(8)
        lay.addWidget(label("WHAT IS READ, IN THIS ORDER", "eyebrow"))
        self.folders = QtWidgets.QListWidget()
        self.folders.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.folders.setMaximumHeight(190)
        lay.addWidget(self.folders)
        row = QtWidgets.QHBoxLayout()
        self.go = primary("Process new files")
        self.go.clicked.connect(lambda: self.start())
        self.one = QtWidgets.QPushButton("A specific folder…")
        self.one.clicked.connect(self.pick_folder)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop)
        self.stop_btn.setEnabled(False)
        edit = QtWidgets.QPushButton("Change what is read…")
        edit.clicked.connect(self.change)
        for b in (self.go, self.one, self.stop_btn):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(edit)
        lay.addLayout(row)
        lay.addSpacing(10)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1)
        lay.addWidget(self.bar)
        self.line = label("Nothing is running.", "dim", wrap=True)
        self.tally = label("", None, wrap=True)
        self.summary = label("", None, wrap=True)
        self.why = label("", "dim", wrap=True)
        for w in (self.line, self.tally, self.summary, self.why):
            lay.addWidget(w)
        lay.addStretch(1)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(int(TICK_SECONDS * 1000))
        self.timer.timeout.connect(self._tick)
        # Queued: both are emitted by the worker and must run on the window's thread.
        self.finished.connect(self._done, Qt.QueuedConnection)
        self.phase.connect(self.line.setText, Qt.QueuedConnection)

    def change(self) -> None:
        self.host.show_page("settings")
        self.host.pages["settings"].show_section("files")

    # ---- what the page shows before a run ----------------------------------------------------
    def refresh(self) -> None:
        from laser_trim_analyzer.config import missing_ingest_folders
        cfg = self.host.config
        folders = list(cfg.ingest.folders)
        logs = self._logs()
        missing = dict(missing_ingest_folders(folders))
        self.folders.clear()
        for i, f in enumerate(folders, 1):
            self.folders.addItem(f"{i}.  {f}" + (f"     — cannot be used: {missing[f]}" if f in missing else ""))
        if not folders:
            self.folders.addItem("No folders are remembered yet — add them in Settings, or run a specific folder.")
        for log in QL.LOGS:
            if log in logs:
                self.folders.addItem(f"Then, if it has changed:  {QL.TITLES[log]} — {logs[log]}")
        self.where.setText(f"New and changed files are read into {cfg.database.path}. Files already in the "
                           "database are skipped, a quality log is read only when it has changed, and nothing "
                           "on the share is changed.")
        if not self.running:
            self.go.setEnabled(bool(folders or logs))

    def _logs(self) -> dict:
        """The quality logs chosen in Settings: {log: its file}."""
        return {k: v for k, v in dict(self.host.config.quality_logs.paths).items() if v}

    @property
    def running(self) -> bool:
        return self._thread is not None

    # ---- a run -------------------------------------------------------------------------------
    def pick_folder(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Process the files in this folder")
        if folder:
            self.start([folder])

    def start(self, folders: Optional[List[str]] = None) -> bool:
        """Start a run over `folders` (default: the remembered ones). False when one is running
        already or there is nothing to run."""
        remembered = folders is None
        folders = list(self.host.config.ingest.folders if remembered else folders)
        logs = self._logs() if remembered else {}         # "run this folder" reads that folder only
        if self.running or not (folders or logs):
            return False
        busy = self.host.busy()
        if busy:
            self.summary.setText(f"{busy} is still running — let it finish first: both work on the same database.")
            return False
        self._cancel = threading.Event()
        self._coalescer, self._eta = ProgressCoalescer(), EtaEstimator()
        self._state = {"n": 0, "folder": 0, "folders": len(folders)}
        self._counts = {k: 0 for k in BUCKETS}
        self._reasons.clear()
        for w in (self.tally, self.summary, self.why):
            w.setText("")
        set_role(self.summary, None)                  # a failure shown by the run before is not this run's
        self.line.setText("Looking for new files…")
        self.bar.setRange(0, 0)                       # busy until the total is known
        self._set_running(True)
        self._thread = threading.Thread(target=self._work, args=(folders, logs, self._cancel, self._coalescer),
                                        name="ingest", daemon=True)
        self._thread.start()
        self.timer.start()
        return True

    def stop(self) -> None:
        if self._cancel is not None:
            self._cancel.set()
            self.line.setText("Stopping after the file in hand… what is already saved stays saved.")
            self.stop_btn.setEnabled(False)

    def _set_running(self, on: bool) -> None:
        # With no folders remembered the main button has nothing to run: it stays off, and the
        # list above says why.
        self.go.setEnabled(not on and bool(self.host.config.ingest.folders or self._logs()))
        self.one.setEnabled(not on)
        self.stop_btn.setEnabled(on)
        self.host.run_changed(on)

    def _work(self, folders, logs, cancel, coalescer) -> None:
        """The worker thread. Plain values in, a signal out -- never a widget. The test-file folders
        first, then each quality log that has changed since it was last read."""
        state = self._state

        def folder_start(i, n, folder):
            state["folder"], state["folders"] = i, n
            self.phase.emit(f"Folder {i} of {n}: {folder}")
        try:
            report = ingest_run.run_folders(
                folders, db=self.host.db, config=self.host.config, incremental=True, progress=coalescer,
                on_phase=self.phase.emit, on_total=lambda n: state.__setitem__("n", n),
                on_folder_start=folder_start, cancel=cancel) if folders else None
        except Exception as exc:                      # it returns failures as data; this is something else
            logger.exception("Ingest run failed")
            self.finished.emit(exc)
            return
        try:                                          # the folders' report stands whatever the logs do
            lines = [] if cancel.is_set() else QL.read_all(self.host.db, logs, say=self.phase.emit)
        except Exception as exc:
            logger.exception("Reading the quality logs failed")
            lines = [f"The quality logs could not be read — {type(exc).__name__}: {exc}"]
        self.finished.emit((report, lines))

    def _tick(self) -> None:
        """The window's thread, four times a second: one snapshot, one repaint."""
        if self._coalescer is None:
            return
        snap = self._coalescer.drain()
        self._eta.note(snap["processed"])
        total = self._state["n"]
        for k, n in (snap["counts"] or {}).items():
            self._counts[k] = self._counts.get(k, 0) + n
        self._reasons.extend(snap["reasons"] or [])
        if snap["scan_msg"] and not snap["moved"]:
            self.line.setText(snap["scan_msg"])
            return
        if snap["moved"] or snap["done"]:
            self.bar.setRange(0, max(total, 1))
            self.bar.setValue(min(snap["done"], max(total, 1)))
            self.line.setText(format_progress_line(
                snap["done"], total, folder=self._state["folder"], folders=self._state["folders"],
                rate=self._eta.rate(), eta=self._eta.eta_text(max(0, total - snap["done"])),
                elapsed=self._eta.elapsed(), filename=snap["file"]))
            self.host.say(f"Processing new files: {snap['done']:,} of {total:,}" if total else "Processing new files…")
        self._show_tally()

    def _show_tally(self) -> None:
        said = [f"{self._counts[k]:,} {WORDS[k]}" for k in BUCKETS if self._counts.get(k)]
        self.tally.setText(" · ".join(said))
        self.why.setText("\n".join(str(r) for r in self._reasons))

    def _done(self, result) -> None:
        self.timer.stop()
        self._tick()
        self._thread = self._cancel = self._coalescer = None
        self._set_running(False)
        if isinstance(result, Exception):
            self.bar.setRange(0, 1)
            self.bar.setValue(0)
            self.summary.setText(f"Stopped: {type(result).__name__}: {result}")
            set_role(self.summary, "bad")
            self.line.setText("Nothing is running.")
            self.host.say("Processing stopped on an error — see the Process page.")
            return
        report, log_lines = result
        report = report if report is not None else IngestReport()
        said = ([format_ingest_summary(report)] if self._state.get("folders") else []) + list(log_lines)
        text = "\n".join(said) or "Nothing to read."
        self.bar.setRange(0, 1)
        self.bar.setValue(0 if report.cancelled else 1)
        self.summary.setText(text + ("\nStopped part-way: press Process new files to continue where this left off."
                                     if report.cancelled else ""))
        self.line.setText("Nothing is running.")
        self.host.say(said[0] if said else text)
        self.host.data_changed()
