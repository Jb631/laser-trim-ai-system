"""Settings: everything that sets the app up, in one place.

Until 2026-12-17 the tools used a few times a year (prices, model specs, drift alerts, training,
database clean-up) stayed on the classic screens, behind a button that opened them. James: "i dont
want 2 or 3 apps living inside each other" -- so they are all here, as sections down the left.

Nothing here is a rule of its own. Each button calls the code the classic screens called: the
backlog upload is core/backlog.apply_backlog, a model spec is core/maintenance.build_spec_save_data +
db.save_model_spec, the clean-up is db.preview_cleanup / db.execute_cleanup, the re-grade is
core/ft_regrade.regrade_final_tests, and so on. The quality logs are core/quality_logs.

Thread discipline: a worker never touches a widget. Work goes to the window's `background`, and a
worker's progress comes back through the `told` signal, which Qt delivers on the window's thread.
One long run at a time: a re-grade, a findings refresh, a retrain or a repair registers with the
window, and Process new files and the other long runs refuse to start while it goes.
"""
from __future__ import annotations

import logging
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from laser_trim_analyzer.core import quality_logs as QL
from laser_trim_analyzer.core.maintenance import CLEANUP_CATEGORIES, build_cleanup_options
from laser_trim_analyzer.gui.qt.process_page import label, primary, set_role

logger = logging.getLogger(__name__)

SECTIONS = (("files", "Files to read"), ("prices", "Prices and active models"), ("specs", "Model specs"),
            ("alerts", "Drift alerts"), ("training", "Training"), ("database", "Database"),
            ("copy", "This copy of the app"))


def describe(config, db) -> List[str]:
    """What this copy of the app is running on, one fact a line -- for the screen and for a bug report."""
    import PySide6
    from laser_trim_analyzer import selfcheck
    path = Path(str(config.database.path))
    size = f"{path.stat().st_size / 1e9:.2f} GB" if path.exists() else "not found"
    lines = [f"Database: {path}  ({size})"]
    try:
        lines.append(f"Libraries: {selfcheck.environment()}, PySide6 {PySide6.__version__}")
    except Exception as exc:                         # a failed check is said, not hidden
        lines.append(f"Libraries: the environment check failed — {type(exc).__name__}: {exc}")
    lines.append(f"Python {sys.version.split()[0]} at {sys.executable}")
    return lines


def in_text(title: str) -> str:
    """A log's title inside a sentence: "the inspection reports", "the MRB disposition log"."""
    return title if title[:2].isupper() else title[0].lower() + title[1:]


def _row(*widgets, stretch=True) -> QtWidgets.QHBoxLayout:
    row = QtWidgets.QHBoxLayout()
    row.setSpacing(8)
    grows = False
    for w in widgets:
        if isinstance(w, QtWidgets.QLabel) and w.wordWrap():
            row.addWidget(w, 1)                         # a sentence takes the spare width
            grows = True
        else:
            row.addWidget(w)
    if stretch and not grows:
        row.addStretch(1)
    return row


def _button(text: str, fn: Callable[[], None]) -> QtWidgets.QPushButton:
    b = QtWidgets.QPushButton(text)
    b.clicked.connect(lambda _checked=False: fn())
    return b


class SettingsPage(QtWidgets.QWidget):
    told = QtCore.Signal(object, str)                 # (a label, what to say in it) -- from a worker

    def __init__(self, host, parent=None):
        super().__init__(parent)
        self.host = host
        self.told.connect(self._tell, Qt.QueuedConnection)
        self._regrade_cancel: Optional[threading.Event] = None
        self._reread_cancel: Optional[threading.Event] = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 22)
        lay.setSpacing(10)
        lay.addWidget(label("THIS COPY OF THE APP", "eyebrow"))
        lay.addWidget(label("Settings", "title"))
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(20)
        self.nav = QtWidgets.QListWidget()
        self.nav.setFixedWidth(250)
        self.stack = QtWidgets.QStackedWidget()
        self.keys: List[str] = []
        for key, title in SECTIONS:
            self.nav.addItem(title)
            inner = getattr(self, f"_build_{key}")()
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
            scroll.setWidget(inner)
            self.stack.addWidget(scroll)
            self.keys.append(key)
        self.nav.currentRowChanged.connect(self._show)
        body.addWidget(self.nav)
        body.addWidget(self.stack, 1)
        lay.addLayout(body, 1)
        self.nav.setCurrentRow(0)

    # ---- the frame -----------------------------------------------------------------------------
    def _show(self, i: int) -> None:
        if 0 <= i < len(self.keys):
            self.stack.setCurrentIndex(i)
            self.refresh_section(self.keys[i])

    def show_section(self, key: str) -> None:
        self.nav.setCurrentRow(self.keys.index(key))

    @property
    def current(self) -> str:
        return self.keys[self.stack.currentIndex()]

    def refresh(self) -> None:
        self.refresh_section(self.current)

    def refresh_section(self, key: str) -> None:
        fn = getattr(self, f"_refresh_{key}", None)
        if fn is not None:
            fn()

    def _page(self, title: str, intro: str):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(4, 0, 12, 12)
        lay.setSpacing(10)
        lay.addWidget(label(title, "heading"))
        if intro:
            lay.addWidget(label(intro, "dim", wrap=True))
        lay.addSpacing(4)
        return w, lay

    def _tell(self, where, text: str) -> None:
        try:
            where.setText(text)
        except RuntimeError:                          # the label is gone (the window closed)
            pass

    def confirm(self, title: str, text: str) -> bool:
        """Ask before a change that cannot be undone. (A test answers for the user.)"""
        return QtWidgets.QMessageBox.question(self, title, text) == QtWidgets.QMessageBox.Yes

    def ask_file(self, title: str, filters: str, start: str = "") -> str:
        path, _f = QtWidgets.QFileDialog.getOpenFileName(self, title, start, filters)
        return path

    def run(self, status: QtWidgets.QLabel, work: Callable[[], str], *, job: Optional[str] = None,
            cancel: Optional[threading.Event] = None, then: Optional[Callable] = None) -> bool:
        """`work` on a worker; the line it returns is said in `status`. `job` names a long run: it
        refuses to start while another runs, and registers so that nothing else starts meanwhile."""
        if status.property("calm") is None:            # the style a result goes back to after a failure
            status.setProperty("calm", status.property("role") or "")
        if job is not None:
            busy = self.host.busy()
            if busy:
                status.setText(f"{busy} is still running — let it finish first: both work on the same database.")
                return False
            cancel = cancel or threading.Event()
            self.host.job_started(job, cancel)

        def done(result, err):
            if job is not None:
                self.host.job_ended(cancel)
            try:
                status.setText(f"Could not be done — {type(err).__name__}: {err}" if err is not None else str(result))
                set_role(status, "bad" if err is not None else status.property("calm"))
            except RuntimeError:
                pass
            if then is not None:
                then(result, err)
        self.host.background(work, done)
        return True

    # ---- files to read ---------------------------------------------------------------------------
    def _build_files(self):
        w, lay = self._page("Files to read", "Process new files reads the folders below in this order, then "
                            "every quality log that has changed since it was last read. Nothing is ever "
                            "written back to a folder or a log.")
        lay.addWidget(label("TEST FILE FOLDERS, IN THE ORDER THEY RUN", "eyebrow"))
        self.folders = QtWidgets.QListWidget()
        self.folders.setMinimumHeight(96)
        self.folders.setMaximumHeight(200)
        lay.addWidget(self.folders)
        lay.addLayout(_row(_button("Add a folder…", self.add), _button("Remove", self.remove),
                           _button("Move up", lambda: self.move(-1)), _button("Move down", lambda: self.move(1))))
        self.note = label("", "dim", wrap=True)
        lay.addWidget(self.note)
        lay.addSpacing(14)
        lay.addWidget(label("QUALITY LOGS — ONE FILE EACH, WHEREVER IT IS KEPT", "eyebrow"))
        lay.addWidget(label("Inspection reports and returns are counted on the Overview's “Along the line”; "
                            "the turnback and MRB logs add causes and scrap or rework to a model's page. "
                            "Customer, vendor and inspector names, PO numbers and prices are not read in.",
                            "dim", wrap=True))
        self.logs = {}
        for log in QL.LOGS:
            box = QtWidgets.QFrame()
            box.setProperty("role", "card")
            bl = QtWidgets.QVBoxLayout(box)
            bl.setContentsMargins(16, 12, 16, 12)
            bl.setSpacing(6)
            bl.addWidget(label(QL.TITLES[log], "strong"))
            path, state = label("", "dim", wrap=True), label("", None, wrap=True)
            newer = _button("Use the newer copy", lambda log=log: self.use_newer(log))
            newer.hide()
            bl.addWidget(path)
            bl.addWidget(state)
            read, stop = (_button("Read it now", lambda log=log: self.read_log(log)),
                          _button("Stop reading it", lambda log=log: self.forget_log(log)))
            bl.addLayout(_row(_button("Choose the file…", lambda log=log: self.choose_log(log)), read, newer, stop))
            lay.addWidget(box)
            self.logs[log] = {"path": path, "state": state, "newer": newer, "newer_path": None,
                              "read": read, "stop": stop}
        lay.addStretch(1)
        return w

    def _refresh_files(self) -> None:
        from laser_trim_analyzer.config import missing_ingest_folders
        folders = list(self.host.config.ingest.folders)
        missing = dict(missing_ingest_folders(folders))
        keep = self.folders.currentRow()
        self.folders.clear()
        for f in folders:
            self.folders.addItem(f + (f"     — cannot be used: {missing[f]}" if f in missing else ""))
        self.folders.setCurrentRow(min(max(keep, 0), len(folders) - 1))
        paths = dict(self.host.config.quality_logs.paths)

        def work():
            files, now, newer = self.host.db.quality_log_files(), {}, {}
            for log, where in paths.items():
                try:
                    now[log] = QL.file_stamp(where)
                except OSError:
                    now[log] = None
                newer[log] = QL.newer_copy(where)
            return files, now, newer

        def then(found, err):
            for log, ui in self.logs.items():
                where = paths.get(log) or ""
                ui["path"].setText(where or "No file chosen yet.")
                ui["path"].setVisible(True)
                ui["state"].setVisible(bool(where))
                ui["read"].setEnabled(bool(where))
                ui["stop"].setEnabled(bool(where))
                if err is not None:
                    ui["state"].setText(f"What was read before could not be looked up — {type(err).__name__}: {err}")
                    continue
                files, now, newer = found
                line = QL.state_line(log, where, files.get(log), now.get(log))
                ui["state"].setText(line)
                set_role(ui["state"], "bad" if "Could not be read" in line else None)
                ui["newer_path"] = newer.get(log)
                ui["newer"].setVisible(bool(ui["newer_path"]))
                if ui["newer_path"]:
                    ui["newer"].setText(f"Use the newer copy: {Path(ui['newer_path']).name}")
        self.host.background(work, then)

    def _saved(self, said: str) -> None:
        try:
            self.host.config.save()
            self.note.setText(said)
        except Exception as exc:
            logger.exception("settings: could not be saved")
            self.note.setText(f"Not saved — {type(exc).__name__}: {exc}")
        self._refresh_files()
        self.host.settings_changed()

    def add(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "A folder Process new files should read")
        if folder:
            self.add_folder(folder)

    def add_folder(self, folder: str) -> bool:
        if not self.host.config.ingest.add(folder):
            self.note.setText("That folder is already on the list.")
            return False
        self._saved(f"Added {folder}.")
        return True

    def remove(self) -> None:
        i = self.folders.currentRow()
        folders = self.host.config.ingest.folders
        if 0 <= i < len(folders):
            gone = folders[i]
            self.host.config.ingest.remove(gone)
            self._saved(f"Removed {gone} from the list. Its files already in the database stay there.")

    def move(self, delta: int) -> None:
        i = self.folders.currentRow()
        if self.host.config.ingest.move(i, delta):
            self.folders.setCurrentRow(i + delta)
            self._saved("Order saved.")

    def choose_log(self, log: str) -> None:
        start = self.host.config.quality_logs.paths.get(log) or ""
        path = self.ask_file(f"Where is the {in_text(QL.TITLES[log])} kept?", "Excel workbook (*.xlsx *.xlsm *.xls)",
                             str(Path(start).parent) if start else "")
        if path:
            self.set_log(log, path)

    def set_log(self, log: str, path: str) -> None:
        self.host.config.quality_logs.paths[log] = path
        self._saved(f"{QL.TITLES[log]}: {path}. It is read now, and again whenever it changes.")
        self.read_log(log)

    def use_newer(self, log: str) -> None:
        newer = self.logs[log]["newer_path"]
        if newer:
            self.set_log(log, newer)

    def forget_log(self, log: str) -> None:
        if not self.host.config.quality_logs.paths.get(log):
            return
        state = self.logs[log]["state"]
        busy = self.host.busy()
        if busy:                  # a read in flight would store the rows again after they were taken out
            state.setText(f"{busy} is still running — let it finish first: it may be reading this log.")
            return
        if not self.confirm("Stop reading this log", f"Stop reading the {in_text(QL.TITLES[log])}?\n\n"
                            "What was read from it is taken out of the app; the file itself is not touched."):
            return
        self.host.config.quality_logs.paths.pop(log, None)
        self.run(state, lambda: f"{self.host.db.forget_quality_log(log):,} rows taken out of the app.",
                 job=f"Taking the {in_text(QL.TITLES[log])} out",
                 then=lambda _r, _e: (self._saved(f"{QL.TITLES[log]} is no longer read."), self.host.data_changed()))

    def read_log(self, log: str) -> None:
        path = self.host.config.quality_logs.paths.get(log)
        if not path:
            return
        state = self.logs[log]["state"]
        state.setText("Reading…")
        self.run(state, lambda: QL.read_into(self.host.db, log, path, force=True),
                 job=f"Reading the {in_text(QL.TITLES[log])}",
                 then=lambda _r, err: (self._refresh_files(), err is None and self.host.data_changed()))

    # ---- prices and active models ------------------------------------------------------------------
    def _build_prices(self):
        from laser_trim_analyzer.core.backlog import migrate_hand_pinned_list
        w, lay = self._page("Prices and active models",
                            "Upload the current open-order backlog to set the active models and each "
                            "model's price in one step. Active = a model the app knows with an open "
                            "balance on this backlog; price = the unit price on its most recent order. "
                            "Each upload replaces the backlog's part of the active list (pinned models "
                            "below stay); prices are kept from earlier uploads for models with no open "
                            "orders this week.")
        migrate_hand_pinned_list(self.host.config.active_models)
        self.backlog_summary = label("", None, wrap=True)
        lay.addWidget(self.backlog_summary)
        self.backlog_status = label("", "dim", wrap=True)
        self.unmatched = QtWidgets.QPlainTextEdit()
        self.unmatched.setReadOnly(True)
        self.unmatched.setMaximumHeight(120)
        self.unmatched.hide()
        self._unmatched_items: List[str] = []
        self.unmatched_btn = _button("Show the items not recognised", self.toggle_unmatched)
        lay.addLayout(_row(primary_button("Upload the current backlog…", self.upload_backlog), self.unmatched_btn))
        lay.addWidget(self.backlog_status)
        lay.addWidget(self.unmatched)
        lay.addSpacing(10)
        lay.addWidget(label("PINNED MODELS — ACTIVE EVEN WITH NO OPEN ORDERS, ONE A LINE", "eyebrow"))
        self.pinned = QtWidgets.QPlainTextEdit()
        self.pinned.setMaximumHeight(130)
        lay.addWidget(self.pinned)
        self.ratio = QtWidgets.QLineEdit()
        self.ratio.setFixedWidth(120)
        lay.addWidget(label("COST RATIO — THE SHARE OF A UNIT'S PRICE ALREADY SPENT BY FINAL TEST (0.01 TO 1.0)",
                            "eyebrow"))
        lay.addLayout(_row(self.ratio))
        self.prices_saved = label("", "dim", wrap=True)
        lay.addLayout(_row(_button("Save", self.save_prices), self.prices_saved))
        lay.addWidget(label("Database ▸ “Models not on the active list” treats every model with no open "
                            "orders this week as removable — do not use it to tidy up.", "dim", wrap=True))
        lay.addStretch(1)
        return w

    def _refresh_prices(self) -> None:
        from laser_trim_analyzer.core.backlog import summary_from_config
        cfg = self.host.config.active_models
        self.backlog_summary.setText(summary_from_config(cfg))
        self.pinned.setPlainText("\n".join(cfg.pinned_models or []))
        self.ratio.setText(f"{cfg.cost_ratio:g}")

    def upload_backlog(self) -> None:
        path = self.ask_file("The current backlog export", "Excel or CSV (*.xlsx *.xls *.csv)")
        if path:
            self.load_backlog(path)

    def load_backlog(self, path: str) -> None:
        from laser_trim_analyzer.core.backlog import BacklogFormatError, apply_parsed_backlog, parse_backlog
        self.backlog_status.setText("Reading the backlog…")
        found = {}

        def work():
            import pandas as pd
            p = Path(path)
            df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
            backlog = parse_backlog(df, self.host.db.get_known_models())
            found["items"] = list(backlog.unmatched)
            return apply_parsed_backlog(self.host, backlog, p.name)

        def then(summary, err):
            if err is None:
                self.backlog_summary.setText(summary)
                self.backlog_status.setText("Backlog applied: the prices and the active list are saved.")
                self._unmatched_items = found.get("items", [])
                self._fill_unmatched()
                self.host.data_changed()
            elif isinstance(err, BacklogFormatError):
                self.backlog_status.setText(str(err))
        self.run(self.backlog_status, work, then=then)

    def _fill_unmatched(self) -> None:
        self.unmatched.setPlainText("\n".join(self._unmatched_items) if self._unmatched_items
                                    else "None this session — they are listed here after each upload.")

    def toggle_unmatched(self) -> None:
        show = not self.unmatched.isVisible()
        self._fill_unmatched()
        self.unmatched.setVisible(show)
        self.unmatched_btn.setText("Hide the items not recognised" if show else "Show the items not recognised")

    def save_prices(self) -> None:
        from laser_trim_analyzer.core.backlog import rebuild_active_list, summary_from_config
        cfg = self.host.config.active_models
        seen, pins = set(), []
        for line in self.pinned.toPlainText().splitlines():
            m = line.strip()
            if m and m not in seen:
                seen.add(m)
                pins.append(m)
        cfg.pinned_models = pins
        said = "Saved."
        try:
            cfg.cost_ratio = max(0.01, min(1.0, float(self.ratio.text())))
        except (TypeError, ValueError):
            said = f"Saved — but “{self.ratio.text()}” is not a number, so the cost ratio stays {cfg.cost_ratio:g}."
        rebuild_active_list(cfg)
        try:
            self.host.config.save()
            self.prices_saved.setText(said)
        except Exception as exc:
            self.prices_saved.setText(f"Not saved — {type(exc).__name__}: {exc}")
        self._refresh_prices()
        self.host.data_changed()

    # ---- model specs ---------------------------------------------------------------------------------
    def _build_specs(self):
        w, lay = self._page("Model specs",
                            "A model's linearity spec and the measurement points left out of grading. "
                            "Left-out points are removed before pass or fail is decided, so they change "
                            "what the training learns from — change them with care. Points are written "
                            "like 0-2, 48-50.")
        self.spec_model = QtWidgets.QComboBox()
        self.spec_model.setEditable(True)
        self.spec_model.setMinimumWidth(260)
        self.spec_model.activated.connect(lambda _i: self.load_spec(self.spec_model.currentText()))
        lay.addLayout(_row(label("Model", None), self.spec_model,
                           _button("Import the spec sheet…", self.import_specs)))
        self.spec_fields = {}
        grid = QtWidgets.QFormLayout()
        grid.setHorizontalSpacing(16)
        for key, title in (("linearity_spec_text", "Linearity spec (as written)"),
                           ("linearity_spec_pct", "Linearity spec (%)"),
                           ("exclude_points", "Points left out at trim"),
                           ("exclude_points_ft", "Points left out at final test")):
            e = QtWidgets.QLineEdit()
            self.spec_fields[key] = e
            grid.addRow(label(title, "dim"), e)
        lay.addLayout(grid)
        self.spec_status = label("", "dim", wrap=True)
        lay.addLayout(_row(_button("Save the spec", self.save_spec), _button("Delete the spec…", self.delete_spec)))
        lay.addWidget(self.spec_status)
        lay.addStretch(1)
        return w

    def _refresh_specs(self) -> None:
        def then(models, err):
            if err is None:
                keep = self.spec_model.currentText()
                self.spec_model.clear()
                self.spec_model.addItems(models)
                self.spec_model.setEditText(keep)
        self.host.background(lambda: [s["model"] for s in self.host.db.get_all_model_specs()], then)

    def load_spec(self, model: str) -> None:
        from laser_trim_analyzer.core.maintenance import display_excludes
        model = (model or "").strip()
        if not model:
            return

        def then(spec, err):
            if err is not None:
                return
            for key, e in self.spec_fields.items():
                v = (spec or {}).get(key)
                e.setText(display_excludes(v) if key.startswith("exclude") else ("" if v is None else str(v)))
        self.run(self.spec_status, lambda: (f"Loaded {model}." if self.host.db.get_model_spec(model)
                                            else f"No saved spec for {model} — fill it in to make one."),
                 then=lambda _r, err: self.host.background(lambda: self.host.db.get_model_spec(model), then))

    def save_spec(self) -> None:
        from laser_trim_analyzer.core.maintenance import build_spec_save_data
        f = self.spec_fields
        data = build_spec_save_data(self.spec_model.currentText(), f["linearity_spec_text"].text(),
                                    f["linearity_spec_pct"].text(), f["exclude_points"].text(),
                                    f["exclude_points_ft"].text())
        if not data["model"]:
            self.spec_status.setText("Type or pick a model first.")
            return

        def work():
            _id, updated = self.host.db.save_model_spec(data)
            return f"{'Updated' if updated else 'Saved'} {data['model']}."
        self.run(self.spec_status, work, then=lambda _r, _e: self._refresh_specs())

    def delete_spec(self) -> None:
        model = self.spec_model.currentText().strip()
        if not model:
            self.spec_status.setText("Type or pick a model first.")
            return
        if not self.confirm("Delete the spec", f"Delete the saved spec for {model}?"):
            return
        self.run(self.spec_status, lambda: (f"Deleted {model}." if self.host.db.delete_model_spec(model)
                                            else f"No spec was saved for {model}."),
                 then=lambda _r, _e: self._refresh_specs())

    def import_specs(self) -> None:
        path = self.ask_file("The model reference spec sheet", "Excel workbook (*.xlsx *.xls)")
        if not path:
            return
        self.spec_status.setText("Importing…")

        def work():
            res = self.host.db.import_model_specs_from_excel(path)
            return (f"Imported: {res.get('added', 0)} added, {res.get('updated', 0)} updated, "
                    f"{res.get('skipped', 0)} skipped. Nothing was deleted.")
        self.run(self.spec_status, work, then=lambda _r, _e: self._refresh_specs())

    # ---- drift alerts -----------------------------------------------------------------------------------
    def _build_alerts(self):
        from laser_trim_analyzer.config import DRIFT_SENSITIVITY_PRESETS
        from laser_trim_analyzer.ml.drift_types import METRIC_GLOSS, METRIC_GROUPS, WATCHED_METRICS, metric_label
        w, lay = self._page("Drift alerts",
                            "How readily the drift watch flags a model. Tighter settings flag fewer models "
                            "and may miss a real drift; looser ones flag more, with more noise. The line "
                            "under the choice counts what each setting would flag on the data on file.")
        self.presets = QtWidgets.QButtonGroup(self)
        row = QtWidgets.QHBoxLayout()
        for i, name in enumerate(DRIFT_SENSITIVITY_PRESETS):
            b = QtWidgets.QRadioButton(name.capitalize())
            self.presets.addButton(b, i)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.presets.idClicked.connect(lambda _i: self.preview_alerts())
        self.alert_preview = label("", "strong", wrap=True)
        lay.addWidget(self.alert_preview)
        self.alert_status = label("", "dim", wrap=True)
        lay.addLayout(_row(_button("Apply this setting", self.apply_alerts), self.alert_status))
        lay.addSpacing(8)
        lay.addWidget(label("WHAT IS WATCHED", "eyebrow"))
        for group_title, _gloss, metrics in METRIC_GROUPS:
            lay.addWidget(label(group_title, "strong"))
            for m in metrics:
                if m in WATCHED_METRICS:
                    g = METRIC_GLOSS.get(m)
                    lay.addWidget(label(f"• {metric_label(m)}" + (f" — {g}" if g else ""), "dim", wrap=True))
        lay.addStretch(1)
        return w

    def _preset(self) -> str:
        from laser_trim_analyzer.config import DRIFT_SENSITIVITY_PRESETS
        i = self.presets.checkedId()
        return DRIFT_SENSITIVITY_PRESETS[i] if i >= 0 else self.host.config.ml.drift_sensitivity

    def _refresh_alerts(self) -> None:
        from laser_trim_analyzer.config import DRIFT_SENSITIVITY_PRESETS
        now = self.host.config.ml.drift_sensitivity
        b = self.presets.button(DRIFT_SENSITIVITY_PRESETS.index(now) if now in DRIFT_SENSITIVITY_PRESETS else 1)
        b.setChecked(True)
        self.preview_alerts()

    def preview_alerts(self) -> None:
        from laser_trim_analyzer.ml.manager import preview_alert_count
        preset = self._preset()
        self.alert_preview.setText(f"Counting what “{preset}” would flag…")

        def work():
            c = preview_alert_count(self.host.db, preset)
            return (f"At “{preset}”: {c['warning']} models on watch, {c['drift']} drifting, "
                    f"{c['out_of_control']} out of control.")
        self.run(self.alert_preview, work)

    def apply_alerts(self) -> None:
        from laser_trim_analyzer.ml.manager import apply_sensitivity_preset
        preset = self._preset()
        self.host.config.ml.drift_sensitivity = preset
        try:
            self.host.config.save()
        except Exception as exc:
            self.alert_status.setText(f"Not saved — {type(exc).__name__}: {exc}")
            return
        self.alert_status.setText(f"“{preset}” saved — working out the new limits…")
        self.run(self.alert_status, lambda: (f"“{preset}” applied: new limits on "
                                             f"{apply_sensitivity_preset(self.host.db, preset):,} watched figures."),
                 then=lambda _r, err: err is None and self.host.data_changed())

    # ---- training ------------------------------------------------------------------------------------------
    def _build_training(self):
        w, lay = self._page("Training",
                            "Train again on the data now on file. The drift watch's baselines feed the "
                            "Overview and each model's page; the per-model training is the threshold "
                            "optimiser, the failure predictor and the profiler. Each takes minutes, and "
                            "nothing else long can run meanwhile.")
        self.drift_bar = QtWidgets.QProgressBar()
        self.drift_bar.setTextVisible(False)
        self.drift_bar.setRange(0, 1)
        self.drift_status = label("", "dim", wrap=True)
        lay.addLayout(_row(_button("Retrain the drift watch", self.retrain_drift)))
        lay.addWidget(self.drift_bar)
        lay.addWidget(self.drift_status)
        lay.addSpacing(10)
        self.ml_status = label("", "dim", wrap=True)
        lay.addLayout(_row(_button("Retrain every model's thresholds, predictor and profile", self.retrain_models)))
        lay.addWidget(self.ml_status)
        lay.addStretch(1)
        return w

    def retrain_drift(self) -> None:
        from laser_trim_analyzer.ml.drift_training import train_drift_detector
        preset = self.host.config.ml.drift_sensitivity

        def progress(model, done, total):
            self.told.emit(self.drift_status, f"Training {done + 1:,} of {total:,} — {model}")

        def work():
            train_drift_detector(self.host.db, preset, progress_callback=progress)
            return "The drift watch is retrained."
        self.drift_bar.setRange(0, 0)
        self.drift_status.setText("Getting ready…")
        if not self.run(self.drift_status, work, job="A retrain of the drift watch",
                        then=lambda _r, err: (self.drift_bar.setRange(0, 1), self.drift_bar.setValue(1 if err is None else 0),
                                              err is None and self.host.data_changed())):
            self.drift_bar.setRange(0, 1)

    def retrain_models(self) -> None:
        def progress(prog):
            self.told.emit(self.ml_status, f"Training {getattr(prog, 'models_complete', '?')} of "
                                           f"{getattr(prog, 'models_total', '?')} — {getattr(prog, 'current_model', '')} "
                                           f"({getattr(prog, 'phase', '')})")

        def work():
            from laser_trim_analyzer.ml import MLManager
            mgr = MLManager(self.host.db)
            results = mgr.train_all_models(min_samples=getattr(self.host.config.ml, "min_samples_for_training", 20),
                                           progress_callback=progress)
            mgr.save_all()
            return f"Retrained {len(results):,} models."
        self.ml_status.setText("Getting ready…")
        self.run(self.ml_status, work, job="A retrain of every model")

    # ---- database ----------------------------------------------------------------------------------------------
    def _build_database(self):
        w, lay = self._page("Database",
                            "Look after what is stored. A clean-up deletes for good; everything else here "
                            "re-reads or re-works stored records and says what it changed.")
        self.db_status = label("", "dim", wrap=True)
        lay.addWidget(label("HEALTH", "eyebrow"))
        lay.addLayout(_row(_button("Scan the database", self.scan)))
        lay.addSpacing(8)
        lay.addWidget(label("CLEAN UP — DELETES FOR GOOD", "eyebrow"))
        self.clean = {}
        for key, text, _kw in CLEANUP_CATEGORIES:
            box = QtWidgets.QCheckBox(text)
            self.clean[key] = box
            lay.addWidget(box)
        self.before_on = QtWidgets.QCheckBox("Everything dated before (year-month-day):")
        self.before = QtWidgets.QLineEdit()
        self.before.setFixedWidth(150)
        self.before.setPlaceholderText("2019-01-01")
        lay.addLayout(_row(self.before_on, self.before))
        lay.addLayout(_row(_button("Count what would go", self.preview_cleanup),
                           _button("Delete what is ticked…", self.execute_cleanup)))
        lay.addSpacing(8)
        lay.addWidget(label("READ AGAIN AND RE-WORK", "eyebrow"))
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self.regrade_stop = _button("Stop", self.stop_regrade)
        self.regrade_stop.setEnabled(False)
        self.reread_stop = _button("Stop", self.stop_reread)
        self.reread_stop.setEnabled(False)
        stops = {self.regrade: self.regrade_stop, self.reread_fixed: self.reread_stop}
        for i, (text, fn, what) in enumerate((
                ("Offer skipped files again…", self.reset_skipped,
                 "Every file skipped on an earlier run is read on the next Process new files."),
                ("Retry files that could not be read…", self.retry_unreadable,
                 "Only the files that failed to read — worth it after an app update that reads more."),
                ("Work out the findings again", self.refresh_findings,
                 "Every model's findings, from the data on file. Changes no measurement."),
                ("Re-grade unit statuses…", self.recompute_statuses,
                 "Pass, on watch and fail again from the stored track results."),
                ("Fix missing tracks…", self.fix_tracks,
                 "Re-read records whose track measurements are missing, from the plant share."),
                ("Re-grade final tests…", self.regrade,
                 "Final tests graded before the window fix, read again from the plant share. Stop is safe: "
                 "what is written stays written."),
                ("Read again what the fixes change…", self.reread_fixed,
                 "Files stored before the December 2026 grading fixes that those fixes change: laser 1 files "
                 "with no cut and no read voltage, laser 2 and 3 files with rows past the sheet's point count, "
                 "and failures an allowed offset passes. Read again from the plant share. Stop is safe."),
        )):
            if fn in stops:                              # a run that can be stopped: its Stop beside it
                pair = QtWidgets.QWidget()
                pair.setLayout(_row(_button(text, fn), stops[fn]))
                pair.layout().setContentsMargins(0, 0, 0, 0)
                grid.addWidget(pair, i, 0, Qt.AlignLeft)
            else:
                grid.addWidget(_button(text, fn), i, 0, Qt.AlignLeft)
            grid.addWidget(label(what, "dim", wrap=True), i, 1)
        lay.addLayout(grid)
        lay.addSpacing(6)
        lay.addWidget(self.db_status)
        lay.addStretch(1)
        return w

    def scan(self) -> None:
        def work():
            health = self.host.db.scan_database_health()
            issues = list((health.get("issues") or {}).values())
            if not issues:
                return "Nothing to clean up was found."
            return (f"{health.get('total_dirty_records', 0):,} records with something wrong:\n"
                    + "\n".join(f"  • {i['label']}: {i['count']:,}" for i in issues))
        self.db_status.setText("Scanning…")
        self.run(self.db_status, work)

    def _cleanup_options(self) -> Optional[dict]:
        c = self.clean
        return build_cleanup_options(
            non_mps=c["non_mps"].isChecked(), before_date_enabled=self.before_on.isChecked(),
            date_str=self.before.text(), suspect=c["suspect"].isChecked(), unknown=c["unknown"].isChecked(),
            error=c["error"].isChecked(), no_tracks=c["no_tracks"].isChecked(),
            misclassified_ft=c["misclassified_ft"].isChecked(),
            mps_models=self.host.config.active_models.mps_models)

    def preview_cleanup(self) -> None:
        opts = self._cleanup_options()
        if opts is None:
            self.db_status.setText("Tick at least one kind (“not on the active list” needs an active list; a date "
                                   "is written year-month-day).")
            return
        self.db_status.setText("Counting…")
        self.run(self.db_status, lambda: (lambda p: f"{p['records_to_delete']:,} of {p['total_records']:,} "
                                                    f"records would be deleted.")(self.host.db.preview_cleanup(**opts)))

    def execute_cleanup(self) -> None:
        opts = self._cleanup_options()
        if opts is None:
            self.db_status.setText("Tick at least one kind first.")
            return
        if not self.confirm("Delete for good", "Delete every record of the kinds ticked? This cannot be undone."):
            return
        self.db_status.setText("Deleting…")
        self.run(self.db_status, lambda: (lambda r: f"Deleted {r['analyses']:,} records (with their "
                                                    f"{r['tracks']:,} track results and {r['alerts']:,} alerts)."
                                          )(self.host.db.execute_cleanup(**opts)),
                 job="A clean-up", then=lambda _r, err: err is None and self.host.data_changed())

    def _count_then(self, count: Callable[[], object], ask: Callable[[object], Optional[str]],
                    title: str, go: Callable[[], None]) -> None:
        """Count on a worker, ask on the window's thread (None = nothing to do, said already), go."""
        def then(n, _err):
            question = ask(n)
            if not question:
                return                                  # ask() has said why there is nothing to do
            if self.confirm(title, question):
                go()
            else:
                self.db_status.setText("Nothing was changed.")
        self.db_status.setText("Counting…")
        set_role(self.db_status, "dim")                 # a failure shown before is not this one's
        self.host.background(count, lambda n, err: (
            (self.db_status.setText(f"Could not count — {type(err).__name__}: {err}"), set_role(self.db_status, "bad"))
            if err is not None else then(n, None)))

    def reset_skipped(self) -> None:
        def ask(n):
            if not n:
                self.db_status.setText("No files are being skipped.")
                return None
            return f"Offer {n:,} skipped files again? They are read on the next Process new files."
        self._count_then(self.host.db.count_skipped_files, ask, "Offer skipped files again",
                         lambda: self.run(self.db_status, lambda: f"{self.host.db.reset_skipped_files():,} files "
                                                                  f"will be read on the next run."))

    def retry_unreadable(self) -> None:
        def ask(n):
            if not n:
                self.db_status.setText("No files are being skipped for being unreadable.")
                return None
            return (f"Offer {n:,} files again that could not be read on an earlier run?\n\nThey are read on the "
                    "next Process new files; any that still cannot be read are recorded again. Files skipped for "
                    "not being test data, and copies already stored under another path, are left alone.")
        self._count_then(self.host.db.count_failed_file_markers, ask, "Retry files that could not be read",
                         lambda: self.run(self.db_status, lambda: f"{self.host.db.reset_failed_file_markers():,} "
                                                                  f"files will be read again on the next run."))

    def refresh_findings(self) -> None:
        from laser_trim_analyzer.findings import engine

        def work():
            report: dict = {}
            stored = engine.refresh_findings(self.host.db, None, report)
            failed, partial = report.get("failed_models") or {}, report.get("analyzer_errors") or {}
            msg = f"{stored:,} findings worked out" + (f" across {report['models']:,} models" if report.get("models") is not None else "")
            if not failed and not partial:
                return msg + "."
            names = sorted(set(failed) | set(partial))
            return (f"{msg} — but {len(failed):,} models could not be worked out at all and {len(partial):,} had "
                    f"one analysis fail ({', '.join(names[:8])}{' …' if len(names) > 8 else ''}). The log has the details.")
        self.db_status.setText("Working out every model's findings… this can take a few minutes.")
        self.run(self.db_status, work, job="A findings refresh", then=lambda _r, err: err is None and self.host.data_changed())

    def recompute_statuses(self) -> None:
        def ask(p):
            if not p["changed"]:
                self.db_status.setText(f"Statuses already agree with the track results — {p['examined']:,} checked, "
                                       f"{p['skipped_null_flags']:,} skipped (missing pass flags).")
                return None
            moves = ", ".join(f"{k}: {v:,}" for k, v in sorted(p["transitions"].items()))
            return (f"Re-grade {p['changed']:,} of {p['examined']:,} units from their stored results?\n\n{moves}\n\n"
                    f"{p['skipped_null_flags']:,} skipped (missing pass flags — fix missing tracks first). Only the "
                    "status is rewritten; no measurement changes.")

        def go():
            def work():
                r = self.host.db.recompute_overall_statuses(dry_run=False)
                return f"Re-graded {r['changed']:,} units ({', '.join(f'{k}: {v:,}' for k, v in sorted(r['transitions'].items()))})."
            self.run(self.db_status, work, job="A status re-grade", then=lambda _r, err: err is None and self.host.data_changed())
        self._count_then(lambda: self.host.db.recompute_overall_statuses(dry_run=True), ask, "Re-grade unit statuses", go)

    def fix_tracks(self) -> None:
        from laser_trim_analyzer.core.track_repair import repair_missing_tracks
        db = self.host.db

        def ask(n):
            n_ft, n_trim = n
            if not (n_ft or n_trim):
                self.db_status.setText("No records are missing tracks.")
                return None
            return (f"Re-read {n_ft + n_trim:,} records with missing track measurements ({n_ft:,} final test, "
                    f"{n_trim:,} trim) from their workbooks on the plant share?\n\nOff the work network they cannot "
                    "be reached and nothing changes. This can take several minutes.")

        def go():
            def progress(done, total, phase):
                self.told.emit(self.db_status, f"Re-reading {phase} {done:,} of {total:,}…")
            self.run(self.db_status, lambda: repair_missing_tracks(db=db, progress=progress, linked_only=False).summary(),
                     job="A track repair", then=lambda _r, err: err is None and self.host.data_changed())
        self._count_then(lambda: (len(db.get_final_tests_missing_tracks()),
                                  len(db.get_trim_records_missing_tracks(linked_only=False))),
                         ask, "Fix missing tracks", go)

    def regrade(self) -> None:
        from laser_trim_analyzer.core.ft_regrade import format_regrade_line, regrade_final_tests
        busy = self.host.busy()
        if busy:
            self.db_status.setText(f"{busy} is still running — let it finish first: both work on the same database.")
            return

        def ask(n):
            if not n:
                self.db_status.setText("Every final test is already graded on the window its sheet grades.")
                return None
            return (f"Re-grade {n:,} final tests graded before the window fix?\n\nEach is read again from its workbook "
                    "on the plant share and graded on the rows the sheet itself grades. Off the work network nothing "
                    "changes.\n\nLast two years' failures go first, so a run stopped early has done the rows the "
                    "screens read. Stop is safe: what is written stays written, and starting again carries on.\n\n"
                    "Every final-test figure can move afterwards.")

        def go():
            cancel = threading.Event()
            self._regrade_cancel = cancel
            self.regrade_stop.setEnabled(True)

            def progress(done, total, name, rate, eta):
                self.told.emit(self.db_status, f"{format_regrade_line(done, total, rate, eta)}\n{name}")

            def finish(_r, err):
                self._regrade_cancel = None
                self.regrade_stop.setEnabled(False)
                if err is None:
                    self.host.data_changed()
            if not self.run(self.db_status, lambda: regrade_final_tests(self.host.db, progress=progress, cancel=cancel,
                                                                        only_legacy=True, apply=True).summary(),
                            job="A final-test re-grade", cancel=cancel, then=finish):
                self._regrade_cancel = None                # another job started between the count and the yes
                self.regrade_stop.setEnabled(False)
        self._count_then(self.host.db.count_legacy_ft_verdicts, ask, "Re-grade final tests", go)

    def reread_fixed(self) -> None:
        """The stored files the grading fixes of 2026-12-18 change, read again (core/reread)."""
        from laser_trim_analyzer.core import reread as rr
        busy = self.host.busy()
        if busy:
            self.db_status.setText(f"{busy} is still running — let it finish first: both work on the same database.")
            return
        db, config = self.host.db, self.host.config
        chosen: dict = {}

        def count():
            chosen["selection"] = rr.select(db)
            return chosen["selection"]

        def ask(selection):
            if not len(selection):
                self.db_status.setText("No stored file is one the grading fixes change.")
                return None
            return selection.question()

        def go():
            cancel = threading.Event()
            self._reread_cancel = cancel
            self.reread_stop.setEnabled(True)

            def progress(line):
                self.told.emit(self.db_status, line)

            def finish(_r, err):
                self._reread_cancel = None
                self.reread_stop.setEnabled(False)
                if err is None:
                    self.host.data_changed()
            if not self.run(self.db_status, lambda: rr.reread(db, config, chosen["selection"], progress=progress,
                                                              cancel=cancel).summary(),
                            job="A re-read of stored files", cancel=cancel, then=finish):
                self._reread_cancel = None                 # another job started between the count and the yes
                self.reread_stop.setEnabled(False)
        self._count_then(count, ask, "Read again what the fixes change", go)
        self.db_status.setText("Looking through the stored files… this takes about a minute.")   # not "Counting…"

    def stop_reread(self) -> None:
        if self._reread_cancel is not None:
            self._reread_cancel.set()
            self.db_status.setText("Stopping after the files in hand…")

    def stop_regrade(self) -> None:
        if self._regrade_cancel is not None:
            self._regrade_cancel.set()
            self.db_status.setText("Stopping after the records in hand…")

    # ---- this copy ---------------------------------------------------------------------------------------------
    def _build_copy(self):
        w, lay = self._page("This copy of the app", "")
        self.facts = label("", None, wrap=True)
        lay.addWidget(self.facts)
        lay.addStretch(1)
        return w

    def _refresh_copy(self) -> None:
        self.facts.setText("\n".join(describe(self.host.config, self.host.db)))


def primary_button(text: str, fn: Callable[[], None]) -> QtWidgets.QPushButton:
    b = primary(text)
    b.clicked.connect(lambda _checked=False: fn())
    return b
