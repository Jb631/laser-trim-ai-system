"""Settings: the folders Process new files reads, where the data is, and the way to the rest.

The folder list is the config's own (config.ingest: ordered, saved to data/config.yaml). The
settings that are used a few times a year -- per-model specs, model training, alert thresholds,
the backlog with its unit prices, database clean-up -- stay on the classic (V6) screens, which
this page opens; they are not copied here.
"""
from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import List

from PySide6 import QtWidgets

from laser_trim_analyzer.gui.qt.process_page import label

logger = logging.getLogger(__name__)
CLASSIC = ("Per-model specs, model training, alert thresholds, the backlog (unit prices) and database "
           "clean-up are on the classic screens.")


def classic_command() -> List[str]:
    """The command that starts the classic (V6) screens: this same Python, this same app."""
    return [sys.executable, "-m", "laser_trim_analyzer", "--v6"]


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


class SettingsPage(QtWidgets.QWidget):
    def __init__(self, host, parent=None):
        super().__init__(parent)
        self.host = host
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 22)
        lay.setSpacing(10)
        lay.addWidget(label("THIS COPY OF THE APP", "eyebrow"))
        lay.addWidget(label("Settings", "title"))
        lay.addSpacing(8)
        lay.addWidget(label("FOLDERS READ BY “PROCESS NEW FILES”, IN ORDER", "eyebrow"))
        self.folders = QtWidgets.QListWidget()
        self.folders.setMaximumHeight(220)
        lay.addWidget(self.folders)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Add a folder…", self.add), ("Remove", self.remove),
                         ("Move up", lambda: self.move(-1)), ("Move down", lambda: self.move(1))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.note = label("", "dim", wrap=True)
        lay.addWidget(self.note)
        lay.addSpacing(14)
        lay.addWidget(label("WHERE THE DATA IS", "eyebrow"))
        self.facts = label("", None, wrap=True)
        lay.addWidget(self.facts)
        lay.addSpacing(14)
        lay.addWidget(label("EVERYTHING ELSE", "eyebrow"))
        lay.addWidget(label(CLASSIC, "dim", wrap=True))
        row2 = QtWidgets.QHBoxLayout()
        classic = QtWidgets.QPushButton("Open the classic screens")
        classic.clicked.connect(self.open_classic)
        row2.addWidget(classic)
        row2.addStretch(1)
        lay.addLayout(row2)
        lay.addStretch(1)

    def refresh(self) -> None:
        from laser_trim_analyzer.config import missing_ingest_folders
        folders = list(self.host.config.ingest.folders)
        missing = dict(missing_ingest_folders(folders))
        keep = self.folders.currentRow()
        self.folders.clear()
        for f in folders:
            self.folders.addItem(f + (f"     — cannot be used: {missing[f]}" if f in missing else ""))
        self.folders.setCurrentRow(min(max(keep, 0), len(folders) - 1))
        self.facts.setText("\n".join(describe(self.host.config, self.host.db)))

    def _saved(self, said: str) -> None:
        try:
            self.host.config.save()
            self.note.setText(said)
        except Exception as exc:
            logger.exception("settings: the folder list could not be saved")
            self.note.setText(f"Not saved — {type(exc).__name__}: {exc}")
        self.refresh()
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

    def open_classic(self) -> None:
        from laser_trim_analyzer.config import get_app_directory
        try:
            subprocess.Popen(classic_command(), cwd=str(get_app_directory()))
            self.note.setText("The classic screens are opening in their own window.")
        except Exception as exc:
            logger.exception("settings: the classic screens could not be started")
            self.note.setText(f"Could not start them — {type(exc).__name__}: {exc}. Run run_v6.bat instead.")
