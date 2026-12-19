"""The new screens' Settings (2026-12-17): every tool that used to live on the classic screens, and
the quality logs, in the one app -- James: "i dont want 2 or 3 apps living inside each other".

Driven WITHOUT a window (Qt's offscreen platform), on a scratch database. A question the page
would ask the user (a file to choose, a yes before a delete) is answered by the test. Every
backlog, spec and log here is INVENTED.
"""
import os
import shutil
import sys
import threading
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"          # before PySide6 is imported: no window, ever
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from PySide6 import QtGui, QtWidgets

from test_qt_pages import FakeConfig, PACKAGE, _settle, qapp, win     # noqa: F401  (fixtures)
from test_quality_logs import mrb_file


@pytest.fixture
def page(win):
    win.show_page("settings")
    return win.pages["settings"]


def _all_text(widget) -> str:
    said = [w.text() for w in widget.findChildren(QtWidgets.QLabel)]
    said += [w.text() for w in widget.findChildren(QtWidgets.QAbstractButton)]
    return "\n".join(said)


def test_settings_carries_every_tool_and_opens_no_other_screens(page):
    from laser_trim_analyzer.gui.qt import settings_page as sp
    assert [k for k, _ in sp.SECTIONS] == ["files", "prices", "specs", "alerts", "training", "database", "copy"]
    assert page.nav.count() == len(sp.SECTIONS)
    assert "classic" not in _all_text(page).lower()
    source = (PACKAGE / "gui" / "qt" / "settings_page.py").read_text(encoding="utf-8")
    assert "--v6" not in source and "subprocess" not in source and not hasattr(sp, "classic_command")


# ---- the quality logs ---------------------------------------------------------------------------
def test_a_log_is_chosen_remembered_read_and_described(win, page, qapp, tmp_path, monkeypatch):
    path = mrb_file(tmp_path)
    monkeypatch.setattr(page, "ask_file", lambda *a, **k: path)
    page.show_section("files")
    page.choose_log("mrb")
    assert win.config.quality_logs.paths == {"mrb": path} and win.config.saved >= 1
    state = page.logs["mrb"]["state"]
    assert _settle(qapp, lambda: "2 rows, 2 counted" in state.text())
    assert page.logs["mrb"]["path"].text() == path
    assert win.db.quality_log_files()["mrb"]["rows"] == 2
    assert "No file chosen" in page.logs["returns"]["path"].text()


def test_a_newer_numbered_copy_is_offered_never_switched_to(win, page, qapp, tmp_path, monkeypatch):
    first = tmp_path / "MRB_Log_v1.xlsx"
    shutil.copy(mrb_file(tmp_path), first)
    monkeypatch.setattr(page, "ask_file", lambda *a, **k: str(first))
    page.show_section("files")
    page.choose_log("mrb")
    assert _settle(qapp, lambda: "2 rows" in page.logs["mrb"]["state"].text())
    assert page.logs["mrb"]["newer"].isHidden()
    shutil.copy(first, tmp_path / "MRB_Log_v2.xlsx")
    page.refresh()
    newer = page.logs["mrb"]["newer"]
    assert _settle(qapp, lambda: not newer.isHidden())
    assert "MRB_Log_v2.xlsx" in newer.text()
    assert win.config.quality_logs.paths["mrb"] == str(first)          # offered, not taken
    page.use_newer("mrb")
    assert win.config.quality_logs.paths["mrb"] == str(tmp_path / "MRB_Log_v2.xlsx")


def test_a_log_that_cannot_be_read_is_named_on_its_row(win, page, qapp, tmp_path):
    page.show_section("files")
    page.set_log("returns", str(tmp_path / "gone" / "RMA.xlsx"))
    assert _settle(qapp, lambda: "Could not be read" in page.logs["returns"]["state"].text())
    assert "not there" in page.logs["returns"]["state"].text()


def test_stopping_a_log_asks_first_then_takes_its_rows_out(win, page, qapp, tmp_path, monkeypatch):
    page.show_section("files")
    page.set_log("mrb", mrb_file(tmp_path))
    assert _settle(qapp, lambda: "2 rows" in page.logs["mrb"]["state"].text())
    monkeypatch.setattr(page, "confirm", lambda *a: False)
    page.forget_log("mrb")
    assert win.config.quality_logs.paths.get("mrb") and win.db.quality_log_files().get("mrb")
    monkeypatch.setattr(page, "confirm", lambda *a: True)
    page.forget_log("mrb")
    assert "mrb" not in win.config.quality_logs.paths
    assert _settle(qapp, lambda: "mrb" not in win.db.quality_log_files())
    assert (tmp_path / "MRB_Disposition_Log.xlsx").exists()             # the file itself is not touched


def test_process_new_files_reads_the_changed_logs_after_the_folders(win, qapp, tmp_path, monkeypatch):
    import laser_trim_analyzer.gui.qt.process_page as pp
    from laser_trim_analyzer.core.ingest_run import IngestReport
    monkeypatch.setattr(win, "data_changed", lambda: None)
    order = []

    def folders(*a, **k):
        order.append("folders")
        return IngestReport()
    monkeypatch.setattr(pp.ingest_run, "run_folders", folders)
    proc = win.pages["process"]
    win.config.quality_logs.paths["mrb"] = mrb_file(tmp_path)
    win.config.quality_logs.paths["returns"] = str(tmp_path / "gone.xlsx")
    proc.refresh()
    assert proc.go.isEnabled()                                    # a log alone is something to read
    assert proc.start() is True
    assert _settle(qapp, lambda: not proc.running)
    assert order == []                                            # no folders: none were read
    said = proc.summary.text()
    assert "MRB disposition log: 2 rows read, 2 counted." in said
    assert "Returns (RMA list): cannot be opened" in said
    win.config.ingest.folders = [str(tmp_path)]
    assert proc.start() is True
    assert _settle(qapp, lambda: not proc.running)
    assert order == ["folders"] and "MRB disposition log: unchanged since" in proc.summary.text()


# ---- prices, specs, alerts -----------------------------------------------------------------------
def test_a_backlog_upload_sets_prices_and_the_active_list(win, page, qapp, tmp_path, monkeypatch):
    sheet = tmp_path / "backlog.csv"
    sheet.write_text("Item ID,Balance,Unit Price,Order Date\n"
                     "6607,3,12.5,2026-01-02\n6607,2,14,2026-02-02\nWIDGET,1,1,2026-01-01\n")
    monkeypatch.setattr(win, "data_changed", lambda: None)
    page.show_section("prices")
    monkeypatch.setattr(page, "ask_file", lambda *a, **k: str(sheet))
    page.upload_backlog()
    assert _settle(qapp, lambda: "1 active models" in page.backlog_summary.text())
    cfg = win.config.active_models
    assert cfg.backlog_models == ["6607"] and cfg.model_prices == {"6607": 14.0} and "6607" in cfg.mps_models
    page.toggle_unmatched()
    assert page.unmatched.toPlainText() == "WIDGET"
    page.pinned.setPlainText("7953\n7953\n")
    page.ratio.setText("not a number")
    page.save_prices()
    assert cfg.pinned_models == ["7953"] and cfg.mps_models == ["6607", "7953"]
    assert cfg.cost_ratio == 0.5 and "not a number" in page.prices_saved.text()


def test_a_model_spec_is_saved_loaded_and_deleted_only_after_a_yes(win, page, qapp, monkeypatch):
    page.show_section("specs")
    page.spec_model.setEditText("6607")
    page.spec_fields["linearity_spec_pct"].setText("0.5")
    page.spec_fields["exclude_points"].setText("0-2, 48-50")
    page.save_spec()
    assert _settle(qapp, lambda: page.spec_status.text() == "Saved 6607.")
    assert win.db.get_model_spec("6607")["linearity_spec_pct"] == 0.5
    for e in page.spec_fields.values():
        e.setText("")
    page.load_spec("6607")
    assert _settle(qapp, lambda: page.spec_fields["exclude_points"].text() == "0-2, 48-50")
    monkeypatch.setattr(page, "confirm", lambda *a: False)
    page.delete_spec()
    assert win.db.get_model_spec("6607") is not None
    monkeypatch.setattr(page, "confirm", lambda *a: True)
    page.delete_spec()
    assert _settle(qapp, lambda: page.spec_status.text() == "Deleted 6607.")
    assert win.db.get_model_spec("6607") is None


def test_the_drift_alert_choice_counts_and_is_saved(win, page, qapp, monkeypatch):
    import laser_trim_analyzer.ml.manager as mlm
    monkeypatch.setattr(mlm, "preview_alert_count",
                        lambda db, preset: {"warning": 3, "drift": 2, "out_of_control": 1} if preset == "tight"
                        else {"warning": 9, "drift": 8, "out_of_control": 7})
    monkeypatch.setattr(mlm, "apply_sensitivity_preset", lambda db, preset: 42)
    monkeypatch.setattr(win, "data_changed", lambda: None)
    page.show_section("alerts")
    assert _settle(qapp, lambda: page.alert_preview.text().startswith("At “standard”: 9 models on watch"))
    page.presets.button(2).click()
    assert _settle(qapp, lambda: page.alert_preview.text() ==
                   "At “tight”: 3 models on watch, 2 drifting, 1 out of control.")
    page.apply_alerts()
    assert win.config.ml.drift_sensitivity == "tight" and win.config.saved >= 1
    assert _settle(qapp, lambda: page.alert_status.text() == "“tight” applied: new limits on 42 watched figures.")


def test_a_retrain_reports_progress_from_its_thread_and_holds_the_one_long_run(win, page, qapp, monkeypatch):
    import laser_trim_analyzer.ml.drift_training as dt
    gate, seen = threading.Event(), []

    def train(db, preset, progress_callback=None):
        progress_callback("9001", 0, 2)
        gate.wait(10)
        seen.append(threading.current_thread() is threading.main_thread())
    monkeypatch.setattr(dt, "train_drift_detector", train)
    monkeypatch.setattr(win, "data_changed", lambda: None)
    page.show_section("training")
    page.retrain_drift()
    assert _settle(qapp, lambda: page.drift_status.text() == "Training 1 of 2 — 9001")
    assert win.busy() == "A retrain of the drift watch"
    gate.set()
    assert _settle(qapp, lambda: page.drift_status.text() == "The drift watch is retrained.")
    assert seen == [False] and win.busy() is None


# ---- the database --------------------------------------------------------------------------------
def test_a_clean_up_counts_first_and_deletes_only_after_a_yes(win, page, qapp, monkeypatch):
    from test_model_parts import _trim
    _trim(win.db, "6607", 99, "ERROR")
    monkeypatch.setattr(win, "data_changed", lambda: None)
    page.show_section("database")
    page.preview_cleanup()
    assert "Tick at least one kind" in page.db_status.text()
    page.clean["error"].setChecked(True)
    page.preview_cleanup()
    assert _settle(qapp, lambda: page.db_status.text().startswith("1 of "))
    monkeypatch.setattr(page, "confirm", lambda *a: False)
    page.execute_cleanup()
    assert win.db.preview_cleanup(delete_error_status=True)["records_to_delete"] == 1
    monkeypatch.setattr(page, "confirm", lambda *a: True)
    page.execute_cleanup()
    assert _settle(qapp, lambda: page.db_status.text().startswith("Deleted 1 records"))
    assert win.db.preview_cleanup(delete_error_status=True)["records_to_delete"] == 0


def test_a_job_counts_first_and_says_what_came_of_the_answer(win, page, qapp, monkeypatch):
    asked = []
    monkeypatch.setattr(page, "confirm", lambda *a: asked.append(a) or False)
    monkeypatch.setattr(win.db, "count_legacy_ft_verdicts", lambda: 0)
    page.show_section("database")
    page.regrade()
    assert _settle(qapp, lambda: page.db_status.text() == "Every final test is already graded on the window its sheet grades.")
    page.fix_tracks()                                             # the scratch database has some: it asks
    assert _settle(qapp, lambda: page.db_status.text() == "Nothing was changed.")
    assert len(asked) == 1 and "missing track measurements" in asked[0][1]
    monkeypatch.setattr(win.db, "get_final_tests_missing_tracks", lambda: [])
    monkeypatch.setattr(win.db, "get_trim_records_missing_tracks", lambda linked_only=True: [])
    page.fix_tracks()
    assert _settle(qapp, lambda: page.db_status.text() == "No records are missing tracks.")
    assert len(asked) == 1


def test_one_long_run_at_a_time_and_the_window_stays_open_during_one(win, page, qapp, tmp_path, monkeypatch):
    import laser_trim_analyzer.gui.qt.process_page as pp
    from laser_trim_analyzer.core.ingest_run import IngestReport
    gate = threading.Event()
    assert page.run(page.db_status, lambda: (gate.wait(10), "done")[1], job="A findings refresh") is True
    assert win.busy() == "A findings refresh"
    assert page.run(page.db_status, lambda: "no", job="A clean-up") is False
    assert page.db_status.text().startswith("A findings refresh is still running")
    proc = win.pages["process"]
    assert proc.start([str(tmp_path)]) is False
    assert proc.summary.text().startswith("A findings refresh is still running")
    shut = QtGui.QCloseEvent()
    win.closeEvent(shut)
    assert not shut.isAccepted()
    gate.set()
    assert _settle(qapp, lambda: page.db_status.text() == "done")
    assert win.busy() is None
    # ...and the other way round: a Settings job waits for Process new files.
    monkeypatch.setattr(win, "data_changed", lambda: None)
    hold = threading.Event()
    monkeypatch.setattr(pp.ingest_run, "run_folders", lambda *a, **k: (hold.wait(10), IngestReport())[1])
    assert proc.start([str(tmp_path)]) is True
    assert page.run(page.db_status, lambda: "no", job="A clean-up") is False
    assert page.db_status.text().startswith("Process new files is still running")
    hold.set()
    assert _settle(qapp, lambda: not proc.running)


# ---- review, 2026-12-17 ----------------------------------------------------------------------------
def test_a_log_is_not_dropped_while_a_run_could_put_it_back(win, page, qapp, tmp_path, monkeypatch):
    """"Stop reading it" waits for a running job: a read in flight would store the rows again after
    they were taken out, while the row said they were gone."""
    path = mrb_file(tmp_path)
    monkeypatch.setattr(page, "ask_file", lambda *a, **k: path)
    page.show_section("files")
    page.choose_log("mrb")
    state = page.logs["mrb"]["state"]
    assert _settle(qapp, lambda: "2 rows, 2 counted" in state.text())
    asked = []
    monkeypatch.setattr(page, "confirm", lambda *a, **k: asked.append(a) or True)
    cancel = threading.Event()
    win.job_started("Processing new files", cancel)
    page.forget_log("mrb")
    assert asked == [] and "still running" in state.text()        # refused before it asks
    assert win.config.quality_logs.paths == {"mrb": path} and win.db.quality_log_files()["mrb"]["rows"] == 2
    win.job_ended(cancel)
    page.forget_log("mrb")
    assert _settle(qapp, lambda: "mrb" not in win.db.quality_log_files())
    assert win.config.quality_logs.paths == {} and len(asked) == 1


def test_a_failure_reading_the_logs_keeps_the_folders_report(win, qapp, tmp_path, monkeypatch):
    import laser_trim_analyzer.gui.qt.process_page as pp
    from laser_trim_analyzer.core.ingest_run import IngestReport
    monkeypatch.setattr(win, "data_changed", lambda: None)

    def folders(*a, on_folder_start=None, **k):
        on_folder_start(1, 1, str(tmp_path))
        return IngestReport()

    def locked(*a, **k):
        raise OSError("invented: the database is locked")
    monkeypatch.setattr(pp.ingest_run, "run_folders", folders)
    monkeypatch.setattr(pp.QL, "read_all", locked)
    proc = win.pages["process"]
    win.config.ingest.folders = [str(tmp_path)]
    win.config.quality_logs.paths["mrb"] = mrb_file(tmp_path)
    proc.refresh()
    assert proc.start() is True
    assert _settle(qapp, lambda: not proc.running)
    said = proc.summary.text()
    assert not said.startswith("Stopped") and len(said.splitlines()) >= 2, said        # the folders' line stays
    assert said.splitlines()[-1] == "The quality logs could not be read — OSError: invented: the database is locked", said


def test_the_re_read_counts_first_asks_with_every_number_and_says_what_came_of_it(win, page, qapp, monkeypatch):
    """Settings > Read again what the fixes change (2026-12-18). The selection and the run are
    core/reread's and have their own tests; this is the button: nothing to do is said and asks
    nothing, a selection is put to the user in words, and the run's own summary is what is shown."""
    from laser_trim_analyzer.core import reread as rr
    asked, seen = [], {}
    monkeypatch.setattr(page, "confirm", lambda *a: asked.append(a) or True)
    monkeypatch.setattr(rr, "select", lambda db, **k: rr.Selection())
    page.show_section("database")
    page.reread_fixed()
    assert _settle(qapp, lambda: page.db_status.text() == "No stored file is one the grading fixes change.")
    assert not asked

    selection = rr.Selection(files=[rr.Candidate(1, "9999_1_TEST DATA_1-2-2026_9-00 AM.xls", None, "9999",
                                                 (rr.PAST_COUNT,))], final_test_ids=[4, 5])
    monkeypatch.setattr(rr, "select", lambda db, **k: selection)

    def fake(db, config, chosen, *, progress=None, cancel=None):
        seen.update(db=db, chosen=chosen, lit=page.reread_stop.isEnabled(), busy=win.busy())
        progress("Reading again 1 of 1…")
        return rr.RereadReport(selected=1, read=1, now_pass=1, final_tests_selected=2, final_tests_regraded=2)
    monkeypatch.setattr(rr, "reread", fake)
    monkeypatch.setattr(win, "data_changed", lambda: seen.setdefault("told", True))
    page.reread_fixed()
    assert _settle(qapp, lambda: "1 file read again" in page.db_status.text()), page.db_status.text()
    assert "1 that failed now passes" in page.db_status.text() and "2 final tests re-graded" in page.db_status.text()
    question = asked[0][1]
    assert question.startswith("Read 1 laser file again and re-grade 2 final tests?")
    assert "rows past the sheet's own point count" in question and "Stop is safe" in question
    assert seen["db"] is win.db and seen["chosen"] is selection and seen["told"] is True
    assert seen["lit"] is True and seen["busy"] == "A re-read of stored files"
    assert not page.reread_stop.isEnabled() and page._reread_cancel is None and win.busy() is None


def test_a_re_read_the_user_declines_changes_nothing(win, page, qapp, monkeypatch):
    from laser_trim_analyzer.core import reread as rr
    monkeypatch.setattr(page, "confirm", lambda *a: False)
    monkeypatch.setattr(rr, "select", lambda db, **k: rr.Selection(final_test_ids=[9]))
    monkeypatch.setattr(rr, "reread", lambda *a, **k: pytest.fail("declined: nothing may run"))
    page.show_section("database")
    page.reread_fixed()
    assert _settle(qapp, lambda: page.db_status.text() == "Nothing was changed.")
    assert not page.reread_stop.isEnabled()


def test_stop_reaches_a_re_read_in_flight(win, page, qapp, monkeypatch):
    from laser_trim_analyzer.core import reread as rr
    started, let_go = threading.Event(), threading.Event()
    monkeypatch.setattr(page, "confirm", lambda *a: True)
    monkeypatch.setattr(rr, "select", lambda db, **k: rr.Selection(final_test_ids=[9]))

    def slow(db, config, chosen, *, progress=None, cancel=None):
        started.set()
        let_go.wait(10)
        return rr.RereadReport(final_tests_selected=1, stopped=cancel.is_set())
    monkeypatch.setattr(rr, "reread", slow)
    monkeypatch.setattr(win, "data_changed", lambda: None)
    page.show_section("database")
    page.reread_fixed()
    assert _settle(qapp, started.is_set)
    assert page.reread_stop.isEnabled()
    page.stop_reread()
    assert page._reread_cancel.is_set() and "Stopping" in page.db_status.text()
    let_go.set()
    assert _settle(qapp, lambda: page.db_status.text().startswith("Stopped early"))
    assert not page.reread_stop.isEnabled()


def test_a_regrade_refused_at_the_last_moment_leaves_no_stop_button_lit(win, page, qapp, monkeypatch):
    page.show_section("database")
    cancel = threading.Event()

    def count_then(count, ask, title, go):
        win.job_started("Processing new files", cancel)           # started between the count and the yes
        go()
    monkeypatch.setattr(page, "_count_then", count_then)
    page.regrade()
    assert "still running" in page.db_status.text()
    assert not page.regrade_stop.isEnabled() and page._regrade_cancel is None
    win.job_ended(cancel)
