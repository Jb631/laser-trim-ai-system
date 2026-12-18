"""Overview ▸ Drift watch (2026-12-17): the models the drift watch flags NOW, in words.

The watch kept running after V6's drift tab went (every ingest advances it; Settings retrains and
tunes it), but no screen said which models it flagged, so its work reached no one. This list is
ml/manager.get_drifting_models in the Overview's words: the state, the measurement, how it moved,
its trained level beside its recent one. An empty list must say WHICH empty it is -- nothing flagged,
or never trained -- so "not trained" can never read as "nothing is drifting". Real training on
invented data (tests/test_drift_live_advance._seed), no stand-ins.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_drift_live_advance import _seed

CALM = [0.010 + (i % 3) * 0.0002 for i in range(60)]
DRIFTY = [0.010 + (i % 3) * 0.0002 for i in range(42)] + [0.010 + (k + 1) * 0.003 for k in range(18)]


def _db(tmp_path, *, drifty=True, train=True):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.ml.drift_training import train_drift_detector
    db = DatabaseManager(tmp_path / "drift.db")
    _seed(db, "CALM", CALM, units=3)
    if drifty:
        _seed(db, "DRIFTY", DRIFTY, units=3)
    if train:
        train_drift_detector(db, sensitivity_preset="standard")
    return db


def test_the_drift_watch_lists_every_model_it_flags_in_words(tmp_path):
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    from laser_trim_analyzer.ml.drift_types import METRIC_LABELS
    from laser_trim_analyzer.ml.manager import get_drifting_models, get_model_drift_status
    db = _db(tmp_path)
    flagged = get_drifting_models(db)
    assert [a.model for a in flagged] == ["DRIFTY"]                   # the watch's own answer
    a = flagged[0]
    st = get_model_drift_status(db, "DRIFTY").per_metric[a.worst_metric]
    data = OverviewData(db, days=None)
    sheet = data.views["drift"]
    assert sheet.title == "Drift watch" and "drift watch" not in data.failed
    rows = {r[sheet.col("Model")]: r for r in sheet.rows}
    assert set(rows) == {"DRIFTY"}                                    # CALM is not flagged: not listed
    r = rows["DRIFTY"]
    assert r[sheet.col("State")] == {1: "On watch", 2: "Drifting", 3: "Out of control"}[int(a.tier)]
    assert r[sheet.col("Measurement")] == METRIC_LABELS[a.worst_metric]
    assert r[sheet.col("How it moved")] == {"step_change": "a step change", "slow_drift": "a slow drift"}[a.alert_type.value]
    assert a.worst_metric == "untrimmed_resistance"                    # the one measurement seeded
    assert r[sheet.col("Normal level")] == f"{st.baseline_mean:.4g} Ω"   # in its unit, four figures
    assert r[sheet.col("Recent level")] == f"{st.recent_mean:.4g} Ω"
    assert r[sheet.col("Which way")] == "higher"                     # the seeded ramp climbs
    assert r[sheet.col("Recent lots averaged")] == st.recent_count     # lots, not units: one value a lot
    assert r[sheet.col("Newest lot judged")] == st.newest_lot
    assert data.drift_note.startswith("1 model flagged now")


def test_a_trained_watch_that_flags_nothing_says_so(tmp_path):
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    data = OverviewData(_db(tmp_path, drifty=False), days=None)
    assert data.views["drift"].rows == [] and "drift watch" not in data.failed
    assert data.drift_note.startswith("No model is flagged now")


def test_a_watch_never_trained_never_reads_as_nothing_drifting(tmp_path):
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    data = OverviewData(_db(tmp_path, train=False), days=None)
    assert data.views["drift"].rows == []
    assert data.drift_note.startswith("The drift watch has not been trained yet")
    assert "Settings" in data.drift_note


def test_the_summary_workbook_carries_the_drift_watch_and_its_note(tmp_path):
    from openpyxl import load_workbook
    from laser_trim_analyzer.export.overview_summary import export_overview_summary
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    data = OverviewData(_db(tmp_path), days=None)
    wb = load_workbook(export_overview_summary(data, tmp_path / "plant.xlsx"))
    assert "Drift watch" in wb.sheetnames
    sheet = data.views["drift"]
    got = [list(r) for r in wb["Drift watch"].iter_rows(values_only=True)]
    assert got[0] == [c.title for c in sheet.cols] and [r[0] for r in got[1:]] == ["DRIFTY"]
    for want, have in zip(sheet.rows, got[1:]):                       # cell for cell, as the screen
        assert [c.show(v) for c, v in zip(sheet.cols, want)] == [c.show(v) for c, v in zip(sheet.cols, have)]
    said = [str(c) for row in wb["Summary"].iter_rows(values_only=True) for c in row if c]
    assert any(data.drift_note in s for s in said)


def test_a_drift_level_is_written_in_its_own_unit():
    from laser_trim_analyzer.gui.qt.overview_data import drift_level
    assert drift_level("untrimmed_resistance", 4855.12) == "4,855 Ω"
    assert drift_level("resistance_change_percent", 16.0755) == "16.1%"
    assert drift_level("measured_electrical_angle", 0.6112) == "0.61°"
    assert drift_level("linearity_fail_fraction", 0.175) == "17.5%"
    assert drift_level("linearity_error", 0.0110291) == "0.01103"
