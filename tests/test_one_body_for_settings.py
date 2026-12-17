"""Settings' tools have ONE body, outside any screen (2026-12-17).

The new screens took over the tools that lived on the classic screens' Settings (James: "i dont
want 2 or 3 apps living inside each other"). Their logic -- applying a backlog upload, what a model
spec stores, what a clean-up deletes, what each watched figure means -- moved out of the
CustomTkinter section modules into core, so both screens call the same functions and neither has to
import the other's toolkit to do it.
"""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def test_the_shared_tools_load_without_any_screen_toolkit():
    code = ("import sys\n"
            "import laser_trim_analyzer.core.backlog, laser_trim_analyzer.core.maintenance\n"
            "import laser_trim_analyzer.ml.drift_types\n"
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('tkinter', 'customtkinter', 'PySide6'))\n"
            "print(','.join(bad))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       env={"PYTHONPATH": str(REPO / "src"), "PATH": ""})
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() == ""


def test_the_classic_screens_call_the_same_functions():
    import laser_trim_analyzer.core.backlog as core_backlog
    import laser_trim_analyzer.core.maintenance as core_maint
    import laser_trim_analyzer.gui.v6.sections.backlog as v6_backlog
    import laser_trim_analyzer.gui.v6.sections.database_cleanup as v6_cleanup
    import laser_trim_analyzer.gui.v6.sections.per_model_specs as v6_specs
    import laser_trim_analyzer.gui.v6.sections.alert_thresholds as v6_alerts
    from laser_trim_analyzer.ml import drift_types
    assert v6_backlog.apply_backlog is core_backlog.apply_backlog
    assert v6_backlog._apply_parsed_backlog is core_backlog.apply_parsed_backlog
    assert v6_backlog._summary_from_config is core_backlog.summary_from_config
    assert v6_backlog.rebuild_active_list is core_backlog.rebuild_active_list
    assert v6_specs.build_spec_save_data is core_maint.build_spec_save_data
    assert v6_cleanup.build_cleanup_options is core_maint.build_cleanup_options
    assert v6_alerts.METRIC_GLOSS is drift_types.METRIC_GLOSS


def test_an_upload_label_says_its_day_the_apps_way():
    from laser_trim_analyzer.core.backlog import source_on_screen
    assert source_on_screen("Backlog 01-02-26.xls · uploaded 2026-01-04") == "Backlog 01-02-26.xls · uploaded 4 Jan 2026"
    assert source_on_screen("Backlog.xls · uploaded someday") == "Backlog.xls · uploaded someday"
    assert source_on_screen("") == ""


def test_a_backlog_upload_through_the_shared_body_sets_prices_and_the_active_list(tmp_path, monkeypatch):
    from laser_trim_analyzer.core.backlog import apply_backlog
    saved = []
    am = SimpleNamespace(backlog_models=[], backlog_open_qty={}, model_prices={"9001": 5.0}, backlog_source="",
                         pinned_models=["9003"], mps_models=[])
    host = SimpleNamespace(config=SimpleNamespace(active_models=am, save=lambda: saved.append(1)),
                           db=SimpleNamespace(get_known_models=lambda: ["9001", "9002", "9003"]))
    df = pd.DataFrame({"Item ID": ["9002", "9002", "WIDGET"], "Balance": [3, 2, 1],
                       "Unit Price": [10.0, 12.0, 1.0], "Order Date": ["2026-01-01", "2026-02-01", "2026-01-01"]})
    line = apply_backlog(host, df, "Backlog 01-02-26.xls")
    assert am.backlog_models == ["9002"]
    assert am.model_prices == {"9001": 5.0, "9002": 12.0}         # merged: 9001 keeps its old price
    assert am.mps_models == ["9002", "9003"]                      # the backlog's models plus the pins
    assert saved == [1]
    assert "1 active models" in line and "1 backlog items not recognised" in line
