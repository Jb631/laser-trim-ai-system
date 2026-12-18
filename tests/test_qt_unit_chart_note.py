"""A failing unit's chart says WHY no offset rescues it (2026-12-17).

The V6 unit chart printed core/unit_track's offset sentence under a failing sweep ("Why offset can't
fix this: clearing point #0 needs an offset >= ..., but point #2 only allows <= ...") and, on a
final test the app passes but the station failed, the reconciliation note. The new screens' unit
window drew the chart and dropped both sentences. They are its line now, for a trim and for a final
test; a unit that passes says nothing of the kind.

No window: `unit_figure` is called directly with the loaders and the drawing stubbed. The sweep is
invented: point 0 sits 0.02 above its band and point 2 0.02 below it, so a shift that clears one
pushes the other further out.
"""
import pytest

pytest.importorskip("PySide6")

FAILING = {"error_data": [0.03, 0.0, -0.03], "upper_limits": [0.01] * 3, "lower_limits": [-0.01] * 3,
           "position_data": [0.0, 1.0, 2.0], "optimal_offset": 0.0, "optimal_slope": 0.0,
           "theory_data": None, "track_id": "TRK1", "track_ids": ["TRK1"], "n_tracks": 1}
PASSING = dict(FAILING, error_data=[0.0, 0.004, -0.004])


@pytest.fixture
def drawn(monkeypatch):
    """unit_figure with the stored track handed in and the drawing replaced by a marker."""
    import laser_trim_analyzer.core.ft_overlay as overlay
    import laser_trim_analyzer.export.unit_chart as chart
    from laser_trim_analyzer.core import unit_track
    from laser_trim_analyzer.gui.qt.unit_chart import unit_figure
    monkeypatch.setattr(chart, "build_unit_export_figure", lambda *a, **k: "the chart")
    monkeypatch.setattr(overlay, "load_ft_overlay", lambda *a, **k: {"available": False, "reason": ""})

    def draw(kind, data):
        monkeypatch.setattr(unit_track, "load_unit_track", lambda *_a: dict(data))
        monkeypatch.setattr(unit_track, "load_ft_track", lambda *_a: dict(data))
        rec = ({"kind": "final_test", "final_test_id": 1} if kind == "final_test"
               else {"kind": "trim", "analysis_id": 1})
        rec.update(model="INVENTED-1", serial="7")
        fig, _data, said = unit_figure(None, rec)
        assert fig == "the chart"
        return said
    return draw


def test_a_failing_trim_says_why_no_offset_clears_it(drawn):
    said = drawn("trim", FAILING)
    assert said.startswith("No final test is linked to this trim file.")
    assert "Why offset can't fix this: clearing point #" in said, said


def test_a_failing_final_test_says_why_no_offset_clears_it(drawn):
    said = drawn("final_test", FAILING)
    assert said.startswith("The final test as the app grades it")
    assert "Why offset can't fix this: clearing point #" in said, said


def test_a_final_test_the_app_passes_but_the_station_failed_says_so(drawn):
    said = drawn("final_test", dict(PASSING, result="FAIL"))
    assert "the final-test station recorded FAIL" in said, said


def test_a_passing_unit_says_nothing_about_offsets(drawn):
    assert drawn("trim", PASSING) == "No final test is linked to this trim file."
    assert drawn("final_test", PASSING) == ("The final test as the app grades it: its own correction, "
                                            "its own limits.")


def test_every_test_process_draws_off_screen():
    """No test may put a window on James's screen (2026-12-17: a gate run took the Mac's focus).
    tests/conftest.py sets both before any test file imports Qt or matplotlib; this file does not
    set them itself, so only conftest can make this pass."""
    import os
    assert os.environ.get("QT_QPA_PLATFORM") == "offscreen"
    assert os.environ.get("MPLBACKEND") == "Agg"
