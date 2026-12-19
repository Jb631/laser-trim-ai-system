"""The plant summary workbook (2026-12-17): the Overview's own figures, in Excel.

V5's Dashboard had an "Export Summary" workbook, built on per-FILE pass rates. It went with the V5
screens (K7). This is its replacement on the unit rule: the four figures at the top of the Overview,
for the period on screen, and its lists -- model by model, station by station, month by month, the drift watch
-- cell for cell as the screen shows them. Nothing is worked out again here, so the workbook cannot
disagree with the screen. A part the Overview could not work out is named, never written as empty.

Everything here is invented: made-up models and shop numbers (the seed of test_overview_line).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_overview_line import NOW, _seed

openpyxl = pytest.importorskip("openpyxl")


@pytest.fixture
def db(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    d = DatabaseManager(tmp_path / "summary.db")
    _seed(d)
    yield d
    d.close()


def _rows(ws):
    return [list(r) for r in ws.iter_rows(values_only=True)]


def test_the_workbook_is_the_overviews_four_figures_and_its_three_lists(db, tmp_path):
    from laser_trim_analyzer.export.overview_summary import export_overview_summary
    from laser_trim_analyzer.gui.qt.overview_data import VIEWS, OverviewData

    data = OverviewData(db, days=None, now=NOW)
    out = export_overview_summary(data, tmp_path / "plant.xlsx")
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["Summary", "Model by model", "Stations along the line", "Station by station",
                             "Month by month", "Drift watch"]

    lists = [(k, t) for k, t in VIEWS if k != "line"] + [("stations", "Stations along the line")]
    for key, title in lists:                      # every list, cell for cell as the screen shows it
        sheet, ws = (data.stations if key == "stations" else data.views[key]), wb[title]
        got = _rows(ws)
        assert got[0] == [c.title for c in sheet.cols]
        assert len(got) - 1 == len(sheet.rows) > (-1 if key == "drift" else 0)   # no trained watch here:
        # the drift list is rightly empty (filled cell for cell in tests/test_overview_drift_watch.py)
        for want, have in zip(sheet.rows, got[1:]):
            assert [c.show(v) for c, v in zip(sheet.cols, want)] == [c.show(v) for c, v in zip(sheet.cols, have)]

    text = "\n".join(" ".join("" if v is None else str(v) for v in r) for r in _rows(wb["Summary"]))
    assert data.span in text                      # the period, as the screen names it
    assert data.drift_note in text                # and which empty the empty drift list is
    for key in ("trim", "ft", "sm", "money"):     # each figure with the words under it on the screen
        tile = data.tiles[key]
        assert f"{tile['big']}{tile['unit']}" in text and tile["small"] in text


def test_station_by_station_writes_each_cell_as_three_numbers(db, tmp_path):
    """On screen a cell reads "530 of 600 · 88%"; in Excel it is what was lost, what was checked and
    the rate, as numbers, so the sheet can be added up and sorted."""
    from laser_trim_analyzer.export.overview_summary import export_overview_summary
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    from test_overview_line import _seed_logs

    _seed_logs(db, tmp_path)
    data = OverviewData(db, days=None, now=NOW)
    got = _rows(openpyxl.load_workbook(export_overview_summary(data, tmp_path / "plant.xlsx"))["Station by station"])
    assert got[0][:7] == ["Model", "Element plate lost", "Element plate checked", "Element plate lost %",
                          "Element machined lost", "Element machined checked", "Element machined lost %"]
    assert got[0][-5:] == ["Returns lost", "Returns checked", "Returns lost %", "Where it ranks (by count lost)", "Note"]
    rows = {r[0]: r for r in got[1:]}
    assert rows["6607"][1:4] == [530, 600, pytest.approx(100 * 530 / 600)]
    assert rows["7953"][4:7] == [None, None, None]                      # nothing at element machined: blank, not 0
    assert [r[0] for r in got[1:]] == [r[0] for r in data.views["line"].rows]


def test_numbers_stay_numbers_so_excel_can_add_them(db, tmp_path):
    from laser_trim_analyzer.export.overview_summary import export_overview_summary
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData

    data = OverviewData(db, days=None, now=NOW)
    wb = openpyxl.load_workbook(export_overview_summary(data, tmp_path / "plant.xlsx"))
    sheet = data.views["months"]
    numeric = [i for i, c in enumerate(sheet.cols) if c.numeric]
    assert numeric
    cells = [r[i] for r in _rows(wb["Month by month"])[1:] for i in numeric if r[i] is not None]
    assert cells and all(isinstance(v, (int, float)) for v in cells)


def test_a_part_that_could_not_be_worked_out_is_named_never_an_empty_sheet(db, tmp_path, monkeypatch):
    from laser_trim_analyzer.export.overview_summary import export_overview_summary
    from laser_trim_analyzer.gui.qt import overview_data

    def broken(self):
        raise RuntimeError("the logs table could not be read")
    monkeypatch.setattr(overview_data.OverviewData, "_line", broken)
    data = overview_data.OverviewData(db, days=None, now=NOW)
    assert "station by station" in data.failed

    wb = openpyxl.load_workbook(export_overview_summary(data, tmp_path / "plant.xlsx"))
    summary = "\n".join(" ".join("" if v is None else str(v) for v in r) for r in _rows(wb["Summary"]))
    assert "Could not be worked out" in summary and "the logs table could not be read" in summary
    for title in ("Station by station", "Stations along the line"):
        line = " ".join(str(v) for r in _rows(wb[title]) for v in r if v is not None)
        assert "could not be worked out" in line and "the logs table could not be read" in line


def test_text_that_looks_like_a_formula_stays_text(tmp_path):
    """A model name, a log's words or an error come from files: one that starts with "=" must not
    become a live formula in Excel (openpyxl stores such text as a formula unless told otherwise).
    Invented stand-in for an OverviewData: only what the writer reads."""
    import zipfile
    from types import SimpleNamespace
    from laser_trim_analyzer.export.overview_summary import export_overview_summary
    from laser_trim_analyzer.gui.qt.model_data import Col, Sheet

    evil = '=HYPERLINK("http://invented.test","x")'
    views = {"models": Sheet("models", "Model by model", [Col("Model"), Col("Units trimmed", "int")],
                             [[evil, 3], ["+cmd", 4], ["-2+3", 5], ["@SUM(A1)", 6]]),
             "line": Sheet("line", "Station by station", [Col("Station")], [["Laser trim"]]),
             "months": Sheet("months", "Month by month", [Col("Month")], [["2026-05"]]),
             "drift": Sheet("drift", "Drift watch", [Col("Model")], [["=1+1"]])}
    tile = {"big": "1.0", "unit": "%", "word": "final yield", "small": evil}
    stations = Sheet("stations", "Stations along the line", [Col("Station"), Col("Counted from")], [["Returns", evil]])
    data = SimpleNamespace(views=views, stations=stations, span=evil, failed={"smoothness": evil}, drift_note=evil,
                           tiles={k: dict(tile) for k in ("trim", "ft", "sm", "money")})
    out = export_overview_summary(data, tmp_path / "plant.xlsx")

    with zipfile.ZipFile(out) as z:
        sheets = [n for n in z.namelist() if n.startswith("xl/worksheets/")]
        assert sheets and not [n for n in sheets if b"<f>" in z.read(n) or b"<f " in z.read(n)]
    wb = openpyxl.load_workbook(out)
    assert [r[0] for r in wb["Model by model"].iter_rows(min_row=2, values_only=True)] == [
        evil, "+cmd", "-2+3", "@SUM(A1)"]
    text = [v for r in wb["Summary"].iter_rows(values_only=True) for v in r if v is not None]
    assert evil in text
