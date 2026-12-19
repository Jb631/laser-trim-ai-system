"""The Overview's two new lists (K7, 2026-12-17), as data -- no Qt:

* Station by station: the line in James's order (element plate, element machined, laser trim,
  sub-assembly, final test, final inspection, returns), each with what was checked and lost in the
  period. Laser trim and final test are the app's own unit rule; the rest are the quality logs.
* Month by month: units trimmed and yield on each laser (laser 1 = LTS = System B, laser 2 = DLTS
  = System A, laser 3 = LTS3 = System C), all lasers together, and final test -- one unit rule.

Everything here is invented: made-up models, shop numbers and log rows.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_ft_unit_yield import _ft
from test_model_parts import _trim
from test_quality_logs import inspection_file, returns_file

D = datetime
NOW = D(2026, 6, 1)


@pytest.fixture
def db(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    d = DatabaseManager(tmp_path / "line.db")
    yield d
    d.close()


def _seed(db):
    # April: laser 2 (System A) cuts four units of 6607; unit 2 fails, then passes its re-trim.
    for n, st in ((1, "PASS"), (2, "FAIL"), (3, "PASS"), (4, "FAIL")):
        _trim(db, "6607", n, st, day=D(2026, 4, 10), system="A")
    _trim(db, "6607", 2, "PASS", at="10-00 AM", day=D(2026, 4, 10), system="A")
    # May: laser 1 (System B) cuts two units of 7953 (cup A); one fails.
    _trim(db, "7953-A", 1, "PASS", day=D(2026, 5, 12), system="B")
    _trim(db, "7953-A", 2, "FAIL", day=D(2026, 5, 12), system="B")
    # ...and a 6607 unit started on laser 1 and re-cut on laser 2 is laser 1's: where it STARTED.
    _trim(db, "6607", 9, "FAIL", day=D(2026, 5, 13), system="B")
    _trim(db, "6607", 9, "PASS", at="11-00 AM", day=D(2026, 5, 13), system="A")
    # Final test in May: three units of 6607, one fails and stays failed.
    for n, st in ((1, "PASS"), (3, "PASS"), (4, "FAIL")):
        _ft(db, "6607", str(n), st, when=D(2026, 5, 20, 9))


def test_trim_yield_month_by_month_on_each_laser_counts_a_unit_where_it_started(db):
    from laser_trim_analyzer.core import yield_stats as ys
    _seed(db)
    m = ys.unit_yield_by_month(db, None)
    assert sorted(m) == ["2026-04", "2026-05"]
    apr, may = m["2026-04"], m["2026-05"]
    assert apr["all"] == {"units": 4, "first_ok": 2, "final_ok": 3}
    assert apr["A"] == apr["all"] and "B" not in apr
    assert may["B"] == {"units": 3, "first_ok": 1, "final_ok": 2}      # 7953 x2, and 6607 unit 9
    assert "A" not in may
    assert ys.unit_yield_by_month(db, D(2026, 5, 1)).keys() == {"2026-05"}


def test_final_test_yield_month_by_month_is_the_unit_rule(db):
    from laser_trim_analyzer.core import yield_stats as ys
    _seed(db)
    assert ys.ft_unit_yield_by_month(db, None) == {"2026-05": {"units": 3, "first_ok": 2, "final_ok": 2}}


def test_the_month_by_month_list_names_every_figure(db):
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    _seed(db)
    d = OverviewData(db, days=None, now=NOW)
    sheet = d.views["months"]
    heads = [c.title for c in sheet.cols]
    assert heads[:4] == ["Month", "Units trimmed, all lasers", "Trim first-pass yield %, all lasers",
                         "Trim final yield %, all lasers"]
    assert "Laser 1 (LTS) units" in heads and "Laser 2 (DLTS) final yield %" in heads
    assert "Laser 3 (LTS3) units" not in heads                    # no laser 3 work on file
    assert heads[-2:] == ["Units final-tested", "Final test final yield %"]
    may = sheet.rows[0]                                            # newest month first
    assert may[0] == "May 2026 (to 13 May)" and may[1] == 3       # a part-month says so
    assert sheet.rows[-1][0] == "Apr 2026"                        # the whole record: April is whole
    d90 = OverviewData(db, days=30, now=NOW)                      # at least a year back: 13 May 2025 on
    assert d90.views["months"].rows[-1][0] == "Apr 2026"
    assert may[heads.index("Laser 1 (LTS) final yield %")] == pytest.approx(200 / 3)
    assert may[heads.index("Laser 2 (DLTS) units")] is None        # nothing, not zero
    assert may[heads.index("Units final-tested")] == 3


def _seed_logs(db, tmp_path):
    from laser_trim_analyzer.core import quality_logs as QL
    D_ = D(2026, 5, 2)
    QL.read_into(db, "inspection", inspection_file(tmp_path, rows=[
        [1, D_, "Element Plate", "6607", "6607", None, 100, 30, "None", None, None, None],
        [2, D_, "Element Plate", "7953-B", "7953-B", None, 50, 5, "None", None, None, None],
        [3, D_, "Element Machined", "6607", "6607", None, 40, 4, "None", None, None, None],
        [4, D_, "Sub-Assembly", None, None, None, 10, 1, "None", None, None, None],
        [5, D_, "Final Inspection", "6607", "6607", None, 8, 2, "None", None, None, None],
        [6, D_, "Receiving", "W-1", "W-1", None, 9, 9, "None", None, None, None],
        [7, D(2025, 1, 2), "Element Plate", "6607", "6607", None, 500, 500, "None", None, None, None]]))
    QL.read_into(db, "returns", returns_file(tmp_path))          # dated April 2026; one counts (9001)


def test_the_stations_along_the_line_are_the_logs_and_the_app_in_james_order(db, tmp_path):
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    _seed(db)
    _seed_logs(db, tmp_path)
    d = OverviewData(db, days=None, now=NOW)
    line = d.stations
    heads = [c.title for c in line.cols]
    assert heads == ["Station", "Units checked", "Units lost", "Lost %", "Models losing the most", "Counted from"]
    rows = {r[0]: r for r in line.rows}
    assert [r[0] for r in line.rows] == ["Element plate", "Element machined", "Laser trim", "Sub-assembly",
                                         "Final test", "Final inspection", "Returns", "Other inspections"]
    assert rows["Element plate"][1:4] == [650, 535, pytest.approx(100 * 535 / 650)]   # all time: 2025 too
    assert rows["Element plate"][4] == "6607 (530), 7953 (5)"
    assert rows["Laser trim"][1:3] == [7, 2]                       # 7 units, 2 still failed after re-trims
    assert rows["Final test"][1:3] == [3, 1]
    assert rows["Sub-assembly"][4] == "" and "1 lost on rows that name no model" in rows["Sub-assembly"][5]
    assert rows["Returns"][1] is None and rows["Returns"][2] == 4
    assert "never received" in rows["Returns"][5]                  # what is not counted is said
    assert "inspection reports" in rows["Element plate"][5] and "unit rule" in rows["Laser trim"][5]
    d90 = OverviewData(db, days=90, now=NOW)
    assert {r[0]: r for r in d90.stations.rows}["Element plate"][1:3] == [150, 35]


def test_station_by_station_lists_every_model_at_every_station(db, tmp_path):
    """The screen James saw on 2026-12-16 ("Where the loss is"): every model across the line, each
    cell what it lost of what was checked there and where it ranks; models losing at the most
    stations first. A number in a log the app has no file of (9001, W-1) is not a model here."""
    from laser_trim_analyzer.gui.qt.model_data import Loss
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    _seed(db)
    _seed_logs(db, tmp_path)
    _trim(db, "5000", 1, "PASS", day=D(2026, 5, 12), system="B")      # first by name, lost nothing: last
    d = OverviewData(db, days=None, now=NOW)
    grid = d.views["line"]
    heads = [c.title for c in grid.cols]
    assert heads == ["Model", "Element plate", "Element machined", "Laser trim", "Sub-assembly", "Final test",
                     "Final inspection", "Returns", "Where it ranks (by count lost)", "Note"]
    assert [c.kind for c in grid.cols[1:8]] == ["loss"] * 7
    assert [r[0] for r in grid.rows] == ["6607", "7953", "5000"]       # 6607 is in the top five at five stations
    a, b, c = grid.rows
    assert c[3] == Loss(0, 1, None) and c[8] == "not in the top five anywhere"
    assert a[1:8] == [Loss(530, 600, 1), Loss(4, 40, 1), Loss(1, 5, 1), None, Loss(1, 3, 1), Loss(2, 8, 1), None]
    assert a[8] == "#1 plate · #1 machined · #1 laser · #1 final test · #1 final inspection"
    assert b[1:8] == [Loss(5, 50, 2), None, Loss(1, 2, 2), None, None, None, None]   # a tie at the laser: by name
    assert b[8] == "#2 plate · #2 laser"
    d90 = OverviewData(db, days=90, now=NOW)                            # the period, as everywhere on the page
    assert d90.views["line"].rows[0][1] == Loss(30, 100, 1)


def test_the_station_cards_are_the_line_in_james_order(db, tmp_path):
    """A card a station, over the list: what it lost of what it checked, in its own unit. A card counts
    every row of its log -- rows naming no model, and numbers the app has no file of, too -- so it
    can be more than its column's models add up to."""
    from laser_trim_analyzer.core import quality_logs as QL
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    _seed(db)
    _seed_logs(db, tmp_path)
    d = OverviewData(db, days=None, now=NOW)
    cards = d.line_cards
    heads = [c.title for c in d.views["line"].cols]
    assert [c["title"] for c in cards] == [t for _k, t in QL.STATIONS]
    assert all(c["col"] == heads.index(c["title"]) for c in cards)  # a card ranks its own column
    by = {c["key"]: c for c in cards}
    assert (by["plate"]["lost"], by["plate"]["checked"], by["plate"]["unit"]) == (535, 650, "elements")
    assert (by["trim"]["lost"], by["trim"]["checked"], by["trim"]["unit"]) == (2, 7, "units")
    assert by["trim"]["meaning"] == "not accepted at the last trim"
    assert (by["subassembly"]["lost"], by["subassembly"]["checked"]) == (1, 10)   # no model named: card only
    assert (by["returns"]["lost"], by["returns"]["checked"]) == (4, None)          # 9001: no file of it here
    assert "never received" in by["returns"]["source"]
    assert by["returns"]["note"].startswith("not counted: ") and "never received" in by["returns"]["note"]
    assert "unit rule" in by["final_test"]["source"]
    assert all(c["empty"] is None for c in cards if c["lost"] is not None)


def test_a_card_says_why_it_is_empty_never_a_zero(db, tmp_path):
    """A station with nothing to show says whether its log is not read in yet or the period has
    nothing -- a log read in does not vouch for another one."""
    from laser_trim_analyzer.core import quality_logs as QL
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    _seed(db)
    by = {c["key"]: c for c in OverviewData(db, days=None, now=NOW).line_cards}
    assert by["plate"]["lost"] is None and by["plate"]["empty"] == "not read in yet (Settings ▸ Files to read)"
    assert by["trim"]["lost"] == 2 and by["trim"]["empty"] is None
    QL.read_into(db, "returns", returns_file(tmp_path))
    by = {c["key"]: c for c in OverviewData(db, days=None, now=NOW).line_cards}
    assert by["returns"]["lost"] == 4
    assert by["plate"]["empty"] == "not read in yet (Settings ▸ Files to read)"      # the RMA list is not the inspections
    by = {c["key"]: c for c in OverviewData(db, days=30, now=NOW).line_cards}        # the returns are in April
    assert by["returns"]["lost"] is None and by["returns"]["empty"] == "nothing in this period"


def test_a_loss_cell_says_lost_of_checked_and_the_rate():
    from laser_trim_analyzer.gui.qt.model_data import Col, Loss
    c = Col("Element plate", "loss")
    assert c.show(Loss(854, 1344, 1)) == "854 of 1,344 · 64%"
    assert c.show(Loss(1, 1303, 9)) == "1 of 1,303 · <1%"           # a loss never reads as 0%
    assert c.show(Loss(0, 28, None)) == "0 of 28 · 0%"
    assert c.show(Loss(89, None, 1)) == "89 units"                  # a return is not checked: no rate
    assert c.show(None) == "—" and c.right


def test_model_by_model_carries_each_models_losses_along_the_line(db, tmp_path):
    from laser_trim_analyzer.core import quality_logs as QL
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    _seed(db)
    QL.read_into(db, "inspection", inspection_file(tmp_path, rows=[
        [1, D(2026, 5, 2), "Element Plate", "6607", "6607", None, 100, 30, "None", None, None, None],
        [2, D(2026, 5, 2), "Element Plate", "4444", "4444", None, 10, 1, "None", None, None, None]]))
    d = OverviewData(db, days=None, now=NOW)
    sheet = d.views["models"]
    heads = [c.title for c in sheet.cols]
    for h in ("Lost at element plate", "Lost at element machined", "Lost at sub-assembly",
              "Lost at final inspection", "Returned for a problem with the unit"):
        assert h in heads
    rows = {r[0]: r for r in sheet.rows}
    assert rows["6607"][heads.index("Lost at element plate")] == 30
    assert rows["7953"][heads.index("Lost at element plate")] is None
    assert "4444" not in rows                     # a number the app has no trim or test file of is not a model here
    assert d.sheet is sheet                       # the list the page opens on


def test_a_models_page_lists_its_inspections_mrb_and_returns(db, tmp_path):
    from laser_trim_analyzer.core import quality_logs as QL
    from laser_trim_analyzer.gui.qt.model_data import ModelData
    from test_quality_logs import mrb_file
    _seed(db)
    QL.read_into(db, "inspection", inspection_file(tmp_path, rows=[
        [11, D(2026, 5, 2), "Element Plate", "6607 REV C", "6607", None, 100, 30, "Resistance Failure", None, None, None],
        [12, D(2025, 1, 2), "Final Inspection", "6607-A", "6607-A", None, 9, 0, "None", None, None, None],
        [13, D(2026, 5, 3), "Element Plate", "7953", "7953", None, 5, 1, "None", None, None, None]]))
    QL.read_into(db, "mrb", mrb_file(tmp_path))                  # 9001-1 and 9002: not this model
    page = ModelData(db, "6607", now=NOW)
    sheet = page.sheets["logs"]
    heads = [c.title for c in sheet.cols]
    assert heads[:6] == ["Date", "Log", "Station", "Number", "Units checked", "Units lost"]
    assert [r[heads.index("Number")] for r in sheet.rows] == ["11", "12"]          # newest first; 7953's is not here
    first = sheet.rows[0]
    assert first[1:3] == ["Inspection reports", "Element plate"] and first[4:6] == [100, 30]
    assert first[heads.index("Defect, or element type")] == "Resistance Failure"
    assert first[heads.index("As the log writes the model")] == "6607 REV C"
    assert first[heads.index("Counted")] is True
    assert len(sheet.in_period(D(2026, 1, 1))) == 1                                # it follows the period
    assert "logs" not in page.failed


def test_the_month_list_starts_at_midnight_on_the_first_day_of_its_year(db):
    """The list covers 365 calendar days ending on the newest file's day, from midnight: the same
    first day as the 12-month period. It used to start a year back at the newest file's TIME of
    day, so that first morning's units were missing (review, 2026-12-17)."""
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    _trim(db, "6607", 1, "PASS", day=D(2026, 6, 1, 15, 0))      # the newest file: 3 pm
    _trim(db, "6607", 2, "PASS", day=D(2025, 6, 2, 8, 0))       # the list's first day, 8 am: in
    _trim(db, "6607", 3, "PASS", day=D(2025, 6, 1, 16, 0))      # the day before, 4 pm: out
    rows = {r[0]: r for r in OverviewData(db, days=90, now=D(2026, 6, 2)).views["months"].rows}
    assert "Jun 2025 (from 2 Jun)" in rows and rows["Jun 2025 (from 2 Jun)"][1] == 1, sorted(rows)
    assert OverviewData(db, days=365, now=D(2026, 6, 2)).cutoff == D(2025, 6, 2)


# ---- the chart over Month by month (2026-12-17): V6's company trend and its mini trends, carried over

def test_the_month_chart_draws_the_month_lists_own_cells(db):
    """One panel per station -- every laser together, each laser, final test -- each month's final
    yield and its units, oldest first, read from the list itself: the chart cannot disagree with it."""
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    _seed(db)
    d = OverviewData(db, days=None, now=NOW)
    sheet = d.views["months"]
    panels = {p["title"]: p["points"] for p in d.month_trends}
    assert list(panels) == ["Laser trim, all lasers", "Laser 1 (LTS)", "Laser 2 (DLTS)", "Final test"]
    for title, units, pct in (("Laser trim, all lasers", "Units trimmed, all lasers", "Trim final yield %, all lasers"),
                              ("Laser 1 (LTS)", "Laser 1 (LTS) units", "Laser 1 (LTS) final yield %"),
                              ("Final test", "Units final-tested", "Final test final yield %")):
        want = [(r[0], r[sheet.col(pct)], r[sheet.col(units)]) for r in reversed(sheet.rows)]
        assert panels[title] == want, title
    assert panels["Laser 2 (DLTS)"] == [("Apr 2026", 75.0, 4), ("May 2026 (to 13 May)", None, None)]


def test_a_station_with_nothing_in_any_month_gets_no_panel():
    from laser_trim_analyzer.gui.qt.model_data import Col, Sheet
    from laser_trim_analyzer.gui.qt.overview_data import month_trends
    sheet = Sheet("months", "Month by month",
                  [Col("Month"), Col("Units trimmed, all lasers", "int"), Col("Trim final yield %, all lasers", "pct"),
                   Col("Laser 9 units", "int"), Col("Laser 9 final yield %", "pct"),
                   Col("Units final-tested", "int"), Col("Final test final yield %", "pct")],
                  [["Feb 2026", 5, 80.0, None, None, None, None], ["Jan 2026", 4, 50.0, None, None, None, None]])
    assert month_trends(sheet) == [{"title": "Laser trim, all lasers",
                                    "points": [("Jan 2026", 50.0, 4), ("Feb 2026", 80.0, 5)]}]
    assert month_trends(Sheet("months", "Month by month", [], [])) == []


def test_a_bar_says_what_it_is_in_words():
    from laser_trim_analyzer.gui.qt.overview_data import trend_tip
    assert trend_tip("Laser 1 (LTS)", ("May 2026 (to 13 May)", 200 / 3, 3)) == (
        "Laser 1 (LTS), May 2026 (to 13 May): 66.7% final yield of 3 units — fewer than 10, so one unit moves it a lot")
    assert trend_tip("Final test", ("Apr 2026", 91.25, 1200)) == "Final test, Apr 2026: 91.2% final yield of 1,200 units"
    assert trend_tip("Laser 2 (DLTS)", ("May 2026", None, None)) == "Laser 2 (DLTS), May 2026: no units this month"
