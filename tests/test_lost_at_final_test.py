"""Dollars lost at final test charge each failed UNIT once (James, 2026-12-17: "Each failed unit once").

Until then every failed final TEST was charged, so a unit that failed twice cost twice its price.
The unit is the unit rule's own (core/yield_stats): a model and a unit number, every kind of test it
needs, the LAST test of each standing. So:

  * a unit that failed three times is charged once;
  * a unit that failed and then passed its re-test is not a failed unit, and is not charged;
  * a unit that passed and then failed a re-test is a failed unit, and is charged once.

One rule (core/cost_priorities.lost_at_final_test) for the new Overview, the V6 Overview and the
V6 priorities panel. A scratch database only; every model, price and unit here is invented.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_ft_unit_yield import _ft
from test_model_parts import _trim

DAY = datetime(2026, 5, 5, 9, 0)
NOW = datetime(2026, 6, 1)


@pytest.fixture
def db(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    return DatabaseManager(tmp_path / "lost.db")


def _seed(db, model="6607", day=DAY):
    """Four units of `model`, five failed TESTS, two failed UNITS:
    unit 1 fails three times; unit 2 fails, then passes; unit 3 passes, then fails; unit 4 passes."""
    for n in range(1, 5):
        _trim(db, model, n, "PASS", day=day)
    _trim(db, model, 5, "PASS", day=day + timedelta(days=5))         # the newest trim file: after every test below
    for k in range(3):
        _ft(db, model, "1", "FAIL", when=day + timedelta(days=k, hours=1))
    _ft(db, model, "2", "FAIL", when=day + timedelta(hours=1))
    _ft(db, model, "2", "PASS", when=day + timedelta(days=1, hours=1))
    _ft(db, model, "3", "PASS", when=day + timedelta(hours=1))
    _ft(db, model, "3", "FAIL", when=day + timedelta(days=1, hours=1))
    _ft(db, model, "4", "PASS", when=day + timedelta(hours=1))


# ---- the rule --------------------------------------------------------------------------------------

def test_a_unit_is_charged_once_however_many_times_it_failed(db):
    from laser_trim_analyzer.core.cost_priorities import lost_at_final_test
    _seed(db)
    lost = lost_at_final_test(db, {"6607": 10.0}, 0.5, None)
    m = lost["models"]["6607"]
    assert (m["units"], m["failed"], m["price"]) == (4, 2, 10.0)     # units 1 and 3; unit 2 passed in the end
    assert m["dollars"] == pytest.approx(2 * 10.0 * 0.5)             # not 5 failed tests x 10 x 0.5 = 25
    assert lost["total"] == pytest.approx(10.0)
    assert (lost["failed_units"], lost["priced_failed_units"], lost["unpriced"], lost["no_prices"]) == (2, 2, 0, False)


def test_only_the_units_of_the_period_are_charged(db):
    from laser_trim_analyzer.core.cost_priorities import lost_at_final_test
    _seed(db)
    _seed(db, "7001", day=DAY - timedelta(days=200))                 # an older model's units
    prices = {"6607": 10.0, "7001": 4.0}
    whole = lost_at_final_test(db, prices, 0.5, None)
    assert whole["total"] == pytest.approx(2 * 10.0 * 0.5 + 2 * 4.0 * 0.5) and whole["failed_units"] == 4
    recent = lost_at_final_test(db, prices, 0.5, DAY - timedelta(days=30))
    assert recent["total"] == pytest.approx(10.0) and "7001" not in recent["models"]
    older = lost_at_final_test(db, prices, 0.5, None, until=DAY - timedelta(days=30))
    assert older["total"] == pytest.approx(4.0) and "6607" not in older["models"]


def test_a_model_with_no_price_is_named_not_charged_and_a_price_of_zero_is_a_price(db):
    from laser_trim_analyzer.core.cost_priorities import lost_at_final_test
    for model in ("6607", "7001", "7002", "7003"):
        _seed(db, model)
    _ft(db, "7004", "1", "PASS", when=DAY)                           # never failed: not "unpriced"
    lost = lost_at_final_test(db, {"6607": "10", 7002: 0.0, "7003": "not a price"}, None, None)
    assert lost["models"]["6607"]["dollars"] == pytest.approx(2 * 10.0 * 0.5)      # the ratio defaults to a half
    assert lost["models"]["7001"]["price"] is None and lost["models"]["7001"]["dollars"] is None
    assert lost["models"]["7002"]["dollars"] == 0.0                  # a loaded price of 0 is a price
    assert lost["models"]["7003"]["dollars"] is None                 # a price that is not a number is none
    assert lost["total"] == pytest.approx(10.0)
    assert (lost["failed_units"], lost["priced_failed_units"], lost["unpriced"]) == (8, 4, 2)
    bare = lost_at_final_test(db, {}, 0.5, None)
    assert (bare["total"], bare["unpriced"], bare["no_prices"]) == (0.0, 4, True)


def test_a_price_is_found_under_the_spelling_the_backlog_uses(db):
    """The backlog writes "7010-08"; the unit rule calls the model "7010-8" (core/model_names)."""
    from laser_trim_analyzer.core.cost_priorities import lost_at_final_test, prices_by_model
    _seed(db, "7010-8")
    assert prices_by_model({"7010-08": 6.0, "6607": "3"}) == {"7010-8": 6.0, "6607": 3.0}
    assert prices_by_model({"7010-08": 6.0, "7010-8": 7.0})["7010-8"] == 7.0     # its own spelling wins
    lost = lost_at_final_test(db, {"7010-08": 6.0}, 1.0, None)
    assert lost["models"]["7010-8"]["dollars"] == pytest.approx(2 * 6.0) and lost["unpriced"] == 0


def test_the_priorities_rank_models_by_failed_units_not_failed_tests(db, monkeypatch):
    from laser_trim_analyzer.core import cost_priorities as cp
    _seed(db, "6607", day=datetime.now() - timedelta(days=10))       # 2 failed units, 5 failed tests
    for n in range(1, 4):                                             # 7001: 3 failed units, 3 failed tests
        _ft(db, "7001", str(n), "FAIL", when=datetime.now() - timedelta(days=9))
    for n in ("1", "2"):                                               # no price: counts only
        _ft(db, "7002", n, "FAIL", when=datetime.now() - timedelta(days=8))
    _ft(db, "7003", "1", "PASS", when=datetime.now() - timedelta(days=8))        # never failed: not listed
    _ft(db, "7004", "1", "FAIL", when=datetime.now() - timedelta(days=8))        # a price of $0 is a price
    rows = cp.compute_cost_priorities(db, {"6607": 10.0, "7001": 10.0, "7004": 0.0}, 0.5, recent_days=90)
    # by dollars; a priced model at $0 still before the unpriced one, though that one failed more units
    assert [r["model"] for r in rows] == ["7001", "6607", "7004", "7002"]
    by = {r["model"]: r for r in rows}
    assert (by["6607"]["ft_total"], by["6607"]["ft_fails"]) == (4, 2)            # units, and failed units
    assert by["6607"]["ft_fail_rate"] == pytest.approx(50.0)
    assert by["6607"]["dollar_impact"] == pytest.approx(10.0) and by["7001"]["dollar_impact"] == pytest.approx(15.0)
    assert by["7002"]["dollar_impact"] is None and by["7002"]["ft_fails"] == 2


# ---- the new Overview ------------------------------------------------------------------------------

def test_the_new_overview_charges_failed_units_and_a_rows_dollars_are_its_own_failed_units(db):
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData
    _seed(db)
    _seed(db, "7001")
    _seed(db, "7002", day=DAY - timedelta(days=200))                 # outside 90 days, inside "All"
    prices, ratio = {"6607": 10.0, "7002": 4.0}, 0.5
    d = OverviewData(db, days=90, prices=prices, cost_ratio=ratio, now=NOW)
    assert d.failed == {}
    tile = d.tiles["money"]
    assert tile["big"] == "$10" and tile["word"] == "lost"           # 2 units x 10 x 0.5
    assert tile["small"] == "2 failed units × unit price × cost ratio · 2 more on 1 model with no price"
    assert "failed test" not in tile["small"] and "90 days" not in tile["small"]
    sheet = d.sheet
    money = next(i for i, c in enumerate(sheet.cols) if c.title.startswith("Lost at final test"))
    assert sheet.cols[money].title == "Lost at final test ($, each failed unit once)"
    failed = sheet.col("Units failed at final test")
    rows = {r[0]: r for r in sheet.rows}
    assert (rows["6607"][failed], rows["6607"][money]) == (2, pytest.approx(10.0))
    assert (rows["7001"][failed], rows["7001"][money]) == (2, None)  # no price: no dollars, never 0
    assert "7002" not in rows
    # the dollars follow the page's period, as the units beside them do
    everything = OverviewData(db, days=None, prices=prices, cost_ratio=ratio, now=NOW)
    assert everything.tiles["money"]["big"] == "$14"                 # ...plus 7002's two units x 4 x 0.5
    rows = {r[0]: r for r in everything.sheet.rows}
    assert rows["7002"][money] == pytest.approx(4.0)
    assert sum(r[failed] or 0 for r in everything.sheet.rows) == 6
    # with no price loaded at all the tile says where prices come from; with none failing, $0
    assert "no unit prices loaded" in OverviewData(db, days=90, prices={}, now=NOW).tiles["money"]["small"]


# ---- the V6 Overview -------------------------------------------------------------------------------

def test_the_v6_overview_charges_failed_units(db):
    from laser_trim_analyzer.gui.v6 import overview_data as od
    _seed(db)
    _ft(db, "7009", "1", "FAIL", when=DAY)                            # final tests only: no row on the page
    _ft(db, "7009", "1", "FAIL", when=DAY + timedelta(days=1))
    ov = od.load_overview(db, prices={"6607": 10.0, "7009": 2.0}, cost_ratio=0.5, now=NOW)
    assert ov.failed == {}
    (row,) = [x for x in list(ov.cards) + list(ov.others) if x.model == "6607"]
    assert (row.ft_fails, row.money) == (2, pytest.approx(10.0))     # 2 failed units, not 5 failed tests
    assert ov.money_total == pytest.approx(2 * 10.0 * 0.5 + 1 * 2.0 * 0.5)       # every model, on the page or not
    assert od.money_text(ov, row) == "$10 · 2 units failed final test"
    assert od.money_text(ov, od.Card(model="A", reason="", money=None, ft_fails=1)) == "no price · 1 unit failed final test"


def test_a_v6_row_that_is_one_cup_of_a_model_says_where_its_final_test_is_counted(db):
    """A cup or track is trimmed on its own (its own row), but final test is counted on the assembled
    unit, under the model. The cup's row neither takes the model's failed units (two cups would each
    carry them) nor says "no price" for a model that has one: it says where they are counted."""
    from laser_trim_analyzer.gui.v6 import overview_data as od
    for shop in (1, 2):
        _trim(db, "7953-A", shop, "PASS", day=DAY)
        _trim(db, "7953-B", shop, "PASS", day=DAY)
    _ft(db, "7953", "1", "FAIL", when=DAY - timedelta(days=1))
    ov = od.load_overview(db, prices={"7953": 10.0}, cost_ratio=0.5, now=NOW)
    assert ov.failed == {}
    cups = sorted((x for x in list(ov.cards) + list(ov.others) if x.model.startswith("7953")), key=lambda x: x.model)
    assert [x.model for x in cups] == ["7953-A", "7953-B"]
    assert [(x.ft_fails, x.money) for x in cups] == [(0, None), (0, None)]
    assert ov.money_total == pytest.approx(5.0)                       # charged once, under the model
    assert [od.money_text(ov, x) for x in cups] == ["counted under 7953"] * 2
