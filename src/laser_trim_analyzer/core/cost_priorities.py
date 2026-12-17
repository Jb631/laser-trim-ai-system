"""The dollars lost at final test -- ONE rule for every screen that shows them.

Final-test failure is the most expensive escape: maximum labor and material are
already in the unit by the time it fails there. So the dollar signal is

    dollars = failed UNITS × unit price × cost ratio

**Each failed unit once** (James, 2026-12-17). Until then every failed final TEST
was charged, so a unit that failed twice cost twice its price -- 630 failed tests
against 320 failed units in the 90 days to 11 Dec 2026. The unit is the unit
rule's own (core/yield_stats.ft_units_by_model): a model and a unit number, every
kind of test it needs, the LAST test of each standing. So a unit that failed
three times is charged once; one that failed and then passed its re-test is not a
failed unit and is not charged; one that passed and then failed is charged once.
The count of failed units here is the one the yield screens show.

cost_ratio (config, default 0.5) is the share of unit price lost to a late
failure, and unit_price comes from config.model_prices -- set in
Settings → Backlog, where one open-order upload sets each model's price. A model
with no loaded price is counted and NAMED (never charged at $0, never dropped):
add a price and its dollars light up.

Who reads this: the new Overview (gui/qt/overview_data), the V6 Overview
(gui/v6/overview_data) and the V6 "this week's priorities" panel
(compute_cost_priorities, below).
"""
import logging
import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_COST_RATIO = 0.5        # config.ActiveModelsConfig.cost_ratio's own default


def prices_by_model(model_prices) -> Dict[str, float]:
    """{model: unit price}, each name as the unit rule spells its model and each price a number.

    The backlog writes "2475-08" where the unit rule says "2475-8", and YAML may hand a name or a
    price as text or as a number. A price that is not a finite number is no price at all. Where two
    names fall to one model, the model's own spelling wins.
    """
    from laser_trim_analyzer.core.model_names import model_of
    out: Dict[str, float] = {}
    own: Dict[str, float] = {}
    for name in sorted((model_prices or {}), key=str):
        try:
            value = float(model_prices[name])
        except (TypeError, ValueError):
            logger.warning("the price for %s is not a number; treated as no price", name)
            continue
        if not math.isfinite(value):
            continue
        model = model_of(str(name))
        out.setdefault(model, value)
        if model == str(name):
            own[model] = value
    out.update(own)
    return out


def clean_ratio(cost_ratio) -> float:
    try:
        value = float(cost_ratio)
    except (TypeError, ValueError):
        return DEFAULT_COST_RATIO
    return value if math.isfinite(value) else DEFAULT_COST_RATIO


def charge(units: Dict[str, dict], model_prices, cost_ratio) -> Dict[str, Any]:
    """What the failed units in `units` cost. No database: `units` is
    yield_stats.ft_units_by_model's {model: {"units", "failed", ...}}.

    Returns
      models              {model: {"units", "failed", "price", "dollars"}} -- every model in `units`;
                          price and dollars are None for a model with no price (never 0)
      total               the dollars over every model that has a price
      failed_units        every failed unit, priced or not (the yield screens' own count)
      priced_failed_units the failed units the total charges
      unpriced            how many models failed with no price
      no_prices           no price is loaded at all
      prices, ratio       what was used
    """
    prices, ratio = prices_by_model(model_prices), clean_ratio(cost_ratio)
    models: Dict[str, dict] = {}
    total, failed_units, priced_units, unpriced = 0.0, 0, 0, 0
    for model, u in units.items():
        failed, price = int(u.get("failed") or 0), prices.get(str(model))
        # `is not None`, not truthiness: a loaded price of $0.00 is a real price (dollars 0).
        dollars = failed * price * ratio if price is not None else None
        models[model] = {"units": int(u.get("units") or 0), "failed": failed,
                         "price": price, "dollars": dollars}
        failed_units += failed
        if price is not None:
            total += dollars
            priced_units += failed
        elif failed:
            unpriced += 1
    return {"models": models, "total": total, "failed_units": failed_units,
            "priced_failed_units": priced_units, "unpriced": unpriced,
            "no_prices": not prices, "prices": prices, "ratio": ratio}


def lost_at_final_test(db, model_prices, cost_ratio, cutoff: Optional[datetime],
                       until: Optional[datetime] = None) -> Dict[str, Any]:
    """The dollars lost at final test by the units first tested at or after `cutoff` (and before
    `until`, when given; None = the whole record): `charge` over the unit rule's own units."""
    from laser_trim_analyzer.core import yield_stats as ys
    return charge(ys.ft_units_by_model(db, cutoff, until), model_prices, cost_ratio)


def compute_cost_priorities(db, model_prices: Optional[Dict[str, float]],
                            cost_ratio: float, recent_days: int = 90,
                            limit: int = 25) -> List[dict]:
    """Rank models by money leaking at final test in the recent window.

    Returns a list of dicts sorted by dollar_impact desc (priced models first,
    then counts-only by failed units):
        {model, ft_total, ft_fails, ft_fail_rate (%), price, dollar_impact}
    ft_total is the UNITS final-tested and ft_fails the units that FAILED (the unit rule's, each
    once -- not files); dollar_impact and price are None for models without a loaded price.
    Only models with a failed unit are listed.
    """
    cutoff = datetime.now() - timedelta(days=recent_days)
    lost = lost_at_final_test(db, model_prices, cost_ratio, cutoff)
    out: List[dict] = []
    for model, m in lost["models"].items():
        if m["failed"] <= 0:
            continue
        out.append({
            "model": model,
            "ft_total": m["units"],
            "ft_fails": m["failed"],
            "ft_fail_rate": (100.0 * m["failed"] / m["units"]) if m["units"] else 0.0,
            "price": m["price"],
            "dollar_impact": m["dollars"],
        })
    # Priced models ranked by dollars; counts-only models after, by failed units.
    out.sort(key=lambda d: (d["dollar_impact"] is None,
                            -(d["dollar_impact"] or 0.0),
                            -d["ft_fails"], str(d["model"])))
    return out[:limit]
