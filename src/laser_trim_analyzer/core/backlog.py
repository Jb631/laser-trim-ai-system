"""Read an open-order backlog export into what the app needs -- and nothing else.

One file answers two questions Settings used to ask separately: which models are
ACTIVE (they have open orders) and what each one SELLS for. Rules, from James
(2026-09-20):

  * price   = the unit price on the model's LATEST order ("that's the current price")
  * add-ons = items like "1844205 FAI", "6655-10 LAT", "... TEST UNITS" are separate
              line items, not the model: only an Item ID that EXACTLY matches a model
              the app knows counts. Nothing is folded into a base model.
  * upload  = replaces the previous backlog's list entirely.

The export carries customer names and PO numbers. They are never read into the
result: only model, open quantity, price and the earliest need date leave here.
"""
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, Iterable, List, Optional

import pandas as pd

ITEM_COLS = ("item id", "item_id", "itemid", "item", "model", "part", "part number")
BALANCE_COLS = ("balance", "open qty", "open quantity", "qty open", "backlog qty")
PRICE_COLS = ("unit price", "unit_price", "unitprice", "price")
ORDER_DATE_COLS = ("order date", "order_date", "so date", "date ordered")
NEED_DATE_COLS = ("need date", "need_date", "due date", "required date")


class BacklogFormatError(ValueError):
    """The file is not a backlog this reader understands; the message says what is missing."""


@dataclass
class Backlog:
    models: List[str] = field(default_factory=list)            # known models with an open balance
    prices: Dict[str, float] = field(default_factory=dict)     # model -> unit price on its latest order
    open_qty: Dict[str, int] = field(default_factory=dict)     # model -> open units
    earliest_need: Dict[str, str] = field(default_factory=dict)  # model -> ISO date
    unmatched: List[str] = field(default_factory=list)         # open items that are not known models
    open_lines: int = 0
    open_units: int = 0
    matched_units: int = 0


def _find(df: pd.DataFrame, names: Iterable[str]) -> Optional[str]:
    lookup = {str(c).strip().lower(): c for c in df.columns}
    return next((lookup[n] for n in names if n in lookup), None)


def _item_id(value) -> str:
    """'8506', 8506 and 8506.0 are the same item; keep everything else verbatim (trimmed)."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def parse_backlog(df: pd.DataFrame, known_models: Iterable[str]) -> Backlog:
    item_c, bal_c, price_c = _find(df, ITEM_COLS), _find(df, BALANCE_COLS), _find(df, PRICE_COLS)
    missing = [label for label, col in (("an Item ID column", item_c), ("a Balance (open quantity) column", bal_c),
                                        ("a Unit Price column", price_c)) if col is None]
    if missing:
        raise BacklogFormatError("This does not look like a backlog export. It is missing " + " and ".join(missing)
                                 + f". Columns found: {', '.join(str(c) for c in df.columns)}")
    order_c, need_c = _find(df, ORDER_DATE_COLS), _find(df, NEED_DATE_COLS)
    known = {str(m).strip() for m in known_models}

    work = pd.DataFrame({
        "item": df[item_c].map(_item_id),
        "balance": pd.to_numeric(df[bal_c], errors="coerce"),
        "price": pd.to_numeric(df[price_c], errors="coerce"),
        "ordered": pd.to_datetime(df[order_c], errors="coerce") if order_c else pd.NaT,
        "need": pd.to_datetime(df[need_c], errors="coerce") if need_c else pd.NaT,
        "row": range(len(df)),
    })
    work = work[(work["item"] != "") & (work["balance"] > 0)]      # only lines with something still open
    out = Backlog(open_lines=len(work), open_units=int(work["balance"].sum()) if len(work) else 0)
    out.unmatched = sorted(set(work["item"]) - known)
    work = work[work["item"].isin(known)]
    out.matched_units = int(work["balance"].sum()) if len(work) else 0
    for model, lines in work.groupby("item"):
        out.models.append(model)
        out.open_qty[model] = int(lines["balance"].sum())
        priced = lines[lines["price"] > 0]
        if len(priced):
            # Latest ORDER wins; undated lines sort first; the file's own row order breaks ties.
            latest = priced.sort_values(["ordered", "row"], na_position="first").iloc[-1]
            out.prices[model] = float(latest["price"])
        needs = lines["need"].dropna()
        if len(needs):
            out.earliest_need[model] = needs.min().date().isoformat()
    out.models.sort()
    return out


# ---- applying an upload to the settings ---------------------------------------------------------
# One body for every Settings screen (moved here from the classic screens' backlog section,
# 2026-12-17). `host` is anything with `.config` (the app's Config) and `.db` (its database).
_UPLOADED = " · uploaded "


def source_on_screen(source: str) -> str:
    """The saved label with its upload day in the app's words -- "Backlog 09-18-26.xls · uploaded
    20 Sep 2026" -- where it is saved as "uploaded 2026-09-20". A label whose day does not read is
    shown as it was saved."""
    name, said, day = (source or "").rpartition(_UPLOADED)
    try:
        d = date.fromisoformat(day.strip()[:10]) if said else None
    except ValueError:
        d = None
    return f"{name}{said}{d.day} {d:%b %Y}" if d else source


def rebuild_active_list(cfg) -> None:
    """mps_models is what every screen reads: the last backlog's models plus the manual pins."""
    cfg.mps_models = sorted(set(cfg.backlog_models or []) | set(cfg.pinned_models or []))


def full_summary(source_line: str, backlog: Backlog) -> str:
    """The line shown right after an upload, while the parsed backlog (and so the count of items
    not recognised) is still at hand."""
    return (f"{source_on_screen(source_line)} — {len(backlog.models)} active models · "
            f"{backlog.matched_units:,} open units · {len(backlog.prices)} priced · "
            f"{len(backlog.unmatched)} backlog items not recognised (add-ons such as "
            f"FAI/LAT/TEST UNITS, and products the app does not track)")


def apply_parsed_backlog(host, backlog: Backlog, source_name: str) -> str:
    """Apply an already-parsed backlog: REPLACES backlog_models / backlog_open_qty (this week's
    list), MERGES model_prices (a model with no open orders this week keeps its last price), sets
    backlog_source, rebuilds the active list, saves, and returns the summary line."""
    cfg = host.config.active_models
    cfg.backlog_models = list(backlog.models)
    cfg.backlog_open_qty = dict(backlog.open_qty)
    merged_prices = dict(cfg.model_prices or {})
    merged_prices.update(backlog.prices)
    cfg.model_prices = merged_prices
    # Saved with the ISO day (config.yaml is data); the screen says it the app's way.
    cfg.backlog_source = f"{source_name}{_UPLOADED}{date.today().isoformat()}"
    rebuild_active_list(cfg)
    host.config.save()
    return full_summary(cfg.backlog_source, backlog)


def apply_backlog(host, df, source_name: str) -> str:
    """Parse `df` (already read from the file) as a backlog export and apply it (above).

    Raises BacklogFormatError on a file that is not a backlog export: parse_backlog runs BEFORE
    anything on the config is touched, so a raise leaves the settings unchanged and unsaved."""
    backlog = parse_backlog(df, host.db.get_known_models())
    return apply_parsed_backlog(host, backlog, source_name)


def summary_from_config(cfg) -> str:
    """The summary rebuilt from the saved settings alone (after a restart, before any upload this
    session). The items not recognised are not saved, so this version leaves that clause out."""
    if not cfg.backlog_source and not cfg.backlog_models:
        return "No backlog uploaded yet — upload one below to set active models and pricing."
    n_models = len(cfg.backlog_models or [])
    n_units = sum((cfg.backlog_open_qty or {}).values())
    prices = cfg.model_prices or {}
    n_priced = sum(1 for m in (cfg.backlog_models or []) if m in prices)
    source = source_on_screen(cfg.backlog_source) or "(backlog)"
    return f"{source} — {n_models} active models · {n_units:,} open units · {n_priced} priced"


def migrate_hand_pinned_list(cfg) -> None:
    """One-time upgrade: before the backlog upload existed, mps_models WAS the hand-pinned list.
    If neither pinned_models nor backlog_models has ever been set, move it to pinned_models so it
    survives the first upload. Not saved here; it is saved with whatever the user does next."""
    if cfg.mps_models and not cfg.pinned_models and not cfg.backlog_models:
        cfg.pinned_models = list(cfg.mps_models)
