"""Settings' maintenance tools without a screen: what a model-spec save stores and what a database
clean-up deletes. Every Settings screen calls these, so a choice on one means the same on the other.

The work itself stays where it always was -- db.save_model_spec, db.preview_cleanup and
db.execute_cleanup -- and is never re-implemented here.
"""
from __future__ import annotations

from datetime import datetime
from typing import Iterable, Optional

from laser_trim_analyzer.core.analyzer import (format_exclude_points, human_to_exclude_json,
                                               parse_exclude_points)

# (key, what the box says, db.execute_cleanup's keyword)
CLEANUP_CATEGORIES = (
    ("non_mps", "Models not on the active list", "delete_non_mps"),
    ("suspect", "Files marked suspect (an impossible reading)", "delete_suspect_quality"),
    ("unknown", "Unknown laser or model", "delete_unknown"),
    ("error", "Files that failed processing", "delete_error_status"),
    ("no_tracks", "Files with no tracks", "delete_no_tracks"),
    ("misclassified_ft", "Final-test files stored as trim files", "delete_misclassified_ft"),
)


def build_spec_save_data(model, linearity_spec_text, linearity_spec_pct,
                         exclude_trim, exclude_ft) -> dict:
    """A db.save_model_spec() data dict from the form's raw strings.

    The exclude-point strings ('0-2, 48-50') are stored as JSON (human_to_exclude_json), the %
    as a float. An empty field is None."""
    def _f(v):
        if v is None:
            return None
        v = v.strip()
        if not v:
            return None
        try:
            return float(v)
        except ValueError:
            return None

    return {
        "model": (model or "").strip(),
        "linearity_spec_text": (linearity_spec_text or "").strip() or None,
        "linearity_spec_pct": _f(linearity_spec_pct),
        "exclude_points": human_to_exclude_json(exclude_trim or ""),
        "exclude_points_ft": human_to_exclude_json(exclude_ft or ""),
    }


def display_excludes(stored_json) -> str:
    """Stored exclude JSON -> how the form shows it ('0-2, 48-50')."""
    return format_exclude_points(parse_exclude_points(stored_json))


def build_cleanup_options(*, non_mps, before_date_enabled, date_str, suspect, unknown,
                          error, no_tracks, misclassified_ft, mps_models: Optional[Iterable[str]]) -> Optional[dict]:
    """db.preview_cleanup / db.execute_cleanup keywords from the form. None when nothing is ticked,
    when "not on the active list" is ticked with no active list, or when the date does not read."""
    opts = {
        "delete_non_mps": bool(non_mps),
        "mps_models": None,
        "delete_before_date": None,
        "delete_suspect_quality": bool(suspect),
        "delete_unknown": bool(unknown),
        "delete_error_status": bool(error),
        "delete_no_tracks": bool(no_tracks),
        "delete_misclassified_ft": bool(misclassified_ft),
    }
    if non_mps:
        opts["mps_models"] = list(mps_models or [])
        if not opts["mps_models"]:
            return None
    if before_date_enabled:
        try:
            opts["delete_before_date"] = datetime.strptime((date_str or "").strip(), "%Y-%m-%d")
        except ValueError:
            return None
    if not any([opts["delete_non_mps"], opts["delete_before_date"], opts["delete_suspect_quality"],
                opts["delete_unknown"], opts["delete_error_status"], opts["delete_no_tracks"],
                opts["delete_misclassified_ft"]]):
        return None
    return opts
