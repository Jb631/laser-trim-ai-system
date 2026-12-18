


# ---- facts cached by an older version (controller ruling, 2026-09-25) ---------------------------
# At work every model's facts were written by the code before this pull, and only the models an
# ingest touches are refreshed -- so the tab WILL meet facts keys that are absent (the work
# database's 319 rows hold none of the five new ones) or in an older shape (57fdcdb's, the close-out
# copy). Such a key must never crash, and never show a number: it reads as not worked out.
# Captured read-only on 2026-09-25: tests/fixtures/findings_cache/before_this_version.json.

import json as _json
from pathlib import Path as _Path

CACHE = _json.loads((_Path(__file__).resolve().parent / "fixtures" / "findings_cache"
                     / "before_this_version.json").read_text())


def test_the_captured_blobs_are_the_shapes_they_claim():
    pre = CACHE["pre_pull"]["facts"]["6607"]
    assert not {"machine_compare", "loss_origin", "station_setup", "rework_load",
                "setup_change"} & set(pre)
    old = CACHE["fix_57fdcdb"]["facts"]
    assert "by_laser" not in old["6607"]["rework_load"]                      # flat, pooled lasers
    assert "limit_table" not in old["6607"]["loss_origin"]["Laser 1 (LTS)"]    # tables pooled
    assert "sampled_lasers" not in old["6607"]["station_setup"]
    assert "comparisons" not in old["6126"]["machine_compare"]                 # keyed by table
    assert "before" in old["6607"]["setup_change"][0]                          # per-key runs


def test_the_errors_every_screen_reads_come_through_from_older_caches(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    db = DatabaseManager(tmp_path / "old_cache.db")
    for version in ("pre_pull", "fix_57fdcdb"):
        for model, facts in CACHE[version]["facts"].items():
            db.replace_process_findings(f"{version}-{model}", dict(facts, errors={}), [])
    db.replace_process_findings("BROKE", dict(CACHE["pre_pull"]["facts"]["6607"],
                                              errors={"cut_setting": "RuntimeError: x"}), [])
    assert db.get_process_errors() == {"BROKE": {"cut_setting": "RuntimeError: x"}}
