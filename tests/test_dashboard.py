"""Dashboard (Production Health) + helpers. Fixtures in tests/conftest.py."""
from datetime import datetime, timedelta

import pytest

from laser_trim_analyzer.database.models import (
    AnalysisResult as DBAR, FinalTestResult as DBFT, SystemType, StatusType)


_SEQ = [0]


def _uid() -> int:
    """Monotonic id so seeded rows never collide on the unique constraints."""
    _SEQ[0] += 1
    return _SEQ[0]


def _add_ar(s, model, status, when):
    """One trim file that is one UNIT of its own: its own shop number, so its own unit id (model +
    shop number + day, as the app writes it). The worst-models list counts units, not files
    (2026-12-15) -- a seeded file with no shop number would be in no unit and so in no list."""
    u = _uid()
    s.add(DBAR(filename=f"{model}-{status.name}-{u}.xls",
               file_path="/f/x.xls", file_hash=f"har{u}",
               model=model, serial=str(u), system=SystemType.A, file_date=when, timestamp=when,
               overall_status=status, has_multi_tracks=False, processing_time=0.1,
               unit_id=f"{model}/{u}/{when:%Y-%m-%d}"))


def _add_ft(s, model, status, when):
    u = _uid()
    s.add(DBFT(filename=f"ft-{model}-{status.name}-{u}.xls", file_path="/f/ft.xls",
               file_hash=f"hft{u}", model=model, serial=f"sn{u}",
               file_date=when, test_date=when, timestamp=when, overall_status=status))


def test_compute_yield_empty(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.core.yield_stats import compute_yield
    y = compute_yield(DatabaseManager(tmp_path / "e.db"), DBAR, None)
    assert y["total"] == 0 and y["pass_rate"] is None and y["trend"] == []


def test_compute_yield_buckets_and_rate(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.core.yield_stats import compute_yield
    db = DatabaseManager(tmp_path / "y.db")
    now = datetime.now()
    with db.session() as s:
        for _ in range(3):
            _add_ar(s, "M", StatusType.PASS, now)
        _add_ar(s, "M", StatusType.WARNING, now)
        _add_ar(s, "M", StatusType.FAIL, now)
        _add_ar(s, "M", StatusType.UNTRIMMED, now)   # excluded from rate
        s.commit()
    y = compute_yield(db, DBAR, None)
    assert (y["passed"], y["warnings"], y["failed"], y["untrimmed"]) == (3, 1, 1, 1)
    assert y["gradeable"] == 5
    assert y["pass_rate"] == pytest.approx(60.0)     # 3 / (3+1+1)


def test_compute_yield_windowed(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.core.yield_stats import compute_yield
    db = DatabaseManager(tmp_path / "w.db")
    now = datetime.now()
    with db.session() as s:
        _add_ar(s, "M", StatusType.PASS, now)
        _add_ar(s, "M", StatusType.PASS, now - timedelta(days=200))   # outside 90d
        s.commit()
    assert compute_yield(db, DBAR, now - timedelta(days=90))["total"] == 1


def test_compute_yield_on_final_test(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.core.yield_stats import compute_yield
    db = DatabaseManager(tmp_path / "ft.db")
    now = datetime.now()
    with db.session() as s:
        _add_ft(s, "M", StatusType.PASS, now)
        _add_ft(s, "M", StatusType.FAIL, now)
        s.commit()
    y = compute_yield(db, DBFT, None)
    assert y["passed"] == 1 and y["failed"] == 1 and y["pass_rate"] == pytest.approx(50.0)


def test_compute_yield_excludes_future_dated(tmp_path):
    """Regression (2026-07-08): one FT file named `..._12-18-2026_...` put a
    future-dated record in the DB, stretching the dashboard sparkline to Dec
    2026 and making its last-day value a fake 100%. Future rows (beyond a 1-day
    clock-skew allowance) must be excluded from counts AND trend, and counted
    in `future_dated` so the panel can disclose them."""
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.core.yield_stats import compute_yield
    db = DatabaseManager(tmp_path / "fd.db")
    now = datetime.now()
    with db.session() as s:
        _add_ft(s, "M", StatusType.PASS, now)
        _add_ft(s, "M", StatusType.FAIL, now)
        _add_ft(s, "M", StatusType.PASS, now + timedelta(days=163))  # mislabeled file
        s.commit()
    y = compute_yield(db, DBFT, None)
    assert y["future_dated"] == 1
    assert (y["passed"], y["failed"]) == (1, 1)          # future PASS not counted
    assert y["pass_rate"] == pytest.approx(50.0)          # not inflated to 66.7
    assert all(p["date"] <= now.strftime("%Y-%m-%d") for p in y["trend"])


def test_worst_models_ranks_and_min_units(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.core.yield_stats import worst_models_by_yield
    db = DatabaseManager(tmp_path / "wm.db")
    now = datetime.now()
    with db.session() as s:
        for _ in range(5):
            _add_ar(s, "GOOD", StatusType.PASS, now)
        for _ in range(3):
            _add_ar(s, "BAD", StatusType.PASS, now)
        for _ in range(2):
            _add_ar(s, "BAD", StatusType.FAIL, now)
        _add_ar(s, "TINY", StatusType.FAIL, now)        # below min_units, excluded
        s.commit()
    rows, total = worst_models_by_yield(db, None, min_units=5, limit=10)
    assert [r["model"] for r in rows] == ["BAD", "GOOD"]   # worst first
    assert total == 2                                       # TINY excluded by min_units
    assert rows[0]["units"] == 5 and rows[0]["trim_rate"] == pytest.approx(60.0)


def test_worst_models_cap_disclosed(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.core.yield_stats import worst_models_by_yield
    db = DatabaseManager(tmp_path / "cap.db")
    now = datetime.now()
    with db.session() as s:
        for i in range(12):
            for _ in range(5):
                _add_ar(s, f"M{i:02d}", StatusType.PASS, now)
        s.commit()
    rows, total = worst_models_by_yield(db, None, min_units=5, limit=10)
    assert len(rows) == 10 and total == 12


def test_worst_models_joins_ft_rate(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.core.yield_stats import worst_models_by_yield
    db = DatabaseManager(tmp_path / "j.db")
    now = datetime.now()
    with db.session() as s:
        for _ in range(5):
            _add_ar(s, "M", StatusType.PASS, now)
        _add_ft(s, "M", StatusType.PASS, now)
        _add_ft(s, "M", StatusType.FAIL, now)     # FT 50%
        s.commit()
    rows, _ = worst_models_by_yield(db, None, min_units=5, limit=10)
    assert rows[0]["ft_rate"] == pytest.approx(50.0)


def test_unit_yield_first_pass_final_and_sections(tmp_path):
    """QA audit 2026-07-13: unit basis must separate first-pass from final
    yield, treat 1P/1R + _TA_/_TB_ as parallel SECTIONS (not retrims), count
    true retrims within a section, and order same-day attempts by the
    filename timestamp."""
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.core.yield_stats import compute_unit_yield

    db = DatabaseManager(tmp_path / "u.db")
    now = datetime(2026, 5, 5)

    def add(uid, serial, fname, status, i):
        with db.session() as s:
            s.add(DBAR(filename=fname, file_path=f"/f/{i}", file_hash=f"h{i}".ljust(64, "0"),
                       model="M", serial=serial, system=SystemType.A, file_date=now,
                       timestamp=now, overall_status=status, has_multi_tracks=False,
                       processing_time=0.1, unit_id=uid))
            s.commit()

    # Unit A: dual-section 1P/1R, both pass first time -> first-pass unit.
    add("M/1/2026-05-05", "1P", "M_1P_TEST DATA_5-5-2026_8-00 AM.xls", StatusType.PASS, 1)
    add("M/1/2026-05-05", "1R", "M_1R_TEST DATA_5-5-2026_8-10 AM.xls", StatusType.WARNING, 2)
    # Unit B: TA fails at 9:00, retrimmed to PASS at 9:30 (file order reversed
    # on purpose: the timestamp in the NAME must win) -> final-only unit.
    add("M/2/2026-05-05", "2", "M_2_TA_Test Data_5-5-2026_9-30 AM.xls", StatusType.PASS, 3)
    add("M/2/2026-05-05", "2", "M_2_TA_Test Data_5-5-2026_9-00 AM.xls", StatusType.FAIL, 4)
    add("M/2/2026-05-05", "2", "M_2_TB_Test Data_5-5-2026_9-05 AM.xls", StatusType.PASS, 5)
    # Unit C: single section, fails and stays failed.
    add("M/3/2026-05-05", "3", "M_3_TEST DATA_5-5-2026_10-00 AM.xls", StatusType.FAIL, 6)

    u = compute_unit_yield(db, None, model="M")
    assert u["gradeable_units"] == 3
    assert u["first_pass_yield"] == pytest.approx(100 / 3)   # only unit A
    assert u["final_yield"] == pytest.approx(200 / 3)        # A and B
    assert u["rework_units"] == 1                            # unit B's TA
    # 5 sections, 6 attempts -> 1.2 trims/section
    assert u["attempts_per_section"] == pytest.approx(6 / 5)

    # Cohort: cutoff after the day excludes all three units.
    u2 = compute_unit_yield(db, datetime(2026, 6, 1), model="M")
    assert u2["gradeable_units"] == 0 and u2["first_pass_yield"] is None


# ---- Task 6: every failed loader is named, never drawn as zero -----------
#
# Before this task, _query wrapped compute_yield(trim) + compute_yield(ft) +
# worst_models_by_yield in ONE try/except with no logger call at all -- any of
# the three raising rendered an all-zero dict that looked like a genuinely
# empty (but healthy) window. Each of the three loaders below now fails on
# its own, is logged, and is named in ONE banner (`page._load_banner`, same
# shape as ModelPage's own -- see tests/test_model_page_failures.py).


def test_cost_priorities_do_not_use_the_deprecated_datetime_adapter(tmp_path):
    """compute_cost_priorities binds its cutoff as the stored string format, never a raw
    datetime: text() bypasses SQLAlchemy's DATETIME bind processor, so a datetime would go
    through sqlite3's own adapter -- deprecated since Python 3.12, and a loader that raised
    on it would be the Dashboard's "priorities" banner, not a number (facelift step 2's
    close-out found it by turning that one warning into an error)."""
    import warnings
    from laser_trim_analyzer.core.cost_priorities import compute_cost_priorities
    from laser_trim_analyzer.database.manager import DatabaseManager
    db = DatabaseManager(tmp_path / "cost.db")
    with warnings.catch_warnings():
        # ONLY the datetime adapter -- a blanket "error" would trip on unrelated deprecations.
        warnings.filterwarnings("error", message=r".*datetime adapter.*", category=DeprecationWarning)
        assert compute_cost_priorities(db, {}, 0.5) == []   # empty db -- the bind happens either way
