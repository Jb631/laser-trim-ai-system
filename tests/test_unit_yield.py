"""Tests for the unit-level yield feature."""
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from sqlalchemy import text
from laser_trim_analyzer.database.manager import (
    compute_unit_id,
    extract_shop_number,
)


class TestExtractShopNumber:
    @pytest.mark.parametrize("serial,expected", [
        ("3P", "3"),
        ("3R", "3"),
        ("1A", "1"),
        ("0009", "0009"),
        ("8", "8"),
        ("196", "196"),
        ("12RC", "12"),
        ("  4P  ", "4"),  # strips whitespace
    ])
    def test_extracts_leading_digits(self, serial, expected):
        assert extract_shop_number(serial) == expected

    @pytest.mark.parametrize("serial", [
        "TEST", "test", "x", "Unknown", "", None,
        "٣P",  # Persian digit 3 + P — must not match under re.ASCII
    ])
    def test_returns_none_for_junk_serials(self, serial):
        assert extract_shop_number(serial) is None


class TestComputeUnitId:
    def test_typical_trim_record(self):
        uid = compute_unit_id("8895", "3P", datetime(2025, 3, 26, 12, 55))
        assert uid == "8895/3/2025-03-26"

    def test_same_unit_different_section(self):
        a = compute_unit_id("8895", "3P", datetime(2025, 3, 26))
        b = compute_unit_id("8895", "3R", datetime(2025, 3, 26))
        assert a == b == "8895/3/2025-03-26"

    def test_retrim_same_day_same_unit(self):
        morning = compute_unit_id("8895", "3P", datetime(2025, 3, 26, 9, 0))
        evening = compute_unit_id("8895", "3P", datetime(2025, 3, 26, 17, 43))
        assert morning == evening

    def test_different_shop_different_unit(self):
        a = compute_unit_id("8895", "3P", datetime(2025, 3, 26))
        b = compute_unit_id("8895", "4P", datetime(2025, 3, 26))
        assert a != b

    def test_different_day_different_unit(self):
        a = compute_unit_id("8895", "3P", datetime(2025, 3, 26))
        b = compute_unit_id("8895", "3P", datetime(2025, 3, 27))
        assert a != b

    def test_returns_none_when_serial_junk(self):
        assert compute_unit_id("8895", "TEST", datetime(2025, 3, 26)) is None

    def test_returns_none_when_serial_missing(self):
        assert compute_unit_id("8895", None, datetime(2025, 3, 26)) is None

    def test_returns_none_when_model_missing(self):
        assert compute_unit_id(None, "3P", datetime(2025, 3, 26)) is None
        assert compute_unit_id("", "3P", datetime(2025, 3, 26)) is None

    def test_returns_none_when_date_missing(self):
        assert compute_unit_id("8895", "3P", None) is None


class TestUnitIdMigration:
    def test_migration_adds_column_idempotently(self, tmp_path):
        """First migration adds column; second call is a no-op."""
        from laser_trim_analyzer.database.manager import DatabaseManager
        from sqlalchemy import inspect

        db_path = tmp_path / "smoke.db"
        # First init runs migrations
        db1 = DatabaseManager(database_path=db_path)
        insp = inspect(db1._engine)
        cols = [c["name"] for c in insp.get_columns("analysis_results")]
        assert "unit_id" in cols

        # Second init re-runs migration code; must not crash
        db2 = DatabaseManager(database_path=db_path)
        cols2 = [c["name"] for c in inspect(db2._engine).get_columns("analysis_results")]
        assert "unit_id" in cols2
        assert cols == cols2  # No duplicate


class TestWriteTimeUnitId:
    def test_save_analysis_populates_unit_id(self, tmp_path):
        """Saving a fresh AnalysisResult populates unit_id in the DB row."""
        from laser_trim_analyzer.database.manager import DatabaseManager
        from laser_trim_analyzer.database.models import AnalysisResult as DBAR
        from laser_trim_analyzer.core.models import (
            AnalysisResult, AnalysisStatus, FileMetadata, SystemType,
            TrackData, RiskCategory,
        )

        db = DatabaseManager(database_path=tmp_path / "wt.db")
        track = TrackData(
            track_id="TRK1",
            status=AnalysisStatus.PASS,
            travel_length=10.0,
            linearity_spec=0.01,
            sigma_gradient=0.001,
            sigma_threshold=0.005,
            sigma_pass=True,
            optimal_offset=0.0,
            linearity_error=0.001,
            linearity_pass=True,
            linearity_fail_points=0,
            risk_category=RiskCategory.LOW,
        )
        analysis = AnalysisResult(
            metadata=FileMetadata(
                filename="8895_3P_TEST DATA_3-26-2025.xls",
                file_path=tmp_path / "8895_3P.xls",
                file_date=datetime(2025, 3, 26, 12, 55),
                model="8895",
                serial="3P",
                system=SystemType.B,
                has_multi_tracks=False,
            ),
            overall_status=AnalysisStatus.PASS,
            processing_time=0.1,
            tracks=[track],
        )
        new_id = db.save_analysis(analysis)
        with db.session() as s:
            row = s.query(DBAR).filter(DBAR.id == new_id).one()
            assert row.unit_id == "8895/3/2025-03-26"

    def test_save_analysis_junk_serial_unit_id_null(self, tmp_path):
        from laser_trim_analyzer.database.manager import DatabaseManager
        from laser_trim_analyzer.database.models import AnalysisResult as DBAR
        from laser_trim_analyzer.core.models import (
            AnalysisResult, AnalysisStatus, FileMetadata, SystemType,
            TrackData, RiskCategory,
        )

        db = DatabaseManager(database_path=tmp_path / "junk.db")
        track = TrackData(
            track_id="TRK1", status=AnalysisStatus.PASS, travel_length=10.0,
            linearity_spec=0.01, sigma_gradient=0.001, sigma_threshold=0.005,
            sigma_pass=True, optimal_offset=0.0, linearity_error=0.001,
            linearity_pass=True, linearity_fail_points=0,
            risk_category=RiskCategory.LOW,
        )
        analysis = AnalysisResult(
            metadata=FileMetadata(
                filename="8895_TEST.xls",
                file_path=tmp_path / "8895_TEST.xls",
                file_date=datetime(2025, 3, 26),
                model="8895", serial="TEST",
                system=SystemType.B, has_multi_tracks=False,
            ),
            overall_status=AnalysisStatus.PASS, processing_time=0.1, tracks=[track],
        )
        new_id = db.save_analysis(analysis)
        with db.session() as s:
            row = s.query(DBAR).filter(DBAR.id == new_id).one()
            assert row.unit_id is None


class TestUnitIdBackfill:
    def _insert_legacy_row(self, db, model, serial, file_date_str):
        """Insert a row directly via SQL with unit_id=NULL to simulate
        a row written before the unit_id column existed."""
        with db.session() as s:
            s.execute(text(
                "INSERT INTO analysis_results "
                "(filename, file_path, file_date, model, serial, system, "
                " has_multi_tracks, overall_status, timestamp) "
                "VALUES (:fn, :fp, :fd, :m, :sn, 'B', 0, 'PASS', :ts)"
            ), {
                "fn": f"{model}_{serial}.xls",
                "fp": f"/fake/{model}_{serial}.xls",
                "fd": file_date_str,
                "m": model, "sn": serial,
                "ts": datetime.now(timezone.utc),
            })
            s.commit()

    def test_backfill_populates_valid_rows_and_leaves_junk_null(self, tmp_path):
        from laser_trim_analyzer.database.manager import DatabaseManager
        from laser_trim_analyzer.database.models import AnalysisResult as DBAR

        db_path = tmp_path / "bf.db"
        # First init creates schema (with empty backfill).
        db = DatabaseManager(database_path=db_path)
        self._insert_legacy_row(db, "8895", "3P", "2025-03-26")
        self._insert_legacy_row(db, "8895", "3R", "2025-03-26")
        self._insert_legacy_row(db, "8895", "TEST", "2025-03-26")

        # NULL out unit_id so the backfill has work to do
        with db.session() as s:
            s.execute(text("UPDATE analysis_results SET unit_id = NULL"))
            s.commit()

        # Re-run backfill on the same connection
        with db.session() as s:
            db._backfill_unit_ids(s)

        with db.session() as s:
            rows = {r.serial: r.unit_id for r in s.query(DBAR).all()}
        assert rows["3P"] == "8895/3/2025-03-26"
        assert rows["3R"] == "8895/3/2025-03-26"
        assert rows["TEST"] is None

    def test_backfill_idempotent(self, tmp_path):
        from laser_trim_analyzer.database.manager import DatabaseManager
        from laser_trim_analyzer.database.models import AnalysisResult as DBAR

        db_path = tmp_path / "idem.db"
        db = DatabaseManager(database_path=db_path)
        self._insert_legacy_row(db, "8895", "3P", "2025-03-26")
        # First backfill (already happened on init; force a second)
        with db.session() as s:
            db._backfill_unit_ids(s)
        with db.session() as s:
            db._backfill_unit_ids(s)
        with db.session() as s:
            row = s.query(DBAR).filter(DBAR.serial == "3P").one()
            assert row.unit_id == "8895/3/2025-03-26"

    def test_a_backfill_that_cannot_write_never_stops_the_database_opening(
            self, tmp_path, caplog):
        """A read-only database with a NULL unit_id the backfill COULD fill.

        The backfill writes at every start-up that finds such a row. It used to run
        unguarded inside `_init_database`, so on a database it could not write it raised
        straight out of the constructor and the V6 app exited "Fatal error" before a
        single screen -- the state of the Mac's own read-only production copy on
        2026-09-24. Built by the real code, then the FILE made read-only: the same
        refusal SQLite gives for a locked share or a full disk.
        """
        import logging
        import os
        from laser_trim_analyzer.database.manager import DatabaseManager
        from laser_trim_analyzer.database.models import AnalysisResult as DBAR

        db_path = tmp_path / "readonly.db"
        db = DatabaseManager(database_path=db_path)
        self._insert_legacy_row(db, "9001", "3P", "2025-03-26")
        with db.session() as s:
            s.execute(text("UPDATE analysis_results SET unit_id = NULL"))
            s.commit()
        db.close()      # checkpoints the WAL, so every byte is in the main file
        assert compute_unit_id("9001", "3P", datetime(2025, 3, 26)) is not None, \
            "the row must be one the backfill WOULD fill, or it never tries to write"

        os.chmod(db_path, 0o444)
        try:
            with caplog.at_level(logging.WARNING,
                                 logger="laser_trim_analyzer.database.manager"):
                ro = DatabaseManager(database_path=db_path)     # must not raise
            with ro.session() as s:
                rows = [(r.serial, r.unit_id) for r in s.query(DBAR).all()]
            ro.close()
        finally:
            os.chmod(db_path, 0o644)

        assert rows == [("3P", None)], "a read works, and nothing was written"
        refused = [r for r in caplog.records
                   if r.levelno == logging.WARNING and "unit_id backfill" in r.getMessage()]
        assert refused, "the refused backfill must be named in the log, not swallowed"
        assert "readonly" in refused[0].getMessage()


class TestGetUnitYieldTrend:
    def _setup(self, tmp_path):
        """Build a tiny DB exercising each branch of the unit pass rule."""
        from laser_trim_analyzer.database.manager import DatabaseManager, compute_unit_id
        from laser_trim_analyzer.database.models import (
            AnalysisResult as DBAR,
            StatusType as DBStatusType,
        )
        db = DatabaseManager(database_path=tmp_path / "y.db")

        def ar(model, serial, file_date, ts_offset_min, status):
            """Create one trim record with a single passing track."""
            with db.session() as s:
                row = DBAR(
                    filename=f"{model}_{serial}_{file_date.strftime('%Y%m%d')}_{ts_offset_min}.xls",
                    file_path=f"/fake/{model}_{serial}_{ts_offset_min}.xls",
                    file_date=file_date,
                    model=model, serial=serial,
                    system="B", has_multi_tracks=False,
                    overall_status=status,
                    timestamp=datetime(2025, 3, 26, 9, 0) +
                              timedelta(minutes=ts_offset_min),
                    unit_id=compute_unit_id(model, serial, file_date),
                )
                s.add(row)
                s.commit()
                return row.id

        d = datetime(2025, 3, 26)
        # Unit 8895/3: 3P passes + 3R passes -> unit passes
        ar("8895", "3P", d, 0, DBStatusType.PASS)
        ar("8895", "3R", d, 5, DBStatusType.PASS)
        # Unit 8895/4: 4P fails + 4R passes -> unit fails (one section fails)
        ar("8895", "4P", d, 10, DBStatusType.FAIL)
        ar("8895", "4R", d, 15, DBStatusType.PASS)
        # Unit 8895/5: 5P fails THEN retrim passes; no R recorded -> unit passes
        ar("8895", "5P", d, 20, DBStatusType.FAIL)
        ar("8895", "5P", d, 60, DBStatusType.PASS)  # retrim 40 min later
        # Junk serial -- should be excluded
        ar("8895", "TEST", d, 100, DBStatusType.PASS)
        return db

    def test_yield_trend_applies_pass_rule(self, tmp_path):
        db = self._setup(tmp_path)
        rows = db.get_unit_yield_trend(model="8895", days_back=365 * 50)
        # Expect one bucket (single day, single model)
        assert len(rows) == 1
        r = rows[0]
        assert r["total_units"] == 3   # units 3, 4, 5 (TEST excluded)
        assert r["passed_units"] == 2  # units 3 and 5 pass
        assert r["yield_pct"] == pytest.approx(66.6667, rel=1e-3)


# ---- ONE per-unit yield rule (2026-12-15) ------------------------------------------------------
# Until now three places answered "what is this model's yield" three ways: the Model page's
# first-pass -> final line counted files marked suspect, the Dashboard's worst-models list counted
# FILES (a unit trimmed three times was three "units"), and the Overview left suspect files out.
# These pin the one rule: unit = model + shop number + day, a suspect or future-dated file is left
# out AND counted, and every place that shows a per-unit yield reads the same grouping.

class TestOneUnitYieldRule:
    DAY = datetime(2026, 5, 5)

    def _db(self, tmp_path):
        from laser_trim_analyzer.database.manager import DatabaseManager
        return DatabaseManager(tmp_path / "one_rule.db")

    def _add(self, db, model, shop, status, *, at="8-00 AM", day=None, section="",
             suspect=False):
        """One trim file. `shop` is the shop number; a repeat of (model, shop, day, section) is a
        re-trim of the same unit, ordered by the time in the file's name."""
        from laser_trim_analyzer.database.models import (
            AnalysisResult as DBAR, StatusType, SystemType)
        day = day or self.DAY
        self._n = getattr(self, "_n", 0) + 1
        serial = f"{shop}{section}"
        with db.session() as s:
            s.add(DBAR(
                filename=f"{model}_{serial}_TEST DATA_{day.month}-{day.day}-{day.year}_{at}.xls",
                file_path=f"/f/{self._n}", file_hash=f"h{self._n}".ljust(64, "0"),
                model=model, serial=serial, system=SystemType.A, file_date=day, timestamp=day,
                overall_status=getattr(StatusType, status), has_multi_tracks=False,
                processing_time=0.1, unit_id=f"{model}/{shop}/{day:%Y-%m-%d}",
                data_quality="suspect" if suspect else None))
            s.commit()

    def test_a_suspect_file_is_left_out_and_counted(self, tmp_path):
        from laser_trim_analyzer.core.yield_stats import compute_unit_yield
        db = self._db(tmp_path)
        self._add(db, "M", 1, "PASS")
        self._add(db, "M", 2, "FAIL", suspect=True)      # an impossible reading, not a failed unit
        u = compute_unit_yield(db, None, model="M")
        assert u["gradeable_units"] == 1
        assert u["final_yield"] == pytest.approx(100.0)
        assert u["suspect_files"] == 1                    # left out, and said so

    def test_a_file_dated_more_than_a_day_ahead_is_left_out_and_counted(self, tmp_path):
        from laser_trim_analyzer.core.yield_stats import compute_unit_yield
        db = self._db(tmp_path)
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        self._add(db, "M", 1, "PASS", day=today)
        self._add(db, "M", 2, "FAIL", day=today + timedelta(days=30))   # a mistyped filename date
        u = compute_unit_yield(db, None, model="M")
        assert u["gradeable_units"] == 1
        assert u["final_yield"] == pytest.approx(100.0)
        assert u["future_dated_files"] == 1

    def test_the_worst_models_list_counts_units_not_files(self, tmp_path):
        from laser_trim_analyzer.core.yield_stats import worst_models_by_yield
        db = self._db(tmp_path)
        for shop in range(1, 6):                          # 5 units, each failed then re-trimmed in
            self._add(db, "RETRIM", shop, "FAIL", at="8-00 AM")
            self._add(db, "RETRIM", shop, "PASS", at="9-00 AM")
        for shop in range(1, 6):                          # 5 units, one of them never recovered
            self._add(db, "SOLID", shop, "FAIL" if shop == 1 else "PASS")
        rows, total = worst_models_by_yield(db, None, min_units=5, limit=10)
        by = {r["model"]: r for r in rows}
        assert total == 2
        assert by["RETRIM"]["units"] == 5                 # ten files, five units
        assert by["RETRIM"]["first_pass_yield"] == pytest.approx(0.0)
        assert by["RETRIM"]["final_yield"] == pytest.approx(100.0)
        assert by["SOLID"]["final_yield"] == pytest.approx(80.0)
        assert [r["model"] for r in rows] == ["SOLID", "RETRIM"]   # worst FINAL yield first

    def test_a_model_with_many_files_but_few_units_is_not_ranked(self, tmp_path):
        from laser_trim_analyzer.core.yield_stats import worst_models_by_yield
        db = self._db(tmp_path)
        for shop in (1, 2):                               # 2 units, 6 files
            for at in ("8-00 AM", "9-00 AM", "10-00 AM"):
                self._add(db, "FEW", shop, "FAIL", at=at)
        rows, total = worst_models_by_yield(db, None, min_units=5, limit=10)
        assert rows == [] and total == 0

    def test_the_worst_list_and_the_model_line_say_the_same_number(self, tmp_path):
        from laser_trim_analyzer.core.yield_stats import compute_unit_yield, worst_models_by_yield
        db = self._db(tmp_path)
        for shop in range(1, 7):
            self._add(db, "A", shop, "PASS" if shop % 2 else "FAIL", section="P")
            self._add(db, "A", shop, "PASS", section="R")             # two sections, one unit
        self._add(db, "A", 3, "FAIL", at="9-00 AM", section="P")      # a re-trim that failed
        self._add(db, "A", 9, "FAIL", suspect=True)                   # left out of both
        for shop in range(1, 6):
            self._add(db, "B", shop, "WARNING")
        rows, _ = worst_models_by_yield(db, None, min_units=5, limit=10)
        assert {r["model"] for r in rows} == {"A", "B"}
        for r in rows:
            u = compute_unit_yield(db, None, model=r["model"])
            assert r["units"] == u["gradeable_units"]
            assert r["first_pass_yield"] == pytest.approx(u["first_pass_yield"])
            assert r["final_yield"] == pytest.approx(u["final_yield"])
        assert {r["model"]: r["units"] for r in rows} == {"A": 6, "B": 5}

    def test_the_monthly_cohorts_follow_the_same_rule(self, tmp_path):
        from laser_trim_analyzer.core.yield_stats import compute_unit_yield_monthly
        db = self._db(tmp_path)
        self._add(db, "M", 1, "PASS")
        self._add(db, "M", 2, "FAIL", suspect=True)
        months = compute_unit_yield_monthly(db, "M")
        assert months["2026-05"]["units"] == 1
        assert months["2026-05"]["final_yield"] == pytest.approx(100.0)

    def test_a_window_keeps_the_unit_started_inside_it_and_drops_the_one_before(self, tmp_path):
        """The window is a COHORT: a unit belongs to it when its first trim falls inside. Guards the
        date filter that spares loading the whole history for a 90-day question."""
        from laser_trim_analyzer.core.yield_stats import compute_unit_yield
        db = self._db(tmp_path)
        cutoff = datetime(2026, 5, 5, 12, 0)
        self._add(db, "M", 1, "FAIL", day=datetime(2026, 5, 3))                 # two days before
        self._add(db, "M", 2, "FAIL", day=datetime(2026, 5, 4))                 # the day before
        self._add(db, "M", 3, "FAIL", at="8-00 AM")                             # that morning
        self._add(db, "M", 3, "PASS", at="1-00 PM")                             # ...re-trimmed after
        self._add(db, "M", 4, "PASS", at="1-30 PM")                             # inside
        self._add(db, "M", 5, "PASS", day=datetime(2026, 5, 6))                 # inside
        u = compute_unit_yield(db, cutoff, model="M")
        assert u["gradeable_units"] == 2                  # units 4 and 5; unit 3 began before noon
        assert u["final_yield"] == pytest.approx(100.0)

    @pytest.mark.parametrize("u,expected", [
        ({"suspect_files": 0, "future_dated_files": 0}, ""),
        ({}, ""),
        ({"suspect_files": 1, "future_dated_files": 0}, "1 suspect file left out"),
        ({"suspect_files": 17, "future_dated_files": 0}, "17 suspect files left out"),
        ({"suspect_files": 0, "future_dated_files": 2}, "2 future-dated files left out"),
        ({"suspect_files": 3, "future_dated_files": 1},
         "3 suspect files and 1 future-dated file left out"),
    ])
    def test_what_was_left_out_is_said_in_words(self, u, expected):
        from laser_trim_analyzer.core.yield_stats import left_out_note
        assert left_out_note(u) == expected
