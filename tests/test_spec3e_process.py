"""Spec 3e — Process page. Foundations §1.5. Fixtures in tests/conftest.py."""


# ---- Task 3: ProcessPage --------------------------------------------------

def test_bucket_mapping_covers_all_statuses_without_skipped():
    """C1: there is no AnalysisStatus.SKIPPED; UNTRIMMED counts as processed, not failed.

    Lives in core/ingest_run.py since 2026-08-31 — the page shares one
    pipeline with Home rather than owning a private copy of this mapping."""
    from laser_trim_analyzer.core.ingest_run import bucket_for_status
    from laser_trim_analyzer.core.models import AnalysisStatus
    assert bucket_for_status(AnalysisStatus.PASS) == "passed"
    assert bucket_for_status(AnalysisStatus.WARNING) == "warnings"
    assert bucket_for_status(AnalysisStatus.FAIL) == "failed"
    assert bucket_for_status(AnalysisStatus.ERROR) == "errors"
    assert bucket_for_status(AnalysisStatus.UNTRIMMED) == "passed"
