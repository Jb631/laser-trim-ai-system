"""Trained predictors carried to another computer (2026-09-30).

A predictor's integrity key is the hostname and install path of the computer that trained it, so a
copy of `data/ml_models` carried elsewhere (the work database and its models come home to the Mac)
does not load there: the app says so in its log and goes on -- every view reads stored values.

These two tests lived in test_packaged_mode.py until the packaging was retired (2026-12-17).
"""
import logging
import socket


def _a_trained_predictor(name="INVENTED-1"):
    """A predictor with the least it needs to be saved (values invented; nothing is fitted)."""
    from datetime import datetime
    from laser_trim_analyzer.ml.predictor import ModelPredictor, PredictorMetrics
    p = ModelPredictor(name)
    p.is_trained = True
    p.training_date = datetime(2026, 1, 2)
    p.training_samples = 60
    p.metrics = PredictorMetrics(accuracy=0.5)
    return p


def test_a_predictor_trained_on_another_computer_does_not_load_and_nothing_raises(
        tmp_path, monkeypatch, caplog):
    """The integrity key is the hostname plus the install path, so a predictor file carried to
    another computer (the Mac, from the work laptop) fails its check there: `load` returns False and says why at ERROR -- it
    never raises, and never loads the pickle."""
    from laser_trim_analyzer.ml.predictor import ModelPredictor
    path = tmp_path / "predictors" / "INVENTED-1.pkl"
    assert _a_trained_predictor().save(path)
    assert ModelPredictor("INVENTED-1").load(path) is True          # here, it loads

    monkeypatch.setattr(socket, "gethostname", lambda: "another-computer")
    there = ModelPredictor("INVENTED-1")
    with caplog.at_level(logging.ERROR, logger="laser_trim_analyzer.ml.predictor"):
        assert there.load(path) is False
    assert there.is_trained is False and there.classifier is None
    assert any("integrity check failed" in r.getMessage() for r in caplog.records), caplog.text


def test_the_ml_state_loads_without_the_predictors_it_could_not_verify(tmp_path, monkeypatch):
    """What the app does with that at start-up and at ingest: the manager finishes loading, the
    predictor is simply not trained there, and `load_ml_state` hands the analysis no predictor
    for the model -- no exception anywhere."""
    from laser_trim_analyzer.core.processor import load_ml_state
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.ml import invalidate_shared_ml_manager
    from laser_trim_analyzer.ml.manager import MLManager
    models = tmp_path / "ml_models"
    assert _a_trained_predictor().save(models / "predictors" / "INVENTED-1.pkl")
    db = DatabaseManager(tmp_path / "copy.db")
    try:
        here = MLManager(db, ml_storage_path=models)
        assert here.load_all() is True and here.predictors["INVENTED-1"].is_trained

        monkeypatch.setattr(socket, "gethostname", lambda: "another-computer")
        there = MLManager(db, ml_storage_path=models)
        assert there.load_all() is True and there.load_error is None
        assert there.predictors["INVENTED-1"].is_trained is False
        assert there.get_failure_probability("INVENTED-1", {"sigma_gradient": 0.1}) is None

        import laser_trim_analyzer.ml as ml
        monkeypatch.setattr(ml, "get_shared_ml_manager", lambda _db: there)
        thresholds, predictors = load_ml_state(db)
        assert predictors == {} and thresholds == {}
    finally:
        invalidate_shared_ml_manager()
        db.close()
