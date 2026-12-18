"""The environment check the app runs at every launch, and Settings ▸ This copy of the app reports.

Why it exists (work incident, 2026-07-10): a different pydantic at work silently changed validation
behaviour and killed a full day of processing. The check takes a moment at launch, and a failure
lands in the log in plain language BEFORE any file is touched.

Until 2026-12-17 this module was also `--check`, the self-test of a packaged (PyInstaller) build
made for a coworker. No coworker ever got the app (James, 2026-12-17), so the packaging and that
self-test are gone; they remain in git history before that date.
"""
from __future__ import annotations

import logging


def environment() -> str:
    """The libraries import, and a NaN is still coerced to None. Returns the versions; raises when
    the environment is not the tested one."""
    import matplotlib
    import numpy
    import pandas
    import pydantic
    import sqlalchemy

    from laser_trim_analyzer.core.models import AnalysisStatus, TrackData
    # The coercion hook rightly WARNS when it drops a NaN (2026-08-31, the linearity-magnitude
    # fix made that silencer loud). This probe feeds it a deliberate NaN, so mute the models
    # logger for just this line -- otherwise every launch opens with an alarming warning the
    # self-check itself caused, and real drop warnings lose their signal value.
    models_logger = logging.getLogger("laser_trim_analyzer.core.models")
    models_logger.disabled = True
    try:
        track = TrackData(track_id="_env", travel_length=1.0, linearity_spec=0.01,
                          status=AnalysisStatus.PASS, linearity_error=float("nan"))
    finally:
        models_logger.disabled = False
    if track.linearity_error is not None:
        raise RuntimeError("NaN coercion inactive")
    return (f"pydantic {pydantic.VERSION}, numpy {numpy.__version__}, pandas "
            f"{pandas.__version__}, sqlalchemy {sqlalchemy.__version__}, matplotlib "
            f"{matplotlib.__version__}")
