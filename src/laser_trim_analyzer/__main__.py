"""
Laser Trim Analyzer - Entry Point

Run with: python -m src  (run_new.bat on Windows, launch_new.command on the Mac): the app's
screens (gui/qt), the one app since 2026-12-17.
"""

import sys
import logging
import warnings
from logging.handlers import RotatingFileHandler

from laser_trim_analyzer.config import get_app_directory

# Suppress scikit-learn parallel warnings (compatibility issue with joblib)
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")


def _log_handlers() -> list:
    """Where the app logs: the console when there is one, and the persistent log file.

    The log file lives in data/ next to the database so it's easy to find.
    Anchored to the app directory, not the cwd: the launchers cd here first so
    this is the same folder in production, but a bare Path("data") also made
    `import laser_trim_analyzer.__main__` scribble a data/ dir into whatever
    directory the importer happened to be sitting in (the test suite, notably).
    """
    handlers = []
    if sys.stdout is not None:
        handlers.append(logging.StreamHandler(sys.stdout))
    log_dir = get_app_directory() / "data"
    log_dir.mkdir(parents=True, exist_ok=True)
    # 5 MB per file, keep last 3 rotations (up to 20 MB total)
    handlers.append(RotatingFileHandler(
        log_dir / "laser_trim.log", maxBytes=5_000_000, backupCount=3,
        encoding="utf-8",
    ))
    return handlers


# Setup logging — console + persistent log file
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=_log_handlers(),
)

logger = logging.getLogger(__name__)


def main():
    """Entry point: the app's screens (gui/qt). ONE app (James, 2026-12-17: "i dont want 2 or 3
    apps living inside each other"); the classic V5 and the V6 screens are gone. --qt, which the
    launchers used to pass, is still accepted and changes nothing."""
    from laser_trim_analyzer import selfcheck

    # Environment self-check (work incident 2026-07-10: a different pydantic
    # at work silently changed validation behavior and killed a full day of
    # processing). Two seconds at launch; failures land in the log in plain
    # language BEFORE any file is touched.
    try:
        logger.info("Environment OK — %s", selfcheck.environment())
    except Exception:
        logger.critical(
            "ENVIRONMENT SELF-CHECK FAILED — library versions on this machine "
            "differ from the tested set. Reinstall with: pip install -r "
            "requirements-pinned.txt  (delete .venv and relaunch run_new.bat "
            "to rebuild it pinned).", exc_info=True)
    if "--v6" in sys.argv[1:]:
        logger.warning("The V6 screens were retired on 2026-12-17; starting the app's screens.")
    logger.info("Starting Laser Trim Analyzer...")
    try:
        from laser_trim_analyzer.config import get_config
        from laser_trim_analyzer.database.manager import allow_default_database
        config = get_config()
        logger.info(f"Config loaded - Database: {config.database.path}")
        config.database.ensure_directory()
        # The app -- and only the app -- opens the configured database without
        # naming it: its pages and the processor reach it through
        # get_database(). Anything else that tries is refused (manager.py).
        allow_default_database()
        try:
            from laser_trim_analyzer.gui.qt.app import run
        except ImportError as e:
            logger.error(f"The app's screens need PySide6, and it did not import: {e}")
            logger.error("run_new.bat installs it by itself (the version is pinned in "
                         "requirements-pinned.txt).")
            sys.exit(1)
        sys.exit(run(config))
    except ImportError as e:
        logger.error(f"Import error: {e}")
        logger.error("Make sure all dependencies are installed: pip install -e .")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
