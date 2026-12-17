"""
Configuration management for v3.

Simplified from v2's complex config system.
Single source of truth for all configuration.

DESIGN DECISION: Self-contained deployment
- Database lives in ./data/ relative to app
- All data in one folder for easy backup/migration
- No scattered config locations across system
"""

import os
import sys
from pathlib import Path, PureWindowsPath
from typing import Optional, List, Dict
from dataclasses import dataclass, field
import yaml
import logging

logger = logging.getLogger(__name__)


def _is_foreign_absolute_db_path(raw: str) -> bool:
    """True when `raw` is an absolute path written by the OTHER operating
    system's path family.

    `data/` travels between James's Windows work laptop and this Mac, config
    file included. `Config.save()` used to write the absolute path it
    resolved at run time (e.g. `C:\\dev\\laser-trim-ai-system\\data\\analysis.db`);
    read on the Mac, that string is a RELATIVE POSIX filename, so the app
    opened (and created) a junk database under the repo root instead of the
    real one (verified 2026-09-23). Only a path from the other family is
    foreign here; what a same-OS absolute path means on this computer is
    `_database_on_this_computer`'s question, asked after this one.
    """
    if os.name == "nt":
        return raw.startswith("/")
    return bool(PureWindowsPath(raw).drive)


def _database_on_this_computer(configured: Path, beside_app: Path, config_path) -> Path:
    """Which database an ABSOLUTE, same-OS `database.path` means on THIS computer.

    The app is handed to a coworker as a folder plus a copy of `data/`, config.yaml included --
    and that file can still hold the absolute path the database has on the computer that wrote it
    (`C:\\dev\\laser-trim-ai-system\\data\\analysis.db`: written before `save()` learned to write
    app-relative paths, and never re-saved since). On another Windows PC that path is not foreign
    (`_is_foreign_absolute_db_path` only catches the other OS's path family), so it was left
    alone: the app built that folder tree and opened a NEW, EMPTY database inside it, ignoring the
    copy sitting beside it -- a failure that looked like a result (found 2026-09-30, before it
    happened). So, for a configured path that is absolute:

      * its file exists                                   -> it is used. The owner's own computer:
                                                             unchanged;
      * it does not, and the one beside the app does      -> the one beside the app, said at
                                                             WARNING with both paths;
      * neither does, and the configured FOLDER is not
        here either                                       -> the default beside the app, same
                                                             WARNING. The path came from another
                                                             computer, and a stranger's folder
                                                             tree is never built;
      * neither does, but the configured folder is here   -> the configured path: a deliberate
                                                             outside location, or a fresh rebuild
                                                             in place. As before.

    Nothing is created here. `os.path.isfile` / `isdir` never raise: a drive or share this
    computer cannot reach reads as "not here". The next `save()` writes whichever path was chosen
    -- app-relative when it is the one beside the app.
    """
    if os.path.isfile(configured):
        return configured
    same = (os.path.normcase(os.path.abspath(configured))
            == os.path.normcase(os.path.abspath(beside_app)))
    if same:
        return configured
    if os.path.isfile(beside_app) or not os.path.isdir(configured.parent):
        logger.warning(
            "%s names a database at %s, which is not on this computer; using the one beside "
            "the app, %s", config_path, configured, beside_app)
        return beside_app
    return configured


def _packaged_database(named: Path, beside_exe: Path, config_path) -> Path:
    """A PACKAGED build opens only the database beside its exe -- whatever config.yaml names.

    James, 2026-09-30, handing the app to a coworker with a copy of his `data` folder: "i dont
    want her reading my db". `_database_on_this_computer` follows a configured path whose file
    EXISTS (his own laptop must keep working from source) -- and that is exactly how a packaged
    copy would reach his database: run on his own laptop, where `C:\\dev\\...\\analysis.db` is
    there, or on her PC if his config ever named a share she can reach. So a packaged build never
    follows the configured path: it uses the database beside the exe, and says at WARNING which
    path it ignored when that is a different file. Running from source is unchanged.
    """
    same = (os.path.normcase(os.path.abspath(named))
            == os.path.normcase(os.path.abspath(beside_exe)))
    if not same:
        logger.warning(
            "%s names a database at %s; this is a packaged build, which only ever opens the "
            "one beside it, %s", config_path, named, beside_exe)
    return beside_exe


def get_app_directory() -> Path:
    """
    Get the application directory.

    For deployed app: directory containing the executable
    For development: project root (laser-trim-ai-system/)

    Path from config.py:
    - config.py is in src/laser_trim_analyzer/
    - .parent = laser_trim_analyzer/
    - .parent.parent = src/
    - .parent.parent.parent = laser-trim-ai-system/ (project root)
    """
    if getattr(sys, 'frozen', False):
        # Running as compiled executable (PyInstaller)
        return Path(sys.executable).parent
    else:
        # Running from source - go up to project root
        # config.py -> laser_trim_analyzer -> src -> project_root
        return Path(__file__).parent.parent.parent


def ml_models_directory() -> Path:
    """Where the trained ML state lives: data/ml_models under the APP directory -- the predictors
    and the composite trim-risk models, which load from files.

    Anchored like the database and config.yaml (self-contained deployment), never to the working
    directory. It used to be `Path("data/ml_models")`, resolved against the CWD: the launchers cd
    to the app directory, so for the app the two are the same folder -- but a test run from a
    checkout that holds trained models then scored with them, and one run from a worktree did
    not (2026-09-25: a golden recorded in a worktree failed in the main checkout, and no
    stored-numbers comparison had ever run with those models). Through `get_app_directory()`,
    the test suite's own redirect (tests/conftest.py) covers it too.
    """
    return get_app_directory() / "data" / "ml_models"


@dataclass
class DatabaseConfig:
    """
    Database configuration.

    Default: ./data/analysis.db (relative to app directory)
    This keeps everything self-contained for easy deployment.
    """
    path: Path = field(default_factory=lambda: get_app_directory() / "data" / "analysis.db")
    echo: bool = False

    def ensure_directory(self) -> Path:
        """Ensure database directory exists."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return self.path


@dataclass
class ProcessingConfig:
    """Processing configuration."""
    batch_size: int = 100
    incremental: bool = True  # Default ON (90% use case)
    generate_plots: bool = True
    save_to_database: bool = True
    turbo_mode_threshold: int = 100  # Files before turbo mode kicks in


# The drift presets the app accepts. Duplicated here rather than imported
# from ml.drift_types so config stays dependency-free (ml imports config);
# a test asserts the two lists stay identical.
DRIFT_SENSITIVITY_PRESETS = ("loose", "standard", "tight", "strict")


@dataclass
class MLConfig:
    """ML configuration."""
    enabled: bool = True
    use_threshold_optimizer: bool = True
    use_drift_detector: bool = True
    min_samples_for_training: int = 20
    drift_sensitivity: str = "standard"  # Spec 2: loose / standard / tight / strict


@dataclass
class GUIConfig:
    """GUI configuration."""
    theme: str = "dark"  # dark or light
    window_width: int = 1400
    window_height: int = 900
    remember_last_directory: bool = True
    last_directory: Optional[str] = None


@dataclass
class ModelsConfig:
    """ML models configuration."""
    path: Path = field(default_factory=lambda: get_app_directory() / "data" / "models")

    def ensure_directory(self) -> Path:
        """Ensure models directory exists."""
        self.path.mkdir(parents=True, exist_ok=True)
        return self.path


@dataclass
class ActiveModelsConfig:
    """Configuration for active model prioritization."""
    mps_models: List[str] = field(default_factory=list)  # User-managed MPS list
    recent_days: int = 90  # Days to consider "recently active"
    model_prices: Dict[str, float] = field(default_factory=dict)  # Model → unit price ($)
    cost_ratio: float = 0.50  # Fraction of unit price representing invested labor+material
    # Show the new unit-level yield surfaces (Trends single-model chart line
    # + Excel "Yield by Unit" sheet). Set to False to hide both instantly
    # without removing the underlying data. See
    # docs/superpowers/specs/2026-05-08-unit-level-yield-design.md.
    enable_unit_yield_view: bool = True
    # Settings "Backlog" section (2026-09-20): one open-order upload replaces the
    # old separate Active Models + Pricing inputs. mps_models above stays the ONE
    # list every other screen reads; it is maintained as
    # sorted(set(backlog_models) | set(pinned_models)) by rebuild_active_list()
    # in gui/v6/sections/backlog.py, called from both the upload path and the
    # pin-save path. The full design (the E1 brief): docs/decisions/2026-09-ledger-decisions.md.
    pinned_models: List[str] = field(default_factory=list)     # manual exceptions (the textbox)
    backlog_models: List[str] = field(default_factory=list)    # from the last backlog upload; REPLACED each upload
    backlog_open_qty: Dict[str, int] = field(default_factory=dict)  # model -> open units on that backlog
    backlog_source: str = ""                                    # e.g. "Backlog 09-18-26.xls · uploaded 2026-09-20"


def normalize_ingest_path(path: str) -> str:
    """One canonical spelling of a folder, so duplicate detection can work.

    Cosmetic differences only: surrounding whitespace, environment variables,
    and a trailing separator. Nothing is resolved against the filesystem —
    these are network shares that are routinely offline when the app starts,
    and resolve()/realpath() on a dead SMB path blocks for the mount timeout.
    """
    p = os.path.expandvars(str(path or "").strip())
    while len(p) > 1 and p[-1] in ("/", "\\") and not p.endswith((":\\", ":/")):
        p = p[:-1]
    return p


def _ingest_key(path: str) -> str:
    """Comparison key: case-insensitive on Windows, exact everywhere else."""
    return os.path.normcase(normalize_ingest_path(path))


def ingest_folder_problem(path: str) -> Optional[str]:
    """None when the folder is usable; otherwise a sentence naming the problem.

    A folder that cannot be read must be REPORTED, never quietly skipped:
    these are shares like \\\\192.168.66.9\\... that do go offline, and a batch
    that silently processes 2 of 3 folders looks exactly like a batch that
    found nothing new.
    """
    p = normalize_ingest_path(path)
    if not p:
        return "empty path"
    try:
        target = Path(p)
        if not target.exists():
            return "not found — offline share, renamed, or unmapped drive?"
        if not target.is_dir():
            return "not a folder"
        os.listdir(target)
    except OSError as exc:
        return f"unreadable: {exc.strerror or exc}"
    return None


def missing_ingest_folders(folders: List[str]) -> List["tuple[str, str]"]:
    """[(folder, reason)] for every configured folder that cannot be used."""
    out = []
    for f in folders or []:
        problem = ingest_folder_problem(f)
        if problem:
            out.append((f, problem))
    return out


@dataclass
class IngestConfig:
    """The remembered ingest folders behind HOME's "Process everything new".

    ORDERED on purpose: the laser folders run first and the Final Test folder
    last, and the one-click batch walks the list top to bottom, so the order
    the user sets in Settings is the order the work happens in.

    Stored as plain strings, not Path: a UNC share is what the user typed and
    should round-trip through the config file unchanged.
    """
    folders: List[str] = field(default_factory=list)

    def index_of(self, path: str) -> Optional[int]:
        key = _ingest_key(path)
        for i, f in enumerate(self.folders):
            if _ingest_key(f) == key:
                return i
        return None

    def add(self, path: str) -> bool:
        """Append. False when the path is empty or already on the list."""
        p = normalize_ingest_path(path)
        if not p or self.index_of(p) is not None:
            return False
        self.folders.append(p)
        return True

    def remove(self, path: str) -> bool:
        i = self.index_of(path)
        if i is None:
            return False
        del self.folders[i]
        return True

    def move(self, index: int, delta: int) -> bool:
        """Move one entry by `delta` positions. False (no change) off either end."""
        j = index + delta
        if not (0 <= index < len(self.folders)) or not (0 <= j < len(self.folders)):
            return False
        self.folders.insert(j, self.folders.pop(index))
        return True


QUALITY_LOGS = ("inspection", "returns", "turnback", "mrb")     # core/quality_logs.LOGS


@dataclass
class QualityLogsConfig:
    """Where each quality log is kept: ONE FILE per log (James, 2026-12-17: "the logs all live in
    different places at work"). Plain strings, like the ingest folders, so a share path round-trips
    unchanged. A log with no file chosen is simply not read."""
    paths: Dict[str, str] = field(default_factory=dict)


@dataclass
class Config:
    """Main configuration container."""
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    gui: GUIConfig = field(default_factory=GUIConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    active_models: ActiveModelsConfig = field(default_factory=ActiveModelsConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    quality_logs: QualityLogsConfig = field(default_factory=QualityLogsConfig)

    # Export settings
    export_path: Optional[str] = None

    # Version info
    version: str = "5.0.0"

    @classmethod
    def load(cls, config_path: Optional[Path] = None) -> "Config":
        """
        Load configuration from YAML file.

        Falls back to defaults if file doesn't exist.
        Config is stored in ./data/config.yaml for self-contained deployment.
        """
        config = cls()

        if config_path is None:
            # Config in data folder - truly self-contained deployment
            config_path = get_app_directory() / "data" / "config.yaml"

        if config_path.exists():
            try:
                with open(config_path) as f:
                    data = yaml.safe_load(f) or {}

                # Apply loaded values
                if "database" in data:
                    for key, value in data["database"].items():
                        if hasattr(config.database, key):
                            if key == "path":
                                raw_path = os.path.expandvars(str(value))
                                if _is_foreign_absolute_db_path(raw_path):
                                    logger.warning(
                                        "database.path in %s is %r -- an absolute "
                                        "path from another operating system, "
                                        "carried here inside data/. Ignoring it "
                                        "and using the default (%s) instead.",
                                        config_path, raw_path, config.database.path,
                                    )
                                    continue
                                beside_app = get_app_directory() / "data" / "analysis.db"
                                path_value = Path(raw_path)
                                if not path_value.is_absolute():
                                    path_value = get_app_directory() / path_value
                                    if getattr(sys, "frozen", False):
                                        path_value = _packaged_database(
                                            path_value, beside_app, config_path)
                                elif getattr(sys, "frozen", False):
                                    path_value = _packaged_database(
                                        path_value, beside_app, config_path)
                                else:
                                    # Absolute and same-OS: is it on THIS computer?
                                    path_value = _database_on_this_computer(
                                        path_value, beside_app, config_path)
                                value = path_value
                            setattr(config.database, key, value)

                if "processing" in data:
                    for key, value in data["processing"].items():
                        if hasattr(config.processing, key):
                            setattr(config.processing, key, value)

                if "ml" in data:
                    for key, value in data["ml"].items():
                        if hasattr(config.ml, key):
                            setattr(config.ml, key, value)
                    # An unknown preset is a KeyError deep in the drift
                    # threshold math (target_fp_for_tier), which would surface
                    # as a training crash rather than a bad setting. A config
                    # file is hand-editable, so validate here instead.
                    if config.ml.drift_sensitivity not in DRIFT_SENSITIVITY_PRESETS:
                        logger.warning(
                            "Unknown ml.drift_sensitivity %r in %s; using 'standard'",
                            config.ml.drift_sensitivity, config_path,
                        )
                        config.ml.drift_sensitivity = "standard"

                if "gui" in data:
                    for key, value in data["gui"].items():
                        if hasattr(config.gui, key):
                            setattr(config.gui, key, value)

                if "active_models" in data:
                    for key, value in data["active_models"].items():
                        if hasattr(config.active_models, key):
                            setattr(config.active_models, key, value)

                if "ingest" in data:
                    # Order is the contract; only str entries survive, so a
                    # hand-edited config that put a mapping here degrades to
                    # "no folders" (empty state) instead of crashing startup.
                    raw = (data["ingest"] or {}).get("folders") \
                        if isinstance(data["ingest"], dict) else None
                    if isinstance(raw, list):
                        config.ingest.folders = [
                            normalize_ingest_path(f) for f in raw
                            if isinstance(f, str) and normalize_ingest_path(f)
                        ]

                if "quality_logs" in data:
                    raw = (data["quality_logs"] or {}).get("paths") \
                        if isinstance(data["quality_logs"], dict) else None
                    if isinstance(raw, dict):
                        config.quality_logs.paths = {
                            k: v.strip() for k, v in raw.items()
                            if k in QUALITY_LOGS and isinstance(v, str) and v.strip()}

                if "export_path" in data:
                    config.export_path = data["export_path"]

                logger.info(f"Loaded config from {config_path}")

            except Exception as e:
                logger.warning(f"Failed to load config from {config_path}: {e}")

        return config

    def save(self, config_path: Optional[Path] = None) -> None:
        """Save configuration to YAML file in ./data/ folder."""
        if config_path is None:
            # Config in data folder - truly self-contained deployment
            config_path = get_app_directory() / "data" / "config.yaml"

        config_path.parent.mkdir(parents=True, exist_ok=True)

        # A path inside the app folder is written RELATIVE, forward-slashed,
        # so it means the same thing after data/ is carried to the other OS
        # (an absolute path resolved here, e.g. `C:\dev\...`, is meaningless
        # -- or worse, silently valid as a junk relative name -- there). A
        # path the user deliberately keeps outside the app folder is written
        # as-is; they set it again on the other machine.
        db_path = Path(self.database.path)
        try:
            db_path_str = db_path.resolve().relative_to(
                get_app_directory().resolve()).as_posix()
        except ValueError:
            db_path_str = str(db_path)

        data = {
            "database": {
                "path": db_path_str,
                "echo": self.database.echo,
            },
            "processing": {
                "batch_size": self.processing.batch_size,
                "incremental": self.processing.incremental,
                "generate_plots": self.processing.generate_plots,
                "save_to_database": self.processing.save_to_database,
                "turbo_mode_threshold": self.processing.turbo_mode_threshold,
            },
            "ml": {
                "enabled": self.ml.enabled,
                "use_threshold_optimizer": self.ml.use_threshold_optimizer,
                "use_drift_detector": self.ml.use_drift_detector,
                "min_samples_for_training": self.ml.min_samples_for_training,
                # Omitting this dropped the user's drift preset on every save:
                # load() applies whatever keys it finds, so a key save() never
                # writes silently reverts to the dataclass default.
                "drift_sensitivity": self.ml.drift_sensitivity,
            },
            "gui": {
                "theme": self.gui.theme,
                "window_width": self.gui.window_width,
                "window_height": self.gui.window_height,
                "remember_last_directory": self.gui.remember_last_directory,
                "last_directory": self.gui.last_directory,
            },
            "active_models": {
                "mps_models": self.active_models.mps_models,
                "recent_days": self.active_models.recent_days,
                "model_prices": self.active_models.model_prices,
                "cost_ratio": self.active_models.cost_ratio,
                "enable_unit_yield_view": self.active_models.enable_unit_yield_view,
                "pinned_models": self.active_models.pinned_models,
                "backlog_models": self.active_models.backlog_models,
                "backlog_open_qty": self.active_models.backlog_open_qty,
                "backlog_source": self.active_models.backlog_source,
            },
            "ingest": {
                "folders": list(self.ingest.folders),
            },
            "quality_logs": {
                "paths": {k: v for k, v in self.quality_logs.paths.items() if k in QUALITY_LOGS and v},
            },
            "export_path": self.export_path,
        }

        # Atomic save: write to temp file, then os.replace() so a crash
        # mid-write never corrupts the config file.
        import tempfile
        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=config_path.parent, suffix=".tmp", prefix=".config_"
        )
        try:
            with os.fdopen(tmp_fd, "w") as f:
                yaml.dump(data, f, default_flow_style=False)
            os.replace(tmp_path, config_path)
        except Exception:
            # Clean up temp file on failure
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        logger.info(f"Saved config to {config_path}")


# Singleton config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global config instance."""
    global _config
    if _config is None:
        _config = Config.load()
    return _config


def reload_config(config_path: Optional[Path] = None) -> Config:
    """Reload configuration from file."""
    global _config
    _config = Config.load(config_path)
    return _config
