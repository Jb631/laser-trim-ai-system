"""
SQLAlchemy database models for Laser Trim Analyzer v3.

Reused from v2 - the database schema is well-designed and production-ready.
v3 uses the same database schema for backwards compatibility.

Tables:
- AnalysisResult: File-level analysis results
- TrackResult: Track-level measurements
- QAAlert: Quality assurance alerts
- ProcessedFile: Incremental processing tracking
"""

from datetime import datetime, timezone
from typing import Optional, List
from enum import Enum as PyEnum


def utc_now() -> datetime:
    """Return current UTC time in timezone-aware format.

    Replacement for deprecated utc_now().
    """
    return datetime.now(timezone.utc)

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Boolean,
    DateTime, Text, ForeignKey, Index, UniqueConstraint,
    Enum, JSON, CheckConstraint, event, TypeDecorator
)
from sqlalchemy.orm import DeclarativeBase, relationship, Session, validates
from sqlalchemy.sql import func
import json as json_lib

# A `processed_files.file_hash` starting with this is a per-path SKIP MARKER,
# not a content hash: the file was offered, found permanently unreadable (or
# a duplicate), and recorded so the scan stops re-offering it. The value is
# this prefix + 59 hex chars = exactly 64, satisfying check_pf_hash_length,
# and the non-hex prefix guarantees it can never equal a real SHA-256 — so
# markers stay invisible to every content-keyed query in the app.
SKIP_MARKER_PREFIX = "skip:"

# A marker whose `error_message` starts with this was written because the file
# COULD NOT BE READ (2026-09-17) — as opposed to the ones written because the
# file is not test data, or is a duplicate of a record already stored. Only
# these are cleared by Settings → "Retry unreadable files", which is what a
# parser upgrade needs and what the 8,114 non-trim markers must survive.
#
# It has to be a positive tag rather than "error_message IS NOT NULL": every
# marker carries a reason, because `mark_file_skipped` records the file's real
# content hash in that column, and the duplicate markers say "same content as
# final_test_results id N". NOT NULL would clear all of them.
UNREADABLE_PREFIX = "unreadable: "


class SafeJSON(TypeDecorator):
    """A JSON type that safely handles empty strings and None values."""

    impl = JSON
    # Disable query caching for this type — SafeJSON stores mutable default
    # values (none_as) that are unhashable, causing "unhashable type: list"
    # errors when SQLAlchemy tries to build cache keys.
    cache_ok = False

    def __init__(self, none_as=None):
        """Initialize with default value for None."""
        super().__init__()
        self.none_as = none_as if none_as is not None else []

    def _get_none_value(self):
        """Return a fresh copy of the none_as default value."""
        if isinstance(self.none_as, list):
            return list(self.none_as)
        if isinstance(self.none_as, dict):
            return dict(self.none_as)
        return self.none_as

    def process_bind_param(self, value, dialect):
        """Process value before saving to database."""
        if value is None or (isinstance(value, list) and len(value) == 0):
            return None
        # Ensure we're saving valid JSON
        try:
            # Test serialization
            json_lib.dumps(value)
            return value
        except (TypeError, ValueError):
            # Log error and return None to avoid corruption
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Cannot serialize value to JSON: {type(value)}, returning None")
            return None

    def process_result_value(self, value, dialect):
        """Process value when loading from database with robust error handling."""
        import logging
        logger = logging.getLogger(__name__)

        # Handle various edge cases
        if value is None:
            return self._get_none_value()

        if isinstance(value, str):
            # Handle empty strings and common empty JSON representations
            if value in ('', '[]', '{}', 'null', 'NULL', 'None'):
                return self._get_none_value()
                
            # Try to parse JSON
            try:
                # Strip whitespace
                value = value.strip()
                if not value:
                    return self._get_none_value()

                parsed = json_lib.loads(value)

                # Ensure it's the expected type
                if isinstance(self.none_as, list) and not isinstance(parsed, list):
                    logger.warning(f"Expected list but got {type(parsed)}, converting to list")
                    if isinstance(parsed, dict):
                        return [parsed]  # Wrap dict in list
                    else:
                        return self._get_none_value()

                return parsed

            except json_lib.JSONDecodeError as e:
                logger.error(f"JSON parse error: {e}, value: {value[:100]}...")
                return self._get_none_value()
            except ValueError as e:
                logger.error(f"Value error parsing JSON: {e}, value: {value[:100]}...")
                return self._get_none_value()
            except Exception as e:
                logger.error(f"Unexpected error parsing JSON: {e}, value type: {type(value)}")
                return self._get_none_value()

        # If already parsed (list, dict, etc.), return as is
        if isinstance(value, (list, dict)):
            return value

        # Unknown type, log and return default
        logger.warning(f"Unexpected type for JSON field: {type(value)}, returning default")
        return self._get_none_value()


# Create base class for all models (SQLAlchemy 2.0+ style)
class Base(DeclarativeBase):
    pass


class SystemType(PyEnum):
    """System types for potentiometer testing.

    C = third trim system (LTS3, 2026). B-format files distinguished by the
    LTS3 folder in their path. Stored as VARCHAR(1), no CHECK constraint —
    adding the value requires no migration.
    """
    A = "A"
    B = "B"
    C = "C"


class StatusType(PyEnum):
    """Processing status types.

    Persisted as the enum NAME (e.g. 'PASS', 'UNTRIMMED'), not the string
    value — that's SQLAlchemy's default for `Column(Enum(...))`. All
    server-side comparisons against this column must use `StatusType.X.name`
    or the bare string `'X'`, never `StatusType.X.value`.
    """
    PASS = "Pass"
    FAIL = "Fail"
    WARNING = "Warning"
    ERROR = "Error"
    PROCESSING_FAILED = "Processing Failed"
    # Test-sweep file with no laser-trim runs; sigma/linearity undefined.
    UNTRIMMED = "Untrimmed"


class RiskCategory(PyEnum):
    """Risk categories for failure prediction."""
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    UNKNOWN = "Unknown"


class AlertType(PyEnum):
    """Types of QA alerts."""
    CARBON_SCREEN = "Carbon Screen Check"
    HIGH_RISK = "High Risk Unit"
    DRIFT_DETECTED = "Manufacturing Drift"
    THRESHOLD_EXCEEDED = "Threshold Exceeded"
    MAINTENANCE_REQUIRED = "Maintenance Required"
    SIGMA_FAIL = "Sigma Validation Failed"
    PROCESS_ERROR = "Process Error"


class AnalysisResult(Base):
    """
    File-level analysis results.

    This is the main table that stores information about each analyzed file.
    One file can have multiple tracks (for System A multi-track files).
    
    Production-ready with proper validation and constraints.
    """
    __tablename__ = 'analysis_results'

    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # File identification - required fields
    filename = Column(String(255), nullable=False)
    file_path = Column(Text)
    file_date = Column(DateTime)
    file_hash = Column(String(64))  # SHA256 hash for deduplication

    # Basic properties - required for production
    model = Column(String(50), nullable=False)
    serial = Column(String(100), nullable=False)
    system = Column(Enum(SystemType), nullable=False)
    has_multi_tracks = Column(Boolean, default=False, nullable=False)

    # Unit-level yield identifier. Format: "<model>/<shop>/<YYYY-MM-DD>".
    # Computed at write time from model/serial/file_date. NULL when serial
    # has no leading digits (TEST, x, etc.) — those rows are excluded from
    # unit-yield queries by design.
    unit_id = Column(String(80), nullable=True)

    # Overall results - required
    overall_status = Column(Enum(StatusType), nullable=False)
    processing_time = Column(Float)  # seconds

    # Why overall_status is ERROR (NULL otherwise). Set by the processor from
    # the ERROR tracks' own linearity_spec_warning/anomaly_reason, or the
    # file-level error message when there were no tracks at all (2026-09-23:
    # none of the 237 ERROR rows on the rebuild could say why). The 234 rows
    # written before this column existed are explained on read instead, via
    # COALESCE(error_reason, track_results.linearity_spec_warning,
    # track_results.anomaly_reason) -- see gui/v6/pages/model_page.py.
    error_reason = Column(Text, nullable=True)

    # Analysis metadata
    timestamp = Column(DateTime, default=utc_now, nullable=False)  # Always store in UTC
    output_dir = Column(Text)
    software_version = Column(String(20))
    operator = Column(String(100))

    # Configuration used
    sigma_scaling_factor = Column(Float)
    filter_cutoff_frequency = Column(Float)

    # Data quality flags — set during ingest validation
    # 'good' = all checks passed, 'suspect' = one or more issues found
    data_quality = Column(String(20), default='good')
    data_quality_issues = Column(Text)  # Comma-separated list of issues

    # Relationships with proper cascade for production
    tracks = relationship(
        "TrackResult", 
        back_populates="analysis", 
        cascade="all, delete-orphan",
        lazy="select"  # Explicit loading strategy
    )
    qa_alerts = relationship(
        "QAAlert", 
        back_populates="analysis", 
        cascade="all, delete-orphan",
        lazy="select"
    )

    # Production-ready indexes for performance
    __table_args__ = (
        Index('idx_filename_date', 'filename', 'file_date'),
        Index('idx_file_date', 'file_date'),  # Standalone for date-range queries
        Index('idx_model_serial', 'model', 'serial'),
        Index('idx_model_serial_date', 'model', 'serial', 'file_date'),
        Index('idx_timestamp', 'timestamp'),
        Index('idx_status', 'overall_status'),
        Index('idx_system', 'system'),
        Index('idx_status_timestamp', 'overall_status', 'timestamp'),  # Dashboard queries
        Index('idx_model_status', 'model', 'overall_status'),  # Model statistics queries
        Index('idx_unit_id', 'unit_id'),  # unit-yield-trend lookups
        # Prevent duplicate processing of same file on same date
        UniqueConstraint('filename', 'file_date', 'model', 'serial', name='uq_file_analysis'),
        # Data validation constraints
        CheckConstraint("LENGTH(TRIM(filename)) > 0", name='check_filename_not_empty'),
        CheckConstraint("LENGTH(TRIM(model)) > 0", name='check_model_not_empty'),
        CheckConstraint("LENGTH(TRIM(serial)) > 0", name='check_serial_not_empty'),
        CheckConstraint("processing_time >= 0", name='check_processing_time_positive'),
    )

    @validates('filename')
    def validate_filename(self, key, filename):
        """Validate filename is not empty."""
        if not filename or not filename.strip():
            raise ValueError("Filename cannot be empty")
        return filename.strip()

    @validates('model')
    def validate_model(self, key, model):
        """Validate model is not empty."""
        if not model or not model.strip():
            raise ValueError("Model cannot be empty")
        return model.strip()

    @validates('serial')
    def validate_serial(self, key, serial):
        """Validate serial is not empty."""
        if not serial or not serial.strip():
            raise ValueError("Serial cannot be empty")
        return serial.strip()

    @validates('processing_time')
    def validate_processing_time(self, key, processing_time):
        """Validate processing time is non-negative."""
        if processing_time is not None and processing_time < 0:
            raise ValueError("Processing time cannot be negative")
        return processing_time

    @validates('overall_status')
    def validate_overall_status(self, key, overall_status):
        """Validate overall_status is a valid enum value."""
        if overall_status is None:
            # Default to ERROR if not specified
            return StatusType.ERROR
        if isinstance(overall_status, str):
            # Handle empty strings or invalid values
            if not overall_status or overall_status.strip() == '':
                return StatusType.ERROR
            # Try to convert string to enum
            try:
                return StatusType(overall_status)
            except ValueError:
                try:
                    return StatusType[overall_status]  # Try NAME lookup (e.g., "PASS")
                except KeyError:
                    return StatusType.ERROR
        return overall_status

    def __repr__(self):
        return f"<AnalysisResult(id={self.id}, filename='{self.filename}', model='{self.model}', serial='{self.serial}')>"


class TrackResult(Base):
    """
    Track-level results.

    Each track represents one potentiometer element (TRK1, TRK2 for System A).
    System B files have a single 'default' track.
    
    Production-ready with comprehensive validation.
    """
    __tablename__ = 'track_results'

    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # Foreign key to analysis - required
    analysis_id = Column(Integer, ForeignKey('analysis_results.id'), nullable=False)

    # Track identification - required
    track_id = Column(String(20), nullable=False)  # 'TRK1', 'TRK2', or 'default'
    status = Column(Enum(StatusType), nullable=False)

    # Core measurements. Sigma is nullable so untrimmed-only tracks (status=UNTRIMMED)
    # can be persisted with sigma metrics absent. SQLite CHECK constraints below
    # treat NULL as passing.
    travel_length = Column(Float)
    linearity_spec = Column(Float)
    sigma_gradient = Column(Float, nullable=True)
    untrimmed_sigma_gradient = Column(Float, nullable=True)
    sigma_threshold = Column(Float, nullable=True)
    sigma_pass = Column(Boolean, nullable=True)

    # Unit properties
    unit_length = Column(Float)
    untrimmed_resistance = Column(Float)
    trimmed_resistance = Column(Float)
    resistance_change = Column(Float)
    resistance_change_percent = Column(Float)
    measured_electrical_angle = Column(Float)  # From trim sheet metadata cell

    # Linearity analysis
    optimal_offset = Column(Float)
    final_linearity_error_raw = Column(Float)
    final_linearity_error_shifted = Column(Float)
    linearity_pass = Column(Boolean)
    linearity_fail_points = Column(Integer)
    # Non-NULL when the source file's limit columns were not a usable spec
    # band. linearity_pass is NULL (indeterminate) on these rows by design.
    linearity_spec_warning = Column(Text)

    # Spec-aware optimization (Phase 2)
    optimal_slope = Column(Float, default=0.0)  # Theory rotation factor k (0.0 = no rotation)
    station_compensation = Column(Float)
    linearity_type = Column(String(30))
    raw_linearity_error = Column(Float)
    optimized_linearity_error = Column(Float)
    raw_fail_points = Column(Integer)

    # Advanced analytics
    max_deviation = Column(Float)
    max_deviation_position = Column(Float)
    deviation_uniformity = Column(Float)

    # Failure margin metrics
    max_violation = Column(Float)     # Max spec exceedance (absolute)
    avg_violation = Column(Float)     # Average violation across fail points
    margin_to_spec = Column(Float)    # Closest margin to spec (% of spec width, passing tracks)

    # Trim effectiveness
    trim_improvement_percent = Column(Float)
    untrimmed_rms_error = Column(Float)
    untrimmed_error_max = Column(Float)
    trimmed_rms_error = Column(Float)
    max_error_reduction_percent = Column(Float)

    # Per-unit composite trim-risk score in [0,1] from the per-model logistic.
    # Watched at the group level for upstream drift (2026-06-01 composite plan).
    composite_trim_risk_score = Column(Float, nullable=True)

    # Raw data for detailed analysis and comparison
    position_data = Column(SafeJSON, nullable=True)  # Array of position values
    error_data = Column(SafeJSON, nullable=True)     # Array of error values
    theory_data = Column(SafeJSON, nullable=True)    # Array of theoretical output values
    test_volts = Column(Float, nullable=True)        # Reference voltage (for slope bounds)
    upper_limits = Column(SafeJSON, nullable=True)   # Array of upper spec limits (position-dependent)
    lower_limits = Column(SafeJSON, nullable=True)   # Array of lower spec limits (position-dependent)
    untrimmed_positions = Column(SafeJSON, nullable=True)  # Array of untrimmed position values
    untrimmed_errors = Column(SafeJSON, nullable=True)     # Array of untrimmed error values
    
    # Zone analysis
    worst_zone = Column(Integer)
    worst_zone_position = Column(Float)
    zone_details = Column(SafeJSON)  # Detailed zone-by-zone results

    # Risk assessment
    failure_probability = Column(Float)
    risk_category = Column(Enum(RiskCategory))
    gradient_margin = Column(Float)

    # Anomaly detection (trim failures with linear slope pattern)
    is_anomaly = Column(Boolean, default=False)
    anomaly_reason = Column(Text)

    # Number of laser-trim passes the equipment ran (counted from file sheets).
    # 1 = single pass, 2+ = retrim needed. NULL for FT-derived rows.
    trim_pass_count = Column(Integer, nullable=True)

    # Dynamic range
    range_utilization_percent = Column(Float)
    minimum_margin = Column(Float)
    minimum_margin_position = Column(Float)
    margin_bias = Column(String(20))

    # Plot reference
    plot_path = Column(Text)

    # Relationships
    analysis = relationship("AnalysisResult", back_populates="tracks")

    # Production-ready indexes and constraints
    __table_args__ = (
        Index('idx_track_analysis', 'analysis_id', 'track_id'),
        Index('idx_track_sigma_gradient', 'sigma_gradient'),
        Index('idx_track_untrimmed_sigma_gradient', 'untrimmed_sigma_gradient'),
        Index('idx_track_untrimmed_error_max', 'untrimmed_error_max'),
        Index('idx_track_composite_trim_risk_score', 'composite_trim_risk_score'),
        Index('idx_track_sigma_pass', 'sigma_pass'),
        Index('idx_track_linearity_pass', 'linearity_pass'),
        Index('idx_track_risk_category', 'risk_category'),
        Index('idx_track_failure_probability', 'failure_probability'),
        Index('idx_track_status', 'status'),
        Index('idx_track_analysis_prob', 'analysis_id', 'failure_probability'),  # ML queries
        # Ensure unique track per analysis
        UniqueConstraint('analysis_id', 'track_id', name='uq_analysis_track'),
        # Data validation constraints for production
        CheckConstraint('sigma_gradient >= 0', name='check_sigma_gradient_positive'),
        CheckConstraint(
            'untrimmed_sigma_gradient >= 0 OR untrimmed_sigma_gradient IS NULL',
            name='check_untrimmed_sigma_gradient_non_negative',
        ),
        CheckConstraint('sigma_threshold > 0', name='check_sigma_threshold_positive'),
        CheckConstraint('failure_probability >= 0 AND failure_probability <= 1', name='check_probability_range'),
        CheckConstraint('travel_length >= 0', name='check_travel_length_positive'),
        CheckConstraint('unit_length >= 0', name='check_unit_length_positive'),
        CheckConstraint("LENGTH(TRIM(track_id)) > 0", name='check_track_id_not_empty'),
        CheckConstraint('linearity_fail_points >= 0', name='check_linearity_fail_points_positive'),
        CheckConstraint('worst_zone >= 0', name='check_worst_zone_positive'),
        CheckConstraint('range_utilization_percent >= 0 AND range_utilization_percent <= 100', name='check_range_utilization_percent'),
    )

    @validates('track_id')
    def validate_track_id(self, key, track_id):
        """Validate track_id is not empty."""
        if not track_id or not track_id.strip():
            raise ValueError("Track ID cannot be empty")
        return track_id.strip()

    @validates('sigma_gradient')
    def validate_sigma_gradient(self, key, sigma_gradient):
        """Validate sigma_gradient is non-negative."""
        if sigma_gradient is not None and sigma_gradient < 0:
            raise ValueError("Sigma gradient cannot be negative")
        return sigma_gradient

    @validates('untrimmed_sigma_gradient')
    def validate_untrimmed_sigma_gradient(self, key, untrimmed_sigma_gradient):
        """Validate untrimmed_sigma_gradient is non-negative when present."""
        if untrimmed_sigma_gradient is not None and untrimmed_sigma_gradient < 0:
            raise ValueError("untrimmed_sigma_gradient cannot be negative")
        return untrimmed_sigma_gradient

    @validates('sigma_threshold')
    def validate_sigma_threshold(self, key, sigma_threshold):
        """Validate sigma_threshold is positive."""
        if sigma_threshold is not None and sigma_threshold <= 0:
            raise ValueError("Sigma threshold must be positive")
        return sigma_threshold

    @validates('failure_probability')
    def validate_failure_probability(self, key, failure_probability):
        """Validate failure_probability is between 0 and 1."""
        if failure_probability is not None:
            if failure_probability < 0 or failure_probability > 1:
                raise ValueError("Failure probability must be between 0 and 1")
        return failure_probability

    @validates('travel_length')
    def validate_travel_length(self, key, travel_length):
        """Validate travel_length is non-negative."""
        if travel_length is not None and travel_length < 0:
            raise ValueError("Travel length must be non-negative")
        return travel_length

    @validates('unit_length')
    def validate_unit_length(self, key, unit_length):
        """Validate unit_length is non-negative."""
        if unit_length is not None and unit_length < 0:
            raise ValueError("Unit length must be non-negative")
        return unit_length

    @validates('linearity_fail_points')
    def validate_linearity_fail_points(self, key, linearity_fail_points):
        """Validate linearity_fail_points is non-negative."""
        if linearity_fail_points is not None and linearity_fail_points < 0:
            raise ValueError("Linearity fail points cannot be negative")
        return linearity_fail_points

    @validates('range_utilization_percent')
    def validate_range_utilization_percent(self, key, range_utilization_percent):
        """Validate range_utilization_percent is between 0 and 100."""
        if range_utilization_percent is not None:
            if range_utilization_percent < 0 or range_utilization_percent > 100:
                raise ValueError("Range utilization percent must be between 0 and 100")
        return range_utilization_percent

    @validates('status')
    def validate_status(self, key, status):
        """Validate status is a valid enum value."""
        if status is None:
            # Default to ERROR if not specified
            return StatusType.ERROR
        if isinstance(status, str):
            # Handle empty strings or invalid values
            if not status or status.strip() == '':
                return StatusType.ERROR
            # Try to convert string to enum
            try:
                return StatusType(status)
            except ValueError:
                try:
                    return StatusType[status]  # Try NAME lookup (e.g., "PASS")
                except KeyError:
                    return StatusType.ERROR
        return status
    
    @validates('risk_category')
    def validate_risk_category(self, key, risk_category):
        """Validate risk_category is a valid enum value."""
        if risk_category is None:
            # None is acceptable for risk_category
            return None
        if isinstance(risk_category, str):
            # Handle lowercase or mixed case strings
            risk_category_upper = risk_category.upper()
            if risk_category_upper in ['HIGH', 'MEDIUM', 'LOW', 'UNKNOWN']:
                return RiskCategory[risk_category_upper]
            # Default to UNKNOWN for invalid values
            return RiskCategory.UNKNOWN
        return risk_category

    def __repr__(self):
        return f"<TrackResult(id={self.id}, analysis_id={self.analysis_id}, track_id='{self.track_id}', status='{self.status}')>"


class TrimPass(Base):
    """One laser cut: the sweep measured after it, and the recipe that made it.

    The parser used to keep only the untrimmed sweep and the final one. This
    is everything in between — the record of what each cut actually did to
    the curve, which is what a cut-length model would learn from.
    """
    __tablename__ = 'trim_passes'

    id = Column(Integer, primary_key=True)
    track_result_id = Column(Integer, ForeignKey('track_results.id', ondelete='CASCADE'),
                             nullable=False)
    pass_index = Column(Integer, nullable=False)   # 1 = first cut; 0 is the untrimmed sweep
    sheet = Column(String(64))
    label = Column(String(64))

    positions = Column(SafeJSON, nullable=True)
    errors = Column(SafeJSON, nullable=True)
    upper_limits = Column(SafeJSON, nullable=True)
    lower_limits = Column(SafeJSON, nullable=True)

    # Per-POINT process data. System A only; NULL on B and C, which do not
    # record it. `cut_lengths` is the cut applied at each position — the
    # single most valuable column in these files.
    cut_lengths = Column(SafeJSON, nullable=True)
    trim_currents = Column(SafeJSON, nullable=True)
    pred_deltas = Column(SafeJSON, nullable=True)
    used_deltas = Column(SafeJSON, nullable=True)
    trim_target = Column(SafeJSON, nullable=True)
    # The value AT EACH POSITION before this cut (column M); `final_trim_value` below is
    # after it. Read by the parser since day one (core/trim_passes._A_PER_POINT) but not
    # given its own column until 2026-09-24 -- until then it fell into `recipe` below, mixed
    # with ~38 unrelated scalar settings. Existing rows (~83,000, NOT migrated at start-up --
    # see the migration comment in manager.py) still carry it there; read either form back
    # through `trim_passes.initial_trim_values(row.initial_trim_value, row.recipe)`, never
    # `row.initial_trim_value` alone. Like `increment_volts` below, "not captured" (laser 1,
    # whose sheets have no such column) is a real SQL NULL, never the JSON text 'null' that a
    # plain `None` through SafeJSON writes for its per-point siblings above -- see
    # _write_trim_passes.
    initial_trim_value = Column(SafeJSON, nullable=True)
    final_trim_value = Column(SafeJSON, nullable=True)

    # Laser 1 only (2026-09-24): its `TrimVolts N` sheet, one list per engaged
    # position of the output voltage after each laser increment -- the
    # position's response curve to being cut. List k belongs to
    # positions[increment_volts_first_row + k]; first_row is the file's
    # Points From Start when it names both Points From Start and End, else its
    # Initial Points Ignored (trim_passes.increment_volts_frame -- the ignored
    # count alone put 36 local passes one position off). `increment_volts_truncated` is true
    # when the sheet hit the .xls 256-column cap or is narrower than the
    # file's trim window, i.e. positions are missing. All three are SQL NULL
    # (never the JSON text 'null'; see _write_trim_passes) on laser 2/3, on
    # `Lin Error`, on a sheet with no reading, and on rows written before the
    # capture. Never named `trim_volts`: that is the Trim Parameters SETTING,
    # stored as `trim_voltage` below. The last reading is NOT this pass's
    # measured value at that position (live reading vs the verification sweep).
    increment_volts = Column(SafeJSON, nullable=True)
    increment_volts_first_row = Column(Integer)
    increment_volts_truncated = Column(Boolean)

    # Per-PASS recipe, from the Trim Parameters sheet.
    laser_cut_length = Column(Float)
    laser_speed_high = Column(Float)
    laser_speed_low = Column(Float)
    trim_voltage = Column(Float)
    trim_upper_tolerance = Column(Float)
    trim_lower_tolerance = Column(Float)
    recipe = Column(SafeJSON, nullable=True)       # everything else from the sheet

    created_date = Column(DateTime, default=utc_now, nullable=False)

    __table_args__ = (
        Index('idx_trimpass_track', 'track_result_id'),
        Index('idx_trimpass_track_idx', 'track_result_id', 'pass_index', unique=True),
    )


class TrimSetup(Base):
    """The laser parameter block for one analysed file.

    Promoted columns are the ones the engine queries across models and over
    time; `parameters` keeps the whole block so nothing is lost to a schema
    decision made today.
    """
    __tablename__ = 'trim_setup'

    id = Column(Integer, primary_key=True)
    analysis_id = Column(Integer, ForeignKey('analysis_results.id', ondelete='CASCADE'),
                         nullable=False, unique=True)

    initial_resistance_low = Column(Float)
    initial_resistance_high = Column(Float)
    final_resistance_low = Column(Float)
    final_resistance_high = Column(Float)
    theoretical_resistance = Column(Float)
    test_voltage = Column(Float)
    laser_power = Column(Float)
    indexing_method = Column(String(32))
    points_ignored_start = Column(Integer)
    points_ignored_end = Column(Integer)

    parameters = Column(SafeJSON, nullable=True)

    # Track 2's own setup block, System A two-track files only (2026-09-24).
    # `parameters`/the PROMOTED columns above are always Track 1's -- one
    # `trim_setup` row stays one per analysis (`analysis_id` is UNIQUE), so a
    # second track's block cannot get its own promoted columns without a
    # table rebuild. Column C of the 'Track Parameters' sheet, normalised the
    # same way as `parameters` (`trim_setup.read_track2_keyvalue`, same
    # `read_keyvalue`, value_col=2), stored only when that column is judged a
    # real Track 2 block -- NULL (a real SQL NULL, never the JSON text
    # 'null'; see _write_trim_setup) on every single-track file. Read by
    # `findings/data.py::load_model_tracks` for a track whose track_id is
    # 'TRK2'; use `core.trim_setup.resistance_limits` to pull the four
    # PROMOTED resistance fields out of it rather than re-typing PROMOTED's
    # alias precedence. No back-fill: existing two-track analyses (34 models,
    # judged against Track 1's limits) get this only when reprocessed.
    track2_parameters = Column(SafeJSON, nullable=True)

    created_date = Column(DateTime, default=utc_now, nullable=False)

    __table_args__ = (
        Index('idx_trimsetup_analysis', 'analysis_id'),
        Index('idx_trimsetup_initial_low', 'initial_resistance_low'),
    )


class ProcessFinding(Base):
    """One cached process finding (see laser_trim_analyzer/findings). Recomputed
    per model after an ingest; the screens only ever read this table."""
    __tablename__ = 'process_findings'

    id = Column(Integer, primary_key=True)
    model = Column(String(64), nullable=False, index=True)
    analyzer = Column(String(48), nullable=False)
    category = Column(String(64), nullable=False)
    lever = Column(String(32), nullable=False)
    title = Column(Text, nullable=False)
    summary = Column(Text, nullable=False)
    expected_gain_points = Column(Float)        # NULL = the analyzer could not state a gain honestly
    units_per_year = Column(Float)              # the ranking key: TRACKS a year the gain is worth,
                                                # over the population it was measured on (the column
                                                # name predates the correction of 2026-09-20)
    annual_volume = Column(Integer, default=0)
    n_units = Column(Integer, default=0)
    payload = Column(SafeJSON)                  # Finding.to_dict(), evidence included
    computed_at = Column(DateTime, nullable=False)


class ModelProcessFacts(Base):
    """Per-model measured facts shown above the findings, finding or no finding."""
    __tablename__ = 'model_process_facts'

    model = Column(String(64), primary_key=True)
    facts = Column(SafeJSON)
    computed_at = Column(DateTime, nullable=False)


class QualityLogRow(Base):
    """One row of one of the quality logs James keeps beside the test files (core/quality_logs):
    inspection reports, returns, element turnback, MRB. A log's rows are REPLACED whole each time
    its file is read again. Only what a loss count needs is kept -- never a customer, a vendor, an
    inspector, a PO number or a price."""
    __tablename__ = 'quality_log_rows'

    id = Column(Integer, primary_key=True)
    log = Column(String(16), nullable=False, index=True)        # inspection | returns | turnback | mrb
    ref = Column(String(64))                                    # the log's own number (IR #, RA #)
    day = Column(DateTime, index=True)
    model_raw = Column(String(128))                             # as the log writes it
    model = Column(String(64), index=True)                      # the model it is counted under
    station = Column(String(24), nullable=False, index=True)
    checked = Column(Integer)
    lost = Column(Integer)
    category = Column(String(128))                              # defect category / element type
    cause = Column(Text)                                        # root cause / summary cause / condition
    disposition = Column(String(64))
    status = Column(String(64))
    counted = Column(Boolean, nullable=False, default=True)
    why_not = Column(String(64))                                # why a row is not counted, in words


class QualityLogFile(Base):
    """Which file each quality log was last read from, when, what came of it -- and the last
    failure to read it, which the Settings row shows (a failure never reads as "no rows")."""
    __tablename__ = 'quality_log_files'

    log = Column(String(16), primary_key=True)
    path = Column(Text, nullable=False)
    size = Column(Integer)
    mtime = Column(Float)
    sheet = Column(String(64))
    rows = Column(Integer, default=0)
    counted = Column(Integer, default=0)
    left_out = Column(SafeJSON)                                 # {why not: rows}
    read_at = Column(DateTime)
    error = Column(Text)
    error_at = Column(DateTime)


class QAAlert(Base):
    """
    Quality assurance alerts and maintenance notifications.

    Tracks important events that require QA attention.
    Production-ready with proper validation and tracking.
    """
    __tablename__ = 'qa_alerts'

    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # Foreign key to analysis - required
    analysis_id = Column(Integer, ForeignKey('analysis_results.id'), nullable=False)

    # Alert details - required for production
    alert_type = Column(Enum(AlertType), nullable=False)
    severity = Column(String(20), nullable=False)  # 'Critical', 'High', 'Medium', 'Low'
    created_date = Column(DateTime, default=utc_now, nullable=False)

    # Alert specifics
    track_id = Column(String(20))  # Which track triggered the alert
    metric_name = Column(String(50))  # e.g., 'sigma_gradient'
    metric_value = Column(Float)
    threshold_value = Column(Float)

    # Alert message and details - required
    message = Column(Text, nullable=False)
    details = Column(JSON)  # Additional context

    # Resolution tracking for production workflow
    acknowledged = Column(Boolean, default=False, nullable=False)
    acknowledged_by = Column(String(100))
    acknowledged_date = Column(DateTime)
    resolved = Column(Boolean, default=False, nullable=False)
    resolved_by = Column(String(100))
    resolved_date = Column(DateTime)
    resolution_notes = Column(Text)

    # Relationships
    analysis = relationship("AnalysisResult", back_populates="qa_alerts")

    # Production-ready indexes and constraints
    __table_args__ = (
        Index('idx_alert_type_date', 'alert_type', 'created_date'),
        Index('idx_alert_severity', 'severity'),
        Index('idx_alert_resolved', 'resolved'),
        Index('idx_alert_acknowledged', 'acknowledged'),
        Index('idx_alert_analysis', 'analysis_id'),
        Index('idx_alert_unresolved', 'resolved', 'severity', 'created_date'),
        # Data validation constraints
        CheckConstraint("LENGTH(TRIM(message)) > 0", name='check_alert_message_not_empty'),
        CheckConstraint("severity IN ('Critical', 'High', 'Medium', 'Low')", name='check_severity_valid'),
        CheckConstraint("acknowledged_date IS NULL OR acknowledged = TRUE", name='check_acknowledged_consistency'),
        CheckConstraint("resolved_date IS NULL OR resolved = TRUE", name='check_resolved_consistency'),
        CheckConstraint("resolved_date IS NULL OR acknowledged = TRUE", name='check_resolved_requires_acknowledged'),
    )

    @validates('message')
    def validate_message(self, key, message):
        """Validate message is not empty."""
        if not message or not message.strip():
            raise ValueError("Alert message cannot be empty")
        return message.strip()

    @validates('severity')
    def validate_severity(self, key, severity):
        """Validate severity is valid."""
        if severity is not None:
            valid_severities = ['Critical', 'High', 'Medium', 'Low']
            if severity not in valid_severities:
                raise ValueError(f"Severity must be one of: {valid_severities}")
        return severity

    @validates('acknowledged')
    def validate_acknowledged(self, key, acknowledged):
        """Validate acknowledged consistency."""
        if acknowledged and not self.acknowledged_date:
            # This will be set by the application logic
            pass
        return acknowledged

    @validates('resolved')
    def validate_resolved(self, key, resolved):
        """Validate resolved consistency."""
        if resolved and not self.acknowledged:
            raise ValueError("Alert must be acknowledged before it can be resolved")
        return resolved

    def __repr__(self):
        return f"<QAAlert(id={self.id}, analysis_id={self.analysis_id}, type='{self.alert_type}', severity='{self.severity}', resolved={self.resolved})>"


# Event listeners for production data integrity
@event.listens_for(QAAlert, 'before_update')
def update_alert_timestamps(mapper, connection, target):
    """Update timestamps when alert status changes."""
    if target.acknowledged and not target.acknowledged_date:
        target.acknowledged_date = utc_now()
    if target.resolved and not target.resolved_date:
        target.resolved_date = utc_now()


class ProcessedFile(Base):
    """
    Tracks files that have been processed to enable incremental processing.

    This table allows the system to skip already-processed files, resulting in
    10x faster processing for daily incremental updates (100 new files vs 1000 total).

    Production-ready with proper validation, indexes, and duplicate detection.

    Related: ADR-002 (Incremental Processing via Database Tracking)
    Phase: 1, Day 2 (Refactoring)
    """
    __tablename__ = 'processed_files'

    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # File identification - required fields
    filename = Column(String(255), nullable=False)
    file_path = Column(Text, nullable=False)
    file_hash = Column(String(64), nullable=False)  # SHA-256 hash for duplicate detection

    # File metadata
    file_size = Column(Integer)  # File size in bytes
    file_modified_date = Column(DateTime)  # Original file modification date

    # Processing metadata
    processed_date = Column(DateTime, default=utc_now, nullable=False)
    processing_time_ms = Column(Integer)  # How long processing took in milliseconds
    software_version = Column(String(20))  # Version that processed the file

    # Processing result summary (for quick filtering without joining analysis_results)
    success = Column(Boolean, default=True, nullable=False)
    error_message = Column(Text)  # Only populated if success=False

    # Link to analysis result (optional - for files that created analysis records)
    analysis_id = Column(Integer, ForeignKey('analysis_results.id', ondelete='SET NULL'), nullable=True)

    # Production-ready indexes for performance
    __table_args__ = (
        # Fast lookups by filename (most common query)
        Index('idx_processed_filename', 'filename'),
        # Fast duplicate detection by hash
        Index('idx_processed_hash', 'file_hash'),
        # Fast path lookups
        Index('idx_processed_path', 'file_path'),
        # Combined index for common query pattern
        Index('idx_processed_filename_hash', 'filename', 'file_hash'),
        # Date-based filtering
        Index('idx_processed_date', 'processed_date'),
        # Success filtering
        Index('idx_processed_success', 'success'),
        # Unique constraint: same file (by hash) should only be processed once
        UniqueConstraint('file_hash', name='uq_processed_file_hash'),
        # Data validation constraints
        CheckConstraint("LENGTH(TRIM(filename)) > 0", name='check_pf_filename_not_empty'),
        CheckConstraint("LENGTH(TRIM(file_path)) > 0", name='check_pf_file_path_not_empty'),
        CheckConstraint("LENGTH(file_hash) = 64", name='check_pf_hash_length'),
        CheckConstraint('file_size >= 0 OR file_size IS NULL', name='check_pf_file_size_positive'),
        CheckConstraint('processing_time_ms >= 0 OR processing_time_ms IS NULL', name='check_pf_processing_time_positive'),
    )

    # Relationship to analysis result
    analysis = relationship("AnalysisResult", backref="processed_file_record", foreign_keys=[analysis_id])

    @validates('filename')
    def validate_filename(self, key, filename):
        """Validate filename is not empty."""
        if not filename or not filename.strip():
            raise ValueError("Filename cannot be empty")
        return filename.strip()

    @validates('file_path')
    def validate_file_path(self, key, file_path):
        """Validate file_path is not empty."""
        if not file_path or not file_path.strip():
            raise ValueError("File path cannot be empty")
        return file_path.strip()

    @validates('file_hash')
    def validate_file_hash(self, key, file_hash):
        """Validate file_hash is a SHA-256 hash, or a per-path skip marker.

        Skip markers (2026-09-14) deliberately store a NON-hex value —
        `SKIP_MARKER_PREFIX` + 59 hex characters, still exactly 64 so the
        check_pf_hash_length constraint holds. The prefix is what keeps a
        marker from ever colliding with a real content hash, which is the
        whole point: UNIQUE(file_hash) then means "one marker per path"
        instead of "one marker per distinct content", and 832 empty files
        stop sharing the single row for the SHA-256 of b"".
        """
        if not file_hash or len(file_hash) != 64:
            raise ValueError("File hash must be a 64-character SHA-256 hash")
        if file_hash.startswith(SKIP_MARKER_PREFIX):
            return file_hash            # a marker, not a content hash
        # Validate it's hexadecimal
        try:
            int(file_hash, 16)
        except ValueError:
            raise ValueError("File hash must be a valid hexadecimal string")
        return file_hash.lower()  # Normalize to lowercase

    @validates('file_size')
    def validate_file_size(self, key, file_size):
        """Validate file_size is non-negative."""
        if file_size is not None and file_size < 0:
            raise ValueError("File size cannot be negative")
        return file_size

    @validates('processing_time_ms')
    def validate_processing_time_ms(self, key, processing_time_ms):
        """Validate processing_time_ms is non-negative."""
        if processing_time_ms is not None and processing_time_ms < 0:
            raise ValueError("Processing time cannot be negative")
        return processing_time_ms

    def __repr__(self):
        return f"<ProcessedFile(id={self.id}, filename='{self.filename}', hash='{self.file_hash[:8]}...', success={self.success})>"


# =============================================================================
# Final Test Tables - For post-assembly test data comparison with laser trim
# =============================================================================

class FinalTestResult(Base):
    """
    Final Test file-level results.

    Stores results from final test stand (post-assembly testing).
    Linked to AnalysisResult by model + serial + date proximity.

    Production-ready with proper validation and constraints.
    """
    __tablename__ = 'final_test_results'

    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # File identification - required fields
    filename = Column(String(255), nullable=False)
    file_path = Column(Text)
    file_hash = Column(String(64))  # SHA256 hash for deduplication
    file_date = Column(DateTime)  # From filename parsing
    # On-disk stat recorded at save time. Without these the incremental scan
    # had to HASH (fully read, over the share) every known FT file on every
    # scan — the 170k-file lockup. With them the check is pure in-memory.
    file_size = Column(Integer)
    file_modified_date = Column(DateTime)

    # Basic properties - required for production
    model = Column(String(50), nullable=False)
    serial = Column(String(100), nullable=False)
    system = Column(Enum(SystemType))  # May be None for final test

    # Test results
    test_date = Column(DateTime)  # Actual test timestamp from file
    overall_status = Column(Enum(StatusType), nullable=False)

    # Individual test results (stored for future use)
    #
    # linearity_pass IS THE DISPOSITION and it is the APP's grade: the
    # analyzer's per-point verdict on the corrected error trace, zero
    # tolerance. The three columns below are REFERENCE ONLY and never feed a
    # pass/fail rate, an escape/overkill classification, FOCUS or an ML label.
    linearity_pass = Column(Boolean)
    # What the sheet's own "Linearity Test:" cell said. NULL when the template
    # has no such cell (Format 2 / shop test) or it read "Not Tested".
    station_linearity_pass = Column(Boolean)
    # True when that cell disagrees with the sheet's OWN column-I flags — old
    # templates whose verdict formula covers a narrower range than the flag
    # column (8322-10 reads PASSED with 42 flags set). Neither is overridden.
    station_cell_flag_conflict = Column(Boolean)
    # How the graded window was established for this file: 'flags',
    # 'ignore_cells' or 'all_rows'. NULL means the row was graded BEFORE the
    # ignore-window fix (2026-09-13) and its verdict may include points the
    # station never graded — this is what count_legacy_ft_verdicts() counts.
    graded_window_source = Column(String(16))
    linearity_error = Column(Float)
    resistance_pass = Column(Boolean)
    resistance_value = Column(Float)
    resistance_tolerance = Column(Float)
    electrical_angle_pass = Column(Boolean)
    hysteresis_pass = Column(Boolean)
    phasing_pass = Column(Boolean)

    # Processing metadata
    timestamp = Column(DateTime, default=utc_now, nullable=False)
    processing_time = Column(Float)
    software_version = Column(String(20))

    # Link to matching trim result (auto-matched by model+serial+date)
    linked_trim_id = Column(Integer, ForeignKey('analysis_results.id', ondelete='SET NULL'))
    match_confidence = Column(Float)  # 0-1, how confident the match is
    days_since_trim = Column(Integer)  # Days between trim and final test
    match_method = Column(String(30))  # 'exact', 'fuzzy_serial', 'model_variant', or None

    # Relationships
    linked_trim = relationship("AnalysisResult", backref="final_test_results", foreign_keys=[linked_trim_id])
    tracks = relationship(
        "FinalTestTrack",
        back_populates="final_test",
        cascade="all, delete-orphan",
        lazy="select"
    )

    # Production-ready indexes for performance
    __table_args__ = (
        Index('idx_ft_filename_date', 'filename', 'file_date'),
        Index('idx_ft_model_serial', 'model', 'serial'),
        Index('idx_ft_model_serial_date', 'model', 'serial', 'file_date'),
        Index('idx_ft_timestamp', 'timestamp'),
        Index('idx_ft_status', 'overall_status'),
        Index('idx_ft_linked_trim', 'linked_trim_id'),
        Index('idx_ft_test_date', 'test_date'),
        # Standalone index on file_date - the Compare/Final Test page does
        # ORDER BY file_date DESC LIMIT 500 with no leading filter, which the
        # composite indexes can't satisfy. Without this the query has to
        # full-scan and sort, which is what made the page appear to "not load".
        Index('idx_ft_file_date', 'file_date'),
        # Prevent duplicate processing of same file
        UniqueConstraint('filename', 'file_date', 'model', 'serial', name='uq_final_test_file'),
        # Data validation constraints
        CheckConstraint("LENGTH(TRIM(filename)) > 0", name='check_ft_filename_not_empty'),
        CheckConstraint("LENGTH(TRIM(model)) > 0", name='check_ft_model_not_empty'),
        CheckConstraint("LENGTH(TRIM(serial)) > 0", name='check_ft_serial_not_empty'),
        CheckConstraint("processing_time >= 0", name='check_ft_processing_time_positive'),
        CheckConstraint("match_confidence >= 0 AND match_confidence <= 1", name='check_ft_match_confidence_range'),
        CheckConstraint("days_since_trim >= 0", name='check_ft_days_since_trim_positive'),
    )

    @validates('filename')
    def validate_filename(self, key, filename):
        """Validate filename is not empty."""
        if not filename or not filename.strip():
            raise ValueError("Filename cannot be empty")
        return filename.strip()

    @validates('model')
    def validate_model(self, key, model):
        """Validate model is not empty."""
        if not model or not model.strip():
            raise ValueError("Model cannot be empty")
        return model.strip()

    @validates('serial')
    def validate_serial(self, key, serial):
        """Validate serial is not empty."""
        if not serial or not serial.strip():
            raise ValueError("Serial cannot be empty")
        return serial.strip()

    @validates('match_confidence')
    def validate_match_confidence(self, key, match_confidence):
        """Validate match_confidence is between 0 and 1."""
        if match_confidence is not None:
            if match_confidence < 0 or match_confidence > 1:
                raise ValueError("Match confidence must be between 0 and 1")
        return match_confidence

    @validates('overall_status')
    def validate_overall_status(self, key, overall_status):
        """Validate overall_status is a valid enum value."""
        if overall_status is None:
            return StatusType.ERROR
        if isinstance(overall_status, str):
            if not overall_status or overall_status.strip() == '':
                return StatusType.ERROR
            try:
                return StatusType(overall_status)
            except ValueError:
                try:
                    return StatusType[overall_status]  # Try NAME lookup (e.g., "PASS")
                except KeyError:
                    return StatusType.ERROR
        return overall_status

    def __repr__(self):
        return f"<FinalTestResult(id={self.id}, filename='{self.filename}', model='{self.model}', serial='{self.serial}', linked_trim_id={self.linked_trim_id})>"


class FinalTestTrack(Base):
    """
    Final Test track-level data.

    Stores linearity measurements from final test for comparison with trim data.
    Similar to TrackResult but simpler - focused on linearity comparison.

    Production-ready with proper validation.
    """
    __tablename__ = 'final_test_tracks'

    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # Foreign key to final test result - required
    final_test_id = Column(Integer, ForeignKey('final_test_results.id'), nullable=False)

    # Track identification
    track_id = Column(String(20), nullable=False, default='default')
    status = Column(Enum(StatusType), nullable=False)

    # Core linearity data for comparison. linearity_pass is the APP's
    # corrected per-point grade — the disposition.
    linearity_spec = Column(Float)
    linearity_error = Column(Float)
    linearity_pass = Column(Boolean)
    linearity_fail_points = Column(Integer)

    # The station's own grading, kept as REFERENCE beside the app's.
    # station_flags is the sheet's column I aligned to position_data: 1 = the
    # station judged this point out of limits, 0 = in limits, null = the
    # station did not grade this point. graded_start/end bound the points the
    # app is allowed to grade; ignore_start/end are the file's declared
    # lead-in/run-out counts, kept for disclosure because they do not always
    # agree with the flags (8232-1 declares 6 and 6 but flags 5..49 of 57).
    station_flags = Column(SafeJSON, nullable=True)
    station_fail_points = Column(Integer, nullable=True)
    graded_start = Column(Integer, nullable=True)
    graded_end = Column(Integer, nullable=True)
    ignore_start = Column(Integer, nullable=True)
    ignore_end = Column(Integer, nullable=True)

    # Raw data for overlay chart (JSON arrays)
    position_data = Column(SafeJSON, nullable=True)  # Array of position values
    error_data = Column(SafeJSON, nullable=True)  # Array of error values
    theory_data = Column(SafeJSON, nullable=True)  # Array of theoretical output values
    electrical_angle_data = Column(SafeJSON, nullable=True)  # For alignment with trim data
    upper_limits = Column(SafeJSON, nullable=True)  # Spec limits
    lower_limits = Column(SafeJSON, nullable=True)

    # Additional metrics (for future use)
    max_deviation = Column(Float)
    max_deviation_position = Column(Float)

    # Spec-aware correction (populated when a model spec is found so FT charts
    # can draw a "corrected" overlay consistent with the trim chart).
    optimal_offset = Column(Float, nullable=True)
    optimal_slope = Column(Float, nullable=True, default=0.0)  # Theory rotation factor k
    linearity_type = Column(String(30), nullable=True)

    # Relationships
    final_test = relationship("FinalTestResult", back_populates="tracks")

    # Production-ready indexes and constraints
    __table_args__ = (
        Index('idx_ftt_final_test', 'final_test_id', 'track_id'),
        Index('idx_ftt_status', 'status'),
        Index('idx_ftt_linearity_pass', 'linearity_pass'),
        # Ensure unique track per final test
        UniqueConstraint('final_test_id', 'track_id', name='uq_final_test_track'),
        # Data validation constraints
        CheckConstraint("LENGTH(TRIM(track_id)) > 0", name='check_ftt_track_id_not_empty'),
        CheckConstraint('linearity_fail_points >= 0', name='check_ftt_linearity_fail_points_positive'),
    )

    @validates('track_id')
    def validate_track_id(self, key, track_id):
        """Validate track_id is not empty."""
        if not track_id or not track_id.strip():
            raise ValueError("Track ID cannot be empty")
        return track_id.strip()

    @validates('status')
    def validate_status(self, key, status):
        """Validate status is a valid enum value."""
        if status is None:
            return StatusType.ERROR
        if isinstance(status, str):
            if not status or status.strip() == '':
                return StatusType.ERROR
            try:
                return StatusType(status)
            except ValueError:
                try:
                    return StatusType[status]  # Try NAME lookup (e.g., "PASS")
                except KeyError:
                    return StatusType.ERROR
        return status

    def __repr__(self):
        return f"<FinalTestTrack(id={self.id}, final_test_id={self.final_test_id}, track_id='{self.track_id}', status='{self.status}')>"


# =============================================================================
# Per-Model ML State - Stores learned thresholds, baselines, and metrics
# =============================================================================

class ModelMLState(Base):
    """
    Per-model ML state and statistics.

    Stores learned parameters for each product model:
    - Threshold optimization results
    - Predictor training metrics
    - Profile statistics
    - Drift detection baselines

    Part of the per-model ML redesign.
    """
    __tablename__ = 'model_ml_state'

    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # Model identification - unique per model
    model = Column(String(50), unique=True, nullable=False)

    # Training metadata
    is_trained = Column(Boolean, default=False, nullable=False)
    training_date = Column(DateTime)
    training_samples = Column(Integer, default=0)
    trim_samples = Column(Integer, default=0)
    final_test_samples = Column(Integer, default=0)

    # Learned threshold
    sigma_threshold = Column(Float)
    threshold_confidence = Column(Float)
    threshold_method = Column(String(20))  # 'separation', 'percentile', 'weighted', 'fallback'
    n_pass = Column(Integer, default=0)
    n_fail = Column(Integer, default=0)

    # Threshold statistics
    pass_sigma_mean = Column(Float)
    pass_sigma_std = Column(Float)
    pass_sigma_max = Column(Float)
    fail_sigma_min = Column(Float)
    fail_sigma_mean = Column(Float)
    avg_fail_severity = Column(Float)

    # Predictor metrics
    predictor_trained = Column(Boolean, default=False)
    predictor_accuracy = Column(Float)
    predictor_precision = Column(Float)
    predictor_recall = Column(Float)
    predictor_f1 = Column(Float)
    predictor_auc = Column(Float)
    feature_importance = Column(JSON)  # Dict of feature name -> importance

    # Profile statistics
    sigma_mean = Column(Float)
    sigma_std = Column(Float)
    sigma_p5 = Column(Float)
    sigma_p50 = Column(Float)
    sigma_p95 = Column(Float)
    error_mean = Column(Float)
    error_std = Column(Float)
    pass_rate = Column(Float)
    fail_rate = Column(Float)
    linearity_pass_rate = Column(Float)
    avg_fail_points = Column(Float)
    track_correlation = Column(Float)
    spec_margin_percent = Column(Float)
    difficulty_score = Column(Float)
    quality_percentile = Column(Float)

    # Drift detection baselines
    drift_has_baseline = Column(Boolean, default=False)
    drift_baseline_mean = Column(Float)
    drift_baseline_std = Column(Float)
    drift_baseline_p5 = Column(Float)
    drift_baseline_p50 = Column(Float)
    drift_baseline_p95 = Column(Float)
    drift_baseline_samples = Column(Integer, default=0)
    drift_baseline_cutoff_date = Column(DateTime)  # Files older than this were used for baseline

    # CUSUM/EWMA state (for online detection)
    cusum_pos = Column(Float, default=0)
    cusum_neg = Column(Float, default=0)
    peak_cusum = Column(Float, default=0)  # Maximum CUSUM reached during detection
    ewma_value = Column(Float)
    is_drifting = Column(Boolean, default=False)
    drift_direction = Column(String(10))  # 'up', 'down', or NULL
    drift_start_date = Column(DateTime)
    samples_since_baseline = Column(Integer, default=0)
    consecutive_recovered = Column(Integer, default=0)

    # Common spec for this model
    linearity_spec = Column(Float)

    # Timestamps
    created_date = Column(DateTime, default=utc_now, nullable=False)
    updated_date = Column(DateTime, default=utc_now, onupdate=utc_now)

    # Production-ready indexes
    __table_args__ = (
        Index('idx_mlstate_model', 'model'),
        Index('idx_mlstate_trained', 'is_trained'),
        Index('idx_mlstate_drifting', 'is_drifting'),
        Index('idx_mlstate_training_date', 'training_date'),
        # Data validation constraints
        CheckConstraint("LENGTH(TRIM(model)) > 0", name='check_mlstate_model_not_empty'),
        CheckConstraint('threshold_confidence >= 0 AND threshold_confidence <= 1', name='check_mlstate_confidence_range'),
        CheckConstraint('predictor_accuracy >= 0 AND predictor_accuracy <= 1', name='check_mlstate_accuracy_range'),
        CheckConstraint('pass_rate >= 0 AND pass_rate <= 1', name='check_mlstate_pass_rate_range'),
        CheckConstraint('difficulty_score >= 0 AND difficulty_score <= 1', name='check_mlstate_difficulty_range'),
        CheckConstraint("drift_direction IN ('up', 'down') OR drift_direction IS NULL", name='check_mlstate_drift_direction'),
    )

    @validates('model')
    def validate_model(self, key, model):
        """Validate model is not empty."""
        if not model or not model.strip():
            raise ValueError("Model cannot be empty")
        return model.strip()

    @validates('threshold_confidence')
    def validate_threshold_confidence(self, key, confidence):
        """Validate threshold_confidence is between 0 and 1."""
        if confidence is not None:
            if confidence < 0 or confidence > 1:
                raise ValueError("Threshold confidence must be between 0 and 1")
        return confidence

    @validates('predictor_accuracy')
    def validate_predictor_accuracy(self, key, accuracy):
        """Validate predictor_accuracy is between 0 and 1."""
        if accuracy is not None:
            if accuracy < 0 or accuracy > 1:
                raise ValueError("Predictor accuracy must be between 0 and 1")
        return accuracy

    @validates('pass_rate')
    def validate_pass_rate(self, key, pass_rate):
        """Validate pass_rate is between 0 and 1."""
        if pass_rate is not None:
            if pass_rate < 0 or pass_rate > 1:
                raise ValueError("Pass rate must be between 0 and 1")
        return pass_rate

    @validates('drift_direction')
    def validate_drift_direction(self, key, direction):
        """Validate drift_direction is valid."""
        if direction is not None:
            valid = ['up', 'down']
            if direction not in valid:
                raise ValueError(f"Drift direction must be one of: {valid}")
        return direction

    def __repr__(self):
        return f"<ModelMLState(model='{self.model}', trained={self.is_trained}, threshold={self.sigma_threshold})>"


# =============================================================================
# Per-Model Per-Metric Drift State - Spec 2 (2026-05-30)
# =============================================================================

class ModelMetricState(Base):
    """
    Per-model per-metric drift detection state and learned thresholds.

    Spec 2 (2026-05-30): replaces the single-metric drift state held by
    the old ModelDriftDetector class.  One row per (model, metric) tuple.
    8 metrics watched per model: 7 trim + max_smoothness_value.

    Thresholds (h/L/z per tier) are recomputed in place whenever the
    sensitivity preset changes — they derive from baseline_std and the
    target FP rate for the (preset, tier) pair.
    """
    __tablename__ = 'model_metric_state'

    id = Column(Integer, primary_key=True, autoincrement=True)
    model = Column(String(50), nullable=False, index=True)
    metric = Column(String(50), nullable=False, index=True)

    # Baseline (learned during training)
    baseline_cutoff_date = Column(DateTime)
    baseline_mean = Column(Float)
    baseline_std = Column(Float)
    baseline_count = Column(Integer, nullable=False, default=0)
    is_trained = Column(Boolean, nullable=False, default=False)

    # Per-tier thresholds (derived from baseline_std + preset target FP rate)
    h_warning = Column(Float)
    h_drift = Column(Float)
    h_oc = Column(Float)
    L_warning = Column(Float)
    L_drift = Column(Float)
    L_oc = Column(Float)
    z_warning = Column(Float)
    z_drift = Column(Float)
    z_oc = Column(Float)

    # Live runtime state (updated on each new sample)
    ewma_state = Column(Float)
    cusum_pos = Column(Float, nullable=False, default=0.0)
    cusum_neg = Column(Float, nullable=False, default=0.0)
    last_updated = Column(DateTime)
    # High-water mark of the source-row id (track_results.id, or
    # smoothness_results.id for max_smoothness_value) consumed by training /
    # advance_drift_state. file_date alone can't be the marker: it has day
    # granularity, so same-day samples ingested after a run were skipped
    # forever by the `file_date > last_updated` filter. Autoincrement ids
    # always move forward on ingest. NULL = trained before this column
    # existed; advance falls back to the date filter once, then sets it.
    last_row_id = Column(Integer)
    # Last STEP_CHANGE_WINDOW sample values (JSON list). Without persisting
    # this, hydrated detectors woke with an empty window: the step-change
    # check could never trip at read time and the σ-shift tiebreaker was
    # always 0 (arbitrary worst-metric pick among same-tier metrics).
    recent_window = Column(SafeJSON, nullable=True)

    __table_args__ = (
        UniqueConstraint('model', 'metric', name='uq_model_metric_state'),
        Index('idx_model_metric_state_model_metric', 'model', 'metric'),
    )


# =============================================================================
# Model Specifications - Engineering specs for each model
# =============================================================================

class ModelSpec(Base):
    """Model engineering specifications — element type, linearity type, resistance, angle, etc."""
    __tablename__ = "model_specs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model = Column(String(50), unique=True, nullable=False, index=True)
    element_type = Column(String(30), nullable=True)
    product_class = Column(String(20), nullable=True)
    linearity_type = Column(String(30), nullable=True)
    linearity_spec_text = Column(String(100), nullable=True)
    linearity_spec_pct = Column(Float, nullable=True)
    total_resistance_min = Column(Float, nullable=True)
    total_resistance_max = Column(Float, nullable=True)
    electrical_angle = Column(Float, nullable=True)
    electrical_angle_tol = Column(Float, nullable=True)
    electrical_angle_unit = Column(String(10), nullable=True)
    # Qualifier for how electrical_angle_tol should be interpreted:
    #   'symmetric' -> ±tol around nominal (e.g. "351° ± 1°")
    #   'min'       -> nominal is a floor, part can be higher (e.g. "350° Min")
    #   'max'       -> nominal is a ceiling, part can be lower
    #   'range'     -> nominal is midpoint, tol is half-range (e.g. "89° - 91°")
    #   'bilateral' -> ±tol from center/zero (e.g. "±45°")
    #    NULL       -> no tolerance / unknown
    electrical_angle_tol_type = Column(String(12), nullable=True)
    output_smoothness = Column(String(50), nullable=True)
    # circuit_type is a legacy column — it was originally storing the Excel
    # "Open/Closed" values (visible vs enclosed element). Kept for backward
    # compatibility; new code should read/write open_closed instead.
    circuit_type = Column(String(10), nullable=True)
    # "Open" = visible resistive element, "Closed" = enclosed. Imported from
    # the Open/Closed column on the Model Reference sheet.
    open_closed = Column(String(10), nullable=True)
    # Pipe-separated alternate model numbers that should resolve to this spec.
    # Example: "2001621501 | 1621501-R1" so files labeled with either alias
    # pick up this row's linearity_type/spec/etc. Lookup is case-sensitive,
    # whitespace-trimmed, and accepts either 'model' or any token in 'aliases'.
    aliases = Column(Text, nullable=True)
    # JSON list of point indices/ranges to exclude from linearity fail counting
    # during TRIM file analysis.
    # Format: {"exclude": [0, 1, [48, 50]]}  — ints and [start, end] ranges.
    # Set via Specs page as human-friendly "0-1, 48-50" notation.
    exclude_points = Column(Text, nullable=True)
    # Same format as exclude_points but applied to FINAL TEST file analysis.
    # FT files often have different data point counts than trim files, so they
    # need their own exclude ranges.
    exclude_points_ft = Column(Text, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    def __repr__(self):
        return f"<ModelSpec(model='{self.model}', element='{self.element_type}', class='{self.product_class}')>"


# =============================================================================
# Output Smoothness Tables
# =============================================================================

class SmoothnessResult(Base):
    """Output Smoothness test file-level results."""
    __tablename__ = 'smoothness_results'

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(Text)
    file_hash = Column(String(64))
    file_date = Column(DateTime)
    # Same stat fast-path fields as FinalTestResult (see there).
    file_size = Column(Integer)
    file_modified_date = Column(DateTime)
    model = Column(String(50), nullable=False)
    serial = Column(String(100), nullable=False)
    element_label = Column(String(30))
    test_date = Column(DateTime)
    overall_status = Column(Enum(StatusType), nullable=False)
    smoothness_spec = Column(Float)
    max_smoothness_value = Column(Float)
    avg_smoothness_value = Column(Float)
    smoothness_pass = Column(Boolean)
    timestamp = Column(DateTime, default=utc_now, nullable=False)
    processing_time = Column(Float)
    software_version = Column(String(20))
    linked_trim_id = Column(Integer, ForeignKey('analysis_results.id', ondelete='SET NULL'))
    match_confidence = Column(Float)
    match_method = Column(String(30))
    days_since_trim = Column(Integer)

    linked_trim = relationship("AnalysisResult", backref="smoothness_results", foreign_keys=[linked_trim_id])
    tracks = relationship(
        "SmoothnessTrack", back_populates="smoothness_result",
        cascade="all, delete-orphan", lazy="select"
    )

    __table_args__ = (
        Index('idx_os_filename_date', 'filename', 'file_date'),
        Index('idx_os_model_serial', 'model', 'serial'),
        Index('idx_os_model_serial_date', 'model', 'serial', 'file_date'),
        Index('idx_os_timestamp', 'timestamp'),
        Index('idx_os_status', 'overall_status'),
        Index('idx_os_linked_trim', 'linked_trim_id'),
        UniqueConstraint('filename', 'file_date', 'model', 'serial', name='uq_smoothness_file'),
        CheckConstraint("LENGTH(TRIM(filename)) > 0", name='check_os_filename_not_empty'),
        CheckConstraint("LENGTH(TRIM(model)) > 0", name='check_os_model_not_empty'),
        CheckConstraint("LENGTH(TRIM(serial)) > 0", name='check_os_serial_not_empty'),
    )

    def __repr__(self):
        return f"<SmoothnessResult(id={self.id}, model='{self.model}', serial='{self.serial}', pass={self.smoothness_pass})>"


class SmoothnessTrack(Base):
    """Output Smoothness track-level data."""
    __tablename__ = 'smoothness_tracks'

    id = Column(Integer, primary_key=True, autoincrement=True)
    smoothness_id = Column(Integer, ForeignKey('smoothness_results.id'), nullable=False)
    track_id = Column(String(20), nullable=False, default='default')
    status = Column(Enum(StatusType), nullable=False)
    smoothness_spec = Column(Float)
    max_smoothness = Column(Float)
    avg_smoothness = Column(Float)
    smoothness_pass = Column(Boolean)
    position_data = Column(SafeJSON, nullable=True)
    smoothness_data = Column(SafeJSON, nullable=True)
    upper_limit_data = Column(SafeJSON, nullable=True)

    smoothness_result = relationship("SmoothnessResult", back_populates="tracks")

    __table_args__ = (
        Index('idx_ost_smoothness', 'smoothness_id', 'track_id'),
        Index('idx_ost_status', 'status'),
        UniqueConstraint('smoothness_id', 'track_id', name='uq_smoothness_track'),
        CheckConstraint("LENGTH(TRIM(track_id)) > 0", name='check_ost_track_id_not_empty'),
    )

    def __repr__(self):
        return f"<SmoothnessTrack(id={self.id}, smoothness_id={self.smoothness_id}, track_id='{self.track_id}')>"
