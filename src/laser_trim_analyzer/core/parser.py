"""
Excel file parser for Laser Trim Analyzer v3.

Simplified from v2's excel_utils.py (~1000 lines -> ~300 lines).
Handles both System A and System B file formats.
"""

import re
from collections import Counter
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Sequence, Tuple, Final
import logging
import threading
from io import BytesIO
from collections import OrderedDict

import pandas as pd
import numpy as np

from laser_trim_analyzer.utils.hashing import hash_bytes_for, shares_one_stat, stat_once
from laser_trim_analyzer.core.models import SystemType, FileMetadata, laser_label
from laser_trim_analyzer.core.model_names import canonical_model
from laser_trim_analyzer.core import trim_passes as _tp
from laser_trim_analyzer.core import trim_setup as _ts
from laser_trim_analyzer.utils.constants import (
    SYSTEM_A_COLUMNS, SYSTEM_B_COLUMNS,
    SYSTEM_A_CELLS, SYSTEM_B_CELLS,
    SYSTEM_A_IDENTIFIER, SYSTEM_B_IDENTIFIERS,
    EXCEL_EXTENSIONS,
    FINAL_TEST_SHEET_PATTERNS, FINAL_TEST_ROUT_PREFIX,
    FINAL_TEST_FILENAME_PATTERNS, FINAL_TEST_FOLDER_INDICATORS,
    TRIM_FILE_INDICATORS, NON_TRIM_FILENAME_PATTERNS, NON_TRIM_FILENAME_REGEXES,
)

logger = logging.getLogger(__name__)




# --- one network read per file -------------------------------------------
# A trim file used to be pulled off disk FOUR times per analysis: once by
# detect_file_type (which only wants the sheet names), once to hash it, once
# by the real parse, and once more by save_analysis. On a local SSD that is
# a few milliseconds. On the work share -- a 20 Mbps VPN link, 151,000 files
# -- it multiplied a 5 hour rebuild into 158 (measured 2026-09-20).
#
# xlrd reads the whole workbook into memory anyway, so holding the bytes
# costs nothing we were not already paying. The cache is deliberately tiny:
# it exists to serve the several reads of ONE file during ONE analysis, not
# to accumulate a corpus. Keyed on size and mtime so a file rewritten on the
# share is never served stale.
_BYTES_CACHE: "OrderedDict[tuple, bytes]" = OrderedDict()
_BYTES_CACHE_MAX = 8  # ~8 MB with 1 MB files; workers share it
# The ingest workers are threads and they all use this one dict. `get` then
# `move_to_end`, and insert then evict, are each TWO steps: a worker evicting
# between another worker's two steps raised KeyError, and process_file turns
# any exception into an ERROR row -- a good file lost, silently, mid-rebuild
# (reproduced 2026-09-20: 325 exceptions in 6 s under a forced-switch loop).
# The lock covers the dictionary bookkeeping ONLY. It is never held across
# read_bytes(): that is the slow network read the workers exist to overlap.
_BYTES_LOCK = threading.Lock()


def _read_once(file_path: Path) -> bytes:
    """The file's bytes, reading from disk at most once per (size, mtime)."""
    try:
        st = stat_once(file_path)
        key = (str(file_path), st.st_size, st.st_mtime)
    except OSError:
        return file_path.read_bytes()          # unstattable: just read it
    with _BYTES_LOCK:
        hit = _BYTES_CACHE.get(key)
        if hit is not None:
            _BYTES_CACHE.move_to_end(key)
            return hit
    data = file_path.read_bytes()              # outside the lock -- see _BYTES_LOCK
    with _BYTES_LOCK:
        _BYTES_CACHE[key] = data
        while len(_BYTES_CACHE) > _BYTES_CACHE_MAX:
            _BYTES_CACHE.popitem(last=False)
    return data


def _workbook(file_path: Path) -> pd.ExcelFile:
    """pd.ExcelFile for this path, served from the one cached read."""
    return pd.ExcelFile(BytesIO(_read_once(file_path)))


def drop_cached_bytes(file_path: Path) -> None:
    """Forget a file's bytes once its analysis is done."""
    prefix = str(file_path)
    with _BYTES_LOCK:
        for key in [k for k in _BYTES_CACHE if k[0] == prefix]:
            _BYTES_CACHE.pop(key, None)


class NonTrimWorkbookError(Exception):
    """A KNOWN non-data workbook (machine parameter/report sheets) that is
    named like trim data. Callers skip these like other non-trim files —
    distinct from ValueError, which stays reserved for truly UNKNOWN layouts
    (the loud third-laser guard)."""



class ExcelParser:
    """
    Parser for laser trim Excel files.

    Handles:
    - System detection (A vs B)
    - Data extraction (positions, errors, limits)
    - Metadata extraction (model, serial, resistance)
    - Multi-track support for System A
    """

    def __init__(self):
        pass  # No cache needed - file opened once per parse

    @shares_one_stat
    def parse_file(self, file_path: Path) -> Dict[str, Any]:
        """
        Parse an Excel file and extract all data.

        Args:
            file_path: Path to Excel file

        Returns:
            Dictionary with:
            - metadata: FileMetadata object
            - tracks: List of track data dictionaries
            - file_hash: SHA256 hash for deduplication
        """
        file_path = Path(file_path)

        try:
            stat_once(file_path)  # existence check that the later stats reuse
        except OSError:
            raise FileNotFoundError(f"File not found: {file_path}")

        if file_path.suffix.lower() not in EXCEL_EXTENSIONS:
            raise ValueError(f"Not an Excel file: {file_path}")

        logger.debug(f"Parsing file: {file_path.name}")

        # Calculate file hash for deduplication (separate read, that's fine)
        file_hash = self._calculate_hash(file_path)

        # Single file open for all Excel operations - prevents file handle leaks
        with _workbook(file_path) as xl:
            sheet_names = xl.sheet_names

            # FORMAT comes from the sheet structure and drives all extraction.
            # SYSTEM identity can differ: the third trim system (LTS3, System C)
            # produces files format-identical to an existing system — the only
            # distinguishing feature is the LTS3 folder in the storage path.
            format_type = self._detect_system_from_sheets(sheet_names)
            system_type = self._resolve_system_identity(file_path, format_type)
            if system_type != format_type:
                logger.debug(f"System {system_type.value} file ({format_type.value}-format): "
                             f"{file_path.name}")
            else:
                logger.debug(f"Detected system: {system_type.value}")

            # Check for multi-track from sheet names (no file read needed)
            has_multi_tracks = self._has_multiple_tracks_from_sheets(sheet_names, format_type)

            # Extract test date (needs xl for fallback to cell reading)
            test_date = self._extract_test_date(xl, file_path, format_type)

            # The laser parameter block for this file: resistance limits,
            # laser settings, ignored-point counts. Must be read here, while
            # `xl` is still open — it closes at the end of this `with` block,
            # and pandas can't read from it afterward. Three candidate
            # (sheet, column layout) triples cover System A's two label-first
            # sheets and System B/C's single value-first sheet; layouts that
            # don't apply to this file are read and immediately discarded ("A
            # layout that produced nothing was the wrong layout") rather than
            # branched on system type, so a file is never assumed to be
            # exactly one layout.
            #
            # Read BEFORE the tracks (2026-09-24): laser 1's `TrimVolts N`
            # sheets are indexed by this block's trim window (Points From
            # Start/End, else the ignored-point counts; see
            # trim_passes.increment_volts_frame), and reading it once here is
            # cheaper than reading the sheet twice. It reads only its own
            # sheets, so the order changes no value.
            trim_setup: Dict[str, Any] = {}
            for sheet, label_col, value_col in (
                    ("Track Parameters", 0, 1),     # System A
                    ("Model Parameters", 0, 1),     # System A
                    ("Model Parameters", 1, 0)):    # System B/C: value first
                if sheet not in sheet_names:
                    continue
                try:
                    sheet_df = pd.read_excel(xl, sheet_name=sheet, header=None)
                    got = _ts.read_keyvalue(sheet_df, label_col=label_col, value_col=value_col)
                except Exception:
                    continue
                # A layout that produced nothing was the wrong layout for this file.
                if len(got) >= 3:
                    for k, v in got.items():
                        trim_setup.setdefault(k, v)
                    # Track 2's own block sits in column C of this SAME System
                    # A 'Track Parameters' sheet (trim_setup.read_track2_keyvalue
                    # decides whether it's real; a plain template column C
                    # returns {} and adds nothing here). Never for "Model
                    # Parameters" or the System B/C value-first layout -- both
                    # are per-FILE, not per-track, so a second column there
                    # means something else entirely.
                    if sheet == "Track Parameters" and value_col == 1:
                        track2 = _ts.read_track2_keyvalue(sheet_df, label_col=label_col)
                        if track2:
                            trim_setup["_track2"] = track2

            # Extract track data (needs xl)
            tracks = self._extract_tracks(
                xl, file_path, format_type, _tp.increment_volts_frame(trim_setup))

        # Build metadata after file is closed (metadata carries the IDENTITY,
        # extraction above used the FORMAT).
        metadata = self._build_metadata(file_path, system_type, has_multi_tracks, test_date)

        return {
            "metadata": metadata,
            "tracks": tracks,
            "file_hash": file_hash,
            "trim_setup": trim_setup or None,
        }

    def _calculate_hash(self, file_path: Path) -> str:
        """SHA256 of the file, through the SHARED cache.

        This used to hash the file itself. The bytes were identical, but the
        result never reached `utils.hashing`'s cache, so `save_analysis` hashed
        the very same file again a moment later. On a local disk that was a few
        milliseconds nobody noticed. On the work share it was a second full
        file read per file, over a 20 Mbps VPN, 151,000 times (2026-09-20).
        Hashing the bytes we already hold, and recording the result in the
        shared cache, makes that second hash a dictionary lookup.
        """
        return hash_bytes_for(file_path, _read_once(file_path))

    @staticmethod
    def _resolve_system_identity(file_path: Path, format_type: SystemType) -> SystemType:
        """System identity = format system, unless the path marks LTS3 (System C).

        The third trim system (LTS3, added 2026) writes files format-identical
        to an existing system; they're distinguished only by living under a
        folder named 'LTS3'. Matches any DIRECTORY segment starting with
        'LTS3' (case-insensitive), on both / and \\ separated paths (work
        machines are Windows). The filename itself is deliberately excluded.
        """
        segments = re.split(r"[\\/]+", str(file_path))
        for seg in segments[:-1]:  # directories only, not the filename
            if seg.strip().upper().startswith("LTS3"):
                return SystemType.C
        return format_type

    def _detect_system_from_sheets(self, sheet_names: List[str]) -> SystemType:
        """
        Detect whether file is System A or System B from sheet names.

        System A: Has sheets like "SEC1 TRK1 0", "SEC1 TRK1 TRM"
        System B: Has sheets like "test", "Trim 1", "Lin Error"
        """
        # Check for System A patterns
        for sheet in sheet_names:
            if SYSTEM_A_IDENTIFIER in sheet:
                return SystemType.A

        # Check for System B patterns
        for identifier in SYSTEM_B_IDENTIFIERS:
            if any(identifier.lower() in s.lower() for s in sheet_names):
                return SystemType.B

        # Machine parameter/report workbooks ('Model Parameters', 'Trim
        # Parameters', 'Report', …) are sometimes named like test data
        # (e.g. '8601_69_TEST DATA_…') but contain NO sweep. They are a KNOWN
        # non-data layout — skip them like other non-trim files instead of
        # raising the might-be-the-third-laser error (found 2026-07-08 when
        # the parse-regression harness met the loud unknown-layout guard).
        lowered = {s.strip().lower() for s in sheet_names}
        if {"model parameters", "trim parameters"} <= lowered:
            raise NonTrimWorkbookError(
                f"parameter/report workbook, no test sweep (sheets: {sheet_names})")

        # Do NOT default to B. Parsing an unknown layout with System B's
        # column map produces wrong data silently — with a third trim system
        # now in production, wrong data is worse than a loud per-file ERROR.
        # The processor catches this and files it as an ERROR result.
        raise ValueError(
            "Unrecognized trim file layout: sheets match neither System A "
            f"('{SYSTEM_A_IDENTIFIER}') nor System B {SYSTEM_B_IDENTIFIERS}. "
            "All three lasers are supported (LTS3 is format-identical to System "
            "B), so this is a layout the parser has never seen -- send the file. "
            f"Sheets: {sheet_names}"
        )

    def _build_metadata(
        self, file_path: Path, system_type: SystemType,
        has_multi_tracks: bool, test_date: Optional[datetime]
    ) -> FileMetadata:
        """Build file metadata from already-extracted values."""
        # Parse filename for model and serial; one stored spelling per part (core/model_names).
        model, serial = self._parse_filename(file_path.name)
        model = canonical_model(model)

        # Get file modification time as fallback
        file_stat = stat_once(file_path)
        file_mod_date = datetime.fromtimestamp(file_stat.st_mtime)

        # Use test_date as primary file_date, fall back to file modification date
        # This ensures the date shown in the app reflects when the test was done, not when the file was copied/modified
        file_date = test_date if test_date else file_mod_date

        return FileMetadata(
            filename=file_path.name,
            file_path=file_path,
            file_date=file_date,
            test_date=test_date,
            model=model,
            serial=serial,
            system=system_type,
            has_multi_tracks=has_multi_tracks,
        )

    def _parse_filename(self, filename: str) -> Tuple[str, str]:
        """
        Parse model and serial from filename.

        Common patterns:
        - "8340-1_SN12345.xls"
        - "8340-3_AB12345.xls"
        - "Model_Serial_Date.xlsx"
        - "12345_8340-1.xls"
        - "8877_5_deg_1_TEST DATA_12-2-2024.xls" (with degree designator)
        - "1844202_10_TA_Test Data_11-22-2024.xls"
        - "8444-shop0_12-7-2021 10-14-41 AM.xlsx" (shop serial, not model suffix)
        - "8340sn209.xls" (concatenated model+serial)
        - "7280-1-CT_date.xls" (multi-hyphen model)
        - "8340-1-sn201_date.xls" (model with -sn serial indicator)
        - "8397-2_ SN10_ date.xlsx" (model with space-separated SN serial)

        Model numbers can have suffixes like 8340-1, 8340-3, 7280-1-CT, etc.
        Handles degree designators (e.g., "5_deg", "10_deg") which should NOT be the serial.
        """
        name = Path(filename).stem

        # Split only on underscores and spaces, NOT hyphens (to preserve model suffixes like 8340-1)
        parts = re.split(r'[_\s]+', name)

        # Handle concatenated model+sn+serial (e.g., "8340sn209", "7928sn1040", "8340-1-sn201")
        # Works with any number of parts (not just single-part filenames)
        if parts:
            concat_match = re.match(
                r'^(\d{4,}[A-Za-z]?(?:-\d+[A-Za-z]?)?)-?[sS][nN](\d+[a-zA-Z]?)$',
                parts[0]
            )
            if concat_match:
                return concat_match.group(1), concat_match.group(2)

        if len(parts) >= 2:
            model = "Unknown"
            serial = "Unknown"

            # First pass: find the model (4+ digit number, possibly with hyphen suffixes)
            for i, part in enumerate(parts):
                # Model pattern: starts with 4+ digits, may have multiple hyphen suffixes
                # Examples: 8340, 8340-1, 7063-A, 5409A, 7953-1A, 8711-S, 7280-1-CT
                model_match = re.match(r'^(\d{4,}[A-Za-z]?)((?:-[A-Za-z0-9]+)*)$', part)
                if model_match:
                    base = model_match.group(1)
                    suffixes_str = model_match.group(2)  # e.g., "-1-CT" or "-shop0" or ""

                    if not suffixes_str:
                        # No hyphen suffix (e.g., "8340", "5409A")
                        model = part
                        break

                    # Parse individual suffixes
                    suffixes = suffixes_str.split('-')[1:]  # ['1', 'CT'] from "-1-CT"

                    # Check if last suffix is a serial number indicator (-sn)
                    if suffixes[-1].lower() == 'sn':
                        # "-sn" alone = serial placeholder, model is everything before
                        model = base + '-'.join([''] + suffixes[:-1]) if len(suffixes) > 1 else base
                        break

                    # Validate all suffixes
                    valid_parts = [base]
                    for s in suffixes:
                        if self._is_valid_model_suffix(s):
                            valid_parts.append(s)
                        else:
                            # Invalid suffix — everything before is model, this suffix is serial
                            model = '-'.join(valid_parts)
                            serial = s
                            break
                    else:
                        # All suffixes valid — full part is the model
                        model = part
                    break

            # Second pass: find the serial (only if not already found from suffix split)
            if serial == "Unknown":
                # Skip parts that are: the model, degree designators, known keywords, dates
                skip_keywords = {
                    'test', 'data', 'deg', 'ta', 'tb', 'trimmed', 'correct',
                    'scrap', 'cut', 'wiper', 'path', 'am', 'pm',
                    'fail', 'pass', 'final', 'template', 'primary',
                    'customer', 'report', 'master', 'noise', 'copy', 'of',
                    'pre', 'outer', 'redunat', 'redundant',
                }

                for i, part in enumerate(parts):
                    part_lower = part.lower()

                    # Skip the model itself (check both full part and base model)
                    if part == model:
                        continue

                    # Skip the original unsplit part that contained model-suffix
                    # (e.g., "8444-shop0" when model is "8444")
                    if '-' in part and part.startswith(model + '-'):
                        continue

                    # Skip known keywords
                    if part_lower in skip_keywords:
                        continue

                    # Skip if this is part of a degree designator (e.g., "5" followed by "deg")
                    # Check if next part starts with "deg" (may be "deg" or "deg-sn16")
                    if i + 1 < len(parts) and re.match(r'^deg\b', parts[i + 1], re.IGNORECASE):
                        continue

                    # Skip the "deg" part itself, but extract serial if embedded (e.g., "deg-sn16")
                    if part_lower == 'deg' or part_lower.startswith('deg-'):
                        if '-' in part and part_lower.startswith('deg-'):
                            # "deg-sn16" → extract "sn16" as potential serial
                            remainder = part[4:]  # after "deg-"
                            if re.match(r'^[sS][nN]\d+', remainder):
                                serial = remainder
                                break
                        continue

                    # Skip date patterns (e.g., "12-2-2024", "11-22-2024", "2025-12-17")
                    if re.match(r'^\d{1,4}-\d{1,2}-\d{1,4}$', part):
                        continue

                    # Skip time patterns (e.g., "4-05", "9-08", "01-08-06")
                    if re.match(r'^\d{1,2}-\d{2}(-\d{2})?$', part):
                        continue

                    # Skip YYYYMMDD-style timestamps (e.g., "20220908-72801-01")
                    if re.match(r'^\d{8,}', part):
                        continue

                    # Serial pattern: letter prefix + digits (SN12345, AB12345, TA, TB)
                    if re.match(r'^[A-Z]{1,3}\d+', part, re.IGNORECASE):
                        serial = part
                        break

                    # Pure numeric serial (only if model is already found)
                    elif re.match(r'^\d+$', part) and model != "Unknown":
                        serial = part
                        break

                # Fallback: if serial still unknown, use first non-model, non-keyword part
                if serial == "Unknown" and len(parts) > 1:
                    for i, part in enumerate(parts):
                        part_lower = part.lower()
                        if part != model and part_lower not in skip_keywords:
                            if '-' in part and part.startswith(model + '-'):
                                continue
                            # Skip degree designator pattern
                            if i + 1 < len(parts) and re.match(r'^deg\b', parts[i + 1], re.IGNORECASE):
                                continue
                            if part_lower == 'deg' or part_lower.startswith('deg-'):
                                continue
                            # Skip date/time/timestamp patterns
                            if re.match(r'^\d{1,4}-\d{1,2}(-\d{1,4})?$', part):
                                continue
                            if re.match(r'^\d{8,}', part):
                                continue
                            serial = part
                            break

            return model, serial

        return name, "Unknown"

    @staticmethod
    def _is_valid_model_suffix(suffix: str) -> bool:
        """
        Validate whether a hyphenated suffix is a legitimate model variant.

        Valid suffixes (from production data):
        - Single digit: "1", "3", "4"
        - Digit + letter: "1A"
        - Single letter: "S", "A"
        - 2-letter code: "CT"
        - "outer" for backwards compatibility

        Invalid suffixes:
        - "shop0", "shop", "shoptest" - location/serial identifiers
        """
        # Reject "shop" prefixed suffixes
        if suffix.lower().startswith('shop'):
            return False

        # Valid: 1-3 characters of digits and/or letters
        if re.match(r'^[A-Za-z0-9]{1,3}$', suffix):
            return True

        # Allow "outer" for backwards compatibility (8736-outer)
        if suffix.lower() == 'outer':
            return True

        return False

    def _extract_test_date(
        self, xl: pd.ExcelFile, file_path: Path, system_type: SystemType
    ) -> Optional[datetime]:
        """
        Try to extract the test/trim date.

        Priority:
        1. Date from filename (most reliable for System B files: MODEL_SERIAL_TA_Test Data_M-D-YYYY_...)
        2. Date from Excel cell (for files that store it inside)
        """
        # First, try to extract from filename (most common for System B)
        filename_date = self._extract_date_from_filename(file_path.name)
        if filename_date:
            return filename_date

        # Fall back to searching Excel file (using already-open xl object)
        try:
            first_sheet = xl.sheet_names[0]
            df = pd.read_excel(xl, sheet_name=first_sheet, header=None, nrows=5)

            for row in range(min(5, len(df))):
                for col in range(min(5, len(df.columns))):
                    value = df.iloc[row, col]
                    if isinstance(value, datetime):
                        return value
                    if isinstance(value, str):
                        # Try to parse date string
                        for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d"]:
                            try:
                                return datetime.strptime(value, fmt)
                            except ValueError:
                                continue

            del df  # Free memory immediately
            return None

        except Exception as e:
            logger.debug(f"Could not extract test date from Excel: {e}")
            return None

    # Clock time trailing the date in a trim filename: "_9-08 AM", "_12-32 PM",
    # or the H-MM-SS form on shop-serial files (" 10-14-41 AM"). This is the ONLY
    # record of the order of same-day re-trim attempts — a unit that fails
    # linearity is re-trimmed until it passes, and every attempt writes its own
    # file with the same calendar date. Dropping it makes the attempts tie on
    # file_date, so _find_matching_trim links an arbitrary one and a unit that
    # was re-trimmed into spec gets scored as a trim-station "overkill".
    _FILENAME_TIME_RE = re.compile(
        r'^[_\s-]*(\d{1,2})-(\d{2})(?:-(\d{2}))?\s*([AaPp])[Mm]')

    def _time_after_date(self, remainder: str) -> Optional[Tuple[int, int, int]]:
        """Parse the 12-hour clock time immediately following a filename date."""
        m = self._FILENAME_TIME_RE.match(remainder)
        if not m:
            return None
        hour, minute = int(m.group(1)), int(m.group(2))
        second = int(m.group(3)) if m.group(3) else 0
        if not (1 <= hour <= 12 and minute < 60 and second < 60):
            return None
        if m.group(4).upper() == 'P':
            hour = hour if hour == 12 else hour + 12
        elif hour == 12:                      # 12:xx AM is midnight
            hour = 0
        return hour, minute, second

    def _extract_date_from_filename(self, filename: str) -> Optional[datetime]:
        """
        Extract date — and the clock time when the filename carries one — from
        a filename.

        Handles patterns like:
        - 1844202_10_TA_Test Data_11-22-2024_9-08 AMTrimmed Correct.xls
        - 8887_14_TA_Test Data_5-5-2025_9-58 AMScrap_Cut in wiper path.xls
        - 8444-shop0_12-7-2021 10-14-41 AM.xlsx

        The time matters: it is what orders same-day re-trim attempts. Files
        with no time in the name keep resolving to midnight, as before.
        """
        # Look for date pattern M-D-YYYY or MM-DD-YYYY
        date_match = re.search(r'(\d{1,2})-(\d{1,2})-(\d{4})', filename)
        if date_match:
            month, day, year = date_match.groups()
            try:
                stamp = datetime.strptime(f'{month}-{day}-{year}', '%m-%d-%Y')
            except ValueError:
                pass
            else:
                clock = self._time_after_date(filename[date_match.end():])
                return stamp.replace(hour=clock[0], minute=clock[1],
                                     second=clock[2]) if clock else stamp

        # Also try YYYY-MM-DD format (with boundary checks to avoid matching model numbers)
        date_match = re.search(r'(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)', filename)
        if date_match:
            year, month, day = int(date_match.group(1)), int(date_match.group(2)), int(date_match.group(3))
            if 1990 <= year <= 2100:
                try:
                    test_date = datetime(year, month, day)
                except ValueError:
                    pass
                else:
                    clock = self._time_after_date(filename[date_match.end():])
                    return test_date.replace(hour=clock[0], minute=clock[1],
                                             second=clock[2]) if clock else test_date

        return None

    def _has_multiple_tracks_from_sheets(self, sheet_names: List[str], system_type: SystemType) -> bool:
        """Check if file has multiple tracks from sheet names."""
        if system_type == SystemType.B:
            return False  # System B files are single-track

        # Count TRK sheets
        trk_sheets = [s for s in sheet_names if "TRK" in s.upper()]
        # Multiple tracks if we have TRK1 and TRK2
        return len(set(re.findall(r'TRK\d', ' '.join(trk_sheets), re.I))) > 1

    @staticmethod
    def _log_recipe_failure(xl: pd.ExcelFile, file_path: Path, exc: Exception) -> None:
        """Say that a file lost its per-pass recipes, at a level that is SEEN.

        Losing them means every pass row for the file gets NULL
        laser_cut_length, speeds, trim voltage and tolerances -- the half of
        the capture that records what the laser was TOLD to do, as opposed to
        what came out. In the middle of an unattended 151,000-file overnight
        run, that has to be visible in the morning.

        The level turns on whether the sheet was there:

        - Sheet present, read raised: a real defect. WARNING. `__main__`
          configures the root logger at INFO with nothing lowering this
          module, so DEBUG here was invisible in exactly the run it was
          written for -- the reviewer made `read_per_pass` raise and got zero
          lines. The "it would be noisy" worry does not survive the data:
          every one of the 584 corpus files and all 5 fixtures carries a
          `Trim Parameters` sheet and none of them raised, so a WARNING would
          have fired zero times across the whole corpus.
        - Sheet absent: ordinary, and the common way into this handler.
          DEBUG, so it does not shout once per System B file.
        """
        try:
            has_sheet = "Trim Parameters" in (xl.sheet_names or [])
        except Exception:               # a workbook too broken to list sheets
            has_sheet = False
        if has_sheet:
            logger.warning(
                "Per-pass recipes LOST for %s: the 'Trim Parameters' sheet is "
                "present but could not be read (%s: %s). Every trim pass for "
                "this file will store NULL cut length, speeds, trim voltage "
                "and tolerances.",
                file_path.name, type(exc).__name__, exc)
        else:
            logger.debug("No 'Trim Parameters' sheet for %s (%s: %s)",
                         file_path.name, type(exc).__name__, exc)

    def _extract_tracks(
        self, xl: pd.ExcelFile, file_path: Path, system_type: SystemType,
        increment_frame: Tuple[Optional[int], Optional[int]] = (None, None),
    ) -> List[Dict[str, Any]]:
        """Extract data for all tracks in the file.

        `increment_frame` is (first_row, window) for laser 1's `TrimVolts`
        sheets (`trim_passes.increment_volts_frame`); only the System B reader
        uses it, since only laser 1 writes those sheets.
        """
        if system_type == SystemType.A:
            return self._extract_system_a_tracks(xl, file_path)
        else:
            return self._extract_system_b_tracks(xl, file_path, increment_frame)

    def _extract_system_a_tracks(self, xl: pd.ExcelFile, file_path: Path) -> List[Dict[str, Any]]:
        """Extract tracks from System A file."""
        tracks = []

        # Per-pass recipes, shared by every track in this file (the sheet
        # holds one column per pass across ALL tracks/sections, labelled
        # "<SEC>-<TRK>-<TRM>"). Read once, joined per-track below.
        try:
            recipes = _ts.read_per_pass(
                pd.read_excel(xl, sheet_name="Trim Parameters", header=None))
        except Exception as exc:
            self._log_recipe_failure(xl, file_path, exc)
            recipes = []

        # Find track sheets
        for track_id in ["TRK1", "TRK2"]:
            # Find untrimmed sheet
            untrimmed_sheet = None
            trimmed_sheet = None
            # Count laser trim passes for this track. System A names sheets
            # in two conventions:
            #   Older: "<sec> TRK<n> 0", "<sec> TRK<n> 1", "<sec> TRK<n> 2",
            #     ... (intermediate passes), "<sec> TRK<n> TRM" (final).
            #   Newer (e.g. 8895): "<sec> TRK<n> 0", "<sec> TRK<n> 1 TRM1",
            #     "<sec> TRK<n> 2 TRM1", ... — every pass carries the TRM
            #     suffix and the numeric position-3 part is the pass index.
            # Read parts[2] (the pass index) for both styles and take the max
            # across all matching sheets. The previous logic short-circuited on
            # "TRM in name" and undercounted the newer convention to 1.
            max_trim_n = 0
            has_trm = False
            highest_trm_sheet = None  # sheet for the highest numbered TRM pass
            highest_trm_n = 0

            for sheet in xl.sheet_names:
                sheet_upper = sheet.upper()
                if track_id not in sheet_upper:
                    continue
                parts = sheet.split()
                if len(parts) < 3:
                    continue
                pass_part = parts[2]
                sheet_has_trm = "TRM" in sheet_upper

                if pass_part in ("0", "_0"):
                    untrimmed_sheet = sheet
                elif pass_part.isdigit() and int(pass_part) > 0:
                    n = int(pass_part)
                    if n > max_trim_n:
                        max_trim_n = n
                    if sheet_has_trm:
                        has_trm = True
                        if n > highest_trm_n:
                            highest_trm_n = n
                            highest_trm_sheet = sheet
                elif pass_part.upper().startswith("TRM"):
                    # Older convention: final sheet has no pass number, just "TRM".
                    trimmed_sheet = sheet
                    has_trm = True

            # Prefer the highest-numbered TRM sheet for data extraction; that's
            # the most recent trim result.
            if highest_trm_sheet:
                trimmed_sheet = highest_trm_sheet

            if max_trim_n > 0:
                trim_pass_count = max_trim_n
            elif has_trm:
                trim_pass_count = 1
            else:
                trim_pass_count = 0

            # Two paths:
            #   - Normal trim file → extract with trimmed sheet as primary
            #   - Test-sweep-only (no trim runs) → route data into untrimmed_*
            #     fields so the test sweep isn't mis-labeled as a trim result.
            if trimmed_sheet:
                track_data = self._extract_track_data(
                    xl, file_path, trimmed_sheet, untrimmed_sheet,
                    SystemType.A, track_id
                )
            elif untrimmed_sheet:
                track_data = self._extract_untrimmed_only_track(
                    xl, file_path, untrimmed_sheet, SystemType.A, track_id
                )
            else:
                track_data = None

            if track_data:
                track_data["trim_pass_count"] = trim_pass_count
                start_row = track_data.pop("start_row", None)
                if track_data.get("is_untrimmed_only"):
                    # Came via _extract_untrimmed_only_track, which only
                    # ever reads the untrimmed ("...0") sheet -- start_row
                    # above belongs to THAT sheet's layout, not to any
                    # numbered pass sheet found below, even though
                    # trim_pass_count can still be > 0 here (has_trm can
                    # stay False while numbered pass sheets exist, so no
                    # trimmed_sheet is ever chosen). Not trustworthy for the
                    # pass sheets; _read_trim_passes recomputes it from the
                    # first pass sheet instead of guessing.
                    start_row = None
                track_data["trim_passes"] = self._read_trim_passes(
                    xl, SystemType.A, track_id, start_row, recipes)
                tracks.append(track_data)

        return tracks

    @staticmethod
    def _lin_error_is_template(df: pd.DataFrame) -> bool:
        """True when a "Lin Error" sheet is the station's blank template.

        When a sweep is taken but NO cut is made, laser 1 (LTS, System B) and
        still writes a "Lin Error" sheet: the template,
        whose measured column is a verbatim copy of the theory column, leaving
        the error column identically zero. A genuine sweep never matches its
        own theory column to 1e-9 — that is four orders of magnitude below the
        tightest linearity spec, far under any real measurement's noise floor.

        Conservative by design: anything that is not unmistakably the template
        — too few comparable rows, a blank measured column, a layout with no
        theory column, a non-numeric sheet — returns False so the caller keeps
        its existing behaviour. The column indices come from the parser's own
        System B map rather than being hard-coded here.
        """
        measured_col = SYSTEM_B_COLUMNS["measured_volts"]
        theory_col = SYSTEM_B_COLUMNS["theory_volts"]
        try:
            measured = pd.to_numeric(df.iloc[:, measured_col], errors="coerce")
            theory = pd.to_numeric(df.iloc[:, theory_col], errors="coerce")
        except (IndexError, ValueError, TypeError):
            return False  # not the System B layout — make no claim

        both_present = np.isfinite(measured) & np.isfinite(theory)
        # Enough of a sweep to be sure. A handful of matching rows happens by
        # coincidence (a flat start, a couple of exact hits); a whole column
        # does not.
        if int(both_present.sum()) < 10:
            return False

        return bool(np.allclose(
            measured[both_present], theory[both_present], rtol=0, atol=1e-9))

    @staticmethod
    def _lin_error_has_no_read_voltage(df: pd.DataFrame) -> bool:
        """True when a "Lin Error" sheet is the blank template with NO read voltage.

        The other shape a no-cut file takes on laser 1 (LTS, System B): the read-voltage column
        is EMPTY, and the sheet's own formula writes error = 0 - theory on every row it grades --
        errors of up to the whole test voltage. Found 2026-12-18 by reading the read voltage
        (theory + error) of every stored track: 2,959 files in 61 models had been stored as
        failed trims that way (all 291 on the development machine have exactly this shape, and
        the 6126 "Touch-up_Lin Out" sample file `_lin_error_is_template`'s tests took for a real
        error column is one of them).

        As conservative as its sibling: ONE read-voltage cell anywhere, one error that is not
        0 - theory, fewer than ten such rows, or a layout without these columns returns False,
        and the caller keeps its existing behaviour. Rows with no error at all (the sheet leaves
        ungraded rows blank on 8232-1) say nothing either way.
        """
        measured_col = SYSTEM_B_COLUMNS["measured_volts"]
        theory_col = SYSTEM_B_COLUMNS["theory_volts"]
        error_col = SYSTEM_B_COLUMNS["error"]
        try:
            measured = pd.to_numeric(df.iloc[:, measured_col], errors="coerce")
            theory = pd.to_numeric(df.iloc[:, theory_col], errors="coerce")
            error = pd.to_numeric(df.iloc[:, error_col], errors="coerce")
        except (IndexError, ValueError, TypeError):
            return False  # not the System B layout — make no claim

        if bool(np.isfinite(measured).any()):
            return False  # a voltage was read: this is a measurement of something
        both_present = np.isfinite(theory) & np.isfinite(error)
        if int(both_present.sum()) < 10:
            return False
        return bool(np.allclose(
            error[both_present] + theory[both_present], 0.0, rtol=0, atol=1e-9))

    def _extract_system_b_tracks(
        self, xl: pd.ExcelFile, file_path: Path,
        increment_frame: Tuple[Optional[int], Optional[int]] = (None, None),
    ) -> List[Dict[str, Any]]:
        """Extract tracks from System B file.

        `increment_frame` is (first_row, window) for this file's `TrimVolts`
        sheets, from its Model Parameters; see `_read_trim_passes`.
        """
        tracks = []

        # Same per-pass recipe sheet as System A (see _extract_system_a_tracks),
        # and the same reason for logging rather than swallowing in silence.
        try:
            recipes = _ts.read_per_pass(
                pd.read_excel(xl, sheet_name="Trim Parameters", header=None))
        except Exception as exc:
            self._log_recipe_failure(xl, file_path, exc)
            recipes = []

        # Find untrimmed and trimmed sheets
        untrimmed_sheet = None
        lin_error_sheet = None  # Preferred: final linearity error after all trims
        trim_sheets = []  # Fallback: intermediate trim sheets

        for sheet in xl.sheet_names:
            sheet_lower = sheet.lower()
            if sheet_lower == "test":
                untrimmed_sheet = sheet
            # "Lin Error" is the preferred final trimmed data sheet
            elif sheet_lower == "lin error":
                lin_error_sheet = sheet
            # "Trim 1", "Trim 2", etc. are intermediate trim passes (fallback only)
            elif sheet_lower.startswith("trim ") and sheet_lower[5:].isdigit():
                trim_sheets.append(sheet)

        no_cut_template_sheet = None  # set when the rule below fires

        # A "Lin Error" sheet whose measured column IS its theory column is the
        # blank TEMPLATE the station writes when a sweep was taken but NO cut
        # was made — an operator check before, between or after trimming
        # sessions. It is not a final sweep: measured == theory means the error
        # column is identically zero, and no real sweep has zero noise. Such
        # files have no "Trim N" sheet at all; their only real measurement is
        # the "test" sweep, so they belong on the untrimmed-only path with
        # trim_pass_count = 0 — the app's existing concept for "a test sweep
        # with no laser-trim run".
        #
        # Before this check the reasoning below ("a lone Lin Error implies a
        # single trim pass") took the template as the final sweep, and the unit
        # was stored as a finished trim with zero error at every point, zero
        # fail points and linearity PASS: 1,182 tracks in the work database,
        # 1,181 of them "PASS", nearly all on laser 1 (LTS) since 2023, sitting
        # inside every yield, median and drift baseline.
        #
        # Deliberately NARROW — all three conditions are required:
        #   * no "Trim N" sheet, so no cut is evidenced anywhere in the file;
        #   * "Lin Error" measured == theory (see _lin_error_is_template), or no read
        #     voltage at all with error == 0 - theory (_lin_error_has_no_read_voltage);
        #   * a "test" sweep to fall back on, so rerouting preserves the real
        #     measurement instead of dropping the track entirely. For a
        #     template file with NO "test" sheet the old (wrong) answer is kept
        #     deliberately: losing the track outright is worse than recording
        #     it badly, and no such file exists in 5,492 real files.
        # A lone "Lin Error" carrying REAL data keeps its old behaviour, and a
        # file that has "Trim N" sheets is never touched whatever its
        # "Lin Error" looks like.
        if lin_error_sheet and not trim_sheets and untrimmed_sheet:
            try:
                lin_error_df = pd.read_excel(
                    xl, sheet_name=lin_error_sheet, header=None)
            except Exception as exc:
                # Unreadable → no claim; leave the old behaviour alone.
                logger.debug(
                    "Could not read %s to check for the no-cut template in "
                    "%s (%s: %s)", lin_error_sheet, file_path.name,
                    type(exc).__name__, exc)
                lin_error_df = None
            if lin_error_df is not None:
                is_template = self._lin_error_is_template(lin_error_df)
                # The same file by another route: nothing in the read-voltage column at all.
                # (Stored as a FAILED trim with errors of up to -10 V until 2026-12-18.)
                no_read_voltage = (not is_template
                                   and self._lin_error_has_no_read_voltage(lin_error_df))
                del lin_error_df
                if is_template or no_read_voltage:
                    # ONE line, at INFO, so a rebuild log shows how often this
                    # happened. "blank template" is a STABLE phrase — log
                    # searches and tests/test_no_cut_template.py look for it.
                    logger.info(
                        "%s: Lin Error is the blank template%s — no cut was "
                        "made; recording the test sweep only",
                        file_path.name,
                        " (no read voltage)" if no_read_voltage else "")
                    # Remembered, not just dropped: _read_trim_passes builds
                    # its own list from the workbook's sheet names and
                    # trim_passes.pass_sheets appends "Lin Error" as a pass for
                    # Systems B and C unconditionally, so clearing the local
                    # variable alone still left the template captured as a
                    # laser pass — a ~zero-error sweep joined to a full cut
                    # recipe, in the very table that exists to record what a
                    # cut does to a curve, on a unit this parse has just called
                    # un-cut. Named explicitly below.
                    no_cut_template_sheet = lin_error_sheet
                    lin_error_sheet = None

        # Priority: Lin Error > highest Trim N > Trim 1
        if lin_error_sheet:
            trimmed_sheet = lin_error_sheet
        elif trim_sheets:
            # Sort trim sheets and use the highest number (most recent trim pass)
            trim_sheets.sort(key=lambda s: int(s.lower().split()[-1]))
            trimmed_sheet = trim_sheets[-1]  # Use highest trim number
        else:
            trimmed_sheet = None

        # Count laser trim passes the equipment ran.
        # If "Trim N" sheets exist, the highest N is the pass count.
        # Otherwise a lone "Lin Error" implies a single trim pass; nothing
        # at all means trimming was aborted/incomplete (count = 0).
        if trim_sheets:
            trim_pass_count = max(
                int(s.lower().split()[-1]) for s in trim_sheets
            )
        elif lin_error_sheet:
            trim_pass_count = 1
        else:
            trim_pass_count = 0

        # Resolve System B track ID (used for both normal and untrimmed-only paths)
        if trimmed_sheet or untrimmed_sheet:
            # Newer LTS files embed the track letter: e.g.
            #   6607_175_TB_Test Data_...  → Track B
            #   8232-1_196_TA_Test Data_... → Track A
            _track_match = re.search(r'_T([A-Z])_', file_path.name)
            sys_b_track_id = (
                f"Track {_track_match.group(1)}"
                if _track_match
                else "default"
            )

            # Same two paths as System A: route test-sweep-only files into
            # untrimmed_* so they aren't dropped (prior behavior) and aren't
            # mis-labeled as trim results.
            if trimmed_sheet:
                track_data = self._extract_track_data(
                    xl, file_path, trimmed_sheet, untrimmed_sheet,
                    SystemType.B, sys_b_track_id
                )
            else:
                track_data = self._extract_untrimmed_only_track(
                    xl, file_path, untrimmed_sheet, SystemType.B, sys_b_track_id
                )

            if track_data:
                track_data["trim_pass_count"] = trim_pass_count
                start_row = track_data.pop("start_row", None)
                if track_data.get("is_untrimmed_only"):
                    # See the matching comment in _extract_system_a_tracks --
                    # same gap, same fix.
                    start_row = None
                track_data["trim_passes"] = self._read_trim_passes(
                    xl, SystemType.B, sys_b_track_id, start_row, recipes,
                    exclude_sheets=(no_cut_template_sheet,)
                    if no_cut_template_sheet else (),
                    increment_frame=increment_frame, file_path=file_path)
                tracks.append(track_data)

        return tracks

    def _extract_track_data(
        self,
        xl: pd.ExcelFile,
        file_path: Path,
        trimmed_sheet: str,
        untrimmed_sheet: Optional[str],
        system_type: SystemType,
        track_id: str
    ) -> Optional[Dict[str, Any]]:
        """Extract data for a single track."""
        try:
            columns = SYSTEM_A_COLUMNS if system_type == SystemType.A else SYSTEM_B_COLUMNS
            cells = SYSTEM_A_CELLS if system_type == SystemType.A else SYSTEM_B_CELLS

            # Read trimmed data from already-open xl object
            df = pd.read_excel(xl, sheet_name=trimmed_sheet, header=None)

            # Find data start row (first row with numeric position data)
            data_start = self._find_data_start(df, columns["position"])

            if data_start is None:
                logger.warning(f"Could not find data start in {trimmed_sheet}")
                return None

            # Extract columns
            # Position column should stop at first NaN
            positions = self._get_column_data(df, columns["position"], data_start)

            if not positions:
                logger.warning(f"No position data in {trimmed_sheet}")
                return None

            if system_type == SystemType.A:
                df, positions = self._end_at_the_angle(df, positions, data_start, columns["theory_volts"],
                                                       file_path, trimmed_sheet)

            # Error column may have leading NaN values (no error at those positions)
            # Use allow_nan=True to handle this, then trim to match positions length
            errors = self._get_column_data(df, columns["error"], data_start, allow_nan=True)

            # Theory volts — needed for correct slope/angle optimization
            # Represents the ideal output at each position
            theory_volts = self._get_column_data(df, columns["theory_volts"], data_start, allow_nan=True)

            # Align positions and errors arrays — never fabricate data
            if len(errors) > len(positions):
                errors = errors[:len(positions)]
            elif len(errors) < len(positions):
                # Some files leave the error column blank for trailing rows where
                # measured and theory are still recorded. Recover those errors as
                # measured - theory (read raw to distinguish NaN from real 0)
                # before falling back to truncation.
                meas_col = columns["measured_volts"]
                thy_col = columns["theory_volts"]
                recovered = 0
                for i in range(len(errors), len(positions)):
                    row_idx = data_start + i
                    if row_idx >= len(df):
                        break
                    try:
                        m = df.iloc[row_idx, meas_col]
                        t = df.iloc[row_idx, thy_col]
                    except (IndexError, ValueError):
                        break
                    if pd.isna(m) or pd.isna(t):
                        break
                    errors.append(float(m) - float(t))
                    recovered += 1
                if recovered > 0:
                    logger.debug(
                        f"{file_path.name} [{trimmed_sheet}]: recovered "
                        f"{recovered} missing error(s) from measured-theory"
                    )
                if len(errors) < len(positions):
                    logger.warning(
                        f"SANITY: {file_path.name} [{trimmed_sheet}] "
                        f"error column ({len(errors)} pts) shorter than positions "
                        f"({len(positions)} pts) — truncating positions to match"
                    )
                    positions = positions[:len(errors)]

            # Align theory_volts to match positions length
            if theory_volts:
                if len(theory_volts) > len(positions):
                    theory_volts = theory_volts[:len(positions)]
                elif len(theory_volts) < len(positions):
                    # Extend with linear extrapolation if shorter
                    if len(theory_volts) >= 2:
                        step = theory_volts[-1] - theory_volts[-2]
                        while len(theory_volts) < len(positions):
                            theory_volts.append(theory_volts[-1] + step)
                    else:
                        theory_volts = theory_volts + [0.0] * (len(positions) - len(theory_volts))

            if not errors:
                logger.warning(f"No error data in {trimmed_sheet}")
                return None

            # Extract limit columns - use special method that preserves NaN values
            # NaN means "no spec limit" at that position (unlimited)
            num_data_points = len(positions)
            upper_limits = self._get_limit_column_data(df, columns["upper_limit"], data_start, num_data_points)
            lower_limits = self._get_limit_column_data(df, columns["lower_limit"], data_start, num_data_points)

            # 8340 dual-spec: the Lin Error sheet for model 8340 carries a SECOND
            # spec band — the wider 8340-3 ±0.05 tolerance — somewhere to the
            # right of the tight spec. Older 8340 files put it at cols 9/10;
            # newer "Optimized" files put cols 9/10 as a duplicate of the tight
            # band and place the wide band at cols 25/26 instead. Rather than
            # hard-code positions, scan for any (col, col+1) pair where the
            # median differs from the tight spec. Operators trim against the
            # tight spec; units that fail tight but pass wide are reclassified
            # to 8340-3 in the processor.
            #
            # Gated on filename model == "8340" exactly. Per domain confirmation
            # only 8340 has this dual-band layout; restricting here keeps the
            # scan from running on every System B parse and removes any chance
            # of a non-8340 file producing a false-positive wide spec that
            # could mis-trigger reclassification if the processor guard ever
            # regressed.
            upper_limits_wide = None
            lower_limits_wide = None
            linearity_spec_wide = None
            file_model, _ = self._parse_filename(file_path.name)
            if system_type == SystemType.B and file_model == "8340":
                tight_med_upper = self._median_valid(upper_limits)
                # Need most rows populated so we don't false-match a metadata
                # column that happens to have one or two +/- looking values.
                min_valid = max(5, int(num_data_points * 0.8))
                for col in range(columns["upper_limit"] + 2, df.shape[1] - 1):
                    uw = self._get_limit_column_data(df, col, data_start, num_data_points)
                    lw = self._get_limit_column_data(df, col + 1, data_start, num_data_points)
                    valid_u = [u for u in uw if u is not None and not np.isnan(u)]
                    valid_l = [l for l in lw if l is not None and not np.isnan(l)]
                    if len(valid_u) < min_valid or len(valid_l) < min_valid:
                        continue
                    med_u = float(np.median(valid_u))
                    med_l = float(np.median(valid_l))
                    if med_u <= 0 or med_l >= 0:
                        continue  # Not a +/- limit pair
                    if tight_med_upper is not None and abs(med_u - tight_med_upper) < 0.001:
                        continue  # Duplicate of tight spec, keep scanning
                    spec_wide = abs(med_u - med_l) / 2
                    # Physical sanity: a linearity spec outside ~[0.001, 0.5] V
                    # is almost certainly an unrelated numeric column (e.g.,
                    # resistance, voltage). Skip it.
                    if not (0.001 < spec_wide < 0.5):
                        continue
                    # Found a distinct second spec band.
                    upper_limits_wide = uw
                    lower_limits_wide = lw
                    linearity_spec_wide = spec_wide
                    break

            # Extract resistance and unit length from DataFrame already in memory
            trimmed_resistance = self._get_cell_from_df(df, cells["trimmed_resistance"])
            unit_length = self._get_cell_from_df(df, cells["unit_length"])

            # Read test/reference voltage — needed for slope optimization bounds
            # System A: cell B13 contains "test volts"
            # System B: derive from max theory value
            test_volts = None
            if system_type == SystemType.A:
                test_volts = self._get_cell_from_df(df, "B13")
            if test_volts is None and theory_volts:
                # Derive from theory column (works for both systems)
                valid_theory = [v for v in theory_volts if v != 0.0]
                if valid_theory:
                    test_volts = max(valid_theory)

            # Extract measured electrical angle if cell reference exists
            # For System B, the trimmed sheet (Lin Error) has a spec limit in this cell,
            # NOT the actual measured angle. Only read from System A trimmed sheets.
            measured_electrical_angle = None
            if "measured_electrical_angle" in cells and system_type != SystemType.B:
                measured_electrical_angle = self._get_cell_from_df(df, cells["measured_electrical_angle"])
            if measured_electrical_angle is None and unit_length is not None:
                measured_electrical_angle = unit_length

            # Extract untrimmed data if available
            untrimmed_positions = None
            untrimmed_errors = None
            untrimmed_resistance = None

            if untrimmed_sheet:
                try:
                    df_untrim = pd.read_excel(xl, sheet_name=untrimmed_sheet, header=None)
                    untrim_start = self._find_data_start(df_untrim, columns["position"])
                    if untrim_start is not None:
                        untrimmed_positions = self._get_column_data(df_untrim, columns["position"], untrim_start)
                        if system_type == SystemType.A:
                            df_untrim, untrimmed_positions = self._end_at_the_angle(
                                df_untrim, untrimmed_positions, untrim_start, columns["theory_volts"],
                                file_path, untrimmed_sheet)
                        # Try reading the error column first (without allow_nan
                        # so we get a clean list of real values only)
                        untrimmed_errors = self._get_column_data(df_untrim, columns["error"], untrim_start)

                        # Some models (confirmed: 1844202, 1844205) record the
                        # untrimmed MEASURED column at DOUBLE the resolution of the
                        # position/theory/error grid — e.g. measured has 63 points
                        # (step 0.025) while position/theory have 32 (step 0.05).
                        # The equipment's stored error column subtracts row-by-row
                        # (fine measured[i] - coarse theory[i]), comparing values at
                        # DIFFERENT physical positions from the 2nd point on, which
                        # produces a garbage error ramp (pre-trim sigma ~1.6 instead
                        # of ~0.1). Detect the 2x case and recompute the error by
                        # pairing each coarse point with its true measured sample:
                        # coarse position[i] == fine measured[2i]. For the matched-
                        # resolution models (the other 28) this branch never fires,
                        # so their pre-trim values are untouched.
                        measured_full = self._get_column_data(
                            df_untrim, columns["measured_volts"], untrim_start
                        )
                        theory_coarse = self._get_column_data(
                            df_untrim, columns["theory_volts"], untrim_start
                        )
                        n_pos = len(untrimmed_positions)
                        if (n_pos > 1
                                and len(theory_coarse) >= n_pos
                                and len(measured_full) >= 2 * n_pos - 2):
                            recomputed = []
                            for i in range(n_pos):
                                mi = 2 * i
                                if mi >= len(measured_full):
                                    break
                                recomputed.append(measured_full[mi] - theory_coarse[i])
                            if len(recomputed) == n_pos:
                                untrimmed_errors = recomputed
                                logger.debug(
                                    f"{file_path.name} [{untrimmed_sheet}]: untrimmed "
                                    f"measured is 2x grid resolution "
                                    f"({len(measured_full)} vs {n_pos} pts) — recomputed "
                                    f"pre-trim error from position-matched measured-theory"
                                )

                        # If the error column is empty or too short, compute
                        # errors as measured - theory.  Pre-trim sheets often
                        # have no pre-calculated error column at all.
                        if len(untrimmed_errors) < len(untrimmed_positions):
                            meas_col = columns["measured_volts"]
                            thy_col = columns["theory_volts"]
                            recovered = []
                            for idx in range(len(untrimmed_positions)):
                                row_idx = untrim_start + idx
                                if row_idx >= len(df_untrim):
                                    break
                                try:
                                    m = df_untrim.iloc[row_idx, meas_col]
                                    t_val = df_untrim.iloc[row_idx, thy_col]
                                    if pd.isna(m) or pd.isna(t_val):
                                        break
                                    recovered.append(float(m) - float(t_val))
                                except (IndexError, ValueError):
                                    break
                            # Use recovered errors if we got more data than the
                            # original error column
                            if len(recovered) > len(untrimmed_errors):
                                untrimmed_errors = recovered
                                logger.debug(
                                    f"Recovered {len(recovered)} untrimmed errors "
                                    f"from measured-theory"
                                )

                        # Align lengths
                        if len(untrimmed_errors) > len(untrimmed_positions):
                            untrimmed_errors = untrimmed_errors[:len(untrimmed_positions)]
                        elif len(untrimmed_errors) < len(untrimmed_positions):
                            untrimmed_positions = untrimmed_positions[:len(untrimmed_errors)]

                        # Only keep if we actually got data
                        if not untrimmed_positions or not untrimmed_errors:
                            untrimmed_positions = None
                            untrimmed_errors = None
                    untrimmed_resistance = self._get_cell_from_df(df_untrim, cells["untrimmed_resistance"])
                    # For System B, measured electrical angle is in the "test" (untrimmed)
                    # sheet at K1, not in the trimmed sheet where it reads a spec limit
                    if system_type == SystemType.B and "measured_electrical_angle" in cells:
                        mea_from_untrim = self._get_cell_from_df(df_untrim, cells["measured_electrical_angle"])
                        if mea_from_untrim is not None:
                            measured_electrical_angle = mea_from_untrim
                    del df_untrim  # Free memory immediately
                except Exception as e:
                    logger.debug(f"Could not read untrimmed sheet: {e}")

            # Extract station compensation value before freeing df
            station_compensation = None
            if "compensation" in cells:
                if system_type == SystemType.B:
                    # System B compensation is on the "Lin Chart" sheet, not the data sheet
                    from laser_trim_analyzer.utils.constants import SYSTEM_B_COMPENSATION_SHEET
                    try:
                        comp_sheet = SYSTEM_B_COMPENSATION_SHEET
                        if comp_sheet in xl.sheet_names:
                            df_comp = pd.read_excel(xl, sheet_name=comp_sheet, header=None, nrows=5)
                            station_compensation = self._get_cell_from_df(df_comp, cells["compensation"])
                            del df_comp
                    except Exception as e:
                        logger.debug(f"Could not read LTS compensation from Lin Chart: {e}")
                else:
                    # System A: compensation cell is on the same sheet we already have loaded
                    station_compensation = self._get_cell_from_df(df, cells["compensation"])

            del df  # Free memory immediately

            # Sanity checks on extracted data
            self._validate_track_data(
                file_path, trimmed_sheet, track_id,
                positions, errors, upper_limits, lower_limits
            )

            # Calculate travel length
            travel_length = max(positions) - min(positions) if positions else 0.001
            if travel_length == 0.0:
                travel_length = 0.001  # Degenerate track with constant position

            # Calculate linearity spec from limits
            # Note: Some positions may have NaN limits intentionally (no spec for that portion of travel)
            # We preserve NaN values - they mean "unlimited" at that position
            linearity_spec = self._calculate_linearity_spec(upper_limits, lower_limits)

            # Plausibility guard. A bad limit column yields a spec that is
            # silently wrong rather than obviously missing, so it is recorded
            # and carried forward instead of being used to grade linearity.
            linearity_spec_warning = self._validate_limit_columns(
                upper_limits, lower_limits, linearity_spec
            )
            if linearity_spec_warning:
                logger.warning(
                    f"{file_path.name} [{trimmed_sheet}]: {linearity_spec_warning}. "
                    f"Computed spec {linearity_spec:.4g} is NOT trustworthy; "
                    f"linearity will be recorded as indeterminate, not passing."
                )

            return {
                "track_id": track_id,
                "positions": positions,
                "errors": errors,
                "upper_limits": upper_limits,
                "lower_limits": lower_limits,
                "upper_limits_wide": upper_limits_wide,
                "lower_limits_wide": lower_limits_wide,
                "linearity_spec_wide": linearity_spec_wide,
                "untrimmed_positions": untrimmed_positions,
                "untrimmed_errors": untrimmed_errors,
                "travel_length": travel_length,
                "linearity_spec": linearity_spec,
                "linearity_spec_warning": linearity_spec_warning,
                "unit_length": unit_length,
                "untrimmed_resistance": untrimmed_resistance,
                "trimmed_resistance": trimmed_resistance,
                "measured_electrical_angle": measured_electrical_angle,
                "station_compensation": station_compensation,
                "theory_volts": theory_volts,
                "test_volts": test_volts,
                # Internal bookkeeping only — popped off by the caller before
                # the track dict is kept. Trim-pass sweeps normally share
                # THIS sheet's header layout, so the caller reuses this
                # instead of recomputing it per pass (see _read_trim_passes)
                # — but only when this dict came from a real trimmed sheet.
                # When it came via _extract_untrimmed_only_track, the
                # `trimmed_sheet` parameter above IS the untrimmed sheet
                # (that helper has no real trimmed sheet to pass), so this
                # data_start belongs to the untrimmed sheet's layout, not
                # any pass sheet — the caller must discard it rather than
                # reuse it for passes.
                "start_row": data_start,
            }

        except Exception as e:
            logger.error(
                f"Error extracting track data from {trimmed_sheet}: {e}",
                exc_info=True,
            )
            return None

    # "<sec> <trk> <rest>" — the same grouping trim_passes._A uses to find a
    # track's pass sheets, kept as a separate pattern here because that one
    # is a private module detail, not part of the committed interface.
    # "rest" ends in the TRM token when the sheet is named after the recipe
    # it used, e.g. "SEC1 TRK1 2 TRM2" -> rest="2 TRM2" -> trm="TRM2".
    _PASS_SHEET_RE = re.compile(r"^(?P<sec>\S+)\s+(?P<trk>TRK\d)\s+(?P<rest>.+)$", re.I)

    @staticmethod
    def _recipe_for_pass(
        sheet: str, idx: int, recipes: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Join one pass sheet to its Trim Parameters recipe.

        Recipes are labelled "<SEC>-<TRK>-<TRM>" (e.g. "SEC1-TRK1-TRM2", one
        column per pass across every track in the file). Pass count and
        recipe count can disagree: a later pass may reuse an earlier
        recipe verbatim rather than get a new one. Confirmed on
        dlts_8232-1_243.xls, which has 3 pass sheets ("SEC1 TRK1 1 TRM1",
        "SEC1 TRK1 2 TRM2", "SEC1 TRK1 3 TRM2") but only 2 recipes
        ("SEC1-TRK1-TRM1", "SEC1-TRK1-TRM2") — pass 3 reuses TRM2's recipe.
        Position in the pass list can't express that reuse (position 3 has
        no recipe at all), so whenever the sheet name carries a TRM token
        it is joined by that label instead. This also makes the join
        track-safe on multi-track files, where a raw position into the
        combined recipe list would drift across tracks.

        Only sheets with no TRM token at all — System B's "Trim 1"/
        "Trim 2"/"Lin Error", or a plain-numbered System A intermediate
        sheet under the older naming convention — fall back to position.
        """
        m = ExcelParser._PASS_SHEET_RE.match(sheet.strip())
        if m:
            parts = m.group("rest").split()
            if parts and parts[-1].upper().startswith("TRM"):
                label = (f"{m.group('sec').upper()}-{m.group('trk').upper()}"
                         f"-{parts[-1].upper()}")
                for recipe in recipes:
                    if str(recipe.get("label", "")).strip().upper() == label:
                        return recipe
                return {}  # named its own recipe, but nothing matched — don't guess
        if 0 < idx <= len(recipes):
            return recipes[idx - 1]
        return {}

    def _first_pass_start_row(
        self, xl: pd.ExcelFile, system_type: SystemType, sheet: str
    ) -> Optional[int]:
        """Header-row offset for one pass sheet, computed fresh against it.

        Only used when the caller has no start_row already computed against
        this track's own trimmed sheet — the untrimmed-only path never reads
        one, since there is no trimmed sheet to read. Never raises: an
        unreadable sheet and a readable one with no findable data start both
        just yield None, and the caller treats either as "don't guess."
        """
        columns = SYSTEM_A_COLUMNS if system_type == SystemType.A else SYSTEM_B_COLUMNS
        try:
            df = pd.read_excel(xl, sheet_name=sheet, header=None)
        except Exception:
            return None
        return self._find_data_start(df, columns["position"])

    # Laser 1's pass sheets: "Trim 1", "Trim 2", ... (never "Lin Error").
    _TRIM_N_RE = re.compile(r"^trim\s+(\d+)$", re.I)

    # A capture the workbook's own VOLTAGES sheet contradicts: stored as "not captured"
    # (all three SQL NULL, see _write_trim_passes), never as curves on the wrong positions.
    _REFUSED_INCREMENT_VOLTS: Final = {"increment_volts": None,
                                       "increment_volts_first_row": None,
                                       "increment_volts_truncated": None}

    @staticmethod
    def _voltages_sheet(xl: pd.ExcelFile, file_path: Optional[Path]) -> Optional[pd.DataFrame]:
        """Laser 1's own `VOLTAGES` sheet, or None when the workbook has none or it will
        not read -- the same read, and the same None, as
        `scripts/backfill_increment_volts.py` (a capture then cannot be checked, and is
        stored as it always was). Never raises."""
        try:
            if "VOLTAGES" not in xl.sheet_names:
                return None
            return pd.read_excel(xl, sheet_name="VOLTAGES", header=None)
        except Exception:
            logger.debug("Could not read VOLTAGES in %s",
                         file_path.name if file_path else "this workbook", exc_info=True)
            return None

    def _increment_volts_for(
        self, xl: pd.ExcelFile, sheet: str, trimvolts: Dict[int, str],
        increment_frame: Tuple[Optional[int], Optional[int]], track_id: str,
        volts: Optional[pd.DataFrame] = None, file_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Laser 1's `TrimVolts N` capture for the pass sheet `Trim N`, or {}.

        Never raises, and {} leaves the pass exactly as it was before this
        capture existed: a failure here must cost the three new keys, never
        the `Trim N` sweep read beside them. `Lin Error` has no TrimVolts, and
        a touch-up file legitimately has none for a real `Trim N` (1 file in
        4,972), so absence is not news -- DEBUG, like a sheet that won't read.

        Held to the workbook's own placement before it is kept (2026-09-24, the
        final review): laser 1 writes each `TrimVolts N` column's last reading
        into `VOLTAGES` column N at that column's position row, so a capture
        `core.trim_passes.voltages_placement` calls "misplaced" sits on the wrong
        positions -- the start-row rule is proven on 8340-1 alone, and 4,311 work
        files name a Points From Start that differs from their ignored counts. It
        is refused: all three keys None, so the pass stores NO curves (SQL NULL)
        and a WARNING names the file and sheet; a wrong position is worse than
        none. "placed" and "uncheckable" (no VOLTAGES sheet, or not this column)
        are kept as before. The SAME function, called the same way, decides for
        `scripts/backfill_increment_volts.py` -- one rule on both paths. `volts`
        is that sheet, read once per workbook by the caller (None: none there).
        """
        m = self._TRIM_N_RE.match(sheet.strip())
        if not m:
            return {}
        n = int(m.group(1))
        tv_sheet = trimvolts.get(n)
        if tv_sheet is None:
            logger.debug("No TrimVolts%d sheet beside %r (track %s)", n, sheet, track_id)
            return {}
        try:
            df = pd.read_excel(xl, sheet_name=tv_sheet, header=None)
            first_row, window = increment_frame
            cap = _tp.read_increment_volts(df, first_row, window)
            curves = cap["increment_volts"]
            if any(curves):
                pc = _tp.voltages_placement(
                    curves, cap["increment_volts_first_row"], volts, n)
                if pc.result == "misplaced":
                    fr = cap["increment_volts_first_row"]
                    logger.warning(
                        "%s TrimVolts capture REFUSED for %r in %s: %s -- stored with no "
                        "curves; a wrong position is worse than none",
                        laser_label(SystemType.B), sheet,
                        file_path.name if file_path else "this workbook",
                        "the file names no start row for it (Points From Start/End or "
                        "Initial/Ending Points Ignored), so VOLTAGES cannot confirm any "
                        "position" if fr is None else
                        f"the workbook's own VOLTAGES sheet contradicts placing it at "
                        f"first_row {fr} ({pc.bad} of {pc.live_count} curves off, "
                        f"{pc.matched} matched)")
                    return dict(self._REFUSED_INCREMENT_VOLTS)
            return cap
        except Exception:
            logger.debug("Could not read %r beside %r (track %s)", tv_sheet, sheet,
                         track_id, exc_info=True)
            return {}

    def _read_trim_passes(
        self, xl: pd.ExcelFile, system_type: SystemType, track_id: str,
        start_row: Optional[int], recipes: List[Dict[str, Any]],
        exclude_sheets: Sequence[str] = (),
        increment_frame: Tuple[Optional[int], Optional[int]] = (None, None),
        file_path: Optional[Path] = None,
    ) -> List[Dict[str, Any]]:
        """Sweeps for every pass after the untrimmed one, each joined to its recipe.

        `exclude_sheets` names sheets that are NOT passes for this track, even
        though they carry a pass sheet's name. The pass list is re-derived here
        from the workbook's own sheet names (`_tp.pass_sheets`), so a caller
        that decided a sheet is not a trim result — the no-cut template in
        `_extract_system_b_tracks` — cannot express that by dropping its own
        local variable; it has to say so here. Naming the one sheet, rather
        than suppressing pass capture wholesale, is what keeps a real `Trim N`
        pass on the same file from being dropped with it.

        `start_row` is normally the header-row offset already computed for
        this track's own trimmed sheet, reused here because every pass sheet
        shares that sheet's layout. Pass None when no such value is
        trustworthy (the untrimmed-only path, which never read a trimmed
        sheet at all) — this then computes it fresh from the FIRST pass
        sheet instead of silently reusing a start_row measured against a
        different sheet's layout. If that can't be determined either, no
        passes are read: a missing field is recoverable, a silently wrong
        one — one garbage point at the head of every pass's sweep — is not.

        Never raises: a file whose pass sheets are malformed must still parse
        for everything else. Returns [] when there is nothing to read, or
        nothing trustworthy to read it with. Each pass is read in its own
        try/except so one malformed sheet is skipped rather than discarding
        every pass already read for this track — real production files are
        messy.

        System B format only: each `Trim N` pass also carries laser 1's
        `TrimVolts N` sheet as `increment_volts` (one list of readings per
        engaged position), `increment_volts_first_row` and
        `increment_volts_truncated` -- see `trim_passes.read_increment_volts`.
        `increment_frame` is (first_row, window) from the file's own Model
        Parameters. Keyed on the FORMAT the caller passes, so a laser-3 label
        never reaches it: laser 3 writes laser 2's sheets. Each capture is held
        to the workbook's own `VOLTAGES` sheet, read here ONCE per workbook (a
        System B file has one track) from the workbook already open, and only
        when it has TrimVolts sheets to check; a capture it contradicts is
        refused (see `_increment_volts_for`). `file_path` names the file in
        that refusal's WARNING.
        """
        out: List[Dict[str, Any]] = []
        try:
            sheets = _tp.pass_sheets(xl.sheet_names, system_type, track_id)
        except Exception:
            logger.warning("Could not list trim passes for track %s", track_id, exc_info=True)
            return out
        trimvolts: Dict[int, str] = {}
        if system_type == SystemType.B:
            try:
                trimvolts = _tp.trimvolts_sheets(xl.sheet_names)
            except Exception:
                logger.debug("Could not list TrimVolts sheets for track %s", track_id,
                             exc_info=True)
        if exclude_sheets:
            excluded = {s.strip().lower() for s in exclude_sheets if s}
            sheets = [(idx, name) for idx, name in sheets
                      if name.strip().lower() not in excluded]
        if not sheets:
            return out

        if start_row is None:
            start_row = self._first_pass_start_row(xl, system_type, sheets[0][1])
            if start_row is None:
                logger.warning(
                    "No trustworthy start_row for track %s's pass sheets "
                    "(first sheet %r gave none) — skipping trim_passes "
                    "rather than read them at a guessed offset",
                    track_id, sheets[0][1],
                )
                return out

        volts = (self._voltages_sheet(xl, file_path)
                 if system_type == SystemType.B and trimvolts else None)

        for idx, sheet in sheets:
            try:
                df = pd.read_excel(xl, sheet_name=sheet, header=None)
                entry: Dict[str, Any] = {"pass_index": idx, "sheet": sheet}
                entry.update(_tp.read_pass(df, system_type, start_row))
                recipe = self._recipe_for_pass(sheet, idx, recipes)
                entry.update({k: v for k, v in recipe.items() if k not in entry})
                if system_type == SystemType.B:
                    entry.update(self._increment_volts_for(
                        xl, sheet, trimvolts, increment_frame, track_id,
                        volts=volts, file_path=file_path))
            except Exception:
                logger.warning(
                    "Could not read trim pass %r for track %s", sheet, track_id,
                    exc_info=True,
                )
                continue
            out.append(entry)
        return out

    def _extract_untrimmed_only_track(
        self,
        xl: pd.ExcelFile,
        file_path: Path,
        untrimmed_sheet: str,
        system_type: SystemType,
        track_id: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Extract a track from a file that has only a test-sweep sheet (no trim runs).

        Routes the test-sweep data into the untrimmed_* fields and leaves the
        trimmed_* fields empty. Caller is responsible for setting trim_pass_count=0
        and skipping the analyzer downstream.
        """
        # Load-bearing invariant: this helper relies on untrimmed_resistance
        # and trimmed_resistance being aliased to the same cell so reading
        # the test sweep returns the untrimmed value through either mapping.
        # If someone splits these without updating this helper, the original
        # mislabeling bug returns silently — assert to fail loudly instead.
        cells = SYSTEM_A_CELLS if system_type == SystemType.A else SYSTEM_B_CELLS
        assert cells["untrimmed_resistance"] == cells["trimmed_resistance"], (
            f"{system_type} cell mapping must alias untrimmed_resistance and "
            f"trimmed_resistance to the same cell for the untrimmed-only "
            f"extraction path to work correctly. Got "
            f"untrimmed={cells['untrimmed_resistance']!r}, "
            f"trimmed={cells['trimmed_resistance']!r}."
        )

        # Read by treating the untrimmed sheet as the data sheet, then move
        # the resulting fields from trimmed_* → untrimmed_*. This keeps the
        # extraction logic in one place (_extract_track_data) and avoids
        # duplicating ~200 lines of pandas reads / sanity checks.
        #
        # The sheet is passed as BOTH arguments on purpose. As the trimmed
        # argument it supplies the limits, spec and metadata; as the untrimmed
        # argument it goes through _extract_track_data's pre-trim reader, which
        # is the only one that RECOVERS the error column from measured - theory.
        # That matters because a station that made no cut writes a literal 0.0
        # down the whole error column of the test sweep as well (75 of the 136
        # no-cut files in the LTS development slice), while the true
        # measured - theory difference on those same files reaches 0.19 V.
        # Reading the sheet only as a trimmed sheet takes the zeros at face
        # value and hands the app a flawless-looking pre-trim sweep — the same
        # class of silent falsehood this path exists to prevent.
        raw = self._extract_track_data(
            xl, file_path, untrimmed_sheet, untrimmed_sheet, system_type, track_id
        )
        if raw is None:
            return None

        # The cell mapped as "trimmed_resistance" was just read from the test
        # sweep, where that cell semantically holds the untrimmed resistance.
        # Promote it to untrimmed_resistance and clear the trimmed value.
        if raw.get("untrimmed_resistance") is None:
            raw["untrimmed_resistance"] = raw.get("trimmed_resistance")
        raw["trimmed_resistance"] = None

        # System B fixup: _extract_track_data skips reading K1 from the trimmed
        # sheet for System B (because Lin Error.K1 holds a spec limit, not the
        # measured angle). The test sheet's K1 IS the measured angle though, so
        # read it directly here. Without this, untrimmed-only B-files fall
        # through to the unit_length (= theoretical L1) fallback.
        #
        # Now REDUNDANT but deliberately kept: since this helper passes its
        # sheet as the untrimmed argument too, _extract_track_data's pre-trim
        # branch already re-reads K1 from this very sheet and sets the same
        # value. Kept because it is idempotent and because it is the only thing
        # that would still hold the angle if that argument were ever changed
        # back — the cost is one extra read of a sheet already in memory.
        if system_type == SystemType.B and "measured_electrical_angle" in cells:
            try:
                df_untrim = pd.read_excel(xl, sheet_name=untrimmed_sheet, header=None)
                mea = self._get_cell_from_df(df_untrim, cells["measured_electrical_angle"])
                if mea is not None:
                    raw["measured_electrical_angle"] = mea
                del df_untrim
            except Exception as e:
                logger.debug(f"Could not re-read K1 for untrimmed-only B file: {e}")

        # Move position/error arrays into the untrimmed slots so the analyzer
        # sees no trim result. Keep upper_limits/lower_limits — they're aligned
        # with the (now-untrimmed) positions and are used by the chart to draw
        # the spec band as a reference. Pass/fail logic is skipped for
        # untrimmed-only tracks via the is_untrimmed_only flag, so retaining
        # the limits has no effect on judgment.
        # WHICH of the two reads to keep. The sheet was read twice (see above): the trimmed reader
        # tolerates blanks and keeps every row, but takes a literal 0.0 at face value; the pre-trim
        # reader recovers the error from measured - theory, but STOPS at the first blank in either
        # column, so one dropped cell can cut a 40-point sweep to 5 (demonstrated, final review
        # 2026-09-20). Keep the LONGER array -- more of the part measured -- and on a tie keep the
        # recovered one, which is what makes a no-cut file's real sweep survive its column of zeros.
        pre_n = len(raw.get("untrimmed_errors") or ())
        trimmed_n = len(raw.get("errors") or ())
        if trimmed_n > pre_n:
            if pre_n:
                logger.warning(
                    "SANITY: %s [%s] track %s: the recovered pre-trim sweep stops at %d of %d points "
                    "(a dropped cell in the measured or theory column) — keeping the full-length read",
                    file_path.name, untrimmed_sheet, track_id, pre_n, trimmed_n)
            raw["untrimmed_positions"] = raw.get("positions")
            raw["untrimmed_errors"] = raw.get("errors")
        else:
            if raw.get("untrimmed_positions") is None:
                raw["untrimmed_positions"] = raw.get("positions")
            if raw.get("untrimmed_errors") is None:
                raw["untrimmed_errors"] = raw.get("errors")
        raw["positions"] = None
        raw["errors"] = None

        # The promotion above promises the limits are "aligned with the
        # (now-untrimmed) positions", and downstream code zips them. Make that
        # true rather than usually-true. The two readers size their arrays
        # independently: the trimmed reader sizes limits/theory to
        # len(positions), while the pre-trim reader truncates
        # untrimmed_positions to len(untrimmed_errors). They diverge on a sweep
        # whose columns do not all end together — the measured column stopping
        # early, with a blank in the error column at that same row, is enough.
        # Every corpus track happens to be aligned today, so this is structural
        # rather than observed; a mismatch that reached the chart would pair
        # each error with some other position's spec band.
        # The limits are NOT in this tuple: `Processor` builds the untrimmed-only TrackData without
        # them, so they never reach the database on this path, and letting a limit array shorten the
        # stored sweep would trade a real measurement for the alignment of something discarded.
        per_point = ("untrimmed_positions", "untrimmed_errors", "theory_volts")
        # `if raw.get(k)`, not `is not None`: an EMPTY array carries no alignment information, and
        # letting one in made it the shortest, so every other array was cut to nothing. `theory_volts`
        # is the one that can legitimately be empty (a theory column that reads as no numbers at all) --
        # two real corpus files, Test Station/8504-2 shop34 and shop35, lost their whole 23-point sweep
        # that way. An array with no data cannot decide the length of the arrays that have some.
        lengths = {k: len(raw[k]) for k in per_point if raw.get(k)}
        if len(set(lengths.values())) > 1:
            shortest = min(lengths.values())
            logger.warning(
                "SANITY: %s [%s] track %s: per-point arrays disagree in length "
                "(%s) — truncating every one to the shortest (%d) so the spec "
                "band stays aligned with the sweep it grades",
                file_path.name, untrimmed_sheet, track_id,
                ", ".join(f"{k}={n}" for k, n in sorted(lengths.items())),
                shortest,
            )
            for key in lengths:
                raw[key] = raw[key][:shortest]

        raw["is_untrimmed_only"] = True
        return raw

    def _validate_track_data(
        self,
        file_path: Path,
        sheet_name: str,
        track_id: str,
        positions: List[float],
        errors: List[float],
        upper_limits: List[Optional[float]],
        lower_limits: List[Optional[float]],
    ) -> None:
        """
        Validate extracted track data for sanity. Logs warnings for suspect data.

        Checks:
        1. Positions should be mostly monotonically increasing
        2. Errors should be small (linearity errors, not resistance values)
        3. Upper limits should be >= lower limits where both exist
        4. Data arrays should have reasonable length
        """
        fname = file_path.name

        # Check 1: Position monotonicity
        if len(positions) > 2:
            increasing = sum(1 for i in range(1, len(positions)) if positions[i] > positions[i-1])
            ratio = increasing / (len(positions) - 1)
            if ratio < 0.8:
                logger.warning(
                    f"SANITY: {fname} [{sheet_name}] track {track_id}: "
                    f"positions not monotonically increasing ({ratio:.0%} increasing). "
                    f"Possible wrong column mapping."
                )

        # Check 2: Error plausibility - linearity errors are typically < 1.0
        if errors:
            max_abs_error = max(abs(e) for e in errors)
            median_abs_error = sorted(abs(e) for e in errors)[len(errors) // 2]
            if max_abs_error > 10.0:
                logger.warning(
                    f"SANITY: {fname} [{sheet_name}] track {track_id}: "
                    f"max error = {max_abs_error:.3f} (expected < 1.0). "
                    f"Possible wrong column — reading resistance or voltage instead of linearity error?"
                )
            elif median_abs_error > 1.0:
                logger.warning(
                    f"SANITY: {fname} [{sheet_name}] track {track_id}: "
                    f"median error = {median_abs_error:.3f} (expected < 0.1). "
                    f"Error values seem unusually large."
                )

        # Check 3: Limit consistency - upper should be >= lower
        if upper_limits and lower_limits:
            inversions = 0
            checked = 0
            for u, l in zip(upper_limits, lower_limits):
                if u is not None and l is not None:
                    checked += 1
                    if u < l:
                        inversions += 1
            if inversions > 0:
                logger.warning(
                    f"SANITY: {fname} [{sheet_name}] track {track_id}: "
                    f"{inversions}/{checked} limit inversions (upper < lower). "
                    f"Possible swapped limit columns."
                )

        # Check 4: Position spacing regularity — equipment reads at fixed intervals
        # so spacing between consecutive positions should be consistent.
        # Large gaps suggest missing data points.
        if len(positions) > 10:
            spacings = [positions[i] - positions[i-1] for i in range(1, len(positions))]
            positive_spacings = [s for s in spacings if s > 0]
            if positive_spacings:
                from statistics import median
                median_spacing = median(positive_spacings)
                if median_spacing > 0:
                    # Flag points where spacing is >2.5x the median (a gap)
                    gaps = []
                    for i, s in enumerate(spacings):
                        if s > 2.5 * median_spacing:
                            gaps.append((i + 1, positions[i], positions[i + 1], s))
                    if gaps:
                        gap_details = "; ".join(
                            f"idx {g[0]}: {g[1]:.1f}->{g[2]:.1f} (gap={g[3]:.2f}, expected~{median_spacing:.2f})"
                            for g in gaps[:5]  # Show first 5
                        )
                        logger.warning(
                            f"SANITY: {fname} [{sheet_name}] track {track_id}: "
                            f"{len(gaps)} position gap(s) detected — {gap_details}"
                        )

        # Check 5: Reasonable data length (typical trim files have 20-500 data points)
        n = len(positions)
        if n < 5:
            logger.warning(
                f"SANITY: {fname} [{sheet_name}] track {track_id}: "
                f"only {n} data points (expected 20+). File may be incomplete."
            )
        elif n > 5000:
            logger.warning(
                f"SANITY: {fname} [{sheet_name}] track {track_id}: "
                f"{n} data points (expected < 1000). Possible header row included in data."
            )

    @staticmethod
    def _end_at_the_angle(df: pd.DataFrame, positions: List[float], data_start: int, theory_col: int,
                          file_path: Path, sheet: str) -> Tuple[pd.DataFrame, List[float]]:
        """A laser 2/3 sweep sheet, ended where the unit's angle ends.

        James, 2026-12-18: "i would only drop points that are past the angle or 10v". The last
        rows whose theory is above the sheet's own test voltage are past the angle; they carry
        limits, so they were graded, and units failed on a place the unit was never meant to
        reach (8492: 4.57 V read at a theory of 10.06 V; 8863: the last counted point at
        10.04 V). `trim_passes.rows_in_angle` is the rule and its evidence. The rows are BLANKED
        in the frame (a copy), not just dropped from the positions, so the error, theory and
        limit columns read below all end with the angle -- but only from column C on: columns A
        and B hold the sheet's settings (length B8, test volts B13), which on a short sweep sit
        below its last row and must survive. Returns (df, positions) unchanged when the sheet
        states no test voltage or nothing lies past it.
        """
        n = len(positions)
        theory: List[Any] = []
        for r in range(data_start, data_start + n):
            theory.append(df.iat[r, theory_col] if r < df.shape[0] and theory_col < df.shape[1] else None)
        kept = _tp.rows_in_angle(theory, _tp.sheet_test_volts(df))
        if kept >= n:
            return df, positions
        # ONE line at INFO per sheet, so a rebuild log shows how often this happened.
        # "past the test voltage" is a STABLE phrase -- tests and log searches use it.
        dropped = n - kept
        logger.info(
            "%s [%s]: %d row%s past the test voltage (past the unit's angle) %s not a sweep point — dropped",
            file_path.name, sheet, dropped, "" if dropped == 1 else "s",
            "is" if dropped == 1 else "are")
        cut = df.astype(object)                  # a copy; object, so a blank fits any column
        cut.iloc[data_start + kept:, 2:] = np.nan
        return cut, positions[:kept]

    def _find_data_start(self, df: pd.DataFrame, position_col: int) -> Optional[int]:
        """Find the first row with numeric data."""
        for i in range(min(20, len(df))):
            try:
                value = df.iloc[i, position_col]
                # Check for numeric types including numpy scalars.
                # In numpy >= 2.0, np.int64/np.float64 no longer inherit
                # from Python int/float, so we must also check np.number.
                if pd.notna(value) and isinstance(value, (int, float, np.integer, np.floating)):
                    return i
            except (IndexError, ValueError):
                continue
        return None

    def _get_column_data(self, df: pd.DataFrame, col_idx: int, start_row: int, allow_nan: bool = False) -> List[float]:
        """
        Extract numeric data from a column.

        Args:
            df: DataFrame to extract from
            col_idx: Column index
            start_row: Starting row
            allow_nan: If True, replace NaN with 0.0 instead of stopping. Used for error columns
                       that may have leading NaN values (no error data for first few positions)

        Returns:
            List of float values
        """
        data = []
        consecutive_nan = 0
        for i in range(start_row, len(df)):
            try:
                value = df.iloc[i, col_idx]
                if pd.notna(value):
                    data.append(float(value))
                    consecutive_nan = 0
                elif allow_nan:
                    # Preserve NaN as float('nan') rather than coercing to 0.0.
                    # An equipment blank/dropout in an error column must not be
                    # silently treated as "in-spec" — _count_fail_points has a
                    # NaN guard that conservatively treats NaN as a fail point.
                    data.append(float('nan'))
                    consecutive_nan += 1
                    # 10+ consecutive NaN means end of data; trim them so they
                    # don't get counted as fail points past the real signal.
                    # Trigger at >= 10 so 10-trailing-NaN runs are also trimmed
                    # (was > 10, which left up to 10 NaN values in the array).
                    if consecutive_nan >= 10:
                        # Remove the trailing NaN placeholders
                        data = data[:-consecutive_nan]
                        break
                else:
                    break  # Stop at first empty cell
            except (ValueError, TypeError):
                break
        return data

    def _get_limit_column_data(self, df: pd.DataFrame, col_idx: int, start_row: int, num_rows: int) -> List[Optional[float]]:
        """
        Extract limit data from a column, preserving NaN values.

        NaN in spec limit columns means "no specification" (unlimited) at that position.
        This is different from position/error columns where NaN means end of data.
        """
        data = []
        for i in range(start_row, start_row + num_rows):
            if i >= len(df):
                data.append(None)
                continue
            try:
                value = df.iloc[i, col_idx]
                if pd.notna(value):
                    data.append(float(value))
                else:
                    data.append(None)  # Preserve NaN as None (no limit at this position)
            except (ValueError, TypeError):
                data.append(None)
        return data

    def _get_cell_from_df(self, df: pd.DataFrame, cell_ref: str) -> Optional[float]:
        """
        Get cell value from DataFrame already in memory - no file read.

        Args:
            df: DataFrame to extract from
            cell_ref: Excel-style cell reference (e.g., "A1", "B5")

        Returns:
            Float value or None
        """
        try:
            match = re.match(r'^([A-Z]+)(\d+)$', cell_ref.upper())
            if not match:
                return None

            col_letters, row_num = match.groups()

            # Convert column letters to index
            col_idx = 0
            for char in col_letters:
                col_idx = col_idx * 26 + (ord(char) - ord('A')) + 1
            col_idx -= 1

            row_idx = int(row_num) - 1

            if row_idx < len(df) and col_idx < len(df.columns):
                value = df.iloc[row_idx, col_idx]
                if pd.notna(value):
                    return float(value)

            return None

        except Exception:
            return None

    def _median_valid(self, values: Optional[List[float]]) -> Optional[float]:
        """Median of a limit column, ignoring None/NaN. Returns None if empty."""
        if not values:
            return None
        valid = [v for v in values if v is not None and not np.isnan(v)]
        return float(np.median(valid)) if valid else None

    # ------------------------------------------------------------------
    # Linearity spec plausibility guard
    # ------------------------------------------------------------------
    # A limit column pair is only a usable spec band if it is (a) a genuine
    # +/- band, (b) internally consistent, and (c) physically sensible.
    # Real files violate all three, so the spec that comes out of a bad
    # column must never be used to grade a customer disposition:
    #
    #   8888  (13 tracks) - Excel fill-handle "Fill Series" ran down the
    #         Upper/Lower Lin Lim columns when the template was built, so
    #         the cells hold 0.03 x23 then 1.03, 2.03 ... 148.03. The median
    #         of that is 63.03, a 63 V "spec" that passes everything.
    #   8094-2 (1 track) - same fill-series artifact, median 1.025 vs 0.025.
    #   8097  (5 tracks) - lower limit stored as +0.005 instead of -0.005,
    #         so upper-lower collapses to a spec of exactly 0.0.
    #   6952  (1 track) - the position column landed in upper_limits.
    #   7965  (1 track) - lower limit jumps between -0.05, 0.0, 0.02, 0.05.
    #
    # Thresholds are measured, not guessed. Across all 102,333 tracks that
    # carry limit data in the production DB these three checks flag exactly
    # those 21 tracks and nothing else. Headroom on real data:
    #   - median/mode disagreement: worst legitimate track is 7.14x
    #     (6607), so 20x leaves 2.8x of headroom and still sits 2x below
    #     the lowest true defect (8094-2 at 41x).
    #   - absolute range: model 8802 ("Every deg") legitimately runs a
    #     1.0 V spec, so the ceiling has to clear 1.0; 2.0 does.
    LINEARITY_SPEC_ABS_MIN: Final[float] = 0.0001
    LINEARITY_SPEC_ABS_MAX: Final[float] = 2.0
    LINEARITY_SPEC_MAX_DISAGREEMENT: Final[float] = 20.0

    def _validate_limit_columns(
        self,
        upper_limits: List[Optional[float]],
        lower_limits: List[Optional[float]],
        spec: float,
    ) -> Optional[str]:
        """
        Check that a limit column pair really describes a spec band.

        Returns None when the band is usable, otherwise a human-readable
        reason. A reason means the computed ``spec`` is not trustworthy and
        linearity must not be graded against it.
        """
        valid_upper = [u for u in upper_limits if u is not None and not np.isnan(u)]
        valid_lower = [l for l in lower_limits if l is not None and not np.isnan(l)]
        if not valid_upper or not valid_lower:
            return None  # Absent limits are handled by _calculate_linearity_spec

        # (a) A spec band straddles zero. If both medians share a sign the
        # columns are offset, swapped, or sign-corrupted in the source file.
        med_upper = float(np.median(valid_upper))
        med_lower = float(np.median(valid_lower))
        if not (med_upper > 0 and med_lower < 0):
            return (
                f"limit columns are not a +/- band "
                f"(median upper={med_upper:.4g}, median lower={med_lower:.4g})"
            )

        # (b) The half-width must be representative of the column. When the
        # median and the modal half-width diverge, more than half the column
        # is something other than the spec — the median is then meaningless.
        half_widths = [
            round((u - l) / 2, 9)
            for u, l in zip(upper_limits, lower_limits)
            if u is not None and l is not None
            and not np.isnan(u) and not np.isnan(l) and (u - l) > 0
        ]
        if len(half_widths) >= 5:
            med_hw = float(np.median(half_widths))
            mode_hw = Counter(half_widths).most_common(1)[0][0]
            lo, hi = min(med_hw, mode_hw), max(med_hw, mode_hw)
            if lo > 0 and (hi / lo) > self.LINEARITY_SPEC_MAX_DISAGREEMENT:
                return (
                    f"limit column is not a consistent band "
                    f"(median half-width {med_hw:.4g} vs modal {mode_hw:.4g}, "
                    f"{hi / lo:.0f}x apart)"
                )

        # (c) Physical backstop.
        if not (self.LINEARITY_SPEC_ABS_MIN <= spec <= self.LINEARITY_SPEC_ABS_MAX):
            return (
                f"linearity spec {spec:.4g} is outside the physically "
                f"sensible range "
                f"[{self.LINEARITY_SPEC_ABS_MIN}, {self.LINEARITY_SPEC_ABS_MAX}]"
            )
        return None

    def _calculate_linearity_spec(
        self, upper_limits: List[float], lower_limits: List[float]
    ) -> float:
        """Calculate linearity spec from limits."""
        if not upper_limits or not lower_limits:
            logger.warning(
                "linearity_spec defaulting to 0.01 — no limit columns supplied. "
                "Sigma threshold and pass/fail logic may be calibrated incorrectly."
            )
            return 0.01  # Default

        # Filter valid values
        valid_upper = [u for u in upper_limits if u is not None and not np.isnan(u)]
        valid_lower = [l for l in lower_limits if l is not None and not np.isnan(l)]

        if valid_upper and valid_lower:
            # Spec is half the band width at the typical (median) position.
            # Median (not mean) is used so endpoint widening rows — common in
            # 8340-style spec sheets where rows 0 and N have intentionally
            # looser ±0.20 limits to allow physical edge variance — don't
            # inflate the headline spec value. Median picks the value that
            # actually represents the customer-facing tolerance.
            med_upper = float(np.median(valid_upper))
            med_lower = float(np.median(valid_lower))
            # abs() guards against inverted limits (upper < lower due to
            # column ordering in some file formats).  A negative spec would
            # crash Pydantic validation or invert pass/fail logic.
            return abs(med_upper - med_lower) / 2

        logger.warning(
            "linearity_spec defaulting to 0.01 — limit columns present but all "
            "values were None/NaN. Sigma threshold may be miscalibrated."
        )
        return 0.01


# =============================================================================
# File Type Detection - Distinguish Trim files from Final Test files
# =============================================================================

@shares_one_stat
def detect_file_type(file_path: Path) -> str:
    """
    Detect whether a file is a 'trim', 'final_test', or 'non_trim' file.

    Detection logic (order matters — cheapest checks first):
    1. Check filename for non-trim patterns (scrap, noise, smoothness)
    2. Check filename for Rout_ prefix (Format 2 final test)
    3. Check filename for FT pattern (model final serial)
    4. Check filename for trim indicators (_Trimmed, etc.)
    5. Open file and check sheet names for trim/FT patterns
    6. Check sheet structure — reject files without expected trim data sheets

    Args:
        file_path: Path to Excel file

    Returns:
        'trim', 'final_test', or 'non_trim'
    """
    file_path = Path(file_path)
    filename = file_path.name
    filename_lower = filename.lower()

    # --- Filename-based checks (fast, no file I/O needed) ---

    # Check for Output Smoothness files first (before non-trim check)
    if '_os_' in filename_lower:
        logger.debug(f"Detected smoothness file (_OS_ in filename): {filename}")
        return "smoothness"

    # Check for non-trim files first — scrap, noise, smoothness tests
    # These files contaminate the database if processed as trim data
    for pattern in NON_TRIM_FILENAME_PATTERNS:
        if pattern in filename_lower:
            logger.debug(f"Skipping non-trim file ('{pattern}' in filename): {filename}")
            return "non_trim"

    for regex in NON_TRIM_FILENAME_REGEXES:
        if re.search(regex, filename_lower):
            logger.debug(f"Skipping non-trim file (regex '{regex}'): {filename}")
            return "non_trim"

    # Check for Rout_ prefix (Format 2 final test)
    if filename_lower.startswith(FINAL_TEST_ROUT_PREFIX.lower()):
        logger.debug(f"Detected final_test (Rout_ prefix): {filename}")
        return "final_test"

    # Check for FT filename pattern: "model final serial_date.xls"
    # e.g., "8340-1 final 215_6-4-2025_7-38 PM.xls"
    # Pattern: word "final" followed by a number (serial) — distinct from trim files
    if re.search(r'\bfinal\s+\d', filename_lower):
        logger.debug(f"Detected final_test (model-final-serial pattern): {filename}")
        return "final_test"

    # Check for FT filename substrings (_Redundant_, _Primary_)
    for pattern in FINAL_TEST_FILENAME_PATTERNS:
        if pattern in filename_lower:
            logger.debug(f"Detected final_test ('{pattern}' in filename): {filename}")
            return "final_test"

    # Check if file is in a Final Test folder (e.g., "Test Station")
    file_path_lower = str(file_path).lower()
    for folder in FINAL_TEST_FOLDER_INDICATORS:
        if folder in file_path_lower:
            logger.debug(f"Detected final_test ('{folder}' in path): {filename}")
            return "final_test"

    # Check filename for trim indicators
    for indicator in TRIM_FILE_INDICATORS:
        if indicator.lower() in filename_lower:
            logger.debug(f"Detected trim (filename indicator '{indicator}'): {filename}")
            return "trim"

    # --- Sheet-based checks (requires opening the Excel file) ---
    try:
        with _workbook(file_path) as xl:
            sheet_names = xl.sheet_names
            sheet_names_lower = [s.lower() for s in sheet_names]

            # Check for non-trim sheet names (smoothness tests often don't
            # have "smoothness" in the filename but do in sheet names)
            for sheet_lower in sheet_names_lower:
                for pattern in NON_TRIM_FILENAME_PATTERNS:
                    if pattern in sheet_lower:
                        logger.debug(f"Skipping non-trim file ('{pattern}' in sheet name): {filename}")
                        return "non_trim"

            # Check for trim indicators in sheet names
            for sheet_lower in sheet_names_lower:
                for indicator in TRIM_FILE_INDICATORS:
                    if indicator.lower() in sheet_lower:
                        logger.debug(f"Detected trim (sheet indicator '{indicator}' in '{sheet_lower}'): {filename}")
                        return "trim"

            # Check for final test indicators in sheet names
            for sheet in sheet_names:
                for pattern in FINAL_TEST_SHEET_PATTERNS:
                    if pattern.lower() in sheet.lower():
                        # Additional check: "Sheet1" alone isn't enough
                        # Look for "Data Table" specifically for final test
                        if pattern == "Sheet1":
                            # Need more evidence - check if Data Table exists
                            if "Data Table" in sheet_names:
                                logger.debug(f"Detected final_test (has Data Table sheet): {filename}")
                                return "final_test"
                        else:
                            logger.debug(f"Detected final_test (sheet pattern '{pattern}'): {filename}")
                            return "final_test"

            # Final heuristic: if file has only "Sheet1" and no trim indicators,
            # check the content structure
            if "Sheet1" in sheet_names and len(sheet_names) <= 3:
                # Could be final test - check for specific cell patterns
                try:
                    df = pd.read_excel(xl, sheet_name="Sheet1", header=None, nrows=5)
                    # Final test format has specific header patterns
                    # Check if row 0 has model info around column L (11)
                    if df.shape[1] > 11:
                        cell_val = df.iloc[0, 11] if pd.notna(df.iloc[0, 11]) else ""
                        if isinstance(cell_val, str) and any(c.isdigit() for c in cell_val):
                            # Has model-like value in expected position
                            logger.debug(f"Detected final_test (content structure): {filename}")
                            del df  # Free memory
                            return "final_test"
                    del df  # Free memory
                except Exception:
                    pass

            # Check for Final Test "shop test" format:
            # Has a sheet named exactly "test" but NO "Lin Error" or "Trim" sheets
            # This distinguishes FT shop test files from System B trim files
            # which also have "test" but always have "Lin Error" alongside it
            if any(s.lower() == "test" for s in sheet_names):
                has_lin_error = any("lin error" in s.lower() for s in sheet_names)
                has_trim_sheet = any(s.lower().startswith("trim") for s in sheet_names)
                if not has_lin_error and not has_trim_sheet:
                    logger.debug(f"Detected final_test (shop test format - 'test' sheet without Lin Error): {filename}")
                    return "final_test"

            # Sheet structure validation: if we get here and the file has no
            # recognizable trim or FT sheet patterns, it's likely not trim data.
            # Real trim files always have System A sheets (SEC1 TRK) or
            # System B sheets (test/Lin Error).
            has_system_a = any(SYSTEM_A_IDENTIFIER in s for s in sheet_names)
            # Use exact sheet name match for System B to avoid false positives.
            # "test" as a substring would match FT sheets like "TEST RESULTS DATA".
            has_system_b = any(
                s.lower() == ident.lower()
                for s in sheet_names
                for ident in SYSTEM_B_IDENTIFIERS
            )
            if not has_system_a and not has_system_b:
                # A workbook named like test data that holds NO sweep sheets --
                # typically a DLTS file where the station wrote its parameter
                # and report template but no trim was recorded (aborted or
                # setup run). About 1% of DLTS files on the work share (607 of
                # 62k, spread thinly across models that otherwise parse in the
                # thousands; measured 2026-09-20). Nothing to grade, so skipping
                # is correct. This used to blame "the NEW third trim system, not
                # supported yet" -- stale since System C (LTS3) support shipped,
                # and an LTS3 file is read by whichever reader its FORMAT selects.
                # Kept at WARNING: a whole MODEL landing here would mean a sheet
                # layout the parser does not know, and that must stay visible.
                logger.warning(
                    # "unrecognized sheet structure" is a STABLE phrase: log searches
                    # and tests/test_unknown_system_guard.py both look for it.
                    f"Skipping {filename}: unrecognized sheet structure -- no sweep sheets "
                    f"(no '{SYSTEM_A_IDENTIFIER}...' or System B data sheet), only "
                    f"{sheet_names}. Usually a "
                    f"parameter-only workbook from an aborted or setup run. Recorded "
                    f"as skipped, NOT parsed. If MOST files of one model land here, "
                    f"that model has a sheet layout the parser does not recognise."
                )
                return "non_trim"

            # Default to trim (has System A or B sheets but didn't match earlier)
            logger.debug(f"Defaulting to trim: {filename}")
            return "trim"

    except Exception as e:
        logger.warning(f"Error detecting file type for {filename}: {e}, treating as non-trim")
        return "non_trim"


def is_final_test_file(file_path: Path) -> bool:
    """
    Quick check if a file is a final test file.

    Args:
        file_path: Path to Excel file

    Returns:
        True if final test file, False otherwise
    """
    return detect_file_type(file_path) == "final_test"


def is_trim_file(file_path: Path) -> bool:
    """
    Quick check if a file is a trim file.

    Args:
        file_path: Path to Excel file

    Returns:
        True if trim file, False otherwise
    """
    return detect_file_type(file_path) == "trim"
