"""The quality logs James keeps beside the test files: inspection reports, the RMA list (returns),
the element turnback log and the MRB disposition log (2026-12-17: "the logs all live in different
places at work", so each log is ONE FILE the user chooses, not a folder).

Read-only: a log is read into memory once and never written. What is kept is what a loss count
needs -- the day, the model, the station, how many were checked and how many were lost, the defect
category, the cause, the disposition -- and nothing that names a customer, a vendor, an inspector,
a purchase order or a price.

The rules, each from James:
* stations in his order (2026-12-15): element plate -> element machined -> laser trim and
  sub-assembly (order varies by model) -> final test -> final inspection -> returned.
* "rmas that were never recieved we dont count because we never get the unit back to
  disposition" (2026-12-15): an RMA whose status says it never came back, or with no received
  date, is not counted.
* a return is not a failure (2026-12-15: "the return for 8397-2 was for missing data they werent
  really failures"): only a return for a problem with the unit is counted as a loss. The split of
  the rest (paperwork, customer side, not decided) is read from the log's own labels; it is the
  app's reading, shown in words beside the count, so it can be checked.
* a letter A-D ending a model name is a track or a cup of that model (2026-12-16), so log rows are
  counted under `model_names.model_of`; 8340 and 8340-1 stay two models.
* the element turnback log repeats the inspection reports' element rejects (588 of 602 inspection
  numbers agree, checked 2026-12-16), so it is read for its causes and element types and is NOT
  added to the element stations' counts.
"""
from __future__ import annotations

import io
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from laser_trim_analyzer.core.model_names import model_of

logger = logging.getLogger(__name__)

LOGS = ("inspection", "returns", "turnback", "mrb")
TITLES = {"inspection": "Inspection reports", "returns": "Returns (RMA list)",
          "turnback": "Element turnback log", "mrb": "MRB disposition log"}

# The stations, in James's order. Trim and final test come from the test files (core/yield_stats);
# the others from the inspection reports and the RMA list.
STATIONS = (("plate", "Element plate"), ("machined", "Element machined"), ("trim", "Laser trim"),
            ("subassembly", "Sub-assembly"), ("final_test", "Final test"),
            ("final_inspection", "Final inspection"), ("returns", "Returns"))
STATION_TITLE = dict(STATIONS)
# Where a row of any log sits, in words: the stations, and the two logs that are details of one.
ROW_PLACE = {**STATION_TITLE, "turnback": "Element inspection (turnback)", "mrb": "Material review (MRB)",
             "other_inspection": "Other inspection"}
_INSPECTION_STATION = {"element plate": "plate", "element machined": "machined",
                       "sub-assembly": "subassembly", "sub assembly": "subassembly",
                       "final inspection": "final_inspection"}
OTHER_INSPECTION = "other_inspection"          # receiving, material, in-process, unclassified

# Returns, by what they were FOR, from the RMA list's own labels.
NEVER_RECEIVED = "never received"
PAPERWORK = "paperwork or missing data"
CUSTOMER_SIDE = "customer side or no fault found"
UNDECIDED = "cause not decided yet"
UNIT_PROBLEM = "a problem with the unit"
_NEVER_STATUS = {"expired - not returned", "old issue"}
_PAPER_CAUSE = {"docs", "test docs", "eidp", "documentation", "drawing", "assembly docs", "missing test",
                "traveler", "bom"}
_PAPER_DEFECT = {"engineering doc issue", "eidp issue(quality)", "missing test", "fai issue"}
_CUSTOMER_CAUSE = {"customer", "customer decision", "customer service", "no fault found"}
_CUSTOMER_DEFECT = {"customer damage", "customer service issue", "could not verify"}
_OPEN_CAUSE = {"pending", "tbd", "undetermined", "none", "n/a", "", "not yet assigned"}


class LogFormatError(ValueError):
    """The file is not the log it was chosen as: the reason, in words, for the Settings row."""


@dataclass
class LogRow:
    log: str
    ref: Optional[str]
    day: Optional[datetime]
    model_raw: Optional[str]
    model: Optional[str]
    station: str
    checked: Optional[int]
    lost: Optional[int]
    category: Optional[str] = None
    cause: Optional[str] = None
    disposition: Optional[str] = None
    status: Optional[str] = None
    counted: bool = True
    why_not: Optional[str] = None


@dataclass
class LogRead:
    log: str
    rows: List[LogRow]
    sheet: str
    blank_rows: int = 0

    @property
    def counted(self) -> int:
        return sum(1 for r in self.rows if r.counted)


# ---- reading a workbook ----------------------------------------------------------------------
def _key(text: Any) -> str:
    """A heading as compared: lower case, one space, no punctuation but # and %."""
    return re.sub(r"[^a-z0-9#%]+", " ", str(text or "").lower()).strip()


def _cell_text(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = " ".join(str(v).split())
    return s or None


def _number(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = _cell_text(v)
    if s is None:
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _count(v: Any) -> Optional[int]:
    n = _number(v)
    return None if n is None or n != n else int(round(n))


def _day(v: Any) -> Optional[datetime]:
    if isinstance(v, datetime):
        return v
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day)
    s = _cell_text(v)
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _book(data: bytes, suffix: str) -> Tuple[List[Tuple[str, Callable[[], Iterable[Sequence[Any]]]]], Callable[[], None]]:
    """The workbook in `data`, read from memory: [(sheet name, its rows)], and how to close it."""
    if suffix == ".xls":
        import xlrd
        book = xlrd.open_workbook(file_contents=data)

        def rows(sh):
            for i in range(sh.nrows):
                out = []
                for c in sh.row(i):
                    if c.ctype == xlrd.XL_CELL_DATE:
                        try:
                            out.append(xlrd.xldate.xldate_as_datetime(c.value, book.datemode))
                        except Exception:
                            out.append(None)
                    elif c.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
                        out.append(None)
                    else:
                        out.append(c.value)
                yield out
        return [(sh.name, (lambda sh=sh: rows(sh))) for sh in book.sheets()], (lambda: None)
    import warnings
    import openpyxl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # openpyxl warns about data validation it ignores
        book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)

    def rows(ws):
        ws.reset_dimensions()          # a sheet's own size tag can be wrong ("A1"): read to its end
        return ws.iter_rows(values_only=True)
    return [(ws.title, (lambda ws=ws: rows(ws))) for ws in book.worksheets], book.close


@dataclass
class _Spec:
    log: str
    sheet: str                               # the sheet it is normally on (tried first)
    need: Dict[str, Tuple[str, ...]]         # field -> headings it may go by (first found wins)
    want: Dict[str, Tuple[str, ...]] = field(default_factory=dict)


SPECS = {
    "inspection": _Spec("inspection", "Inspection_Reports_Full",
                        need={"ir": ("ir_number", "ir number", "ir #", "ir"),
                              "date": ("date",),
                              "category": ("inspection_category", "inspection category"),
                              "inspected": ("qty_inspected", "qty inspected"),
                              "rejected": ("qty_rejected", "qty rejected")},
                        want={"model": ("model_number_stripped",), "parent": ("parent_model",),
                              "model_number": ("model_number", "model number", "model"),
                              "defect": ("defect_category", "defect category")}),
    "returns": _Spec("returns", "RMA List",
                     need={"ra": ("ra #", "ra", "rma #", "rma"),
                           "issued": ("issued date", "issued"),
                           "status": ("status",),
                           "model": ("betatronix model #", "model #", "model"),
                           "qty": ("original qty", "original qty.", "qty"),
                           # these three decide whether a return counts: without one, every return
                           # would quietly become never-received, or a unit problem
                           "received": ("received date", "receiv d date", "received"),
                           "defect": ("defect category", "defect cat"),
                           "cause": ("root cause category", "rc cat")}),
    "turnback": _Spec("turnback", "LOG",
                      need={"date": ("date",), "ir": ("ir",), "model": ("model number",),
                            "lot_qty": ("lot qty total",), "rejected": ("qty rejected",)},
                      want={"element": ("type of element",), "cause": ("summary cause",),
                            "part": ("part classification",), "lot": ("element lot#", "element lot #")}),
    "mrb": _Spec("mrb", "MRB Log",
                 need={"date": ("mrb date",), "ir": ("ir #", "ir"), "model": ("model part no", "model"),
                       "qty": ("qty",), "disposition": ("disposition",)},
                 want={"condition": ("nonconforming condition",), "status": ("status",)}),
}
_HEAD_ROWS = 12                              # a heading row is looked for this far down


def _find_columns(row: Sequence[Any], spec: _Spec) -> Optional[Dict[str, int]]:
    keys = [_key(v) for v in row]
    found: Dict[str, int] = {}
    for fld, names in list(spec.need.items()) + list(spec.want.items()):
        for name in names:
            k = _key(name)
            if k in keys:
                found[fld] = keys.index(k)
                break
    return found if all(f in found for f in spec.need) else None


def read_log(log: str, path: str) -> LogRead:
    """Read one log file into rows. Raises LogFormatError when it is not that log, and OSError
    when the file cannot be opened (moved, a share that is off-line)."""
    spec = SPECS[log]
    p = Path(path)
    data = p.read_bytes()                    # once: a file open in Excel can still be read this way
    suffix = p.suffix.lower()
    if suffix not in (".xlsx", ".xlsm", ".xls"):
        raise LogFormatError(f"{p.name} is not an Excel workbook (.xlsx or .xls)")
    sheets, close = _book(data, suffix)
    try:
        for name, rows in sorted(sheets, key=lambda s: s[0] != spec.sheet):
            cols, body = None, []
            for i, row in enumerate(rows()):
                if cols is None:
                    if i >= _HEAD_ROWS:
                        break
                    cols = _find_columns(row, spec)
                    continue
                body.append(row)
            if cols is not None:
                return _ROWS[log](name, cols, body)
    finally:
        close()
    wanted = ", ".join(f"“{names[0]}”" for names in spec.need.values())
    raise LogFormatError(f"{p.name} has no sheet with the {TITLES[log]} headings ({wanted})")


def _get(row: Sequence[Any], cols: Dict[str, int], fld: str) -> Any:
    i = cols.get(fld)
    return row[i] if i is not None and i < len(row) else None


def _blank(row: Sequence[Any]) -> bool:
    return all(v is None or (isinstance(v, str) and not v.strip()) for v in row)


def _model(*values: Any) -> Tuple[Optional[str], Optional[str]]:
    """(as written, the model it is counted under). The first non-blank value is the one used."""
    for v in values:
        s = _cell_text(v)
        if s and s.lower() not in ("none", "n/a", "na", "-", "unknown"):
            key = re.sub(r"\s+", "", s).upper().split("/")[0]       # "2475-8/-10", "8755/300817"
            if key:
                return _cell_text(v), model_of(key)
    return None, None


def _inspection_rows(sheet: str, cols: Dict[str, int], body: List[Sequence[Any]]) -> LogRead:
    out, blank = [], 0
    for row in body:
        if _blank(row):
            blank += 1
            continue
        category = _cell_text(_get(row, cols, "category"))
        station = _INSPECTION_STATION.get((category or "").lower(), OTHER_INSPECTION)
        raw, model = _model(_get(row, cols, "model"), _get(row, cols, "parent"), _get(row, cols, "model_number"))
        raw = _cell_text(_get(row, cols, "model_number")) or raw       # as the inspector wrote it
        checked, lost = _count(_get(row, cols, "inspected")), _count(_get(row, cols, "rejected"))
        day = _day(_get(row, cols, "date"))
        defect = _cell_text(_get(row, cols, "defect"))
        why = (None if day else "no date") or (None if checked else "no inspected quantity") or \
              (None if lost is not None else "no rejected quantity") or \
              ("more rejected than inspected" if lost > checked else None)
        out.append(LogRow("inspection", _cell_text(_get(row, cols, "ir")), day, raw, model, station, checked, lost,
                          category=None if (defect or "").lower() in ("none", "") else defect,
                          status=category, counted=why is None, why_not=why))
    return LogRead("inspection", out, sheet, blank)


def return_reason(status: Optional[str], received: Optional[datetime], defect: Optional[str],
                  cause: Optional[str]) -> str:
    """What a return was FOR, from the RMA list's own labels."""
    low = lambda v: (v or "").strip().lower()
    if low(status) in _NEVER_STATUS or received is None:
        return NEVER_RECEIVED
    if low(cause) in _PAPER_CAUSE or low(defect) in _PAPER_DEFECT:
        return PAPERWORK
    if low(cause) in _CUSTOMER_CAUSE or low(defect) in _CUSTOMER_DEFECT:
        return CUSTOMER_SIDE
    if low(cause) in _OPEN_CAUSE:
        return UNDECIDED
    return UNIT_PROBLEM


def _returns_rows(sheet: str, cols: Dict[str, int], body: List[Sequence[Any]]) -> LogRead:
    out, blank = [], 0
    for row in body:
        if _blank(row) or (_get(row, cols, "ra") in (None, "") and _get(row, cols, "issued") in (None, "")):
            blank += 1                       # empty, or a template line that only carries formulas
            continue
        status = _cell_text(_get(row, cols, "status"))
        received = _day(_get(row, cols, "received"))
        defect, cause = _cell_text(_get(row, cols, "defect")), _cell_text(_get(row, cols, "cause"))
        raw, model = _model(_get(row, cols, "model"))
        qty, day = _count(_get(row, cols, "qty")), _day(_get(row, cols, "issued"))
        reason = return_reason(status, received, defect, cause)
        why = (None if day else "no issued date") or (None if qty else "no quantity") or \
              (None if reason == UNIT_PROBLEM else reason)
        out.append(LogRow("returns", _cell_text(_get(row, cols, "ra")), day, raw, model, "returns", None, qty,
                          category=defect, cause=cause, status=status, counted=why is None, why_not=why))
    return LogRead("returns", out, sheet, blank)


def _turnback_rows(sheet: str, cols: Dict[str, int], body: List[Sequence[Any]]) -> LogRead:
    out, blank = [], 0
    for row in body:
        if _blank(row):
            blank += 1
            continue
        raw, model = _model(_get(row, cols, "model"))
        checked, lost, day = _count(_get(row, cols, "lot_qty")), _count(_get(row, cols, "rejected")), _day(_get(row, cols, "date"))
        if day is None and checked is None and lost is None:
            blank += 1                       # a week-number line with nothing logged on it
            continue
        why = (None if day else "no date") or (None if checked else "no lot quantity") or \
              (None if lost is not None else "no rejected quantity") or \
              ("more rejected than in the lot" if lost > checked else None)
        element = _cell_text(_get(row, cols, "element"))
        out.append(LogRow("turnback", _cell_text(_get(row, cols, "ir")), day, raw, model, "turnback", checked, lost,
                          category=element.title() if element and element.isalpha() else element,
                          cause=_cell_text(_get(row, cols, "cause")), status=_cell_text(_get(row, cols, "part")),
                          counted=why is None, why_not=why))
    return LogRead("turnback", out, sheet, blank)


def _mrb_rows(sheet: str, cols: Dict[str, int], body: List[Sequence[Any]]) -> LogRead:
    out, blank = [], 0
    for row in body:
        if _blank(row):
            blank += 1
            continue
        raw, model = _model(_get(row, cols, "model"))
        qty, day = _count(_get(row, cols, "qty")), _day(_get(row, cols, "date"))
        disposition = _cell_text(_get(row, cols, "disposition"))
        why = (None if day else "no MRB date") or (None if qty else "no quantity") or \
              (None if disposition else "no disposition")
        out.append(LogRow("mrb", _cell_text(_get(row, cols, "ir")), day, raw, model, "mrb", None, qty,
                          cause=_cell_text(_get(row, cols, "condition")),
                          disposition=disposition.capitalize() if disposition else None,
                          status=_cell_text(_get(row, cols, "status")), counted=why is None, why_not=why))
    return LogRead("mrb", out, sheet, blank)


_ROWS = {"inspection": _inspection_rows, "returns": _returns_rows, "turnback": _turnback_rows, "mrb": _mrb_rows}


# ---- where the file is -------------------------------------------------------------------------
_VERSION = re.compile(r"^(?P<stem>.*?)[ _-]?v(?P<n>\d+)$", re.IGNORECASE)


def newer_copy(path: str) -> Optional[str]:
    """A later numbered copy beside the chosen file -- `..._v10.xlsx` next to the `..._v9.xlsx`
    being read -- or None. Offered on the Settings row; the app never switches to it by itself."""
    p = Path(path)
    m = _VERSION.match(p.stem)
    if not m:
        return None
    best, best_n = None, int(m.group("n"))
    try:
        entries = list(os.scandir(p.parent))
    except OSError:
        return None
    for e in entries:
        q = Path(e.name)
        mm = _VERSION.match(q.stem)
        if (mm and mm.group("stem").lower() == m.group("stem").lower() and q.suffix.lower() == p.suffix.lower()
                and int(mm.group("n")) > best_n and e.is_file()):
            best, best_n = str(p.parent / e.name), int(mm.group("n"))
    return best


def file_stamp(path: str) -> Tuple[int, float]:
    """(size, modified time) -- how the app tells a log has changed since it was last read."""
    st = os.stat(path)
    return st.st_size, st.st_mtime


# ---- into the database -------------------------------------------------------------------------
def _why(exc: BaseException) -> str:
    if isinstance(exc, FileNotFoundError):
        return "the file is not there (moved, renamed, or the share is off-line)"
    if isinstance(exc, PermissionError):
        return "the file is locked or not allowed to this login"
    if isinstance(exc, LogFormatError):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


def _stamp(when) -> str:
    """A stored time (UTC, models.utc_now) in this computer's local time, the app's way."""
    if not when:
        return "—"
    if isinstance(when, str):
        try:
            when = datetime.fromisoformat(when)
        except ValueError:
            return when
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    when = when.astimezone()
    return f"{when.day} {when:%b %Y %H:%M}"


def _left_out(counts: Dict[str, int]) -> str:
    """"3 left out (2 no inspected quantity, 1 more rejected than inspected)" -- "" when none."""
    n = sum(counts.values())
    if not n:
        return ""
    parts = ", ".join(f"{v:,} {k}" for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return f"{n:,} left out ({parts})"


def read_into(db, log: str, path: str, *, force: bool = False) -> str:
    """Read one log into the database when it has changed since it was last read (or `force`),
    and say what happened in one line. A file that cannot be opened or read keeps what was read
    from it before, and the reason is stored for the Settings row -- it never reads as "no rows"."""
    title = TITLES[log]
    rec = db.quality_log_files().get(log)
    try:
        size, mtime = file_stamp(path)
    except OSError as exc:
        db.note_quality_log_error(log, path, _why(exc))
        return f"{title}: cannot be opened — {_why(exc)}. What was read before stays."
    if (not force and rec and rec["path"] == path and rec["size"] == size and rec["mtime"] == mtime
            and not rec["error"]):
        return f"{title}: unchanged since {_stamp(rec['read_at'])}."
    try:
        read = read_log(log, path)
    except Exception as exc:                 # a bad file is said, and the old rows stay
        logger.exception("quality log %s could not be read from %s", log, path)
        db.note_quality_log_error(log, path, _why(exc))
        return f"{title}: could not be read — {_why(exc)}. What was read before stays."
    left = {}
    for r in read.rows:
        if not r.counted:
            left[r.why_not] = left.get(r.why_not, 0) + 1
    db.replace_quality_log(log, path, size, mtime, read.sheet, read.rows, left)
    out = f"{title}: {len(read.rows):,} rows read, {read.counted:,} counted"
    lo = _left_out(left)
    return out + (f", {lo}" if lo else "") + "."


def read_all(db, paths: Dict[str, str], *, say: Optional[Callable[[str], None]] = None) -> List[str]:
    """Every chosen log, each read only if it changed. One line per log, in LOGS order."""
    lines = []
    for log in LOGS:
        path = (paths or {}).get(log)
        if not path:
            continue
        if say is not None:
            say(f"Reading the {TITLES[log].lower()}…")
        lines.append(read_into(db, log, path))
    return lines


def state_line(log: str, path: str, rec: Optional[dict], now: Optional[Tuple[int, float]]) -> str:
    """What the Settings row says about a log: when it was read and what came of it, whether it
    has changed since, and the last failure. `now` is the file's (size, modified time) as just
    looked up, or None when it could not be."""
    if not path:
        return "No file chosen yet."
    if not rec:
        return "Not read yet — it is read on the next Process new files, or press Read it now."
    said = []
    if rec["path"] != path:
        said.append("Not read from this file yet" + (f" — the rows in the app came from {Path(rec['path']).name}."
                                                      if rec["read_at"] else "."))
    elif rec["read_at"]:
        line = f"Read {_stamp(rec['read_at'])}: {rec['rows']:,} rows, {rec['counted']:,} counted"
        lo = _left_out(rec.get("left_out") or {})
        said.append(line + (f", {lo}" if lo else "") + ".")
        if now is not None and (now[0], now[1]) != (rec["size"], rec["mtime"]):
            said.append("It has changed since: it is read again on the next Process new files.")
    if rec["error"]:
        said.append(f"Could not be read {_stamp(rec['error_at'])}: {rec['error']}."
                    + (" What was read before stays." if rec["read_at"] else ""))
    return " ".join(said) or "Not read yet."


# ---- one model's rows, for its page and its export ---------------------------------------------------
MODEL_TABLE_TITLE = "Inspections, MRB and returns"
MODEL_TABLE = (("Date", "date"), ("Log", "text"), ("Station", "text"), ("Number", "text"),
               ("Units checked", "int"), ("Units lost", "int"), ("Defect, or element type", "text"),
               ("Cause", "text"), ("Disposition", "text"), ("Status", "text"), ("Counted", "flag"),
               ("Why it is not counted", "text"), ("As the log writes the model", "text"))


def model_table(db, model: str) -> Tuple[List[str], List[list]]:
    """(headings, rows): every log row counted under `model` (a track or cup letter is folded to
    its model -- the logs do not name tracks), newest first. One body for the Model page's
    "Inspections & returns" list and the model export's sheet of the same name."""
    rows = [[r["day"], TITLES.get(r["log"], r["log"]), ROW_PLACE.get(r["station"], r["station"]), r["ref"],
             r["checked"], r["lost"], r["category"], r["cause"], r["disposition"], r["status"],
             bool(r["counted"]), r["why_not"] or "", r["model_raw"]]
            for r in db.quality_rows_for_model(model_of(model))]
    return [t for t, _kind in MODEL_TABLE], rows
