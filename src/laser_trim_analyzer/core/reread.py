"""Re-read the files the grading fixes of 2026-12-18 change -- and only those.

Three fixes change what a file is READ as, so a row already in the database does not move until
its file is read again:

  * NO_READING -- a laser 1 (LTS) file with no cut and no read voltage. Its `Lin Error` sheet is
    the blank template (error = 0 - theory at every point); it was stored as a failed trim and is
    an untrimmed unit. 2,956 files in the work database.
  * PAST_COUNT -- a laser 2/3 sweep holding one to eight rows past the sheet's own point count
    (`trim_passes.rows_in_sweep`): the wiper off the end of the element, graded as if it were on
    it. 3,253 files across 30 models, 626 of them failing only on those rows.
  * BETTER_FIT -- a track stored FAIL although an offset (and angle, where the model allows one)
    inside the rules passes it; the old search missed it. 98 laser tracks, 78 final-test tracks.

A full re-process would fix all three and take a night. This picks the affected files out of the
STORED numbers instead, hands the laser files to the same ingest the Process page runs
(`ingest_run.run_folder`, every file read again) and the final tests to the same re-grade
Settings runs (`ft_regrade.regrade_final_tests`). Reading a file again that turns out unchanged
costs a second and stores the same row, so each test below may over-select; none may miss.

How a stored row is recognised:

  * PAST_COUNT needs the sheet's point count, which was never stored -- but the trim setup was,
    and its "# of Lin Positions" is the same number with a fraction (341.235 for 341 points).
    Checked on every laser 2/3 sheet on the development machine that carries a count: the whole
    part of the stored setup figure equals the sheet's `#ofLinPoints` on 4,780 of 4,780.
  * NO_READING is the parser's own test (`ExcelParser._lin_error_has_no_read_voltage`) on the
    stored error and theory arrays.
  * BETTER_FIT is the analyzer's own exact test (`Analyzer._passing_offset_and_k`) on the stored
    arrays, with the model's excluded points and angle tolerance; for a final test, on the rows
    its sheet grades.

No Qt and no widgets: the caller supplies `progress` and `cancel` and runs this on a worker.
"""
import json
import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from sqlalchemy import text

from laser_trim_analyzer.core.trim_passes import MAX_ROWS_PAST_COUNT

logger = logging.getLogger(__name__)

NO_READING = "no_reading"
PAST_COUNT = "past_count"
BETTER_FIT = "better_fit"
REASONS = (NO_READING, PAST_COUNT, BETTER_FIT)
# What each reason is, in the words the confirmation shows.
REASON_TEXT = {
    NO_READING: "laser 1 files with no cut and no read voltage, stored as failed trims",
    PAST_COUNT: "laser 2 and 3 files with rows past the sheet's own point count",
    BETTER_FIT: "laser files stored as failed that an allowed offset or angle passes",
}
_MIN_ROWS = 10          # the parser's own floor for calling a sweep "no read voltage"
_STAT_WORKERS = 8       # "is the file there" is a network round trip on the plant share


# ---------------------------------------------------------------------------
# the three tests, on stored numbers
# ---------------------------------------------------------------------------

def rows_past_count(stored_points: Any, setup_points: Any) -> int:
    """How many of a stored sweep's points lie past the sheet's point count: 1..8, or 0.

    `setup_points` is the stored trim setup's "# of Lin Positions"; its whole part is the sheet's
    `#ofLinPoints`. More than `MAX_ROWS_PAST_COUNT` past it is a sweep at another resolution,
    which the parser leaves alone, so it is not selected either.
    """
    try:
        n, count = int(stored_points), float(setup_points)
    except (TypeError, ValueError):
        return 0
    if count != count or count < 1 or math.isinf(count):
        return 0
    past = n - math.floor(count)
    return past if 0 < past <= MAX_ROWS_PAST_COUNT else 0


def _floats(values: Optional[Sequence]) -> List[float]:
    return [float("nan") if v is None else float(v) for v in values or ()]


def no_read_voltage(errors: Optional[Sequence], theory: Optional[Sequence]) -> bool:
    """A stored laser 1 sweep with no read voltage: error = 0 - theory wherever both are present.

    The measured column is not stored, but this is what a blank one leaves behind. An all-zero
    sweep (error 0 against theory 0) is not it: something must actually have been subtracted.
    """
    if not errors or not theory:
        return False
    pairs = [(e, t) for e, t in zip(_floats(errors), _floats(theory)) if e == e and t == t]
    if len(pairs) < _MIN_ROWS or not any(abs(t) > 1e-9 for _e, t in pairs):
        return False
    return all(abs(e + t) <= 1e-9 for e, t in pairs)


_analyzer = None


def _the_analyzer():
    global _analyzer
    if _analyzer is None:
        from laser_trim_analyzer.core.analyzer import Analyzer
        _analyzer = Analyzer()
    return _analyzer


def can_pass(errors: Sequence, upper: Sequence, lower: Sequence, theory: Optional[Sequence],
             exclude: Iterable[int], k_bounds: Tuple[float, float]) -> bool:
    """Is there an offset (and a k inside `k_bounds`) that puts every graded point in its limits?

    The analyzer's own exact test. `theory` None, or a locked k, is the offset-only question.
    """
    from laser_trim_analyzer.core.analyzer import fill_missing_theory_volts
    n = min(len(errors), len(upper), len(lower))
    if n == 0:
        return False
    e, u, lo = _floats(errors[:n]), _floats(upper[:n]), _floats(lower[:n])
    free = bool(theory) and len(theory) >= n and (k_bounds[1] - k_bounds[0]) > 1e-12
    t = _floats(fill_missing_theory_volts(list(theory))[:n]) if free else [0.0] * n
    skip = set(exclude) if exclude else None
    return _the_analyzer()._passing_offset_and_k(e, u, lo, t, k_bounds if free else (0.0, 0.0), skip) is not None


def _k_bounds(spec: Dict[str, Any]) -> Tuple[float, float]:
    from laser_trim_analyzer.core.analyzer import Analyzer
    return Analyzer._k_bounds_from_angle_tol(None, spec.get("electrical_angle"),
                                             spec.get("electrical_angle_tol"),
                                             spec.get("electrical_angle_tol_type"))


# ---------------------------------------------------------------------------
# the selection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    """One stored laser file to read again, and why."""
    analysis_id: int
    filename: str
    file_path: Optional[str]
    model: str
    reasons: Tuple[str, ...]


@dataclass
class Selection:
    files: List[Candidate] = field(default_factory=list)
    final_test_ids: List[int] = field(default_factory=list)

    def count(self, reason: str) -> int:
        return sum(1 for c in self.files if reason in c.reasons)

    def __len__(self) -> int:
        return len(self.files) + len(self.final_test_ids)

    def question(self) -> str:
        """The confirmation, every number named."""
        files, tests = len(self.files), len(self.final_test_ids)
        asks = ([f"read {files:,} laser file{'' if files == 1 else 's'} again"] if files else []) \
            + ([f"re-grade {tests:,} final test{'' if tests == 1 else 's'}"] if tests else [])
        ask = " and ".join(asks)
        lines = [ask[:1].upper() + ask[1:] + "?", ""]
        for reason in REASONS:
            n = self.count(reason)
            if n:
                lines.append(f"  {n:,}  {REASON_TEXT[reason]}")
        if self.final_test_ids:
            lines.append(f"  {len(self.final_test_ids):,}  final tests stored as failed that an allowed offset "
                         f"or angle passes")
        lines += ["", "Each is read from its workbook on the plant share and stored the way the app reads it "
                      "now. Off the work network nothing changes. Stop is safe: what is written stays "
                      "written, and starting again carries on.",
                  "", "Laser pass rates and the untrimmed counts can move afterwards."]
        return "\n".join(lines)


_TRIM_SQL = text("""
    SELECT a.id, a.filename, a.file_path, a.model, a.system, t.track_id, t.linearity_pass,
           json_array_length(t.position_data), json_array_length(t.untrimmed_positions),
           s.parameters, s.track2_parameters,
           CASE WHEN a.system = 'B' OR t.linearity_pass = 0 THEN t.error_data END,
           CASE WHEN a.system = 'B' OR t.linearity_pass = 0 THEN t.theory_data END,
           CASE WHEN t.linearity_pass = 0 THEN t.upper_limits END,
           CASE WHEN t.linearity_pass = 0 THEN t.lower_limits END
    FROM track_results t
    JOIN analysis_results a ON a.id = t.analysis_id
    LEFT JOIN trim_setup s ON s.analysis_id = a.id
    WHERE a.overall_status <> 'ERROR'
    ORDER BY a.file_date DESC, a.id""")

_FT_SQL = text("""
    SELECT f.id, f.model, f.serial, t.error_data, t.upper_limits, t.lower_limits, t.theory_data,
           t.graded_start, t.graded_end
    FROM final_test_tracks t
    JOIN final_test_results f ON f.id = t.final_test_id
    WHERE t.linearity_pass = 0 AND t.error_data IS NOT NULL
    ORDER BY f.file_date DESC, f.id""")


def _json(value: Any) -> Any:
    """A JSON column as raw SQL hands it back: text, already-decoded, None, or the text 'null'."""
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", "replace")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def _list(value: Any) -> Optional[list]:
    value = _json(value)
    return value if isinstance(value, list) and value else None


def _setup_points(parameters: Any, track2: Any, track_id: Optional[str]) -> Any:
    """The setup's "# of Lin Positions" for this track (Track 2 has its own block when stored)."""
    second = _json(track2) if str(track_id or "").strip().upper().endswith("2") else None
    for block in (second, _json(parameters)):
        if isinstance(block, dict) and block.get("num_of_lin_positions") is not None:
            return block.get("num_of_lin_positions")
    return None


def select(db, *, cancel: Optional[threading.Event] = None) -> Selection:
    """Every stored file one of the three fixes changes. Reads only; writes nothing."""
    from laser_trim_analyzer.core.analyzer import parse_exclude_points
    from laser_trim_analyzer.core.ft_regrade import out_of_window_indices
    from laser_trim_analyzer.core.processor import take_spec_snapshot

    specs = take_spec_snapshot(use_ml=False, db=db)
    found: Dict[int, Dict[str, Any]] = {}
    order: List[int] = []

    def add(row, reason: str) -> None:
        entry = found.get(row[0])
        if entry is None:
            entry = found[row[0]] = {"filename": row[1], "file_path": row[2], "model": row[3], "reasons": set()}
            order.append(row[0])
        entry["reasons"].add(reason)

    def stopped() -> bool:
        return cancel is not None and cancel.is_set()

    with db.session() as session:
        for row in session.execute(_TRIM_SQL):
            if stopped():
                break
            system, track_id, lin_pass = str(row[4] or "").rsplit(".", 1)[-1], row[5], row[6]
            if system in ("A", "C"):
                points = row[7] or row[8]         # an untrimmed-only track has only its first sweep
                if rows_past_count(points, _setup_points(row[9], row[10], track_id)):
                    add(row, PAST_COUNT)
            errors = _list(row[11])
            if errors is None:
                continue
            theory = _list(row[12])
            if system == "B" and no_read_voltage(errors, theory):
                add(row, NO_READING)
            if lin_pass is not None and not lin_pass:
                upper, lower = _list(row[13]), _list(row[14])
                if upper and lower:
                    spec = specs.get_model_spec(row[3]) or {}
                    if can_pass(errors, upper, lower, theory, parse_exclude_points(spec.get("exclude_points")),
                                _k_bounds(spec)):
                        add(row, BETTER_FIT)

        final_tests: List[int] = []
        seen = set()
        for row in session.execute(_FT_SQL):
            if stopped():
                break
            if row[0] in seen:
                continue
            errors, upper, lower = _list(row[3]), _list(row[4]), _list(row[5])
            if not errors or not upper or not lower:
                continue
            spec = specs.resolve_spec_for_ft(row[1], row[2]) or {}
            skip = set(parse_exclude_points(spec.get("exclude_points_ft") or spec.get("exclude_points")))
            window = (row[7], row[8]) if row[7] is not None and row[8] is not None else None
            skip |= out_of_window_indices(len(errors), window)       # the rows the sheet does not grade
            if can_pass(errors, upper, lower, _list(row[6]), skip, _k_bounds(spec)):
                seen.add(row[0])
                final_tests.append(row[0])

    files = [Candidate(i, found[i]["filename"], found[i]["file_path"], found[i]["model"],
                       tuple(r for r in REASONS if r in found[i]["reasons"])) for i in order]
    return Selection(files=files, final_test_ids=final_tests)


# ---------------------------------------------------------------------------
# the re-read
# ---------------------------------------------------------------------------

@dataclass
class RereadReport:
    selected: int = 0                 # laser files selected
    read: int = 0                     # ...of which read again and stored
    unreachable: int = 0              # ...of which the workbook could not be found
    unreachable_names: List[str] = field(default_factory=list)
    unreadable: int = 0               # ...of which found, but the ingest could not read it
    now_pass: int = 0                 # files with a track that failed and now passes
    now_untrimmed: int = 0            # files now recorded as not trimmed
    now_fail: int = 0                 # files with a track that passed and now fails
    unchanged: int = 0                # files whose verdicts read the same
    final_tests_selected: int = 0
    final_tests_regraded: int = 0
    final_tests_now_pass: int = 0
    final_tests_missing: int = 0
    stopped: bool = False
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    def summary(self) -> str:
        """One paragraph for the status label. Every number says what it counts."""
        if self.error:
            return f"Stopped: {self.error}"
        if not self.selected and not self.final_tests_selected:
            return "Nothing to read again — no stored file is one the fixes change."

        def n_of(n: int, one: str, many: str) -> str:
            return f"{n:,} {one if n == 1 else many}"

        parts: List[str] = []
        if self.selected:
            moved = []
            if self.now_pass:
                moved.append(n_of(self.now_pass, "that failed now passes", "that failed now pass"))
            if self.now_untrimmed:
                moved.append(n_of(self.now_untrimmed, "is now recorded as not trimmed",
                                  "are now recorded as not trimmed"))
            if self.now_fail:
                moved.append(n_of(self.now_fail, "that passed now FAILS", "that passed now FAIL"))
            if self.unchanged:
                moved.append(n_of(self.unchanged, "reads the same verdict", "read the same verdict"))
            parts.append(n_of(self.read, "file read again", "files read again")
                         + (": " + ", ".join(moved) if moved else "") + ".")
            if self.unreadable:
                parts.append(n_of(self.unreadable, "file was found but could not be read",
                                  "files were found but could not be read")
                             + " — the log names them.")
            if self.unreachable:
                parts.append(n_of(self.unreachable, "file could not be reached", "files could not be reached")
                             + " — run this on the work network.")
        if self.final_tests_selected:
            line = n_of(self.final_tests_regraded, "final test re-graded", "final tests re-graded")
            if self.final_tests_now_pass:
                line += ": " + n_of(self.final_tests_now_pass, "that failed now passes", "that failed now pass")
            parts.append(line + ".")
            if self.final_tests_missing:
                parts.append(n_of(self.final_tests_missing, "final-test workbook could not be reached",
                                  "final-test workbooks could not be reached") + ".")
        if self.stopped:
            parts.insert(0, "Stopped early — what was written stays written; starting again carries on.")
        return " ".join(parts)


def _verdicts(db, ids: Sequence[int]) -> Dict[int, Tuple[str, Tuple]]:
    """{analysis id: (overall status, ((track id, linearity pass), ...))} for the stored rows."""
    out: Dict[int, Tuple[str, Tuple]] = {}
    with db.session() as session:
        for start in range(0, len(ids), 500):
            chunk = [int(i) for i in ids[start:start + 500]]
            marks = ", ".join(str(i) for i in chunk)        # ints only: safe to inline
            tracks: Dict[int, List[Tuple]] = {i: [] for i in chunk}
            status: Dict[int, str] = {}
            for aid, overall, track_id, lin_pass in session.execute(text(
                    "SELECT a.id, a.overall_status, t.track_id, t.linearity_pass FROM analysis_results a "
                    f"LEFT JOIN track_results t ON t.analysis_id = a.id WHERE a.id IN ({marks})")):
                status[aid] = str(overall or "").rsplit(".", 1)[-1]
                tracks[aid].append((track_id, None if lin_pass is None else bool(lin_pass)))
            for aid in status:
                out[aid] = (status[aid], tuple(sorted(tracks[aid], key=lambda p: str(p[0]))))
    return out


def _source(candidate: Candidate) -> Optional[Path]:
    from laser_trim_analyzer.core.track_repair import _TRIM_FALLBACK_DIRS, _resolve_source
    return _resolve_source({"file_path": candidate.file_path, "model": candidate.model,
                            "filename": candidate.filename}, _TRIM_FALLBACK_DIRS)


def _folders(paths: Sequence[Path]) -> List[Tuple[str, List[str]]]:
    """[(a folder that holds them, the files)] -- one run per drive or share."""
    groups: Dict[str, List[str]] = {}
    for p in paths:
        groups.setdefault(p.anchor or ".", []).append(str(p))
    out = []
    for files in groups.values():
        root = os.path.commonpath(files)
        if not os.path.isdir(root):
            root = os.path.dirname(root)
        out.append((root, files))
    return out


def reread(db, config, selection: Selection, *,
           progress: Optional[Callable[[str], None]] = None,
           cancel: Optional[threading.Event] = None) -> RereadReport:
    """Read every selected file again and store it; re-grade the selected final tests.

    `progress(text)` gets a line to show; exceptions from it are swallowed. `cancel` stops at the
    next batch boundary -- everything written stays written, and a later run selects what is
    left. Per-file problems are counted, never raised.
    """
    from laser_trim_analyzer.core.ingest_run import ProgressCoalescer, ProgressTicker, run_folder

    report = RereadReport(selected=len(selection.files), final_tests_selected=len(selection.final_test_ids))

    def say(line: str) -> None:
        if progress is None:
            return
        try:
            progress(line)
        except Exception:  # noqa: BLE001 - a progress callback must never kill the run
            logger.debug("progress callback raised; continuing", exc_info=True)

    def stopped() -> bool:
        return cancel is not None and cancel.is_set()

    if not len(selection):
        return report
    if stopped():
        report.stopped = True
        return report

    # ---- laser files -------------------------------------------------------
    if selection.files:
        say(f"Looking for {len(selection.files):,} workbooks…")
        with ThreadPoolExecutor(max_workers=_STAT_WORKERS) as pool:
            sources = list(pool.map(_source, selection.files))
        reachable = [(c, p) for c, p in zip(selection.files, sources) if p is not None]
        missing = [c for c, p in zip(selection.files, sources) if p is None]
        report.unreachable = len(missing)
        report.unreachable_names = [c.filename for c in missing[:20]]
        for c in missing:
            logger.warning("Re-read: cannot reach %s (%s)", c.filename, c.file_path or "no stored path")

        ids = [c.analysis_id for c, _p in reachable]
        before = _verdicts(db, ids)
        total, done_before = len(reachable), 0
        for folder, files in _folders([p for _c, p in reachable]):
            if stopped():
                break
            coalescer = ProgressCoalescer()

            def tick(base=done_before, coalescer=coalescer) -> None:
                snap = coalescer.drain()
                say(f"Reading again {base + snap['done']:,} of {total:,}…  {snap['file']}")

            ticker = ProgressTicker(tick).start()
            try:
                result = run_folder(folder, db=db, config=config, incremental=False,
                                    discovered=(files, {}), progress=coalescer, cancel=cancel)
            finally:
                ticker.stop()
            done_before += len(files)
            # What the run read and stored as a reading. A file it found but could not read comes
            # back as an error or a skip (or not at all): that is not a reading, and it must
            # never be counted among the files that "read the same verdict".
            handled = int(result.new_files or 0)
            buckets = result.buckets or {}
            not_read = int(buckets.get("errors", 0)) + int(buckets.get("skipped", 0))
            report.read += max(0, handled - not_read)
            report.unreadable += not_read
            if result.ok and not result.cancelled:
                report.unreadable += max(0, len(files) - handled)
            if not result.ok:
                report.error = f"{folder}: {result.error}"
                break
        _tally(report, ids, before, _verdicts(db, ids))
        report.stopped = stopped()

    # ---- final tests -------------------------------------------------------
    if selection.final_test_ids and not report.error and not stopped():
        from laser_trim_analyzer.core.ft_regrade import regrade_final_tests
        say(f"Re-grading {len(selection.final_test_ids):,} final tests…")
        ft = regrade_final_tests(db, cancel=cancel, only_legacy=False, apply=True,
                                 only_ids=selection.final_test_ids)
        report.final_tests_missing = ft.missing
        report.final_tests_regraded = ft.examined - ft.missing - ft.errors
        report.final_tests_now_pass = ft.transitions().get("fail_to_pass", 0)
        report.stopped = report.stopped or ft.cancelled
    elif selection.final_test_ids and stopped():
        report.stopped = True
    logger.info("Re-read: %s", report.summary())
    return report


def _tally(report: RereadReport, ids: Sequence[int], before: Dict, after: Dict) -> None:
    """Count what moved -- a file once, by its most important movement. Files the run read whose
    verdicts did not move are the remainder of `report.read` (a stopped run has read only some)."""
    for aid in ids:
        was, now = before.get(aid), after.get(aid)
        if was is None or now is None or was == now:
            continue
        was_tracks, now_tracks = dict(was[1]), dict(now[1])
        if now[0] == "UNTRIMMED" and was[0] != "UNTRIMMED":
            report.now_untrimmed += 1
        elif any(was_tracks.get(t) is True and v is False for t, v in now_tracks.items()):
            report.now_fail += 1
        elif any(was_tracks.get(t) is False and v is True for t, v in now_tracks.items()):
            report.now_pass += 1
    report.unchanged = max(0, report.read - report.now_untrimmed - report.now_fail - report.now_pass)
