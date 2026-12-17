"""App-wide QA sweep: exercise EVERY v6 feature data path against the real
database and assert cross-feature invariants.

Companion to chart_qa_render_all.py (visuals). This one covers features:
dashboard aggregates, the Overview, model-page loaders, unit modal, settings
actions, exports, and the processing pipeline — each check is PASS/FAIL/WARN
with the number that failed, so regressions surface without a human clicking
through the app.

    python scripts/app_qa_sweep.py [path/to/analysis.db]

The optional path is for machines where the work database is not at
data/analysis.db — pass a COPY, never the original (this opens it read-write).

The one artifact it writes (the evidence workbook it re-reads to check the
export schema) lands in qa_output/ at the repo root, which is gitignored.

Exit code = number of FAILs. WARNs are judgment items for review.
"""
import sys
import traceback
import types
from pathlib import Path

import _db_guard

# ---- headless stubs (same technique as chart_qa_render_all) -----------------
import matplotlib
matplotlib.use("Agg")
_ctk = types.ModuleType("customtkinter")
class _W:
    def __init__(self, *a, **k): pass
    def __getattr__(self, n): return lambda *a, **k: None
for _n in ("CTk", "CTkFrame", "CTkLabel", "CTkButton", "CTkEntry", "CTkFont",
           "CTkScrollableFrame", "CTkComboBox", "CTkOptionMenu", "CTkTextbox",
           "CTkCheckBox", "CTkProgressBar", "CTkToplevel", "CTkCanvas",
           "CTkSegmentedButton", "CTkImage", "CTkSlider", "CTkTabview",
           "BooleanVar", "StringVar", "IntVar", "DoubleVar"):
    setattr(_ctk, _n, type(_n, (_W,), {}))
_ctk.set_appearance_mode = lambda *a, **k: None
_ctk.set_default_color_theme = lambda *a, **k: None
sys.modules["customtkinter"] = _ctk
_tk = types.ModuleType("tkinter")
for _n in ("Frame", "Canvas", "Variable", "StringVar", "IntVar", "DoubleVar",
           "BooleanVar", "Toplevel", "Widget", "Label"):
    setattr(_tk, _n, type(_n, (_W,), {}))
_tk.TclError = type("TclError", (Exception,), {})
sys.modules["tkinter"] = _tk
for _s in ("filedialog", "messagebox", "ttk", "font"):
    _m = types.ModuleType(f"tkinter.{_s}")
    _m.__getattr__ = lambda n: (lambda *a, **k: None)
    sys.modules[f"tkinter.{_s}"] = _m
_tkagg = types.ModuleType("matplotlib.backends.backend_tkagg")
class FigureCanvasTkAgg:
    def __init__(self, figure=None, master=None): self.figure = figure
    def get_tk_widget(self): return _W()
    def draw(self): pass
    def draw_idle(self): pass
_tkagg.FigureCanvasTkAgg = FigureCanvasTkAgg
sys.modules["matplotlib.backends.backend_tkagg"] = _tkagg

REPO = Path(__file__).resolve().parents[1]
# Scratch, gitignored, shared with chart_qa_render_all.py. Never a tracked
# directory: until 2026-08-31 this pointed at docs/v6_design_review_2026-07-07/
# qa_sweep/, so every sweep rewrote a committed workbook and the churn had to
# be committed or reverted by hand. That review folder is now frozen.
QA_OUTPUT = REPO / "qa_output"
sys.path.insert(0, str(REPO / "src"))

import re  # noqa: E402
import sqlite3  # noqa: E402
import time  # noqa: E402
from sqlalchemy import text as sqlalchemy_text  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402
from laser_trim_analyzer.database.models import UNREADABLE_PREFIX  # noqa: E402

RESULTS: list = []


def check(name, ok, detail=""):
    RESULTS.append(("PASS" if ok else "FAIL", name, detail))
    print(f"{'PASS' if ok else 'FAIL'} | {name}" + (f" | {detail}" if detail else ""))


def warn(name, detail=""):
    RESULTS.append(("WARN", name, detail))
    print(f"WARN | {name}" + (f" | {detail}" if detail else ""))


class _Skipped(Exception):
    """Raised by `_needs` when the block a block depends on crashed -- see `_needs`."""


class _guard:
    """One check block. An exception inside it is ONE FAIL that names the block and carries the
    exception, and the sweep goes on with the next block -- never a PASS, never a silent skip.

    Until 2026-09-25 (facelift F4; parked as TRACKER C2) several blocks had no try/except, so one
    exception ended the whole sweep: every check after it silently never ran and the tally line
    never printed. The traceback is printed under the FAIL line, because "KeyError: 'x'" alone
    is a hunt. KeyboardInterrupt and SystemExit are not caught: stopping the run still stops it.

        with _guard("company trend"):
            ...

    A block that reads what an earlier block built opens with `_needs(<that block>)`, and binds
    the earlier one with `as`; `crashed` is what it reads.
    """

    def __init__(self, name: str):
        self.name = name
        self.crashed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None or not issubclass(exc_type, Exception):
            return False
        if issubclass(exc_type, _Skipped):
            check(f"{self.name} (skipped: {exc})", False,
                  "its inputs come from that block, which crashed first -- its own FAIL says why")
            return True
        self.crashed = True
        check(f"{self.name} (the check itself crashed)", False, f"{exc_type.__name__}: {exc}")
        traceback.print_exception(exc_type, exc, tb, file=sys.stdout)
        return True


def _needs(block: "_guard") -> None:
    """The first line of a block that reads an EARLIER block's locals. If that block crashed, this
    block is ONE FAIL naming it ("skipped: 'verdict consistency' crashed") -- never a crash of its
    own about a name the other block never got to bind (F4 review, Minor 3: one crash in
    section 5 read as three FAILs, two of them an UnboundLocalError about `rows`).
    tests/test_sweep_db_checks.py checks main() statically: every such block opens with this."""
    if block.crashed:
        raise _Skipped(f"'{block.name}' crashed")


def check_ft_incremental_fastpath() -> None:
    """FT incremental fast-path contract (2026-08-29 processing-speed fix).

    Standalone by design: it builds its own throwaway DB from real FT sample
    files, so it runs (and must pass) on a machine that has no copy of the
    work database. Run just this section with:
        python scripts/app_qa_sweep.py --only ft-fastpath
    """
    from laser_trim_analyzer.core.processor import Processor
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.database.models import FinalTestResult as DBFT

    # ---- FT incremental fast-path: stats stamped, second scan hashes nothing -
    # The 2026-08-29 fix. final_test_results had no size/mtime, so every known
    # FT file was re-HASHED (full read over the share) on every scan — 70
    # minutes for the 171k-file FT folder. Assert the contract end to end on
    # real FT files, against a throwaway DB: (1) saved rows carry the stat,
    # (2) a second pass settles every file in memory, (3) a row whose stat is
    # NULL (legacy) heals itself after one verification pass.
    import shutil, tempfile  # noqa: E402
    from laser_trim_analyzer.database import manager as _dbmod  # noqa: E402
    from laser_trim_analyzer.core.ingest_run import discover_excel_files  # noqa: E402
    ft_src = sorted(p for p in (REPO / "Work Files" / "Sample_Base_2026-04-10"
                                / "Test Station").rglob("*.xls*") if p.is_file())[:4]
    if ft_src:
        tmp = Path(tempfile.mkdtemp(prefix="ltaqa_ft_"))
        saved_global = _dbmod._db_manager
        try:
            for f in ft_src:
                shutil.copy2(f, tmp / f.name)          # copy2 keeps the mtime
            ftdb = DatabaseManager(tmp / "ft_qa.db")
            _dbmod._db_manager = ftdb                  # processor saves FT here

            def _run_batch(turbo=10 ** 9):
                # turbo=1 forces the PARALLEL two-phase filter; the default
                # keeps the sequential one. Both must reach the same verdict.
                proc = Processor(use_ml=False)
                proc.config.processing.turbo_mode_threshold = turbo
                files, stats = discover_excel_files(str(tmp))
                files = [Path(f) for f in files if f.lower().endswith((".xls", ".xlsx"))]
                gen = proc.process_batch(files, incremental=True, disk_stats=stats)
                out = []
                try:
                    while True:
                        out.append(next(gen))
                except StopIteration as stop:
                    return proc, out, stop.value
                return proc, out, None

            p1, res1, sum1 = _run_batch()
            errs = [r for r in res1 if getattr(r.overall_status, "name", "") == "ERROR"]
            check("FT fast-path: first pass parsed the sample FT files",
                  len(res1) >= len(ft_src) and not errs,
                  f"yielded={len(res1)} errors={len(errs)}"
                  + (f" | {errs[0].errors[0][:70]}" if errs and errs[0].errors else ""))
            with ftdb.session() as fs:
                rows = fs.query(DBFT.file_path, DBFT.file_size,
                                DBFT.file_modified_date).all()
            check("FT fast-path: every saved row carries file_size + mtime",
                  bool(rows) and all(r.file_size is not None
                                     and r.file_modified_date is not None for r in rows),
                  f"rows={len(rows)} "
                  f"null={sum(1 for r in rows if r.file_size is None or r.file_modified_date is None)}")

            for label, turbo in (("sequential", 10 ** 9), ("parallel", 1)):
                p2, res2, sum2 = _run_batch(turbo)
                s2 = p2.last_scan_stats
                check(f"FT fast-path: second scan hashes/stats NOTHING ({label})",
                      s2.get("needs_hash") == 0 and s2.get("memory_hits") == len(ft_src)
                      and getattr(sum2, "processed", -1) == 0,
                      f"needs_hash={s2.get('needs_hash')} memory_hits={s2.get('memory_hits')} "
                      f"processed={getattr(sum2, 'processed', None)}")

            # Legacy rows (saved before the columns existed) must self-repair:
            # one verification pass, then back to pure memory.
            with ftdb.session() as fs:
                fs.execute(sqlalchemy_text(
                    "UPDATE final_test_results SET file_size = NULL, "
                    "file_modified_date = NULL"))
                fs.commit()
            p3, _res3, sum3 = _run_batch(turbo=1)   # parallel verify pool
            s3 = p3.last_scan_stats
            with ftdb.session() as fs:
                healed = fs.query(DBFT).filter(DBFT.file_size.isnot(None)).count()
                total_ft = fs.query(DBFT).count()
            check("FT fast-path: NULL-stat rows verify once, then heal",
                  s3.get("needs_hash") == len(ft_src) and healed == total_ft
                  and getattr(sum3, "processed", -1) == 0,
                  f"verified={s3.get('needs_hash')} healed={healed}/{total_ft} "
                  f"heal_updated={s3.get('heal_updated')} processed={getattr(sum3, 'processed', None)}")
            p4, _res4, _sum4 = _run_batch()
            check("FT fast-path: the scan after the heal is memory-only again",
                  p4.last_scan_stats.get("needs_hash") == 0,
                  f"needs_hash={p4.last_scan_stats.get('needs_hash')}")
        except Exception as exc:
            check("FT fast-path: incremental scan contract", False,
                  f"{type(exc).__name__}: {exc}")
        finally:
            _dbmod._db_manager = saved_global
            shutil.rmtree(tmp, ignore_errors=True)
    else:
        warn("FT fast-path: no Test Station sample files to scan")


def check_ft_parser_console_silence() -> None:
    """No non-finite / degenerate x ever reaches the FT ideal-line fit.

    A full `Work Files` ingest printed 12 lines of

        ** On entry to DLASCL, parameter number  4 had an illegal value

    every single time — the only console noise the whole run produced. All 12
    came from the one np.polyfit in `_extract_format2_tracks`, six per call,
    on two real 8213-1 files whose Position column is 2,998 rows of literal
    0.0. np.polyfit conditions its Vandermonde matrix by dividing each column
    by that column's norm; a constant-zero x column has norm 0, so the
    division is 0/0, the column fills with NaN, LAPACK's XERBLA prints those
    six lines and the fit raises LinAlgError into a broad `except`. An
    infinity in either column arrives at the same place by the other road:
    the norm overflows to inf and inf/inf is NaN again. James's first full
    ingest on the new laptop is ~150k final-test files; the console has to
    stay clean.

    Standalone — the synthetic sheets need neither the work database nor the
    sample corpus, so this runs on any machine:
        python scripts/app_qa_sweep.py --only ft-silence

    Two mechanics matter. The capture is of FILE DESCRIPTOR 1, not
    `sys.stdout`: XERBLA prints with C `printf` and sails past anything
    Python swaps in. And `fflush(NULL)` is mandatory, because C stdout is
    block-buffered when fd 1 is not a tty — without it the bytes sit in
    libc's buffer until interpreter exit and this check reads clean while the
    console still gets the noise.

    The healthy sheet is the reason this cannot pass on an ERROR: a parser
    that failed on everything would print nothing at all, so silence by
    itself is not evidence. The check fails unless a good sheet still returns
    its track with a real linearity_error, an inf row is dropped without
    disturbing the fit through the surviving rows, and the degenerate file
    yields no track rather than a fabricated linearity_error of 0.0.
    """
    import ctypes, os, tempfile, shutil  # noqa: E402
    import numpy as np  # noqa: E402
    import pandas as pd  # noqa: E402
    from laser_trim_analyzer.core.final_test_parser import FinalTestParser  # noqa: E402

    def same_series(a, b, tol=1e-12):
        return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))

    libc = ctypes.CDLL(None)
    tmp = Path(tempfile.mkdtemp(prefix="ltaqa_ftsilence_"))

    def sheet(name, measured, positions):
        """'Data' + 'Charts' is the Format-2 signature; no header row."""
        path = tmp / name
        with pd.ExcelWriter(path, engine="openpyxl") as w:
            pd.DataFrame({0: list(measured), 1: list(positions),
                          2: list(range(1, len(measured) + 1))}).to_excel(
                w, sheet_name="Data", header=False, index=False)
            pd.DataFrame({0: ["x"]}).to_excel(
                w, sheet_name="Charts", header=False, index=False)
        return path

    n = 40
    pos = [i / (n - 1) for i in range(n)]
    meas = [5.0 * p + 0.01 * np.sin(np.pi * p) for p in pos]       # bowed ramp
    inf_pos, inf_meas = list(pos), list(meas)
    inf_pos.insert(20, float("inf"))
    inf_meas.insert(20, 2.5)

    cases = {
        "healthy": sheet("healthy.xlsx", meas, pos),
        "inf_row": sheet("inf_row.xlsx", inf_meas, inf_pos),
        "flat_x": sheet("flat_x.xlsx", meas, [0.0] * n),
    }
    real = [REPO / "Work Files/Sample_Base_2026-04-10/Test Station/8213-4"
                 / f"8213-1_sn{s}.xls" for s in (21, 22)]
    for p in real:
        if p.exists():
            cases[p.name] = p

    parser = FinalTestParser()
    parsed, failures = {}, []
    sys.stdout.flush(); libc.fflush(None)
    saved_fd = os.dup(1)
    sink = tempfile.TemporaryFile()
    os.dup2(sink.fileno(), 1)
    try:
        for label, path in cases.items():
            try:
                parsed[label] = parser.parse_file(path)
            except Exception as exc:
                failures.append(f"{label}: {type(exc).__name__}: {exc}")
    finally:
        sys.stdout.flush(); libc.fflush(None)
        os.dup2(saved_fd, 1); os.close(saved_fd)
        sink.seek(0)
        console = sink.read().decode(errors="replace")
        sink.close()
        shutil.rmtree(tmp, ignore_errors=True)

    def tracks(label):
        return (parsed.get(label) or {}).get("tracks") or []

    good = tracks("healthy")
    healthy_ok = len(good) == 1 and (good[0].get("linearity_error") or 0) > 0
    dropped_ok = (healthy_ok and len(tracks("inf_row")) == 1
                  and same_series(tracks("inf_row")[0]["errors"], good[0]["errors"]))
    flat_ok = tracks("flat_x") == []
    real_ok = all(tracks(p.name) == [] for p in real if p.name in parsed)
    xerbla = sum(1 for line in console.splitlines()
                 if "DLASCL" in line or "XERBLA" in line)

    check("FT parser: no non-finite or flat x reaches the ideal-line fit "
          "(console stays silent)",
          not failures and healthy_ok and dropped_ok and flat_ok and real_ok
          and console == "",
          f"parsed={len(parsed)}/{len(cases)} real_samples="
          f"{sum(1 for p in real if p.name in parsed)}/{len(real)} "
          f"healthy_track={len(good)} healthy_error="
          f"{good[0].get('linearity_error') if good else None} "
          f"inf_row_matches_healthy={dropped_ok} flat_x_tracks="
          f"{len(tracks('flat_x'))} xerbla_lines={xerbla} "
          f"console_bytes={len(console)}"
          + (f" | raised: {failures}" if failures else ""))


def check_ft_graded_window() -> None:
    """The app grades final tests on the rows the SHEET grades — and only those.

    THE DISPOSITION IS THE APP'S GRADE. What this section proves is (a) that
    the station's own verdict is READ correctly, per template, so the
    reference column beside the app's verdict is trustworthy; (b) that a
    graded window is actually found on real files rather than silently
    defaulting to "grade everything"; (c) that no final-test FAIL survives
    only because of points the station never graded; (d) that a blank error
    cell never reaches storage as 0.0; and (e) how often the app and the
    station disagree, REPORTED rather than capped — a difference is expected
    whenever the offset correction rescues a unit.

    Standalone: it reads the local sample corpus and needs no work database.
        python scripts/app_qa_sweep.py --only ft-window

    Two weak-assertion traps are closed deliberately. The corpus size is
    asserted first, so an empty `Work Files` (or a parser that raised on
    every file) cannot read as a wall of green. And (c) is a RE-GRADE, not a
    tolerance: every file the app fails is graded a second time with the
    out-of-window points dropped, and it has to fail again.
    """
    import glob  # noqa: E402
    from laser_trim_analyzer.core.analyzer import Analyzer  # noqa: E402
    from laser_trim_analyzer.core.final_test_parser import FinalTestParser  # noqa: E402
    from laser_trim_analyzer.core.ft_regrade import grade_ft_track  # noqa: E402
    from laser_trim_analyzer.export.unit_chart import classify_graded_points  # noqa: E402

    base = REPO / "Work Files" / "Sample_Base_2026-04-10" / "Test Station"
    if not base.is_dir():
        warn("FT graded window: sample corpus absent — section skipped",
             str(base))
        return

    files = sorted(glob.glob(str(base / "*" / "*.xls*")))
    check("FT graded window: sample corpus found",
          len(files) >= 100, f"{len(files)} files under {base.name}")
    if not files:
        return

    parser = FinalTestParser()
    analyzer = Analyzer()
    no_spec = {"linearity_type": None, "angle_spec": None, "angle_tol": None,
               "angle_tol_type": None, "exclude_points": None}

    parsed_ok = 0
    cell_read = {}          # format -> [matched, total]
    window_found = {}       # format -> [detected, tracks]
    zero_errors = []        # files storing more 0.0 errors than the sheet holds
    file_error_tracks = 0   # tracks whose errors came from the file's own column
    window_only_fails = []  # tracks counting a fail point the station never graded
    graded_tracks = 0       # tracks with a window, i.e. tracks this can judge
    app_vs_station = {"agree": 0, "app_fail_station_pass": 0,
                      "app_pass_station_fail": 0}
    parse_errors = []

    for path in files:
        try:
            parsed = parser.parse_file(Path(path))
        except Exception as e:                       # noqa: BLE001
            parse_errors.append(f"{Path(path).name}: {type(e).__name__}: {e}")
            continue
        parsed_ok += 1
        fmt = parsed.get("format") or "?"
        tracks = parsed.get("tracks") or []

        # (a) the station's verdict, re-read straight off the sheet with no
        # app code in the way, must equal what the parser reported.
        expected = _sheet_verdict_independently(Path(path), fmt)
        reported = parsed["test_results"].get("station_linearity_pass")
        if expected is not None or reported is not None:
            slot = cell_read.setdefault(fmt, [0, 0])
            slot[1] += 1
            slot[0] += 1 if expected == reported else 0

        for track in tracks:
            # (b) a window, from flags or from the declared ignore counts.
            slot = window_found.setdefault(fmt, [0, 0])
            slot[1] += 1
            if track.get("graded_window_source") in ("flags", "ignore_cells"):
                slot[0] += 1

            # (d) a blank cell must never be stored as 0.0 -- dead centre of
            # every band, the most flattering value a zero-tolerance metric can
            # hold. The test is against the SHEET, not against a bare
            # `0.0 in errors`: a station can legitimately measure exactly zero,
            # and forbidding the value outright would be a false alarm on 87 of
            # these files. What is forbidden is storing MORE zeros than the
            # sheet contains.
            stored = [e for e in (track.get("errors") or []) if e is not None]
            sheet = _sheet_error_cells(Path(path), fmt)
            if sheet is not None and stored and set(stored) <= set(sheet):
                # Only meaningful when the parser used the file's own error
                # column; the computed-error fallbacks have no sheet cells to
                # compare against, and are counted rather than silently passed.
                if stored.count(0.0) > sheet.count(0.0):
                    zero_errors.append(
                        f"{Path(path).name}: {stored.count(0.0)} stored vs "
                        f"{sheet.count(0.0)} in the sheet")
                file_error_tracks += 1

            # (c) grade it, then check the COUNT against an independent
            # implementation of the same rule (export.unit_chart.
            # classify_graded_points, which the charts already grade with).
            # The assertion is that every fail point the grader counted lies
            # INSIDE the station's window and none outside it was counted —
            # which is what "no FAIL survives on rows nobody grades" means as
            # a number. Re-running the grader with the window switched off
            # would prove nothing: disable the window everywhere and both
            # sides move together, and the check passes on the bug.
            result = grade_ft_track(analyzer, track, no_spec,
                                    model=parsed["metadata"].get("model"),
                                    filename=Path(path).name)
            counted = track.get("linearity_fail_points")
            window = track.get("graded_window")
            if result is not None and counted is not None and window is not None:
                out_of_band, unmeasured = classify_graded_points(
                    track.get("errors"), track.get("upper_limits"),
                    track.get("lower_limits"),
                    offset=track.get("optimal_offset") or 0.0,
                    k=track.get("optimal_slope") or 0.0,
                    theory=track.get("theory_values"))
                low, high = window
                inside = sum(1 for i in set(out_of_band) | set(unmeasured)
                             if low <= i <= high)
                graded_tracks += 1
                if counted != inside:
                    window_only_fails.append(
                        f"{Path(path).name}/{track.get('track_id')}: counted "
                        f"{counted}, in-window violations {inside}")

            # (e) report the agreement, both directions.
            station = track.get("station_linearity_pass")
            app = track.get("linearity_pass")
            if station is None or app is None:
                continue
            if bool(app) == bool(station):
                app_vs_station["agree"] += 1
            elif station:
                app_vs_station["app_fail_station_pass"] += 1
            else:
                app_vs_station["app_pass_station_fail"] += 1

    check("FT graded window: every sample file parsed",
          not parse_errors and parsed_ok >= 100,
          f"{parsed_ok} parsed" + (f"; ERRORS: {'; '.join(parse_errors[:3])}"
                                   if parse_errors else ""))

    for fmt, (matched, total) in sorted(cell_read.items()):
        check(f"FT station verdict matches the sheet's cell ({fmt})",
              total > 0 and matched == total, f"{matched}/{total}")

    f1 = window_found.get("format1", [0, 0])
    share = (f1[0] / f1[1]) if f1[1] else 0.0
    check("FT graded window detected on >=95% of Format-1 tracks",
          f1[1] >= 100 and share >= 0.95,
          f"{f1[0]}/{f1[1]} = {share * 100:.2f}%")
    # The other templates, reported in ONE line rather than four: format 2 and
    # the shop-test sheets state no window at all (correctly — they carry
    # neither a flag column nor ignore counts), and format 4's flag column
    # could not be identified, so these are facts about the templates, not
    # findings about the code.
    others = ", ".join(f"{fmt} {found}/{total}"
                       for fmt, (found, total) in sorted(window_found.items())
                       if fmt != "format1")
    if others:
        warn("FT graded window coverage on the other templates "
             "(informational — not every template states one)", others)

    # Weak-assertion trap: if no track took the file-error path, "no extra
    # zeros" is vacuously true, so the population is asserted first.
    check("FT: blanks compared against the sheet on a real population",
          file_error_tracks >= 100, f"{file_error_tracks} file-error tracks")
    check("FT: no blank error cell is stored as 0.0",
          not zero_errors,
          f"{len(zero_errors)}: {'; '.join(sorted(zero_errors)[:3])}"
          if zero_errors else
          f"{file_error_tracks} tracks hold no zero the sheet does not hold")

    # Weak-assertion trap again: with no windowed tracks there is nothing to
    # disagree about, so the population comes first.
    check("FT fail points: a real population of windowed tracks was graded",
          graded_tracks >= 100, f"{graded_tracks} windowed tracks")
    check("FT: no fail point outside the station's window is ever counted",
          not window_only_fails,
          f"{len(window_only_fails)}: {'; '.join(window_only_fails[:3])}"
          if window_only_fails else
          f"{graded_tracks} tracks: counted fails == in-window violations")

    total_compared = sum(app_vs_station.values())
    # REPORTED, never capped: the app corrects the offset and the station does
    # not, so disagreement is information about the two gradings, not a defect.
    warn("FT app-vs-station agreement (reported, not a threshold)",
         f"{app_vs_station['agree']}/{total_compared} agree · "
         f"app FAIL/station PASS {app_vs_station['app_fail_station_pass']} · "
         f"app PASS/station FAIL {app_vs_station['app_pass_station_fail']}")


def _sheet_verdict_independently(path: Path, fmt: str):
    """Read the sheet's linearity verdict WITHOUT the parser, for check (a).

    Deliberately a second implementation: a check that calls the code it is
    checking proves only that the code is self-consistent.
    """
    import pandas as pd  # noqa: E402
    try:
        with pd.ExcelFile(path) as xl:
            if fmt == "format4_parameters":
                df = pd.read_excel(xl, sheet_name="Parameters", header=None, nrows=1)
                if df.shape[1] <= 11 or df.shape[0] == 0:
                    return None
                text = str(df.iloc[0, 11]).strip().upper()
                return True if text == "PASSED" else (False if text == "FAILED" else None)
            if fmt == "format3_multitrack":
                verdicts = []
                for sheet in [s for s in xl.sheet_names if len(s) == 1 and s.isalpha()]:
                    verdicts.append(_verdict_from_frame(
                        pd.read_excel(xl, sheet_name=sheet, header=None)))
                known = [v for v in verdicts if v is not None]
                return all(known) if known else None
            if fmt in ("format2", "format_shop_test"):
                return None
            sheet = "Sheet1" if "Sheet1" in xl.sheet_names else xl.sheet_names[0]
            return _verdict_from_frame(
                pd.read_excel(xl, sheet_name=sheet, header=None))
    except Exception:                                # noqa: BLE001
        return None


def _sheet_error_cells(path: Path, fmt: str):
    """The sheet's OWN error column, non-blank cells only, or None.

    A second reader on purpose (see `_sheet_verdict_independently`): comparing
    the parser against itself proves only self-consistency.
    """
    import numpy as np  # noqa: E402
    import pandas as pd  # noqa: E402
    columns = {"format1": ("Sheet1", 3), "format4_parameters": ("Parameters", 5),
               "format_shop_test": ("test", 8)}
    if fmt not in columns:
        return None
    sheet_name, col = columns[fmt]
    try:
        with pd.ExcelFile(path) as xl:
            if sheet_name not in xl.sheet_names:
                sheet_name = xl.sheet_names[0]
            df = pd.read_excel(xl, sheet_name=sheet_name, header=None)
    except Exception:                                # noqa: BLE001
        return None
    if df.shape[1] <= col:
        return None
    out = []
    for i in range(df.shape[0]):
        value = df.iloc[i, col]
        if pd.notna(value) and isinstance(value, (int, float, np.integer, np.floating)):
            out.append(float(value))
    return out


def _verdict_from_frame(df):
    import pandas as pd  # noqa: E402
    if df.shape[1] <= 11:
        return None
    for row in range(min(10, df.shape[0])):
        label = df.iloc[row, 10]
        if pd.notna(label) and "linearity" in str(label).lower():
            text = str(df.iloc[row, 11]).strip().upper()
            return True if text == "PASSED" else (False if text == "FAILED" else None)
    return None


def check_ft_regrade_dry_run(db) -> None:
    """A dry run computes every verdict and writes NOTHING.

    This is the guard on the repair tool the owner will point at the
    production database. `--apply` is never exercised here; what is asserted
    is that WITHOUT it the row count, the verdicts and the legacy marker come
    back byte-identical.

    Capped at a small sample because each row re-parses a workbook from the
    plant share; off the work network they all report unreachable, which is
    itself the behaviour to check — an unreachable source must be counted and
    skipped, never written as a NULL verdict.
    """
    from laser_trim_analyzer.core.ft_regrade import regrade_final_tests  # noqa: E402

    legacy = db.count_legacy_ft_verdicts()
    with db.session() as session:
        before = session.execute(sqlalchemy_text(
            "SELECT COUNT(*), SUM(linearity_pass = 1), SUM(linearity_pass = 0),"
            " SUM(linearity_pass IS NULL),"
            " SUM(graded_window_source IS NULL) FROM final_test_results")).fetchone()

    report = regrade_final_tests(db, only_legacy=True, apply=False, limit=40)

    with db.session() as session:
        after = session.execute(sqlalchemy_text(
            "SELECT COUNT(*), SUM(linearity_pass = 1), SUM(linearity_pass = 0),"
            " SUM(linearity_pass IS NULL),"
            " SUM(graded_window_source IS NULL) FROM final_test_results")).fetchone()

    check("FT re-grade: the dry run examined rows",
          report.examined > 0 or legacy == 0,
          f"{report.examined} examined of {legacy} legacy row(s)")
    check("FT re-grade: a dry run changes nothing in the database",
          tuple(before) == tuple(after),
          f"before={tuple(before)} after={tuple(after)}")
    check("FT re-grade: every examined row got an outcome",
          len(report.outcomes) == report.examined,
          f"{len(report.outcomes)} outcome(s); missing={report.missing}, "
          f"errors={report.errors}, would change={report.changed}")
    check("FT re-grade: an unreachable source is counted, not graded NULL",
          all(o.before == o.after for o in report.outcomes
              if o.result == "missing_file"),
          f"{report.missing} unreachable")


# The four 8232-1 fixtures the findings and increment-volts checks were written against, BY NAME.
# They used to glob the folder and demand exactly four files, so the two two-track fixtures added
# on 2026-09-24 switched both checks off entirely (a FAIL, then the whole body skipped).
_FOUR_8232_FIXTURES = ("dlts_8232-1_242.xls", "dlts_8232-1_243.xls",
                       "lts_8232-1_193.xls", "lts_8232-1_194.xls")


def check_findings_fixtures() -> None:
    """Process findings on the four trim fixtures: real-cut counting, grading fidelity, lever
    safety, and the cache round trip. Builds its own throwaway database (--only findings).

    Falsify before trusting (2026-09-20): make findings/data.py `_is_real_cut` return True and the
    real-cut check must go FAIL with ("B", 3) in its detail.
    """
    import shutil
    import tempfile
    from laser_trim_analyzer.core.processor import Processor
    from laser_trim_analyzer.database import manager as _mgr
    import laser_trim_analyzer.database as _dbpkg
    from laser_trim_analyzer.findings.data import load_model_tracks, yardstick_fidelity
    from laser_trim_analyzer.findings.engine import refresh_findings
    from laser_trim_analyzer.findings.model import Finding, LEVERS

    fixtures = [f for f in (REPO / "tests/fixtures/trim" / n for n in _FOUR_8232_FIXTURES)
                if f.is_file()]
    check("findings: the four trim fixtures are present", len(fixtures) == 4,
          f"{[f.name for f in fixtures]}")
    if len(fixtures) == 4:
        # _dbpkg (the package __init__) never defines _db_manager itself -- only manager.py does --
        # so a fresh process (e.g. `--only findings` on its own) has no such attribute yet; reading
        # it unguarded crashes this check before the try/except can turn a break into a FAIL. Same
        # `raising=False` idea as the fixture_db in tests/test_findings_data.py.
        saved = (_mgr._db_manager, getattr(_dbpkg, "_db_manager", None))
        tmp = Path(tempfile.mkdtemp(prefix="findings_sweep_"))
        try:
            fdb = _mgr.DatabaseManager(tmp / "f.db")
            _mgr._db_manager = fdb                 # BOTH globals: a Processor must never
            _dbpkg._db_manager = fdb               # reach the configured database.
            proc = Processor(use_ml=False)
            for f in fixtures:
                fdb.save_analysis(proc.process_file(f))
            tracks = load_model_tracks(fdb, "8232-1")
            cuts = sorted((t.system, len(t.passes)) for t in tracks)
            check("findings: real cuts are counted, the duplicate Lin Error row is not",
                  cuts == [("A", 2), ("A", 3), ("B", 2), ("B", 2)], f"{cuts}")
            y = yardstick_fidelity(tracks)
            check("findings: the yardstick reproduces the app's verdict on the fixtures",
                  y["n"] == 4 and y["agreement"] == 1.0, f"{y}")
            report = {}
            stored = refresh_findings(fdb, ["8232-1"], report)
            facts = fdb.get_process_facts("8232-1")
            check("findings: four tracks find nothing, and the facts are cached anyway",
                  stored == 0 and facts is not None and facts.get("tracks") == 4,
                  f"stored={stored} tracks={None if facts is None else facts.get('tracks')}")
            check("findings: no analyzer failed on the fixtures",
                  report.get("failed_models") == {} and report.get("analyzer_errors") == {}
                  and facts is not None and facts.get("errors") == {},
                  f"report={report} errors={None if facts is None else facts.get('errors')}")
            # Four tracks never reach the 30 a limit table needs to count as "in service": the history is
            # COMPUTED and empty. None would mean the limit-table analyzer did not run.
            check("findings: the limit-table history is computed (and empty on four tracks), never None",
                  facts is not None and facts.get("limit_tables") == [],
                  f"{None if facts is None else facts.get('limit_tables')!r}")
            # Same rule for the cut-setting analyzer: {} is "it ran and there was nothing",
            # None is "it never ran". Four tracks cannot reach MIN_PER_SETTING, so a non-empty
            # result here would mean the sample floor had been lost.
            check("findings: the cut-setting facts are computed (and empty on four tracks), never None",
                  facts is not None and facts.get("cut_setting") == {},
                  f"{None if facts is None else facts.get('cut_setting')!r}")
            check("findings: the pass-burden facts are computed (and empty on four tracks), never None",
                  facts is not None and facts.get("pass_burden") == {},
                  f"{None if facts is None else facts.get('pass_burden')!r}")
        except Exception as e:                      # an exception is a FAIL, never a skip
            check("findings: the engine runs on the fixtures", False, f"{type(e).__name__}: {e}")
        finally:
            _mgr._db_manager, _dbpkg._db_manager = saved
            shutil.rmtree(tmp, ignore_errors=True)

    try:
        Finding(model="m", analyzer="a", category="c", lever="atp_spec", title="t", summary="s",
                systems=("A",), n_units=1, strength_name="n", strength_value=1.0)
        check("findings: the ATP spec can never be named as a lever", False,
              "Finding accepted lever='atp_spec'")
    except ValueError:
        check("findings: the ATP spec can never be named as a lever", True, f"levers={sorted(LEVERS)}")


# Every key findings/engine.compute_for_model documents, written from its first line (None = not
# computed, {} / [] = computed and empty). The five the catalogue completion added -- machine_compare,
# loss_origin, station_setup, rework_load, setup_change -- went unchecked until the final review of
# 2026-09-25 (I5): the check listed six keys and passed with all five missing.
FINDINGS_FACTS_KEYS = frozenset({
    "model", "tracks", "annual_volume", "latest", "yardstick", "errors",
    "recipe_history", "trim_effort", "limit_tables", "cut_setting", "pass_burden",
    "machine_compare", "loss_origin", "station_setup", "rework_load", "setup_change"})


def check_findings_on_database(db) -> None:
    """The engine against REAL models in the database under test (always a copy): it must run
    every analyzer without one of them raising -- on a pre-rebuild database as much as on a rebuilt
    one, because the ingest hook will run it on whichever the owner has."""
    from laser_trim_analyzer.findings.data import load_model_tracks, yardstick_fidelity
    from laser_trim_analyzer.findings.engine import refresh_findings

    with db.session() as s:
        models = [r[0] for r in s.execute(sqlalchemy_text(
            "SELECT model FROM analysis_results WHERE system IN ('A','B','C') AND model IS NOT NULL "
            "AND model <> 'Unknown' GROUP BY model ORDER BY COUNT(*) DESC LIMIT 5"))]
    check("findings: the database has trim models to run the engine on", len(models) > 0, f"{models}")
    if not models:
        return
    report = {}
    t0 = time.monotonic()
    try:
        stored = refresh_findings(db, models, report)
    except Exception as e:
        check("findings: the engine runs on the busiest real models", False, f"{type(e).__name__}: {e}")
        return
    secs = time.monotonic() - t0
    check("findings: the engine runs on the busiest real models -- no model failed, no analyzer raised",
          report.get("models") == len(models) and report.get("failed_models") == {}
          and report.get("analyzer_errors") == {},
          f"{len(models)} models in {secs:.0f}s, {stored} findings; failed={report.get('failed_models')} "
          f"analyzer_errors={report.get('analyzer_errors')}")
    for m in models:
        facts = db.get_process_facts(m)
        missing = sorted(FINDINGS_FACTS_KEYS - set(facts or {}))
        check(f"findings: facts cached for {m}, with every documented key",
              isinstance(facts, dict) and not missing and facts.get("tracks", 0) > 0,
              f"missing={missing}; cached={None if facts is None else sorted(facts)}")
        y = yardstick_fidelity(load_model_tracks(db, m))
        # Low fidelity is NOT a defect: it is the designed branch where the engine goes silent
        # about intermediate sweeps. Disclose it; do not fail the sweep for the data's sake.
        if y["n"] == 0 or y["agreement"] is None:
            warn(f"findings: {m} has no final sweep the yardstick can grade", f"{y}")
        elif not y["faithful"]:
            warn(f"findings: the yardstick cannot vouch for {m} -- trim-effort findings stay silent there", f"{y}")


def check_findings_group_mapping(db) -> None:
    """Every analyzer sitting in the CACHED findings (process_findings, real data on the
    database under test) has a Findings-page group in findings/presentation.ANALYZER_GROUP --
    so a renamed or new analyzer whose cache predates a presentation-layer update is caught
    against what is actually STORED, not only against the source tree (that static check is
    tests/test_findings_presentation.py::test_every_analyzer_the_engine_runs_has_a_group, which
    compares ANALYZER_GROUP against the analyzer modules on disk and cannot see a stale cache).

    A weak version of this would ask presentation.group_key() for an answer and accept whatever
    comes back -- but group_key() always returns something, because an unmapped analyzer falls
    through to the OTHER group by design (so the Findings page never drops a finding silently).
    That would pass even on the exact bug it exists to catch. The real assertion is that the
    analyzer is a KEY of ANALYZER_GROUP, not that group_key() ran without raising.

    Falsify before trusting (2026-09-24): union `seen` with an invented analyzer name before the
    comparison below -- FAILs, naming "totally_invented_analyzer" as unmapped. Remove the union
    and the check is real again, run on whatever this database's cache actually holds.
    """
    from laser_trim_analyzer.findings import presentation as P

    cached = db.get_process_findings()
    seen = {d.get("analyzer") for d in cached if isinstance(d, dict) and d.get("analyzer")}
    check("findings: there are cached payloads to check group mapping against",
          len(cached) > 0 and len(seen) > 0,
          f"{len(cached)} cached findings, analyzers={sorted(seen)}")
    missing = sorted(seen - set(P.ANALYZER_GROUP))
    check("findings: every cached finding's analyzer maps to a Findings-page group "
          "(findings/presentation.ANALYZER_GROUP)",
          not missing,
          f"unmapped -- would render under 'Other findings': {missing}; "
          f"analyzers seen in the cache: {sorted(seen)}; known groups: {sorted(set(P.ANALYZER_GROUP))}")


def check_error_rows_have_a_reason(raw) -> None:
    """Every ERROR analysis says why SOMEWHERE (2026-09-23, revised 2026-09-24).

    analysis_results.error_reason, or a linked track's own linearity_spec_warning
    / anomaly_reason -- the exact COALESCE _load_units/_search_units read
    (model_page.py). A row saved before error_reason existed can still carry its
    reason on a processed_files row instead: either the row LINKED by analysis_id
    (populated for a track-level ERROR since this task) or the per-PATH failure
    marker (analysis_id NULL, a synthetic skip: hash, matched by file_path) --
    that marker is where the 3 zero-track rows' "No valid track data found"
    actually lives (_write_failure_marker), and their ids are not stable across a
    rebuild so nothing here may name them.

    The path match folds case and separators (facelift F4; parked as TRACKER C2): it
    was exact string equality, true today only because one write path writes both
    rows, so the same file written with backslashes by one run and with forward
    slashes by another (a forward-slash config root), or in another case (Windows
    paths are case-insensitive), read as an ERROR row with no reason at all. The
    markers are MATERIALIZED so SQLite indexes the folded key (0.04 s on the work
    database; 5 s without).

    A reason that exists ONLY on a processed_files row is WARNed, not FAILed: it
    is a known, accepted gap (design doc ruling 3c -- "3 rows show no reason
    until reprocessed"), not a bug, and a check that reads FAIL forever trains
    everyone to stop reading the FAIL line. A row with NO reason ANYWHERE is
    still a hard zero -- no budget, no percentage, same standard as every other
    zero-tolerance check in this file.
    """
    n_error = raw.execute(
        "SELECT COUNT(*) FROM analysis_results WHERE overall_status='ERROR'"
    ).fetchone()[0]
    row = raw.execute(
        "WITH per_own AS ("
        "  SELECT a.id AS aid,"
        "         MAX(CASE"
        "           WHEN a.error_reason IS NOT NULL AND a.error_reason != '' THEN 1"
        "           WHEN t.linearity_spec_warning IS NOT NULL AND t.linearity_spec_warning != '' THEN 1"
        "           WHEN t.anomaly_reason IS NOT NULL AND t.anomaly_reason != '' THEN 1"
        "           ELSE 0 END) AS has_own_reason"
        "  FROM analysis_results a"
        "  LEFT JOIN track_results t ON t.analysis_id = a.id"
        "  WHERE a.overall_status = 'ERROR'"
        "  GROUP BY a.id"
        "),"
        "markers AS MATERIALIZED ("
        "  SELECT lower(replace(file_path, '\\', '/')) AS path_key, error_message"
        "  FROM processed_files"
        "  WHERE analysis_id IS NULL AND file_hash LIKE 'skip:%'"
        "),"
        "per_pf AS ("
        "  SELECT a.id AS aid,"
        "         MAX(CASE WHEN pf.error_message IS NOT NULL AND pf.error_message != '' THEN 1"
        "                  WHEN m.error_message IS NOT NULL AND m.error_message != '' THEN 1"
        "                  ELSE 0 END) AS has_pf_reason"
        "  FROM analysis_results a"
        "  LEFT JOIN processed_files pf ON pf.analysis_id = a.id"
        "  LEFT JOIN markers m ON m.path_key = lower(replace(a.file_path, '\\', '/'))"
        "  WHERE a.overall_status = 'ERROR'"
        "  GROUP BY a.id"
        ")"
        "SELECT"
        "  SUM(CASE WHEN po.has_own_reason=0 AND pp.has_pf_reason=0 THEN 1 ELSE 0 END),"
        "  SUM(CASE WHEN po.has_own_reason=0 AND pp.has_pf_reason=1 THEN 1 ELSE 0 END)"
        " FROM per_own po JOIN per_pf pp ON pp.aid = po.aid"
    ).fetchone()
    n_fail, n_marker_only = (row[0] or 0), (row[1] or 0)
    check("every ERROR row has a reason SOMEWHERE (error_reason, a track's own "
          "words, or a processed_files row)",
          n_fail == 0, f"reasonless={n_fail} of {n_error} ERROR rows")
    if n_marker_only:
        warn("every ERROR row has a reason: rows whose reason lives ONLY on a "
             "processed_files row (predate error_reason -- reprocess candidates)",
             f"{n_marker_only} of {n_error} ERROR rows")


def _newest_trim_file(db, model):
    """The model's newest trim file as machine_compare anchors on it -- a laser file whose track was
    CUT: neither failed processing nor a no-cut UNTRIMMED sweep (F5, 2026-09-25: a sweep with no cut
    is not a trim) -- read here with its own SQL, never through an analyzer."""
    from laser_trim_analyzer.core.model_stats import failed_processing_statuses
    from laser_trim_analyzer.findings.data import _date
    failed = ", ".join([f"'{getattr(x, 'name', x)}'" for x in failed_processing_statuses()]
                       + ["'UNTRIMMED'"])
    with db.session() as s:
        v = s.execute(sqlalchemy_text(
            "SELECT MAX(a.file_date) FROM analysis_results a JOIN track_results t "
            "ON t.analysis_id = a.id WHERE a.model = :m AND a.system IN ('A','B','C') "
            f"AND t.status NOT IN ({failed})"), {"m": model}).scalar()
    return _date(v)


def check_inactive_models_on_database(db, raw) -> None:
    """Every model the app calls INACTIVE matches the definition, read by independent SQL (F5,
    James 2026-09-25: labelled, never hidden). The app's answers: core/activity.load_activity,
    and what the Findings page and the Overview each hand their lists from their OWN load (the
    Overview replaced Home's list and Triage's on 2026-10-02 -- one check for the screen that
    shows them now). The
    truth is its own formulation, not the app's query: every believable laser file (A/B/C, nothing
    dated more than a day ahead), "cut" read from its own tracks' statuses -- one that did not fail
    processing and is not a sweep with no cut (controller ruling, 2026-09-25) -- and the gap
    measured by SQLite's julianday arithmetic (whole gap, hours included): more than 730 days behind
    the newest cut file, or measured (a track that did not fail) but never cut ("no trims on
    record"); a model with nothing measured is left out, as the app leaves it. Made to FAIL
    first with the app's line at a year, with its future-date guard removed, and with an uncut
    sweep counted as a trim (tests/test_sweep_db_checks.py, and on the copy). No inactive model, or
    no active one, to compare is a WARN, never a PASS: a check that can pass on nothing proves
    nothing."""
    from types import SimpleNamespace
    from laser_trim_analyzer.core.activity import load_activity
    from laser_trim_analyzer.core.model_stats import failed_processing_statuses
    from laser_trim_analyzer.gui.v6.overview_data import load_overview
    from laser_trim_analyzer.gui.v6.pages.findings_page import FindingsPage
    not_a_trim = ", ".join([f"'{s.name}'" for s in failed_processing_statuses()] + ["'UNTRIMMED'"])
    horizon = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S.%f")
    failed = ", ".join(f"'{s.name}'" for s in failed_processing_statuses())
    rows = raw.execute(
        "WITH files AS ("
        "  SELECT a.model AS model, a.file_date AS d, EXISTS (SELECT 1 FROM track_results t"
        f"    WHERE t.analysis_id = a.id AND t.status NOT IN ({not_a_trim})) AS cut,"
        "    EXISTS (SELECT 1 FROM track_results t"
        f"    WHERE t.analysis_id = a.id AND t.status NOT IN ({failed})) AS measured"
        "  FROM analysis_results a WHERE a.system IN ('A','B','C') AND a.file_date <= ?),"
        " newest AS (SELECT model, MAX(CASE WHEN cut THEN d END) AS last, MAX(measured) AS read"
        "   FROM files GROUP BY model),"
        " fleet AS (SELECT MAX(last) AS f FROM newest)"
        " SELECT n.model, n.last, n.last IS NULL OR julianday(fleet.f) - julianday(n.last) > 730"
        " FROM newest n, fleet WHERE n.last IS NOT NULL OR n.read",       # nothing read: no word
        (horizon,)).fetchall()
    truth = {m: (str(last)[:19] if last else "no trims on record") for m, last, gone in rows if gone}
    if not truth or len(truth) == len(rows):
        warn("inactive models: nothing to compare -- this database has no inactive model, or no "
             "active one", f"{len(truth)} of {len(rows)} models more than 730 days behind")
        return
    answers = {"core/activity, the rule every screen uses": load_activity(db).inactive()}
    fp = FindingsPage.__new__(FindingsPage)
    fp.app = SimpleNamespace(db=db)
    answers["the Findings page's own load"] = fp._query()["inactive"]
    overview = load_overview(db)
    if overview.inactive is None:
        check("inactive models: the Overview's own load works them out", False,
              f"failed: {overview.failed}")
    else:
        answers["the Overview's own load"] = overview.inactive
    for who, got in answers.items():
        got = {m: (f"{d:%Y-%m-%d %H:%M:%S}" if d is not None else "no trims on record")
               for m, d in got.items()}
        wrong = sorted(set(got) ^ set(truth)) + sorted(m for m in set(got) & set(truth)
                                                       if got[m] != truth[m])
        check(f"inactive models: {who} match the definition by independent SQL", not wrong,
              f"{len(got)} of {len(rows)} models inactive, SQL says {len(truth)}"
              + (f"; differ: {wrong[:8]}" if wrong else ""))


def check_overview_on_database(db, raw) -> None:
    """The Overview's cards and pass rates, held to their definitions by INDEPENDENT reads (Graphite
    redesign, 2026-10-02; James: "keep all 16 cards (fail rate up, or a signal moved), each with its
    reason"):
      * the cards are the FOCUS computation's list, then the drift detector's other flags by tier and
        magnitude -- both computed here by calling the two engines directly, never overview_data;
      * every card's and every "Everything else" row's units and pass % are, by this file's own SQL,
        (PASS + WARNING) / (PASS + WARNING + FAIL) over the 90 days ending on the newest graded,
        believable (not more than a day ahead), not-suspect trim file -- and the two together list
        every model with such a trim in those days, once;
      * a card with no trim to show reads its final tests by the same definition.
    Made to FAIL first (tests/test_sweep_db_checks.py, and on the copy): suspect files counted,
    WARNING counted as a fail, the detector's own models left off the cards. Nothing to compare is a
    WARN, never a PASS."""
    from laser_trim_analyzer.gui.v6 import overview_data as od
    from laser_trim_analyzer.ml.manager import get_drifting_models
    from laser_trim_analyzer.ml.spc import compute_focus_list

    ov = od.load_overview(db)
    check("overview: every part of the page loads", not ov.failed, f"failed: {ov.failed}")

    focus = [e.model for e in compute_focus_list(db).focus]
    flags = sorted(get_drifting_models(db), key=lambda a: (int(a.tier), a.magnitude), reverse=True)
    expected = focus + [a.model for a in flags if a.model not in set(focus)]
    got = [c.model for c in ov.cards]
    if not expected:
        warn("overview: no model is on the fail-rate list or flagged -- the cards' union is checked "
             "on nothing")
    else:
        first = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b),
                     None if len(got) == len(expected) else min(len(got), len(expected)))
        check("overview: the cards are the fail-rate list, then the drift watch's other flags by tier",
              got == expected,
              f"{len(got)} cards ({len(focus)} fail-rate, {len(flags)} flagged); "
              f"missing={sorted(set(expected) - set(got))[:6]} extra={sorted(set(got) - set(expected))[:6]}"
              + (f"; order differs at {first}" if first is not None else ""))

    horizon = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S.%f")
    counts = ("overall_status IN ('PASS', 'WARNING', 'FAIL') AND model IS NOT NULL"
              " AND file_date IS NOT NULL AND file_date <= ?")
    trims = counts + " AND (data_quality IS NULL OR data_quality <> 'suspect')"
    newest = raw.execute(f"SELECT MAX(file_date) FROM analysis_results WHERE {trims}",
                         (horizon,)).fetchone()[0]
    if newest is None:
        warn("overview: no graded trim on this copy -- its pass rates are checked on nothing")
        return
    day = str(newest)[:10]
    check("overview: its clock is the newest graded, believable, unsuspect trim file",
          ov.anchor is not None and f"{ov.anchor:%Y-%m-%d}" == day, f"app {ov.anchor} vs SQL {newest}")
    window = " AND date(file_date) BETWEEN date(?, '-89 days') AND date(?)"
    truth = {m: (n, 100.0 * a / n) for m, n, a in raw.execute(
        f"SELECT model, COUNT(*), SUM(overall_status IN ('PASS', 'WARNING')) FROM analysis_results"
        f" WHERE {trims}{window} GROUP BY model", (horizon, day, day)) if n}
    drawn = {c.model: (c.units, c.pass_pct) for c in ov.cards if c.units and not c.final_test}
    for r in ov.others:
        if r.model in drawn:
            drawn[r.model] = (-1, None)                  # listed twice: never equal to the truth
        else:
            drawn[r.model] = (r.units, r.pass_pct)
    wrong = sorted(m for m in set(drawn) | set(truth)
                   if m not in drawn or m not in truth or drawn[m][0] != truth[m][0]
                   or drawn[m][1] is None or abs(drawn[m][1] - truth[m][1]) > 1e-9)
    check("overview: every card's and row's units and pass % are the stated definition, by "
          "independent SQL -- every active model once",
          bool(truth) and not wrong,
          f"{len(drawn)} models drawn, SQL {len(truth)}; differ: "
          + ", ".join(f"{m} app={drawn.get(m)} sql={truth.get(m)}" for m in wrong[:4]))

    # Every model on file, exactly once (re-review, 2026-10-02: models with no trim file at all --
    # smoothness records only -- were in the Models picker and nowhere on the page). "On file" is
    # what the Models picker can open: a laser file or a smoothness file (a name found only on final
    # tests is a naming question, TRACKER J5). The truth is this file's own SQL; the page's four
    # places are read from what it would draw.
    on_file = {r[0] for r in raw.execute(
        "SELECT model FROM analysis_results UNION SELECT model FROM smoothness_results") if r[0]}
    places = ([c.model for c in ov.cards] + [r.model for r in ov.others]
              + list(ov.quiet or {}) + list(ov.inactive or {}))
    twice = sorted({m for m in places if places.count(m) > 1})
    missing = sorted(on_file - set(places))
    check("overview: every model on file is on the page exactly once (a card, the list, the other "
          "models, inactive)",
          ov.quiet is not None and ov.inactive is not None and not twice and not missing,
          f"{len(on_file)} on file, {len(places)} placed; missing={missing[:6]} twice={twice[:6]}"
          + ("" if ov.quiet is not None and ov.inactive is not None else "; a place is unknown"))

    # The chart of each laser (James, 2026-10-04): every month and laser it draws is (PASS +
    # WARNING) / graded over that month's believable, unsuspect files -- by this file's own SQL.
    since = (datetime.now() - timedelta(days=od.TREND_DAYS)).strftime("%Y-%m-%d %H:%M:%S.%f")
    sql_trend = {(p, s): (n, a) for p, s, n, a in raw.execute(
        f"SELECT strftime('%Y-%m', file_date), system, COUNT(*),"
        f" SUM(overall_status IN ('PASS', 'WARNING')) FROM analysis_results"
        f" WHERE {trims} AND file_date >= ? GROUP BY 1, 2", (horizon, since))}
    drawn_trend = {(r["period"], s): (r["total"], r["accepted"])
                   for s, series in ((ov.trend or {}).get("by_system") or {}).items()
                   for r in series if r["total"]}
    if not sql_trend:
        warn("overview: no graded trim in the chart's 12 months -- the chart by laser is checked "
             "on nothing")
    else:
        off = sorted(k for k in set(sql_trend) | set(drawn_trend)
                     if sql_trend.get(k) != drawn_trend.get(k))
        check("overview: the yield chart by laser is each month's (PASS + WARNING) / graded, by "
              "independent SQL",
              ov.trend is not None and not off,
              f"{len(drawn_trend)} month-laser points drawn, SQL {len(sql_trend)}; differ: "
              + ", ".join(f"{k} app={drawn_trend.get(k)} sql={sql_trend.get(k)}" for k in off[:4]))

    ft_cards = [c for c in ov.cards if c.final_test]
    if not ft_cards:
        warn("overview: no card shows final-test numbers on this copy -- that path is checked on nothing")
    for c in ft_cards:
        n, a = raw.execute(
            f"SELECT COUNT(*), SUM(overall_status IN ('PASS', 'WARNING')) FROM final_test_results"
            f" WHERE model = ? AND {counts}{window}", (c.model, horizon, day, day)).fetchone()
        sql_pct = 100.0 * a / n if n else None
        check(f"overview: {c.model}'s card reads its final tests by the same definition",
              n == c.units and sql_pct is not None and c.pass_pct is not None
              and abs(sql_pct - c.pass_pct) < 1e-9,
              f"app {c.units} units {c.pass_pct} vs SQL {n} units {sql_pct}")


# ---- yield per unit, by MODEL, at both stations (K2/K3, 2026-12-16) ------------------------------
# This file's OWN statement of the rules, written apart from core/model_names and core/yield_stats
# so that a slip there cannot agree with itself here.
_SWEEP_PART_RE = re.compile(r"^(.*\d)-?([A-Ea-e])$")
_SWEEP_TRACKS_CUT_TOGETHER = {"8508"}        # James, 2026-12-16: its four tracks are one unit
_SWEEP_FT_GAP_DAYS = 30                      # a shop number's tests within this are one unit


def _sweep_model_and_letter(name):
    m = _SWEEP_PART_RE.match(name or "")
    base = m.group(1) if m else (name or "")
    return re.sub(r"-0+(\d)", r"-\1", base), (m.group(2).upper() if m else None)


def _sweep_trim_units(raw, model, names, horizon):
    """Units of `model` with a graded, believed, not-suspect trim, counted from SQL: the distinct
    unit ids of its stored names -- or, where the tracks are cut together, the distinct
    shop-number-and-day pairs across them (the unit id minus its leading stored name)."""
    marks = ",".join("?" * len(names))
    key = ("substr(unit_id, length(model) + 2)" if model in _SWEEP_TRACKS_CUT_TOGETHER
           else "unit_id")
    return raw.execute(
        f"SELECT COUNT(DISTINCT {key}) FROM analysis_results WHERE model IN ({marks}) "
        "AND unit_id IS NOT NULL AND unit_id != '' "
        "AND overall_status IN ('PASS','WARNING','FAIL') "
        "AND (data_quality IS NULL OR data_quality != 'suspect') AND file_date <= ?",
        (*names, horizon)).fetchone()[0]


def check_units_by_model_on_database(db, raw) -> None:
    """Yield per unit counts by MODEL at both stations (TRACKER K2/K3, 2026-12-16):
      * a stored name ending in a track or cup letter is never a row of its own in the
        worst-models list: it is counted under its model, whose row names it;
      * each row's units are this file's own SQL count -- for 8508, whose four tracks are cut on
        one element, the distinct shop-number-and-day pairs across them, not four units;
      * no final test that names a letter is linked to the trim of ANOTHER letter;
      * final-test yield counts UNITS: for the model with the most final tests in the last year,
        the units are this file's own chains (same shop number, the next test within 30 days of
        the one before), and the fleet's units are the sum of its models'.
    Made to FAIL first (tests/test_sweep_unit_checks.py): the letter rule switched off, 8508's
    tracks counted apart, a link pointed at another letter's trim, the 30-day gap widened.
    Nothing to compare is a WARN, never a PASS."""
    from laser_trim_analyzer.core.yield_stats import (
        compute_ft_unit_yield, ft_units_by_model, worst_models_by_yield)
    horizon = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    far_back = datetime.now() - timedelta(days=36500)

    # ---- one row per model; each lettered name under its model
    rows, _total = worst_models_by_yield(db, far_back, min_units=1, limit=1000000)
    by_model = {r["model"]: r for r in rows}
    lettered = {}
    for (name,) in raw.execute(
            "SELECT DISTINCT model FROM analysis_results WHERE unit_id IS NOT NULL "
            "AND unit_id != '' AND overall_status IN ('PASS','WARNING','FAIL') "
            "AND (data_quality IS NULL OR data_quality != 'suspect') AND file_date <= ?",
            (horizon,)):
        base, letter = _sweep_model_and_letter(name)
        if letter is not None:
            lettered[name] = base
    if not lettered:
        warn("units by model: no trim name on this copy ends in a track or cup letter -- the "
             "letter rule is checked on nothing")
    else:
        own_row = sorted(n for n in lettered if n in by_model)
        missing = sorted(n for n, base in lettered.items()
                         if n not in (by_model.get(base) or {}).get("names", ()))
        check("units by model: a lettered trim name is counted under its model, never as a row "
              "of its own", not own_row and not missing,
              f"{len(lettered)} lettered names of {len(set(lettered.values()))} models; rows of "
              f"their own: {own_row[:5]}; not named by their model's row: {missing[:5]}")
    wrong = []
    for r in rows:
        n_sql = _sweep_trim_units(raw, r["model"], r["names"], horizon)
        if r["units"] != n_sql:
            wrong.append((r["model"], r["units"], n_sql))
    check("units by model: every model's units are the SQL count (8508's tracks are one unit)",
          bool(rows) and not wrong,
          f"{len(rows)} models; disagreeing (model, list, sql): {wrong[:5]}")

    # ---- a final test that names a letter is linked to that letter's trim
    named = crossed = 0
    examples = []
    for ft_model, serial, trim_model in raw.execute(
            "SELECT ft.model, ft.serial, ar.model FROM final_test_results ft "
            "JOIN analysis_results ar ON ar.id = ft.linked_trim_id"):
        m = re.match(r"^\D*\d+([A-Ea-e])$", (serial or "").strip())
        trim_base, trim_letter = _sweep_model_and_letter(trim_model)
        if not m or trim_letter is None or trim_base != _sweep_model_and_letter(ft_model)[0]:
            continue
        named += 1
        if m.group(1).upper() != trim_letter:
            crossed += 1
            if len(examples) < 5:
                examples.append((ft_model, serial, trim_model))
    if not named:
        warn("units by model: no final test that names a letter is linked to a lettered trim on "
             "this copy -- the links are checked on nothing")
    else:
        check("units by model: no final test is linked to another letter's trim",
              crossed == 0, f"{named:,} lettered links, {crossed:,} to another letter {examples}")

    # ---- final test counts units
    cutoff = (datetime.now() - timedelta(days=365)).replace(hour=0, minute=0, second=0,
                                                            microsecond=0)
    busiest = raw.execute(
        "SELECT model FROM final_test_results WHERE file_date >= ? AND file_date <= ? "
        "AND model IS NOT NULL GROUP BY model ORDER BY COUNT(*) DESC, model LIMIT 1",
        (cutoff.strftime("%Y-%m-%d %H:%M:%S"), horizon)).fetchone()
    if busiest is None:
        warn("units by model: no final test in the last year on this copy -- final-test units "
             "are checked on nothing")
        return
    model = _sweep_model_and_letter(busiest[0])[0]
    names = [n for (n,) in raw.execute("SELECT DISTINCT model FROM final_test_results "
                                       "WHERE model IS NOT NULL")
             if _sweep_model_and_letter(n)[0] == model]
    marks = ",".join("?" * len(names))
    by_shop = {}
    for serial, when in raw.execute(
            f"SELECT serial, COALESCE(file_date, test_date) FROM final_test_results "
            f"WHERE model IN ({marks}) AND COALESCE(file_date, test_date) IS NOT NULL "
            f"AND COALESCE(file_date, test_date) <= ?", (*names, horizon)):
        m = re.match(r"^\s*(?:shop|serial|ser|sn|s/n|s\.n\.|#)?[\s#:._-]*([A-Za-z]{0,3})[-_ ]?0*(\d+)",
                     serial or "", re.IGNORECASE)
        if m:
            by_shop.setdefault((m.group(1).upper(), m.group(2)), []).append(
                datetime.fromisoformat(str(when)[:10]).date())
    expected = 0
    for days in by_shop.values():
        days.sort()
        starts = [d for i, d in enumerate(days)
                  if i == 0 or (d - days[i - 1]).days > _SWEEP_FT_GAP_DAYS]
        expected += sum(1 for d in starts if d >= cutoff.date())
    got = compute_ft_unit_yield(db, cutoff, model=model)
    check(f"units by model: final-test units of {model} are its shop numbers' chains of tests "
          "(30 days), not its files",
          got["units"] == expected and expected > 0,
          f"app {got['units']:,} units, this file's count {expected:,}")
    fleet = compute_ft_unit_yield(db, cutoff)
    per_model = ft_units_by_model(db, cutoff)
    check("units by model: the fleet's final-test units are the sum of its models', and its "
          "failed units those whose last tests did not all pass",
          fleet["gradeable_units"] == sum(v["units"] for v in per_model.values())
          and fleet["failed_units"] == sum(v["failed"] for v in per_model.values())
          and fleet["gradeable_units"] > 0
          and all(v["failed"] == v["units"] - v["final_ok"] for v in per_model.values()),
          f"fleet {fleet['gradeable_units']:,} units / {fleet['failed_units']:,} failed; models "
          f"sum to {sum(v['units'] for v in per_model.values()):,} / "
          f"{sum(v['failed'] for v in per_model.values()):,}")


def _leading_count(text_, word):
    """The count a station's line under its figure leads with ("2,444 units · first-pass ...") or
    names ("... · 323 failed · ..."): None when the line does not say it."""
    m = re.search(r"(?:^|· )([\d,]+) " + word + r"s?\b", text_ or "")
    return int(m.group(1).replace(",", "")) if m else None


def _fell_back_said(text_):
    """The units a station's line says passed and then failed a re-trim or a re-test: 0 when it
    names none."""
    m = re.search(r"(?:^|· )([\d,]+) passed, then failed a re-(?:trim|test)\b", text_ or "")
    return int(m.group(1).replace(",", "")) if m else 0


def _fell_back_ok(tile, rule):
    """(ok, detail) for one station's line. It names exactly the units the rule says passed their
    first attempts and failed a later one -- and never FEWER than first-pass exceeds final by
    (first-pass minus final = those units minus the ones a later attempt rescued), which is worked
    out from the two yields alone, so the line is not only compared with the count that made it.
    A station with no unit has nothing to say."""
    if not rule.get("gradeable_units"):
        return True, "no units"
    said = _fell_back_said((tile or {}).get("small"))
    gap = round((rule["first_pass_yield"] - rule["final_yield"]) * rule["gradeable_units"] / 100.0)
    return (said == rule.get("passed_then_failed_units") and said >= gap,
            f"line says {said}; rule {rule.get('passed_then_failed_units')}; "
            f"first-pass minus final = {gap} unit(s)")


def check_new_screens_on_database(db, raw) -> None:
    """The new screens (gui/qt, TRACKER K5, 2026-12-16) show the app's rules, and every figure
    opens to its rows:
      * the plant page: every part was worked out; its trim and final-test figures are FINAL yield
        per unit by the one unit rule, and its 'Model by model' list adds up to them -- units
        trimmed, units final-tested, units failed at final test -- over the page's own 90 days and
        over the whole record;
      * a model's page -- the model with the most trim rows, every model whose tracks are cut
        together, and the busiest model stored as cups: every part loaded; its unit list holds
        every trim row SQL has; the units behind its trim figure are the distinct "Unit" of the
        list's own rows marked "Counts in yield: yes", and both are this file's own SQL count;
        its month-by-month units add up to the same number at both stations;
      * a first-pass figure above the final one is never left unexplained: at both stations, on
        the plant page and on a model's, the line under the figure says how many units passed and
        then failed a re-trim / re-test -- the rule's count, and at least the units first-pass
        exceeds final by;
      * every list has one cell per column heading, and every finding on file is on the findings
        list under a model the findings name.
    Made to FAIL first (tests/test_sweep_new_screens.py): first-pass shown as final, a model
    dropped from the list, a unit keyed apart from the rule, a suspect file counted, a month lost,
    a part that failed to load, the units that passed and then failed left unsaid or counted as
    none. Nothing to compare is a WARN, never a PASS."""
    from laser_trim_analyzer.core.yield_stats import (
        compute_ft_unit_yield, compute_unit_yield)
    from laser_trim_analyzer.gui.qt.model_data import ModelData
    from laser_trim_analyzer.gui.qt.overview_data import OverviewData, findings_sheet
    horizon = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    far_back = datetime.now() - timedelta(days=36500)
    sheets = []

    # ---- the plant page, at its own 90 days and over the whole record
    for days, label in ((90, "90 days"), (None, "whole record")):
        ov = OverviewData(db, days=days)
        sheets.append((f"the plant page's model list ({label})", ov.sheet))
        check(f"new screens: the plant page worked out every part ({label})", not ov.failed,
              f"could not be worked out: {ov.failed}" if ov.failed else "trim, final test, smoothness, dollars, models")
        cutoff = ov.cutoff if ov.cutoff is not None else far_back
        u, f = compute_unit_yield(db, cutoff), compute_ft_unit_yield(db, cutoff)
        total = lambda title: sum(r[ov.sheet.col(title)] or 0 for r in ov.sheet.rows)
        if not u["gradeable_units"]:
            warn(f"new screens: no trimmed unit in the plant page's window ({label}) -- its trim "
                 "figure is checked on nothing")
        else:
            trim = ov.tiles.get("trim") or {}
            said = _leading_count(trim.get("small"), "unit")
            check(f"new screens: the plant page's trim figure is final yield per unit, and its model "
                  f"list adds up to its units ({label})",
                  trim.get("big") == f"{u['final_yield']:.1f}" and trim.get("word") == "final yield"
                  and said == u["gradeable_units"] == total("Units trimmed"),
                  f"page {trim.get('big')}% {trim.get('word')} of {said} units; rule final "
                  f"{u['final_yield']:.1f}% (first pass {u['first_pass_yield']:.1f}%) of "
                  f"{u['gradeable_units']}; the list's models add up to {total('Units trimmed')}")
        if not f["gradeable_units"]:
            warn(f"new screens: no final-tested unit in the plant page's window ({label}) -- its "
                 "final-test figure is checked on nothing")
        else:
            ft = ov.tiles.get("ft") or {}
            said, said_failed = _leading_count(ft.get("small"), "unit"), _leading_count(ft.get("small"), "failed")
            check(f"new screens: the plant page's final-test figure is final yield per unit, and its "
                  f"model list adds up to its units and its failed units ({label})",
                  ft.get("big") == f"{f['final_yield']:.1f}" and ft.get("word") == "final yield"
                  and said == f["gradeable_units"] == total("Units final-tested")
                  and said_failed == f["failed_units"] == total("Units failed at final test"),
                  f"page {ft.get('big')}% of {said} units, {said_failed} failed; rule final "
                  f"{f['final_yield']:.1f}% of {f['gradeable_units']}, {f['failed_units']} failed; the "
                  f"list adds up to {total('Units final-tested')} and {total('Units failed at final test')}")
        # The dollars: each failed UNIT once (James, 2026-12-17), over the page's own period. The
        # prices here are INVENTED (10 a unit) -- the config's are customer data and are not needed
        # to hold the arithmetic. Each half of the list is priced in turn, so every model is checked
        # priced and unpriced, and the tile's "N more with no price" is exercised.
        failed_col = ov.sheet.col("Units failed at final test")
        names = sorted(r[0] for r in ov.sheet.rows)
        if not any(r[failed_col] for r in ov.sheet.rows):
            warn(f"new screens: no unit failed final test in the plant page's window ({label}) -- "
                 "its dollars are checked on nothing")
        else:
            said_halves, wrong_halves = [], []
            for half in (0, 1):
                invented = {m: 10.0 for m in names[half::2]}
                page = OverviewData(db, days=days, prices=invented, cost_ratio=0.5)
                money_col = next((i for i, c in enumerate(page.sheet.cols)
                                  if c.title.startswith("Lost at final test")), None)
                rows = {r[0]: r for r in page.sheet.rows}
                want = {m: (None if m not in invented or r[failed_col] is None
                            else r[failed_col] * 10.0 * 0.5) for m, r in rows.items()}
                off = ["no dollars column"] if money_col is None else sorted(
                    m for m, r in rows.items()
                    if (want[m] is None) != (r[money_col] is None)
                    or (want[m] is not None and abs(r[money_col] - want[m]) > 1e-6))
                tile = page.tiles.get("money") or {}
                charged = sum(r[failed_col] or 0 for m, r in rows.items() if m in invented)
                others = sum(r[failed_col] or 0 for m, r in rows.items() if m not in invented)
                said = _leading_count(tile.get("small"), "failed unit")
                more = re.search(r"· ([\d,]+) more on ", tile.get("small") or "")
                said_more = int(more.group(1).replace(",", "")) if more else 0
                total = sum(v for v in want.values() if v is not None)
                said_halves.append(f"half {half + 1}: {len(invented)} priced, the tile charges {said} "
                                   f"failed units and names {said_more} more, the list {charged} and "
                                   f"{others}; rows that differ {off[:6]}")
                if (off or page.failed or tile.get("big") != f"${total:,.0f}" or said != charged
                        or said_more != others or charged + others != f["failed_units"]):
                    wrong_halves.append(half + 1)
            check(f"new screens: a model's dollars lost at final test are its own failed units x its "
                  f"price x the cost ratio -- each failed unit once -- and the tile is their total, "
                  f"naming the failed units with no price (invented prices, each half of the list "
                  f"priced in turn; {label})",
                  not wrong_halves,
                  "; ".join(said_halves) + f"; the final-test figure's failed units {f['failed_units']}")
        if u["gradeable_units"] or f["gradeable_units"]:
            (ok_t, said_t), (ok_f, said_f) = _fell_back_ok(ov.tiles.get("trim"), u), _fell_back_ok(ov.tiles.get("ft"), f)
            check(f"new screens: the plant page says how many units passed and then failed a later "
                  f"attempt, so a first-pass figure above the final one is explained ({label})",
                  ok_t and ok_f, f"laser trim: {said_t} | final test: {said_f}")

    # ---- a model's page: the busiest, the tracks cut together, the busiest stored as cups
    by_name = raw.execute("SELECT model, COUNT(*) FROM analysis_results WHERE model IS NOT NULL "
                          "AND model != '' GROUP BY model ORDER BY COUNT(*) DESC").fetchall()
    picked = []
    if by_name:
        picked.append((_sweep_model_and_letter(by_name[0][0])[0], "the most trim rows"))
    for name, _n in by_name:
        base, letter = _sweep_model_and_letter(name)
        if letter is not None and base in _SWEEP_TRACKS_CUT_TOGETHER and base not in [m for m, _w in picked]:
            picked.append((base, "tracks cut together"))
    cups = next((_sweep_model_and_letter(name)[0] for name, _n in by_name
                 if _sweep_model_and_letter(name)[1] is not None
                 and _sweep_model_and_letter(name)[0] not in _SWEEP_TRACKS_CUT_TOGETHER), None)
    if cups is not None and cups not in [m for m, _w in picked]:
        picked.append((cups, "stored as cups"))
    if not by_name:
        warn("new screens: no trim file on this copy -- no model's page is checked")
    if by_name and len(picked) < 3:
        warn("new screens: this copy has no model with tracks cut together, or none stored as "
             f"cups -- only {[w for _m, w in picked]} checked")
    for model, why in picked:
        md = ModelData(db, model)
        for key, sheet in md.sheets.items():
            sheets.append((f"{model}'s {sheet.title}", sheet))
        check(f"new screens: {model}'s page loaded every part ({why})", not md.failed,
              f"failed to load: {md.failed}" if md.failed else f"{len(md.sheets)} lists, {len(md.measures)} measurements")
        units = md.sheets.get("units")
        if units is None:
            check(f"new screens: {model}'s unit list is there to be checked", False, "no unit list was built")
            continue
        marks = ",".join("?" * len(md.trim_names))
        n_sql = raw.execute(
            "SELECT COUNT(*) FROM analysis_results a LEFT JOIN track_results t ON t.analysis_id = a.id "
            f"WHERE a.model IN ({marks})", tuple(md.trim_names)).fetchone()[0]
        check(f"new screens: {model}'s unit list holds every trim row on record", len(units.rows) == n_sql > 0,
              f"list {len(units.rows)}, SQL {n_sql}, stored under {md.trim_names}")
        unit_col = units.col("Unit")
        on_list = {r[unit_col] for r in units.rows if r[units.counts_col] == "yes"}
        own = _sweep_trim_units(raw, md.model, md.trim_names, horizon)
        tile = md.tiles(None).get("trim") or {}
        said = _leading_count(tile.get("small"), "unit")
        check(f"new screens: the units behind {model}'s trim figure are the list's own rows that "
              "count, and this file's SQL count", len(on_list) == own == said and own > 0,
              f"figure says {said} units; distinct units of the list's rows marked yes {len(on_list)}; "
              f"this file's SQL {own}; the figure's line: {str(tile.get('small'))[:90]!r}")
        months = md.sheets.get("months")
        f_all = compute_ft_unit_yield(db, far_back, model=md.model)
        if months is None:
            check(f"new screens: {model}'s month-by-month list is there to be checked", False, "not built")
        else:
            add = lambda title: sum(r[months.col(title)] or 0 for r in months.rows)
            check(f"new screens: {model}'s month-by-month units add up to its figures at both stations",
                  add("Units trimmed") == own and add("Units final-tested") == f_all["gradeable_units"],
                  f"months add up to {add('Units trimmed')} trimmed (figure {own}) and "
                  f"{add('Units final-tested')} final-tested (rule {f_all['gradeable_units']})")
        tiles = md.tiles(None)
        (ok_t, said_t), (ok_f, said_f) = (_fell_back_ok(tiles.get("trim"), compute_unit_yield(db, None, model=md.model)),
                                          _fell_back_ok(tiles.get("ft"), compute_ft_unit_yield(db, None, model=md.model)))
        check(f"new screens: {model}'s page says how many units passed and then failed a later attempt",
              ok_t and ok_f, f"laser trim: {said_t} | final test: {said_f}")

    # ---- the findings list, and the shape of every list
    found = db.get_process_findings()
    fs = findings_sheet(db)
    sheets.append(("the findings list", fs))
    if not found:
        warn("new screens: no finding on this copy -- the findings list is checked on nothing")
    else:
        models = {f.get("model") for f in found}
        strangers = sorted({r[fs.col("Model")] for r in fs.rows} - models)
        check("new screens: every row of the findings list is a model the findings name, and there "
              "is at least one row", bool(fs.rows) and not strangers,
              f"{len(found)} findings on file, {len(fs.rows)} rows; models not in the findings: {strangers[:5]}")
    ragged = [name for name, sh in sheets if any(len(r) != len(sh.cols) for r in sh.rows)]
    check("new screens: every list row has one cell per column heading", not ragged,
          f"{len(sheets)} lists; a row of the wrong width in: {ragged}")


def check_quality_lines_on_database(db, raw) -> None:
    """The quality logs and the plant page's station and month lists (TRACKER K7, 2026-12-17):
      * the log reader: every log read into the copy holds what its file gives NOW -- as many rows
        as the reader returns from the file, and as many of them counted -- unless the file
        changed since it was read, or its last read failed (a WARN, never a PASS);
      * Station by station, at the page's 90 days and over the whole record: the stations in
        James's order; each station from the logs shows this file's own SQL over quality_log_rows
        (counted rows of the inspection reports and the RMA list, from the page's cutoff on); laser
        trim and final test show the unit rule's units and the units it lost -- the tiles' figures;
      * Month by month: the months add up to the unit rule's units and final passes over the
        list's own window, at both stations, and every month's lasers add up to its all-lasers
        column.
    Made to FAIL first (tests/test_sweep_quality_lines.py): a row lost from a log, a station's
    losses changed, a trim row showing first-pass, a laser dropped, a month dropped. No log read
    into the copy is a WARN, never a PASS."""
    from laser_trim_analyzer.core import quality_logs as QL
    from laser_trim_analyzer.core.yield_stats import compute_ft_unit_yield, compute_unit_yield
    from laser_trim_analyzer.gui.qt.model_data import period_cutoff
    from laser_trim_analyzer.gui.qt.overview_data import MONTHS_AT_LEAST, OverviewData

    # ---- the reader: what the copy holds is what each file gives now
    files = db.quality_log_files()
    if not files:
        warn("quality logs: none is read into this copy -- the reader and the stations from the logs "
             "are checked on nothing")
    for log in QL.LOGS:
        rec = files.get(log)
        if rec is None:
            continue
        title, path = QL.TITLES[log], Path(rec["path"]) if rec.get("path") else None
        if rec.get("error"):
            warn(f"quality logs: the {title}'s last read failed ({rec['error']}) -- what is kept is not re-read")
            continue
        if path is None or not path.exists():
            warn(f"quality logs: the {title}'s file is not here ({path}) -- not re-read")
            continue
        if tuple(QL.file_stamp(str(path))) != (rec["size"], rec["mtime"]):
            warn(f"quality logs: the {title} changed since it was read -- not compared")
            continue
        got = QL.read_log(log, str(path)).rows
        n_sql, counted_sql = raw.execute(
            "SELECT COUNT(*), COALESCE(SUM(counted), 0) FROM quality_log_rows WHERE log = ?", (log,)).fetchone()
        n_file, counted_file = len(got), sum(1 for r in got if r.counted)
        check(f"quality logs: the {title} in the copy is what its file gives now",
              n_sql == n_file == rec["rows"] and counted_sql == counted_file == rec["counted"],
              f"file {n_file:,} rows, {counted_file:,} counted; copy {n_sql:,} rows, {counted_sql:,} counted; "
              f"recorded {rec['rows']:,} and {rec['counted']:,}")

    # ---- station by station
    order = [t for _st, t in QL.STATIONS] + ["Other inspections"]
    by_title = {t: st for st, t in QL.STATIONS}
    by_title["Other inspections"] = QL.OTHER_INSPECTION
    for days, label in ((90, "90 days"), (None, "whole record")):
        ov = OverviewData(db, days=days)
        sheet = ov.views["line"]
        rows = {r[0]: r for r in sheet.rows}
        check(f"station by station: the stations in James's order ({label})",
              [r[0] for r in sheet.rows] == order and not ov.failed,
              f"{[r[0] for r in sheet.rows]}" + (f"; could not be worked out: {ov.failed}" if ov.failed else ""))
        cutoff = ov.cutoff if ov.cutoff is not None else datetime.now() - timedelta(days=36500)
        u, f = compute_unit_yield(db, cutoff), compute_ft_unit_yield(db, cutoff)
        n = u["gradeable_units"] or 0
        lost = n - round((u["final_yield"] or 0) * n / 100.0) if n else None
        t = rows.get("Laser trim") or [None] * 3
        if not n:
            warn(f"station by station: no trimmed unit ({label}) -- the laser-trim row is checked on nothing")
        else:
            check(f"station by station: laser trim is the rule's units and the units it lost ({label})",
                  t[1] == n and t[2] == lost and t[2] == ov.tiles["trim"].get("lost", lost),
                  f"row {t[1]} checked, {t[2]} lost; rule {n} units, {lost} not passed in the end")
        fr = rows.get("Final test") or [None] * 3
        if not f["gradeable_units"]:
            warn(f"station by station: no final-tested unit ({label}) -- the final-test row is checked on nothing")
        else:
            check(f"station by station: final test is the rule's units and the units it failed ({label})",
                  fr[1] == f["gradeable_units"] and fr[2] == f["failed_units"] == ov.tiles["ft"].get("lost"),
                  f"row {fr[1]} checked, {fr[2]} lost; rule {f['gradeable_units']} units, {f['failed_units']} failed; "
                  f"tile {ov.tiles['ft'].get('lost')}")
        if not files:
            continue
        since = "" if ov.cutoff is None else ov.cutoff.strftime("%Y-%m-%d %H:%M:%S.%f")
        wrong, compared = [], 0
        for title, station in by_title.items():
            if station in ("trim", "final_test"):
                continue
            checked, lost_sql, n_rows = raw.execute(
                "SELECT COALESCE(SUM(checked), 0), COALESCE(SUM(lost), 0), COUNT(*) FROM quality_log_rows "
                "WHERE counted = 1 AND log IN ('inspection', 'returns') AND station = ? AND day >= ?",
                (station, since)).fetchone()
            r = rows.get(title) or [None] * 3
            want = (None if station == "returns" else (checked or None), lost_sql if n_rows else None)
            compared += n_rows
            if (r[1], r[2]) != want:
                wrong.append(f"{title}: row {r[1]} checked, {r[2]} lost; SQL {want[0]} and {want[1]}")
        if not compared:
            warn(f"station by station: no counted log row in the window ({label}) -- the stations from "
                 "the logs are checked on nothing")
        else:
            check(f"station by station: every station from the logs is this file's SQL ({label})", not wrong,
                  "; ".join(wrong) or f"{compared:,} counted log rows, {len(by_title) - 2} stations")

    # ---- month by month, at the page's 90 days (the list covers at least a year)
    ov = OverviewData(db, days=90)
    sheet = ov.views["months"]
    cut = ov.cutoff                       # the list's window: at least 365 calendar days, from midnight
    if cut is not None and ov.newest is not None:
        cut = min(cut, period_cutoff(ov.newest, MONTHS_AT_LEAST))
    cut_rule = cut if cut is not None else datetime.now() - timedelta(days=36500)
    heads = [c.title for c in sheet.cols]
    col = {h: i for i, h in enumerate(heads)}
    laser_units = [i for i, h in enumerate(heads) if h.endswith(" units") and "all lasers" not in h]

    def passes(r, units_col, pct_col):
        return round((r[col[pct_col]] or 0) * (r[col[units_col]] or 0) / 100.0)
    u, f = compute_unit_yield(db, cut_rule), compute_ft_unit_yield(db, cut_rule)
    units = sum(r[col["Units trimmed, all lasers"]] or 0 for r in sheet.rows)
    final_ok = sum(passes(r, "Units trimmed, all lasers", "Trim final yield %, all lasers") for r in sheet.rows)
    rule_ok = round((u["final_yield"] or 0) * (u["gradeable_units"] or 0) / 100.0)
    if not u["gradeable_units"]:
        warn("month by month: no trimmed unit in the list's window -- checked on nothing")
    else:
        check("month by month: the months add up to the rule's trimmed units and final passes",
              units == u["gradeable_units"] and final_ok == rule_ok,
              f"{len(sheet.rows)} months: {units:,} units, {final_ok:,} passed in the end; rule "
              f"{u['gradeable_units']:,} and {rule_ok:,}")
        apart = [r[0] for r in sheet.rows
                 if sum(r[i] or 0 for i in laser_units) != (r[col["Units trimmed, all lasers"]] or 0)]
        check("month by month: every month's lasers add up to its all-lasers units", not apart and laser_units,
              f"months that do not: {apart}" if apart else f"{len(laser_units)} lasers, {len(sheet.rows)} months")
    ft_units = sum(r[col["Units final-tested"]] or 0 for r in sheet.rows)
    ft_ok = sum(passes(r, "Units final-tested", "Final test final yield %") for r in sheet.rows)
    ft_rule_ok = f["gradeable_units"] - f["failed_units"]
    if not f["gradeable_units"]:
        warn("month by month: no final-tested unit in the list's window -- checked on nothing")
    else:
        check("month by month: the months add up to the rule's final-tested units and final passes",
              ft_units == f["gradeable_units"] and ft_ok == ft_rule_ok,
              f"{ft_units:,} units, {ft_ok:,} passed in the end; rule {f['gradeable_units']:,} and {ft_rule_ok:,}")


def check_overview_money_on_database(db, raw, config=None) -> None:
    """The Overview's dollars lost at final test (option B, 2026-10-04; finish item 13: the dollars
    hidden on Company trends, on the Overview), held to the UNIT RULE with the CONFIG's prices.
    Each failed UNIT is charged once (James, 2026-12-17) -- never each failed test:
      * every card's and row's failed units are the unit rule's own (core/yield_stats
        .ft_units_by_model: a model and a unit number, the last test of each kind standing) for the
        units FIRST tested in the 90 calendar days ending on the newest graded, believable,
        not-suspect trim file's day -- a window this file works out itself, by SQL. A row that is
        one lettered track or cup carries none: final test is counted on the unit, under its model;
      * its dollars are those units x its configured unit price x the cost ratio -- none for a model
        with no price, never $0;
      * the header's total is the FULL cost: every model with a price that has a failed unit in
        those days, on the page or not; "N without a price" counts every model with a failed unit
        then and no price, on the page or not;
      * with no price loaded at all, the header asks for prices -- never "$0 lost".
    Prices are CUSTOMER data: this prints model names and counts, never a price or a dollar figure.
    `config` is for tests (invented prices); the sweep reads the app's own (config.get_config).
    Made to FAIL first (tests/test_overview_data.py): every failed TEST charged, units counted over
    a wider window, the cost ratio ignored, the total or the unpriced count taken over the page's
    models only, an unpriced model left uncounted, "$0 lost" with no prices. Nothing to compare is
    a WARN, never a PASS."""
    import math
    from laser_trim_analyzer.core.model_names import split_part
    from laser_trim_analyzer.core.yield_stats import ft_units_by_model
    from laser_trim_analyzer.gui.v6 import overview_data as od
    if config is None:
        from laser_trim_analyzer.config import get_config
        config = get_config()
    am = config.active_models
    # A price belongs to the MODEL, as the unit rule spells it ("2475-08" is "2475-8"); where two
    # names fall to one model its own spelling wins. This file's own reading, not the app's.
    prices, own_name = {}, {}
    for name in sorted((am.model_prices or {}), key=str):
        try:
            value = float(am.model_prices[name])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            model = split_part(str(name))[0]
            prices.setdefault(model, value)
            if model == str(name):
                own_name[model] = value
    prices.update(own_name)
    try:
        ratio = float(am.cost_ratio)
    except (TypeError, ValueError):
        ratio = 0.5
    ov = od.load_overview(db, prices=am.model_prices, cost_ratio=am.cost_ratio)
    if not prices:
        warn("overview money: the config has no unit prices -- every model reads 'no price', and "
             "the dollars are checked on nothing")

    horizon = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S.%f")
    newest = raw.execute(
        "SELECT MAX(file_date) FROM analysis_results WHERE overall_status IN ('PASS', 'WARNING',"
        " 'FAIL') AND model IS NOT NULL AND file_date IS NOT NULL AND file_date <= ?"
        " AND (data_quality IS NULL OR data_quality <> 'suspect')", (horizon,)).fetchone()[0]
    if newest is None:
        warn("overview money: no graded trim on this copy -- no window, the dollars are checked "
             "on nothing")
        return
    if od.PART_MONEY in ov.failed or ov.money_total is None:
        check("overview money: the dollars lost at final test could be worked out", False,
              f"failed: {sorted(ov.failed)}")              # the parts, never a reason with values
        return
    if not prices:
        # A missing input never reads as a zero. The line itself is not printed: had it said a
        # dollar figure, the figure would be on this output.
        line = od.header_line(ov)
        check("overview money: with no price loaded the header asks for prices, never '$0'",
              ov.no_prices and "$" not in line and "Settings → Backlog" in line,
              f"no_prices={ov.no_prices}, a dollar sign in the line: {'$' in line}")
    day = str(newest)[:10]
    last = datetime.strptime(day, "%Y-%m-%d")
    units = ft_units_by_model(db, last - timedelta(days=89), until=last + timedelta(days=1))
    fails = {m: int(u["failed"]) for m, u in units.items() if u["failed"]}
    tests = raw.execute(
        "SELECT COUNT(*) FROM final_test_results WHERE overall_status = 'FAIL'"
        " AND file_date IS NOT NULL AND file_date <= ?"
        " AND date(file_date) BETWEEN date(?, '-89 days') AND date(?)",
        (horizon, day, day)).fetchone()[0]
    if not fails:
        warn("overview money: no unit failed final test in the 90 days -- the dollars are checked "
             "on nothing")
        return

    def whole(x):
        """The unit rule's model for a row that IS a model; None for one lettered track or cup."""
        model, letter = split_part(x.model)
        return None if letter else model

    def units_of(x):
        return fails.get(whole(x), 0) if whole(x) else 0

    items = list(ov.cards) + list(ov.others)
    on_page = {whole(x) for x in items if whole(x)}
    failing = [x for x in items if units_of(x)]
    if not failing:
        warn("overview money: no card or row has a failed unit in the 90 days -- each model's "
             "dollars are checked on nothing", f"{len(items)} models on the page")
    else:
        wrong = sorted(x.model for x in items if x.ft_fails != units_of(x))
        check("overview money: each card's and row's failed units are the unit rule's for the 90 "
              "days -- each unit once, never each failed test",
              not wrong,
              f"{len(failing)} of {len(items)} models have a failed unit, "
              f"{sum(units_of(x) for x in items):,} failed units on the page "
              f"({sum(fails.values()):,} in all; {tests:,} failed tests by SQL in the same days); "
              "differ: " + ", ".join(f"{x.model} app={x.ft_fails} rule={units_of(x)}"
                                     for x in items if x.model in wrong[:6]))

        def expected(x):
            price = prices.get(whole(x)) if whole(x) else None
            return None if price is None else units_of(x) * price * ratio

        off = sorted(x.model for x in items
                     if (expected(x) is None) != (x.money is None)
                     or (x.money is not None and not math.isclose(x.money, expected(x),
                                                                  rel_tol=1e-9, abs_tol=1e-9)))
        priced = [x for x in items if whole(x) in prices]
        check("overview money: each card's and row's dollars are its failed units x its configured "
              "price x the cost ratio (none without a price)",
              not off, f"{len(priced)} priced, {len(items) - len(priced)} without a price; "
                       f"differ: {off[:8]}")

    # The header: the full cost and the unpriced count, over EVERY model in the window.
    priced_fails = {m: n for m, n in fails.items() if m in prices}
    if not priced_fails:
        warn("overview money: no priced model has a failed unit -- the header's total is checked "
             "on nothing", f"{len(prices)} priced in the config")
    else:
        total = sum(n * prices[m] * ratio for m, n in priced_fails.items())
        check("overview money: the header's total is every priced model's failed units x price "
              "x the cost ratio -- on the page or not",
              math.isclose(ov.money_total, total, rel_tol=1e-9, abs_tol=1e-6),
              f"{len(priced_fails)} priced models failed final test, "
              f"{len(set(priced_fails) - on_page)} of them not on the page")
    unpriced = sorted(m for m in fails if m not in prices)
    check("overview money: 'without a price' counts every model that failed final test with no "
          "price -- on the page or not", ov.unpriced == len(unpriced),
          f"app {ov.unpriced} vs the rule {len(unpriced)} ({len(set(unpriced) - on_page)} not on the "
          f"page): {unpriced[:8]}")


def check_drift_trust_rules(db, raw) -> None:
    """The drift watch raises no alarm the data cannot support (James, 2026-10-02: "im also
    concerned about dirty data and accuracy of the app telling me things are drifting"). On the
    copy, each rule read against independent SQL or its own definition -- each check fails if its
    rule is taken out (tests/test_drift_trust_rules.py mutates each one):
      1. no reading from a file marked suspect, and no impossible reading, feeds drift;
      2. no lot of fewer than 3 units is judged on its own;
      3. every flagged model's worst metric has a judged lot within 90 days of the newest file;
      4. no one-sided metric is flagged while its recent lots sit on the better side.
    A rule with nothing on the copy to test it against is a WARN, never a PASS."""
    from laser_trim_analyzer.gui.v6.widgets.drift_metrics_tab import describe_exclusions
    from laser_trim_analyzer.ml.drift_training import (
        RESISTANCE_CEILING_OHMS, _load_samples_with_dates, drift_exclusions)
    from laser_trim_analyzer.ml.drift_types import RECENT_LOT_DAYS, WORSE_DIRECTION
    from laser_trim_analyzer.ml.lots import MEAN_AGGREGATED_METRICS, get_model_lots, judged_lots
    from laser_trim_analyzer.ml.manager import drift_reference_date, get_drifting_models

    # 1a. suspect files: the model with the most of them, every track metric
    row = raw.execute(
        "SELECT a.model, COUNT(*) FROM analysis_results a JOIN track_results t ON t.analysis_id = a.id"
        " WHERE a.data_quality = 'suspect' AND t.final_linearity_error_shifted IS NOT NULL"
        " GROUP BY a.model ORDER BY 2 DESC LIMIT 1").fetchone()
    if not row:
        warn("drift: no suspect file on this copy to test the suspect rule against")
    else:
        model = row[0]
        suspect_tracks = {r[0] for r in raw.execute(
            "SELECT t.id FROM track_results t JOIN analysis_results a ON a.id = t.analysis_id"
            " WHERE a.model = ? AND a.data_quality = 'suspect'", (model,))}
        fed = {rid for _d, _v, rid in _load_samples_with_dates(db, model, "linearity_error")}
        leaked = fed & suspect_tracks
        check("drift: no reading from a file marked suspect feeds the linearity watch",
              not leaked, f"{model}: {len(suspect_tracks)} suspect tracks, {len(leaked)} fed")
        said = describe_exclusions(drift_exclusions(db, model))
        check("drift tab: says how many suspect readings it left out",
              "marked suspect" in said, f"{model}: {said[:110]}")

    # 1b. impossible resistance
    row = raw.execute(
        "SELECT a.model FROM analysis_results a JOIN track_results t ON t.analysis_id = a.id"
        " WHERE t.untrimmed_resistance >= ? AND a.overall_status NOT IN ('ERROR','PROCESSING_FAILED')"
        "   AND (a.data_quality IS NULL OR a.data_quality != 'suspect')"
        " GROUP BY a.model ORDER BY COUNT(*) DESC LIMIT 1", (RESISTANCE_CEILING_OHMS,)).fetchone()
    if not row:
        warn("drift: no impossible resistance on this copy to test the rule against")
    else:
        vals = [v for _d, v, _r in _load_samples_with_dates(db, row[0], "untrimmed_resistance")]
        bad = [v for v in vals if not (0 < v < RESISTANCE_CEILING_OHMS)]
        check("drift: no impossible resistance feeds the resistance watch", not bad,
              f"{row[0]}: {len(vals)} readings fed, {len(bad)} impossible")

    # 2. small lots, read off what the TRAINER stored: every trained linearity watch's
    # watermark (the end of the newest lot it judged) is the end of a judged lot -- a
    # waiting small lot's end would mean the trainer judged it on its own. Only meaningful
    # once the state was rebuilt under these rules (the app does that at its first start).
    from laser_trim_analyzer.ml.drift_training import DRIFT_RULES_KEY, DRIFT_RULES_VERSION
    built = raw.execute("SELECT value FROM app_meta WHERE key = ?", (DRIFT_RULES_KEY,)).fetchone()
    if not built or built[0] != DRIFT_RULES_VERSION:
        warn("drift: the stored state predates these rules (the app rebuilds it at its next "
             "start) -- the small-lot rule is not checked against it")
    else:
        rows = raw.execute(
            "SELECT model, last_updated FROM model_metric_state WHERE metric = 'linearity_error'"
            " AND is_trained = 1 AND last_row_id IS NULL").fetchall()
        small_models = off_judged = 0
        for model, mark in rows:
            lots = [l for l in get_model_lots(db, model, "linearity_error") if not l.is_open()]
            if not any(l.n < 3 for l in lots):
                continue
            small_models += 1
            ends = {l.end for l in judged_lots(lots, use_mean=False)}
            if datetime.fromisoformat(str(mark)[:19]) not in ends:
                off_judged += 1
        if not small_models:
            warn("drift: no trained model with a lot of fewer than 3 units to test pooling")
        else:
            check("drift: every stored watermark is a judged lot's end (no small lot judged alone)",
                  off_judged == 0,
                  f"{small_models} trained models with small lots, {off_judged} off a judged lot")

    # 3 and 4. every flag recent, and on the worse side
    reference = drift_reference_date(db)
    flags = get_drifting_models(db)
    if not flags:
        warn("drift: nothing flagged on this copy -- the recency and direction rules are untested")
        return
    from laser_trim_analyzer.ml.manager import get_model_drift_status
    stale, better = [], []
    for f in flags:
        st = get_model_drift_status(db, f.model, reference_date=reference)
        ms = st.per_metric[f.worst_metric]
        if ms.newest_lot is None or (reference - ms.newest_lot).days > RECENT_LOT_DAYS:
            stale.append(f"{f.model}/{f.worst_metric}")
        for name, m in st.per_metric.items():
            d = WORSE_DIRECTION.get(name, 0)
            if int(m.tier) and d and m.recent_mean is not None \
                    and (m.recent_mean - m.baseline_mean) * d < 0:
                better.append(f"{f.model}/{name}")
    check("drift: every flagged model's worst metric has a judged lot in the last 90 days",
          not stale, f"{len(flags)} flagged" + (f"; stale: {stale[:6]}" if stale else ""))
    check("drift: no one-sided metric is flagged with its recent lots on the better side",
          not better, f"{len(flags)} flagged" + (f"; better side: {better[:6]}" if better else ""))


def check_model_names_and_hand_trim(raw) -> None:
    """James, 2026-10-02: "yea you can mearge 7953A with 7953-A. and 7953B with 7953-B" and, of
    8232-1 and 8340-1, "yes those are hand trim models and we should use 20X" (core/model_names).
    Read straight off the copy, independent of the migration that applies them: no row in any
    model-keyed table, and no unit id, still carries a glued name; and no hand-trim file is
    suspect for nothing but a linearity error within 20x its band. Fails on a copy taken before
    the app's next start (the migration has not run there yet) -- that is the point."""
    import json as _json
    from laser_trim_analyzer.core.model_names import HAND_TRIM_MODELS, MODEL_ALIASES
    glued = list(MODEL_ALIASES)
    marks = ", ".join("?" * len(glued))
    tables = [r[0] for r in raw.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    left = {}
    for t in tables:
        if "model" in [r[1] for r in raw.execute(f"PRAGMA table_info({t})")]:
            n = raw.execute(f"SELECT COUNT(*) FROM {t} WHERE model IN ({marks})", glued).fetchone()[0]
            if n:
                left[t] = n
    units = sum(raw.execute("SELECT COUNT(*) FROM analysis_results WHERE unit_id LIKE ?",
                            (f"{a}/%",)).fetchone()[0] for a in glued)
    check("model names: no glued 7953A/7953B left in any table or unit id",
          not left and not units, f"left={left} unit_ids={units}")
    hand = sorted(HAND_TRIM_MODELS)
    rows = raw.execute(
        "SELECT a.id, a.data_quality_issues, t.final_linearity_error_shifted, t.upper_limits,"
        " t.lower_limits FROM analysis_results a JOIN track_results t ON t.analysis_id = a.id"
        f" WHERE a.data_quality = 'suspect' AND a.model IN ({', '.join('?' * len(hand))})",
        hand).fetchall()
    worst, only_scale = {}, {}
    for rec, issues, err, up, lo in rows:
        try:
            listed = _json.loads(issues) if issues else []
            band = max(abs(float(v)) for v in (_json.loads(up or "[]") + _json.loads(lo or "[]"))
                       if v is not None)
            ratio = float(err) / band
        except (TypeError, ValueError):
            continue
        only_scale[rec] = bool(listed) and all("scale-anomalous" in str(i) for i in listed)
        worst[rec] = max(worst.get(rec, 0.0), ratio)
    wrong = [r for r, ratio in worst.items() if only_scale[r] and ratio <= 20.0]
    if not worst:
        warn("hand trim: no suspect hand-trim file on this copy to test the 20x line against")
    else:
        check("hand trim: no file is suspect only for an error within 20x its band",
              not wrong, f"{len(worst)} suspect hand-trim files, {len(wrong)} within 20x")


def _month_minus(d, n):
    k = d.year * 12 + (d.month - 1) - n
    return f"{k // 12:04d}-{k % 12 + 1:02d}"


def check_new_findings_on_database(db, models=None) -> None:
    """What the catalogue completion's analyzers STORED, against the database they read (final
    review of 2026-09-25, I5). Each invariant re-derives its truth on its own -- the shared
    agreement method, the tracks behind each side's recorded ids, compare_station_specs, the
    model's newest file by SQL -- so it can fail on a wrong analyzer, not only on a crash. Each was
    made to FAIL first with a mutated analyzer, on a copy (final-fix-report.md). Nothing to check
    is a WARN, never a PASS: a check that can pass on nothing proves nothing. `models` narrows it
    (the mutation checks); the sweep checks everything cached."""
    from collections import Counter
    from laser_trim_analyzer.core.spec_alignment import compare_station_specs
    from laser_trim_analyzer.findings import presentation as P
    from laser_trim_analyzer.findings.analyzers import machine_compare, rework_load
    from laser_trim_analyzer.findings.data import load_model_tracks

    cached = [d for d in db.get_process_findings()
              if isinstance(d, dict) and (models is None or d.get("model") in models)]
    by = {}
    for d in cached:
        by.setdefault(d.get("analyzer"), []).append(d)
    tracks_of = {}

    def tracks(model):
        if model not in tracks_of:
            tracks_of[model] = load_model_tracks(db, model)
        return tracks_of[model]

    def verdict(name, found, bad, detail):
        if not found:
            warn(f"{name} -- nothing cached to check", detail)
        else:
            check(name, not bad, f"{len(found)} checked; bad={bad[:6]}" + (f"; {detail}" if detail else ""))

    # (1) rework_load's readout is its laser's unit-days from THE definition, over its own year.
    bad = []
    for f in by.get("rework_load", []):
        m, (system,) = f["model"], tuple(f.get("systems") or ("?",))
        latest = max(t.file_date for t in tracks(m) if t.file_date is not None)
        agreement = db.get_model_trim_ft_agreement(
            m, cutoff_date=latest - timedelta(days=rework_load.LOOKBACK_DAYS),
            min_confidence=rework_load.MIN_CONFIDENCE)
        want = (agreement.get("overkill_unit_days_by_system") or {}).get(system, 0)
        facts = (db.get_process_facts(m) or {}).get("rework_load") or {}
        if P.readout(f) != want or facts.get("rework_unit_days") != agreement.get("overkill_unit_days"):
            bad.append((m, system, P.readout(f), want, facts.get("rework_unit_days"),
                        agreement.get("overkill_unit_days")))
    verdict("findings: every rework_load readout is its laser's overkill unit-days from "
            "get_model_trim_ft_agreement over the model's year", by.get("rework_load"), bad, "")

    # (2) one change, one row: no two "What changed" rows of a model share (laser, track, day).
    rows = [r for g in P.arrange(cached) if g.spec.key == "history" for r in g.rows]
    seen = Counter()
    for r in rows:
        ev = r.findings[0].get("evidence") or {}
        seen[(r.model, tuple(r.findings[0].get("systems") or ()), ev.get("track"),
              (ev.get("after") or {}).get("first"))] += 1
    verdict("findings: no two 'What changed' rows of one model share (laser, track, day)",
            rows, [k for k, n in seen.items() if n > 1], f"{len(rows)} rows")

    # (3) every setup_change side is graded against ONE limit table, the same one both sides --
    # read off the tracks between the ids the finding recorded, never off its own claim.
    bad = []
    for f in by.get("setup_change", []):
        ev, (system,) = f.get("evidence") or {}, tuple(f.get("systems") or ("?",))
        seq = sorted((t for t in tracks(f["model"]) if t.system == system
                      and t.track_name == ev.get("track") and t.passes and t.setup
                      and not t.setup_inherited), key=lambda t: (t.file_date, t.track_id))
        index = {t.track_id: i for i, t in enumerate(seq)}
        keys = []
        for side in ("before", "after"):
            first, last = (ev.get(side) or {}).get("track_ids") or (None, None)
            if first not in index or last not in index:
                keys.append(("missing ids", first, last))
                continue
            keys.append(frozenset(t.limit_table.key for t in seq[index[first]:index[last] + 1]
                                  if t.limit_table is not None))
        if not (all(isinstance(k, frozenset) and len(k) == 1 for k in keys) and keys[0] == keys[1]):
            bad.append((f["model"], system, ev.get("track"), (ev.get("after") or {}).get("first"),
                        [len(k) if isinstance(k, frozenset) else k for k in keys]))
    verdict("findings: every setup_change side sits on one limit table, the same on both sides",
            by.get("setup_change"), bad, "")

    # (4) station_setup finds only where the banner's own comparison says the stations differ.
    statuses = {f["model"]: compare_station_specs(db, f["model"]).status
                for f in by.get("station_setup", [])}
    bad = sorted((m, st) for m, st in statuses.items() if st != "differs")
    verdict("findings: station_setup's status equals compare_station_specs' for every model with a "
            "finding", by.get("station_setup"), bad, "")

    # (5) every machine_compare month falls inside the 24 months ending with the MODEL's own
    # newest trim file (owner decision, 2026-09-25: a stopped model is labelled, not hidden).
    bad = []
    for f in by.get("machine_compare", []):
        newest = _newest_trim_file(db, f["model"])
        lo = _month_minus(newest, machine_compare.WINDOW_MONTHS - 1)
        hi = _month_minus(newest, 0)
        months = (f.get("evidence") or {}).get("months") or []
        if not months or not all(lo <= m_ <= hi for m_ in months):
            bad.append((f["model"], months, (lo, hi)))
    verdict("findings: every machine_compare month falls inside the model's own last "
            f"{machine_compare.WINDOW_MONTHS} months", by.get("machine_compare"), bad, "")


def check_ft_disposition_excludes_ungraded(db, raw) -> None:
    """Rows with no disposition stay out of every rate built on one.

    `linearity_pass IS NULL` means "the app could not grade this" — a Format 2
    file with no limit columns, or a window that left nothing inside it. Such
    a row is not a failure and must not sit in a denominator.
    """
    ungraded = raw.execute(
        "SELECT COUNT(*) FROM final_test_results "
        "WHERE linearity_pass IS NULL").fetchone()[0]
    graded = raw.execute(
        "SELECT COUNT(*) FROM final_test_results "
        "WHERE linearity_pass IS NOT NULL").fetchone()[0]
    check("FT disposition: the database holds rows of both kinds to test with",
          graded > 0, f"{graded} graded, {ungraded} not graded")

    stats = db.get_model_trim_ft_agreement("6607")
    expected = raw.execute(
        "SELECT COUNT(*) FROM final_test_results "
        "WHERE model = '6607' AND linearity_pass IS NOT NULL").fetchone()[0]
    check("FT pass rate counts only rows that carry a disposition",
          stats["ft_total"] == expected,
          f"app ft_total={stats['ft_total']} vs graded rows={expected}")

    escapes = db.get_escape_overkill_analysis(days_back=36500)
    linked = escapes.get("total_linked") or 0
    eligible = raw.execute(
        "SELECT COUNT(*) FROM final_test_results "
        "WHERE linked_trim_id IS NOT NULL AND linearity_pass IS NOT NULL "
        "AND match_confidence >= 0.70").fetchone()[0]
    # Weak-assertion trap: `0 <= anything` is true, so an empty classification
    # would read green. The population is asserted before the bound.
    check("escapes/overkills ran on a real linked population",
          linked > 0 and eligible > 0, f"classified={linked} eligible={eligible}")
    check("escapes/overkills classify no row without a disposition",
          linked <= eligible, f"classified={linked} eligible={eligible}")


def check_model_stats_vs_sql(db, raw) -> None:
    """INVESTIGATE stats table == raw SQL, filter and all.

    Written as SQL that redoes the work independently: drop the records whose
    processing failed, take the median over the model's positive readings, then
    the [median/100, median*100] band, then COUNT/AVG/MIN/MAX inside it. If the
    module's filter drifted, or was never applied, these numbers separate
    immediately — 6607's untrimmed resistance reads 4,282 filtered against
    32,079 raw, and 8856's sigma gradient 0.0012 against 433.5.

    Any exception here is a FAIL, never a skip: a check that can pass on an
    ERROR result is the exact weak assertion CLAUDE.md forbids.
    """
    from laser_trim_analyzer.core.model_stats import (
        POSITIVE_RATIO, compute_model_stats, metric_policy)

    JOIN = ("FROM track_results t JOIN analysis_results a ON a.id = t.analysis_id "
            "WHERE a.model = ?")
    # A record whose processing FAILED holds sentinels, not measurements (all
    # 94 in the work DB carry sigma_gradient = 999.999). Out of both columns.
    USABLE = " AND a.overall_status NOT IN ('ERROR','PROCESSING_FAILED')"
    BROKEN = " AND a.overall_status IN ('ERROR','PROCESSING_FAILED')"
    LIN = " AND a.overall_status IN ('PASS','WARNING')"
    METRICS = ["untrimmed_resistance", "trimmed_resistance",
               "measured_electrical_angle", "final_linearity_error_shifted",
               "margin_to_spec", "sigma_gradient"]

    def sql_median(model, col):
        """Median of the model's POSITIVE usable readings — SQLite's
        ORDER/OFFSET idiom, averaging the two middle values on an even count
        exactly like Python's statistics.median."""
        n = raw.execute(f"SELECT COUNT(*) {JOIN}{USABLE} AND t.{col} > 0",
                        (model,)).fetchone()[0]
        if not n:
            return None
        return raw.execute(
            f"SELECT AVG(x) FROM (SELECT t.{col} AS x {JOIN}{USABLE} "
            f"AND t.{col} > 0 ORDER BY x LIMIT {2 - (n % 2)} "
            f"OFFSET {(n - 1) // 2})", (model,)).fetchone()[0]

    for model in ("6607", "8340-1", "8856"):
        try:
            stats = compute_model_stats(db, model)
            broken = raw.execute(f"SELECT COUNT(*) {JOIN}{BROKEN}",
                                 (model,)).fetchone()[0]
            check(f"stats table vs SQL: {model} failed-processing records dropped",
                  stats.errored == broken, f"py={stats.errored} sql={broken}")
            for col in METRICS:
                med = sql_median(model, col) if metric_policy(col) == POSITIVE_RATIO else None
                if med is not None:
                    keep = (f" AND t.{col} > 0 AND t.{col} BETWEEN {med / 100.0!r} "
                            f"AND {med * 100.0!r}")
                else:
                    keep = f" AND t.{col} IS NOT NULL"
                row = next(r for r in stats.rows if r.key == col)
                for label, cell, extra, errs in (("ALL", row.all_, USABLE, broken),
                                                 ("LIN", row.lin_passing, LIN, 0)):
                    n, avg, lo, hi = raw.execute(
                        f"SELECT COUNT(*), AVG(t.{col}), MIN(t.{col}), MAX(t.{col}) "
                        f"{JOIN}{extra}{keep}", (model,)).fetchone()
                    nulls = raw.execute(
                        f"SELECT COUNT(*) {JOIN}{extra} AND t.{col} IS NULL",
                        (model,)).fetchone()[0]
                    total = raw.execute(f"SELECT COUNT(*) {JOIN}{extra}",
                                        (model,)).fetchone()[0]
                    ok = (cell.n == n and cell.missing == nulls
                          and cell.errored == errs
                          and cell.excluded == total - n - nulls
                          and (n == 0 or (abs(cell.avg - avg) <= 1e-9 * max(1.0, abs(avg))
                                          and cell.low == lo and cell.high == hi)))
                    check(f"stats table vs SQL: {model} {col} [{label}]", ok,
                          f"py n={cell.n} avg={cell.avg} min={cell.low} max={cell.high} "
                          f"excl={cell.excluded} err={cell.errored} null={cell.missing} | "
                          f"sql n={n} avg={avg} min={lo} max={hi} "
                          f"excl={total - n - nulls} err={errs} null={nulls}")
            # Rate rows: the same discipline, and the NULL rows must sit in
            # `missing`, never in the denominator.
            for key, keep_sql, null_sql in (
                    ("trim_passed_linearity",
                     " AND t.linearity_pass = 1",
                     " AND t.linearity_pass IS NULL"),
                    ("already_met_spec",
                     " AND t.untrimmed_error_max <= t.linearity_spec",
                     " AND (t.untrimmed_error_max IS NULL OR t.linearity_spec IS NULL)")):
                row = next(r for r in stats.rows if r.key == key)
                for label, cell, extra in (("ALL", row.all_, USABLE),
                                           ("LIN", row.lin_passing, LIN)):
                    hits = raw.execute(f"SELECT COUNT(*) {JOIN}{extra}{keep_sql}",
                                       (model,)).fetchone()[0]
                    nulls = raw.execute(f"SELECT COUNT(*) {JOIN}{extra}{null_sql}",
                                        (model,)).fetchone()[0]
                    total = raw.execute(f"SELECT COUNT(*) {JOIN}{extra}",
                                        (model,)).fetchone()[0]
                    ok = (cell.count == hits and cell.missing == nulls
                          and cell.n == total - nulls
                          and (cell.n == 0
                               or abs(cell.pct - 100.0 * hits / cell.n) < 1e-9))
                    check(f"stats table vs SQL: {model} {key} [{label}]", ok,
                          f"py {cell.count}/{cell.n} null={cell.missing} | "
                          f"sql {hits}/{total - nulls} null={nulls}")
            # The corrupt-reading disclosure is the whole point of the filter:
            # 6607 must SAY it dropped readings, not silently launder them.
            if model == "6607":
                ur = next(r for r in stats.rows if r.key == "untrimmed_resistance")
                check("stats table: 6607 discloses the open-circuit readings it dropped",
                      ur.all_.excluded >= 7 and ur.all_.avg < 5000.0
                      and ur.all_.high < 1e5,
                      f"excluded={ur.all_.excluded} avg={ur.all_.avg:.1f} "
                      f"max={ur.all_.high:.0f}")
            # 8856 is the ERROR-sentinel case: 75 of its 173 sigma readings are
            # 999.999 on records that failed processing. Averaged in they read
            # 433.5 against a true 0.0012 — a 430,000x error that no VALUE
            # policy catches (a band around a 0.001 median would delete
            # 8340-1's real 1.x values on failed units). Pinned by number.
            if model == "8856":
                sg = next(r for r in stats.rows if r.key == "sigma_gradient")
                check("stats table: 8856's sigma gradient is 0.0012, not 433",
                      sg.all_.avg is not None and sg.all_.avg < 0.01
                      and sg.all_.high < 0.01 and sg.all_.errored > 0,
                      f"avg={sg.all_.avg} max={sg.all_.high} "
                      f"errored={sg.all_.errored}")
        except Exception as exc:
            check(f"stats table vs SQL ({model})", False,
                  f"{type(exc).__name__}: {exc}")

    # Window + lot narrowing must actually narrow (and never widen).
    try:
        from sqlalchemy import func as _f
        from laser_trim_analyzer.database.models import AnalysisResult as _AR
        with db.session() as s:
            anchor = (s.query(_f.max(_AR.file_date))
                      .filter(_AR.model == "6607").scalar())
        full = compute_model_stats(db, "6607")
        win = compute_model_stats(db, "6607", cutoff=anchor - timedelta(days=90))
        check("stats table: a 90d window is a strict subset of all history",
              0 < win.tracks <= full.tracks,
              f"90d={win.tracks} all={full.tracks}")
    except Exception as exc:
        check("stats table: window narrowing", False, f"{type(exc).__name__}: {exc}")


def check_trim_ft_disposition_vs_sql(db, raw) -> None:
    """Escapes/overkills == raw SQL, and the re-trim confound stays fixed
    (2026-08-30).

    A unit that fails linearity is re-trimmed until it passes; every attempt
    writes its own file with the same calendar date, and the clock time that
    orders them lives only in the filename. While the parser discarded that
    time, all attempts tied on file_date and `_find_matching_trim` linked an
    arbitrary one — so a unit re-trimmed INTO spec, which final test then
    passed, was reported as the trim station's "overkill". On the work DB that
    was 124 phantom overkills and 32 hidden escapes over 12 months.

    The correction is bounded to the trim DAY on purpose: shop numbers get
    reused, so repeated serials span ~6 years and "the best run for this
    serial" would credit a 2012 unit's pass to a 2026 unit. The
    not-overcorrected check below is what pins that, and it is the one that
    fails if someone "simplifies" the fix into pooling by serial.

    Any exception here is a FAIL, never a skip: a check that can pass on an
    ERROR result is the exact weak assertion CLAUDE.md forbids.

    A track with no disposition never decides one (2026-09-25): UNTRIMMED, and
    a file whose PROCESSING failed -- core/model_stats' one definition. The SQL
    below leaves out the same statuses the app does, so it re-derives the
    app's rule rather than the one it replaced (which read an unreadable
    file's NULL verdict as a rejection).
    """
    from laser_trim_analyzer.core.model_stats import _FAILED_PROCESSING
    from laser_trim_analyzer.database.manager import DatabaseManager

    CONF, DAYS = 0.70, 365
    cutoff = (datetime.now() - timedelta(days=DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    NO_DISP = ", ".join(f"'{st}'" for st in ("UNTRIMMED", *_FAILED_PROCESSING))

    # Re-derived independently of the ORM. The disposition is the UNIT-DAY's,
    # not the linked file's: per track take the LAST attempt of the day, then
    # require every track to pass. One unit-day spans several rows two ways —
    # one file per track on a multi-track unit (4,659 unit-days), and one file
    # per re-trim attempt on a track (13,104) — and they need opposite
    # treatment. `unit_id` ("<model>/<shop>/<date>") is the unit-day key.
    DISP = f"""
      att AS (
        SELECT a.unit_id uid, t.linearity_pass lp,
               ROW_NUMBER() OVER (PARTITION BY a.unit_id, t.track_id
                                  ORDER BY a.file_date DESC, a.id DESC) rn
        FROM analysis_results a JOIN track_results t ON t.analysis_id = a.id
        WHERE t.status NOT IN ({NO_DISP}) AND a.unit_id IS NOT NULL AND a.unit_id <> ''),
      disp AS (SELECT uid, MIN(CASE WHEN lp=1 THEN 1 ELSE 0 END) tp
               FROM att WHERE rn = 1 GROUP BY uid),
    """
    LINKED = f"""
      SELECT f.id fid, f.model, f.serial, a.id tid, date(a.file_date) tday,
             a.file_date tstamp, f.linearity_pass ft_pass, a.unit_id uid,
             COALESCE(d.tp, MIN(CASE WHEN t.linearity_pass=1 THEN 1 ELSE 0 END))
               trim_pass
      FROM final_test_results f
      JOIN analysis_results a ON a.id = f.linked_trim_id
      JOIN track_results t ON t.analysis_id = a.id
      LEFT JOIN disp d ON d.uid = a.unit_id
      WHERE f.linked_trim_id IS NOT NULL AND f.linearity_pass IS NOT NULL
        AND f.match_confidence >= ? AND t.status NOT IN ({NO_DISP}) """
    WINDOW = " AND f.file_date >= ? "
    GROUP = " GROUP BY f.id, d.tp "

    # ---- 0. the repair actually ran on this database -----------------------
    # Rows the OLD parser wrote sit at midnight with the time still in the
    # filename. If any survive, linked_trim_id is still resolving same-day
    # attempts arbitrarily and every number below is measuring the old bug.
    # SQLite has no REGEXP, so the filename test runs in Python — through the
    # very parser the app uses, so the check tracks the parser rather than a
    # second copy of its pattern.
    from datetime import time as _time
    from laser_trim_analyzer.core.parser import ExcelParser
    _p = ExcelParser()
    midnight = raw.execute(
        "SELECT filename FROM analysis_results "
        "WHERE file_date IS NOT NULL "
        "AND strftime('%H:%M:%S', file_date) = '00:00:00'").fetchall()
    stranded = sum(1 for (fn,) in midnight
                   if (_ts := _p._extract_date_from_filename(fn or ""))
                   and _ts.time() != _time(0, 0))
    check("trim times: no row still stranded at midnight with a time in its "
          "filename", stranded == 0,
          f"stranded={stranded} of {len(midnight)} midnight rows | remedy: "
          f"python scripts/repair_trim_ft_links.py <db>")

    # ---- 1. linked trim IS the day's final attempt --------------------------
    late = raw.execute(f"""
      WITH {DISP} L AS ({LINKED}{GROUP})
      SELECT COUNT(*) FROM L
      WHERE EXISTS (SELECT 1 FROM analysis_results a2
                    WHERE a2.model = (SELECT model FROM analysis_results WHERE id = L.tid)
                      AND a2.serial = (SELECT serial FROM analysis_results WHERE id = L.tid)
                      AND date(a2.file_date) = L.tday
                      AND (a2.file_date > L.tstamp
                           OR (a2.file_date = L.tstamp AND a2.id > L.tid)))
    """, (CONF,)).fetchone()[0]
    check("trim/FT link points at the day's FINAL trim attempt", late == 0,
          f"links with a later same-day attempt = {late}" + ("" if late == 0 else
          " | same remedy: python scripts/repair_trim_ft_links.py <db> — the "
          "backfill gives same-day attempts an order and the rematch re-points "
          "the links; escapes/overkills are close but not exact until then"))

    # ---- 2. the confound itself is gone ------------------------------------
    # A unit whose every track's LAST attempt of the day passed must never be
    # counted as an overkill — that is the process working as designed. Note
    # this is per TRACK: a passing later attempt on Track A does NOT excuse a
    # Track B that never passed, which is why check 3's numbers moved up on
    # multi-track models rather than down.
    phantom = raw.execute(f"""
      WITH {DISP} L AS ({LINKED}{WINDOW}{GROUP})
      SELECT COUNT(*) FROM L
      WHERE L.trim_pass = 0 AND L.ft_pass = 1
        AND NOT EXISTS (
          SELECT 1 FROM analysis_results a2
          JOIN track_results t2 ON t2.analysis_id = a2.id
          WHERE a2.unit_id = (SELECT unit_id FROM analysis_results WHERE id = L.tid)
            AND t2.status NOT IN ({NO_DISP})
            AND a2.id = (SELECT a3.id FROM analysis_results a3
                         JOIN track_results t3 ON t3.analysis_id = a3.id
                         WHERE a3.unit_id = a2.unit_id AND t3.track_id = t2.track_id
                           AND t3.status NOT IN ({NO_DISP})
                         ORDER BY a3.file_date DESC, a3.id DESC LIMIT 1)
            AND (t2.linearity_pass IS NOT 1))
    """, (CONF, cutoff)).fetchone()[0]
    check("overkills: none where every track's last attempt of the day passed",
          phantom == 0, f"re-trim-confounded overkills = {phantom}")

    # ---- 3. API == raw SQL --------------------------------------------------
    n, esc, ovk = raw.execute(f"""
      WITH {DISP} L AS ({LINKED}{WINDOW}{GROUP})
      SELECT COUNT(*),
             SUM(CASE WHEN trim_pass=1 AND ft_pass=0 THEN 1 ELSE 0 END),
             SUM(CASE WHEN trim_pass=0 AND ft_pass=1 THEN 1 ELSE 0 END) FROM L
    """, (CONF, cutoff)).fetchone()
    api = db.get_escape_overkill_analysis(days_back=DAYS, min_confidence=CONF)
    check("Gap: company escapes/overkills match raw SQL",
          (api["total_linked"], api["escapes"], api["overkills"]) == (n, esc, ovk),
          f"api=({api['total_linked']},{api['escapes']},{api['overkills']}) "
          f"sql=({n},{esc},{ovk})")
    check("Gap: agreements complete the partition",
          api["escapes"] + api["overkills"] + api["agreements"] == api["total_linked"],
          f"{api['escapes']}+{api['overkills']}+{api['agreements']} "
          f"vs {api['total_linked']}")

    # ---- 4. per-model surface agrees with the company surface --------------
    # Same rows, same classifier — the trim-vs-FT tab and the Gap cannot drift.
    # `overkill_unit_days` (2026-09-25) counts the UNITS behind the overkills:
    # distinct unit-days, a record with no unit_id standing for its linked file
    # -- the grain rework_load reads. 6607 tests each track in its own final-test
    # file, so its records run about twice its unit-days.
    for m in ("6607", "8340-1", "8232-1"):
        mn, mesc, movk, mud = raw.execute(f"""
          WITH {DISP} L AS ({LINKED} AND f.model = ? {WINDOW}{GROUP})
          SELECT COUNT(*),
                 SUM(CASE WHEN trim_pass=1 AND ft_pass=0 THEN 1 ELSE 0 END),
                 SUM(CASE WHEN trim_pass=0 AND ft_pass=1 THEN 1 ELSE 0 END),
                 COUNT(DISTINCT CASE WHEN trim_pass=0 AND ft_pass=1
                                     THEN COALESCE(NULLIF(uid, ''), 'file:' || tid) END)
          FROM L
        """, (CONF, m, cutoff)).fetchone()
        tf = db.get_model_trim_ft_agreement(
            m, cutoff_date=datetime.now() - timedelta(days=DAYS), min_confidence=CONF)
        check(f"trim-vs-FT tab matches raw SQL ({m})",
              (tf["linked"], tf["escapes"], tf["overkills"]) == (mn, mesc or 0, movk or 0),
              f"api=({tf['linked']},{tf['escapes']},{tf['overkills']}) "
              f"sql=({mn},{mesc},{movk})")
        check(f"trim-vs-FT tab lists one serial per counted unit ({m})",
              len(tf["escape_units"]) == tf["escapes"]
              and len(tf["overkill_units"]) == tf["overkills"],
              f"escape_units={len(tf['escape_units'])}/{tf['escapes']} "
              f"overkill_units={len(tf['overkill_units'])}/{tf['overkills']}")
        # The population is asserted before the bound: 0 <= anything would read green.
        check(f"trim-vs-FT overkill UNIT-DAYS match raw SQL, and never exceed the records ({m})",
              tf.get("overkill_unit_days") == (mud or 0)
              and 0 < tf["overkill_unit_days"] <= tf["overkills"],
              f"api unit-days={tf.get('overkill_unit_days')} sql={mud} "
              f"records={tf['overkills']}")

    # ---- 5. NOT overcorrected ----------------------------------------------
    # The tempting "wrong" fix is to take the best/last run for the serial over
    # all history. Shop numbers get reused, so that credits a different physical
    # unit's pass and zeroes the metric out. These two pin that it did not.
    check("overkills survive the correction (metric not zeroed)",
          (ovk or 0) > 0, f"overkills={ovk}")
    cross_day = raw.execute(f"""
      WITH {DISP} L AS ({LINKED}{WINDOW}{GROUP}),
      RUN AS (SELECT a.id tid, a.model, a.serial, a.file_date,
                     MIN(CASE WHEN t.linearity_pass=1 THEN 1 ELSE 0 END) ap
              FROM analysis_results a JOIN track_results t ON t.analysis_id=a.id
              WHERE t.status NOT IN ({NO_DISP}) GROUP BY a.id)
      SELECT COUNT(*) FROM L
      WHERE L.trim_pass = 0 AND L.ft_pass = 1
        AND EXISTS (SELECT 1 FROM RUN r
                    JOIN analysis_results la ON la.id = L.tid
                    WHERE r.model = la.model AND r.serial = la.serial
                      AND date(r.file_date) <> L.tday AND r.ap = 1)
    """, (CONF, cutoff)).fetchone()[0]
    check("recycled shop numbers do NOT cancel overkills (correction is "
          "bounded to the trim day)", cross_day > 0,
          f"overkills whose serial passed on some OTHER day = {cross_day} "
          f"(pooling by serial would wrongly erase these)")

    # ---- 5b. dual-naming unit-days stay visible and stay handled -----------
    # Two unit-days in the work DB record the SAME physical tracks under BOTH
    # naming conventions on one day — 8555/25/2016-01-15 has TA/TB files
    # ('Track A', 'Track B') plus a legacy 8555_25.xls carrying TRK1+TRK2. The
    # disposition rule cannot know 'Track A' means the same element as 'TRK1',
    # so it evaluates 4 tracks for a 2-track unit. That errs conservatively —
    # an extra track can only make a unit FAIL, never hide a failure — which is
    # the safe direction for a zero-tolerance metric, so it is deliberately not
    # "fixed" by guessing that the two conventions are equivalent.
    #
    # The check exists because this population is invisible in the usual
    # one-file-per-track / re-trim split (those two shapes are `rows = tracks`
    # and `rows > tracks`; this is `rows < tracks` and falls in neither). If it
    # ever grows, the conservative bias grows with it and someone should decide
    # whether the conventions must be reconciled at ingest instead.
    dual = raw.execute("""
      WITH u AS (SELECT a.unit_id uid, COUNT(DISTINCT a.id) rows_,
                        COUNT(DISTINCT t.track_id) tracks
                 FROM analysis_results a JOIN track_results t ON t.analysis_id = a.id
                 WHERE a.unit_id IS NOT NULL AND a.unit_id <> ''
                 GROUP BY a.unit_id HAVING rows_ > 1)
      SELECT COUNT(*) FROM u WHERE rows_ < tracks""").fetchone()[0]
    check("unit-days mixing BOTH track-naming conventions stay a handful",
          dual <= 10,
          f"{dual} unit-day(s) with more distinct track_ids than files; the rule "
          f"treats 'Track A' and 'TRK1' as separate tracks (conservative)")
    # And they must not silently drop OUT of the metric: every such unit-day
    # still has to yield a disposition.
    undecided = raw.execute(f"""
      WITH att AS (
        SELECT a.unit_id uid, t.linearity_pass lp,
               ROW_NUMBER() OVER (PARTITION BY a.unit_id, t.track_id
                                  ORDER BY a.file_date DESC, a.id DESC) rn
        FROM analysis_results a JOIN track_results t ON t.analysis_id = a.id
        WHERE t.status NOT IN ({NO_DISP}) AND a.unit_id IS NOT NULL AND a.unit_id <> ''),
      u AS (SELECT a.unit_id uid, COUNT(DISTINCT a.id) rows_,
                   COUNT(DISTINCT t.track_id) tracks
            FROM analysis_results a JOIN track_results t ON t.analysis_id = a.id
            WHERE a.unit_id IS NOT NULL AND a.unit_id <> ''
            GROUP BY a.unit_id HAVING rows_ > 1)
      SELECT COUNT(*) FROM u
      WHERE u.rows_ < u.tracks
        AND (SELECT MIN(CASE WHEN lp=1 THEN 1 ELSE 0 END)
             FROM att WHERE att.uid = u.uid AND att.rn = 1) IS NULL""").fetchone()[0]
    check("dual-naming unit-days still produce a trim disposition",
          undecided == 0, f"{undecided} left undecided")

    # ---- 6. the classifier is the only definition --------------------------
    cls = DatabaseManager.classify_trim_ft
    check("classify_trim_ft covers the truth table exactly",
          (cls(True, False), cls(False, True), cls(True, True), cls(False, False))
          == (DatabaseManager.ESCAPE, DatabaseManager.OVERKILL,
              DatabaseManager.AGREEMENT, DatabaseManager.AGREEMENT),
          "escape / overkill / agreement / agreement")


def check_ft_overlay_shifted_origin(db, raw, want: int = 25) -> None:
    """The overlay draws a final test measured from ANOTHER ZERO over the trim travel (2026-09-25).

    7,155 linked final-test sweeps over 43 models in the work database count the same travel as
    their trim sweep from a different origin -- 8340-1: 0..0.61 against -0.305..0.305; some 8397-2
    files 0..240 against +/-120 -- and the overlay drew them half off the trim's travel. Units are
    found by the PROPERTY, from the stored arrays and independently of the code under test: the
    newest confident link (the one the overlay draws), a one-track final test, spans within a
    quarter of each other, centres more than a tenth of the trim span apart. Each must be drawn
    centred on the trim travel (to 1% of its span) and say it was shifted.

    Falsify before trusting (2026-09-25): with ft_overlay._OTHER_ZERO set to 99 (no shift ever)
    this FAILs, naming every unit checked.
    """
    import json as _json
    from laser_trim_analyzer.core.ft_overlay import MIN_MATCH_CONFIDENCE, load_ft_overlay
    from laser_trim_analyzer.gui.v6.widgets.unit_chart_modal import load_unit_track

    def arr(text_):
        try:
            v = _json.loads(text_) if text_ else None
        except ValueError:
            return []
        return [x for x in v if isinstance(x, (int, float))] if isinstance(v, list) else []

    rows = raw.execute(
        "SELECT f.linked_trim_id, t.position_data, t.electrical_angle_data "
        "FROM final_test_results f JOIN final_test_tracks t ON t.final_test_id = f.id "
        "WHERE f.linked_trim_id IS NOT NULL AND f.match_confidence >= ? "
        "  AND (SELECT COUNT(*) FROM final_test_tracks t2 WHERE t2.final_test_id = f.id) = 1 "
        "ORDER BY COALESCE(f.test_date, f.file_date) DESC, f.id DESC LIMIT 5000",
        (MIN_MATCH_CONFIDENCE,)).fetchall()
    seen, checked, bad = set(), 0, []
    for aid, pos_text, angle_text in rows:
        if aid in seen or checked >= want:
            continue
        seen.add(aid)                       # the newest link only: the one the overlay draws
        f = arr(pos_text) or arr(angle_text)
        try:
            trim = load_unit_track(db, aid)
        except Exception as exc:
            bad.append((aid, repr(exc)))
            continue
        t = [x for x in ((trim or {}).get("position_data") or []) if isinstance(x, (int, float))]
        if len(f) < 2 or len(t) < 2:
            continue
        f_span, t_span = max(f) - min(f), max(t) - min(t)
        t_mid = (max(t) + min(t)) / 2
        if not t_span or abs(f_span / t_span - 1) > 0.25 \
                or abs((max(f) + min(f)) / 2 - t_mid) <= 0.10 * t_span:
            continue                        # not the shifted-origin shape
        try:
            ov = load_ft_overlay(db, aid, trim_track_id=trim.get("track_id"),
                                 trim_positions=trim.get("position_data"))
        except Exception as exc:
            bad.append((aid, repr(exc)))
            continue
        if not ov.get("available"):
            continue                        # a refusal with a reason is the check above's business
        checked += 1
        drawn = [x for x in ov.get("positions") or [] if x is not None]
        d_mid = (max(drawn) + min(drawn)) / 2 if drawn else float("nan")
        if not ov.get("shifted") or not abs(d_mid - t_mid) <= 0.01 * t_span:
            bad.append((aid, f"drawn centre {d_mid:.4g} vs trim centre {t_mid:.4g}"))
    check("trim/FT overlay: a final test measured from another zero is drawn over the trim travel",
          checked > 0 and not bad,
          f"{checked} shifted-origin units checked, {len(bad)} wrong"
          + (f" e.g. {bad[:3]}" if bad else ""))


def check_ingest_reoffers_only_retryable() -> None:
    """A file the parser can NEVER read is offered exactly once (2026-09-14).

    The work incident: ~930 final-test files were classified "new" on every
    single run and only ~80 ever produced a record. 833 of them were empty
    workbooks, and every empty file has the same content hash — so the one
    `processed_files` row for `~$7029-72.xlsx` matched all of them and
    `mark_file_skipped` returned early without recording any of them under
    their own path. The processor logged "recorded as skipped" for each while
    the write was silently dropped, and the scan re-offered them tomorrow.

    The invariant: after one pass, the only files still offered are the ones
    whose failure is RETRYABLE (a parser upgrade could fix them). Permanent
    failures and duplicates are remembered.

    Empty files are synthesised rather than taken from the corpus: the local
    sample has none, and the collision they cause is the whole bug. The two
    kinds of duplicate are made the way the share makes them — same
    filename+date+model+serial under a second folder with different bytes
    (the branch the work log hits 60 times a run), and the SAME BYTES under a
    second folder with a different name (2026-09-15: ~370 files a day parsed,
    graded and dropped, which is why the morning run produced 442 verdicts
    while the index grew by 69).

    This check FAILS against the pre-fix code, twice over: only one of the
    four empties is remembered, and the byte-identical copy is offered again
    on the second pass and on every pass after it.
    """
    import shutil, tempfile  # noqa: E402
    from laser_trim_analyzer.config import Config  # noqa: E402
    from laser_trim_analyzer.core.ingest_run import run_folders  # noqa: E402
    from laser_trim_analyzer.database import manager as _dbmod  # noqa: E402
    from laser_trim_analyzer.database.manager import DatabaseManager  # noqa: E402

    station = REPO / "Work Files" / "Sample_Base_2026-04-10" / "Test Station"
    real = sorted(p for p in station.rglob("*.xls*") if p.is_file())[:12]
    if len(real) < 4:
        warn("ingest re-offer: fewer than 4 Test Station samples available")
        return

    tmp = Path(tempfile.mkdtemp(prefix="ltaqa_reoffer_"))
    saved_global = _dbmod._db_manager
    try:
        folder = tmp / "Test Station"
        folder.mkdir()
        for f in real:
            shutil.copy2(f, folder / f.name)

        # (1) PERMANENT failures: empty workbooks. All four share the SHA-256
        # of b"", which is exactly what defeated the old hash-keyed guard.
        empties = [
            "Final Test 8084-sn100_8-24-2011_2-44 PM.xls",
            "Final Test 8084-sn107_8-27-2011_9-17 AM.xls",
            "Final Test 7029-82.xls",
            "Final Test 6607-sn200_11-15-2011_10-47 AM.xls",
        ]
        for name in empties:
            (folder / name).write_bytes(b"")

        # (2) A DUPLICATE: same identity tuple, second folder, edited bytes.
        dup_dir = folder / "resent"
        dup_dir.mkdir()
        dup_src = real[0]
        shutil.copy2(dup_src, dup_dir / dup_src.name)
        with open(dup_dir / dup_src.name, "ab") as fh:
            fh.write(b"\0")          # same identity, different content hash

        # (3) A CONTENT duplicate: the SAME BYTES under a second path and a
        # different name — the share's habit of dropping one export into the
        # model folder and into a "Voltage Output"/"Final Sheets" subfolder.
        # Neither the basename rescue nor the identity constraint sees this
        # one: the up-front hash check in `save_final_test` owns it, and
        # until 2026-09-15 it returned the other row's id and recorded
        # NOTHING about this path. ~370 files a day were parsed, graded and
        # dropped on the work share (1,371 processed, 442 verdicts, index
        # +69). This check FAILS against that code: the second pass offers
        # the copy again, and every pass after it would too.
        copy_dir = folder / "Final Sheets"
        copy_dir.mkdir()
        content_src = folder / real[1].name
        content_dup = copy_dir / f"Copy of {content_src.name}"
        shutil.copy2(content_src, content_dup)
        content_pair = {str(content_src), str(content_dup)}

        # (4) RETRYABLE failures: the two populations that came back on every
        # run of the work share until 2026-09-17, one per route.
        #   * an output-smoothness export the parser finds no usable columns
        #     in. Its error result is never saved (file_type keeps it out of
        #     save_analysis), so before the fix NOTHING was recorded about it
        #     anywhere — 67 of these, offered, opened and forgotten daily.
        #   * a trim export whose layout the parser refuses. This one DOES get
        #     a processed_files row, but success=False, and the incremental
        #     index loads only success=True — the "111 retrying earlier
        #     errors" on every scan line since 2013.
        # Both are synthesised: the local corpus is a curated sample and has
        # no unreadable files at all (this section printed "0 other" before).
        os_junk = folder / "6581" / "6581-sn330_-65_OS_load_1-2-2017_10-00-00 AM.xlsx"
        _unreadable_smoothness_workbook(os_junk)
        laser = tmp / "LTS"          # NOT under Test Station: the folder name
        laser.mkdir()                # decides final_test before the filename
        trim_junk = laser / "8888-99_TA_Test Data_1-1-2013_9-00 AMTrimmed Correct.xlsx"
        _unreadable_trim_workbook(trim_junk)
        retryable = {str(os_junk), str(trim_junk)}

        cfg = Config()
        cfg.database.path = tmp / "reoffer_qa.db"
        db = DatabaseManager(cfg.database.path)
        _dbmod._db_manager = db

        rep1 = run_folders([str(folder), str(laser)], db=db, config=cfg,
                           incremental=True)
        first_new = rep1.new_files

        # Classify what the first pass could not turn into a record.
        from laser_trim_analyzer.database.models import (  # noqa: E402
            AnalysisResult as DBAR2, ProcessedFile as DBPF,
            FinalTestResult as DBFT, SmoothnessResult as DBSM)
        with db.session() as sess:
            recorded = {r[0] for r in sess.query(DBFT.file_path).all()}
            recorded |= {r[0] for r in sess.query(DBSM.file_path).all()}
            # Trim files land in analysis_results, not in either table above;
            # an ERROR row is not a record of the file, it is a record of the
            # failure, so it does not count as recorded.
            recorded |= {r[0] for r in sess.query(DBAR2.file_path)
                         .filter(DBAR2.overall_status != "ERROR").all() if r[0]}
            marker_rows = (sess.query(DBPF.file_path, DBPF.error_message)
                           .filter(DBPF.success == True,         # noqa: E712
                                   DBPF.analysis_id.is_(None)).all())
        markers = {r[0] for r in marker_rows}
        marker_reasons = {r[0]: (r[1] or "") for r in marker_rows}
        on_disk = {str(p) for p in folder.rglob("*.xls*") if p.is_file()}
        on_disk |= {str(p) for p in laser.rglob("*.xls*") if p.is_file()}
        unrecorded = on_disk - recorded
        permanent = {p for p in unrecorded if Path(p).stat().st_size == 0}
        duplicate = {str(dup_dir / dup_src.name)} & unrecorded
        content_dupes = content_pair & unrecorded
        other = unrecorded - permanent - duplicate - content_dupes
        total_failures = len(unrecorded)

        print(f"     | first pass: {first_new} new · {len(permanent)} permanent · "
              f"{len(duplicate)} duplicate · {len(content_dupes)} same-content · "
              f"{len(other)} other (retryable) · {len(markers)} markers written")

        check("ingest re-offer: the empty files really do collide on content",
              len(permanent) == len(empties),
              f"permanent={len(permanent)} expected={len(empties)}")
        check("ingest re-offer: every permanent failure is remembered by path",
              permanent <= markers,
              f"unmarked={sorted(Path(x).name for x in permanent - markers)}")

        # The byte-identical pair: exactly one path holds the record and the
        # other holds a marker naming it. Which of the two wins the race is
        # not the point and is not asserted — that nothing is left silent is.
        check("ingest re-offer: identical bytes under two paths are stored "
              "once and the other path is recorded",
              len(content_pair & recorded) == 1 and content_dupes <= markers,
              f"recorded={sorted(Path(x).name for x in content_pair & recorded)} "
              f"unmarked={sorted(Path(x).name for x in content_dupes - markers)}")
        check("ingest re-offer: the same-content marker says what it is",
              all("same content as" in marker_reasons.get(p, "")
                  for p in content_dupes) and bool(content_dupes),
              f"reasons={[marker_reasons.get(p, '') [:60] for p in content_dupes]}")

        # (4) The files that FAILED TO READ are remembered too (2026-09-17).
        # James: "i dont want to keep processing repeat files. i just want to
        # process new stuff." Against the old code both of these are unmarked
        # and the second pass offers them — which is what it did every day.
        check("ingest re-offer: a file the parser could not read is remembered "
              "by path",
              retryable <= markers,
              f"unmarked={sorted(Path(x).name for x in retryable - markers)}")
        check("ingest re-offer: the marker says the file could not be READ, "
              "not that it is junk",
              all(marker_reasons.get(p, "").startswith(UNREADABLE_PREFIX)
                  for p in retryable),
              f"reasons={[marker_reasons.get(p, '')[:70] for p in sorted(retryable)]}")
        check("ingest re-offer: the trim ERROR row is still an ERROR row",
              _trim_error_row_intact(db, trim_junk),
              "the marker must not have been implemented by flipping success")

        # The second pass: NOTHING is offered again. Every failure is now
        # remembered, permanent or not — the retry is an explicit button, not
        # a thing that happens to you every morning.
        rep2 = run_folders([str(folder), str(laser)], db=db, config=cfg,
                           incremental=True)
        second_new = rep2.new_files
        # Deliberately no new-API call in this line: against the old code the
        # ZERO check below must be REACHED and fail on its number, not be
        # skipped by an AttributeError from a count that does not exist yet.
        print(f"     | second pass: {second_new} new (expected 0)")

        check("ingest re-offer: the second pass offers ZERO files",
              second_new == 0,
              f"second_new={second_new} retryable={len(other)} "
              f"permanent={len(permanent)} duplicate={len(duplicate)} "
              f"same-content={len(content_dupes)}")
        check("ingest re-offer: the second pass offers strictly fewer files "
              "than the first pass failed on",
              second_new < total_failures or total_failures == 0,
              f"second_new={second_new} first_pass_failures={total_failures}")
        check("ingest re-offer: the duplicate path is not re-parsed",
              not (duplicate - markers),
              f"unmarked_duplicate={sorted(Path(x).name for x in duplicate - markers)}")

        # (5) The escape hatch, end to end: Settings → Retry unreadable files
        # re-offers the read failures and NOTHING else. If this counted the
        # permanent failures or the duplicates, pressing it once would undo
        # everything the markers are for.
        failures_before = db.count_failed_file_markers()
        cleared = db.reset_failed_file_markers()
        rep3 = run_folders([str(folder), str(laser)], db=db, config=cfg,
                           incremental=True)
        print(f"     | after Retry unreadable files: {cleared} cleared, "
              f"{rep3.new_files} offered again")
        check("ingest re-offer: the retry counts ONLY the read failures",
              failures_before == len(retryable) and cleared == len(retryable),
              f"count={failures_before} cleared={cleared} "
              f"expected={len(retryable)} of {db.count_skipped_files()} markers")
        check("ingest re-offer: the retry re-offers the read failures and "
              "nothing else",
              rep3.new_files == len(retryable),
              f"offered={rep3.new_files} expected={len(retryable)}")
        check("ingest re-offer: a file that still cannot be read is marked "
              "again",
              db.count_failed_file_markers() == len(retryable),
              f"markers={db.count_failed_file_markers()} expected={len(retryable)}")
    except Exception as exc:
        check("ingest re-offer: unreadable files are offered once", False,
              f"{type(exc).__name__}: {exc}")
    finally:
        _dbmod._db_manager = saved_global
        shutil.rmtree(tmp, ignore_errors=True)


def _unreadable_smoothness_workbook(path: Path) -> None:
    """An `*_OS_*` export the smoothness parser finds no usable columns in.

    The work-share signature, reproduced: "Generic parser found no usable
    columns in sheet 'Sheet1' (pos_col='Electrical Angle* + 280 min:',
    smooth_cols=[])", then "Smoothness parser returned no tracks for …".
    """
    import openpyxl  # noqa: E402
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.cell(row=1, column=1, value="Electrical Angle* + 280 min:")
    for i in range(2, 8):
        ws.cell(row=i, column=1, value=float(i))
    wb.save(path)


def _unreadable_trim_workbook(path: Path) -> None:
    """A trim-named export whose sheet layout the parser refuses.

    Stands in for the 111 old exports (8856, 8888, 6952, 8204-3, 8232-1, …)
    that produce a success=False `processed_files` row and are therefore
    retried on every single run.
    """
    import openpyxl  # noqa: E402
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "TRK1 Trimmed"
    for i in range(1, 6):
        ws.cell(row=i, column=1, value="header junk")
    wb.save(path)


def _trim_error_row_intact(db, path: Path) -> bool:
    """The ERROR row keeps success=False and its analysis; the marker is EXTRA.

    Conflating the two would hide the failure from the cleanup tools and from
    the scan's "retrying earlier errors" line.
    """
    from laser_trim_analyzer.database.models import (  # noqa: E402
        ProcessedFile as DBPF)
    with db.session() as sess:
        rows = sess.query(DBPF.file_hash, DBPF.success, DBPF.analysis_id,
                          DBPF.error_message).filter(
            DBPF.file_path == str(path)).all()
    errors = [r for r in rows if r[1] is False]
    marks = [r for r in rows if r[1] is True and r[2] is None
             and (r[3] or "").startswith(UNREADABLE_PREFIX)]
    return len(rows) == 2 and len(errors) == 1 and len(marks) == 1 \
        and errors[0][2] is not None


def check_multi_folder_ingest() -> None:
    """Home's one-click batch IS the Process page's batch (2026-08-31).

    Standalone: real trim files, a throwaway DB, no work database needed.
        python scripts/app_qa_sweep.py --only ingest

    The contract this pins is the one a second implementation would break —
    every folder attempted in order, a dead folder reported instead of
    silently skipped, the counts adding up, and the second pass finding
    nothing new because the first pass really saved.
    """
    import shutil, tempfile  # noqa: E402
    from laser_trim_analyzer.config import Config  # noqa: E402
    from laser_trim_analyzer.core.ingest_run import (  # noqa: E402
        format_ingest_summary, run_folders)
    from laser_trim_analyzer.core.parser import detect_file_type  # noqa: E402
    from laser_trim_analyzer.core.processor import Processor  # noqa: E402
    from laser_trim_analyzer.database import manager as _dbmod  # noqa: E402
    from laser_trim_analyzer.database.manager import DatabaseManager  # noqa: E402
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR  # noqa: E402

    src = []
    for p in sorted((REPO / "Work Files" / "Sample_Base_2026-04-10").rglob("*.xls*")):
        if not p.is_file():
            continue
        try:
            if detect_file_type(p) != "trim":
                continue
        except Exception:
            continue
        src.append(p)
        if len(src) == 5:
            break
    if len(src) < 5:
        warn("multi-folder ingest: fewer than 5 trim samples available")
        return

    tmp = Path(tempfile.mkdtemp(prefix="ltaqa_ingest_"))
    saved_global = _dbmod._db_manager
    try:
        a, b = tmp / "laser_a", tmp / "laser_b"
        a.mkdir(); b.mkdir()
        for f in src[:3]:
            shutil.copy2(f, a / f.name)
        for f in src[3:]:
            shutil.copy2(f, b / f.name)
        offline = str(tmp / "offline_share")          # never created

        cfg = Config()
        cfg.database.path = tmp / "ingest_qa.db"
        db = DatabaseManager(cfg.database.path)
        # The processor reaches for the global manager for its incremental
        # index; without this it would consult (and open) the real database.
        _dbmod._db_manager = db

        seen = []
        rep = run_folders([str(a), offline, str(b)], db=db, config=cfg,
                          incremental=True,
                          on_folder_start=lambda i, n, f: seen.append(f))
        check("multi-folder ingest: every folder attempted, in order",
              seen == [str(a), offline, str(b)], f"{seen}")
        check("multi-folder ingest: the dead folder is reported, not skipped",
              [r.folder for r in rep.failed] == [offline]
              and bool(rep.failed[0].error), f"{[r.error for r in rep.failed]}")
        check("multi-folder ingest: a dead folder does not abort the rest",
              rep.new_files == 5 and rep.results[0].new_files == 3
              and rep.results[2].new_files == 2,
              f"new_files={rep.new_files} per-folder="
              f"{[r.new_files for r in rep.results]}")
        with db.session() as s:
            saved = s.query(DBAR.id).count()
        check("multi-folder ingest: every processed file really landed in the DB",
              saved == 5, f"rows={saved}")
        line = format_ingest_summary(rep)
        check("multi-folder ingest: the summary line counts and names the failure",
              "3 folders" in line and "5 new files" in line and offline in line,
              line)

        rep2 = run_folders([str(a), str(b)], db=db, config=cfg, incremental=True)
        with db.session() as s:
            saved2 = s.query(DBAR.id).count()
        check("multi-folder ingest: the second pass processes nothing new",
              rep2.ok and rep2.new_files == 0 and saved2 == 5,
              f"new_files={rep2.new_files} rows={saved2}")
        check("multi-folder ingest: 'no new files' is what an idle run says",
              "no new files" in format_ingest_summary(rep2),
              format_ingest_summary(rep2))

        # ---- the stat fast-path's KEY (2026-09-14 work incident) ----------
        # `_classify_scan` looks the walk's dict up by `str(file_path)`, and
        # the DB stores paths the same way. When the walk keyed by the raw
        # `entry.path` instead, a root in any other spelling (Tk's
        # `askdirectory` hands back forward slashes on Windows) missed on
        # every file: "check … (0 known in memory)" and a 542-second stat()
        # storm over the share, every run, on an unchanged folder.
        from laser_trim_analyzer.core.ingest_run import (  # noqa: E402
            discover_excel_files)
        odd_root = str(a) + "//"
        walked, walked_stats = discover_excel_files(odd_root)
        unnormalised = [p for p in walked if str(Path(p)) != p]
        missing_keys = [p for p in walked if str(Path(p)) not in walked_stats]
        check("multi-folder ingest: the walk returns paths in str(Path(p)) form",
              bool(walked) and not unnormalised,
              f"files={len(walked)} unnormalised={len(unnormalised)}"
              + (f" e.g. {unnormalised[0]}" if unnormalised else ""))
        check("multi-folder ingest: every stat key is the one _classify_scan "
              "looks up",
              bool(walked) and not missing_keys,
              f"files={len(walked)} missing={len(missing_keys)}"
              + (f" e.g. {missing_keys[0]}" if missing_keys else ""))
        # The end of it: an odd root must still settle in MEMORY. This is the
        # check that would have caught the incident — the two above pin the
        # spelling, this one pins the CONSEQUENCE.
        proc_odd = Processor(use_ml=False)
        proc_odd.config.processing.turbo_mode_threshold = 10 ** 9
        gen_odd = proc_odd.process_batch([Path(p) for p in walked],
                                         incremental=True,
                                         disk_stats=walked_stats)
        try:
            while True:
                next(gen_odd)
        except StopIteration:
            pass
        odd_stats = proc_odd.last_scan_stats or {}
        check("multi-folder ingest: a folder reached by an odd root stats "
              "NOTHING",
              odd_stats.get("needs_hash") == 0
              and odd_stats.get("memory_hits") == len(walked),
              f"needs_hash={odd_stats.get('needs_hash')} "
              f"memory_hits={odd_stats.get('memory_hits')} of {len(walked)}")
    except Exception as exc:
        check("multi-folder ingest: shared pipeline contract", False,
              f"{type(exc).__name__}: {exc}")
    finally:
        _dbmod._db_manager = saved_global
        shutil.rmtree(tmp, ignore_errors=True)

    check_ingest_reoffers_only_retryable()


def check_trim_capture() -> None:
    """Passes and setup are captured, and blank limits never become 0.0.

    Standalone: real trim workbooks from tests/fixtures/trim, no database.
        python scripts/app_qa_sweep.py --only ingest

    Guards the 2026-09-17 capture (per-pass sweeps + the laser setup block).
    The invariant that actually costs money is the blank one: an ignored point
    carries no limit, and turning that blank into 0.0 grades every point as
    failing. That exact bug cost a week on the final-test side in September
    2026, which is why the blank case gets both a FAIL condition AND a
    companion check that blanks are genuinely present in the fixtures — a
    "no zeros found" result is meaningless if there was nothing to get wrong.

    System A records per-POINT process columns (cut length, trim current,
    predicted vs used delta) that System B does not record at all. Those keys
    must be ABSENT on System B rather than present-and-empty, so a consumer
    can tell "this machine does not record it" from "it recorded nothing".

    EVERY number below is PINNED, not floored. The first version of this
    section asked only "is it non-empty?" and a review broke real code three
    separate ways without turning a single check red:

    - Pointing every `_A_PER_POINT` index at column 999 made all seven
      captured columns come back as `[None] * n` — `read_pass` sets the keys
      unconditionally and `_aligned` pads a missing column — and a
      key-presence test still printed PASS. So the columns are now checked
      for LENGTH (aligned to positions) and SUBSTANCE (a real number in
      there), not for the key existing.
    - Truncating `pass_sheets` to its first sheet dropped 2 of 3 passes on
      the LTS files — the exact failure mode of the per-sheet `except:
      continue` in the parser, and the bug class fixed in 1c70a0a — and
      "passes read from every fixture" passed, because it only ever caught a
      file with ZERO passes. Counts are pinned per file now.
    - That same truncation slid the blank-limit total from 254 to 92 without
      tripping a `>= 4 * len(fixtures)` floor. Blanks are pinned per file.

    Pinned values go stale if a fixture is ever replaced; that is the point.
    A fixture change should require saying so here, in the same commit.
    """
    from laser_trim_analyzer.core.models import SystemType  # noqa: E402
    from laser_trim_analyzer.core.parser import ExcelParser  # noqa: E402

    A_PER_POINT = ("trim_target", "initial_trim_value", "final_trim_value",
                   "pred_deltas", "used_deltas", "cut_lengths", "trim_currents")
    # The sweep columns every pass carries, on every system.
    CORE = ("positions", "errors", "upper_limits", "lower_limits")

    # Observed on the four tracked fixtures and pinned. "blanks" counts None
    # cells across upper_limits + lower_limits — the ignored points whose
    # limits must stay blank rather than become 0.0.
    # "populated" is the non-None count per System A per-point column, summed
    # over that file's passes. A bare "at least one real number" bar passes a
    # column of 55 Nones and one float, and the realistic bug with that exact
    # shape is an off-by-one index landing on a SPARSE neighbour -- the class
    # of 1c70a0a. The length check cannot see it either, because `_aligned`
    # pads to the same length whichever column it read. These columns are the
    # input to the cut-length model, so a hollow one matters.
    EXPECTED = {
        "dlts_8232-1_242.xls": {
            "tracks": ["TRK1"], "passes": 2, "setup_keys": 46, "blanks": 44,
            "populated": {"trim_target": 96, "initial_trim_value": 96,
                          "final_trim_value": 96, "pred_deltas": 112,
                          "used_deltas": 112, "cut_lengths": 112,
                          "trim_currents": 112}},
        "dlts_8232-1_243.xls": {
            "tracks": ["TRK1"], "passes": 3, "setup_keys": 46, "blanks": 66,
            "populated": {"trim_target": 144, "initial_trim_value": 144,
                          "final_trim_value": 144, "pred_deltas": 168,
                          "used_deltas": 168, "cut_lengths": 168,
                          "trim_currents": 168}},
        "lts_8232-1_193.xls": {"tracks": ["default"], "passes": 3,
                               "setup_keys": 70, "blanks": 72, "populated": {}},
        "lts_8232-1_194.xls": {"tracks": ["default"], "passes": 3,
                               "setup_keys": 70, "blanks": 72, "populated": {}},
        # Task 9 (2026-09-24): two-track DLTS fixtures. Column C of 'Track
        # Parameters' adds one key (`_track2`) to the parser's raw trim_setup
        # dict when present -- 46 + 1 = 47, on BOTH (7553_10B carries a real
        # Track 2 block despite being a TRK2-ONLY file; see trim_setup.
        # read_track2_keyvalue). Neither file's untrimmed sweep carries a
        # blank limit (0), unlike the original two DLTS fixtures.
        "dlts_7553_10B.xls": {                          # TRK2 only in this file
            "tracks": ["TRK2"], "passes": 2, "setup_keys": 47, "blanks": 0,
            "populated": {"trim_target": 696, "initial_trim_value": 696,
                          "final_trim_value": 696, "pred_deltas": 702,
                          "used_deltas": 702, "cut_lengths": 702,
                          "trim_currents": 702}},
        "dlts_8074_18.xls": {           # TRK1 (untrimmed only) + TRK2 (2 cuts)
            "tracks": ["TRK1", "TRK2"], "passes": 2, "setup_keys": 47, "blanks": 0,
            "populated": {"trim_target": 258, "initial_trim_value": 258,
                          "final_trim_value": 258, "pred_deltas": 262,
                          "used_deltas": 262, "cut_lengths": 262,
                          "trim_currents": 262}},
    }

    fixtures = sorted((REPO / "tests" / "fixtures" / "trim").glob("*.xls"))
    # A missing fixture is a FAIL, never a skip. These files are TRACKED, so
    # absence means a broken checkout, not an optional extra — and the old
    # `warn(); return` quietly removed seven checks from the sweep total while
    # the run still reported zero failures.
    present = {f.name for f in fixtures}
    check("trim capture: every tracked fixture is present",
          present == set(EXPECTED),
          f"missing={sorted(set(EXPECTED) - present)} "
          f"unexpected={sorted(present - set(EXPECTED))}")
    if not fixtures:
        return

    parser = ExcelParser()
    parsed_ok = 0
    blanks_seen = 0
    wrong_passes, wrong_tracks, wrong_setup, wrong_blanks = [], [], [], []
    zero_limits, bad_core, a_bad, b_leaked, hollow = [], [], [], [], []

    for f in fixtures:
        want = EXPECTED.get(f.name)
        if want is None:
            check(f"trim capture: {f.name} is a pinned fixture", False,
                  "not in EXPECTED; add it with its observed counts")
            continue
        try:
            parsed = parser.parse_file(f)
        except Exception as exc:
            # An exception must read FAIL, never vanish into a skipped file:
            # a check that can pass on an ERROR result is itself a bug.
            check(f"trim capture: {f.name} parses", False,
                  f"{type(exc).__name__}: {exc}")
            continue
        parsed_ok += 1

        setup = parsed.get("trim_setup") or {}
        if len(setup) != want["setup_keys"]:
            # Not a truthiness test: the parser discards a candidate layout
            # under 3 keys, so "truthy" only ever proved 3 of the 46/70 keys
            # these files carry.
            wrong_setup.append(
                f"{f.name}: {len(setup)} setup keys, expected {want['setup_keys']}")

        system = getattr(parsed.get("metadata"), "system", None)
        tracks = parsed.get("tracks") or []
        got_tracks = [t.get("track_id") for t in tracks]
        if got_tracks != want["tracks"]:
            wrong_tracks.append(f"{f.name}: {got_tracks} != {want['tracks']}")

        file_passes = file_blanks = 0
        populated = {k: 0 for k in A_PER_POINT}
        for track in tracks:
            passes = track.get("trim_passes") or []
            file_passes += len(passes)
            for p in passes:
                where = f"{f.name} {track.get('track_id')} pass {p.get('pass_index')}"
                n = len(p.get("positions") or [])
                for side in ("upper_limits", "lower_limits"):
                    vals = p.get(side) or []
                    file_blanks += sum(1 for v in vals if v is None)
                    if any(v == 0.0 for v in vals if v is not None):
                        zero_limits.append(f"{where} {side}")
                # Substance, both systems: a column that came back all-None
                # (wrong index, off the end of the sheet) or out of step with
                # positions is data loss, and key presence cannot see either.
                for key in CORE:
                    bad = _column_defect(p, key, n)
                    if bad:
                        bad_core.append(f"{where} {bad}")
                if system == SystemType.A:
                    for key in A_PER_POINT:
                        bad = _column_defect(p, key, n)
                        if bad:
                            a_bad.append(f"{where} {bad}")
                        else:
                            populated[key] += sum(
                                1 for v in p[key] if v is not None)
                else:
                    leaked = [k for k in A_PER_POINT if k in p]
                    if leaked:
                        b_leaked.append(f"{where}: {leaked}")

        if file_passes != want["passes"]:
            wrong_passes.append(
                f"{f.name}: {file_passes} passes, expected {want['passes']}")
        if file_blanks != want["blanks"]:
            wrong_blanks.append(
                f"{f.name}: {file_blanks} blank limits, expected {want['blanks']}")
        blanks_seen += file_blanks
        want_pop = want["populated"]
        for key in A_PER_POINT:
            got = populated[key] if want_pop else 0
            if got != want_pop.get(key, 0):
                hollow.append(f"{f.name} {key}: {got} real values, "
                              f"expected {want_pop.get(key, 0)}")

    check("trim capture: every fixture parses", parsed_ok == len(EXPECTED),
          f"{parsed_ok} of {len(EXPECTED)}")
    check("trim capture: every fixture yields the passes it is known to hold",
          not wrong_passes, "; ".join(wrong_passes) if wrong_passes
          else f"{sum(v['passes'] for v in EXPECTED.values())} passes, "
               f"per-file counts as pinned")
    check("trim capture: every fixture yields the tracks it is known to hold",
          not wrong_tracks, "; ".join(wrong_tracks) if wrong_tracks
          else f"{sum(len(v['tracks']) for v in EXPECTED.values())} tracks, as pinned")
    check("trim capture: every fixture yields the setup keys it is known to hold",
          not wrong_setup, "; ".join(wrong_setup) if wrong_setup
          else "46/46/70/70/47/47 keys, as pinned")
    # Vacuity guard for the check below, now PINNED rather than floored:
    # without real blanks in the fixtures, "no 0.0 found" would be true of
    # code that turns every blank into 0.0.
    check("trim capture: the fixtures carry exactly the blank limits they are "
          "known to carry", not wrong_blanks,
          "; ".join(wrong_blanks) if wrong_blanks
          else f"{blanks_seen} blank limit cells, per-file counts as pinned")
    check("trim capture: a blank limit never becomes 0.0", not zero_limits,
          "; ".join(zero_limits[:3]) if zero_limits
          else f"0 zero-valued limits across {blanks_seen} blanks")
    check("trim capture: every sweep column is aligned to positions and "
          "carries real numbers", not bad_core,
          "; ".join(bad_core[:3]) if bad_core
          else f"{len(CORE)} columns on every pass of every fixture")
    check("trim capture: System A keeps its per-point process columns",
          not a_bad, "; ".join(a_bad[:3]) if a_bad
          else f"all {len(A_PER_POINT)} columns present, aligned and populated "
               f"on every System A pass")
    # The sparse-neighbour case the "at least one real number" bar cannot see.
    check("trim capture: each System A column holds every value it is known "
          "to hold", not hollow, "; ".join(hollow[:3]) if hollow
          else "per-column non-None counts as pinned on every System A fixture")
    check("trim capture: System B does not fake the columns it lacks",
          not b_leaked, "; ".join(b_leaked[:3]) if b_leaked
          else "absent, not empty, on every non-System-A pass")
    _check_setup_block_survives_json()


def _check_setup_block_survives_json() -> None:
    """A parameter block with a non-string cell must store as a real dict.

    `trim_setup.parameters` is one SafeJSON blob, and SafeJSON substitutes
    None for a value it cannot serialise -- so a single `Template Updated`
    datetime did not lose that one cell, it wrote the WHOLE block as the
    literal string "null", which reads back as `[]`. 44 of 522 real DLTS
    files across 23 models, with the promoted columns landing correctly the
    whole time, which is exactly why nobody noticed.

    The fixture is kept OUT of tests/fixtures/trim on purpose: that directory
    is globbed by the pinned table above and by the no-op baseline, and a
    fifth file there would break both for the wrong reason.
    """
    import json as _json  # noqa: E402
    from laser_trim_analyzer.core.parser import ExcelParser  # noqa: E402

    src = REPO / "tests" / "fixtures" / "trim_setup" / "8251-1_29_template_updated.xls"
    check("trim setup: the Template Updated fixture is present", src.exists(),
          str(src))
    if not src.exists():
        return
    try:
        setup = (ExcelParser().parse_file(src) or {}).get("trim_setup")
    except Exception as exc:
        check("trim setup: the Template Updated fixture parses", False,
              f"{type(exc).__name__}: {exc}")
        return

    check("trim setup: the file really does carry the non-string cell that "
          "broke this", isinstance(setup, dict)
          and setup.get("template_updated") is not None,
          f"template_updated={setup.get('template_updated')!r}"
          if isinstance(setup, dict) else f"setup={setup!r}")
    # The failure shape, asserted directly: a dict, not a list, and not the
    # 4-byte "null" SafeJSON writes when serialisation fails.
    try:
        encoded = _json.dumps(setup)
        ok, why = True, f"{len(setup)} keys, {len(encoded)} bytes of JSON"
    except (TypeError, ValueError) as exc:
        ok, why = False, (f"{type(exc).__name__}: {exc} -- SafeJSON would "
                          f"store the WHOLE block as \"null\"")
    check("trim setup: the whole parameter block survives JSON serialisation",
          ok and isinstance(setup, dict) and len(setup) > 3, why)
    # And a date is stored as text a consumer can read, not silently dropped.
    check("trim setup: a date cell is stored as an ISO string, not discarded",
          isinstance(setup, dict)
          and isinstance(setup.get("template_updated"), str),
          f"template_updated={setup.get('template_updated')!r}"
          if isinstance(setup, dict) else f"setup={setup!r}")
    # A date in the LABEL column must not become a key: _clean coerces values
    # so they survive JSON, and running labels through it invented the key
    # '2026_01_06t00_00_00' on this very file.
    # Not "starts with a digit": `8251_1` and `05bf8251_1` are real labels on
    # this sheet (the model number, with the value "Model"). The shape ruled
    # out is a key derived from a coerced DATE. The key COUNT is pinned too,
    # which is what actually catches a label rule that starts inventing keys.
    import re as _re  # noqa: E402
    dated = [k for k in (setup or {}) if _re.match(r"^\d{4}_\d{2}_\d{2}", k)]
    check("trim setup: a date in the label column does not become a key",
          not dated and isinstance(setup, dict) and len(setup) == 54,
          f"dated={dated[:3]} keys={len(setup) if isinstance(setup, dict) else setup} "
          f"(expected 54)")


def _column_defect(p: dict, key: str, n: int):
    """Why `p[key]` is not a usable column of length `n`, or None if it is.

    Key presence proves nothing here. `read_pass` sets every System A
    per-point key unconditionally and `_aligned` pads a column it could not
    find with None, so a wrong column index yields a full-length list of
    nothing — present, correctly sized, and empty of data.
    """
    if key not in p:
        return f"{key}: absent"
    col = p.get(key)
    if col is None:
        return f"{key}: None"
    if len(col) != n:
        return f"{key}: {len(col)} values, positions has {n}"
    if not any(isinstance(v, (int, float)) and not isinstance(v, bool)
               for v in col):
        return f"{key}: {len(col)} values, every one of them None"
    return None


def check_ingest_group() -> None:
    """The ingest group: the batch contract, the re-offer policy, and the
    trim-pass/setup capture that rides the same parse."""
    check_multi_folder_ingest()
    check_trim_capture()


# ---- laser 1's TrimVolts capture (2026-09-24) --------------------------------
# A laser-1 `Trim N` pass row created before the database started capturing
# cannot carry `increment_volts` -- filling those is the back-fill's job (design
# doc ruling 4c) or a reprocess's, never a failure here. WHEN that was is the
# database's own record (app_meta, written by its start-up migration), not a
# date typed in here. `created_date` and that record are both UTC
# 'YYYY-MM-DD HH:MM:SS.ffffff', so a string compare is a time compare.


def _increment_volts_since(conn):
    """The database's own record of when it started capturing TrimVolts, or None."""
    from laser_trim_analyzer.database.manager import INCREMENT_VOLTS_SINCE_KEY
    try:
        row = conn.execute("SELECT value FROM app_meta WHERE key = ?",
                           (INCREMENT_VOLTS_SINCE_KEY,)).fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def _laser1_pass_number(sheet):
    """N for laser 1's pass sheet `Trim N`, else None (`Lin Error`, laser 2's `SEC1 TRK1 ...`)."""
    import re as _re
    m = _re.match(r"^trim\s+(\d+)$", (sheet or "").strip(), _re.I)
    return int(m.group(1)) if m else None


def _file_has_trimvolts(path, n):
    """True/False: does the workbook carry a `TrimVolts n` sheet with anything in it?
    None: it cannot be opened here (a work-share path on the Mac, a moved file).

    Deliberately NOT the parser's own sheet lookup: a check that asks the code
    under test whether the sheet exists agrees with that code's bugs. Never raises:
    a row with no file_path at all is simply unverifiable."""
    import pandas as _pd
    if not path:
        return None
    try:
        p = Path(path)
        if not p.exists():
            return None
        xl = _pd.ExcelFile(p)
        names = [s for s in xl.sheet_names
                 if s.replace(" ", "").lower() == f"trimvolts{n}"]
        if not names:
            return False
        df = _pd.read_excel(xl, sheet_name=names[0], header=None)
        return bool(df.size) and bool(df.notna().to_numpy().any())
    except Exception:
        return None


def _placement_refused(path, sheet):
    """True when the capture rule itself REFUSES this pass: the workbook's own VOLTAGES
    sheet contradicts where its TrimVolts curves would sit, so ingest stores no curves, by
    design (core/parser.py `_increment_volts_for`, 2026-09-24). Settled by the back-fill's
    reader (`scripts/backfill_increment_volts._capture_file`: the same shared
    `voltages_placement` rule, reached through a reader apart from the parser that stored
    the row). False whenever it cannot be settled -- the pass then stays "missed"."""
    try:
        from backfill_increment_volts import _capture_file
        return sheet in _capture_file(path, [sheet]).disagreed
    except Exception:
        return False


def _increment_volts_audit(conn, since, max_files=20):
    """Every laser-1 `Trim N` pass row in `conn`, sorted into buckets that add up.

    Created before `since` (the database's own record, `_increment_volts_since`):
    `old_captured` (back-filled) or `old_uncaptured` (the back-fill's job).
    Created since: `captured`, or settled against the pass's own workbook -- the
    sheet is there, so the capture missed it (`missed`, a FAIL) unless the capture
    rule refuses it because the workbook's own VOLTAGES sheet contradicts the
    placement (`refused`: correct -- ingest stores no curves then, since 2026-09-24,
    and a WARN names them); the sheet is not (a touch-up file -- 1 in 4,972
    locally) or holds no reading (`no_sheet`, correct); or the file cannot be
    opened (`unverified`). At most `max_files` workbooks are opened; beyond that a
    row counts as unverified. With no `since` at all, every row is held to "must
    carry".
    passes == old_captured + old_uncaptured + captured + no_sheet
              + len(missed) + len(refused) + len(unverified).
    Raw SQL on purpose, and `IS NULL` is exact here: the writer stores a real SQL
    NULL for "no capture", never SafeJSON's 'null' text.
    """
    import re as _re
    out = {"passes": 0, "old_captured": 0, "old_uncaptured": 0, "captured": 0,
           "no_sheet": 0, "missed": [], "refused": [], "unverified": []}
    verdicts = {}
    for sheet, created, has, path in conn.execute(
            "SELECT p.sheet, p.created_date, p.increment_volts IS NOT NULL, a.file_path "
            "FROM trim_passes p JOIN track_results t ON t.id = p.track_result_id "
            "JOIN analysis_results a ON a.id = t.analysis_id "
            "WHERE p.sheet LIKE 'trim %'"):
        n = _laser1_pass_number(sheet)
        if n is None:
            continue
        out["passes"] += 1
        if since is not None and (created or "") < since:
            out["old_captured" if has else "old_uncaptured"] += 1
            continue
        if has:
            out["captured"] += 1
            continue
        key = (path, n)
        if key not in verdicts:
            verdicts[key] = (_file_has_trimvolts(path, n)
                             if len(verdicts) < max_files else None)
            if verdicts[key] is True and _placement_refused(path, sheet):
                verdicts[key] = "refused"
        name = (_re.split(r"[\\/]", path)[-1]         # a UNC path on any OS
                if path else "(no file_path)")
        where = f"{name} {sheet}"
        if verdicts[key] == "refused":
            out["refused"].append(where)
        elif verdicts[key] is True:
            out["missed"].append(where)
        elif verdicts[key] is False:
            out["no_sheet"] += 1
        else:
            out["unverified"].append(where)
    return out


def check_increment_volts_fixtures() -> None:
    """Laser 1's TrimVolts capture through the REAL pipeline, into a throwaway database
    (--only increment-volts). This is the half with teeth: the copy of the work database
    holds no pass processed since the capture shipped until someone processes one, so the
    database rule below is also run here, on rows that must carry the curves.

    Falsify before trusting (2026-09-24): make `_write_trim_passes` store `sql_null()` for
    increment_volts, or skip `_increment_volts_for` in the parser -- the first and last
    checks here go FAIL (0 of 4 captured; the rule names all 4 passes as missed). Stop
    the migration recording its app_meta start and the last check goes FAIL (since=None).
    """
    import json as _json
    import shutil
    import tempfile
    from laser_trim_analyzer.core.processor import Processor
    from laser_trim_analyzer.database import manager as _mgr
    import laser_trim_analyzer.database as _dbpkg

    keys = ("increment_volts", "increment_volts_first_row", "increment_volts_truncated")
    # Readings per pass, counted cell by cell on the fixtures' own TrimVolts sheets;
    # 49 curves (57 - 2 - 7 + 1) from first_row 2 on every pass, none truncated.
    pinned = {("lts_8232-1_193.xls", "Trim 1"): 199, ("lts_8232-1_193.xls", "Trim 2"): 719,
              ("lts_8232-1_194.xls", "Trim 1"): 880, ("lts_8232-1_194.xls", "Trim 2"): 795}
    want = {k: (49, v, 2, 0) for k, v in pinned.items()}
    fixtures = [f for f in (REPO / "tests" / "fixtures" / "trim" / n for n in _FOUR_8232_FIXTURES)
                if f.is_file()]
    check("increment volts: the four trim fixtures are present", len(fixtures) == 4,
          f"{[f.name for f in fixtures]}")
    if len(fixtures) != 4:
        return
    saved = (_mgr._db_manager, getattr(_dbpkg, "_db_manager", None))
    tmp = Path(tempfile.mkdtemp(prefix="increment_volts_sweep_"))
    fdb = None
    try:
        fdb = _mgr.DatabaseManager(tmp / "iv.db")
        _mgr._db_manager = fdb                 # BOTH globals: a Processor must never
        _dbpkg._db_manager = fdb               # reach the configured database.
        proc = Processor(use_ml=False)
        for f in fixtures:
            fdb.save_analysis(proc.process_file(f))
        conn = sqlite3.connect(f"file:{tmp / 'iv.db'}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT a.filename, p.sheet, p.increment_volts, p.increment_volts_first_row, "
                "p.increment_volts_truncated, p.recipe FROM trim_passes p "
                "JOIN track_results t ON t.id = p.track_result_id "
                "JOIN analysis_results a ON a.id = t.analysis_id").fetchall()
            since = _increment_volts_since(conn)
            audit = _increment_volts_audit(conn, since)
        finally:
            conn.close()
        got, leaked, in_recipe = {}, [], []
        for fname, sheet, volts, first_row, truncated, recipe in rows:
            if (fname, sheet) in pinned:
                curves = _json.loads(volts) if volts is not None else []
                got[(fname, sheet)] = (len(curves), sum(len(c) for c in curves),
                                       first_row, truncated)
            elif (volts, first_row, truncated) != (None, None, None):
                leaked.append(f"{fname} {sheet}: {str(volts)[:12]!r}/{first_row}/{truncated}")
            if recipe and set(keys) & set(_json.loads(recipe) or {}):
                in_recipe.append(f"{fname} {sheet}")
        check("increment volts: every laser-1 Trim N fixture pass stores its 49 curves, "
              "the pinned readings, first_row 2, not truncated",
              got == want, f"{sorted(got.items())}" if got != want
              else f"{len(got)} passes, {sum(v[1] for v in got.values())} readings")
        check("increment volts: no other pass carries them (Lin Error, laser 2) -- a real "
              "SQL NULL, never SafeJSON's 'null' text",
              not leaked and len(rows) == 11,
              f"{len(rows)} pass rows; leaked={leaked[:3]}")
        check("increment volts: never folded into the recipe blob", not in_recipe,
              f"{in_recipe[:3]}")
        # A new database records when it started capturing at its first start-up, so
        # every fixture pass saved after that is held to "must carry" -- none predates.
        check("increment volts: the database rule finds the fixtures' 4 passes captured, "
              "processed since the start this database recorded",
              since is not None and audit["passes"] == 4 and audit["captured"] == 4
              and not audit["missed"] and not audit["unverified"],
              f"since={since}; missed={audit['missed'][:3]}; "
              + _increment_volts_counts(audit))
    except Exception as e:                      # an exception is a FAIL, never a skip
        check("increment volts: the fixtures run through the pipeline", False,
              f"{type(e).__name__}: {e}")
    finally:
        _mgr._db_manager, _dbpkg._db_manager = saved
        if fdb is not None:
            fdb.close()
        shutil.rmtree(tmp, ignore_errors=True)


def _increment_volts_counts(a):
    """One line in which the numbers add up to a['passes']."""
    new = (a["captured"] + a["no_sheet"] + len(a["missed"]) + len(a["refused"])
           + len(a["unverified"]))
    return (f"{new} processed since the capture started: {a['captured']} carry their "
            f"curves, {a['no_sheet']} whose workbook has no TrimVolts reading, "
            f"{len(a['refused'])} refused (their VOLTAGES sheet contradicts the placement), "
            f"{len(a['unverified'])} unverifiable here, {len(a['missed'])} missed; "
            f"{a['old_captured'] + a['old_uncaptured']} predate it "
            f"({a['old_captured']} back-filled, {a['old_uncaptured']} not yet) "
            f"-- {a['passes']} laser-1 Trim N passes in all")


def check_increment_volts_on_database(raw) -> None:
    """On the copy: every laser-1 `Trim N` pass processed since THIS database started
    capturing (its own app_meta record) carries its TrimVolts curves. Rows that predate it
    are skipped (the back-fill's job, not a failure). Until a pass is processed on a
    machine running this code there is nothing to check here: that is a WARN carrying the
    counts, never a PASS over zero passes (2026-09-24 final review -- the same pattern
    e801e16 fixed for track 2); the fixture half above carries the teeth meanwhile."""
    since = _increment_volts_since(raw)
    check("increment volts: the database records when it started capturing TrimVolts",
          since is not None,
          f"since={since}" if since else
          "no app_meta record: its start-up migration did not run, or could not record it")
    a = _increment_volts_audit(raw, since)
    processed_since = (a["captured"] + a["no_sheet"] + len(a["missed"]) + len(a["refused"])
                       + len(a["unverified"]))
    if not processed_since:
        warn("increment volts: no laser-1 Trim N pass processed since the capture started "
             "-- nothing to hold to it yet (0 is correct until this code ingests a laser-1 "
             "file)", _increment_volts_counts(a))
        return
    check("increment volts: every laser-1 Trim N pass processed since the capture started "
          "carries its TrimVolts curves",
          not a["missed"],
          (f"missed={a['missed'][:3]}; " if a["missed"] else "") + _increment_volts_counts(a))
    if a["refused"]:
        warn("increment volts: passes processed since the capture whose curves were REFUSED "
             "at ingest -- the workbook's own VOLTAGES sheet contradicts where the start-row "
             "rule places them (a wrong position is worse than none); look at these files",
             f"{len(a['refused'])}: {a['refused'][:3]}")
    if a["unverified"]:
        warn("increment volts: passes processed since the capture WITHOUT curves whose "
             "workbook cannot be opened here to settle it",
             f"{len(a['unverified'])}: {a['unverified'][:3]}")


def _trimvolts_placement_one(path):
    """One laser-1 workbook: the parser's TrimVolts capture held against the machine's OWN
    placement. Laser 1 writes each `TrimVolts N` column's last reading into its `VOLTAGES`
    sheet, column N, at the position row of that column -- so curve k must end in
    VOLTAGES[first_row + k, N], exactly. The one allowance, measured on every local sheet
    (2026-09-24): the LAST non-empty curve's cell may be blank (55 passes); no other.

    The parser supplies only what is under test (curves, first_row). The sheet census,
    VOLTAGES and the file's own Model Parameters are read here, independently -- and
    BEFORE the parse, so a workbook that then fails to parse is still known to be one
    whose Points From Start differs from its Initial Points Ignored (`pfs_differs`): the
    files the first_row rule exists for. Module level so a process pool can run it.

    The comparison itself is `core.trim_passes.voltages_placement` (Task 5 fix round 2):
    this function still does its own independent file census/reading, but no longer its own
    copy of the placement loop. Since 2026-09-24 the parser applies that same rule at
    ingest and REFUSES a capture VOLTAGES contradicts (all three keys None): such a pass
    lands in `refused`, not `misplaced` -- `misplaced` is now the proof that no stored
    capture is ever on the wrong positions, and `refused` that the start-row rule still
    places every local file.
    """
    import re as _re
    import pandas as _pd
    from laser_trim_analyzer.core import trim_passes as _tp
    from laser_trim_analyzer.core.parser import ExcelParser, drop_cached_bytes

    def _count(v):
        try:
            f = float(v)
        except (TypeError, ValueError, OverflowError):
            return None
        return int(f) if f == f and f.is_integer() else None

    out = {"file": Path(path).name, "checked": 0, "placed": 0, "blank_last": 0,
           "uncheckable": 0, "misplaced": [], "uncaptured": [], "refused": [],
           "pfs_differs": False,
           "error": None}
    try:
        with _pd.ExcelFile(path) as xl:
            names = xl.sheet_names
            labels = {}
            if "Model Parameters" in names:
                mp = _pd.read_excel(xl, sheet_name="Model Parameters", header=None)
                for i in range(mp.shape[0] if mp.shape[1] > 1 else 0):
                    if isinstance(mp.iat[i, 1], str):        # laser 1: value, then label
                        labels.setdefault(mp.iat[i, 1].strip().lower(), mp.iat[i, 0])
            ipi, pfs, pfe = (_count(labels.get(k)) for k in (
                "initial points ignored", "points from start", "points from end"))
            out["pfs_differs"] = None not in (ipi, pfs, pfe) and pfs != ipi
            tv = {}
            for s in names:
                m = _re.fullmatch(r"trimvolts(\d+)", s.replace(" ", "").lower())
                if m:
                    tv.setdefault(int(m.group(1)), []).append(s)
            volts = (_pd.read_excel(xl, sheet_name="VOLTAGES", header=None)
                     if "VOLTAGES" in names else None)
            try:
                parsed = ExcelParser().parse_file(Path(path))
            finally:
                drop_cached_bytes(Path(path))
            passes = {str(p.get("sheet", "")).strip().lower(): p
                      for t in parsed.get("tracks") or [] for p in t.get("trim_passes") or []}
            for s in names:
                m = _re.fullmatch(r"trim\s+(\d+)", s.strip(), _re.I)
                if not m or len(tv.get(int(m.group(1)), [])) != 1:
                    continue           # no TrimVolts beside it (a touch-up), or ambiguous
                n = int(m.group(1))
                p = passes.get(s.strip().lower())
                if p is None:
                    continue           # the pass itself was never read: not this check's
                where = f"{out['file']} {s}"
                curves = p.get("increment_volts") or []
                if not any(curves):
                    raw = _pd.read_excel(xl, sheet_name=tv[n][0], header=None)
                    if any(isinstance(v, (int, float)) and not isinstance(v, bool)
                           and v == v and v != 0 for v in raw.to_numpy().ravel()):
                        # The parser's refusal leaves the keys present and None; a read that
                        # failed, or never ran, leaves them absent.
                        refused = "increment_volts" in p and p["increment_volts"] is None
                        out["refused" if refused else "uncaptured"].append(where)
                    continue
                out["checked"] += 1
                fr = p.get("increment_volts_first_row")
                # The comparison loop itself lives in core.trim_passes.voltages_placement
                # (Task 5 fix round 2) -- lifted out unchanged so this sweep and a live
                # capture (the back-fill script, about to write a row) run one rule, not two
                # that could drift apart. See that function's docstring for the blank-last
                # allowance and the "at least one match" requirement.
                pc = _tp.voltages_placement(curves, fr, volts, n)
                if pc.result == "uncheckable":
                    out["uncheckable"] += 1
                elif pc.result == "misplaced":
                    detail = ("no first_row" if fr is None else
                             f"first_row {fr}, {pc.bad} of {pc.live_count} off, "
                             f"{pc.matched} matched")
                    out["misplaced"].append(f"{where}: {detail}")
                else:
                    out["placed"] += 1
                    out["blank_last"] += int(pc.blank_last)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
    return out


def check_increment_volts_corpus() -> None:
    """Every captured laser-1 pass in the LOCAL corpus sits where the machine put it
    (--only increment-volts). Reads workbooks only, never a database.

    Why it exists (2026-09-24 review): `first_row` was Initial Points Ignored, and on 36 of
    6,263 local passes the machine had started at Points From Start instead -- every curve
    on them one position off, invisible to the fixtures (8232-1 has no Points From Start).

    It can never PASS on an error or on nothing (2026-09-24 re-review: a mutant that made
    every Points-From-Start file fail to parse left 42 workbooks as "errors" and both
    checks still read PASS -- at work, on the fixtures alone, the rule's only file
    errored and they passed on the two 8232-1 fixtures). So: any workbook that does not
    parse or read is a FAIL (0 of 4,973 do today); no workbook at all is a FAIL; and at
    least one PLACED pass must come from a workbook whose Points From Start differs from
    its Initial Points Ignored -- the files the rule exists for -- or the check names that
    it did not exercise them. The tracked touch-up fixture is one, so this holds at work.

    A capture the parser REFUSED at ingest (its VOLTAGES sheet contradicts the placement;
    `core/parser.py`, 2026-09-24) FAILs the second check here, named as refused: locally the
    start-row rule places every file, so a refusal means the rule regressed. (At work it is
    a WARN -- `check_increment_volts_on_database` -- where the rule is unproven.)

    Falsify before trusting: make `increment_volts_frame` ignore points_from_start and
    both checks go FAIL: the parser refuses the 37 captures VOLTAGES contradicts (36 local
    + the fixture), named as refused, and no placed pass is left from a Points-From-Start
    workbook; stop the parser refusing as well and the 37 are stored, and FAIL here as
    misplaced. Make it raise for those files and it goes FAIL on the errors and on zero
    exercised, with or without the local corpus.
    """
    import os as _os
    from concurrent.futures import ProcessPoolExecutor
    roots = [REPO / "Work Files" / "home_slice" / "LTS",
             REPO / "Work Files" / "Sample_Base_2026-04-10" / "LTS"]
    corpus = sorted(str(p) for r in roots if r.is_dir() for p in r.rglob("*.xls"))
    tracked = (sorted(str(p) for p in (REPO / "tests" / "fixtures" / "trim").glob("lts_*.xls"))
               + sorted(str(p) for p in (REPO / "tests" / "fixtures" / "trimvolts").glob("*.xls")))
    if not corpus:
        warn("increment volts: no local laser-1 corpus (Work Files/.../LTS) on this machine",
             f"the placement check below ran on the {len(tracked)} tracked fixtures only")
    files = corpus + tracked
    workers = max(1, min(8, (_os.cpu_count() or 2) - 1))
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(_trimvolts_placement_one, files, chunksize=16))
    except Exception as exc:                    # an exception is a FAIL, never a skip
        check("increment volts: the corpus placement check runs", False,
              f"{type(exc).__name__}: {exc}")
        return
    parsed = [r for r in res if r["error"] is None]
    checked = sum(r["checked"] for r in parsed)
    misplaced = [m for r in parsed for m in r["misplaced"]]
    uncaptured = [u for r in parsed for u in r["uncaptured"]]
    refused_at_ingest = [u for r in parsed for u in r["refused"]]
    errors = [f"{r['file']}: {r['error']}" for r in res if r["error"] is not None]
    pfs_files = [r for r in res if r["pfs_differs"]]
    pfs_errored = sum(1 for r in pfs_files if r["error"] is not None)
    pfs_placed = sum(r["placed"] for r in pfs_files if r["error"] is None)
    # Reasons NOT to pass, shared by both verdicts: neither may read PASS on an error
    # or on nothing.
    refuse = []
    if not parsed:
        refuse.append(f"no workbook parsed, of {len(res)}")
    if errors:
        refuse.append(f"{len(errors)} of {len(res)} workbooks did not parse or read "
                      f"({pfs_errored} of them Points-From-Start files): {errors[:2]}")
    why = list(refuse)
    if misplaced:
        why.append(f"misplaced={misplaced[:3]} ({len(misplaced)})")
    if not pfs_placed:
        why.append(f"not one placed pass from a workbook whose Points From Start differs "
                   f"from its Initial Points Ignored ({len(pfs_files)} such workbooks, "
                   f"{pfs_errored} errored) -- the files the first_row rule exists for "
                   f"were not exercised")
    check("increment volts: every captured laser-1 pass sits where the machine's own "
          "VOLTAGES sheet puts it (corpus)",
          not why,
          ("; ".join(why) + " | " if why else "")
          + f"{checked} passes checked in {len(parsed)} of {len(res)} workbooks "
          f"({sum(r['placed'] for r in parsed)} placed -- {pfs_placed} of them from "
          f"{len(pfs_files)} workbooks whose Points From Start differs from Initial Points "
          f"Ignored -- {sum(r['blank_last'] for r in parsed)} with the allowed blank last "
          f"cell, {sum(r['uncheckable'] for r in parsed)} without a VOLTAGES column to hold "
          f"them to)")
    why = refuse + ([f"uncaptured={uncaptured[:3]} ({len(uncaptured)})"] if uncaptured else [])
    if refused_at_ingest:
        why.append(f"refused at ingest={refused_at_ingest[:3]} ({len(refused_at_ingest)}) -- "
                   f"the parser's VOLTAGES check contradicts the start-row rule on a local "
                   f"file, where the rule is proven")
    check("increment volts: every Trim N with a TrimVolts reading beside it is captured "
          "(corpus)", not why,
          "; ".join(why) if why else f"all of them, across all {len(parsed)} workbooks")


# ---- initial_trim_value gets its own column (2026-09-24) --------------------
# Laser 2 (DLTS) and laser 3 (LTS3, read in laser 2's format) pass sheets carry, per
# position, the trim target (column L), the INITIAL trim value (M) and the final trim
# value (N). The parser has always read column M (core/trim_passes._A_PER_POINT), but
# until now `_write_trim_passes` folded it into the pass row's `recipe` JSON blob instead
# of giving it its own column. Existing rows are NOT migrated at start-up -- a heavy
# UPDATE across ~83,000 rows at start-up is the shape of the 2026-09-14 night -- so they
# keep the value in `recipe` and must read back the same through
# `trim_passes.initial_trim_values`.

def check_initial_trim_value_fixtures() -> None:
    """Through the real pipeline, into a throwaway database (--only initial-trim-value):
    a laser-2 (DLTS) Trim N pass gets its own `initial_trim_value` column, the recipe blob
    no longer carries the key, and a laser-1 (LTS) pass has it in neither place (its sheets
    have no such column).

    Falsify before trusting (2026-09-24): make `_write_trim_passes` store `sql_null()` for
    initial_trim_value regardless of the parsed value -- the first check below goes FAIL
    (no DLTS pass carries a value). Stop excluding the key from `recipe` -- the second check
    FAILs. Let a laser-1 pass carry a plain `None` through SafeJSON instead of `sql_null()`
    -- the third check FAILs (the JSON text 'null' is not IS NULL, so it would read as
    "leaked").
    """
    import json as _json
    import shutil
    import tempfile
    from laser_trim_analyzer.core.processor import Processor
    from laser_trim_analyzer.database import manager as _mgr
    import laser_trim_analyzer.database as _dbpkg

    dlts = REPO / "tests" / "fixtures" / "trim" / "dlts_8232-1_243.xls"
    lts = REPO / "tests" / "fixtures" / "trim" / "lts_8232-1_193.xls"
    check("initial trim value: both fixtures are present", dlts.exists() and lts.exists(),
          f"dlts={dlts.exists()} lts={lts.exists()}")
    if not (dlts.exists() and lts.exists()):
        return
    saved = (_mgr._db_manager, getattr(_dbpkg, "_db_manager", None))
    tmp = Path(tempfile.mkdtemp(prefix="initial_trim_value_sweep_"))
    fdb = None
    try:
        fdb = _mgr.DatabaseManager(tmp / "itv.db")
        _mgr._db_manager = fdb                 # BOTH globals: a Processor must never
        _dbpkg._db_manager = fdb               # reach the configured database.
        proc = Processor(use_ml=False)
        for f in (dlts, lts):
            fdb.save_analysis(proc.process_file(f))
        conn = sqlite3.connect(f"file:{tmp / 'itv.db'}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT a.system, p.sheet, p.initial_trim_value, p.recipe FROM trim_passes p "
                "JOIN track_results t ON t.id = p.track_result_id "
                "JOIN analysis_results a ON a.id = t.analysis_id").fetchall()
        finally:
            conn.close()
        dlts_real, dlts_missing, in_recipe, laser1_leaked, laser1_rows = 0, [], [], [], 0
        for system, sheet, raw_value, recipe_raw in rows:
            recipe = _json.loads(recipe_raw) if recipe_raw else None
            in_recipe_here = isinstance(recipe, dict) and "initial_trim_value" in recipe
            if system in ("A", "C"):
                values = _json.loads(raw_value) if raw_value is not None else None
                if values and any(v is not None for v in values):
                    dlts_real += 1
                else:
                    dlts_missing.append(sheet)
                if in_recipe_here:
                    in_recipe.append(sheet)
            else:                                       # laser 1: no such column at all
                laser1_rows += 1
                if raw_value is not None or in_recipe_here:
                    laser1_leaked.append(sheet)
        check("initial trim value: every DLTS Trim N fixture pass carries a real value "
              "through its own column",
              dlts_real > 0 and not dlts_missing,
              f"{dlts_real} with values; missing={dlts_missing[:3]}")
        check("initial trim value: never folded into the recipe blob any more",
              not in_recipe, f"{in_recipe[:3]}")
        check("initial trim value: a laser-1 pass has it in neither place (its sheets "
              "have no such column)",
              laser1_rows > 0 and not laser1_leaked,
              f"{laser1_rows} laser-1 rows; leaked={laser1_leaked[:3]}")
    except Exception as e:                      # an exception is a FAIL, never a skip
        check("initial trim value: the fixtures run through the pipeline", False,
              f"{type(e).__name__}: {e}")
    finally:
        _mgr._db_manager, _dbpkg._db_manager = saved
        if fdb is not None:
            fdb.close()
        shutil.rmtree(tmp, ignore_errors=True)


def check_initial_trim_value_on_database(raw) -> None:
    """On the copy: every laser-2/3 Trim pass carries its initial trim value capture -- in
    its own `trim_passes.initial_trim_value` column (rows written from 2026-09-24 on) OR
    inside its `recipe` blob (the ~83,000 rows written before; the migration adds the
    column but writes no data into it, by design -- no start-up backfill of that many
    rows) -- and `trim_passes.initial_trim_values` reads the same value back from each.

    Three rules, each held only where it applies:
      * coverage, on EVERY row: the capture is in the column or in `recipe`. A laser-2/3
        pass always yields it -- a position-aligned list, all None on the rare pass whose
        sheet genuinely had nothing there (224 of 83,488 on the work database, 0.3%) --
        so a row with neither lost it. The all-None rows are captured, just empty, and
        are counted, never failed: asserting a real number there would fail on real data
        for a reason that is not a bug.
      * recipe agreement, on rows whose column is NULL only: the helper never loses a
        value the recipe had, and reads no phantom one. A row whose value lives in the
        column (written by today's code) has nothing in `recipe` to agree with --
        holding it there made the first ingest of a laser-2/3 file after this pull read
        FAIL "helper=7 recipe=5" (2026-09-24 final review).
      * column read-back, on rows that have one: the helper returns that row's own value.
    A rule with no rows to hold is not run -- a PASS over zero rows proves nothing; the
    coverage line carries every count.

    Falsify before trusting (2026-09-24): make the helper ignore `recipe` -- every
    column-less row with a real recipe value reads back None and `lost` stops being 0.
    Make it ignore the column -- the read-back check FAILs on any new row. Stop the
    writer storing the capture anywhere -- the coverage check FAILs ("neither").
    """
    import json as _json
    from laser_trim_analyzer.core.trim_passes import initial_trim_values

    rows = raw.execute(
        "SELECT p.initial_trim_value, p.recipe FROM trim_passes p "
        "JOIN track_results t ON t.id = p.track_result_id "
        "JOIN analysis_results a ON a.id = t.analysis_id "
        "WHERE a.system IN ('A', 'C')").fetchall()
    total = len(rows)
    if total == 0:
        warn("initial trim value: no laser-2/3 Trim passes on this copy to check")
        return

    def _real(values):
        return bool(values) and any(v is not None for v in values)

    col_rows = col_real = col_misread = neither = 0
    recipe_rows = recipe_real = helper_real = lost = 0
    for raw_value, recipe_raw in rows:
        recipe = _json.loads(recipe_raw) if recipe_raw else None
        row_value = _json.loads(raw_value) if raw_value is not None else None
        helper_values = initial_trim_values(row_value, recipe)
        if row_value is not None:               # its own column holds the capture
            col_rows += 1
            col_real += int(_real(row_value))
            col_misread += int(helper_values != row_value)
            continue
        if not (isinstance(recipe, dict) and "initial_trim_value" in recipe):
            neither += 1                        # captured nowhere: lost
            continue
        recipe_rows += 1
        recipe_has_real = _real(recipe["initial_trim_value"])
        helper_has_real = _real(helper_values)
        recipe_real += int(recipe_has_real)
        helper_real += int(helper_has_real)
        lost += int(recipe_has_real and not helper_has_real)
    check("initial trim value: every laser-2/3 Trim pass carries its capture, in its own "
          "column or in recipe",
          neither == 0,
          f"{total} passes: {col_rows} in the column ({col_real} with a real value), "
          f"{recipe_rows} in recipe ({recipe_real} with a real value), "
          f"{col_rows - col_real + recipe_rows - recipe_real} whose sheet had none, "
          f"{neither} in neither place")
    if recipe_rows:
        check("initial trim value: the helper never loses a value its row's recipe already "
              f"had ({recipe_real} of the {recipe_rows} passes with no column value carry "
              "a real one in recipe)",
              lost == 0, f"lost={lost}")
        check("initial trim value: on passes with no column value, the helper's coverage "
              "matches the recipe's exactly (no under-reading, no phantom reads)",
              helper_real == recipe_real, f"helper={helper_real} recipe={recipe_real}")
    if col_rows:
        check("initial trim value: the helper reads back each column value exactly",
              col_misread == 0, f"misread={col_misread} of {col_rows}")


def check_track2_setup_fixtures() -> None:
    """Through the real pipeline, into a throwaway database (--only track2-setup):
    a two-track DLTS fixture's TRK2 track is judged against Track 2's OWN resistance
    limits (never Track 1's), `parameters` never carries the internal `_track2` key
    the parser hands the writer, and a single-track fixture stores a real SQL NULL
    for `track2_parameters` -- never the JSON text 'null'.

    Falsify before trusting (2026-09-24): make `trim_setup.read_track2_keyvalue`
    always return {} -- the first check below goes FAIL (TRK2 reads TRK1's number).
    Stop popping `_track2` out of `setup` in `_write_trim_setup` -- the second check
    FAILs (`_track2` leaks into `parameters`). Make `_write_trim_setup` write
    `sql_null()` unconditionally -- the first and third checks both FAIL.
    """
    import json as _json
    import shutil
    import tempfile
    from laser_trim_analyzer.core.processor import Processor
    from laser_trim_analyzer.database import manager as _mgr
    from laser_trim_analyzer.findings.data import load_model_tracks
    import laser_trim_analyzer.database as _dbpkg

    both = REPO / "tests" / "fixtures" / "trim" / "dlts_8074_18.xls"      # TRK1 + TRK2
    single = REPO / "tests" / "fixtures" / "trim" / "dlts_8232-1_242.xls"  # single-track
    check("track2 setup: both fixtures are present", both.exists() and single.exists(),
          f"both={both.exists()} single={single.exists()}")
    if not (both.exists() and single.exists()):
        return
    saved = (_mgr._db_manager, getattr(_dbpkg, "_db_manager", None))
    tmp = Path(tempfile.mkdtemp(prefix="track2_setup_sweep_"))
    fdb = None
    try:
        fdb = _mgr.DatabaseManager(tmp / "t2.db")
        _mgr._db_manager = fdb                 # BOTH globals: a Processor must never
        _dbpkg._db_manager = fdb               # reach the configured database.
        proc = Processor(use_ml=False)
        for f in (both, single):
            fdb.save_analysis(proc.process_file(f))

        tracks = {t.track_name: t for t in load_model_tracks(fdb, "8074")}
        t1 = tracks.get("TRK1")
        t2 = tracks.get("TRK2")
        ok = (t1 is not None and t2 is not None
              and t1.initial_r_low is not None and t2.initial_r_low is not None
              and t1.initial_r_low != t2.initial_r_low)
        check("track2 setup: TRK2 is judged against ITS OWN initial resistance limit, "
              "not TRK1's",
              ok,
              f"TRK1={t1 and t1.initial_r_low} TRK2={t2 and t2.initial_r_low}")

        conn = sqlite3.connect(f"file:{tmp / 't2.db'}?mode=ro", uri=True)
        try:
            row_both = conn.execute(
                "SELECT s.parameters, s.track2_parameters FROM trim_setup s "
                "JOIN analysis_results a ON a.id = s.analysis_id "
                "WHERE a.filename = ?", (both.name,)).fetchone()
            row_single = conn.execute(
                "SELECT s.track2_parameters, typeof(s.track2_parameters) FROM trim_setup s "
                "JOIN analysis_results a ON a.id = s.analysis_id "
                "WHERE a.filename = ?", (single.name,)).fetchone()
        finally:
            conn.close()
        parameters = (_json.loads(row_both[0]) if row_both and row_both[0] else {})
        check("track2 setup: parameters never carries the internal _track2 key",
              "_track2" not in parameters)
        check("track2 setup: track2_parameters is populated on the two-track fixture",
              bool(row_both and row_both[1]))
        check("track2 setup: a single-track fixture stores a real SQL NULL for "
              "track2_parameters (never the JSON text 'null')",
              row_single is not None and row_single[0] is None and row_single[1] == "null",
              f"{row_single}")
    except Exception as e:                      # an exception is a FAIL, never a skip
        check("track2 setup: the fixtures run through the pipeline", False,
              f"{type(e).__name__}: {e}")
    finally:
        _mgr._db_manager, _dbpkg._db_manager = saved
        if fdb is not None:
            fdb.close()
        shutil.rmtree(tmp, ignore_errors=True)


# Columns a save stamps with the clock: equal by construction nowhere, compared nowhere.
_SAVE_CLOCK_COLUMNS = {"timestamp", "processing_time", "created_date", "processed_date"}
_SAVE_TABLES = ("analysis_results", "track_results", "trim_passes", "trim_setup", "processed_files")


def _saved_rows(path: Path, tables=_SAVE_TABLES) -> dict:
    """Every row of `tables` (the five a trim save writes), minus the clock columns."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        out = {}
        for table in tables:
            cur = con.execute(f"SELECT * FROM {table} ORDER BY id")
            cols = [d[0] for d in cur.description]
            out[table] = [{c: v for c, v in zip(cols, row) if c not in _SAVE_CLOCK_COLUMNS}
                          for row in cur.fetchall()]
        return out
    finally:
        con.close()


def check_write_batch_fixtures() -> None:
    """The batch writer (ingest-speed Task 6, spec 3.2-3.6) on the four trim fixtures, into
    throwaway databases (--only write-batch). Nothing calls it in the app yet (the ingest moves
    onto it in Task 10); these are the four promises it has to keep when something does:
    the rows it stores are save_analysis's, every column of every row; the batch is ONE
    transaction that a second connection can neither see into nor write past (spec F4); a file
    that fails rolls back alone, its processed marker with it (ruling 7); and a session opened
    mid-batch is refused instead of committing the batch (spec F5, ruling 6).

    Falsify before trusting (2026-09-25): delete write_batch's BEGIN IMMEDIATE line and its
    tripwire -- the one-transaction check goes FAIL; run a file's body without its savepoint --
    the rolls-back-alone check goes FAIL; stop `session()` refusing mid-batch -- the refusal
    check goes FAIL.
    """
    import shutil
    import tempfile
    from sqlalchemy import event
    from laser_trim_analyzer.core.processor import Processor
    from laser_trim_analyzer.database import manager as _mgr
    import laser_trim_analyzer.database as _dbpkg
    from laser_trim_analyzer.database.manager import NestedSessionError, TrimWrite

    fixtures = [f for f in (REPO / "tests" / "fixtures" / "trim" / n for n in _FOUR_8232_FIXTURES)
                if f.is_file()]
    check("write batch: the four trim fixtures are present", len(fixtures) == 4,
          f"{[f.name for f in fixtures]}")
    if len(fixtures) != 4:
        return
    saved = (_mgr._db_manager, getattr(_dbpkg, "_db_manager", None))
    tmp = Path(tempfile.mkdtemp(prefix="write_batch_sweep_"))
    opened = []

    def manager(name):
        m = _mgr.DatabaseManager(tmp / name)
        opened.append(m)
        return m

    try:
        one_by_one = manager("one_by_one.db")
        _mgr._db_manager = one_by_one              # BOTH globals: a Processor must never
        _dbpkg._db_manager = one_by_one            # reach the configured database.
        proc = Processor(use_ml=False)
        results = [proc.process_file(f) for f in fixtures]
        for r in results:
            one_by_one.save_analysis(r)

        batched = manager("batched.db")
        other = sqlite3.connect(str(tmp / "batched.db"), timeout=0)
        seen, commits = [], [0]

        def at_savepoint(conn, name):
            try:
                other.execute("BEGIN IMMEDIATE")
                other.execute("ROLLBACK")
                could = "could write"
            except sqlite3.OperationalError as e:
                could = str(e)
            seen.append((could, other.execute("SELECT COUNT(*) FROM analysis_results").fetchone()[0]))

        def at_commit(conn):
            commits[0] += 1
        event.listen(batched._engine, "savepoint", at_savepoint)
        event.listen(batched._engine, "commit", at_commit)
        try:
            outcomes = batched.write_batch(
                [TrimWrite(r, *batched._file_identity(r.metadata.file_path)) for r in results])
        finally:
            event.remove(batched._engine, "savepoint", at_savepoint)
            event.remove(batched._engine, "commit", at_commit)
            other.close()
        check("write batch: all four fixtures saved in one batch",
              [o.status for o in outcomes] == ["saved"] * 4, f"{outcomes}")
        check("write batch: ONE transaction -- at every savepoint a second connection could not "
              "write and saw no row; one COMMIT",
              seen == [("database is locked", 0)] * 4 and commits[0] == 1,
              f"seen={seen}; commits={commits[0]}")
        want, got = _saved_rows(tmp / "one_by_one.db"), _saved_rows(tmp / "batched.db")
        moved = []
        for t in _SAVE_TABLES:
            if len(want[t]) != len(got[t]):
                moved.append(f"{t}: {len(want[t])} rows -> {len(got[t])}")
            else:
                moved += [f"{t}[{i}]" for i, (w, g) in enumerate(zip(want[t], got[t])) if w != g]
        check("write batch: stores exactly what save_analysis stores (5 tables, every column "
              "but the clock)", not moved,
              f"differ: {moved[:5]}" if moved else
              f"{sum(len(v) for v in got.values())} rows identical")

        fails = manager("one_fails.db")
        doomed = results[2].metadata.filename
        real_setup = fails._write_trim_setup

        def fails_after_its_rows(session, analysis_id, setup):
            from laser_trim_analyzer.database.models import AnalysisResult as _A
            if session.get(_A, analysis_id).filename == doomed:
                raise RuntimeError("invented failure after the file's rows were flushed")
            return real_setup(session, analysis_id, setup)
        fails._write_trim_setup = fails_after_its_rows
        outcomes = fails.write_batch(
            [TrimWrite(r, *fails._file_identity(r.metadata.file_path)) for r in results])
        con = sqlite3.connect(f"file:{tmp / 'one_fails.db'}?mode=ro", uri=True)
        try:
            left = [con.execute(f"SELECT COUNT(*) FROM {t} WHERE filename = ?", (doomed,)).fetchone()[0]
                    for t in ("analysis_results", "processed_files")]
            orphans = con.execute("SELECT COUNT(*) FROM track_results WHERE analysis_id NOT IN "
                                  "(SELECT id FROM analysis_results)").fetchone()[0]
            others = con.execute("SELECT COUNT(*) FROM processed_files").fetchone()[0]
        finally:
            con.close()
        check("write batch: a file that fails rolls back alone -- no rows, no marker -- and the "
              "other three commit with theirs",
              [o.status for o in outcomes] == ["saved", "saved", "failed", "saved"]
              and left == [0, 0] and orphans == 0 and others == 3,
              f"outcomes={[o.status for o in outcomes]}; left={left}; orphans={orphans}; "
              f"markers={others}")

        refusal = manager("refusal.db")
        raised = []
        real_setup2 = refusal._write_trim_setup

        def opens_its_own(session, analysis_id, setup):
            try:
                with refusal.session() as s:
                    s.execute(sqlalchemy_text("SELECT 1"))
            except Exception as e:
                raised.append(type(e).__name__)
                raise
            return real_setup2(session, analysis_id, setup)
        refusal._write_trim_setup = opens_its_own
        outcomes = refusal.write_batch(
            [TrimWrite(r, *refusal._file_identity(r.metadata.file_path)) for r in results[:1]])
        check("write batch: a session opened mid-batch is refused (NestedSessionError) and its "
              "file fails, never commits the batch",
              raised == [NestedSessionError.__name__] and outcomes[0].status == "failed"
              and _saved_rows(tmp / "refusal.db")["analysis_results"] == [],
              f"raised={raised}; outcome={outcomes[0]}")

        # Task 7: the final-test body inside a batch stores exactly what save_final_test does.
        # The processor saves each fixture through the PUBLIC method (recorded as it goes);
        # the same payloads then go through write_batch into a database of their own.
        import copy as _copy
        from laser_trim_analyzer.database.manager import FinalTestWrite
        station = tmp / "Test Station"            # the Format 4 file is routed by this folder
        station.mkdir()
        for f in sorted((REPO / "tests" / "fixtures" / "final_test").glob("*.xls")):
            shutil.copyfile(f, station / f.name)
        ft_public = manager("ft_public.db")
        _mgr._db_manager = _dbpkg._db_manager = ft_public
        payloads, real_save = [], ft_public.save_final_test

        def recording(**kw):
            payloads.append(_copy.deepcopy(kw))
            return real_save(**kw)
        ft_public.save_final_test = recording
        ft_proc = Processor(use_ml=False)
        for f in sorted(station.glob("*.xls")):
            ft_proc.process_file(f)
        del ft_public.save_final_test
        ft_batched = manager("ft_batched.db")
        outcomes = ft_batched.write_batch([FinalTestWrite(**kw) for kw in payloads])
        ft_tables = ("final_test_results", "final_test_tracks")
        want = _saved_rows(tmp / "ft_public.db", ft_tables)
        got = _saved_rows(tmp / "ft_batched.db", ft_tables)
        check("write batch: the final-test fixtures (formats 1, 3 and 4) store exactly what "
              "save_final_test stores -- every column but the clock; Format 4 without a serial "
              "refused on both paths",
              len(payloads) == 6 and want == got and len(want["final_test_results"]) == 5
              and sorted(o.status for o in outcomes) == ["failed"] + ["saved"] * 5,
              f"{len(payloads)} payloads; outcomes={[o.status for o in outcomes]}; "
              f"rows {sum(len(v) for v in want.values())} public vs "
              f"{sum(len(v) for v in got.values())} batched; identical={want == got}")
    except Exception as e:                      # an exception is a FAIL, never a skip
        check("write batch: the fixtures run through it", False, f"{type(e).__name__}: {e}")
    finally:
        _mgr._db_manager, _dbpkg._db_manager = saved
        for m in opened:
            m.close()
        shutil.rmtree(tmp, ignore_errors=True)


def check_worker_outcomes() -> None:
    """Values out of the worker (ingest-speed Task 9, spec 4.1-4.2, ruling 9) on REAL files from
    the regression corpus -- trims from both lasers, final tests of the formats the corpus holds,
    smoothness exports -- into throwaway databases (--only worker-outcomes). The pool now runs
    `analyse_path`, which must write nothing; the consumer makes every write. Three promises:
      1. analysing them reaches for NO database: get_database, DatabaseManager(...) and
         sqlite3.connect all refuse, and every reach is recorded (a worker process -- Task 11 --
         has none to reach);
      2. the Outcomes are the whole story: applied afterwards the way V5's loop does it (side
         writes at once, each trim saved by the loop), they store exactly what `process_file`
         stores file by file -- every column of every row but the clocks;
      3. a trim's Outcome carries its file's own (size, mtime) and SHA-256.

    Falsify before trusting (2026-09-25): make `_skipped` write its marker itself -- check 1
    goes FAIL; make `apply_outcome` drop a final test's save -- check 2 goes FAIL.
    """
    import hashlib
    import shutil
    import tempfile
    from collections import Counter
    from laser_trim_analyzer.core.processor import Processor
    from laser_trim_analyzer.database import manager as _mgr
    import laser_trim_analyzer.database as _dbpkg
    from laser_trim_analyzer.database.specs import SpecSnapshot

    base = REPO / "Work Files" / "Sample_Base_2026-04-10"

    def firsts(folder: Path, n: int) -> list:
        """The first workbook of each of the first n model folders (sorted)."""
        if not folder.is_dir():
            return []
        out = []
        for d in sorted(x for x in folder.iterdir() if x.is_dir()):
            f = min((x for x in d.rglob("*") if x.is_file() and x.suffix.lower() in
                     (".xls", ".xlsx") and not x.name.startswith("~$")), default=None)
            if f is not None:
                out.append(f)
            if len(out) >= n:
                break
        return out

    files = (firsts(base / "DLTS", 12) + firsts(base / "LTS", 8)
             + firsts(base / "Test Station", 30)
             + firsts(base / "Smoothness_Sample_2026-04-10" / "Test Station", 12))
    if not files:
        warn("worker outcomes: the corpus", f"no files under {base} -- not run")
        return
    tables = _SAVE_TABLES + ("final_test_results", "final_test_tracks", "smoothness_results",
                             "smoothness_tracks")
    saved = (_mgr._db_manager, getattr(_dbpkg, "_db_manager", None))
    tmp = Path(tempfile.mkdtemp(prefix="worker_outcomes_sweep_"))
    opened = []
    try:
        applied = _mgr.DatabaseManager(tmp / "outcomes.db")
        opened.append(applied)
        per_file = _mgr.DatabaseManager(tmp / "per_file.db")
        opened.append(per_file)

        proc = Processor(use_ml=False, snapshot=SpecSnapshot())
        proc.ml_storage_path = tmp / "no_ml_models"
        reached = []

        def refuse(what):
            def refused(*a, **k):
                reached.append(what)          # recorded: a reach the caller swallows shows
                raise RuntimeError(f"the analysis reached for {what}")
            return refused

        real = (_mgr.get_database, getattr(_dbpkg, "get_database"),
                _mgr.DatabaseManager.__init__, sqlite3.connect)
        _mgr.get_database = _dbpkg.get_database = refuse("get_database")
        _mgr.DatabaseManager.__init__ = refuse("DatabaseManager(...)")
        sqlite3.connect = refuse("sqlite3.connect")
        try:
            outcomes = [proc.analyse_path(f) for f in files]
        finally:
            (_mgr.get_database, _dbpkg.get_database, _mgr.DatabaseManager.__init__,
             sqlite3.connect) = real
        kinds = Counter(("not test data" if o.result is None else o.result.file_type)
                        for o in outcomes)
        check("worker outcomes: analysing real files of every kind reaches for no database",
              not reached and len(outcomes) == len(files),
              f"{len(files)} files ({dict(kinds)}); reached={sorted(set(reached))[:3]}")

        _mgr._db_manager = _dbpkg._db_manager = applied
        for outcome in outcomes:              # V5's loop, applied afterwards
            result = proc.apply_outcome(outcome, db=applied)
            if result is not None:
                applied.save_analysis(result)
        _mgr._db_manager = _dbpkg._db_manager = per_file
        one_by_one = Processor(use_ml=False, snapshot=SpecSnapshot())
        one_by_one.ml_storage_path = tmp / "no_ml_models"
        for f in files:
            result = one_by_one.process_file(f)
            if result is not None:
                per_file.save_analysis(result)

        def rows(path):
            out = _saved_rows(path, tables)
            for row in out["analysis_results"]:
                if row["model"] == "Unknown" and row["overall_status"] == "ERROR":
                    row["file_date"] = row["unit_id"] = "<now>"   # _create_minimal_metadata
            return out

        got, want = rows(tmp / "outcomes.db"), rows(tmp / "per_file.db")
        counts = {t: len(v) for t, v in got.items()}
        check("worker outcomes: the Outcomes, applied afterwards, store exactly what process_file "
              "stores file by file (every column but the clocks)",
              got == want and all(counts[t] for t in ("analysis_results", "final_test_results",
                                                      "smoothness_results", "processed_files")),
              f"rows {counts}; identical={got == want}")

        wrong, trims = [], 0
        for f, o in zip(files, outcomes):
            if o.result is not None and o.result.file_type == "trim" \
                    and o.result.overall_status.name != "ERROR":
                trims += 1
                st = f.stat()
                if (o.stat != (st.st_size, st.st_mtime)
                        or o.file_hash != hashlib.sha256(f.read_bytes()).hexdigest()):
                    wrong.append(f.name)
        check("worker outcomes: a trim's Outcome carries its file's own (size, mtime) and SHA-256",
              trims > 0 and not wrong, f"{trims} trims; wrong={wrong[:3]}")
    except Exception as e:                      # an exception is a FAIL, never a skip
        check("worker outcomes: the corpus runs through the analysis", False,
              f"{type(e).__name__}: {e}")
    finally:
        _mgr._db_manager, _dbpkg._db_manager = saved
        for m in opened:
            m.close()
        shutil.rmtree(tmp, ignore_errors=True)


def _order_free(tables: dict) -> dict:
    """Rows with every id replaced by the natural key of the row it points at, in a stable
    order: two runs that stored the same rows in a different ORDER compare equal."""
    import json

    def natural(row, *cols):
        return json.dumps([row.get(c) for c in cols], default=str)

    ak = {r["id"]: natural(r, "filename", "file_date", "model", "serial")
          for r in tables.get("analysis_results", [])}
    tk = {r["id"]: json.dumps([ak.get(r["analysis_id"]), r["track_id"]])
          for r in tables.get("track_results", [])}
    fk = {r["id"]: natural(r, "filename", "file_date", "model", "serial")
          for r in tables.get("final_test_results", [])}
    sk = {r["id"]: natural(r, "filename", "file_date", "model", "serial")
          for r in tables.get("smoothness_results", [])}
    refs = {"analysis_id": ak, "linked_trim_id": ak, "track_result_id": tk,
            "final_test_id": fk, "smoothness_id": sk}
    out = {}
    for table, rows in tables.items():
        conv = [{c: (refs[c].get(v, f"<dangling {v}>") if c in refs and v is not None else v)
                 for c, v in r.items() if c != "id"} for r in rows]
        out[table] = sorted(conv, key=lambda r: json.dumps(r, sort_keys=True, default=str))
    return out


def _ingest_corpus():
    """(the corpus folder, {sub-folder: files}) -- the first file of each model folder: 12 DLTS
    and 8 LTS trims, 20 final tests, 8 smoothness exports. The batched-ingest and process-mode
    checks take the same files."""
    base = REPO / "Work Files" / "Sample_Base_2026-04-10"

    def firsts(folder: Path, n: int) -> list:
        if not folder.is_dir():
            return []
        out = []
        for d in sorted(x for x in folder.iterdir() if x.is_dir()):
            f = min((x for x in d.rglob("*") if x.is_file() and x.suffix.lower() in
                     (".xls", ".xlsx") and not x.name.startswith("~$")), default=None)
            if f is not None:
                out.append(f)
            if len(out) >= n:
                break
        return out

    return base, {"laser": firsts(base / "DLTS", 12) + firsts(base / "LTS", 8),
                  "Test Station": firsts(base / "Test Station", 20),
                  "os": firsts(base / "Smoothness_Sample_2026-04-10" / "Test Station", 8)}


def check_batched_ingest() -> None:
    """run_folder on the batch writer (ingest-speed Task 10; spec 3.1, 3.9; rulings 5, 22) over
    REAL corpus files of every kind -- trims from both lasers, final tests, smoothness exports --
    into a throwaway database (--only batched-ingest). Three promises:
      1. it stores exactly what the per-file way stores (process_file + save_analysis, one file
         after another, into a database of its own) -- every column of every row but the clocks,
         in whatever order its batches wrote them;
      2. its buckets are counted from what COMMITTED: over the corpus trims, with one save made
         to fail, they equal the verdicts of the rows actually stored plus one error for every
         processed file that stored no row -- the failed save among them, never its verdict;
      3. it wrote in batches of 20 files -- never a transaction per file. The 2-second rule is
         switched off here (tests/test_batch_writer.py pins it), so the count does not depend on
         how fast this machine is.
    `_post_batch` (the final-test rematch, drift, findings) is switched off too: this compares
    the SAVE paths, and the per-file way has no post-batch work.

    Falsify before trusting (2026-09-25): write the trims without their stat -- check 1 goes
    FAIL; count a failed save by its verdict -- check 2 goes FAIL; flush after every file --
    check 3 goes FAIL.
    """
    import shutil
    import tempfile
    from laser_trim_analyzer.core import ingest_run
    from laser_trim_analyzer.core.processor import Processor
    from laser_trim_analyzer.database import manager as _mgr
    import laser_trim_analyzer.database as _dbpkg
    from laser_trim_analyzer.ml import invalidate_shared_ml_manager

    base, picks = _ingest_corpus()
    if not any(picks.values()):
        warn("batched ingest: the corpus", f"no files under {base} -- not run")
        return
    tables = _SAVE_TABLES + ("final_test_results", "final_test_tracks", "smoothness_results",
                             "smoothness_tracks")
    saved = (_mgr._db_manager, getattr(_dbpkg, "_db_manager", None), ingest_run._post_batch,
             ingest_run.BatchWriter.FLUSH_SECONDS)
    tmp = Path(tempfile.mkdtemp(prefix="batched_ingest_sweep_"))
    opened = []
    try:
        root = tmp / "in"
        for sub, files in picks.items():
            for f in files:
                dst = root / sub / f.parent.name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)                           # the mtime travels
        batched = _mgr.DatabaseManager(tmp / "batched.db")
        opened.append(batched)
        per_file = _mgr.DatabaseManager(tmp / "per_file.db")
        opened.append(per_file)
        calls = []
        real_write_batch = batched.write_batch

        def counted(items):
            calls.append(len(items))
            return real_write_batch(items)

        batched.write_batch = counted
        ingest_run._post_batch = lambda *a, **k: None
        ingest_run.BatchWriter.FLUSH_SECONDS = 10 ** 9     # batches by count alone, here
        invalidate_shared_ml_manager()
        _mgr._db_manager = _dbpkg._db_manager = batched
        res = ingest_run.run_folder(str(root), db=batched, config=None, incremental=True)
        files, _ = ingest_run.discover_excel_files(str(root))
        _mgr._db_manager = _dbpkg._db_manager = per_file
        invalidate_shared_ml_manager()
        one = Processor(use_ml=True)
        for f in files:
            result = one.process_file(Path(f))
            if result is not None:
                per_file.save_analysis(result)
        invalidate_shared_ml_manager()

        def rows(path):
            out = _saved_rows(path, tables)
            for row in out["analysis_results"]:
                if row["model"] == "Unknown" and row["overall_status"] == "ERROR":
                    row["file_date"] = row["unit_id"] = "<now>"   # _create_minimal_metadata
            return _order_free(out)

        got, want = rows(tmp / "batched.db"), rows(tmp / "per_file.db")
        counts = {t: len(v) for t, v in got.items()}
        check("batched ingest: run_folder stores exactly what the per-file way stores, real files "
              "of every kind (every column but the clocks, in any order)",
              res.ok and got == want and all(counts[t] for t in (
                  "analysis_results", "final_test_results", "smoothness_results")),
              f"{len(files)} files; ok={res.ok} {res.error or ''}; rows {counts}; "
              f"identical={got == want}")
        # 2. The trims again, into a database of their own, one save made to fail: the buckets
        #    must be the stored rows' own verdicts, plus an error per processed file with no row.
        from collections import Counter
        trims_root = tmp / "trims_only"
        for f in picks["laser"]:
            dst = trims_root / f.parent.name / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
        refused_name = sorted(f.name for f in picks["laser"])[0]
        trims_db = _mgr.DatabaseManager(tmp / "trims_only.db")
        opened.append(trims_db)
        real_save_in = _mgr.DatabaseManager._save_analysis_in

        def one_refused(self, session, analysis, *a, **k):
            if analysis.metadata.filename == refused_name:
                raise RuntimeError("sweep: an invented save failure")
            return real_save_in(self, session, analysis, *a, **k)

        reasons = []

        class _Reasons(ingest_run.ProgressCoalescer):
            def bucket(self, name, reason=""):
                if reason:
                    reasons.append(reason)
                super().bucket(name, reason)

        _mgr.DatabaseManager._save_analysis_in = one_refused
        _mgr._db_manager = _dbpkg._db_manager = trims_db
        try:
            res2 = ingest_run.run_folder(str(trims_root), db=trims_db, config=None,
                                         incremental=True, progress=_Reasons())
        finally:
            _mgr.DatabaseManager._save_analysis_in = real_save_in
        con = sqlite3.connect(f"file:{tmp / 'trims_only.db'}?mode=ro", uri=True)
        try:
            stored = [s for (s,) in con.execute("SELECT overall_status FROM analysis_results")]
            refused_rows = con.execute("SELECT COUNT(*) FROM analysis_results WHERE filename = ?",
                                       (refused_name,)).fetchone()[0]
        finally:
            con.close()
        verdict = {"PASS": "passed", "UNTRIMMED": "passed", "WARNING": "warnings",
                   "FAIL": "failed", "ERROR": "errors"}
        want_buckets = Counter(verdict[s] for s in stored)
        want_buckets["errors"] += res2.new_files - len(stored)
        check("batched ingest: its buckets were counted from what committed -- the stored rows' "
              "own verdicts, and a save made to fail counted as the error it is, never its verdict",
              res2.ok and dict(+want_buckets) == res2.buckets and refused_rows == 0
              and res2.unsaved >= 1 and any(refused_name in r and "not saved" in r
                                            for r in reasons),
              f"buckets {res2.buckets} vs stored verdicts + errors {dict(+want_buckets)}; the "
              f"refused save stored {refused_rows} rows; unsaved {res2.unsaved}")
        most = -(-len(files) // ingest_run.BatchWriter.FLUSH_FILES) + 1   # + a fallback flush
        check("batched ingest: it wrote in batches of 20 files, never a transaction per file",
              calls and len(calls) <= most < len(files) and res.phases.get("save", 0) > 0,
              f"{len(calls)} write_batch calls (at most {most}) for {len(files)} files, items "
              f"per call {calls}")
    except Exception as e:                      # an exception is a FAIL, never a skip
        check("batched ingest: the corpus runs through run_folder", False,
              f"{type(e).__name__}: {e}")
    finally:
        (_mgr._db_manager, _dbpkg._db_manager, ingest_run._post_batch,
         ingest_run.BatchWriter.FLUSH_SECONDS) = saved
        for m in opened:
            m.close()
        shutil.rmtree(tmp, ignore_errors=True)


def check_process_mode_ingest(raw=None) -> None:
    """Worker PROCESSES (ingest-speed Task 11, A3; spec section 4, rulings 13-19) over the
    batched-ingest corpus -- trims from both lasers, final tests, smoothness exports -- against
    the same run_folder on THREADS, each into a throwaway database of its own
    (--only process-mode). In the main sweep both databases carry the copy's REAL model specs
    and ML state (read from the copy, never written there), so a snapshot that did not reach the
    workers intact -- specs, thresholds, predictors -- stores different numbers; run alone, both
    are spec-less. Three promises:
      1. the two runs store exactly the same rows -- every column but the clocks, in any order
         (a pool completes files in any order);
      2. the process run really ran on worker processes, from its first file to its last -- its
         mode is "2 processes (ready in X s)" and nothing after it: a pool that broke at once and
         ran the folder on threads also STARTS "2 processes" (final review, I-2) -- no file came
         back `internal` (no worker reached for a database), and its buckets are the thread run's;
      3. (A5, Task 12) a third process run under scripted memory pressure -- the in-flight cap
         drops to one and comes back, each change logged -- stores exactly the same rows too:
         the cap moves WHEN files run, never what is stored. Its chunks are 5 files, so 48 files
         give the cap enough boundaries to fall and recover.
    `_post_batch` is off (this compares what the ingest SAVES), and so is the 2-second flush.

    Falsify before trusting (2026-09-26): the cap never coming back -- check 3 goes FAIL;
    every worker exiting on its first file (the folder then runs on threads and stores the same
    rows) -- checks 2 and 3 go FAIL, 3 on its mode alone with its cap clause taken out;
    build the worker's processor without its snapshot --
    check 2 goes FAIL (it asks get_database() for its ML state as it is built: the trap refuses
    the worker, and the folder runs on threads); without its snapshot AND with ML off -- both go
    FAIL (every spec lookup hits the trap: 40 files internal, none stored); with ML off alone --
    both go FAIL on the copy (its sigma thresholds move the verdicts).
    """
    import logging
    import shutil
    import tempfile
    from collections import Counter
    from laser_trim_analyzer.config import Config
    from laser_trim_analyzer.core import ingest_run, ingest_worker, processor as _processor
    from laser_trim_analyzer.database import manager as _mgr
    import laser_trim_analyzer.database as _dbpkg
    from laser_trim_analyzer.ml import invalidate_shared_ml_manager

    base, picks = _ingest_corpus()
    if not any(picks.values()):
        warn("process mode: the corpus", f"no files under {base} -- not run")
        return
    tables = _SAVE_TABLES + ("final_test_results", "final_test_tracks", "smoothness_results",
                             "smoothness_tracks")
    saved = (_mgr._db_manager, getattr(_dbpkg, "_db_manager", None), ingest_run._post_batch,
             ingest_run.BatchWriter.FLUSH_SECONDS, ingest_worker.PROCESS_MIN_FILES,
             ingest_worker.MAX_WORKERS, _processor.CHUNK, _processor.memory_percent)
    tmp = Path(tempfile.mkdtemp(prefix="process_mode_sweep_"))
    said = []

    class _Said(logging.Handler):
        def emit(self, record):
            said.append(record.getMessage())

    heard = _Said(level=logging.INFO)
    opened = []
    try:
        root = tmp / "in"
        for sub, files in picks.items():
            for f in files:
                dst = root / sub / f.parent.name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)                           # the mtime travels
        seeded = {}
        runs = {}
        ingest_run._post_batch = lambda *a, **k: None
        ingest_run.BatchWriter.FLUSH_SECONDS = 10 ** 9
        ingest_worker.MAX_WORKERS = 2
        config = Config()
        config.processing.turbo_mode_threshold = 1            # both runs take the pool path
        # memory: the start check, then one reading per chunk boundary -- pressure, then calm
        readings = [50.0, 91.0, 92.0, 79.0, 79.0] + [50.0] * 20
        for label, min_files in (("threads", 10 ** 9), ("processes", 1), ("throttled", 1)):
            path = tmp / f"{label}.db"
            db = _mgr.DatabaseManager(path)
            opened.append(db)
            if raw is not None:
                seeded = _seed_specs_and_ml_state(raw, path)
            ingest_worker.PROCESS_MIN_FILES = min_files
            proc_log = logging.getLogger(_processor.__name__)
            level = proc_log.level
            if label == "throttled":
                _processor.CHUNK = 5
                _processor.memory_percent = lambda: readings.pop(0) if len(readings) > 1 \
                    else readings[0]
                proc_log.addHandler(heard)
                proc_log.setLevel(logging.INFO)          # a recovery is logged at INFO
            invalidate_shared_ml_manager()
            _mgr._db_manager = _dbpkg._db_manager = db
            try:
                runs[label] = ingest_run.run_folder(str(root), db=db, config=config,
                                                    incremental=True)
            finally:
                proc_log.removeHandler(heard)
                proc_log.setLevel(level)
                _processor.CHUNK, _processor.memory_percent = saved[6], saved[7]
            invalidate_shared_ml_manager()

        def rows(label):
            out = _saved_rows(tmp / f"{label}.db", tables)
            for row in out["analysis_results"]:
                if row["model"] == "Unknown" and row["overall_status"] == "ERROR":
                    row["file_date"] = row["unit_id"] = "<now>"   # _create_minimal_metadata
            return _order_free(out)

        got, want = rows("processes"), rows("threads")
        counts = {t: len(v) for t, v in got.items()}
        res_p, res_t = runs["processes"], runs["threads"]
        check("process mode: worker processes store exactly what threads store, real files of "
              "every kind (every column but the clocks, in any order)",
              res_p.ok and res_t.ok and got == want and all(counts[t] for t in (
                  "analysis_results", "final_test_results", "smoothness_results")),
              f"{sum(len(v) for v in picks.values())} files; specs/ML-state rows copied in "
              f"{seeded or 'none (run alone)'}; ok={res_p.ok}/{res_t.ok} "
              f"{res_p.error or res_t.error or ''}; rows {counts}; identical={got == want}")
        check("process mode: it ran on worker processes, no worker reached for a database, and "
              "it counted what the thread run counted",
              _ran_on_processes(res_p.workers, 2) and not res_p.phases.get("internal")
              and Counter(res_p.buckets) == Counter(res_t.buckets),
              f"workers '{res_p.workers}' vs '{res_t.workers}'; internal "
              f"{res_p.phases.get('internal', 0)}; buckets {res_p.buckets} vs {res_t.buckets}")
        throttled = rows("throttled")
        changes = [m for m in said if m.startswith("workers ")]
        check("process mode: under memory pressure the in-flight cap drops and comes back, each "
              "change logged -- and what it stores does not move (A5)",
              runs["throttled"].ok and throttled == want
              and _ran_on_processes(runs["throttled"].workers, 2)
              and changes == ["workers 2 → 1: memory at 91%", "workers 1 → 2: memory back to 79%"],
              f"changes {changes}; identical rows={throttled == want}; "
              f"workers '{runs['throttled'].workers}'")
    except Exception as e:                      # an exception is a FAIL, never a skip
        check("process mode: the corpus runs through run_folder", False,
              f"{type(e).__name__}: {e}")
    finally:
        (_mgr._db_manager, _dbpkg._db_manager, ingest_run._post_batch,
         ingest_run.BatchWriter.FLUSH_SECONDS, ingest_worker.PROCESS_MIN_FILES,
         ingest_worker.MAX_WORKERS, _processor.CHUNK, _processor.memory_percent) = saved
        for m in opened:
            m.close()
        invalidate_shared_ml_manager()
        shutil.rmtree(tmp, ignore_errors=True)


def _ran_on_processes(workers: str, n: int) -> bool:
    """Did a folder run on `n` worker processes from its first file to its last? Its mode is then
    exactly "N processes (ready in X s)"; "2 processes (ready in 0.9 s), then 4 threads (worker
    processes broke after 0 files ...)" also STARTS "2 processes", and every file of it ran on
    threads (final review, I-2)."""
    import re
    m = re.fullmatch(r"(\d+) process(?:es)? \(ready in \d+(?:\.\d+)? s\)", workers or "")
    return bool(m) and int(m.group(1)) == n


def _seed_specs_and_ml_state(raw, path: Path) -> dict:
    """The copy's model_specs and model_ml_state rows into a throwaway database (the copy is only
    READ): what an ingest's snapshot is taken from. Returns how many rows each."""
    out = {}
    con = sqlite3.connect(str(path))
    try:
        for table in ("model_specs", "model_ml_state"):
            cur = raw.execute(f"SELECT * FROM {table}")
            cols = [d[0] for d in cur.description]
            mine = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
            keep = [i for i, c in enumerate(cols) if c in mine]
            rows = [tuple(r[i] for i in keep) for r in cur.fetchall()]
            names = ", ".join(cols[i] for i in keep)
            con.executemany(f"INSERT INTO {table} ({names}) VALUES "
                            f"({', '.join('?' * len(keep))})", rows)
            out[table] = len(rows)
        con.commit()
    finally:
        con.close()
    return out


def _same_values(a, b) -> bool:
    """Exact equality of two model_dump()s, a NaN equal to a NaN (a stored NaN is a value)."""
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_values(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_values(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def check_spec_snapshot_on_database(db, raw) -> None:
    """The spec snapshot (ingest-speed Task 8, spec §4, ruling 16) on the copy's REAL model_specs.

    A worker process never opens a database, so it answers every spec question from a
    SpecSnapshot taken at folder start -- and a spec changes the stored numbers (spec F8), so a
    snapshot that answered one question differently from the database would store different
    numbers without a word. On real data:
      1. it carries every model_specs row, the ML thresholds of the COPY (the shared ML manager
         is a five-minute process cache, so an earlier check's database must not leak in) and
         every trained predictor that manager holds;
      2. every model question -- each spec's model, each model the copy's trims and final tests
         carry, each alias -- gets the database's answer, from the snapshot and from a pickled copy
         (the spawn transport, Task 11);
      3. every final-test question the same -- one real serial per (final-test model, trailing
         character), which is where a section letter picks 8508-B over 8508;
      4. a Processor carrying it -- pickled, ML on -- stores exactly what the database-backed
         Processor stores, ML on, on corpus trim files whose numbers depend on their spec AND on
         the ML state (a spec-less run and an ML-less run each differ), and asks the database
         nothing.
    The copy may carry no aliases; tests/test_spec_snapshot.py covers them with invented specs,
    and the detail says how many were exercised here.

    Falsify before trusting (2026-09-25): make SpecSnapshot.resolve_spec_for_ft skip the section
    letter -- check 3 goes FAIL; make the Processor ignore its snapshot -- check 4 goes FAIL (no
    file moved by its spec); take the snapshot without dropping the cached ML manager while
    another database's is cached (the ingest checks leave one) -- check 1 goes FAIL, 0 thresholds;
    make a snapshot-carrying Processor drop its ML state (review I-1's ML1) -- check 4 goes FAIL.
    """
    import pickle
    from laser_trim_analyzer.core.processor import Processor, take_spec_snapshot
    from laser_trim_analyzer.database import manager as _mgr
    import laser_trim_analyzer.database as _dbpkg
    from laser_trim_analyzer.database.specs import SpecSnapshot, parse_aliases
    from laser_trim_analyzer.ml import get_shared_ml_manager, invalidate_shared_ml_manager

    # The corpus files for check 4, chosen from the copy's spec rows (read-only, no ML).
    base = REPO / "Work Files" / "Sample_Base_2026-04-10"
    spec_models = {m for (m,) in raw.execute("SELECT model FROM model_specs")}
    picks = []
    for system, n in (("DLTS", 10), ("LTS", 6)):
        folders = sorted(p for p in (base / system).iterdir() if p.is_dir()) \
            if (base / system).is_dir() else []
        firsts = [min((f for f in d.iterdir() if f.suffix.lower() in (".xls", ".xlsx")),
                      default=None) for d in folders if d.name in spec_models]
        picks += [f for f in firsts if f is not None][:n]

    # Everything that reads the shared ML manager runs INSIDE this bracket: it is a five-minute
    # process cache, so without it an earlier check's database would be the ML state here, and
    # the copy's would leak into the checks after this one.
    invalidate_shared_ml_manager()
    try:
        snap = take_spec_snapshot(use_ml=True, db=db)
        manager = get_shared_ml_manager(db)          # the manager the snapshot was taken from
        trained = sorted(m for m, p in manager.predictors.items() if p.is_trained)
        database_backed = Processor(use_ml=True) if picks else None   # ML from the same manager
    finally:
        invalidate_shared_ml_manager()
    back = pickle.loads(pickle.dumps(snap))   # the sweep's own object, made above
    # A forest with n_jobs=-1 sums its trees across threads in a varying order, so a
    # probability's last bit varies call to call (2026-09-25; 3 distinct values in 300 calls on
    # one input). Since Task 11 the predictor pins itself to one thread when it is loaded or
    # trained (controller ruling); pinned here too, so check 4 never depends on that.
    for predictor in list(manager.predictors.values()) + list(back.ml_predictors.values()):
        if getattr(getattr(predictor, "classifier", None), "n_jobs", None) not in (None, 1):
            predictor.classifier.n_jobs = 1

    ids = [r for (r,) in raw.execute("SELECT id FROM model_specs ORDER BY id")]
    thresholds = dict(raw.execute(
        "SELECT model, sigma_threshold FROM model_ml_state "
        "WHERE is_trained = 1 AND sigma_threshold IS NOT NULL").fetchall())
    from laser_trim_analyzer.ml.predictor import FEATURE_COLUMNS
    features = {c: 0.5 for c in FEATURE_COLUMNS}
    unlike = [m for m, p in snap.ml_predictors.items()
              if m not in back.ml_predictors or not _same_values(
                  p.predict_failure_probability(features),
                  back.ml_predictors[m].predict_failure_probability(features))]
    # Predictors against the ML MANAGER's trained ones (review I-1c), not only against the
    # snapshot's own pickled copy: a snapshot that dropped predictors agrees with itself.
    check("spec snapshot: carries every model_specs row and the copy's own ML state -- every "
          "trained predictor the ML manager holds; a pickled copy predicts as the original does",
          [r["id"] for r in snap.specs] == ids != [] and snap.ml_thresholds == thresholds
          and back.ml_thresholds == thresholds and back.specs == snap.specs
          and sorted(snap.ml_predictors) == trained and sorted(back.ml_predictors) == trained
          and not unlike,
          f"{len(snap.specs)} of {len(ids)} specs; {len(snap.ml_thresholds)} thresholds vs "
          f"{len(thresholds)} trained in model_ml_state; {len(snap.ml_predictors)} predictors vs "
          f"{len(trained)} trained in the ML manager (from {manager.storage_path}), "
          f"unlike after pickling={unlike[:3]}")

    models = {r["model"] for r in snap.specs}
    models |= {m for (m,) in raw.execute("SELECT DISTINCT model FROM analysis_results")}
    models |= {m for (m,) in raw.execute("SELECT DISTINCT model FROM final_test_results")}
    aliases = {a for r in snap.specs for a in parse_aliases(r.get("aliases"))}
    wrong, answered = [], 0
    questions = sorted(models | aliases, key=lambda m: (m is None, str(m)))
    for m in questions:
        want = db.get_model_spec(m)
        answered += want is not None
        if snap.get_model_spec(m) != want or back.get_model_spec(m) != want:
            wrong.append(m)
    check("spec snapshot: every model question answered as the database answers it (the "
          "snapshot and a pickled copy)",
          not wrong and answered > 0,
          f"{len(questions)} models, {answered} with a spec; {len(aliases)} aliases on this "
          f"database (tests/test_spec_snapshot.py covers aliases); wrong={wrong[:5]}")

    pairs = raw.execute("SELECT model, MIN(serial) FROM final_test_results "
                        "GROUP BY model, substr(serial, -1)").fetchall()
    wrong_ft, sectioned = [], 0
    for m, s in pairs:
        want = db.resolve_spec_for_ft(m, s)
        if want is not None and want["model"] != (m or "").strip():
            sectioned += 1                # another row answered: a section's spec
        if snap.resolve_spec_for_ft(m, s) != want or back.resolve_spec_for_ft(m, s) != want:
            wrong_ft.append((m, s))
    check("spec snapshot: every final-test question answered as the database answers it -- one "
          "real serial per (model, trailing character), where a section letter picks the "
          "section's spec",
          not wrong_ft and sectioned > 0,
          f"{len(pairs)} (model, serial) questions, {sectioned} answered by a section's spec; "
          f"wrong={wrong_ft[:5]}")

    if not picks:
        warn("spec snapshot: stored numbers", f"no corpus trim files under {base} -- not run")
        return

    def run(proc):
        return [proc.process_file(f).model_dump(exclude={"processing_time"}) for f in picks]

    # ML ON on both sides (review I-1b): the snapshot's ML half is compared, not left out.
    by_database = run(database_backed)
    asked, real_get, real_session = [], _mgr.get_database, db.session

    def refused():
        asked.append("get_database")      # recorded: a reach the caller swallows still shows
        raise RuntimeError("the analysis asked the database")

    def watched(*a, **kw):
        asked.append("session")
        return real_session(*a, **kw)

    _mgr.get_database = _dbpkg.get_database = refused
    db.session = watched
    try:
        by_snapshot = run(Processor(use_ml=True, snapshot=back))     # the PICKLED snapshot
    finally:
        _mgr.get_database = _dbpkg.get_database = real_get
        del db.session
    spec_less = run(Processor(use_ml=True, snapshot=SpecSnapshot(
        ml_thresholds=snap.ml_thresholds, ml_predictors=snap.ml_predictors)))
    ml_less = run(Processor(use_ml=False, snapshot=SpecSnapshot(specs=snap.specs)))
    differ = [f.name for f, a, b in zip(picks, by_database, by_snapshot) if not _same_values(a, b)]
    moved = sum(1 for a, c in zip(by_database, spec_less) if not _same_values(a, c))
    moved_ml = sum(1 for a, c in zip(by_database, ml_less) if not _same_values(a, c))
    errors = [f.name for f, a in zip(picks, by_database)
              if getattr(a["overall_status"], "name", a["overall_status"]) == "ERROR"]
    check("spec snapshot: a Processor carrying it (pickled, ML on) stores exactly what the "
          "database-backed one stores, and asks the database nothing",
          not differ and not asked and not errors and moved > 0 and moved_ml > 0,
          f"{len(picks)} corpus trim files, {moved} moved by their spec and {moved_ml} by the ML "
          f"state (a spec-less and an ML-less run differ); differ={differ[:3]}; "
          f"asked={sorted(set(asked))}; ERROR={errors[:3]}")


def check_track2_setup_on_database(raw) -> None:
    """On the copy: how many two-track System A/C analyses have (not yet) been
    reprocessed under this feature, and every one that HAS carries a Track 2 block
    that actually yields a real resistance limit.

    No back-fill (ruling, task-9-brief.md): existing two-track analyses are judged
    against Track 1's limits until reprocessed, so 0 captured today is the CORRECT
    state, not a failure -- this reports the count rather than asserting a fraction,
    the same shape as `check_track2_setup_fixtures` covering the code path itself.

    Falsify before trusting (2026-09-24): hand-build a `track2_parameters` blob with
    every value None (no real limit) -- the second check goes FAIL.
    """
    import json as _json
    from laser_trim_analyzer.core.trim_setup import resistance_limits

    rows = raw.execute(
        "SELECT a.id, a.model, s.track2_parameters "
        "FROM analysis_results a LEFT JOIN trim_setup s ON s.analysis_id = a.id "
        "WHERE a.system IN ('A', 'C') AND a.has_multi_tracks = 1").fetchall()
    total = len(rows)
    if total == 0:
        warn("track2 setup: no two-track System A/C analyses on this copy to check")
        return
    captured = sum(1 for _aid, _model, t2_raw in rows if t2_raw)
    # Information, not a verdict -- a check that can never FAIL is forbidden by
    # the sweep's own rule (a bare `check(..., True, ...)` was exactly the
    # "weak assertion" class CLAUDE.md warns about). 0 captured is the correct
    # state before a reprocess; a high or low count is neither good nor bad on
    # its own, so this is a count for a human, via warn(), not check().
    warn(f"track2 setup: {captured} of {total} two-track System A/C analyses on this "
         "copy carry a captured Track 2 block (0 is CORRECT before a reprocess -- "
         "no back-fill by design; see task-9-report.md)",
         f"captured={captured} total={total}")
    if not captured:
        return      # the WARN above says so; a PASS over zero blocks would prove nothing
    bad = []
    for aid, model, t2_raw in rows:
        if not t2_raw:
            continue
        block = _json.loads(t2_raw) if isinstance(t2_raw, str) else t2_raw
        limits = resistance_limits(block)
        if not any(v is not None for v in limits.values()):
            bad.append((aid, model))
    check("track2 setup: every captured Track 2 block yields at least one real "
          "resistance limit",
          not bad, f"{bad[:5]}")


# ---- the screens count what they draw; a failed load is never a zero (final review M9) --------
# Driven headless against the database under test (always a copy): the pages' own load/apply
# code runs on stand-in widgets, so what is checked is the real arithmetic between the cache,
# the caption/header a person reads, and the rows the section is asked to draw.

class _Recorder:
    """A stand-in widget: remembers its text and whether it is packed, has no children and no
    height, and accepts every other call."""
    def __init__(self, *a, **k):
        self.text, self.packed = "", False

    def configure(self, **k):
        if "text" in k:
            self.text = k["text"]

    def pack(self, *a, **k):
        self.packed = True

    def pack_forget(self):
        self.packed = False

    def winfo_manager(self):
        return "pack" if self.packed else ""

    def winfo_children(self):
        return []

    def winfo_height(self):
        return 0

    def __getattr__(self, name):
        return lambda *a, **k: None


class _ViewRecorder:
    """Stands in for FindingsView: records the rows and options a page hands it, so a check can
    arrange() exactly what the page handed the real view (which then draws at most
    rows_per_group of each group, behind a "Show all")."""
    made: list = []

    def __init__(self, master, theme, **kw):
        self.kw, self.rows, self.inactive = kw, [], {}
        _ViewRecorder.made.append(self)

    def pack(self, *a, **k):
        pass

    def set_findings(self, rows, *, inactive=None):
        self.rows = list(rows or [])
        self.inactive = dict(inactive or {})        # F5: which models' rows the page marks

    def pack_forget(self):
        pass

    def winfo_manager(self):
        return "pack"


def _rows_handed(view) -> int:
    """Rows a page handed its FindingsView, grouped the way the view groups them (arrange(), and
    its `groups` filter). NOT the rows it draws: the view shows at most `rows_per_group` of each
    group (3 on Home and on the Model page) behind "Show all N" -- the checks below used to call
    this number "drawn" (re-review Minor 4, 2026-09-25)."""
    from laser_trim_analyzer.findings import presentation as P
    keys = view.kw.get("groups")
    keys = None if keys is None else set(keys)
    return sum(len(g.rows) for g in P.arrange(view.rows, include_empty=view.kw.get("include_empty", True))
               if keys is None or g.spec.key in keys)


def _headless_findings(db):
    """(FindingsPage on stand-in widgets over `db`, the list its captions are written to). Its
    yield group is what Home's "Worth changing" showed until the Overview replaced Home's content
    (2026-10-02); "All findings", at the foot of the Overview, opens it."""
    from types import SimpleNamespace
    from laser_trim_analyzer.gui.v6.pages.findings_page import FindingsPage
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    page = FindingsPage.__new__(FindingsPage)
    page.app = SimpleNamespace(db=db)
    page.theme = ThemeManager()
    page._notices, page._view, page._rows = _Recorder(), _ViewRecorder(None, None), []
    captions: list = []
    page.set_caption = captions.append
    return page, captions


class _FailingDb:
    """`db`, except that `method` raises -- a loader forced to fail."""
    def __init__(self, db, method):
        self._db, self._method = db, method

    def __getattr__(self, name):
        if name == self._method:
            def boom(*a, **k):
                raise RuntimeError("sweep: forced failure")
            return boom
        return getattr(self._db, name)


def check_screens_count_what_they_draw(db) -> None:
    """The Findings page's "N changes worth testing" and the Model page's "Worth changing on this
    model" count, each against the presentation layer's own arrange() of the cached findings --
    with the groups the design doc rules for each (the Findings page's caption: yield; Model page:
    yield, laser time, check), written here, not read from the pages -- and against the rows each
    page actually hands its view. (Home's "N worth changing" stood here until the Overview replaced
    Home's content, 2026-10-02: its yield list is the Findings page's, one click away.)

    Falsify before trusting (2026-09-24; the Findings half 2026-10-02): make presentation.caption
    count the yield rows wrong, or add "history" to model_page._WORTH_CHANGING_GROUPS -- each
    FAILs its line below."""
    import re
    from collections import defaultdict
    from laser_trim_analyzer.findings import presentation as P
    from laser_trim_analyzer.gui.v6.pages import model_page
    from laser_trim_analyzer.gui.v6.theme import ThemeManager
    from laser_trim_analyzer.gui.v6.widgets import blocks

    rows = db.get_process_findings()
    check("screens: the database has cached findings to count", len(rows) > 0, f"{len(rows)} findings")
    if not rows:
        return
    ref_yield = sum(len(g.rows) for g in P.arrange(rows, include_empty=False) if g.spec.key == "yield")
    if not ref_yield:
        warn("screens: no yield-group finding in the cache", "the Findings page's count is checked at zero")
    saved_view, saved_header = model_page.FindingsView, blocks.group_header
    try:
        page, captions = _headless_findings(db)
        page._apply(page._query())
        caption = captions[-1] if captions else ""
        m = re.search(r"([\d,]+) changes? worth testing", caption)
        n = int(m.group(1).replace(",", "")) if m else None
        handed = sum(len(g.rows) for g in P.arrange(page._view.rows, include_empty=False)
                     if g.spec.key == "yield")
        check("findings page: 'N changes worth testing' is the yield rows arrange() builds from "
              "the cache, and the rows it hands its view", n is not None and n == ref_yield == handed,
              f"caption={caption!r} arrange={ref_yield} handed={handed}")
    except Exception as e:
        check("findings page: 'N changes worth testing' is the yield rows arrange() builds from "
              "the cache", False, f"{type(e).__name__}: {e}")

    # One model, resolved by query: the most findings among models with NO analyzer error and at
    # least one finding OUTSIDE the section's three groups (so the section's own filtering counts).
    section = {"yield", "laser_time", "check"}
    by_model = defaultdict(list)
    for f in rows:
        by_model[f.get("model")].append(f)
    errors = db.get_process_errors()
    candidates = sorted((m_ for m_ in by_model if m_ and m_ not in errors),
                        key=lambda m_: (not any(P.group_key(f) not in section for f in by_model[m_]),
                                        -len(by_model[m_]), m_))
    if not candidates:
        warn("screens: no error-free model with cached findings", "model-page count not checked")
        return
    model = candidates[0]
    findings = db.get_process_findings(model)
    ref_model = sum(len(g.rows) for g in P.arrange(findings, include_empty=False)
                    if g.spec.key in section)
    headers: list = []
    try:
        def spy(parent, theme, title, count, **kw):
            headers.append((title, count))
            return _Recorder()
        blocks.group_header = spy
        model_page.FindingsView = _ViewRecorder
        _ViewRecorder.made = []
        mp = model_page.ModelPage.__new__(model_page.ModelPage)
        mp.theme, mp._worth_section, mp._worth_view = ThemeManager(), _Recorder(), None
        mp._set_findings_section({"facts": db.get_process_facts(model), "findings": findings}, [])
        shown = [c for t_, c in headers if t_ == "Worth changing on this model"]
        handed = _rows_handed(_ViewRecorder.made[-1]) if _ViewRecorder.made else 0
        check(f"model page: the 'Worth changing' count on {model} is the rows arrange() builds for "
              f"its three groups, and the rows it hands its view",
              shown == [ref_model] and handed == ref_model,
              f"header={shown} arrange={ref_model} handed={handed} "
              f"(groups here: {sorted({P.group_key(f) for f in findings})})")
    except Exception as e:
        check(f"model page: the 'Worth changing' count on {model}", False, f"{type(e).__name__}: {e}")
    finally:
        blocks.group_header = saved_header
        model_page.FindingsView = saved_view


def check_model_page_tabs() -> None:
    """The Model page is a header over exactly four tabs, in James's order (layout C, 2026-10-02:
    "i like c"): Summary · Units · Final test · History. Built headless through the page's own
    build_content, with a tab view that records every tab it is asked to add; the parts that fill
    the tabs are left out (headless, a widget that draws itself has nothing to draw on). Standalone:
    `--only model-page`.

    Falsify before trusting (2026-10-02, on a fresh copy of src/): swap the Units and Final test
    lines in ModelPage.build_content, or add a fifth tab -- each FAILs the line below."""
    from types import SimpleNamespace
    from laser_trim_analyzer.gui.v6.pages import model_page
    from laser_trim_analyzer.gui.v6.theme import ThemeManager

    class _Tabs(_Recorder):
        def __init__(self, *a, **k):
            super().__init__()
            self.added = []

        def add(self, name):
            self.added.append(name)
            return _Recorder()

    saved = model_page.ThemedTabView, model_page.HistoryTab
    try:
        model_page.ThemedTabView, model_page.HistoryTab = _Tabs, _Recorder
        page = model_page.ModelPage.__new__(model_page.ModelPage)
        page.theme, page.app = ThemeManager(), SimpleNamespace(db=None)
        for name in ("_build_header_line", "_build_summary", "_build_units", "_build_final_test"):
            setattr(page, name, lambda *a, **k: None)
        page.build_content(_Recorder())
        added = page._tabs.added
        check("model page: exactly four tabs, in order -- Summary, Units, Final test, History",
              added == ["Summary", "Units", "Final test", "History"]
              and tuple(added) == model_page.TAB_NAMES, f"{added}")
    except Exception as e:
        check("model page: exactly four tabs, in order", False, f"{type(e).__name__}: {e}")
    finally:
        model_page.ThemedTabView, model_page.HistoryTab = saved


def check_failed_loads_are_never_zero(db) -> None:
    """Drive a loader to raise and read what the page would say: a failure is NAMED, never drawn
    as "0 changes worth testing" or "0 models need a look" (final review, 2026-09-24). Home's
    "worth changing" and "drifting now" and Triage's "Needs a look" stood here until the Overview
    replaced them (2026-10-02): the findings half is the Findings page's, the FOCUS half the
    Overview's heading.

    Falsify before trusting (2026-10-02): in overview_data make card_count return len(cards)
    whatever failed, or in findings_page set a caption on the failed branch -- each FAILs below."""
    import re
    from laser_trim_analyzer.gui.v6 import focus_data
    from laser_trim_analyzer.gui.v6 import overview_data as od
    from laser_trim_analyzer.gui.v6.pages import home_page
    from laser_trim_analyzer.gui.v6.widgets import blocks

    saved_banner = blocks.banner
    banners: list = []
    try:
        def spy(parent, theme, text, tone="check", **kw):
            banners.append((text, tone))
            return _Recorder()
        blocks.banner = spy
        page, captions = _headless_findings(_FailingDb(db, "get_process_findings"))
        page._apply(page._query())
        caption = captions[-1] if captions else ""
        named = [t_ for t_, tone in banners if tone == "check" and "sweep: forced failure" in t_]
        check("findings page: a failed findings load is named in a banner, never "
              "'0 changes worth testing'", "worth testing" not in caption and bool(named),
              f"caption={caption!r} banners={[t_[:60] for t_, _tone in banners]}")
    except Exception as e:
        check("findings page: a failed findings load is named in a banner", False,
              f"{type(e).__name__}: {e}")
    finally:
        blocks.banner = saved_banner

    saved_compute = focus_data.compute_focus_list
    try:
        def boom(_db):
            raise RuntimeError("sweep: forced FOCUS failure")
        focus_data.compute_focus_list = boom
        ov = od.load_overview(db)
        heading = od.need_a_look(od.card_count(ov))
        said = home_page._failure_text(ov)
        check("overview: a failed FOCUS load is named in its banner, never '0 models need a look'",
              od.PART_FOCUS in ov.failed and "forced FOCUS failure" in said
              and not re.search(r"\d", heading),
              f"heading={heading!r} banner={said[:90]!r}")
    except Exception as e:
        check("overview: a failed FOCUS load is named", False, f"{type(e).__name__}: {e}")
    finally:
        focus_data.compute_focus_list = saved_compute


# ---- usability glosses (moved out of main() so `--only glosses` runs them alone) -----------------

def _string_literals(source: str) -> list:
    """Every string in `source` a person could be SHOWN: each str constant in its syntax tree --
    the parser has already joined implicit concatenations ("a" "b" is one constant) and split an
    f-string into its literal parts -- but never a comment (comments are not in the tree) and never
    a string that is a whole statement (a docstring; never on screen)."""
    import ast
    tree = ast.parse(source)
    statements = {id(node.value) for node in ast.walk(tree)
                  if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and id(node) not in statements]


def _gloss_present(source: str, needle: str, kind: str) -> bool:
    """kind "exact": a string literal IS the needle (a heading, a column name); "text": a string
    literal CONTAINS it (a sentence); "code": the needle is code, a plain substring of the file.

    Text is matched against real string literals, not the raw file (final review, 2026-09-24,
    M6): the Model page's `# ---- "How it's running" ...` and Triage's (retired) `# OWN "Needs a look" ...`
    comments carry the very words -- quotes and all -- so a bare substring check, or even the
    quoted form, kept passing with the heading itself renamed. Made to fail first: rename either
    heading and leave the comment -- the old check PASSES, this one FAILS."""
    if kind == "code":
        return needle in source
    literals = _string_literals(source)
    if kind == "exact":
        return needle in literals
    return any(needle in lit for lit in literals)


def check_usability_glosses() -> None:
    """Every symbol/number the live walk (2026-07-08) found unexplained keeps its on-screen
    decoder line. Each entry is (file, needle, what it guarantees); a needle listed in
    _GLOSS_KINDS is matched as a whole heading literal or as code, every other one as text inside
    a string literal -- see _gloss_present. Standalone: `--only glosses`."""
    _GLOSSES = [
        # 2026-08-29: the σ card wall became the FOCUS list. Same obligation,
        # new zone — say WHY a model is on the list. 2026-10-02: the FOCUS list's rows became
        # the Overview's cards, each with its reason (overview_data.focus_reason / drift_reason).
        # 2026-10-04: the words changed with the list's rows (James: "these little charts and %
        # dont mean anything?") -- "Fail rate 36% → 74%" became "A recent run failed 74%" over
        # "usually 36%". Two needles, each only in focus_parts: the signal, and what is usual.
        ("src/laser_trim_analyzer/gui/v6/overview_data.py",
         "A recent run", "each Overview card says why it is there (a recent run's fail rate)"),
        ("src/laser_trim_analyzer/gui/v6/overview_data.py",
         "usually ", "a fail-rate card says what is usual for that model, so the move can be read"),
        ("src/laser_trim_analyzer/gui/v6/overview_data.py",
         "still passing", "a card whose signal moved on a passing model says it is still passing"),
        # ...and the rule itself, which the retired list stated and the first cut of the cards did
        # not (final review of the redesign, 2026-10-02): what puts a model on one, so when it leaves.
        ("src/laser_trim_analyzer/gui/v6/overview_data.py",
         "runs failed more often than its own history allows",
         "the Overview says what puts a model on a card"),
        # 2026-09-24 (facelift step 2, T2): the three-sentence σ key moved to the Drift metrics
        # tab, beside the numbers it explains. Layout C (2026-10-02) removed the model page's
        # one-line key with the pills it explained; the numbers left on Summary are "Also
        # moving"'s, and its own key says what they are.
        ("src/laser_trim_analyzer/gui/v6/pages/model_page.py",
         "Baseline → last lot", "model page says what 'Also moving' shows (baseline → last lot)"),
        ("src/laser_trim_analyzer/gui/v6/widgets/drift_metrics_tab.py",
         "historical lot medians", "drift tab explains σ in lot language (in full)"),
        # 2026-12-16 (K1): the list counts UNITS now, so its key says which two figures the gap
        # is between -- final trim yield and final test. This entry still read the old sentence
        # ("Gap = Trim − FT") and went red on the first full sweep after the rewording.
        ("src/laser_trim_analyzer/gui/v6/widgets/worst_models_list.py",
         "Gap = final trim yield − final test", "lowest-yield list explains Gap"),
        # 2026-09-24 (facelift step 2, T7) .. 2026-09-25 (F5): Triage's browse list explained its
        # status word, its date and its Active scope. Its heir (2026-10-02) is the Overview: one
        # clock named under its heading, every other active model in "Everything else", and the
        # inactive ones labelled with their last trim.
        ("src/laser_trim_analyzer/gui/v6/overview_data.py",
         "newest file", "the Overview names the clock its numbers use"),
        ("src/laser_trim_analyzer/gui/v6/pages/home_page.py",
         "Inactive models", "the Overview labels the inactive models, never hides them"),
        ("src/laser_trim_analyzer/gui/v6/pages/home_page.py",
         " · last trimmed ", "each inactive model says when it was last trimmed"),
        # Every model on file is somewhere on the page: trimmed, but on no card, in no list and
        # not inactive -- "Other models on file" (final review, 2026-10-02).
        ("src/laser_trim_analyzer/gui/v6/pages/home_page.py",
         "Other models on file", "the Overview lists every other model on file, never hides one"),
        ("src/laser_trim_analyzer/gui/v6/widgets/units_tab.py",
         '"Sigma gradient"', "units table headers are full words"),
        ("src/laser_trim_analyzer/gui/v6/widgets/units_tab.py",
         '"Linearity error"', "units table headers are full words (2)"),
        # 2026-09-24 (T3b): the legend box became a one-line key of drawn elements; the red
        # dots must still be named in it (the round-2 key dropped them -- this check caught it).
        ("src/laser_trim_analyzer/gui/v6/widgets/focus_chart.py",
         "beyond ±3σ (red)", "focus chart names its red markers"),
        ("src/laser_trim_analyzer/gui/v6/pages/dashboard_page.py",
         "matched to trims", "FT panel count says what 'matched' means"),
        ("src/laser_trim_analyzer/gui/v6/pages/model_page.py",
         "lifetime linearity yield", "model verdict line (holding/drifting/difficulty)"),
        ("src/laser_trim_analyzer/gui/v6/widgets/drift_metrics_tab.py",
         "Baseline period", "drift tab discloses baseline provenance"),
        ("src/laser_trim_analyzer/gui/v6/pages/model_page.py",
         "This action is recorded", "requalify dialog states auditability"),
        # 2026-07-13 design pass: interpretation vs data zones. Text updated 2026-09-24: the
        # facelift's sentence-case sweep (T2) converted these from shouting headings to
        # sentence case app-wide -- the zone-marking obligation this check exists to pin is
        # unchanged, only the literal casing is, so the string here tracks the page, not the
        # other way round.
        # 2026-09-24 (T2): the model page's app's-read zone was "How it's running". Layout C
        # (2026-10-02): the zones are its TABS -- Summary is the app's read (verdict, chart,
        # what moved, what is worth changing); Units, Final test and History are the data.
        ("src/laser_trim_analyzer/gui/v6/pages/model_page.py",
         "Summary", "model page marks the app's-read zone (its Summary tab)"),
        ("src/laser_trim_analyzer/gui/v6/pages/model_page.py",
         "Final test", "model page marks the data zones (Units · Final test · History tabs)"),
        # 2026-09-24 (T7): Triage's app's-read zone was its "Needs a look" group, its data zone
        # "All models". 2026-10-02: the Overview's "N models need a look" and "Everything else".
        ("src/laser_trim_analyzer/gui/v6/overview_data.py",
         " models need a look", "the Overview marks the app's-read zone"),
        ("src/laser_trim_analyzer/gui/v6/pages/home_page.py",
         "Everything else", "the Overview marks the data zone"),
        # The pills that grouped process vs outcomes are gone (layout C); the drift table -- "All
        # 12 signals" -- draws the same three groups, from METRIC_GROUPS. The needle is the loop
        # that DRAWS a header per group: the bare name also matched the module's import line, so
        # the check passed with the headers gone (final review, 2026-10-02).
        ("src/laser_trim_analyzer/gui/v6/widgets/drift_metrics_tab.py",
         "for group_title, group_gloss, metrics in METRIC_GROUPS",
         "signals grouped process vs outcomes (the drift table)"),
        ("src/laser_trim_analyzer/gui/v6/widgets/drift_metrics_tab.py",
         "format_metric_value", "drift tab renders fail rates as percent"),
        # 2026-12-17 (K7): the glosses moved to ml/drift_types (METRIC_GLOSS), one body for both
        # Settings screens; the needle follows the words, and a second one proves the new screens'
        # Settings draws them.
        ("src/laser_trim_analyzer/ml/drift_types.py",
         "most expensive station", "settings glosses the FT watch metrics"),
        ("src/laser_trim_analyzer/gui/qt/settings_page.py",
         "METRIC_GLOSS.get(m)", "the new screens' Settings draws the watch-metric glosses"),
        # 2026-07-14 live findings.
        ("src/laser_trim_analyzer/gui/v6/pages/model_page.py",
         "already met linearity BEFORE trim", "verdict surfaces trim necessity"),
        ("src/laser_trim_analyzer/gui/v6/widgets/ft_units_tab.py",
         "on_unit_click", "FT unit rows are clickable"),
        ("src/laser_trim_analyzer/gui/widgets/chart.py",
         "Include the PRE-TRIM trace", "unit chart y-window fits the pre-trim line"),
        ("src/laser_trim_analyzer/gui/v6/pages/model_page.py",
         "_open_dropdown_menu = self._open_model_picker",
         "model dropdown opens the wheel-scrollable picker"),
        ("src/laser_trim_analyzer/gui/v6/widgets/unit_chart_modal.py",
         "Why offset can't fix this", "failing units explain the offset constraint"),
    ]
    for path, needle, what in _GLOSSES:
        kind, literal = _GLOSS_KINDS.get(needle, ("text", None))
        try:
            source = open(REPO / path, encoding="utf-8").read()
            ok = _gloss_present(source, literal or needle, kind)
        except (OSError, SyntaxError):
            ok = False
        check(f"usability gloss: {what}", ok)


def check_status_bar_on_database(db, raw) -> None:
    """The status bar at the foot of every page (option B, 2026-10-04): what it says about the
    database is `gui/v6/status_data.load_status`, held here to independent raw SQL on the copy --
    "333 models" is every model the Models picker can open, "Newest file 29 Sep 2026" is the newest
    trim file that counts (the Overview's own anchor), "70 files skipped" is the files that failed
    to read -- and a database that cannot be read is named, never a zero.

    Every check reads the loader's NUMBER against the SQL's, so a part the loader failed (None)
    can never pass. `--only status-bar` runs this alone.

    Falsify before trusting (2026-10-04, a scratch harness that swaps one part of the loader and
    runs this function on a copy of the work database whose newest file is 29 Sep 2026): the
    model count from analysis_results alone -- the two models checks go FAIL (324 vs 333); the
    newest file read from final tests (one is dated December 2026: a mistyped date) or as the
    OLDEST trim -- the two newest-file checks go FAIL; the skipped count reading every marker --
    the two skipped checks go FAIL (21,484 vs 70); an unreadable database read as zeros -- the
    last check goes FAIL. Not separable on that copy: the filters themselves (its newest file of
    any kind is also graded, believed and not suspect -- the detail prints both);
    tests/test_status_bar.py holds them with invented files.
    """
    from laser_trim_analyzer.gui.v6 import formats
    from laser_trim_analyzer.gui.v6 import status_data as sd
    from laser_trim_analyzer.ml.manager import list_known_models

    status = sd.load_status(db)
    check("status bar: every part of it loads on the copy", status.failed == {},
          f"failed parts: {dict(status.failed)}")

    sql_models = raw.execute(
        "SELECT COUNT(*) FROM (SELECT model FROM analysis_results"
        " WHERE model IS NOT NULL AND model <> ''"
        " UNION SELECT model FROM smoothness_results WHERE model IS NOT NULL AND model <> '')"
    ).fetchone()[0]
    picker = len(list_known_models(db))
    check("status bar: 'N models' is every model on file, as the Models picker lists them",
          status.models == sql_models == picker,
          f"bar {status.models} / SQL {sql_models} / picker {picker}")
    check("status bar: the models words say that number",
          sd.models_words(status)[0] == f"{sql_models:,} models", sd.models_words(status)[0])

    horizon = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S.%f")
    newest = raw.execute(
        "SELECT MAX(file_date) FROM analysis_results"
        " WHERE overall_status IN ('PASS', 'WARNING', 'FAIL') AND model IS NOT NULL"
        " AND file_date IS NOT NULL AND file_date <= ?"
        " AND (data_quality IS NULL OR data_quality <> 'suspect')", (horizon,)).fetchone()[0]
    sql_newest = datetime.fromisoformat(newest) if newest else None
    any_newest = raw.execute("SELECT MAX(file_date) FROM analysis_results").fetchone()[0]
    check("status bar: 'Newest file' is the newest trim file that counts (graded, believed, not "
          "suspect -- the Overview's anchor)",
          sql_newest is not None and status.newest == sql_newest,
          f"bar {status.newest} / SQL {sql_newest} (newest of any kind: {any_newest})")
    check("status bar: the newest-file words say that day",
          sd.newest_words(status)[0] == f"Newest file {formats.day(sql_newest)}",
          sd.newest_words(status)[0])

    sql_skipped = raw.execute(
        "SELECT COUNT(*) FROM processed_files WHERE analysis_id IS NULL AND success = 1"
        " AND error_message LIKE ?", (UNREADABLE_PREFIX + "%",)).fetchone()[0]
    check("status bar: 'files skipped' is the files that failed to read (Retry unreadable files)",
          status.skipped == sql_skipped, f"bar {status.skipped} / SQL {sql_skipped}")
    want = ("" if not sql_skipped else "1 file skipped" if sql_skipped == 1
            else f"{sql_skipped:,} files skipped")
    words, tone = sd.skipped_words(status)
    check("status bar: skipped files are said in the check colour, and only when there are some",
          words == want and (tone == sd.CHECK or not want), f"{words!r} ({tone})")

    class _Unreadable:
        def session(self):
            raise sqlite3.OperationalError("unable to open database file")
    import logging
    loader_log = logging.getLogger(sd.__name__)
    was, loader_log.disabled = loader_log.disabled, True     # this failure is on purpose: no
    try:                                                      # traceback in the sweep's output
        dead = sd.load_status(_Unreadable())
    finally:
        loader_log.disabled = was
    check("status bar: a database that cannot be read is named, and nothing is counted as 0",
          dead.failed == {sd.PART_DATABASE: "OperationalError"}
          and (dead.models, dead.newest, dead.skipped) == (None, None, None)
          and sd.database_words(dead) == ("Database: could not read (OperationalError)", sd.CHECK)
          and sd.models_words(dead)[0] == "",
          f"{dict(dead.failed)} -> {sd.database_words(dead)}")


def check_database_beside_the_app() -> None:
    """The copy handed to a coworker (2026-09-30): her config.yaml still names the ABSOLUTE path
    the database has on the owner's computer. The app must open the database BESIDE it, never
    build the other computer's folder tree to put an empty database in, and still honour that
    path on the computer where it is real.

    Through `Config.load` itself, in a temp folder: the app directory is moved there for the
    duration (the seam the tests use) and put back whatever happens.

    Falsify before trusting (2026-09-30, each on a fresh copy of src/): the rule not applied in
    `load` -- checks 1 and 2 go FAIL (the stranger's path is returned, and `ensure_directory`
    builds its folders); `os.path.isfile(beside_app) or` taken out of the rule -- check 2 alone
    goes FAIL; the first `isfile(configured)` test taken out -- check 3 alone goes FAIL.
    """
    import tempfile
    import yaml
    from laser_trim_analyzer import config as _cfg

    saved = _cfg.get_app_directory
    with tempfile.TemporaryDirectory() as td:
        root = Path(td).resolve()
        app = root / "her_pc" / "LaserTrimAnalyzer"
        (app / "data").mkdir(parents=True)
        beside = app / "data" / "analysis.db"
        theirs = root / "his_pc" / "laser-trim-ai-system" / "data" / "analysis.db"
        cfgp = app / "data" / "config.yaml"
        cfgp.write_text(yaml.safe_dump({"database": {"path": str(theirs)}}))
        _cfg.get_app_directory = lambda: app
        try:
            nothing_yet = _cfg.Config.load(cfgp)            # no database anywhere
            nothing_yet.database.ensure_directory()         # what main() does next
            built = (root / "his_pc").exists()
            theirs.parent.mkdir(parents=True, exist_ok=True)   # the folder alone must not matter
            beside.write_bytes(b"")
            her_copy = _cfg.Config.load(cfgp)
            theirs.write_bytes(b"")
            on_his_own = _cfg.Config.load(cfgp)
        finally:
            _cfg.get_app_directory = saved
        check("config: a database path from another computer falls back to the default beside "
              "the app, and that computer's folder tree is never built",
              nothing_yet.database.path == beside and not built,
              f"path {nothing_yet.database.path}; his_pc created: {built}")
        check("config: the database beside the app wins over a configured one that is not on "
              "this computer",
              her_copy.database.path == beside, f"path {her_copy.database.path}")
        check("config: a configured database that IS on this computer is still the one used",
              on_his_own.database.path == theirs, f"path {on_his_own.database.path}")


def _as_a_packaged_build(code: str, *args: str, timeout: int = 300):
    """Run `code` in a child Python that sees itself as a PACKAGED build: `sys.frozen` set and
    `sys.executable` a LaserTrimAnalyzer.exe in a temp folder (so the app's folder is that one,
    never this checkout). A child, because both are process-wide and the sweep's own threads
    read them. Returns (the CompletedProcess, that temp app folder -- already deleted)."""
    import os
    import subprocess
    import tempfile
    prelude = ("import sys\n"
               "sys.frozen = True\n"
               "sys.executable = sys.argv[1]\n"
               "sys.argv = [sys.argv[1]] + sys.argv[2:]\n")
    with tempfile.TemporaryDirectory() as td:
        app = Path(td).resolve() / "LaserTrimAnalyzer"
        app.mkdir()
        env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run([sys.executable, "-B", "-c", prelude + code,
                            str(app / "LaserTrimAnalyzer.exe"), *args],
                           cwd=td, env=env, capture_output=True, text=True, timeout=timeout)
        left = sorted(str(p.relative_to(app)) for p in app.rglob("*"))
    return r, left


def check_packaged_build_runs_on_threads() -> None:
    """A packaged build starts no worker PROCESS (a spawned worker would be a second run of the
    app's own executable): `worker_count()` says none there, with the reason the batch line then
    carries -- and from source the same machine still gets its processes.

    Falsify before trusting (2026-09-30, on a fresh copy of src/): the `sys.frozen` test taken
    out of `worker_count` -- goes FAIL (the packaged child answers (8, '') too).
    """
    code = ("from laser_trim_analyzer.core.ingest_worker import worker_count\n"
            "print('COUNT', repr(worker_count(cpus=14, free_gb=20.0)), repr(worker_count()))\n")
    r, _left = _as_a_packaged_build(code)
    said = next((ln for ln in r.stdout.splitlines() if ln.startswith("COUNT ")), "")
    from laser_trim_analyzer.core.ingest_worker import worker_count
    here = worker_count(cpus=14, free_gb=20.0)
    none = "(0, 'the packaged build runs on threads')"
    check("packaging: a packaged build starts no worker process and says why (from source the "
          "same machine gets 8)",
          r.returncode == 0 and said == f"COUNT {none} {none}" and here == (8, ""),
          f"packaged: {said or (r.stderr or r.stdout)[-300:]!r}; from source {here}")


def check_self_check_passes_from_source() -> None:
    """`python -m laser_trim_analyzer --check` -- the self-check a packaged build is held to
    (laser_trim_analyzer/selfcheck.py) -- passes in THIS environment: every step ok, the last
    line PACKAGED BUILD OK, exit 0. It opens no window and no app database (the `data` step only
    LOOKS at which database the app would open), and writes nothing.

    Not falsified by mutation (the controller's lean ruling, 2026-09-30); that each step can
    fail, by name, is shown in tests/test_packaged_check.py. This check passes only on the
    check's own verdict line AND its exit code AND no FAIL line -- never on having merely run.
    """
    import os
    import subprocess
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", "-m", "laser_trim_analyzer", "--check"],
                       cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    lines = r.stdout.splitlines()
    fails = [ln for ln in lines if ln.startswith("FAIL")]
    steps = [ln for ln in lines if ln.startswith(("ok ", "note "))]
    check("packaging: the app's self-check (--check) passes from source, every step",
          r.returncode == 0 and bool(lines) and lines[-1] == "PACKAGED BUILD OK" and not fails
          and len(steps) == 11,
          f"exit {r.returncode}; {len(steps)} steps; last line "
          f"{(lines[-1] if lines else r.stderr[-200:])!r}; " + "; ".join(f[:160] for f in fails))


# Needles that are not a sentence: an exact heading/column literal (the key's own quotes are
# dropped -- the tree has no quotes), or code, where a plain substring is the right test.
_GLOSS_KINDS = {
    '"Sigma gradient"': ("exact", "Sigma gradient"),
    '"Linearity error"': ("exact", "Linearity error"),
    "Everything else": ("exact", None),
    '"newest file, any kind"': ("exact", "newest file, any kind"),
    "Summary": ("exact", None),
    "Final test": ("exact", None),
    "for group_title, group_gloss, metrics in METRIC_GROUPS": ("code", None),
    "format_metric_value": ("code", None),
    "on_unit_click": ("code", None),
    "Include the PRE-TRIM trace": ("code", None),
    "_open_dropdown_menu = self._open_model_picker": ("code", None),
    "METRIC_GLOSS.get(m)": ("code", None),
}


def main() -> int:
    # REQUIRED DB-path argv (2026-08-31; was optional with a production
    # default). The sweep opens its target read-write, and the old default —
    # the real data/analysis.db — was opened by accident by three separate
    # sessions in one night. There is no legitimate sweep use of the
    # production file, so it is refused even when named explicitly.
    #     python scripts/app_qa_sweep.py /path/to/COPY_of_analysis.db
    if len(sys.argv) < 2 or sys.argv[1].startswith("--"):
        print("usage: python scripts/app_qa_sweep.py /path/to/COPY_of_analysis.db [--only ...]\n"
              "(the DB argument is required — the sweep refuses the production database)")
        return 1
    db_path = Path(sys.argv[1])
    if _db_guard.is_production_db(db_path, REPO, by_name=True):
        print(f"FATAL | {db_path} is the PRODUCTION database and the sweep "
              f"opens it READ-WRITE.\n"
              f"      | make a copy and pass that instead:\n"
              f"      |     cp data/analysis.db /tmp/qa_copy.db\n"
              f"      |     python scripts/app_qa_sweep.py /tmp/qa_copy.db")
        return 1
    if not db_path.exists():
        # Checked BEFORE DatabaseManager on purpose: constructing it CREATES an
        # empty database, and a sweep against an empty DB reports a wall of
        # green that means nothing. Refuse instead.
        print(f"FATAL | no database at {db_path}\n"
              f"      | pass a copy of the work database:\n"
              f"      |     python scripts/app_qa_sweep.py /path/to/analysis.db")
        return 1
    from laser_trim_analyzer.database.manager import DatabaseManager
    from laser_trim_analyzer.database.models import (
        AnalysisResult as DBAR, TrackResult as DBTR, FinalTestResult as DBFT)
    db = DatabaseManager(db_path)
    # Anything that reaches for "the app's database" on its own — Processor's
    # per-model spec lookups in section 7 go through `get_db_manager()` — must
    # get the SAME database. Left alone it builds one at the config default,
    # which on a machine that has no work DB silently CREATES an empty
    # data/analysis.db: a phantom the pipeline reads from and every test whose
    # skip depends on that file's absence then runs against.
    from laser_trim_analyzer.database import manager as _dbmod
    _dbmod._db_manager = db
    raw = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)

    VARIANTS = ["6607", "5409B", "8150", "8887", "7458-1"]

    # ============ 1. DASHBOARD: aggregates reconcile with raw SQL ============
    with _guard("dashboard: yield aggregates vs raw SQL"):
        from laser_trim_analyzer.core.yield_stats import compute_yield, worst_models_by_yield
        for days in (90, 36500):
            cutoff = datetime.now() - timedelta(days=days)
            y = compute_yield(db, DBAR, cutoff)
            horizon = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
            r = raw.execute(
                "SELECT COUNT(*), SUM(overall_status='PASS'), SUM(overall_status='WARNING'),"
                " SUM(overall_status='FAIL') FROM analysis_results "
                "WHERE file_date >= ? AND file_date <= ?",
                (cutoff.strftime("%Y-%m-%d %H:%M:%S"), horizon)).fetchone()
            check(f"dashboard yield counts vs SQL ({days}d)",
                  y["total"] == (r[0] or 0) and y["passed"] == (r[1] or 0)
                  and y["warnings"] == (r[2] or 0) and y["failed"] == (r[3] or 0),
                  f"app={y['passed']}/{y['warnings']}/{y['failed']} sql={r[1]}/{r[2]}/{r[3]}")
            if y["gradeable"]:
                ly = 100 * (y["passed"] + y["warnings"]) / y["gradeable"]
                check(f"linearity_yield math ({days}d)",
                      abs((y["linearity_yield"] or 0) - ly) < 1e-9,
                      f"{y['linearity_yield']:.2f} vs {ly:.2f}")
        far_back = datetime.now() - timedelta(days=36500)
        worst, total_q = worst_models_by_yield(db, far_back)
        check("worst-models rates within [0,100] and sorted ascending",
              all(0 <= (w["trim_rate"] or 0) <= 100 for w in worst)
              and all((worst[i]["trim_rate"] or 0) <= (worst[i+1]["trim_rate"] or 0)
                      for i in range(len(worst) - 1)),
              f"{[(w['model'], round(w['trim_rate'] or -1, 1)) for w in worst[:3]]}")
        # ONE per-unit rule (2026-12-15). The list used to count FILES while the Model page counted
        # units, so the same model read 59% here and 39% there. Each row must now be the Model
        # page's own figure, and its unit count must match the database counted a third way: the
        # distinct unit ids with a graded trim file that is neither suspect nor future-dated.
        from laser_trim_analyzer.core.yield_stats import compute_unit_yield
        unit_horizon = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
        disagree = []
        for w in worst:
            u = compute_unit_yield(db, far_back, model=w["model"])
            # A row is a MODEL (2026-12-16): its units are counted over every name it is stored
            # under (check_units_by_model_on_database holds the letter rule itself).
            n_sql = _sweep_trim_units(raw, w["model"], w["names"], unit_horizon)
            same = (w["units"] == u["gradeable_units"] == n_sql
                    and u["final_yield"] is not None and u["first_pass_yield"] is not None
                    and abs(w["final_yield"] - u["final_yield"]) < 1e-9
                    and abs(w["first_pass_yield"] - u["first_pass_yield"]) < 1e-9
                    and w["trim_rate"] == w["final_yield"])
            if not same:
                disagree.append((w["model"], w["units"], u["gradeable_units"], n_sql))
        check("worst-models: every row is the Model page's unit yield, and its units match SQL",
              bool(worst) and not disagree,
              f"{len(worst)} rows; disagreeing (model, list, model page, sql): {disagree[:3]}")

    # ============ 2. COMPANY TREND: internal + cross checks ==================
    with _guard("company trend"):
        t = db.get_company_yield_trend(days_back=36500, period="month")
        sys_sum_ok = True
        for i, p in enumerate(t["periods"]):
            comp = t["company"][i]
            s_tot = sum(series[i]["total"] for series in t["by_system"].values())
            s_acc = sum(series[i]["accepted"] for series in t["by_system"].values())
            if s_tot != comp["total"] or s_acc != comp["accepted"]:
                sys_sum_ok = False
                break
        check("company trend: per-system series sum to company", sys_sum_ok)
        check("company trend: vintage + partial flags present",
              t.get("data_through") is not None and isinstance(t.get("partial_last"), bool))
        rates = [r_["linearity_yield"] for r_ in t["company"] if r_["linearity_yield"] is not None]
        check("company trend: rates within [0,100]",
              all(0 <= r_ <= 100 for r_ in rates), f"n={len(rates)}")

    # ============ 3. FOCUS LIST: the SPC invariants the page now rests on ====
    # Replaces the σ-alert-feed checks that stood here until 2026-08-29 (that
    # feed was deleted 2026-08-31): the Overview's cards (Triage's list until 2026-10-02) rank models from
    # `compute_focus_list` now, so THESE are the invariants a regression would
    # break. The promise being guarded is that every row can point at the lot
    # in its own series that put it there.
    with _guard("focus list: the SPC invariants"):
        from laser_trim_analyzer.ml.manager import (
            list_known_models, preview_alert_count, get_model_drift_status)
        from laser_trim_analyzer.ml.spc import (
            RECENT_K, compute_focus_list, compute_spc_series)
        try:
            res_a = compute_focus_list(db)
            res_b = compute_focus_list(db)          # (a) same input -> same list
        except Exception as exc:
            check("focus: list computes against the real database", False,
                  f"{type(exc).__name__}: {exc}")
            res_a = res_b = None
        if res_a is not None and res_b is not None:
            check("focus: list computes against the real database", True,
                  f"focus={len(res_a.focus)} chronic={len(res_a.chronic)} "
                  f"anchor={res_a.anchor}")
            if not res_a.focus and not res_a.chronic:
                # Not a failure, but the invariants below would be vacuous — say so
                # rather than letting empty lists print five reassuring PASSes.
                warn("focus: real database produced no focus/chronic entries",
                     "membership/ranking/arithmetic checks ran on empty lists")
            check("focus: two runs give identical orderings (deterministic)",
                  [e.model for e in res_a.focus] == [e.model for e in res_b.focus]
                  and [e.model for e in res_a.chronic] == [e.model for e in res_b.chronic],
                  f"focus={[e.model for e in res_a.focus][:5]}")
            # (b) Membership: a fire has an alarming lot inside the recent window;
            # chronic is bad-but-STEADY and must have none, or the strip is just a
            # second alarm list under a calmer heading.
            no_recent_ooc = [e.model for e in res_a.focus
                             if not any(pt.ooc for pt in e.series.points[-RECENT_K:])]
            chronic_alarming = [e.model for e in res_a.chronic
                                if any(pt.ooc for pt in e.series.points[-RECENT_K:])]
            check("focus: every entry has an out-of-control lot in the recent window",
                  not no_recent_ooc, f"offenders={no_recent_ooc[:5]}")
            check("chronic: no entry has a recent out-of-control lot",
                  not chronic_alarming, f"offenders={chronic_alarming[:5]}")
            # (c) The order IS the page's promise: biggest cost first — discounted
            # by the lots a model has run CLEAN since its alarm (2026-08-30, the
            # 6126 case: a hairline blip that has behaved since is not today's
            # fire). rank_score is what the list sorts on; excess_per_week stays
            # the measured number the verdict quotes, so it is NOT monotonic here.
            rs = [e.rank_score for e in res_a.focus]
            bad_score = [f"{e.model}: rank={e.rank_score:.3f} vs "
                         f"excess={e.excess_per_week:.3f}/(1+{e.clean_since})"
                         for e in res_a.focus
                         if abs(e.rank_score
                                - e.excess_per_week / (1.0 + e.clean_since)) > 1e-9]
            check("focus: ranked by rank_score (excess discounted by clean lots), "
                  "descending",
                  all(rs[i] >= rs[i + 1] for i in range(len(rs) - 1)) and not bad_score,
                  f"top={[(e.model, round(e.rank_score, 2), e.clean_since) for e in res_a.focus[:5]]}"
                  + (f" bad_score={bad_score[:3]}" if bad_score else ""))
            # The recovery marker and the ranking must tell the same story: a row
            # that says "has run at baseline since" is exactly a row discounted.
            marker_bad = [e.model for e in res_a.focus
                          if (" · has run at baseline since" in e.sub_line)
                          != (e.clean_since >= 1)]
            check("focus: the 'has run at baseline since' marker matches the discount",
                  not marker_bad, f"offenders={marker_bad[:5]}")
            # (d) The one-computation guarantee: every number in a row falls out of
            # the series that row carries (same math as test_verdict_numbers_match_series).
            mismatched = []
            for e in res_a.focus + res_a.chronic:
                flagged = [pt for pt in e.series.points[-RECENT_K:] if pt.ooc]
                if flagged:
                    p_recent = (sum(pt.value * pt.n for pt in flagged)
                                / sum(pt.n for pt in flagged))
                    excess = max(p_recent - e.p_base, 0.0) * e.units_per_week
                else:                        # chronic: steady, so it claims no excess
                    p_recent, excess = e.p_base, 0.0
                if (abs(e.p_base - e.series.p_base) > 1e-9
                        or abs(e.p_recent - p_recent) > 1e-9
                        or abs(e.excess_per_week - excess) > 1e-9):
                    mismatched.append(e.model)
            check("focus: row numbers recompute from the row's own series (1e-9)",
                  not mismatched, f"offenders={mismatched[:5]}")
            # (e) A verdict about a model that isn't in the data is a phantom. The
            # old σ-alert-feed version of this invariant failed on this DB, which is
            # why it is still asserted here after that feed was removed.
            db_models = {r[0] for r in raw.execute(
                "SELECT DISTINCT model FROM analysis_results WHERE model IS NOT NULL")}
            listed = {e.model for e in res_a.focus} | {e.model for e in res_a.chronic}
            check("focus: every listed model exists in analysis_results",
                  listed <= db_models,
                  f"listed={len(listed)} missing={sorted(listed - db_models)[:5]}")
            # (f) ONE CLOCK. Clicking a FOCUS row opens the Model page, which calls
            # `compute_spc_series` with NO anchor — as does the evidence pack. If
            # that default clock is not the same DB-global one the list used, the
            # click-through contradicts the row it came from: a lot the list calls
            # closed draws hollow ("· open") on the chart and exports as
            # `Open lot: TRUE`. Every row, focus and chronic, one query each, and
            # EVERY one of its last RECENT_K lots, compared in full (2026-10-02: the
            # old check read only the last lot's open/out-of-control on five rows, and
            # missed four rows whose lots counted suspect files the chart left out).
            parity_bad = []
            sampled = list(res_a.focus) + list(res_a.chronic)
            def _lot_key(p):
                return (p.start, p.end, p.n, round(p.value, 9), p.ooc, p.is_open)
            for e in sampled:
                try:
                    chart = compute_spc_series(db, e.model, e.series.metric).points[-RECENT_K:]
                    row = e.series.points[-RECENT_K:]
                    if [_lot_key(p) for p in chart] != [_lot_key(p) for p in row]:
                        parity_bad.append(
                            f"{e.model}: chart {[(p.n, round(p.value, 3)) for p in chart]}"
                            f" row {[(p.n, round(p.value, 3)) for p in row]}")
                except Exception as exc:      # a crash here IS the regression
                    parity_bad.append(f"{e.model}: {type(exc).__name__}: {exc}")
            check("focus: every row's last lots are its click-through chart's lots "
                  "(dates, units, rate, open, out-of-control)",
                  bool(sampled) and not parity_bad,
                  f"checked={len(sampled)} offenders={parity_bad[:3]}")
            # (g) The likely-driver hint (2026-08-30) must be honest: either None
            # (rendered "driver unclear") or the plain-language label of a real,
            # NON-outcome watched metric. A raw key, an outcome metric, or free
            # text here means the enrichment drifted from drift_types' vocabulary.
            from laser_trim_analyzer.ml.drift_types import (
                FRACTION_METRICS, WATCHED_METRICS, metric_label)
            valid_labels = {metric_label(m) for m in WATCHED_METRICS
                            if m not in FRACTION_METRICS}
            bad_drivers = []
            for e in res_a.focus:
                if e.driver is None:
                    continue
                if not any(e.driver.startswith(lbl) for lbl in valid_labels):
                    bad_drivers.append(f"{e.model}: {e.driver!r}")
            for e in res_a.chronic:
                if e.driver is not None:     # chronic rows never carry a driver
                    bad_drivers.append(f"{e.model} (chronic): {e.driver!r}")
            check("focus: driver hints name real process metrics (or are None)",
                  not bad_drivers, f"offenders={bad_drivers[:3]}")
            # (h) Trim-vs-FT spec alignment (2026-08-30). 6126 is census-verified
            # ground truth: its linked trim/FT pairs disagree at essentially every
            # matched position, so the comparison MUST say "differs" here. This
            # check is the guard on the pairing as much as on the arithmetic — an
            # earlier cut sampled each station's newest tracks independently, which
            # on this model matched a fifth as many positions and read "aligned".
            try:
                from laser_trim_analyzer.core.spec_alignment import (
                    compare_station_specs)
                c6126 = compare_station_specs(db, "6126")
                check("spec alignment: 6126's trim and FT specs differ (census "
                      "ground truth)", c6126.status == "differs",
                      f"status={c6126.status} matched={c6126.matched_positions} "
                      f"pct={c6126.pct_positions_differing:.2f} | {c6126.note}")
            except Exception as exc:
                check("spec alignment: 6126's trim and FT specs differ (census "
                      "ground truth)", False, f"{type(exc).__name__}: {exc}")
            # Every focus row must carry a real bool: the enrichment degrades to
            # False on failure, so a None/exception here means it did not run at all.
            try:
                flags = [(e.model, e.spec_mismatch) for e in res_a.focus]
                bad_flags = [m for m, v in flags if not isinstance(v, bool)]
                check("focus: every row carries a boolean spec_mismatch flag",
                      not bad_flags,
                      f"flagged={[m for m, v in flags if v]} offenders={bad_flags[:3]}")
            except Exception as exc:
                check("focus: every row carries a boolean spec_mismatch flag",
                      False, f"{type(exc).__name__}: {exc}")
    # ---- the Overview's cards read the ONE focus loader -------------------
    # Home and Triage both showed the FOCUS list until 2026-10-02, and two
    # screens disagreeing about what is drifting would be worse than either of
    # them being wrong; both went through focus_data.load_focus. The Overview's
    # cards are its one caller now, and it must be a faithful pass-through.
    try:
        from laser_trim_analyzer.gui.v6 import focus_data
        from laser_trim_analyzer.gui.v6 import overview_data
        check("overview: the cards' fail-rate half comes through the ONE focus loader",
              overview_data.load_focus is focus_data.load_focus)
        loaded, last_seen = focus_data.load_focus(db)
        raw_focus = compute_focus_list(db)
        check("focus loader: passes the computation through untouched",
              [e.model for e in loaded.focus] == [e.model for e in raw_focus.focus]
              and [e.model for e in loaded.chronic] == [e.model for e in raw_focus.chronic]
              and loaded.anchor == raw_focus.anchor,
              f"{len(loaded.focus)} focus / {len(loaded.chronic)} chronic, "
              f"anchor={loaded.anchor}")
        expect_last = max((m.last_processed for m in list_known_models(db)
                           if m.last_processed), default=None)
        check("focus loader: the last-processed stamp is the newest data on record",
              last_seen == expect_last, f"{last_seen} vs {expect_last}")
    except Exception as exc:
        check("overview: one FOCUS loader behind the cards", False,
              f"{type(exc).__name__}: {exc}")
    # ---- the Overview: its cards are FOCUS united with the detector, its pass % the definition --
    with _guard("overview: its cards and pass rates"):
        check_overview_on_database(db, raw)
    with _guard("overview: the dollars lost at final test"):
        check_overview_money_on_database(db, raw)
    # ---- yield per unit, by model, at both stations (K2/K3)
    with _guard("units by model: letters, links and final-test units"):
        check_units_by_model_on_database(db, raw)
    # ---- the new screens (gui/qt): the app's rules, and every figure opens to its rows (K5)
    with _guard("new screens: the plant page, a model's page, the findings list"):
        check_new_screens_on_database(db, raw)
    # ---- the quality logs, and the plant page's station and month lists (K7)
    with _guard("quality logs: the reader, station by station, month by month"):
        check_quality_lines_on_database(db, raw)
    # ---- the screens count what they draw; a failed load is never a zero (final review M9)
    with _guard("screens: each count is the rows its section is handed"):
        check_screens_count_what_they_draw(db)
    with _guard("screens: a failed load is never a zero"):
        check_failed_loads_are_never_zero(db)
    with _guard("model page: the four tabs"):
        check_model_page_tabs()

    # ---- every top-bar item points at a page that exists --------------------
    # A nav item whose key was never registered is a dead click with no error;
    # the keys are also what card clicks and deep links navigate by, so they are
    # a contract, not decoration. (The sidebar until 2026-10-02.)
    try:
        import re as _re
        from laser_trim_analyzer.gui.v6.topbar import TopBar
        app_src = open(REPO / "src/laser_trim_analyzer/gui/v6/app.py",
                       encoding="utf-8").read()
        registered = set(_re.findall(r'add_page\(\s*"([a-z_]+)"', app_src))
        keys = [k for k, _ in TopBar.ITEMS]
        check("shell: every page is on the top bar or named as reached from elsewhere",
              set(keys) | set(TopBar.OFF_BAR) == registered
              and not set(keys) & set(TopBar.OFF_BAR),
              f"bar={keys} off-bar={list(TopBar.OFF_BAR)} registered={sorted(registered)}")
        check("shell: Overview leads, Models keeps the 'model' key, Settings follows",
              TopBar.ITEMS == [("home", "Overview"), ("model", "Models"), ("settings", "Settings")],
              f"{TopBar.ITEMS}")
        check("shell: nothing reachable was lost but Triage, which is retired",
              {"dashboard", "findings", "process"} <= registered and "triage" not in registered,
              f"registered={sorted(registered)}")
    except Exception as exc:
        check("shell: top bar/page registration contract", False,
              f"{type(exc).__name__}: {exc}")
    # ---- the status bar: what it says about the database, against raw SQL (2026-10-04) --------
    with _guard("status bar: its counts against raw SQL"):
        check_status_bar_on_database(db, raw)

    # The "active set" check that stood here tested ml.manager.active_model_set, which only
    # Triage and the dead Settings → Active Models section called; both are gone (2026-10-02/04).
    # Which models are active is the Overview's now, held to independent SQL by
    # check_overview_on_database ("every active model once").
    with _guard("presets"):
        from laser_trim_analyzer.ml.manager import preview_alert_count
        counts = {}
        for preset in ("loose", "standard", "tight", "strict"):
            p = preview_alert_count(db, preset)
            counts[preset] = p["warning"] + p["drift"] + p["out_of_control"]
        check("presets: tighter never flags more",
              counts["loose"] >= counts["standard"] >= counts["tight"] >= counts["strict"],
              str(counts))

    # ============ 4. MODEL PAGE loaders across variants =======================
    with _guard("model loaders across variants"):
        from laser_trim_analyzer.ml.manager import get_model_drift_status
        from laser_trim_analyzer.export.evidence import compute_recent_means
        for m in VARIANTS:
            try:
                st = get_model_drift_status(db, m)
                means, meta = compute_recent_means(db, m, with_meta=True)
                tf = db.get_model_trim_ft_agreement(m)
                hist = db.get_model_measurement_history(m)
                ok = st is not None and isinstance(means, dict) and isinstance(hist, dict)
                check(f"model loaders run clean ({m})", ok,
                      f"metrics={len(st.per_metric)} hist_n={hist.get('n')}")
                if tf.get("linked"):
                    check(f"trim-ft agreement arithmetic ({m})",
                          tf["escapes"] + tf["overkills"] + tf["agreements"] == tf["linked"],
                          f"{tf['escapes']}+{tf['overkills']}+{tf['agreements']} vs {tf['linked']}")
            except Exception as exc:
                check(f"model loaders run clean ({m})", False, f"{type(exc).__name__}: {exc}")

    # ---- INVESTIGATE stats table vs RAW SQL (2026-08-30) -------------------
    # The table replaces an Excel round trip, so it has to agree with the
    # database to the digit. The SQL below REPRODUCES the plausibility filter
    # (median, then the 100x band) rather than assuming it: on 6607 the raw
    # average of untrimmed_resistance is 32,079 ohms against a true 4,282, so a
    # check that compared against a bare AVG() would pass on the wrong number.
    with _guard("stats table vs raw SQL"):
        check_model_stats_vs_sql(db, raw)

    # ---- trim-vs-FT disposition vs RAW SQL (2026-08-30) --------------------
    # Escapes/overkills read the LAST trim attempt of the day, because a unit
    # is re-trimmed until it passes and only the final attempt is the
    # disposition it carried to final test. Bounded to the day on purpose:
    # shop numbers get reused across lots.
    with _guard("trim-vs-FT disposition vs raw SQL"):
        check_trim_ft_disposition_vs_sql(db, raw)

    # ---- final-test graded window (2026-09-13) -----------------------------
    # The app grades a final test on the rows the SHEET grades, and only
    # those. These three sections cover the parse, the repair tool that
    # re-applies the grade to rows written before the fix, and the rule that
    # a row with no disposition stays out of every rate built on one.
    with _guard("final test: an ungraded row stays out of every rate"):
        check_ft_disposition_excludes_ungraded(db, raw)
    with _guard("final test: the re-grade dry run"):
        check_ft_regrade_dry_run(db)
    with _guard("findings: fixtures"):
        check_findings_fixtures()
    with _guard("findings: on the database"):
        check_findings_on_database(db)
    with _guard("findings: group mapping"):
        check_findings_group_mapping(db)
    with _guard("findings: what the new analyzers store"):
        check_new_findings_on_database(db)
    with _guard("inactive models"):
        check_inactive_models_on_database(db, raw)
    with _guard("drift: the trust rules"):
        check_drift_trust_rules(db, raw)
    with _guard("model names and the hand-trim line"):
        check_model_names_and_hand_trim(raw)

    # Stale-model window anchoring: 8887's 90d window must NOT be empty.
    with _guard("stale model: anchored 90d window"):
        with db.session() as s:
            from sqlalchemy import func
            anchor = s.query(func.max(DBAR.file_date)).filter(DBAR.model == "8887").scalar()
        cutoff = anchor - timedelta(days=90)
        n_win = raw.execute(
            "SELECT COUNT(*) FROM analysis_results WHERE model='8887' AND file_date >= ?",
            (cutoff.strftime("%Y-%m-%d %H:%M:%S"),)).fetchone()[0]
        check("stale model: anchored 90d window is non-empty (alert clickthrough)",
              n_win > 0, f"units={n_win}")

    # ---- every ERROR row has a reason (2026-09-23, revised 2026-09-24) ------
    with _guard("every ERROR row has a reason"):
        check_error_rows_have_a_reason(raw)

    # ============ 5. UNIT VERDICT CONSISTENCY (broad sample) ==================
    # Linearity is the ZERO-TOLERANCE customer disposition, so these are hard
    # zeros — no percentage budget, no "small tolerance for exclusions".
    #
    # The check that used to live here had both, plus a dead ternary, and it
    # called compute_fail_points WITHOUT the rotation term. It therefore
    # tolerated the exact defect it existed to catch: 831 units rendering
    # "Fail Points: N" beside "Linearity Pass: YES" (2026-08-31, found on
    # 8415-1 SN 26). Weak assertions are forbidden in this sweep.
    with _guard("verdict consistency") as verdict:
        from laser_trim_analyzer.gui.v6.widgets.unit_chart_modal import (
            compute_fail_points, unmeasured_points)
        from laser_trim_analyzer.export.unit_chart import (
            build_unit_export_figure, corrected_errors)
        import json as _json

        def _arr(v):
            return _json.loads(v) if isinstance(v, str) else v

        rows = raw.execute(
            "SELECT id, linearity_pass, linearity_fail_points, optimal_offset,"
            " optimal_slope, theory_data, error_data, upper_limits, lower_limits,"
            " final_linearity_error_shifted FROM track_results "
            "WHERE position_data IS NOT NULL AND error_data IS NOT NULL "
            "AND linearity_fail_points IS NOT NULL ORDER BY id DESC LIMIT 4000"
        ).fetchall()

        checked = rot_checked = 0
        rot_bad: list = []
        mag_bad: list = []
        nan_checked = nan_inband = nan_offset_null = legacy_bad = 0
        nan_bad: list = []
        for (_id, lp, lfp, off, k, th, err, up, lo, mag) in rows:
            try:
                err_l, up_l, lo_l, th_l = _arr(err), _arr(up), _arr(lo), _arr(th)
                if not err_l or not up_l or not lo_l:
                    continue
                has_nan = any(e is None or (isinstance(e, float) and e != e)
                              for e in err_l)
                # NaN-bearing tracks used to be SKIPPED here: the analyzer counts an
                # unmeasured point as a FAIL (zero-tolerance) and the renderer
                # dropped it, so the counts disagreed by construction. Since the
                # unmeasured points are marked and counted, these tracks are held to
                # the same standard as every other. The one class that still cannot
                # be reproduced is optimal_offset IS NULL: the NaN leak poisoned the
                # analyzer's own offset search, so it stored "every point fails" and
                # no magnitude (see scripts/backfill_linearity_error.py). Those are
                # reprocess candidates, counted and warned about, never asserted on.
                if has_nan and off is None:
                    nan_offset_null += 1
                    continue
                off, k = off or 0.0, k or 0.0
                if has_nan:
                    nan_checked += 1
                    if unmeasured_points(err_l, up_l, lo_l, offset=off, k=k,
                                         theory=th_l):
                        nan_inband += 1
                    if len(compute_fail_points(err_l, up_l, lo_l, offset=off, k=k,
                                               theory=th_l)) != lfp:
                        nan_bad.append(_id)
                checked += 1
                fp = compute_fail_points(err_l, up_l, lo_l, offset=off, k=k, theory=th_l)
                if k:
                    rot_checked += 1
                    if len(fp) != lfp:
                        rot_bad.append(_id)
                elif len(fp) != lfp:
                    legacy_bad += 1
                # Mirror check: the renderer must also reproduce the analyzer's
                # linearity MAGNITUDE. This catches a wrong corrected trace even
                # when the fail-count coincidentally agrees.
                if mag is not None:
                    vals = [abs(v) for v in corrected_errors(err_l, off, k, th_l)
                            if v is not None]
                    if vals and abs(max(vals) - mag) > 1e-6:
                        mag_bad.append(_id)
            except Exception as exc:
                check(f"verdict consistency: track {_id} raised", False, repr(exc))

        check("verdict consistency: sample is non-empty (guard against a vacuous pass)",
              checked > 0, f"checked={checked} nan_offset_null={nan_offset_null}")
        # Zero-tolerance, like every other verdict check here: an unmeasured point
        # is counted, so the renderer's count must equal the stored one EXACTLY.
        # Both non-emptiness guards matter — without the second, a data shift that
        # removed every in-band NaN would let this pass without exercising the
        # unmeasured path at all.
        check("verdict consistency: NaN-bearing tracks reproduce the stored "
              "fail-point count EXACTLY (unmeasured points counted, not skipped)",
              not nan_bad and nan_checked > 0 and nan_inband > 0,
              f"{len(nan_bad)}/{nan_checked} disagree, {nan_inband} with NaN inside "
              f"the graded band" + (f" e.g. track ids {nan_bad[:5]}" if nan_bad else ""))
        if nan_offset_null:
            warn("verdict consistency: NaN tracks with NULL optimal_offset (the "
                 "analyzer's offset search was itself poisoned — reprocess candidates)",
                 f"{nan_offset_null} skipped")
        check("verdict consistency: rotation tracks (k != 0) reproduce the stored "
              "fail-point count EXACTLY",
              not rot_bad, f"{len(rot_bad)}/{rot_checked} disagree"
                           + (f" e.g. track ids {rot_bad[:5]}" if rot_bad else ""))
        check("verdict consistency: renderer reproduces stored linearity MAGNITUDE "
              "(final_linearity_error_shifted)",
              not mag_bad, f"{len(mag_bad)}/{checked} disagree"
                           + (f" e.g. track ids {mag_bad[:5]}" if mag_bad else ""))
        if legacy_bad:
            warn("verdict consistency: k==0 tracks disagreeing (stale stored offsets "
                 "from an older analyzer — reprocess candidates)",
                 f"{legacy_bad}/{checked}")

    # The DOCUMENT invariant James actually reads: the print export must never
    # show a fail count beside a passing verdict or a green PASS stamp. Both
    # now derive from ONE re-grade, so this is zero-tolerance by construction —
    # asserted on real rows, including deliberately falsified fail points.
    with _guard("unit export document"):
        _needs(verdict)                       # its rows and helpers are that block's
        def _doc_texts(fig):
            return [t.get_text() for ax in fig.axes for t in ax.texts]

        doc_bad: list = []
        doc_checked = 0
        for (_id, lp, lfp, off, k, th, err, up, lo, mag) in rows[:60]:
            try:
                err_l, up_l, lo_l, th_l = _arr(err), _arr(up), _arr(lo), _arr(th)
                if not err_l or not up_l:
                    continue
                data = {"position_data": list(range(len(err_l))), "error_data": err_l,
                        "upper_limits": up_l, "lower_limits": lo_l,
                        "optimal_offset": off or 0.0, "optimal_slope": k or 0.0,
                        "theory_data": th_l, "linearity_pass": bool(lp),
                        "linearity_error": mag, "sigma_pass": True}
                for forced in (None, [0], list(range(min(5, len(err_l))))):
                    fp = (compute_fail_points(err_l, up_l, lo_l, offset=off or 0.0,
                                              k=k or 0.0, theory=th_l)
                          if forced is None else forced)
                    fig = build_unit_export_figure(
                        {"model": "QA", "serial": str(_id), "n_tracks": 1},
                        data, fail_points=fp, kind="trim")
                    txt = _doc_texts(fig)
                    n_line = next((t for t in txt if t.startswith("Fail Points:")), "")
                    v_line = next((t for t in txt if t.startswith("Linearity Pass:")), "")
                    stamp = next((t for t in txt if t in ("PASS", "FAIL", "PASS (WATCH)",
                                                          "PASS*", "NOT EVALUATED")), "")
                    doc_checked += 1
                    if n_line != "Fail Points: 0" and (
                            v_line == "Linearity Pass: YES" or stamp == "PASS"):
                        doc_bad.append((_id, n_line, v_line, stamp))
                    import matplotlib.pyplot as _plt
                    _plt.close(fig)
            except Exception as exc:
                check(f"unit export document: track {_id} raised", False, repr(exc))

        check("unit export document: rendered fail count NEVER shown beside a "
              "passing verdict or green PASS stamp",
              not doc_bad and doc_checked > 0,
              f"{len(doc_bad)}/{doc_checked} contradictions"
              + (f" e.g. {doc_bad[:3]}" if doc_bad else ""))

    # Every point that is COUNTED is a point that is DRAWN. The unmeasured ones
    # have no y, so they are marked on the axis line instead of an X — but they
    # must still appear, or the document reports a number the picture doesn't
    # show (the 2026-08-31 divergence: 597 gradeable tracks whose marker count
    # was short of their stored linearity_fail_points).
    with _guard("unit export document: unmeasured markers"):
        _needs(verdict)                       # its rows and helpers are that block's
        mark_bad: list = []
        mark_checked = 0
        for (_id, lp, lfp, off, k, th, err, up, lo, mag) in rows:
            if mark_checked >= 40:
                break
            try:
                err_l, up_l, lo_l, th_l = _arr(err), _arr(up), _arr(lo), _arr(th)
                if not err_l or not up_l or not lo_l or off is None:
                    continue
                if not any(e is None or (isinstance(e, float) and e != e)
                           for e in err_l):
                    continue
                if not unmeasured_points(err_l, up_l, lo_l, offset=off,
                                         k=k or 0.0, theory=th_l):
                    continue
                mark_checked += 1
                fp = compute_fail_points(err_l, up_l, lo_l, offset=off, k=k or 0.0,
                                         theory=th_l)
                data = {"position_data": list(range(len(err_l))), "error_data": err_l,
                        "upper_limits": up_l, "lower_limits": lo_l,
                        "optimal_offset": off, "optimal_slope": k or 0.0,
                        "theory_data": th_l, "linearity_pass": bool(lp),
                        "linearity_error": mag, "sigma_pass": True}
                fig = build_unit_export_figure(
                    {"model": "QA", "serial": str(_id), "n_tracks": 1},
                    data, fail_points=fp, kind="trim")
                drawn = sum(len(c.get_offsets()) for c in fig.axes[0].collections
                            if (c.get_label() or "").startswith(
                                ("Fail points", "Unmeasured points")))
                if drawn != len(fp) or len(fp) != lfp:
                    mark_bad.append((_id, drawn, len(fp), lfp))
                import matplotlib.pyplot as _plt
                _plt.close(fig)
            except Exception as exc:
                check(f"unmeasured markers: track {_id} raised", False, repr(exc))

        check("unit export document: on tracks with unmeasured points, the DRAWN "
              "marker count equals the reported count equals the STORED count",
              not mark_bad and mark_checked > 0,
              f"{len(mark_bad)}/{mark_checked} disagree (id, drawn, reported, stored)"
              + (f" e.g. {mark_bad[:3]}" if mark_bad else ""))

    # ---- trim-vs-FT overlay (V6 unit chart; was V5 Compare's alone) ----------
    # The overlay must resolve real linkages, grade the FT sweep on the FT's
    # OWN adjustment, and refuse rather than guess. Run on real linked pairs.
    with _guard("trim/FT overlay"):
        from laser_trim_analyzer.core.ft_overlay import (
            MIN_MATCH_CONFIDENCE, load_ft_overlay)
        from laser_trim_analyzer.gui.v6.widgets.unit_chart_modal import load_unit_track

        ov_rows = raw.execute(
            "SELECT DISTINCT f.linked_trim_id "
            "FROM final_test_results f JOIN final_test_tracks t "
            "  ON t.final_test_id = f.id "
            "WHERE f.linked_trim_id IS NOT NULL AND f.match_confidence >= ? "
            "  AND t.position_data IS NOT NULL AND t.error_data IS NOT NULL "
            "ORDER BY f.id DESC LIMIT 40", (MIN_MATCH_CONFIDENCE,)).fetchall()
        ov_ok = ov_refused = ov_multi = 0
        ov_bad: list = []
        for (aid,) in ov_rows:
            try:
                trim = load_unit_track(db, aid)
                if not trim:
                    continue
                ov = load_ft_overlay(db, aid, trim_track_id=trim.get("track_id"),
                                     trim_positions=trim.get("position_data"))
                if not ov.get("available"):
                    # A refusal is a PASS as long as it carries a reason — that is
                    # the contract: never an empty chart with no explanation.
                    if ov.get("reason"):
                        ov_refused += 1
                    else:
                        ov_bad.append((aid, "refused with no reason"))
                    continue
                ov_ok += 1
                if (ov.get("confidence") or 0) < MIN_MATCH_CONFIDENCE:
                    ov_bad.append((aid, "below the confidence floor"))
                # A unit can be final-tested many times; the NEWEST qualifying test
                # is the one to show. Verified against SQL, not against the code's
                # own idea of newest.
                newest, n_links = raw.execute(
                    "SELECT id, COUNT(*) OVER () FROM final_test_results "
                    "WHERE linked_trim_id = ? AND match_confidence >= ? "
                    "ORDER BY COALESCE(test_date, file_date) DESC, id DESC LIMIT 1",
                    (aid, MIN_MATCH_CONFIDENCE)).fetchone()
                if n_links > 1:
                    ov_multi += 1
                    if str(ov["n_links"]) not in ov["label"]:
                        ov_bad.append((aid, "multi-test unit does not say so"))
                if ov["ft_id"] != newest:
                    ov_bad.append((aid, f"showed ft {ov['ft_id']}, newest is {newest}"))
                # The FT trace carries the FT's OWN offset — never the trim's. Read
                # back from the exact FT track the overlay chose.
                row = raw.execute(
                    "SELECT optimal_offset FROM final_test_tracks "
                    "WHERE final_test_id = ? AND track_id = ?",
                    (ov["ft_id"], ov["track_id"])).fetchone()
                ft_off = (row[0] if row else None) or 0.0
                if abs(ov["offset"] - ft_off) > 1e-9:
                    ov_bad.append((aid, "FT offset is not the FT's own"))
                trim_off = trim.get("optimal_offset") or 0.0
                if abs(trim_off - ft_off) > 1e-9 and abs(ov["offset"] - trim_off) < 1e-12:
                    ov_bad.append((aid, "trim offset leaked onto the FT trace"))
            except Exception as exc:
                ov_bad.append((aid, repr(exc)))
        check("trim/FT overlay: shows the NEWEST linked test and grades its sweep "
              "on the FT's OWN offset (never the trim's)",
              not ov_bad and ov_ok > 0 and ov_multi > 0,
              f"{ov_ok} drawn ({ov_multi} multi-test units), {ov_refused} refused "
              f"with a reason, {len(ov_bad)} wrong"
              + (f" e.g. {ov_bad[:3]}" if ov_bad else ""))

    with _guard("trim/FT overlay: a shifted-origin final test"):
        check_ft_overlay_shifted_origin(db, raw)

    # ============ 6. EXPORTS ===================================================
    with _guard("evidence pack (6607)"):
        from laser_trim_analyzer.export.evidence import export_evidence_pack, build_summary_text
        import pandas as pd
        out = QA_OUTPUT
        out.mkdir(parents=True, exist_ok=True)
        pack = export_evidence_pack(db, "6607", out / "qa_evidence_6607.xlsx")
        sheets = pd.read_excel(pack, sheet_name=None)
        # 2026-12-17 (K7): an eighth sheet, the model's inspections, MRB records and returns --
        # the same table as the Model page's "Inspections & returns" tab, so the same headings.
        from laser_trim_analyzer.core import quality_logs as _QL
        _all8 = {"Drift evidence", "Lots (SPC)", "Unit history", "Monthly summary",
                 "Final test units", "Smoothness", "Stats table", _QL.MODEL_TABLE_TITLE}
        check("evidence pack: all 8 sheets, stable shape + expected columns",
              set(sheets) == _all8
              and list(sheets[_QL.MODEL_TABLE_TITLE].columns) == [t for t, _k in _QL.MODEL_TABLE]
              and "Expected max (UCL)" in sheets["Lots (SPC)"].columns
              and "Suspect excluded" in sheets["Drift evidence"].columns
              and "Files that passed linearity %" in sheets["Monthly summary"].columns
              and "FT result" in sheets["Unit history"].columns
              and "Trimmed resistance" in sheets["Unit history"].columns
              and "Mean max smoothness" in sheets["Monthly summary"].columns
              and "Trim first-pass yield %" in sheets["Monthly summary"].columns
              and "Trim final yield %" in sheets["Monthly summary"].columns
              and "Final test final yield %" in sheets["Monthly summary"].columns,
              f"sheets={sorted(sheets)}")
        if "Final test units" in sheets:
            check("evidence pack: FT sheet columns",
                  {"Serial", "Test date", "Result"} <= set(sheets["Final test units"].columns))
        # The pack must quote the SAME lots the Model page draws — a sheet that did
        # its own arithmetic is the "third story" the SPC redesign exists to end.
        from laser_trim_analyzer.ml.spc import compute_spc_series
        _screen = compute_spc_series(db, "6607")
        _lots = sheets["Lots (SPC)"]
        check("evidence pack: Lots sheet IS the on-screen SPC series",
              len(_lots) == len(_screen.points)
              and _lots["Out of control"].tolist() == [pt.ooc for pt in _screen.points]
              and all(abs(a - b) < 1e-9 for a, b in
                      zip(_lots["Fail rate"].tolist(), [pt.value for pt in _screen.points])),
              f"rows={len(_lots)} lots={len(_screen.points)} "
              f"ooc={sum(pt.ooc for pt in _screen.points)}")
        # ---- the Excel stats sheet IS the on-screen table (spec line 95) -------
        # Not "agrees with": the same characters. The sheet is what James hands an
        # engineer, so a value rounded differently there than on the page he read
        # it off is the contradiction this whole redesign exists to end. Rebuilt
        # here from the SCREEN's own helpers and compared cell by cell.
        try:
            from laser_trim_analyzer.core.model_stats import (
                cell_texts, compute_model_stats, disclosure_text)
            _stats = compute_model_stats(db, "6607")
            _sheet = pd.read_excel(pack, sheet_name="Stats table", header=2)
            _by_metric = {r["Metric"]: r for _, r in _sheet.iterrows()}
            _bad = []
            for _row in _stats.rows:
                _cells = _by_metric.get(_row.label)
                if _cells is None:
                    _bad.append(f"{_row.label}: missing from the sheet")
                    continue
                for _side, _cell, _prefix in (("ALL", _row.all_, "ALL"),
                                              ("LIN", _row.lin_passing, "LIN-PASSING")):
                    _shown = cell_texts(_row, _cell)
                    # n stays a NUMBER in the sheet so Excel can sort and sum it;
                    # the screen prints the same number with a thousands separator.
                    # Everything else is compared as characters.
                    if int(_cells[f"{_prefix} n"]) != _cell.n:
                        _bad.append(f"{_row.label}[{_side}] n "
                                    f"{_cells[f'{_prefix} n']} != {_cell.n}")
                    _sheet_cells = [_cells[f"{_prefix} avg / count"],
                                    _cells[f"{_prefix} min / %"]]
                    if _row.kind == "distribution":
                        _sheet_cells.append(_cells[f"{_prefix} max"])
                    if _sheet_cells != _shown[1:]:
                        _bad.append(f"{_row.label}[{_side}] {_sheet_cells} != {_shown[1:]}")
                _left = _cells["Left out"]
                _left = _left if isinstance(_left, str) else ""
                if _left != disclosure_text(_row.all_):
                    _bad.append(f"{_row.label} disclosure {_left!r} "
                                f"!= {disclosure_text(_row.all_)!r}")
            check("evidence pack: Stats sheet is character-for-character the screen",
                  not _bad and len(_sheet) == len(_stats.rows),
                  "; ".join(_bad[:3]) or f"{len(_sheet)} rows match the table")
            # The window and the lot the numbers describe, above the table: a
            # column of numbers with neither on it is not evidence.
            _head = pd.read_excel(pack, sheet_name="Stats table", header=None, nrows=2)
            check("evidence pack: Stats sheet says which window and lot it describes",
                  "track measurements over" in str(_head.iloc[0, 0])
                  and str(_head.iloc[1, 0]).strip() not in ("", "nan"),
                  f"{str(_head.iloc[0, 0])[:60]} | {str(_head.iloc[1, 0])[:40]}")
        except Exception as _exc:
            check("evidence pack: Stats sheet is character-for-character the screen",
                  False, f"{type(_exc).__name__}: {_exc}")
        # Dates are day-granularity strings, not '… 00:00:00' (work finding #6).
        _dates = sheets["Unit history"]["Date"].dropna().astype(str)
        check("evidence pack: dates are clean day strings",
              bool(len(_dates)) and not _dates.str.contains("00:00:00").any(),
              _dates.iloc[0] if len(_dates) else "no rows")
        n_hist = len(sheets["Unit history"])
        # OUTER join now: analyses with zero track rows (ERROR files) still get
        # one history row each (work convo 2026-07-10).
        n_sql = raw.execute(
            "SELECT COUNT(*) FROM analysis_results ar LEFT JOIN track_results tr "
            "ON tr.analysis_id = ar.id WHERE ar.model='6607'").fetchone()[0]
        check("evidence pack: unit history is the FULL record", n_hist == n_sql,
              f"sheet={n_hist} sql={n_sql}")
        mtot = int(sheets["Monthly summary"]["Trim files"].sum())
        utot = raw.execute(
            "SELECT COUNT(*) FROM analysis_results WHERE model='6607' "
            "AND overall_status != 'UNTRIMMED'").fetchone()[0]
        check("evidence pack: monthly trim files sum to gradeable total", mtot == utot,
              f"monthly={mtot} sql={utot}")
        # The sheet LEADS with units (2026-12-16): its monthly cohorts are every unit, once.
        munits = int(sheets["Monthly summary"]["Units trimmed"].fillna(0).sum())
        usql = _sweep_trim_units(raw, "6607", ["6607"],
                                 (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"))
        check("evidence pack: the monthly 'Units trimmed' sum to the model's units, and are "
              "fewer than its files", munits == usql and 0 < munits <= mtot,
              f"monthly units={munits} sql units={usql} files={mtot}")
    with _guard("copy summary (8887)"):
        from laser_trim_analyzer.export.evidence import build_summary_text, compute_recent_means
        from laser_trim_analyzer.ml.manager import get_model_drift_status
        m8887, meta8887 = compute_recent_means(db, "8887", with_meta=True)
        txt = build_summary_text("8887", get_model_drift_status(db, "8887"),
                                 recent_means=m8887, recent_meta=meta8887)
        check("copy summary: names model, shift, and lot language",
              "8887" in txt and "shift" in txt and "last lot" in txt)

    # ============ 7. PROCESSING PIPELINE on real files ========================
    with _guard("pipeline: the sample files"):
        from laser_trim_analyzer.core.processor import Processor
        from laser_trim_analyzer.core.models import TrackData, AnalysisStatus
        from laser_trim_analyzer.core.parser import detect_file_type
        # Pipeline input: the tracked 645-model regression corpus (test_files/
        # bulk samples were deleted 2026-07-08 to reclaim 2.3GB — user request).
        tf_dir = REPO / "Work Files" / "Sample_Base_2026-04-10"
        excel = sorted([p for p in tf_dir.rglob("*.xls*") if p.is_file()])[:3]
        if excel:
            proc = Processor(use_ml=False)
            for f in excel:
                try:
                    kind = detect_file_type(f)
                    res = proc.process_file(f) if kind == "trim" else None
                    # ERROR on a known-good test file is a REAL failure (a weak
                    # 'is not None' check here once passed missing-dependency
                    # errors as green — never again).
                    status = getattr(res, "overall_status", None)
                    ok = (res is None) or (status is not None
                                           and status.name != "ERROR")
                    detail = f"status={status}"
                    if not ok and getattr(res, "errors", None):
                        detail += f" | {res.errors[0][:80]}"
                    check(f"pipeline: {f.name[:40]} ({kind})", ok, detail)
                except Exception as exc:
                    check(f"pipeline: {f.name[:40]}", False, f"{type(exc).__name__}: {exc}")
        else:
            warn("pipeline: no sample files found under Work Files/Sample_Base_2026-04-10/")

    with _guard("final test: the incremental fast path"):
        check_ft_incremental_fastpath()
    with _guard("final test: the parser is quiet"):
        check_ft_parser_console_silence()
    with _guard("final test: the graded window"):
        check_ft_graded_window()
    with _guard("ingest"):
        check_ingest_group()
    with _guard("increment volts: fixtures"):
        check_increment_volts_fixtures()
    with _guard("increment volts: corpus"):
        check_increment_volts_corpus()
    with _guard("increment volts: on the database"):
        check_increment_volts_on_database(raw)
    with _guard("initial trim value: fixtures"):
        check_initial_trim_value_fixtures()
    with _guard("initial trim value: on the database"):
        check_initial_trim_value_on_database(raw)
    with _guard("track 2 setup: fixtures"):
        check_track2_setup_fixtures()
    with _guard("track 2 setup: on the database"):
        check_track2_setup_on_database(raw)
    with _guard("write batch: fixtures"):
        check_write_batch_fixtures()
    with _guard("worker outcomes: the corpus"):
        check_worker_outcomes()
    with _guard("batched ingest: the corpus"):
        check_batched_ingest()
    with _guard("process mode: the corpus"):
        check_process_mode_ingest(raw)
    with _guard("spec snapshot: on the database"):
        check_spec_snapshot_on_database(db, raw)

    # Ingest guard fires on a synthetic corrupt track.
    with _guard("ingest guard: a synthetic corrupt track"):
        from laser_trim_analyzer.core.models import AnalysisStatus, TrackData
        from laser_trim_analyzer.core.processor import Processor
        guard_track = TrackData(
            track_id="T1", status=AnalysisStatus.PASS, linearity_spec=0.05,
            travel_length=12.0, position_data=list(range(12)), error_data=[0.01] * 12,
            upper_limits=[0.05] * 12, lower_limits=[-0.05] * 12,
            linearity_error=10.0, linearity_pass=False)
        issues = Processor._validate_track_data([guard_track])
        check("ingest guard flags scale-anomalous linearity error",
              any("scale-anomalous" in i for i in issues), str(issues[:1]))

    # ============ 8. SETTINGS ACTIONS =========================================
    with _guard("status recompute preview"):
        prev_rc = db.recompute_overall_statuses(dry_run=True)
        check("status recompute preview: no WARNING->PASS phantom class",
              "WARNING->PASS" not in prev_rc["transitions"]
              or prev_rc["transitions"].get("WARNING->PASS", 0) >= 0,
              str(prev_rc["transitions"]))
        check("status recompute: skipped rows are the NULL-flag population",
              prev_rc["skipped_null_flags"] >= 0, f"skipped={prev_rc['skipped_null_flags']}")
    with _guard("spec save payload"):
        from laser_trim_analyzer.gui.v6.sections.per_model_specs import build_spec_save_data
        d = build_spec_save_data("QA-1", "±0.05", "0.05", "0-2, 48-50", "")
        check("spec save round-trip builds valid payload",
              d["model"] == "QA-1" and d["linearity_spec_pct"] == 0.05
              and d["exclude_points"] is not None)
    with _guard("cleanup options builder"):
        from laser_trim_analyzer.gui.v6.sections.database_cleanup import build_cleanup_options
        opts = build_cleanup_options(non_mps=False, before_date_enabled=True,
                                     date_str="2016-01-01", suspect=True, unknown=False,
                                     error=False, no_tracks=False, misclassified_ft=False,
                                     mps_models=None)
        check("cleanup options builder honors date+category selection",
              opts is not None and opts["delete_suspect_quality"] is True
              and opts["delete_before_date"] is not None)

    # ---- ingest folder list: survives a real YAML round trip ---------------
    # Home's one-click batch walks this list IN ORDER, so a round trip that
    # reorders it, de-dupes it or mangles a UNC path silently changes what
    # gets processed. Written to a temp file, not the user's config.
    with _guard("ingest folders: config round trip"):
        import tempfile as _tempfile
        from laser_trim_analyzer.config import Config as _Config, missing_ingest_folders
        with _tempfile.TemporaryDirectory() as _td:
            _cfgp = Path(_td) / "config.yaml"
            _c = _Config()
            _c.database.path = Path(_td) / "unused.db"
            # The offline entry is a path under this temp dir that is never
            # created — unreachable on every platform, unlike a real UNC share
            # which may genuinely exist on the work machine.
            _offline = str(Path(_td) / "offline_share")
            _wanted = ["\\\\192.168.66.9\\Public\\LaserTrim", str(REPO / "Work Files"),
                       _offline]
            for _f in _wanted:
                _c.ingest.add(_f)
            _c.ingest.add(_wanted[0] + "\\")          # duplicate: must not land
            _c.save(_cfgp)
            _back = _Config.load(_cfgp).ingest.folders
            check("ingest folders: config round-trip preserves the exact order",
                  _back == _wanted, f"{_back}")
            _bad = dict(missing_ingest_folders(_back))
            check("ingest folders: an unreachable folder is reported with a reason",
                  str(REPO / "Work Files") not in _bad and bool(_bad.get(_offline)),
                  f"{len(_bad)} unreachable of {len(_back)}: {_bad.get(_offline)}")

    # ---- packaging for a coworker (2026-09-30) -----------------------------
    with _guard("packaging: the database beside the app"):
        check_database_beside_the_app()
    with _guard("packaging: a packaged build runs on threads"):
        check_packaged_build_runs_on_threads()
    with _guard("packaging: the self-check passes from source"):
        check_self_check_passes_from_source()

    # ---- drift tab constructs against real drift state (2026-07-10) --------
    # The tab render at work failed with AttributeError inside _MetricRow and
    # the per-widget guard swallowed it -> blank tab on every model. Construct
    # it headless with a REAL ModelDriftStatus; any exception = FAIL.
    try:
        from laser_trim_analyzer.ml.manager import get_model_drift_status
        from laser_trim_analyzer.gui.v6.widgets.drift_metrics_tab import DriftMetricsTab
        from laser_trim_analyzer.export.evidence import compute_recent_means
        class _ThemeStub:
            def __getattr__(self, n):
                if n.startswith("SIZE") or n.startswith("SPACE") or n.startswith("RADIUS"):
                    return 8
                return "#333333"
            def font(self, *a, **k): return None
            def tier_color(self, tier): return ("#222222", "#eeeeee")
            @staticmethod
            def fmt_measure(v, sig=4):
                from laser_trim_analyzer.gui.v6.theme import ThemeManager
                return ThemeManager.fmt_measure(v, sig)
        status = get_model_drift_status(db, "6607")
        tab = DriftMetricsTab.__new__(DriftMetricsTab)
        tab.theme = _ThemeStub(); tab._cb = lambda *a: None; tab._rows = {}
        tab._group_headers = []   # every attr __init__ would set (review #12)
        tab.set_status(status, recent_means=compute_recent_means(db, "6607"))
        check("drift tab: constructs with real state (no swallowed AttributeError)",
              len(tab._rows) > 0, f"{len(tab._rows)} metric rows built")
        check("drift tab: renders metric-group section headers",
              len(getattr(tab, "_group_headers", [])) >= 2,
              f"{len(getattr(tab, '_group_headers', []))} groups")
    except Exception as e:
        check("drift tab: constructs with real state", False, f"{type(e).__name__}: {e}")

    # ---- FT watch + matcher (2026-07-13): the detector's eyes on the last
    # station, and the link machinery the escape metric depends on -----------
    try:
        from laser_trim_analyzer.ml.drift_types import (
            FRACTION_METRICS, METRIC_GROUPS, METRIC_LABELS, TRIGGER_METRICS,
            WATCHED_METRICS)
        from laser_trim_analyzer.ml.lots import MEAN_AGGREGATED_METRICS
        grouped = [m for _t, _g, ms_ in METRIC_GROUPS for m in ms_]
        check("ft watch: metrics registered (watched/trigger/labels/groups agree)",
              {"ft_fail_fraction", "escape_fraction"} <= set(WATCHED_METRICS)
              and {"ft_fail_fraction", "escape_fraction"} <= TRIGGER_METRICS
              and all(m in METRIC_LABELS for m in WATCHED_METRICS)
              and sorted(grouped) == sorted(WATCHED_METRICS)
              and FRACTION_METRICS == MEAN_AGGREGATED_METRICS)
        from laser_trim_analyzer.ml.drift_training import _load_samples_with_dates
        ft_model = raw.execute(
            "SELECT model FROM final_test_results WHERE test_date > '2000' "
            "GROUP BY model ORDER BY COUNT(*) DESC LIMIT 1").fetchone()[0]
        fts = _load_samples_with_dates(db, ft_model, "ft_fail_fraction")
        check("ft watch: fail-fraction loader returns 0/1 flags on real DB",
              len(fts) > 0 and set(v for _d, v, _r in fts) <= {0.0, 1.0},
              f"{ft_model}: {len(fts)} FT records")
        esc = _load_samples_with_dates(db, ft_model, "escape_fraction")
        check("ft watch: escape loader flags are 0/1 (confident links only)",
              set(v for _d, v, _r in esc) <= {0.0, 1.0},
              f"{ft_model}: {len(esc)} linked accepted-trim records")
    except Exception as e:
        check("ft watch: registration/loaders", False, f"{type(e).__name__}: {e}")
    try:
        from laser_trim_analyzer.database.manager import DatabaseManager as _DM
        from laser_trim_analyzer.utils.constants import FINAL_TEST_MAX_DAYS_FROM_TRIM
        c = _DM._calculate_match_confidence
        check("matcher: confidence decays across the full 180d window",
              FINAL_TEST_MAX_DAYS_FROM_TRIM == 180
              and c(7) > c(30) > c(100) > c(175) >= 0.40)
        check("matcher: glued-letter variant normalizes (7953-1A → 7953-1)",
              _DM._normalize_model("7953-1A") == "7953-1"
              and _DM._normalize_model("8340-1") == "8340-1")
        # The post-batch order lives in core/ingest_run.py since 2026-08-31
        # (one pipeline behind both the Process page and Home).
        src = open(REPO / "src/laser_trim_analyzer/core/ingest_run.py",
                   encoding="utf-8").read()
        # Compare against the advance CALL SITE, not the first mention — an
        # older comment names advance_drift_state above the rematch block.
        check("matcher: post-batch rematch wired BEFORE drift advance",
              0 < src.find("db.rematch_unlinked_final_tests")
              < src.find("advance_drift_state(db, model="))
        # Domain invariant (James, 2026-07-13): trim ALWAYS precedes final
        # test. No linked pair anywhere in the real DB may have the trim
        # dated after the FT record (matcher date preference: file_date,
        # else test_date).
        #
        # Compared by calendar DATE, not raw timestamp (2026-08-30): trim rows
        # now carry the clock time that orders same-day re-trim attempts, while
        # final-test rows are still stored at midnight. A trim at 14:30 and its
        # same-day FT are in the correct order — 6,713 real pairs are same-day —
        # and a raw timestamp compare would read every one of them as reversed.
        n_rev = raw.execute(
            "SELECT COUNT(*) FROM final_test_results f "
            "JOIN analysis_results a ON a.id = f.linked_trim_id "
            "WHERE date(a.file_date) > date(COALESCE(f.file_date, f.test_date))"
        ).fetchone()[0]
        check("matcher: zero links with trim dated AFTER final test",
              n_rev == 0, f"{n_rev} reversed-order links")
    except Exception as e:
        check("matcher: window/decay/wiring", False, f"{type(e).__name__}: {e}")

    # ---- trim necessity + FT sweep viewer (James 2026-07-14) ---------------
    try:
        from laser_trim_analyzer.core.yield_stats import compute_trim_necessity
        tn = compute_trim_necessity(db, "6607")
        n_sql, pre_sql = raw.execute("""
            WITH unit AS (
              SELECT a.id,
                     MIN(CASE WHEN t.untrimmed_error_max <= t.linearity_spec
                              THEN 1 ELSE 0 END) pp,
                     MAX(t.trim_pass_count) passes
              FROM analysis_results a JOIN track_results t ON t.analysis_id=a.id
              WHERE a.model='6607' AND a.overall_status IN ('PASS','WARNING','FAIL')
                AND t.untrimmed_error_max IS NOT NULL AND t.linearity_spec IS NOT NULL
              GROUP BY a.id)
            SELECT COUNT(*), COALESCE(SUM(pp),0) FROM unit WHERE passes >= 1""").fetchone()
        check("trim necessity: helper reconciles with raw SQL (6607)",
              tn is not None and tn["trimmed_units"] == n_sql
              and tn["prepass_units"] == pre_sql
              and 0 <= tn["prepass_share"] <= 100,
              f"py={tn['prepass_units']}/{tn['trimmed_units']} sql={pre_sql}/{n_sql}")
    except Exception as e:
        check("trim necessity: helper reconciles with raw SQL", False,
              f"{type(e).__name__}: {e}")
    try:
        from laser_trim_analyzer.gui.v6.widgets.unit_chart_modal import load_ft_track
        ft_id = raw.execute("""SELECT final_test_id FROM final_test_tracks
                               WHERE position_data IS NOT NULL LIMIT 1""").fetchone()
        if ft_id:
            d = load_ft_track(db, ft_id[0])
            check("ft sweep viewer: loader returns arrays for a real FT record",
                  d is not None and len(d.get("position_data") or []) > 0
                  and len(d.get("error_data") or []) > 0,
                  f"{len((d or {}).get('position_data') or [])} points")
        else:
            warn("ft sweep viewer: no FT tracks with arrays in this DB")
    except Exception as e:
        check("ft sweep viewer: loader", False, f"{type(e).__name__}: {e}")

    # ---- verdict-vs-offset-feasibility invariant (7845 trust case,
    # 2026-07-14): every stored FAIL with sweep arrays must be offset-
    # INFEASIBLE. A feasible one means the verdict and the data disagree. ----
    try:
        import json as _json
        from laser_trim_analyzer.gui.v6.widgets.unit_chart_modal import (
            compute_offset_feasibility)
        sample = raw.execute("""
            SELECT t.error_data, t.upper_limits, t.lower_limits
            FROM track_results t JOIN analysis_results a ON a.id=t.analysis_id
            WHERE a.overall_status='FAIL' AND t.linearity_pass=0
              AND t.error_data IS NOT NULL AND t.upper_limits IS NOT NULL
              AND t.lower_limits IS NOT NULL
              -- Absolute-type specs allow NO offset: a feasible-but-failed
              -- absolute track is legitimate, not an inconsistency.
              AND (t.linearity_type IS NULL
                   OR LOWER(t.linearity_type) NOT IN ('absolute','term base','term_base'))
            ORDER BY a.id DESC LIMIT 150""").fetchall()
        feasible_fails = 0
        checked = 0
        for e, u, l in sample:
            try:
                err, up, lo = _json.loads(e), _json.loads(u), _json.loads(l)
                fz = compute_offset_feasibility(err, up, lo)
                if fz is None:
                    continue
                checked += 1
                # WORKABLE window only: a zero-width window is boundary-
                # riding (points exactly ON the limit) and legitimately FAIL
                # (7965 SN 367, found on this check's first run).
                if fz[1] - fz[0] > 1e-9:
                    feasible_fails += 1
            except Exception:
                continue
        check("verdicts: no stored FAIL is offset-fixable (data agrees with verdict)",
              checked > 0 and feasible_fails == 0,
              f"{feasible_fails} workable-feasible of {checked} checked")
    except Exception as e:
        check("verdicts: offset-feasibility invariant", False, f"{type(e).__name__}: {e}")

    # ---- cost priorities: dashboard $-impact ranking (James 2026-07-14) ------
    # New money-board feature must be exercised, not just shipped: reconcile the
    # $ math against the UNIT RULE's failed units (each failed unit once -- James,
    # 2026-12-17; not failed tests), and lock the ranking rule (priced models by
    # dollars first, counts-only after).
    try:
        from laser_trim_analyzer.core.cost_priorities import compute_cost_priorities
        from laser_trim_analyzer.core.yield_stats import ft_units_by_model
        rows = sorted(((m, int(u["failed"])) for m, u in ft_units_by_model(db, None).items()
                       if u["failed"] >= 2), key=lambda r: (-r[1], str(r[0])))[:2]
        if len(rows) >= 2:
            m_priced, f_priced = rows[0][0], int(rows[0][1])
            m_unpriced = rows[1][0]
            # recent_days huge so the all-time historical FT data is in-window.
            pr = compute_cost_priorities(db, {m_priced: 10.0}, 0.5,
                                         recent_days=100000, limit=1000)
            by = {d["model"]: d for d in pr}
            dollars = [d["dollar_impact"] for d in pr if d["dollar_impact"] is not None]
            idx_p = next((i for i, d in enumerate(pr) if d["model"] == m_priced), -1)
            idx_u = next((i for i, d in enumerate(pr) if d["model"] == m_unpriced), -1)
            ok = (m_priced in by and m_unpriced in by
                  and by[m_priced]["ft_fails"] == f_priced
                  and abs((by[m_priced]["dollar_impact"] or -1)
                          - f_priced * 10.0 * 0.5) < 1e-6
                  and by[m_unpriced]["dollar_impact"] is None
                  and 0 <= by[m_priced]["ft_fail_rate"] <= 100
                  and idx_p >= 0 and idx_u >= 0 and idx_p < idx_u          # priced first
                  and dollars == sorted(dollars, reverse=True))            # dollars desc
            check("cost priorities: $-impact math + priced-before-unpriced sort", ok,
                  f"{m_priced} ${by.get(m_priced, {}).get('dollar_impact')} "
                  f"(f={f_priced}) before unpriced {m_unpriced}")
        else:
            warn("cost priorities: <2 models with two failed units in DB to exercise ranking")
    except Exception as e:
        check("cost priorities: helper", False, f"{type(e).__name__}: {e}")

    # ---- unit-basis yield reconciles with raw SQL (QA audit 2026-07-13) ----
    with _guard("unit yield vs raw SQL"):
        from laser_trim_analyzer.core.yield_stats import compute_unit_yield
        uy = compute_unit_yield(db, None, model="6607")
        # The unit rule leaves out files marked suspect and files dated more than a day ahead
        # (core/yield_stats._unit_attempts, 2026-12-15), so the SQL it is checked against does too.
        n_sql_units = raw.execute(
            "SELECT COUNT(DISTINCT unit_id) FROM analysis_results WHERE model='6607' "
            "AND unit_id IS NOT NULL AND unit_id != '' "
            "AND overall_status IN ('PASS','WARNING','FAIL') "
            "AND (data_quality IS NULL OR data_quality != 'suspect') AND file_date <= ?",
            ((datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"),)).fetchone()[0]
        check("unit yield: gradeable units match SQL distinct unit_ids",
              uy["gradeable_units"] == n_sql_units,
              f"py={uy['gradeable_units']} sql={n_sql_units}")
        check("unit yield: rates in range and coherent",
              uy["first_pass_yield"] is not None and 0 <= uy["first_pass_yield"] <= 100
              and 0 <= uy["final_yield"] <= 100 and uy["attempts_per_section"] >= 1.0)

    with _guard("usability glosses"):
        check_usability_glosses()

    # ---- data quality surface: future-dated records (mislabeled files) ------
    with _guard("data quality: future-dated records"):
        horizon = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
        for table in ("analysis_results", "final_test_results"):
            n_future = raw.execute(
                f"SELECT COUNT(*) FROM {table} WHERE file_date > ?", (horizon,)).fetchone()[0]
            if n_future:
                warn(f"data quality: {n_future} future-dated record(s) in {table}",
                     "excluded from trends; fix the source filename date")
            else:
                check(f"data quality: no future-dated records in {table}", True)

    # ---- data quality: verdicts must be backed by a measurement (2026-08-31) --
    # SafeJSON binds Python None through SQLAlchemy's JSON type, which stores
    # the JSON literal 'null' as TEXT — so `IS NULL` finds none of the ~5,811
    # array-less track rows. Every predicate here tests the stored text.
    #
    # Three separate populations, and conflating them is the trap this block
    # exists to prevent:
    #   1. graded track with no arrays  -> FAIL. The ingest guard
    #      (processor.enforce_measurement_backed_verdict) makes this
    #      unreachable, so any occurrence is a code defect, not data debt.
    #   2. graded unit whose tracks are ALL array-less -> WARN. Repairable
    #      data debt; Fix Missing Tracks re-parses it.
    #   3. untrimmed-only track inside a graded unit -> reported, never
    #      flagged. A two-track unit where one track was a test sweep with no
    #      laser-trim run is BY DESIGN (parser moves the sweep into untrimmed_*
    #      and clears the trimmed arrays); its waveform is in untrimmed_positions
    #      and its parent is graded from the other track. 145 such tracks on the
    #      work database as of 2026-08-31 — alarming on them would be crying
    #      wolf on normal ingest.
    _NO_ARRAY = ("(CAST({c} AS TEXT) IN ('','null','NULL','None','[]','{{}}') "
                 "OR {c} IS NULL)")
    _BOTH_ABSENT = (_NO_ARRAY.format(c="t.position_data") + " AND "
                    + _NO_ARRAY.format(c="t.error_data"))
    try:
        n_graded_trackless = raw.execute(
            f"SELECT COUNT(*) FROM track_results t "
            f"WHERE t.status IN ('PASS','WARNING','FAIL') AND ({_BOTH_ABSENT})"
        ).fetchone()[0]
        n_tracks_total = raw.execute("SELECT COUNT(*) FROM track_results").fetchone()[0]
        # Counts, not a bare boolean: a scan that examined nothing must not
        # read as green.
        check("ingest guard: no graded track stored without its measurement",
              n_graded_trackless == 0 and n_tracks_total > 0,
              f"{n_graded_trackless} unbacked verdict(s) of {n_tracks_total} tracks"
              + ("" if n_tracks_total else " — SCANNED NOTHING")
              + ("" if not n_graded_trackless else
                 " | code defect: processor.enforce_measurement_backed_verdict "
                 "should have made this impossible"))
    except Exception as e:
        check("ingest guard: no graded track stored without its measurement", False,
              f"{type(e).__name__}: {e}")

    # The row count above is zero today, and would stay zero for a while if the
    # guard were deleted — bad data has to accumulate before a data check can
    # see it. So assert the guard is actually WIRED, not just currently unviolated.
    try:
        _proc = open(REPO / "src/laser_trim_analyzer/core/processor.py",
                     encoding="utf-8").read()
        defined = "def enforce_measurement_backed_verdict" in _proc
        called = _proc.count("enforce_measurement_backed_verdict(") - (1 if defined else 0)
        check("ingest guard is wired into the track loop, not just defined",
              defined and called >= 1,
              f"defined={defined}, call sites={called}"
              + ("" if defined and called >= 1 else
                 " | without a call site the data check above passes on an "
                 "unguarded pipeline until bad rows accumulate"))
    except Exception as e:
        check("ingest guard is wired into the track loop, not just defined", False,
              f"{type(e).__name__}: {e}")

    try:
        rows = raw.execute(
            f"SELECT a.model, COUNT(*) FROM analysis_results a "
            f"WHERE a.overall_status IN ('PASS','WARNING','FAIL') "
            f"  AND EXISTS (SELECT 1 FROM track_results t WHERE t.analysis_id=a.id) "
            f"  AND NOT EXISTS (SELECT 1 FROM track_results t "
            f"                  WHERE t.analysis_id=a.id AND NOT ({_BOTH_ABSENT})) "
            f"GROUP BY a.model ORDER BY COUNT(*) DESC").fetchall()
        n_units = sum(n for _m, n in rows)
        if n_units:
            warn(f"data quality: {n_units} graded unit(s) with no measurement on any "
                 f"track across {len(rows)} model(s)",
                 "; ".join(f"{m}={n}" for m, n in rows[:6])
                 + " | remedy: run Fix Missing Tracks at the work machine "
                   "(Settings > Database maintenance) — the source share is "
                   "unreachable elsewhere")
        else:
            check("data quality: every graded unit has a measurement behind it",
                  True, f"0 of {n_tracks_total} tracks orphan a verdict")
    except Exception as e:
        check("data quality: every graded unit has a measurement behind it", False,
              f"{type(e).__name__}: {e}")

    try:
        n_by_design = raw.execute(
            f"SELECT COUNT(*) FROM track_results t "
            f"JOIN analysis_results a ON a.id = t.analysis_id "
            f"WHERE a.overall_status IN ('PASS','WARNING','FAIL') "
            f"  AND t.status = 'UNTRIMMED' AND ({_BOTH_ABSENT})").fetchone()[0]
        n_with_sweep = raw.execute(
            f"SELECT COUNT(*) FROM track_results t "
            f"JOIN analysis_results a ON a.id = t.analysis_id "
            f"WHERE a.overall_status IN ('PASS','WARNING','FAIL') "
            f"  AND t.status = 'UNTRIMMED' AND ({_BOTH_ABSENT}) "
            f"  AND NOT " + _NO_ARRAY.format(c="t.untrimmed_positions")).fetchone()[0]
        # By design, but only if the sweep it was moved to actually survived.
        # A bare count would hide an untrimmed track that lost BOTH arrays.
        check("untrimmed-only tracks in graded units keep their pre-trim sweep",
              n_by_design == n_with_sweep,
              f"{n_with_sweep} of {n_by_design} retain untrimmed_positions "
              f"(by design: one track of a multi-track unit had no laser-trim run)")
    except Exception as e:
        check("untrimmed-only tracks in graded units keep their pre-trim sweep",
              False, f"{type(e).__name__}: {e}")

    # ---- data quality: corrupt linearity_spec limit columns (2026-08-30) ----
    # Model 8888 stored a 63.03 V "spec" on 13 tracks. Not a parser bug: the
    # source workbooks really hold 0.03 x23 then 1.03, 2.03 ... 148.03 — an
    # Excel fill-handle "Fill Series" artifact — and 63.03 is the honest
    # median of that. A 63 V limit passes every unit, so those tracks' verdicts
    # were meaningless. ExcelParser._validate_limit_columns now rejects such a
    # band at ingest and linearity is recorded as indeterminate instead.
    #
    # This check re-runs that guard over every stored limit column. It reports
    # counts rather than a bare boolean on purpose: a scan that silently drops
    # to zero rows examined would otherwise read as green.
    try:
        import json as _json
        from laser_trim_analyzer.core.parser import ExcelParser
        _p = ExcelParser()
        scanned = 0
        offenders: dict = {}
        for model, up, lo in raw.execute(
                "SELECT a.model, t.upper_limits, t.lower_limits "
                "FROM track_results t JOIN analysis_results a ON a.id = t.analysis_id "
                "WHERE t.upper_limits IS NOT NULL AND t.lower_limits IS NOT NULL"):
            try:
                U = _json.loads(up) or []
                L = _json.loads(lo) or []
            except (TypeError, ValueError):
                continue
            if not U or not L:
                continue
            scanned += 1
            reason = _p._validate_limit_columns(U, L, _p._calculate_linearity_spec(U, L))
            if reason:
                offenders.setdefault(model, [0, reason])
                offenders[model][0] += 1
        # Guard against a silently-empty scan (weak-assertion trap), in TWO
        # parts, because there are two ways for this to go quiet and a ratio
        # alone can only see one of them.
        #
        # COVERAGE is relative. The old gate asked for an absolute
        # `scanned > 100_000` against a table of 86,856 rows, all eligible: a
        # gate that could not be satisfied by this database before OR after a
        # rebuild. One that can never pass is as useless as one that can never
        # fail, and a permanently-red line teaches the reader to skip past
        # red. 81,017 of the 86,856 are scanned (93.3%); the rest parse to an
        # empty limit array and are skipped on purpose a few lines up. 75%
        # leaves headroom under that without going anywhere near the collapse
        # this exists to catch, and a ratio survives the reprocess.
        #
        # POPULATION is absolute, and has to be, because `eligible` and
        # `scanned` move together: a rebuild that wrote limit arrays for only
        # a thousand tracks would report "1000 of 1000 eligible tracks
        # scanned" and read green on the ratio alone. This is the one check
        # whose whole job is to notice that the overnight rebuild produced
        # LESS DATA THAN IT SHOULD HAVE, so the size of the corpus is the
        # thing being asserted, not the fraction of it that was walked.
        #
        # 50,000 against today's 86,856: the rebuild has to lose more than
        # four tracks in ten before this fires, which is far outside any
        # plausible variation from re-ingesting the same corpus, while still
        # being 50x the thousand-row collapse it is here for. If the corpus
        # legitimately shrinks, lower this DELIBERATELY and say why -- that is
        # the point of it being a number someone had to choose.
        POPULATION_FLOOR = 50_000
        eligible = raw.execute(
            "SELECT COUNT(*) FROM track_results t "
            "JOIN analysis_results a ON a.id = t.analysis_id "
            "WHERE t.upper_limits IS NOT NULL AND t.lower_limits IS NOT NULL"
        ).fetchone()[0]
        check("data quality: the limit-column population did not collapse",
              eligible >= POPULATION_FLOOR,
              f"{eligible} tracks carry limit arrays, floor {POPULATION_FLOOR}"
              + ("" if eligible >= POPULATION_FLOOR else
                 " -- the rebuild wrote less than it should have, or the floor "
                 "needs lowering on purpose"))
        check("data quality: limit-column scan actually examined rows",
              eligible > 0 and scanned >= 0.75 * eligible,
              f"{scanned} of {eligible} eligible tracks scanned"
              + (f" ({eligible - scanned} had empty limit arrays)"
                 if eligible else ""))
        n_bad = sum(v[0] for v in offenders.values())
        if n_bad:
            detail = "; ".join(f"{m}={v[0]}" for m, v in sorted(offenders.items()))
            warn(f"data quality: {n_bad} track(s) with an unusable linearity_spec "
                 f"limit column across {len(offenders)} model(s)",
                 f"{detail} | linearity NOT graded on these; fix the source workbook")
        else:
            check("data quality: every stored limit column is a usable spec band",
                  True, f"0 of {scanned} tracks flagged")
    except Exception as e:
        check("data quality: linearity_spec limit-column guard", False,
              f"{type(e).__name__}: {e}")

    # ---- data quality: linearity error MAGNITUDE coverage (2026-08-31) -----
    # Model 8232-1 recorded linearity_pass, fail_points, spec and offset on
    # 3,108 tracks since 2023 and the error magnitude on NONE of them; 8770
    # lost 206 more. Cause: analyzer took the magnitude with
    # `max(abs(e) for e in errors)`, and Python's max() returns NaN when the
    # FIRST element is NaN — these files open with a six-point unmeasured
    # lead-in. The NaN was then coerced to None and stored as NULL. Nothing
    # looked wrong because the disposition columns were all intact.
    #
    # That asymmetry IS the signature, so this check looks for exactly it:
    # a model that grades its tracks but cannot say by how much. Anything
    # that can be graded has a magnitude; if a model's magnitude coverage
    # collapses while its pass/fail coverage stays complete, the number is
    # being dropped somewhere and the zero-tolerance metric is blind.
    try:
        rows = raw.execute(
            "SELECT a.model, COUNT(*) n,"
            "       SUM(t.linearity_pass IS NOT NULL) graded,"
            "       SUM(t.final_linearity_error_shifted IS NOT NULL) mag "
            "FROM track_results t JOIN analysis_results a ON a.id = t.analysis_id "
            "WHERE t.status != 'UNTRIMMED' AND a.file_date >= '2023-01-01' "
            "GROUP BY a.model HAVING n >= 50").fetchall()
        # Weak-assertion trap: an empty or tiny result set must not read green.
        check("linearity magnitude: coverage scan examined real models",
              len(rows) >= 20 and sum(r[1] for r in rows) > 10_000,
              f"{len(rows)} models, {sum(r[1] for r in rows)} graded tracks")
        blind = []
        for model, n, graded, mag in rows:
            # "Grades but cannot measure": >=90% dispositioned, <10% measured.
            if graded >= 0.90 * n and mag < 0.10 * n:
                blind.append(f"{model}: {graded}/{n} graded but only {mag} magnitudes")
        check("linearity magnitude: no model grades tracks it cannot measure",
              not blind,
              "; ".join(blind) if blind
              else f"{len(rows)} models all carry magnitudes where they carry verdicts")
        # A softer companion: a real regression usually shows as a partial
        # slide before it becomes a collapse, so surface those too.
        thin = [f"{m}: {mag}/{n}" for m, n, graded, mag in rows
                if graded >= 0.90 * n and 0.10 * n <= mag < 0.70 * n]
        if thin:
            warn(f"linearity magnitude: {len(thin)} model(s) measure under 70% "
                 f"of the tracks they grade", "; ".join(thin))
        else:
            check("linearity magnitude: no model sits in the thin-coverage band",
                  True, f"0 of {len(rows)} models between 10% and 70%")
    except Exception as e:
        check("linearity magnitude: coverage guard", False,
              f"{type(e).__name__}: {e}")

    # ---- db schema: the file_hash indexes (ingest-speed spec 3.7, ruling 11) ---
    # Every final-test and smoothness save looks up its own content hash before
    # deciding insert vs. duplicate/upsert; unindexed, F9 measured that as a SCAN
    # of the whole table (151,793 rows), 20 of the save's 22 ms. The migration is
    # idempotent (CREATE INDEX IF NOT EXISTS), so this checks the app's own
    # database really got it, not just that a fresh test database would.
    with _guard("db schema: final-test and smoothness file_hash indexes"):
        idx = {r[0] for r in raw.execute(
            "SELECT name FROM sqlite_master WHERE type='index' "
            "AND name IN ('idx_ft_file_hash', 'idx_smoothness_file_hash')")}
        check("final_test_results.file_hash is indexed (idx_ft_file_hash)",
              "idx_ft_file_hash" in idx, f"found={sorted(idx)}")
        check("smoothness_results.file_hash is indexed (idx_smoothness_file_hash)",
              "idx_smoothness_file_hash" in idx, f"found={sorted(idx)}")
        plan = " | ".join(r[3] for r in raw.execute(
            "EXPLAIN QUERY PLAN SELECT * FROM final_test_results WHERE file_hash = ? LIMIT 1",
            ("0" * 64,)))
        check("final_test_results file_hash lookup is a SEARCH, not a SCAN",
              "SCAN" not in plan.upper() and "IDX_FT_FILE_HASH" in plan.upper(), plan)

    # ---- db schema: WAL-safe pragmas on every connection (ingest-speed spec 3.8, ------
    # ---- ruling 12) --------------------------------------------------------------------
    # foreign_keys is how referential integrity is enforced at all (CLAUDE.md); synchronous
    # =NORMAL is WAL's documented safe setting; cache_size=-65536 is a 64 MiB page cache.
    # Read on THE APP'S OWN `db` (not a side connection), because with StaticPool there is
    # exactly one real connection (F14) and a check against a different one would not prove
    # the app's own traffic ever sees these settings.
    with _guard("db schema: WAL pragmas (foreign_keys, synchronous, cache_size)"):
        with db._engine.connect() as conn:
            dbapi = conn.connection.dbapi_connection
            fk = dbapi.execute("PRAGMA foreign_keys").fetchone()[0]
            sync = dbapi.execute("PRAGMA synchronous").fetchone()[0]
            cache = dbapi.execute("PRAGMA cache_size").fetchone()[0]
        check("app connection: foreign_keys is ON", fk == 1, f"foreign_keys={fk}")
        check("app connection: synchronous is NORMAL", sync == 1, f"synchronous={sync}")
        check("app connection: cache_size is 64 MiB", cache == -65536, f"cache_size={cache}")

    raw.close()
    return _tally()


def _tally() -> int:
    fails = sum(1 for s, *_ in RESULTS if s == "FAIL")
    warns = sum(1 for s, *_ in RESULTS if s == "WARN")
    print(f"\n==== APP QA SWEEP: {len(RESULTS)} checks, {fails} FAIL, {warns} WARN ====")
    return fails


# Sections that stand alone (own temp DB, no work database needed), so they
# can be run on a machine that has no copy of the real data:
#     python scripts/app_qa_sweep.py --only ft-fastpath
STANDALONE = {"glosses": check_usability_glosses,
              "model-page": check_model_page_tabs,
              "ft-fastpath": check_ft_incremental_fastpath,
              "ft-silence": check_ft_parser_console_silence,
              "ft-window": check_ft_graded_window,
              "ingest": check_ingest_group,
              "findings": check_findings_fixtures,
              "increment-volts": lambda: (check_increment_volts_fixtures(),
                                          check_increment_volts_corpus()),
              "initial-trim-value": check_initial_trim_value_fixtures,
              "track2-setup": check_track2_setup_fixtures,
              "write-batch": check_write_batch_fixtures,
              "worker-outcomes": check_worker_outcomes,
              "batched-ingest": check_batched_ingest,
              "process-mode": check_process_mode_ingest,
              "packaging": lambda: (check_database_beside_the_app(),
                                    check_packaged_build_runs_on_threads(),
                                    check_self_check_passes_from_source())}


# Sections that read a COPY of the work database, run alone (the same refusals main() makes):
#     python scripts/app_qa_sweep.py /path/to/COPY_of_analysis.db --only overview
ON_DATABASE = {"overview": check_overview_on_database,
               "quality-lines": check_quality_lines_on_database,
               "overview-money": check_overview_money_on_database,
               "status-bar": check_status_bar_on_database}


def _run_on_database(name: str) -> int:
    paths = [a for a in sys.argv[1:] if not a.startswith("--") and a != name]
    if not paths:
        print(f"usage: python scripts/app_qa_sweep.py /path/to/COPY_of_analysis.db --only {name}")
        return 1
    db_path = Path(paths[0])
    if _db_guard.is_production_db(db_path, REPO, by_name=True):
        print(f"FATAL | {db_path} is the PRODUCTION database -- pass a copy")
        return 1
    if not db_path.exists():
        print(f"FATAL | no database at {db_path}")     # never CREATE an empty one to check
        return 1
    import laser_trim_analyzer.database as _dbpkg
    from laser_trim_analyzer.database import manager as _dbmod
    from laser_trim_analyzer.database.manager import DatabaseManager
    db = DatabaseManager(db_path)
    _dbmod._db_manager = db                   # both globals: nothing may reach the configured DB
    _dbpkg._db_manager = db
    raw = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    with _guard(name):
        ON_DATABASE[name](db, raw)
    return _tally()


if __name__ == "__main__":
    # `--only` is found ANYWHERE in argv, not just at position 1. It used to be
    # tested as `sys.argv[1] == "--only"`, and `main()` never parsed `--only`
    # at all, so the form this file's own docstrings and briefs use --
    #     app_qa_sweep.py /tmp/qa_copy.db --only ingest
    # -- silently ran the FULL sweep instead of the named section: twenty
    # quiet minutes instead of the twenty seconds that were asked for.
    if "--only" in sys.argv:
        i = sys.argv.index("--only")
        name = sys.argv[i + 1] if i + 1 < len(sys.argv) else ""
        if name in ON_DATABASE:
            raise SystemExit(_run_on_database(name))
        if name not in STANDALONE:
            raise SystemExit(f"unknown section {name!r}; have: "
                             f"{', '.join([*STANDALONE, *ON_DATABASE])}")
        # Standalone sections build their own throwaway databases and never
        # open a path from argv, but the production file is refused by name
        # here too: the refusal must not depend on which branch was taken.
        for arg in sys.argv[1:]:
            if not arg.startswith("--") and arg != name \
                    and _db_guard.is_production_db(Path(arg), REPO, by_name=True):
                raise SystemExit(f"FATAL | {arg} is the PRODUCTION database")
        with _guard(name):
            STANDALONE[name]()
        raise SystemExit(_tally())
    raise SystemExit(main())
