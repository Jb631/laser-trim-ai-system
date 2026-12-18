"""Chart QA sweep: render every chart and page the app draws, on a COPY of the work database.

Purpose (2026-07-07): design defects (batch zigzag lines, unexplained symbols, blank error states)
shipped because charts were only eyeballed with one lucky data shape. This harness renders the
app's drawing surface against real data shapes so every change gets the same sweep:

    python scripts/chart_qa_render_all.py OUTPUT_DIR /path/to/COPY_of_analysis.db

The DB argument is required and the production database is refused: it is opened read-write.
Output goes to qa_output/ (gitignored) or the folder named: a QA run is scratch, never a tracked
folder. INSPECT the PNGs; a render that ran proves only that it ran.

What it renders (2026-12-17: the V6 screens and their charts were retired; this follows the app):
  * a unit's chart exactly as its window draws and saves it -- gui/qt/unit_chart.unit_figure, the
    window's own function: the unit with the most fail points, EVERY track of a multi-track unit,
    a unit with a linked final test drawn beside it, and a failing final test. The line the window
    prints under each chart is in MANIFEST.txt beside it;
  * every page, drawn off-screen (QT_QPA_PLATFORM=offscreen: no window, nothing takes the
    keyboard): the Overview's lists, a Model page for each variant below on its Overview,
    Units and By month views, Findings, Process and Settings;
  * the model export workbook and the copy summary (data products).
Unit fixtures are resolved by QUERY, never hard-coded (see resolve_unit_fixtures). No prices are
loaded: the config used is a fresh one naming the copy, so no customer price reaches a render --
the dollars tile asks for prices instead.
"""
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")      # before PySide6 is imported: no window
import matplotlib                                            # noqa: E402
matplotlib.use("Agg")

import _db_guard                                             # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# Scratch, gitignored, shared with app_qa_sweep.py. Never a tracked directory.
QA_OUTPUT = REPO / "qa_output"
sys.path.insert(0, str(REPO / "src"))

# Variant matrix (real models spanning the data shapes charts must survive). The same five
# models app_qa_sweep.py exercises, so a shape that breaks a loader and a shape that breaks a
# drawing are found on the same data.
DENSE, SPARSE, SINGLE, STALE = "6607", "5409B", "8150", "8887"
SMOOTH_RICH = "7458-1"
VARIANTS = [DENSE, SPARSE, SINGLE, STALE, SMOOTH_RICH]

# Unit fixtures are RESOLVED BY QUERY, never hard-coded.
#
# They used to be literal analysis ids with a model/serial in the comment, and both had silently
# drifted: FAIL_HEAVY_AID=90636 ("8340-1 / SN 153") was in fact SN 336 with ZERO fail points, and
# MULTITRACK_AID=88725 ("8074-1, 2 tracks") was a SINGLE-track 8415-1. So the visual sweep rendered
# neither the fail-marker path nor the track selector it exists to exercise, while still producing
# two confident-looking PNGs. `analysis_results.id` is a surrogate key -- it moves whenever the
# database is rebuilt or reprocessed, so any literal here is a fixture with an expiry date nobody
# can see. Resolving by the PROPERTY each fixture is named for makes drift impossible; each raises
# if the database holds no such unit, because rendering a substitute that quietly lacks the
# property is the failure being fixed.


def resolve_unit_fixtures(db):
    """(fail_heavy_aid, multitrack_aid) for THIS database, each with a stored sweep to draw."""
    from sqlalchemy import func
    from laser_trim_analyzer.database.models import TrackResult as DBTR

    fails = func.sum(func.coalesce(DBTR.linearity_fail_points, 0))
    with db.session() as s:
        heavy = (s.query(DBTR.analysis_id, fails.label("fp"))
                 .filter(DBTR.error_data.isnot(None))
                 .group_by(DBTR.analysis_id).having(fails > 0)
                 .order_by(fails.desc()).first())
        multi = (s.query(DBTR.analysis_id)
                 .filter(DBTR.error_data.isnot(None))
                 .group_by(DBTR.analysis_id).having(func.count(DBTR.id) > 1)
                 .order_by(func.count(DBTR.id).desc(), DBTR.analysis_id.desc()).first())
    if heavy is None:
        raise SystemExit("FATAL | no unit in this database has fail points and a stored sweep -- "
                         "the fail-marker rendering path cannot be exercised")
    if multi is None:
        raise SystemExit("FATAL | no multi-track unit with stored sweeps in this database -- "
                         "the track selector cannot be exercised")
    return int(heavy[0]), int(multi[0])


def resolve_ft_overlay_unit(db):
    """A trim analysis whose linked final test actually has a drawable sweep, preferring a unit
    final-tested more than once (so the "newest of N" disclosure is exercised too). None when this
    database has no such pair -- the overlay render is then skipped with a printed reason rather
    than rendering a trim chart and calling it an overlay."""
    from sqlalchemy import func
    from laser_trim_analyzer.core.ft_overlay import MIN_MATCH_CONFIDENCE
    from laser_trim_analyzer.database.models import (
        FinalTestResult as DBFT, FinalTestTrack as DBFTT)

    with db.session() as s:
        q = (s.query(DBFT.linked_trim_id, func.count(DBFT.id).label("n"))
             .join(DBFTT, DBFTT.final_test_id == DBFT.id)
             .filter(DBFT.linked_trim_id.isnot(None),
                     DBFT.match_confidence >= MIN_MATCH_CONFIDENCE,
                     DBFTT.position_data.isnot(None),
                     DBFTT.error_data.isnot(None))
             .group_by(DBFT.linked_trim_id)
             .order_by(func.count(DBFT.id).desc(), DBFT.linked_trim_id.desc())
             .first())
    return int(q[0]) if q else None


def resolve_failing_final_test(db):
    """The final test with the most fail points and a stored sweep; None when there is none."""
    from laser_trim_analyzer.database.models import FinalTestTrack as DBFTT

    with db.session() as s:
        q = (s.query(DBFTT.final_test_id)
             .filter(DBFTT.error_data.isnot(None), DBFTT.linearity_fail_points > 0)
             .order_by(DBFTT.linearity_fail_points.desc(), DBFTT.final_test_id.desc())
             .first())
    return int(q[0]) if q else None


def _trim_row(db, aid):
    """The unit as a row of the Model page's Units list hands it to the window."""
    from laser_trim_analyzer.database.models import AnalysisResult as DBAR
    with db.session() as s:
        r = s.query(DBAR.model, DBAR.serial, DBAR.file_date).filter(DBAR.id == aid).first()
    return {"kind": "trim", "analysis_id": aid, "model": r[0], "serial": str(r[1]), "date": r[2]}


def _ft_row(db, fid):
    from laser_trim_analyzer.database.models import FinalTestResult as DBFT
    with db.session() as s:
        r = s.query(DBFT.model, DBFT.serial, DBFT.file_date).filter(DBFT.id == fid).first()
    return {"kind": "final_test", "final_test_id": fid, "model": r[0], "serial": str(r[1]),
            "date": r[2]}


def render_unit_charts(db, out: Path, manifest: list) -> list:
    """A unit's chart as its window draws it -- the window's own `unit_figure`, whose figure is
    also what its Save writes. Returns [(file name, the line under the chart)] so a test can hold
    the render to the app (tests/test_finish_pass_pages.py runs this on a small database)."""
    from laser_trim_analyzer.gui.qt.unit_chart import unit_figure

    drawn = []

    def draw(rec, track_id, name, note):
        fig, data, said = unit_figure(db, rec, track_id)
        if fig is None:
            raise AssertionError(f"{name}: the window drew nothing -- {said}")
        fig.savefig(out / name, facecolor="white", bbox_inches="tight")
        manifest.append(f"{name} | {note} | under the chart: {said}")
        drawn.append((name, said))
        print("saved", name)
        return data

    fail_heavy, multi = resolve_unit_fixtures(db)
    draw(_trim_row(db, fail_heavy), None, f"unit_{fail_heavy}.png",
         "the unit with the most fail points: X markers, the offset sentence under it")
    rec = _trim_row(db, multi)
    first = draw(rec, None, f"unit_{multi}_track_1.png", "multi-track unit, its first track")
    for k, tid in enumerate((first.get("track_ids") or [])[1:], start=2):
        draw(rec, tid, f"unit_{multi}_track_{k}.png", f"multi-track unit, track {tid}")

    ov = resolve_ft_overlay_unit(db)
    if ov is None:
        print("skipped overlay render | no trim in this database has a linked final test with "
              "a stored sweep")
    else:
        draw(_trim_row(db, ov), None, f"unit_{ov}_with_final_test.png",
             "trim with its linked final test beside it -- the final test on its OWN band and "
             "correction")
    ft = resolve_failing_final_test(db)
    if ft is None:
        print("skipped final-test render | no final test with fail points and a stored sweep")
    else:
        draw(_ft_row(db, ft), None, f"final_test_{ft}.png",
             "the final test with the most fail points, as the app grades it")
    render_charts_pdf(db, out, manifest)
    return drawn


def render_charts_pdf(db, out: Path, manifest: list) -> None:
    """Model ▸ Units ▸ Charts to PDF, as the app writes it: the model of the newest trim file whose
    track has no sweep, its Units list's first rows and that file, as one PDF -- and the PDF's last
    page, which names the rows not in it and why, saved as an image to look at."""
    from sqlalchemy import text
    from laser_trim_analyzer.core.model_names import model_of
    from laser_trim_analyzer.gui.qt.model_data import ModelData
    from laser_trim_analyzer.gui.qt.unit_chart import left_out_pages, save_charts_pdf
    with db.session() as s:
        blank = s.execute(text(
            "SELECT a.model, a.id, t.track_id FROM analysis_results a JOIN track_results t ON t.analysis_id = a.id "
            "WHERE t.error_data IS NULL OR t.error_data IN ('', '[]', 'null') ORDER BY a.file_date DESC LIMIT 1")).first()
    if blank is None:
        print("skipped charts PDF | no trim file in this database has a track without a sweep")
        return
    sheet = ModelData(db, model_of(blank[0])).sheets["units"]
    recs = [sheet.record[id(r)] for r in sheet.rows[:6]]
    row = next((sheet.record[id(r)] for r in sheet.rows if sheet.record[id(r)].get("analysis_id") == blank[1]
                and sheet.record[id(r)].get("track_id") == blank[2]), None)
    if row is None:
        raise AssertionError(f"charts PDF: trim file {blank[1]} track {blank[2]} is not on its Units list")
    recs += [] if row in recs else [row]
    written, left_out = save_charts_pdf(db, recs, out / "charts_to_pdf.pdf")
    manifest.append(f"charts_to_pdf.pdf | Model {model_of(blank[0])} ▸ Units ▸ Charts to PDF: {len(recs)} rows, "
                    f"{written} charts, {len(left_out)} named on its last page")
    if not left_out:
        raise AssertionError("charts PDF: the file with no sweep was drawn -- nothing named on a last page")
    left_out_pages(left_out, asked=len(recs), model=model_of(blank[0]))[-1].savefig(
        out / "charts_to_pdf_last_page.png", facecolor="white")
    manifest.append("charts_to_pdf_last_page.png | its last page: every row not in the file, named, and why")
    print("saved charts PDF")


SETTLE_SECONDS = 600.0                     # the longest a page may take to load on the work data


def _settle(app, cond, seconds=None) -> bool:
    import time
    end = time.monotonic() + (SETTLE_SECONDS if seconds is None else seconds)
    while time.monotonic() < end and not cond():
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()
    return bool(cond())


def render_pages(db, db_path: Path, out: Path, manifest: list) -> list:
    """Every page, drawn off-screen at the size the app opens at. Returns the variant models whose
    page could not be drawn -- the caller fails the run on any."""
    from PySide6 import QtWidgets
    from laser_trim_analyzer.config import Config
    from laser_trim_analyzer.core.model_names import model_of
    from laser_trim_analyzer.gui.qt import theme
    from laser_trim_analyzer.gui.qt.app import MainWindow
    from laser_trim_analyzer.gui.qt.model_page import VIEWS as MODEL_VIEWS
    from laser_trim_analyzer.gui.qt.overview_data import VIEWS as OVERVIEW_VIEWS

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.load_fonts()
    app.setStyleSheet(theme.QSS)
    config = Config()                       # a fresh one: no customer prices in a render
    config.database.path = db_path
    config.save = lambda *a, **k: None      # nothing here writes a config.yaml
    win = MainWindow(config, db, now=datetime.now())
    win.resize(1500, 950)
    win.show()

    def grab(name, note):
        app.processEvents()
        win.grab().save(str(out / name))
        manifest.append(f"{name} | {note}")
        print("saved", name)

    overview = win.pages["overview"]
    if not _settle(app, lambda: overview.data is not None):
        raise AssertionError("the Overview did not load in ten minutes")
    for i, (key, title) in enumerate(OVERVIEW_VIEWS):
        overview.clicked("view", i)
        grab(f"page_overview_{key}.png", f"Overview, {title}: tiles, then the list's own rows")
    # The month chart over the whole record: every month on file, a bar each, still readable.
    from laser_trim_analyzer.gui.qt.overview_data import PERIODS
    overview.clicked("view", [k for k, _t in OVERVIEW_VIEWS].index("months"))
    overview.clicked("period", [d for _n, d in PERIODS].index(None))
    if not _settle(app, lambda: overview.data is not None and overview.data.days is None):
        raise AssertionError("the Overview's whole record did not load in ten minutes")
    grab("page_overview_months_all.png", "Overview, Month by month, the whole record: the chart's bars "
         "for every month on file, the list below it")

    model = win.pages["model"]
    wanted = {key: i for i, (_t, key) in enumerate(MODEL_VIEWS)}
    missed = []
    for name in VARIANTS:
        # A page opens as its MODEL: a name stored with a track or cup letter ("5409B") is the
        # page of "5409". Waiting for "5409B" waited the full ten minutes for nothing (2026-12-17).
        want, loading = model_of(name), f"Loading {model_of(name)}…"
        win.open_model(name)
        _settle(app, lambda: (model.data is not None and model.data.model == want)
                or (model.data is None and model.message != loading))      # or it said why not
        if model.data is None or model.data.model != want:
            manifest.append(f"page_model_{name}_*.png | NOT DRAWN: {model.message!r}")
            print("not drawn", name, model.message)
            missed.append(name)
            continue
        for key in (None, "units", "months"):
            model.clicked("view", wanted[key])
            grab(f"page_model_{name}_{key or 'overview'}.png",
                 f"Model {name}, {key or 'its overview'}: figures say what they are, nothing clipped")

    win.show_page("findings")
    findings = win.pages["findings"]
    _settle(app, lambda: findings.message != "Reading the findings…", seconds=300)
    grab("page_findings.png", f"Findings: ranked, each row says what it compares "
                              f"({findings.message or 'read'})")
    for key in ("process", "settings"):
        win.show_page(key)
        grab(f"page_{key}.png", f"{key.title()}: every control labelled")
    win.close()
    return missed


def main(out_dir: str, db_path: Path) -> int:
    if not db_path.exists():
        # BEFORE DatabaseManager, which CREATES the file it is handed: charts rendered from an
        # empty database look fine and prove nothing.
        print(f"FATAL | no database at {db_path}\n"
              f"      | pass a copy of the work database:\n"
              f"      |     python scripts/chart_qa_render_all.py OUTDIR /path/to/analysis.db")
        return 1
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest: list = []

    import laser_trim_analyzer.database as _dbpkg
    from laser_trim_analyzer.database import manager as _dbmod
    from laser_trim_analyzer.database.manager import DatabaseManager
    db = DatabaseManager(db_path)
    _dbmod._db_manager = db                 # anything that asks for "the" database gets the copy
    _dbpkg._db_manager = db

    render_unit_charts(db, out, manifest)
    missed = render_pages(db, db_path, out, manifest)

    # Data products: the model export a Model page writes, and the copy summary.
    from laser_trim_analyzer.export.evidence import (
        build_summary_text, compute_recent_means, export_evidence_pack)
    from laser_trim_analyzer.ml.manager import get_model_drift_status
    export_evidence_pack(db, DENSE, out / f"evidence_{DENSE}.xlsx")
    manifest.append(f"evidence_{DENSE}.xlsx | the model export, every sheet")
    means, meta = compute_recent_means(db, STALE, with_meta=True)
    txt = build_summary_text(STALE, get_model_drift_status(db, STALE),
                             recent_means=means, recent_meta=meta)
    (out / f"copy_summary_{STALE}.txt").write_text(txt)
    manifest.append(f"copy_summary_{STALE}.txt | suspect-exclusion disclosure expected")
    print("saved evidence + summary")

    (out / "MANIFEST.txt").write_text("\n".join(manifest) + "\n")
    print(f"\n{len(manifest)} artifacts -> {out}")
    if missed:                                   # a page not drawn is a failed run, never a quiet line
        print(f"FAIL | pages not drawn: {', '.join(missed)} (MANIFEST.txt says why)")
        return 1
    return 0


def refuse_production_db(db_path: Path) -> str | None:
    """The one database this harness must never open.

    Opening it is a WRITE: DatabaseManager's engine setup commits index creation into the file.
    Three separate sessions opened the real DB by accident on 2026-08-31 -- every one of them
    through the no-argument default that used to live below. There is no legitimate harness use of
    the production file, so this refuses it even when passed explicitly. Returns the error text,
    or None when the path is fine.
    """
    if _db_guard.is_production_db(db_path, REPO, by_name=True):
        return (f"FATAL | {db_path} is the PRODUCTION database and opening it "
                f"WRITES to it.\n"
                f"      | make a copy and pass that instead:\n"
                f"      |     cp data/analysis.db /tmp/qa_copy.db\n"
                f"      |     python scripts/chart_qa_render_all.py "
                f"qa_output /tmp/qa_copy.db")
    return None


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: python scripts/chart_qa_render_all.py OUTPUT_DIR "
              "/path/to/COPY_of_analysis.db\n"
              "(the DB argument is required — the harness refuses the "
              "production database)")
        raise SystemExit(1)
    db_arg = Path(sys.argv[2])
    err = refuse_production_db(db_arg)
    if err:
        print(err)
        raise SystemExit(1)
    raise SystemExit(main(sys.argv[1], db_arg))
