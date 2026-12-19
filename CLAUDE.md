# Claude Code Configuration for Laser Trim Analyzer V5

## Session Checklist

**Before starting work:**
1. **Set up Git credentials** - Only if a token really exists: `[ -f .env ] && . ./.env && [ -n "$GITHUB_TOKEN" ] && git remote set-url origin "https://${GITHUB_TOKEN}@github.com/Jb631/laser-trim-ai-system.git"`. There is normally NO `.env` — then do nothing: the remote stays `https://github.com/Jb631/laser-trim-ai-system.git` and the macOS keychain authenticates it. (The old one-liner could leave the remote as `https://@github.com/…` with an empty token, and the next push failed — TRACKER H1, amended 2026-09-24.)
2. Read `TRACKER.md` FIRST — what is open, in what order, and whose move it
   is. Update it in the same commit as any work that changes an item; a
   finished item is ticked and moved to "Done recently", a new one is added
   under its workstream. Then read `BRING_TO_WORK.md` for the step-by-step
   instructions at the work machine. Session notes,
   plans, and specs were purged from the tree on 2026-08-28; they remain in git
   history — recover any with `git show 4c6ebd8:docs/SESSION_2026-07-13B.md`
3. Continue from where we left off - don't start new work without checking progress
4. Explain code changes so James can learn and modify things himself

---

## Project Overview

**Laser Trim Analyzer v5** - Production quality analysis platform for potentiometer laser trim data.

### Key Features
- **5 pages** (`gui/qt`): Overview, Model, Findings, Process, Settings -- the one app since 2026-12-17
- **Final Test support**: Parse and fuzzy-match post-assembly test files to trim data
- **Operational intelligence**: Near-miss detection, cost impact analysis, linearity prioritization
- **Cpk/Ppk** process capability per model
- **SQLite database** with SQLAlchemy 2.0 ORM
- **Excel-only export**: a model's workbook (Model page) and the plant summary (Overview ▸ Export summary)
- **Per-model ML**: threshold optimization, drift detection (CUSUM + EWMA), statistical profiling, failure prediction

### Source Code
- **Main code**: `src/laser_trim_analyzer/`
- **Entry point**: `src/laser_trim_analyzer/__main__.py`

---

## Commands

```bash
# Run the app (the PySide6 screens; the ONE app since 2026-12-17)   Windows: run_new.bat   Mac: launch_new.command
python -m src

# Install dependencies
pip install -e .
```

---

## Project Structure

```
src/laser_trim_analyzer/
├── __main__.py          # Entry point: the app's screens (gui/qt)
├── config.py            # Configuration
├── core/
│   ├── parser.py        # Trim file parser
│   ├── final_test_parser.py  # Final Test parser
│   ├── processor.py     # Analysis processor
│   ├── analyzer.py      # Sigma/linearity analysis
│   ├── unit_track.py    # A unit's chart: grading, loading, the offset sentence
│   ├── quality_logs.py  # The quality logs (inspection, RMA, turnback, MRB)
│   ├── reread.py        # Re-read the stored files a parse or grading fix changes
│   └── models.py        # Data models
├── database/
│   ├── manager.py       # Database operations
│   └── models.py        # SQLAlchemy models
├── gui/
│   └── qt/              # THE APP (PySide6): *_data.py are pure Python (no Qt) and hold every
│                        #   figure; *_page.py only draw them. (The V5 screens and the V6
│                        #   CustomTkinter screens were removed on 2026-12-17, K7/K8.)
├── ml/
│   ├── predictor.py           # Per-model failure prediction
│   ├── threshold_optimizer.py # Per-model threshold optimization
│   ├── drift_detector.py      # Per-model drift detection
│   ├── profiler.py            # Per-model statistical profiling
│   └── manager.py             # ML orchestration
└── export/             # Excel: evidence.py (a model), overview_summary.py (the plant), excel.py
```

---

## Development Rules

### Core Principles
1. **Fix existing code** - Don't create unnecessary new files
2. **All features must work** - No partial implementations
3. **Self-contained deployment** - No external config files
4. **Keep it simple** - Avoid over-engineering
5. **James's own deployment stays git pull + pinned venv** (run_new.bat since
   2026-12-17, run_v6.bat before it; James, 2026-07-16) — do not propose replacing it.
   **James is the only user** (2026-12-17: "im the only one who uses the app, no coworker
   ever got the app"). The coworker .exe, its build script and its self-check were deleted
   that day (K8); do not bring packaging back unless he asks. A copy of `data\` carried to
   another computer still opens the database beside the app (`config._database_on_this_computer`).

### The test suite is the gate (2026-09-20)

    python scripts/run_test_gate.py          # every tests/test_*.py, one file per process, ~3-5 min

**The suite was never slow — it HUNG**, at >100% CPU, which looks identical to slow. The cause was a
session-scoped `tk_root` fixture leaving two or three live CTk roots in one process, so `update()`
never returned. Fixed 2026-09-20 (`7d8a91e`); since 2026-12-17 (K8) there is no Tk in the app or its
tests at all, and the new screens' tests draw off-screen, so a gate run no longer takes the Mac's
focus. The whole suite is about 2,600 tests in a few minutes, so **run all of it** — a hand-picked file
list is what let two broken tests reach `main` on 2026-09-20. `run_test_gate.py` runs one file per
process with a hard time limit (a hang is killed and named), reads counts from junit, and treats a
file that collected nothing as a FAILURE.

Two more traps this repo has fallen into, both now fixed but worth knowing:
* `pytest -q` used to print NO pass count at all (`addopts` already carried `-q`, so `-q` again meant
  verbosity -2). Read counts from the junit `<testsuite>` element, never from a piped tail.
* `tests/test_parse_all_models.py` (645 real files) compared only whether each file parsed, not the
  numbers, while two documents described it as a full diff. It compares every frozen value now; if it
  fails, refresh only the entry that moved and say why in the commit.

### Customer data never reaches a commit

`Work Files/` holds the owner's real backlog export: customer names, PO numbers, unit prices. None of
it may appear in code, a test, a fixture or a commit message — and "just as an example" is how it got
in on 2026-09-20 (Claude used a real model/price pair in a brief; an implementer transcribed it).
Example data is INVENTED. Before any push:

    python scripts/check_no_customer_values.py            # origin/main..HEAD; prints WHERE, never the value

### QA Sweeps (mandatory before calling any change done)
Two standing harnesses exercise the whole app against a COPY of the real DB —
run BOTH after any change to charts, queries, exports, or page data-loaders.
The DB argument is REQUIRED and both harnesses REFUSE `data/analysis.db`
itself (they open their target read-write; three sessions opened production
by accident in one night before the refusal existed):

    cp data/analysis.db /tmp/qa_copy.db
1. `python scripts/chart_qa_render_all.py qa_output /tmp/qa_copy.db` —
   renders what the app draws: a unit's chart through the unit window's own
   function (fail-heavy, every track of a multi-track unit, one with its final
   test beside it, a failing final test — all resolved by query) and every page
   off-screen, five real-data model variants. No window opens.
   INSPECT the output PNGs; don't just check it ran. Both harnesses write to
   `qa_output/` (gitignored) — a sweep must never leave modified tracked
   files behind.
2. `python scripts/app_qa_sweep.py /tmp/qa_copy.db` — 190+ feature/invariant
   checks (dashboard vs raw SQL, verdict-vs-failpoint consistency, export
   schemas/row counts, pipeline on test_files, ingest guards). Exit code =
   FAIL count. Delete the copy when done.
Weak assertions are forbidden in the sweeps: a check that can pass on an
ERROR result is a bug (that exact pattern let a missing dependency read as
green once). New features get a sweep entry in the same commit.
5. **UI thread discipline** - workers never touch a widget; slow work goes through
   `MainWindow.background(work, then)` and comes back on the window's thread through a
   queued Qt signal (`gui/qt/app._Bridge`)
6. **Domain rule** - linearity is the zero-tolerance customer disposition;
   sigma is an internal drift-watch signal, never a rejection
7. **Final-test grading** (James, 2026-09-13) - the disposition is the APP's
   corrected per-point grade, restricted to the cells the sheet grades (the
   column-I flag block, else the "# of elements to ignore" counts). The
   sheet's own PASSED/FAILED is stored as a reference only and must never
   overwrite it — "i dont want to just copy the excel, i want to grade the
   error and correct the offset but if cells should be ignored then we should
   ignore those cells." Blank cells are ungraded, never 0.0. One grading body,
   `core/ft_regrade.grade_ft_track`, shared by the processor and the re-grade
   repair pass.
8. **Dollars lost at final test** (James, 2026-12-17: "Each failed unit once")
   - failed UNITS x unit price x cost ratio, never failed tests: a unit that
   failed three times is charged once, one that failed then passed is not. One
   rule, `core/cost_priorities.lost_at_final_test`, for every screen.

### What must never be stored (hard-won, 2026-09-20)
- **A blank measurement is ungraded, never 0.0** — dead centre of the band is the most flattering
  value a zero-tolerance metric can hold.
- **A file with no cut is not a trimmed unit.** Laser 1 writes a `Lin Error` sheet even when no cut
  was made (the blank template: measured == theory). 1,182 tracks were stored as flawless linearity
  PASSes that way (1,180 laser 1, 2 laser 2, none laser 3). They take the UNTRIMMED path, and carry
  no laser pass.
  The same file by another route (2026-12-18): the read-voltage column BLANK and the sheet's error
  = 0 - theory. 2,956 more were stored as failed trims; `_lin_error_has_no_read_voltage` routes
  them the same way.
- **A point past the unit's angle is not a sweep point — and nothing else is dropped** (laser 2
  and 3; James, 2026-12-18: "i would only drop points that are past the angle or 10v"). On those
  sheets the theory column is the angle in volts, so a last row whose theory is above the sheet's
  own `test volts` (B13) lies past the end of the angle; such rows carry limits and units failed
  on them. `trim_passes.rows_in_angle` drops them (up to 8, beyond 0.0001 V at 10 V — a last
  point that reads 10.0000 is the END of the angle and stays). It does NOT matter whether the
  sheet's `#ofLinPoints` counts the row: the first version of this fix cut at that count, which
  dropped real points inside the angle (7281) and kept counted points past it (8863). A row
  inside the angle is graded whatever it holds, until James rules otherwise (TRACKER G9c:
  7065-1's last row reads 0 V).
- **A parse or grading fix changes nothing already stored.** Say so, and give the re-read:
  `core/reread` (Settings ▸ Read again what the fixes change) picks the affected files out of the
  stored numbers and runs them through the ingest. Extend it when a fix changes what a file reads as.
- **A record that failed processing is not a measurement.** ERROR rows carry the analyser's `999.999`
  marker; `core/model_stats.failed_processing_statuses()` is the ONE definition — filter with it
  before averaging anything.
- **A failure must never look like a result.** An analyzer that crashes is named in `facts["errors"]`;
  a loader that fails is named in a banner, never rendered as "no data"; a long run that half-worked
  says how many models failed.
- **A pass rate is a verdict against a TEST.** 17 (model, track, laser) groups are graded against two
  or more limit tables inside one year, so never compare pass rates across a table change — the
  `limit_tables` analyzer reports them, and `ink_target` holds the table (and the station's
  final-resistance window) constant.

### Code Style
- Type hints where practical
- Logging with `logging` module
- SQLAlchemy 2.0 syntax (`case()` not `func.case()`)

### Database
- SQLite at `./data/analysis.db`
- User settings at `./data/config.yaml` (self-contained deployment — see
  `config.py`; it is NOT under `~/.laser_trim_analyzer/`)

---

## Active Development

### V5 — Released (tag `v5.0.0`, 2026-04-16)
`pyproject.toml` is at `version = "5.0.0"`. Main has continued past the tag with bugfixes, drift-tab redesign, and Trends consolidation work.

**One app (K7/K8, 2026-12-17):** `python -m src` IS the new screens; the V5 screens, the V6
screens, the classic launchers and the .exe packaging are gone ("i dont want 2 or 3 apps living
inside each other"; "no coworker ever got the app"). Settings carries every classic tool, and the
quality logs are read in (one file each, `core/quality_logs`). No test opens a Tk window.

**The new screens (K5, 2026-12-16):** `gui/qt` — Overview, Model, Findings, Process, Settings in
PySide6, on the same rules and the same database as V6 (`python -m src`). Rules that came with
them: a page's figures live in a pure-Python data layer (`model_data.py`, `overview_data.py` — no
Qt, tested without a window); slow work runs on a thread and comes back through a queued Qt signal
(`app._Bridge`), never touching a widget from the worker; tests drive the pages with
`QT_QPA_PLATFORM=offscreen` (no window, no focus steal). Since K7 their Settings carries the
maintenance tools too.

**Before that:** V6 (CustomTkinter) was the daily app from 2026-08-29 until the new screens
replaced it; its code was removed on 2026-12-17 (K8) and lives in git history (`c9348cc` is the
last commit that has it). V5 went the same day (K7). Remaining: work-machine data scripts per BRING_TO_WORK. (LTS3 validation is DONE — 547 real System C files processed through 2026-08-19 with 0 errors; verified 2026-09-18.) Older plans live in git history at `4c6ebd8` under `archive/completed_docs/`.

### V4 Upgrade — Operational Analytics & Data Quality — **COMPLETE**
**Plan/Tracker:** `git show 4c6ebd8:archive/completed_docs/UPGRADE_PLAN_V4.md` (and `UPGRADE_TRACKER.md`)

V4 transformed the app from a measurement recording tool into an operational root cause identification and cost impact analysis platform. All four phases complete:
- **Phase 1:** Data Foundation (parser filtering, cleanup, indexing, validation)
- **Phase 1.5:** Dashboard & Chart Fixes (Pareto, P-chart, layout, focus panel)
- **Phase 2:** Operational Analytics (pricing, near-miss, cost dashboard, trends filters)
- **Phase 3:** Predictive Improvements (FT fuzzy matching, Cpk, ML staleness)
- **Phase 4:** Operational Integration (executive export, screening recommendations)

### Per-Model ML System — **COMPLETE**
Per-model ML is fully implemented: threshold optimization, drift detection, statistical profiling, and failure prediction using Final Test data as ground truth. Train models in Settings page.

Design docs live in git history at `4c6ebd8` under `archive/completed_docs/`.

---

## Domain Context

**Product:** Potentiometers (variable resistors) for aerospace/defense customers
**Company:** AS9100 certified manufacturer, VC/PE owned
**Key process:** Carbon track elements are laser-trimmed to achieve linearity spec, then units go through final electrical testing
**Critical issue:** High failure rate at final linearity testing (~40% fail+warning). Most expensive place to catch defects because maximum labor/material already invested.
**Laser numbering (James, 2026-09-20):** the shop's numbers do NOT follow the code's
letters. **Laser 1 = `LTS` = System B. Laser 2 = `DLTS` = System A. Laser 3 = `LTS3` =
System C.** When writing to James, say "laser 2 (DLTS)" — never translate A/B/C to 1/2/3.

**BOTH machines record per-position trim data, in different places** (James, 2026-09-21:
"i think it does in the trimvolts sheets?" — he was right, and this file said otherwise).
* **Laser 2 (DLTS)** puts it in COLUMNS of the pass sheet: cut length, trim current,
  predicted/used delta, target and measured output at each position. Captured since
  2026-09-18 — and the cut-length column turned out to carry no signal (near-constant
  within a pass, correlation +0.02 with the change in error there).
* **Laser 1 (LTS)** puts it in the **`TrimVolts N` sheets** — **captured since 2026-09-24**
  as `trim_passes.increment_volts` (one list per engaged position, zero padding dropped;
  `[]` = a position the pass never reached; SQL NULL = not captured), with
  `increment_volts_first_row` and `increment_volts_truncated` (`core/trim_passes.py`).
  Layout (measured on all 6,264 local sheets): one COLUMN per engaged position, one ROW
  per laser increment, each cell the output voltage after it; `TrimVolts N` exists iff
  `Trim N` does. **Column k is position (start + k)**, where start is `Points From Start`
  when the file names both `Points From Start` and `Points From End`, else `Initial
  Points Ignored` — the machine's own `VOLTAGES` sheet confirms it on 6,263 of 6,263
  passes (the ignored-count rule alone misplaced 36 passes of 8340-1 by one). The last
  reading is the LIVE value during the cut, NOT `Trim N`'s verification sweep (ratio
  0.94-1.23) — never use them interchangeably. 11 local sheets hit the old .xls
  256-column limit and are flagged truncated. So laser 1 records the material's RESPONSE
  CURVE to being cut — exactly what a cut-length model needs. Files stored before
  2026-09-24 get their curves from `scripts/backfill_increment_volts.py` (James runs it
  at work). Laser 3 has laser 2's per-position columns instead (checked 2026-09-23).

**And laser 3 writes laser 2's sheets, not laser 1's** (James, 2026-09-20: "laser 2 & 3
use the same style sheet not 1 & 3"). Several comments in this repo claimed the opposite.
The data settles it: all 547 LTS3 tracks carry `track_id = 'TRK1'`, which only the System A
reader produces, and LTS3 filenames follow the DLTS convention (`..._TEST DATA_...`), not
the LTS one (`..._TA_Test Data_...`). `System C` is only an IDENTITY label applied from the
folder name — `parse_file` passes the detected FORMAT to `_extract_tracks`, so an LTS3 file
is read by the System A reader. Never pass `SystemType.C` to an extractor: the dispatch
sends everything that is not A to the System B reader, and an A-format file read as B does
not raise, it produces wrong numbers. Pinned by `tests/test_laser3_is_read_like_laser2.py`.
**Cut length is TWO different quantities** (2026-09-20, James asked what "4100" was).
The `Trim Parameters` sheet labels it `Laser Cut Length (mm)` on laser 2 (DLTS) — real
millimetres, 0.55 / 0.75 / 0.88 — and `Laser Cut Length` with **no unit** on laser 1 (LTS),
where the values are raw machine counts in the thousands (2,950 / 4,000 / 4,100). Never pool
them and never call laser 1's number "longer" or "shorter": nothing in this codebase has
established its scale. `Trim Volts` is a SEPARATE field on the same sheet — the cut setting
is not a voltage. Laser 1 also carries `High Cut Length` / `Low Cut Length`, a different pair
again (constant at 2,950 on 8232-1 while `Laser Cut Length` moved 4100 → 4000), so name the
field you mean.

**Data note:** Same serial number can appear multiple times — this is VALID (unit trimmed multiple times). Do not treat as duplicates.
**Linearity spec:** Zero-tolerance — every single measurement point must be in-spec. This is a customer requirement, not configurable.

---

## Session Notes

Session logs through 2026-07-13 are in git history at `4c6ebd8` under
`docs/SESSION_YYYY-MM-DD.md`. The tree no longer carries them.
