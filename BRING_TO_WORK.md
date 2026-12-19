# Taking the app to work — first-day checklist

## ⚡ 2026-12-18 night — three grading fixes, and one button to apply them to what is stored (pull, then one run)

You asked whether a file saved with the wrong offset is graded as a fail. It is not — the app
finds its own best offset on every track and never uses the file's. But checking that against
every stored track found three real errors. They are fixed in the code; **the rows already in
your database do not move until their files are read again**, which is step 2.

**Pull first, even if you pulled on the 18th.** The version pushed earlier that evening
(`1eb4331`) cut laser 2 and 3 sheets at their own point count. Your ruling — "i would only drop
points that are past the angle or 10v" — replaced that: it is now the theory voltage that decides,
nothing else. Do not run step 2 on the earlier version.

1. Close the app, then `git pull`, then `run_new.bat`.
2. **Settings ▸ Database ▸ Read again what the fixes change…** It looks through the stored
   files (about a minute), then asks, with the numbers. On the 11 Dec database:
   - 2,956 laser 1 (LTS) files with no cut and no read voltage, stored as failed trims — they
     become untrimmed units (8340-1, 8340, 8415-1, 8340-3 are most of them);
   - 4,513 laser 2 and 3 files with points past the unit's angle — a theory above the sheet's
     test voltage (8492, 8863, 8074, 8877, 7539-2, 7281…). 1,283 tracks fail only on those
     points and pass without them (8492 455, 8863 177, 8074 173);
   - 98 laser tracks and 79 final tests stored as failed that an allowed offset passes.
   Say yes on the plant network (off it, nothing can be reached and nothing changes). It is the
   same reading the Process page does, a little over an hour for the lot; **Stop is safe** — what
   is written stays written, and pressing the button again carries on with what is left.
3. The line it ends with says what moved: how many that failed now pass, how many are now
   recorded as not trimmed, how many read the same verdict, how many could not be reached (off
   the network) and how many were found but could not be read (the log names them; press the
   button again, and if it no longer counts them, **Retry files that could not be read…**). Files
   that read the same verdict are expected: most units did not fail on the point that is dropped,
   so the verdict stays and the stored sweep is one to four points shorter.
4. Laser pass rates move on the models above, and 8492's files stop reading as suspect. Nothing
   at final test moves except the 79.
5. **What your ruling settled, and the one thing it leaves** (TRACKER, section G):
   - a counted last point past the unit's set length is past the angle — dropped (was G9b);
   - a limit row whose two limits are the same number (G14: 7965 on laser 2 has failed every unit
     since 2013 on one such row) and a graded point with no reading (G16) are inside the angle —
     not dropped, they fail as before. You said you would get copies of those models;
   - **G9c, for you to look at:** 7065-1 and 7063-A on laser 2. The sheet says 168 points; the
     machine wrote a 169th row, inside the angle, that reads 0 V where 9.57 V is expected. All 72
     units are stored as failed and stay failed under your rule; 18 fail for that row alone.
6. **Five files I need a copy of** (G15): the four 8914 final tests of 14-20 April 2026 and the
   7705 final test of 25 November 2026 (the "blue" one, 12:56 PM). The app reads their limits as
   (−tolerance, 0), so every point fails; I cannot see why without the sheets. Copy them into
   `Work Files` on the laptop (never into git) and tell me.

## ⚡ 2026-12-18 — the screen with every station (pull, then `run_new.bat`)

You were right: the "Where the loss is" screen I showed you on 16 Dec was never built into the
app. It is now.

1. Close the app, then `git pull`, then `run_new.bat`. The logs you pointed it at stay read in.
2. **Overview ▸ Station by station** (the second button above the list): seven cards across the
   top in your order — element plate, element machined, laser trim ⇄ sub-assembly, final test,
   final inspection, returns — each what was lost of what was checked, and the rate. Below them,
   every model at every station: lost of checked, the rate and a bar, red for the three models
   losing the most at that station, and where each model ranks.
3. **Click a card** to rank the models by that station (worst first); click a heading to do the
   same by any column. Hover a card for where its number comes from. The period buttons apply.
4. A card counts every row of its log; the list shows only models the app has trim or test files
   of — so a card can be more than its column adds up to (housings and other part numbers).
5. If a card says "not read in yet", that log has not been read: Settings ▸ Files to read.

## ⚡ 2026-12-17 night — one app in the code too (pull, then `run_new.bat` as before)

You said no coworker ever got the app, and the .exe was the only reason the V6 screens and the
packaging stayed in the code. They are gone.

1. Close the app, then `git pull`. Run **`run_new.bat`** as before — nothing changes in how you
   start it, and the database is not touched.
2. `--v6` is gone: `python -m src --v6` now says the V6 screens are retired and opens the app.
   `scripts\build_exe.ps1` and the `packaging` folder are gone too (the 2026-09-30 section below
   is kept only as the record). The `.venv` still holds CustomTkinter from before; it is simply
   no longer used, and nothing needs uninstalling.
3. **A unit's chart says why an offset cannot save it again.** Open a failing unit from a model's
   Units or Final test list: the line above the chart now ends with the reason ("Why offset can't
   fix this: clearing point #… needs an offset ≥ …, but point #… only allows ≤ …"), as the V6 chart
   did. On a final test the app passes but the station failed, it says that instead.
4. **Overview ▸ Export summary** (new, beside Copy rows): an Excel workbook of the period on screen
   — a Summary sheet with the four figures and the words under each, then the lists (model by
   model, station by station, month by month, drift watch), the same numbers as the screen, numbers
   you can add. It replaces V5's "Export Summary", which counted files, not units.
5. **Overview ▸ Drift watch** (new, the fourth list): the models the drift watch flags NOW, worst
   first — state, which measurement, a step change or a slow drift, its normal level beside its
   recent one. V6's drift tab showed this; the new screens had dropped it. If the line under it
   says the watch was never trained: Settings ▸ Retrain the drift watch.
6. **A model's lot charts** leave out a lot far from all the others, once, and say so ("1 outlying
   lot left out"). 6607's trimmed resistance now reads 4,564 .. 5,292 Ω instead of -1,349 ..
   11,537. Worth a look: 6607's files of 18 Apr 2018 (laser 2, six units at 30-35 kΩ).
7. **A file that failed to read says why** on a model's Units list ("no: failed to read — …").
8. **Charts to PDF** (new, on a model's Units and Final test lists): click the rows you want
   (Shift-click a run, Ctrl-click to add one), then Charts to PDF — one PDF, a page per unit, the
   same chart as double-clicking the row. Pick nothing and it takes every row the list shows (up to
   500; narrow it with the search or a lot dot first). A row with nothing to draw is named, with
   why, on the file's last page.
9. **Overview ▸ Month by month** now has a chart over the list: each laser's, all lasers', and
   final test's final yield, a bar a month, oldest on the left (V6's company trend, but counting
   units, not files). A faint bar is a month with fewer than 10 units; a tick is a month with none.
   Hover a bar for its figures; click it to find its row. Try the All period too.

## ⚡ 2026-12-17 evening — one app, and your quality logs in it (pull, then `run_new.bat`)

You asked for no "2 or 3 apps living inside each other", and for your logs, which "all live in
different places at work". Steps 0-10 of the section below still stand; this comes after them.

1. Close the app, then `git pull`. **`run_v6.bat` and `run_v5.bat` are gone** after the pull: if
   you have a shortcut to either, point it at **`run_new.bat`** — the one launcher now. The
   database gets two new tables by itself the first time the app opens; there is nothing to run.
2. **Settings ▸ Files to read ▸ Quality logs:** "Choose file…" on each of the four rows —
   inspection reports, the RMA list, the element turnback log, the MRB log — wherever each one
   lives at work (a network path is fine). Each row then says when it was read and how many rows
   were counted, or, in red, why it could not be read (what was read before stays).
3. **Process ▸ Process new files** reads your folders, then every log that changed since it was
   last read (an unchanged log takes no time). It never writes to a log, and a log open in Excel
   can still be read. When a newer copy appears beside the one you chose (`..._v10.xlsx` next to
   `..._v9.xlsx`), its Settings row offers it; the app never switches by itself.
4. **Overview:** the list under the four figures switches three ways:
   * **Model by model** — as before, plus each model's losses at element plate, element machined,
     sub-assembly, final inspection and its returns (at the right; scroll on a laptop);
   * **Station by station** — the line in your order as seven cards, and every model at every
     station below them (rebuilt 2026-12-18 as the screen you saw on 16 Dec: see the top of this
     file). Laser trim and final test are the app's unit rule; the rest are the logs;
   * **Month by month** — trim yield on each laser and all together, and final test, per unit,
     for at least the last 12 months.
5. **A model's page** has a new tab, **Inspections & returns**: every log row for that model,
   newest first. Its Excel export has the same sheet.
6. **Settings now holds every classic tool:** Prices and active models (the backlog upload),
   Model specs, Drift alerts, Training, Database (clean-up, skipped and unreadable files,
   findings, statuses, missing tracks, the final-test re-grade with Stop). One long job runs at a
   time, and the window will not close while one runs.
7. **Returns, how they are counted:** a return counts when it came back for a problem with the
   unit. Never-received RMAs are not counted (your rule). The others not counted are MY reading of
   the log's own labels — paperwork, the customer's side, not decided yet — and Station by
   station shows each beside the count. If a label is sorted wrong, tell me which.
8. **What went with the V5 screens:** the V5 Dashboard's "Export Summary" workbook and the Trends
   PDFs. V6 never had them either. They used the old per-file figures, so they were not carried
   over as they were; say if you want either back, on the unit rule.
9. ~~In an emergency only, the V6 screens still start with `--v6`.~~ Retired the same night: see
   the section above.
10. **Tell me what is wrong or missing** — a station, a number you do not recognise, a log that
    will not read.

## ⚡ 2026-12-16/17 — the new screens, yield per unit you can check, and dollars per failed unit (pull, then `run_new.bat`)

0. **First, which database.** The one at home (`data/analysis.db` on the Mac) already has both
   one-time link repairs. Carry it back ONLY if the work laptop has processed no files since
   11 Dec 2026 — otherwise those rows would be lost; carry it with `scripts\snapshot_db.py`, never
   by syncing the folder. If the work laptop has processed files since then, keep its own
   database and do step 9 after step 2. Either way, close the app and back up first:
   `.\.venv\Scripts\python scripts\snapshot_db.py data\analysis.db data\analysis.before-upgrade.db`
   (the first start below moves the lettered final-test links once, by itself).
1. `git pull` in `C:\dev\laser-trim-ai-system`.
2. Double-click **`run_new.bat`**. The first time it installs one library into the `.venv` you
   already have (PySide6, about 85 MB — it needs the internet or the proxy once, like the first
   install did). If that step is refused, nothing else is touched: `run_v6.bat` still opens the
   screens you know, and tell me what the message said.
3. The window opens on **Overview — "Where the loss is"**: final yield per unit at laser trim and
   at final test for the last 90 days, and every model on one list under them. Change the period
   at the top right. Double-click a model.
4. On a **Model** page: click the model's name (or Ctrl+K) to open another. Click a measurement
   on the left list to chart it; click a lot on the chart, or a bar of the spread, and the Units
   list opens on just those readings. The tabs across the top (Summary · Units · Final test ·
   Smoothness · By month · Findings) are the export's sheets, live: click a column to sort, type
   to search, "Copy rows" to paste into Excel, "Export to Excel" for the whole workbook.
   Double-click a unit for its chart; Save… writes PNG, PDF or SVG.
5. **Check a number yourself.** On the Units tab, "Counts in yield" says yes or why not, and
   "Unit" names the unit (name · shop number · day). Copy the rows into Excel, keep the rows that
   say yes, count the distinct Units: that is the units figure on the Laser trim card (All).
6. **Process** reads your folders exactly as before. **Settings** holds the folder list and a
   button to the classic screens, where per-model specs, model training, alert thresholds, the
   backlog upload and clean-up still live.
7. What changed in the numbers (K1-K4, already in `run_v6.bat` too): yield is per unit at both
   stations; 8508's four tracks are one unit; a final-tested unit passes only when every kind of
   test it needs passes. The models that move are listed in `TRACKER.md` under K4. The model
   export's Monthly summary now leads with units.
   **First-pass can be higher than final yield at final test, and it is not a mistake:** a
   unit's result is its last test, so one that passes and then fails a re-test is a failed unit.
   The card says how many did that ("46 passed, then failed a re-test" for the 90 days to
   11 Dec). The export's Monthly summary shows the same two columns without that count.
8. **The dollars lost at final test charge each failed unit once** (your ruling, 2026-12-17; also
   in `run_v6.bat`). A unit that failed three times is charged once; one that failed and then
   passed its re-test is not charged. The figure reads about half what it did (320 failed units
   against 630 failed tests in the 90 days to 11 Dec). Where it shows: the new Overview's tile and
   its "Lost at final test" column (now for the period you pick), the classic Overview's header
   and a model's detail ("2 units failed final test"), and the classic Dashboard's priorities
   panel ("Units failed"). A cup's or track's row says "counted under" its model. The old V5
   screens and the Excel executive summary still show their laser-trim cost, a different figure.
9. **D3 is done** on the database at home (the current work database, 2026-12-17): the final-test
   links were repaired. If you keep the work laptop's OWN database (step 0), run the same thing
   there once, with the app closed (about 4 minutes; it asks before writing; answer y):
   `.\.venv\Scripts\python scripts\repair_trim_ft_links.py data\analysis.db`. It moves far
   more than the 4 links D3 named — at home it re-pointed 748 and linked 1,168 more, removing
   none. If you carry the home copy back, nothing to do.
10. **Last: tell me what is wrong or missing on the new screens — or that they are fine.** That is
   the end of the upgrade, and only you can say it.

## ⚡ 2026-10-04 evening — option B: the Overview as a list with its detail, a status bar, and a finish pass (pull, then look)

You said TMOG "feels more like a finished peice of software", picked B, and Marcellus for titles
("6"). After `git pull`:

1. **Top bar**: the app's name in Marcellus; Overview · Models · Settings sit right beside it, each
   with an icon; the blue "Process new files" keeps its place on the right. A page that is on the
   bar no longer repeats its name as a big title; a page that is not on it (Process, Findings,
   Company trends) shows its name at the top in the title font.
2. **The Overview**:
   - one line on top: "13 models need a look · $… lost at final test in the last 90 days · newest
     file 29 Sep 2026" — the dollars are final-test fails × the model's price × the cost ratio,
     across every model with a price (the Company trends formula, on the Overview's own 90 days);
     with no prices loaded it says where to add them, never "$0";
   - the yield-by-laser chart as a strip, always visible;
   - a **list** on the left (it replaces the cards the section below describes) — the models
     that need a look, then everything else — under named
     columns. You asked of its first version, "these little charts and % dont mean anything?",
     and picked C from three rows drawn on your data. Each row now says **what changed**: why a
     model is flagged, in red ("2 recent runs failed 74%", with "usually 36%" quiet under it), or,
     for the rest, the change against the year before ("down 6 pts"). Next to that are **twelve
     months of pass % as bars** on one scale for every row: the months the 90 days cover are
     bright, the rest are grey, and a month with no units is a faint dash. Last is the **90-day
     pass %**;
   - click a row and its **detail** fills the right: pass meter, why it is flagged, 12 months, the
     facts (units, lasers, signal, dollars, newest file) and "Open full page ›".
3. **A status bar on every page**: database OK, models, newest file, drift watch current (or
   updating), files skipped, and the progress of any run while it runs.
4. **The finish pass** fixes the rough edges seen in the 2026-10-04 screenshots:
   - one date format ("29 Sep 2026") everywhere, including the backlog's upload date, a saved
     unit chart, and the final test's day on a unit chart with "Final test overlay" switched on;
   - numbers shown together share one precision;
   - buttons look like buttons, and dropdowns match the theme;
   - the Model page's name is in the title font; its tabs are left-aligned and clearer, with one
     headline and one facts line above the chart (the station-spec notice is one quiet line that
     opens);
   - fail-rate charts stop at 100%, and the company chart shows month names;
   - the Process page lists its folders one per row and drops its duplicate run button;
   - "Company trends" is that page's name everywhere, and prices are added in Settings → Backlog.
5. **On the Mac only**: the app's own fonts now load — titles in Marcellus, everything else in IBM
   Plex. It had been drawing in a fallback font.
6. **One fix to a document you hand out**: the Model page's "Export charts (PDF)" graded each unit
   on its offset alone. On a unit the analyzer had rotated, it could mark fail points on in-spec
   readings and stamp FAIL on a passing unit. It now grades exactly as a unit saved from its own
   chart window does (those were always right). If a PDF of many charts ever showed a unit as
   failing that the app called passing, export it again.

Nothing to run at work beyond the usual `git pull` and start.

## ⚡ 2026-10-02 evening — the new look: a top bar, the Overview, four tabs per model (pull, then look)

You said: "im just not happy with the app, there is so much going on its hard to see what is
what". You picked Graphite, the Overview with every card that has a reason, layout C for a model,
and retiring Triage. All of it is in, and it comes with the same `git pull` as the drift section
below. The app still rebuilds its drift state once at its first start.

What you will see:

1. **A top bar instead of the sidebar.** It has Overview · Models · Settings, and one blue button,
   **Process new files**. The button runs your remembered folders, as Home's button did, on the
   Process page. That page holds both runs: the remembered folders at the top, "A specific folder"
   below.
2. **The Overview** is the page the app opens on.
   - At the top, **"Yield by laser — last 12 months"**: the Company trends chart, each laser
     and the company, month by month — laser 1 lime circles, laser 2 teal squares, laser 3
     purple triangles, the company thick blue. Its yield is now the cards' own (a file that failed
     processing is no longer counted as a failure, nor is a suspect file), so Company trends
     reads a fraction higher than before.
   - **"N models need a look"**: one card per model. On your 30 Sep data there are **13**: the 8
     whose recent runs fail more often than their own history allows, and the 7 the drift watch
     flags (two models are on both).
   - Each card shows the units in the last 90 days, the pass rate in large type, "was X%" (the
     year before), 12 monthly bars, and **in red, why it is there**. A line under the heading
     states the rule. 8232-1 and 8340-1 carry a "hand trim" tag.
   - Under the cards, **"Everything else"**: every other model trimmed in the last 90 days, busiest
     first, marked steady / up / down against the year before.
   - Then two folded lines, **"Other models on file"** (trimmed before the last 90 days) and
     **"Inactive models"** (not trimmed in two years). Click a line to open it.
   - At the foot: All findings · Company trends · Process a specific folder.
3. **Click a card** to open the model's page, on four tabs:
   - **Summary**: one sentence, the chart of what moved, "Also moving", "Worth changing", and
     **All 12 signals ▸** (the old drift table, folded).
   - **Units**: the stats table, the units, smoothness.
   - **Final test**: its units, trim vs final test, the prediction.
   - **History**.

   The 12 pills are gone; their numbers are in "All 12 signals" and on Units. If a part fails to
   load, a red notice above the tabs names it.
4. **Triage is gone.** What it showed is on the Overview. The "Chronically high" strip did not
   come back: on your 30 Sep data, 4 of its 5 models passed 100% over the last 90 days, because
   it judged them on old runs.
5. **Settings → Backlog** has no "Recent days" box any more. Only Triage used it.

It was checked for cut-off text at 100% and at 150% scaling, at 1400×900 and 1280×720. The
colours have only been seen on the Mac. **Tell me what reads wrong.**

## ⚡ 2026-10-02 — drift you can trust (pull, then start the app once)

You said: "im also concerned about dirty data and accuracy of the app telling me things are
drifting". On your database of 30 Sep the app flagged 50 models; most of those flags rested on
evidence that cannot carry an alarm. Four rules now decide what may raise one:

1. **Dirty readings never count.** A file the app marked *suspect* (almost always a linearity
   error more than 10× the spec band — 7539-2's newest run was four files at 6.8 against 0.02) and
   a reading that cannot be real (a resistance of 10 MΩ or more, or zero; a resistance change made
   from one; an electrical angle above 400°) are left out of drift. They stay on file.
2. **One or two units are not a run's verdict.** A run of fewer than 3 units is judged together
   with the next run (when it comes within 90 days); until then it waits.
3. **Only recent evidence alarms.** Runs more than 90 days apart do not add up, and a signal with
   no run in the last 90 days cannot flag the model (2511 was flagged on 2020–21 final tests).
4. **Getting better is not an alarm.** Less error, fewer fails, fewer escapes. Resistance and
   angle still count both ways.

What to do: **`git pull`, then start the app.** About ten seconds after it opens, it rebuilds every
model's drift state once under these rules (the log says *Startup: drift state retrained under
the current rules*) and the page on screen refreshes. Nothing to click, and it happens only once.

What you will see: **far fewer models flagged.** On your database of 30 Sep (the copy you
brought home), 50 → 7: the six the audit called real (8506, 8504-2, 2475-8, 7953-1B, 8889, 7845)
plus 8488B; the six it called false (7539-2, 8902, 7953-1A, 8415-1, 2511, 6952) and the improvement
8877 are gone. Tell me any flag that still looks wrong.

**"Drifting now"** — since the redesign above, the fail-rate half of the Overview's cards — is a
second, separate check (each run's linearity fail rate against its own limit). It already ignored runs of 1–2 units and improvements; it now also ignores
suspect files, and drops a model whose newest bad run is more than 90 days old. On the 30 Sep
copy it goes from 7 models to 8: 8340 (40% → 100% of recent runs failing) and 7458-1 (2% → 14%)
join, because their old suspect fails no longer inflate their baselines; 8340-1 leaves. On a model's
**Drift metrics** tab, a line now says what was left out ("Left out of the drift check: 922
readings from files marked suspect", on 8340-1), and a signal with no recent run says *No lot
since Mon YYYY* instead of a tier.

**Your two answers of 2026-10-02 are in too**, applied once at that same start: **7953A is now
7953-A and 7953B is 7953-B** (every stored row renamed; new files are stored under the hyphenated
name whatever they are called), and on **8232-1 and 8340-1 a linearity error up to 20× the band
counts as a real measurement**, not "suspect" — 359 files of 8232-1 and 50 of 8340-1 come back into
the counts (on the 30 Sep copy). The drift flags stay the same 7.

## ⚡ 2026-09-30 — the app as an .exe for your coworker (you build it at work) — RETIRED 2026-12-17

**Do not run this section.** No coworker ever got the app, so the build, its script and its
self-check were deleted on 2026-12-17 (TRACKER K8). Kept only as the record.

Nothing here changes how YOU run the app: you keep `git pull` + `run_v6.bat`. This makes a second
copy of the app, as a folder with `LaserTrimAnalyzer.exe` in it, that runs on a computer with no
Python. **It has never been built** — the Mac cannot build a Windows program, and nothing was
downloaded there. Your first build at work is the real test; step 7 says what to send back if it stops.

1. **`git pull`** in `C:\dev\laser-trim-ai-system`.
2. **Build it** — in PowerShell, in that folder:

       powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1

   The first time, it installs PyInstaller into the app's own `.venv` — **that is a download from
   PyPI**, the only one. Then it builds (a few minutes), and the built app checks itself with no
   window: it imports every page, draws a chart, reads an `.xls`, trains a small model and opens a
   scratch database — the parts a packaged copy most often lacks. It ends with
   **`BUILT AND CHECKED`**, or it stops and names the reason. It copies no data anywhere and never
   opens your database.
3. **What you get:** `dist\LaserTrimAnalyzer\` — a FOLDER, not one file (`LaserTrimAnalyzer.exe`,
   an `_internal` folder, `READ ME FIRST.txt` for her, `build_info.txt` naming the commit and date).
   **Zip that folder before you start the app from it** — a start creates a `data` folder in there,
   and the zip must not carry one. To try it yourself first, unzip it somewhere else on your laptop
   and do step 4 there: it opens the copy beside it, never your real database.
4. **On her computer:** unzip it into a plain folder on her C: drive, the way yours sits in
   `C:\dev` — for example `C:\LaserTrimAnalyzer`. **Not her Desktop or Documents if OneDrive syncs
   them** (on a work laptop it usually does), and not a network drive: OneDrive and a live 6 GB
   database do not mix — it is how your copy came home as a mismatched set on 2026-09-22. (Her
   `READ ME FIRST.txt` says "the Desktop or Documents is fine"; that line is only true where
   OneDrive leaves them alone — TRACKER I5.) Then make a folder called `data` beside
   `LaserTrimAnalyzer.exe` and copy two files into it from your
   `C:\dev\laser-trim-ai-system\data\`, **with your app closed**: `analysis.db` and `config.yaml`
   (the prices and open quantities live in `config.yaml`). Nothing else is needed — not
   `ml_models`, not the logs.
   - With the app closed, `analysis.db-wal` beside your database should be 0 bytes (or absent). If
     it is not, do not copy by hand: `.venv\Scripts\python scripts\snapshot_db.py data\analysis.db
     C:\somewhere\analysis.db` writes one complete, checked file — copy that one instead.
5. **Her copy opens only her copy.** A packaged build opens the `data\analysis.db` beside its own
   `.exe` and nothing else, whatever `config.yaml` says, and no screen in it can choose another.
   Your `config.yaml` names `C:\dev\laser-trim-ai-system\data\analysis.db`; her app ignores that
   line and says so in her `data\laser_trim.log`. That holds on your laptop too: the `.exe` started
   there cannot reach your real database. To see which database a copy would open without opening
   it: `LaserTrimAnalyzer.exe --check`, then read the `data` line of `check_result.txt` beside the
   `.exe`.
6. **What she has:** the whole app, on her own snapshot of the data — it does not follow yours.
   - She can process the daily files herself: your `config.yaml` carries the four share folders, so
     the Process page works if her login can read that share, and everything lands in HER copy. The
     packaged app parses on threads, not worker processes — fine for daily files, slow for a big
     batch.
   - To refresh her from yours instead: close both apps, delete her `analysis.db` and any
     `analysis.db-wal` / `analysis.db-shm` beside it, then copy yours in (as in step 4).
   - Her Predictor panel says there is no predictor: trained predictors only load on the computer
     and folder they were trained in. Nothing she looks at needs them. Files she processes herself
     get no model-based scores (trim risk, failure probability) unless she trains there.
7. **If something stops:**
   - The build stops: its last lines say why — send me those. If it got as far as
     `THE BUILD IS INCOMPLETE`, send `dist\LaserTrimAnalyzer\check_result.txt` (each `FAIL` line
     names a missing part).
   - PowerShell will not run the script at all ("running scripts is disabled"): the same build by
     hand is four commands, from the repo folder —

         .venv\Scripts\python -m pip install pyinstaller
         .venv\Scripts\python -m PyInstaller packaging\laser_trim_v6.spec --noconfirm --clean
         .venv\Scripts\python packaging\build_support.py stamp dist\LaserTrimAnalyzer
         dist\LaserTrimAnalyzer\LaserTrimAnalyzer.exe --check

     then read `dist\LaserTrimAnalyzer\check_result.txt` (give it a minute): its last line must be
     `PACKAGED BUILD OK`.
   - The `.exe` builds but nothing appears when it is double-clicked: a windowed program shows no
     error, so read `data\laser_trim.log` beside it — or build the debug version (add ` -Console`
     to the command in step 2) and start that `.exe` from PowerShell, where the error is printed.
8. **Updating her later** (after you change the app): `git pull`, run step 2 again, zip. On her
   computer: close the app, delete everything in her folder EXCEPT `data`, move the new files in.
   Her data is never touched and the app upgrades her database on the next start. `build_info.txt`
   (and the first lines of her log) say which build she is on.

**Not checked, because it needs Windows:** the build script itself (written on the Mac, never
run), PyInstaller's handling of this app's libraries, the packaged app's window, and what your IT
scanner makes of it. The build is a plain folder with no compression, which is the form scanners
mind least — but that is a prediction, not a result.

## ⚡ 2026-09-26 — worker processes (the big speed step), and station limits that hold still

No schema change. After pulling, refresh the findings once (Settings → Database → Refresh process
findings) — item 3 is why.

1. **`git pull`.**
2. **Worker processes.** A folder with 200 or more new files is now parsed in worker processes (up to
   8, fewer if memory is short) while one writer saves; smaller runs stay on threads. The batch line
   says which ran — `workers 7 processes (ready in 2.1 s)`, or `4 threads (…why…)` — and the Process
   page says "Starting N worker processes…" while they start (a few seconds per folder). Stop and
   closing the window reach them, even while they start; if the app is killed, they exit with it; if
   memory runs high, one is dropped and comes back when it recovers (the log says both). **Every stored
   number is unchanged** — checked on 150 real files with the trained models: old code, threads and
   processes identical in 37,916 values. **What to expect at work, honestly:** on the Mac, with files
   copied locally, parsing on processes ran ~3.6× faster for DLTS (the whole loop ~2.9×). At work the
   share's own speed and the laptop's disk set the ceiling (over the VPN about 2.4 files/s whatever
   runs), so the real test is yours: a two-minute run in the app on a DLTS folder and on Final Test —
   read `ms/file` and `workers` on the batch line. If DLTS falls below a third of what it was, the
   processes are working; tell Claude either way. The save probe below measures the same thing headless.
3. **Station-limits findings move once, to numbers that hold still.** The station-limits comparison
   samples each model's newest units. It used to take "newest" by database order, which on the rebuilt
   database follows the folder walk, not time — 6601 was judged on 2014 units though 2020 units exist.
   It now takes them by their own test dates, so the same data always gives the same answer. On the home
   copy of your database that changes 41 of 471 models at the next findings refresh:
   - **new station-limits findings** (the stations now look different): 6601, 6871, 6952, 7458, 8506,
     8508, 8817;
   - **findings that go** (the stations now look alike): 7764, 7845, 8277 (55% → 1%), 8278, 8415-1,
     8877-4;
   - **still different, by another amount:** 8340-1 32% → 23%, 7478 29% → 92%, 8397-2 17% → 49%,
     8877 53% → 22% (and 21 smaller moves).
   The comparison looks at only 5 units a side, which is why the choice of units mattered this much —
   TRACKER notes a larger sample as a next step.
4. **Smaller changes:** the final-test predictor's `failure_probability` is now computed on one thread,
   so it gives the same value every run (it could differ in its last digit before); the app imports on
   Python 3.11 again, and `run_v6.bat` says what it needs (3.12 or newer) and what was tested.

## ⚡ 2026-09-25 evening — batched saves, and `manager.py` split in six

No schema change, nothing to retrain, nothing to click first.

1. **`git pull`.**
2. **The ingest now saves 20 files per transaction** instead of one at a time, so a save no longer pays
   a disk flush per file. Every stored number is unchanged — checked row by row on 200 real files,
   again on 112 of every kind, and again on 100 with the trained models loaded (the composite-risk
   score and the final-test predictor included). On the Mac the saving fell from 5.4 s to 0.6 s per 200 files; on the
   laptop's slower disk it should gain more, and the save probe (the step below) measures it.
3. **What you may notice on the Process page and Home:** the counts come from what was actually saved
   (a file whose save was refused counts as an error, not a pass or fail); a malformed file counts as
   failed and is named; if a batch cannot be saved, Home says "N files not saved — new again next run";
   and a file the DATABASE refused is never marked unreadable — it is simply taken again next run. If
   every file of a folder fails to save (a database problem), the folder stops with the error named,
   instead of marking thousands of files unreadable. A folder whose model specs cannot be read is
   skipped by name (its files stay new); before, it was analysed without specs.
4. **Under the hood:** `database/manager.py` (10,000 lines) is split — the start-up migrations, model
   specs, final-test matching, maintenance tools and smoothness readers now live in their own files
   beside it, moved without a single change (checked method by method).

## ⚡ 2026-09-25 afternoon — "Inactive" models, and the first three speed steps

No schema change beyond two new indexes, which the first launch adds by itself (well under a second).

1. **`git pull`.**
2. **Inactive models (your call this morning):** a model not trimmed in the two years before the
   newest file reads **Inactive · last trimmed Mon YYYY** — on its findings rows, the model page
   caption and Triage. Nothing is hidden and no count changes; the short top-three lists put active
   models first. On the home copy: 196 of 326 models, 6 of them "no trims on record" (their only
   files are no-cut check sweeps). Triage's date column now says which files it counts.
3. **Speed, the first three steps:** a final-test save no longer scans the whole final-test table
   (an index); SQLite now flushes the way its WAL mode is designed to (a power cut can lose only the
   last few saved files, which the next run processes again — it never damages the database) with a
   larger page cache; and the batch line shows how much of the save was work (`save cpu`) beside how
   long it took. The bigger steps — batched saves and worker processes — come next; the save probe
   (below) tunes them.

## ⚡ 2026-09-25 — one measurement for the speed work (about 8–10 minutes, safe with the app open)

`scripts\ingest_save_probe.py` measures, on YOUR laptop's disk, what a save really costs and where the
ingest loop's time goes — including, since 2026-09-26, the same loop on worker processes (its last two
lines: the ms/file on processes, and the pool's start time printed beside it, not inside it). From
PowerShell:

```powershell
cd C:\dev\laser-trim-ai-system
.\.venv\Scripts\python scripts\ingest_save_probe.py "\\192.168.66.9\BTXData\Departments\System Data\TEST_DATA\DLTS" 120
```

- It copies `data\analysis.db` READ-ONLY (the app can stay open) to your TEMP folder, measures on the
  copy, and deletes it at the end — on Ctrl-C or an error too. It needs about twice the database's
  size free on the TEMP drive (~13 GB) and refuses otherwise.
- About 8–10 minutes (a second pass on worker processes, plus their start); add `--no-loop` to stop
  after the save timings (~3 minutes).
- **Paste the whole output back to Claude.** If the last line starts with `FAILED:` or `REFUSED:`,
  that line says what happened, and the copy is already gone.
- Three quick questions while you are there: did the 09-22 rebuild run at work or over the VPN
  overnight? Was the V6 window open during the 674-file timing run on 09-21? What does
  `.\.venv\Scripts\python --version` print?

## ⚡ 2026-09-25 midday — the rest of the findings catalogue (pull, then refresh once)

Six more analyzers — each reviewed on its own, then all together (a whole-branch review, one fix
round, a re-review). No schema change, nothing to retrain. If you have not pulled since yesterday,
the two sections below come with this pull too.

1. **`git pull`.**
2. **Refresh the findings once:** Settings → Database → **Refresh process findings** (every model;
   4–5 minutes on the Mac, so allow longer on the laptop). Until then each model's Findings tab says
   "Not worked out yet by this version" where the new analyzers go; the older findings show as before.
3. **What to expect after the refresh** (measured on the home copy of your database, 327 models):
   **176 findings** — *Change a setting to raise yield* 12, *Laser time you could save* 57, *Check the
   test* 56, *What changed* 51. New among them:
   - **Laser comparison** (2): the same model on two lasers — same limit table, same months, inside
     the model's own last two years.
   - **Where the loss is made** (1, 6607 laser 1): incoming linearity predicts the laser verdict.
   - **Station limits** (33): the laser and final test grade to different limits (8232-1 is D1's case).
   - **Rework load** (3: 6607, 8340-1, 8232-1): laser FAILs that pass final test after hand trim,
     counted in unit-days, and confirmed only when their error fell between the stations more than it
     did for the same laser's untouched units nearest them.
   - **Setting changes** (39 on 16 models, under *What changed*): one stable setup against the next,
     naming every setting that changed; a transition longer than 60 days is kept as a fact, not shown.
   - The ink-target finding now says when the station's configured incoming window disagrees with the
     data. Nothing claims a yield gain; the Findings tab shows the numbers behind each.
4. **Numbers that move on the Model page:** a trim track that failed processing is no longer counted
   as a trim fail. At the default 90 days six models move, on trim linearity only — 8856 26.9% →
   47.9%, 8775 18.8% → 42.9%, 8856-1 50.9% → 74.4%, 8888 93.2% → 100%, 8863 98.3% → 100%, 8097 22.5% →
   24.2%. On "All", 13 models move on the trim-vs-final-test tab (e.g. 7458-1's overkills 5 → 0,
   8530's escapes 38 → 40).
5. A processing batch that saved only final tests now refreshes those models' findings too (rework
   and station limits read final tests).

## ⚡ 2026-09-25 morning — the review's fixes, and scripts now name the database

The 2026-09-24 night section below (the other six pages) comes with this same pull — read it too;
everything it describes has since been through a whole-branch review and one fix round. No schema
change, nothing to retrain.

1. **`git pull`.**
2. **What the review changed that you might notice.** Wrapped text is no longer cut at 125% or 150%
   Windows scaling (it was scaled twice). Every page that loads data now tells a failed load from an
   empty one — a banner names what failed, and nothing reads "0", "nothing" or "no data" because a
   query broke. The model page keeps one teal button whichever tab is open. On the Units chart,
   "All" now really shows all of it.
3. **Scripts now need the database named.** Only the app opens its default database by itself; a
   script run without one says so and stops, before it opens anything
   (`.\.venv\Scripts\python scripts\<name>.py data\analysis.db`, or `--db data\analysis.db` where the
   script has that flag). Every command in this file is updated and shows which form it takes.
4. **Also in this pull (if you pulled before ~08:00 on 09-25, pull again):** a scrolling tab
   (Findings, Drift metrics, Smoothness) no longer comes up blank when you click back to it; a click
   on a tab right after the app switches tabs itself always shows a tab; the Findings tab says so
   when its findings failed to load (not "not computed yet"); Home and Triage never let an older,
   slower load overwrite a newer one; the drift tab's columns stay aligned if you drag the window to
   a screen with different scaling; failure banners wrap to the page. The audit helper below now
   reads 0 clipped at 100%, 125% and 150% on the Mac, twice at 150%.

## ⚡ 2026-09-24 night — the other six pages, and a chart you can read (pull, then look)

Step 2 of the facelift: every page now leads with the most important thing on it, in words. No
schema change, nothing to retrain, nothing to click on first launch. **If you have not pulled the
2026-09-24 section below yet, that one comes with this pull too — read it as well.**

1. **`git pull`.**
2. **Look at each page** — at your saved window size, then drag the window down to about
   1280×720. Looking is the check; the audit helper at the end only catches cut-off text.
   - **Investigate (the model page).** The caption now says the drift verdict in words.
     **"Worth changing on this model"** — up to three findings from each of *Change a setting to
     raise yield*, *Laser time you could save* and *Check the test* — comes first, with "Show all"
     and a link to the Findings tab. If the findings could not be worked out it says so in a banner,
     and if they have never been worked out it says that — it only says "nothing stands out" when
     they were worked out and nothing did; then **"How it's running"**: the metric pills, a ONE-line σ key
     (the full explanation moved into the *Drift metrics* tab, beside its numbers), and the stats
     table. Tabs are in sentence case. The predictor panel starts with what it is: *how well the
     final-test predictor would have called these units (AUC …). It grades nothing.*
   - **The chart.** It opens on **Lots** (one point per production run). A lot's callout never
     contradicts itself any more ("55.2% of 67 units failed — expected at most 54.7%", not
     "55% … at most 55%"), and the shaded band stops at 100%. **Units** was redrawn after you
     said it looked horrible: it shows the window you pick above it (**90 days** until you pick
     another — **All** now really shows all of it); faint dots are the units, the one strong line is
     the **30-day median** (90-day once the window is longer than 18 months, i.e. on All),
     **red dots** are units beyond ±3σ, and **▲** marks months that had points off the top of the
     chart, with the total in the note above. The key above the chart names only what is drawn
     (the baseline mean only when it falls inside the chart). This chart's numbers are in IBM Plex
     Mono (the other charts keep Plex Sans); the unit chart's legend is dark like the rest.
   - **Home.** The caption reads "Last processed … · N worth changing · M drifting now".
     **"Worth changing"** shows the top three from the Findings page's first group across all
     models (click one to open it up; the link inside takes you to that model's Findings tab;
     "Open Findings" goes to the page); then **"Drifting now"**. If either could not be worked out,
     a banner says so and its number drops out of the caption — never a "0". Still exactly one teal
     button ("Process everything new").
   - **Settings.** Cards in this order: **Ingest folders** (open) · Backlog — active models and
     pricing · Alert thresholds · Per-model specs · ML training · Database. Every action is a
     link-style button now (no teal); the Database card's destructive actions ask before they act,
     exactly as before.
   - **Dashboard.** Caption: "Laser x% · final test y% over the last …" ("over all time" on All). A
     query that fails is NAMED in a banner — never drawn as 0%; the lowest-yield list, the trend and
     the priorities each say "Unavailable" then, never "no data".
   - **Triage.** "Needs a look" (what the app flagged) and "All models" (each row now has a
     status WORD, not just a coloured dot). It fits at 1280×720 now — the model list used to be
     squeezed out entirely there.
   - **Process.** One teal "Start processing"; when a run ends, **"See what changed"** takes you
     to Findings.
3. **Then, if you like, the helper** (app closed; PowerShell from the repo folder):

       .\.venv\Scripts\python scripts\snapshot_db.py data\analysis.db $env:TEMP\qa_copy.db
       .\.venv\Scripts\python scripts\render_pages.py $env:TEMP\qa_copy.db qa_output\pages --audit

   **Expect ZERO clipped widgets** — checked on the Mac at 100%, 125% and 150% display scaling
   (wrapped text used to be cut above 100%, which is what Windows scaling does); at work it runs at
   your laptop's own scaling, which is the real test. Anything it lists is new; tell Claude the
   line. Then `Remove-Item $env:TEMP\qa_copy.db`.

## ⚡ 2026-09-24 — the new look and the parse fixes (pull, then look)

This pull brings step 1 of the facelift — a new dark theme, bigger and more readable text, the
Findings page rebuilt, IBM Plex fonts — and the parse fixes (`TRACKER.md` section G). **The first
launch adds six empty columns to the database** (`error_reason`, three `increment_volts` columns,
`initial_trim_value`, `track2_parameters`): metadata only, a second or two, and no row is
rewritten at start-up. Nothing to retrain, nothing to click.

1. **`git pull`.**
2. **Open every page and look at it** — sidebar top to bottom, then a model on the Model page
   (click through its tabs, including Findings). **Looking is the check.** The script in step 4
   is a helper that catches one kind of problem; it cannot see a colour, an overlap inside a
   chart, or text that fits but reads badly.
3. **What to check:**
   - **Nothing is cut off.** No text squeezed against the edge of its box, no label wrapped
     somewhere ugly.
   - **The teal is the only accent.** One colour means "act on this"; everything else is
     text, grey, a verdict badge, or a status colour. The verdict badges are PASS, FAIL,
     UNTRIMMED / NOT GRADED and SIGMA WATCH; a unit's Warning status and the drift tiers are
     amber-to-red text, not badges. All of them keep their own colours on purpose, and none of
     them is the accent.
   - **Tabs and toggles: the selected one is a darker teal with white text** — the bright teal
     made its own label unreadable. Check you can read the selected tab's name on every tab bar.
   - **Findings: four groups, click a row to open it, "Open <model>" goes to its Findings
     tab.** The page used to be a wall of rows; now it's grouped (change worth testing, laser
     time to save, tests to check, what changed), and opening a row shows the plain-English
     read plus the numbers behind it. From the Model page's own Findings tab, the same rules
     apply — it's the same view. Under "What changed", a move tagged **different test** has no
     green/coral: the limit table changed across that recipe change, so the move is partly a
     change of test, not of parts.
4. **Then, if you like, the mechanical helper** — it walks every page and every Model-page tab
   at your saved window size and at 1280×720, and lists text Tk is cutting off: squeezed
   narrower than it needs, squeezed out entirely, or pushed past the edge of its box. On your
   machine (unlike mine) it can also save a real screenshot of each page.
   **Close the app first.** Then in PowerShell, from the repo folder (don't drop the leading
   `.\`):

       .\.venv\Scripts\python scripts\snapshot_db.py data\analysis.db $env:TEMP\qa_copy.db
       .\.venv\Scripts\python scripts\render_pages.py $env:TEMP\qa_copy.db qa_output\pages --audit

   - **`snapshot_db.py`, not `Copy-Item`:** `Copy-Item` copies only `analysis.db`, and anything
     still sitting in `analysis.db-wal` is left behind (the 2026-09-23 section below says why
     that matters). The snapshot folds the journal in and checks the copy.
   - **It needs about 7 GB free** on the drive `$env:TEMP` is on — the database is ~6.2 GB
     and the snapshot insists on 10% headroom. It never overwrites: if an old
     `qa_copy.db` is still there, delete it first.
   - **The audit takes about 5 minutes and you will see nothing** — its window is deliberately
     off-screen the whole time. Let it run. It uses your saved settings (so the Home page
     shows your real folder list) but never saves them.
   - It prints one summary line (clipped widgets found, or 0) and writes `audit.txt` beside
     it. **Expect exactly one known line today:** at 1280×720 the Triage page's model list is
     "squeezed out" — the drifting-now list above it has a fixed height (sized for your
     1400×900), so a 720-px-tall window leaves the model list no room at all. It is fine at
     1400×900, and it is left for the Triage page's own redesign. Anything else it lists is new.
     Drop `--audit` and it does the same walk but SAVES a PNG of every page into
     `qa_output\pages\` instead — worth doing once, since Windows allows the screen capture
     my Mac refuses:

         .\.venv\Scripts\python scripts\render_pages.py $env:TEMP\qa_copy.db qa_output\pages

   Either way, delete the copy when you're done — `Remove-Item $env:TEMP\qa_copy.db` — and
   never point either command at `data\analysis.db` itself (it refuses on purpose, but don't
   test that).
5. **Fonts are IBM Plex now, not the fallback** — you said yes in chat on 2026-09-24, so the
   six files (under 1 MB, SIL Open Font Licence: `IBMPlexSans-Regular.ttf`,
   `IBMPlexSans-Medium.ttf`, `license.txt` from IBM's own repository; `IBMPlexMono-Regular.ttf`,
   `IBMPlexMono-Medium.ttf`, `OFL.txt` from Google's) are bundled in
   `src/laser_trim_analyzer/gui/v6/fonts/` and load privately for this process only — no
   install, no admin, nothing system-wide. **What you'll see:** page text and headings in IBM
   Plex Sans (a bit more open than Segoe UI), and **the numbers are IBM Plex Mono** — sigma
   values, resistance readouts, table figures — instead of Cascadia Mono/Consolas.
   **How to tell it actually loaded** (Plex Mono and Cascadia Mono look close at a glance, so
   don't just eyeball it): with the app closed, run

       .\.venv\Scripts\python -c "import tkinter; tkinter.Tk(); from laser_trim_analyzer.gui.v6.font_loader import load_bundled_fonts; print(load_bundled_fonts()); import tkinter.font as tf; print('IBM Plex Mono' in tf.families())"

   Every file should report `'tk': True`, and the last line should print `True`. If any say
   `False`, the app still runs fine on the fallback fonts (Segoe UI / Cascadia Mono) — tell
   Claude exactly what it printed.
6. **What the parse fixes change on screen** — only these, so anything else that moved is news:
   - **Model page → Units:** an ERROR unit's *Linearity error* cell used to be "—" (or "1000",
     the 999.999 error marker, on 94 of them); it now says why, e.g. "not graded: insufficient
     data points" (234 of the 237 ERROR units today; the other 3 when next reprocessed), and its
     sigma cell shows "—" instead of the marker. A graded track inside such a file keeps its own
     numbers.
   - **Laser 1 (LTS) files, from now on:** each pass's `TrimVolts` curves are checked against the
     workbook's own `VOLTAGES` sheet before they are stored. One that disagrees keeps its sweep
     and verdict but stores no curves, and the log names it ("… TrimVolts capture REFUSED for …"). None
     disagree in the 4,973 local files; if the log names any at work, that is TRACKER D4's answer.
   - **Findings on 8856 and 8856-1, laser 2 (DLTS):** pass rates rise to what their GRADED
     tracks do — 27.7 % → 49.0 % and 57.0 % → 72.1 % — because a track too short to grade no
     longer counts as a linearity FAIL. 8914 barely moves (8.6 % → 8.8 %). They move at the next
     Findings refresh — it runs by itself after an ingest, or Settings → Database → "Refresh
     process findings".
   - **Two-track laser-2 models:** a file processed from now on judges its track 2 against
     track 2's OWN resistance limits. The 1,868 two-track analyses already stored keep track 1's
     until they are next processed — there is no back-fill for this one.
   - **V5 → Settings → Apply ML** no longer rewrites linearity verdicts (it never had been
     run on the rebuild).
7. **OPTIONAL — back-fill laser 1's TrimVolts curves onto files already in your database.**
   Skip this whenever you like; nothing on screen depends on it today, and it only ever feeds
   a future cut-length model. This pull's parser change (`49f865e`) reads laser 1's (LTS)
   `TrimVolts N` sheets — the material's own response curve to each laser increment — onto
   every NEW `Trim N` pass row it saves. Files already sitting in your database were processed
   before that existed, so their `Trim N` rows have nothing there yet. This script re-opens
   each one, **read-only against the share**, and writes in just three columns
   (`increment_volts`, `increment_volts_first_row`, `increment_volts_truncated`) — nothing
   else in the database changes, not even the `Trim N` sweep sitting right beside them.

   **Snapshot first, onto LOCAL disk right next to the database** — unlike the QA harnesses
   above, this one writes to the database you give it directly (same as
   `regrade_final_tests.py`), and this is a 6+ GB file: **not OneDrive** — this page already
   says to keep `data\` out of it, and queuing this database's own size for upload just for a
   safety net is the same mistake in a new place. `snapshot_db.py` refuses to overwrite an
   existing file, so re-running this is always safe:

       .\.venv\Scripts\python scripts\snapshot_db.py data\analysis.db data\analysis_pre_tv_backfill.db

   Then a small rehearsal — a couple of minutes, reading the share at roughly the same
   per-file cost as an ingest:

       .\.venv\Scripts\python scripts\backfill_increment_volts.py data\analysis.db --limit 2000

   It prints how many files it found in total *before* it touches anything, then a running
   files/second and an ETA every 200 files — so the first couple of minutes at work tell you
   whether the full run is a lunch break or an overnight job. It works **newest file first**
   (by the file's own date, not by when it happened to be ingested), so a `--limit` rehearsal
   or a run you stop partway fills the recent data the cut-length model actually wants first,
   rather than spending its time on decade-old workbooks. (Read-only count on the home copy of
   this database, 2026-09-24: **41,174 candidate passes across 35,041 files** — your work copy
   may have a few more if you've ingested since. At the share's own measured cost of about
   0.6 s per file, that many files is roughly six hours — plan on leaving it overnight, the
   same as the rebuild. The Mac cannot measure this directly: every one of those files is on
   the work share, so a Mac trial only ever reports them "missing", fast, and that speed means
   nothing about the real run.) Drop `--limit` for the full run.

   **It is safe to stop and safe to resume.** It commits every 200 files, so Ctrl-C (or a
   dropped VPN, or going home for the night) keeps everything already written. Running the
   *exact same command* again continues on its own — it re-selects only the passes still
   missing their curves and skips everything already filled; you don't need to track where it
   got to.

**At home (the Mac) only:** from 2026-09-24 to 2026-09-26 the home copy of the database was kept
read-only (`chmod a-w`) after two of Claude's scripts wrote to it by accident — schema and bookkeeping
only, nothing of yours changed (`TRACKER.md`, top). Write access is back since 2026-09-26, and the code
now refuses such a write by itself. Nothing to run. Your work copy was never affected.

## ⚡ 2026-09-23 — bringing the finished rebuild home (do it THIS way)

The rebuild finished on 2026-09-22: **173,740 files walked, 168,501 processed in 21.8 hours,
no database errors** (from its own log). But the copy that came home through OneDrive was the
OLD database — 80,708 of its 81,104 analyses written on 3–4 September, no `trim_passes`, no
`trim_setup`. The small log files had synced; the big database had not finished uploading.

**Why a folder sync goes wrong.** A live SQLite database is up to three files — `analysis.db`,
`analysis.db-wal` (committed changes not yet folded in) and `analysis.db-shm`. OneDrive
uploads each one separately, whenever it likes, so you can get three files from three
different moments. SQLite then correctly refuses the mismatched set as "malformed". Nothing
was corrupt — the main file passed its integrity check on its own.

**At work**, in PowerShell:

    cd C:\dev\laser-trim-ai-system
    git pull

1. **Close the app.** Nothing may be writing while you copy.
2. **Check the rebuild is really there** (read-only — it cannot change anything):

       .\.venv\Scripts\python scripts\verify_rebuild.py data\analysis.db

   Expect `trim_passes` and `trim_setup` WITH rows, and a file of roughly **5 GB, not 3.75**.
   If it shows them missing, stop — the rebuild is not in that file, and we find it first.
3. **Make ONE self-contained file** in your OneDrive folder:

       .\.venv\Scripts\python scripts\snapshot_db.py data\analysis.db "$env:OneDrive\analysis_2026-09-23.db"

   It folds the journal in, checks integrity, compares row counts against the original,
   and prints the file's **exact size in bytes**. Write that number down. (If
   `$env:OneDrive` is empty on that laptop, use the full path to your OneDrive folder.)
4. **Wait for OneDrive to show that one file as synced** before you leave.

**At home:** check the downloaded file is **exactly** the byte count from step 3 before using
it. OneDrive shows a file in the folder before it has finished arriving — that is what
happened this time.

**And going forward: take `data\` out of OneDrive.** A 5 GB file that changes constantly is the
worst possible thing to sync, and a sync that catches it mid-write can upload a torn copy.
Carry deliberate snapshots instead.

## ⚡ 2026-09-20 night — BEFORE the rebuild: push at home, pull at work, then run it

The rebuild below (2026-09-18 section) is unchanged. What changed is **what it will store**, because
four bugs were found and fixed the night before. They only reach the work laptop if they are on `main`.

Everything below is **already on `main`** (pushed 2026-09-20, commit `22a91dc`).

**At work**, in PowerShell. Start by changing INTO the repo — every command below is
relative to it — and note the leading `.\` on the interpreter: without it PowerShell reads
`.venv\Scripts\python` as a module name and answers
"The module '.venv' could not be loaded." (cmd.exe does not need it; PowerShell does.)

    cd C:\dev\laser-trim-ai-system
    git pull
    .\.venv\Scripts\python scripts\run_test_gate.py      # optional, ~3–5 minutes: the WHOLE test suite, every file OK

Then follow "The sequence" in the 2026-09-18 section exactly as written.

### What will look different after this rebuild — and why it is right

- **About 1,100 more records marked UNTRIMMED, and laser yield slightly lower on the models they belong
  to** (6126, 6607, 8340, 8232-1, 1844205). These are files where the operator took a sweep and made **no
  cut**. Laser 1 still writes a `Lin Error` sheet in that case — the blank template, measured equal
  to theory at every point — and the app had been storing it as a finished trim with zero error and a
  linearity PASS. In the home slice the real sweep in those same workbooks is out of limits in 111 of 130.
  The log says so once per file: *"Lin Error is the blank template — no cut was made"*.
- **A few hundred final-test verdicts move PASS → FAIL.** Sheets whose error column is under 90 % filled
  (normal when the station ignores more than 10 % of its rows) had their errors recomputed, divided by
  full scale, and graded against limits still in volts. On the files checked, the app now agrees with the
  station's own verdict on 11 of 12 where it agreed on 5.
- **No good file should come back as ERROR because of a worker collision** — the two caches the ingest
  workers share are locked now. If you still see `KeyError` in an ERROR row's message, tell me.
- **Findings appear by themselves.** After each trim folder finishes, the app works out process findings
  for the models in it (a minute or two per folder, guarded — it cannot fail an ingest). Open **Findings**
  in the sidebar. If you rebuild BEFORE pulling this, press Settings → Database → **Refresh process
  findings** once afterwards.

### A correction to the 2026-09-18 section below

It says *"645 real files were parsed by the old code and the new code, and every stored value compared.
Zero differences."* The 26-stored-columns proof is exactly that. The 645-file test was NOT: until
2026-09-20 it compared only whether each file parsed (`error < empty < ok`), and exact numbers for five
models. On 09-20 every stored value was compared for real: **633 of 641 files identical; the other 8 are
all explained, deliberate changes** (five final-test verdicts from the graded-window rule of 09-13, each
now agreeing with the station; two from the units fix above; one recovered blank cell). The test compares
every value from now on.

---

## ⚡ 2026-09-18 — THE BIG ONE: a fresh database, run overnight

This is the run everything else has been waiting for. Budget **four to eight
hours** — start it before you leave, not at 4pm.

### Why

The app was throwing away most of what your laser files contain. It read the
untrimmed sweep and the final sweep, and discarded everything in between.

It now keeps:

| | what it is | which machines |
|---|---|---|
| **Every intermediate trim pass** | the full sweep at each stage — positions, errors, limits, resistance at that moment — plus the recipe used for that pass | A, B and C |
| **The laser parameter block** | incoming and final resistance limits, laser power, pulse duration, cut length, test voltage, indexing, ignored-point counts | A, B and C |
| **Per-position process data** | at *every point*: the cut length applied, the trim current, the target output and the measured output after the pass | Laser 2 (DLTS) only |

That last row is the one to care about. It is the before-and-after of every
cut ever made, recorded for free, going back through your whole history —
roughly 110,000 pass rows.

**That is the raw material for the cut-length model you asked me not to
forget.** With it, the question changes from "was that cut any good?" to
"what cut should we have made?" It cannot be designed until the data exists,
which is what this run creates. Its entry criteria are written down in
`docs/superpowers/specs/2026-09-17-process-recommendations-design.md`.

> **Correction, 2026-09-20.** An earlier draft said these files also record what
> the machine "predicted" each correction would be versus what it "actually got" —
> "the machine's own accuracy, for free". That was a guess from two column names
> (`Pred Deltas`, `Used Deltas`) and it was wrong. Tested on ~4,000 tracks:
> `pred_delta` is the ideal output step between neighbouring positions (it tracks
> the target ramp's step at +0.91), one value per pass, and neither column follows
> the resistance change. What IS recorded at every position, and is what the
> cut-length work needs: the cut applied, the target output, and the measured
> output before and after the pass.

### Why a FRESH database and not a reprocess over the old one

Four reasons, and the last two are hours of your life:

1. A reprocess over the existing database would capture only part of this.
2. It re-grades **every** final-test record with the ignore-window fix — which
   makes the pending re-grade unnecessary. **That alone saves about fifteen
   hours.**
3. It clears the legacy verdict count to zero instead of chipping at 149,000 rows.
4. Nothing is lost. Everything in the database is derived from the files.
   Trained models live in their own folder and survive.

### ⚠ Check your free disk space first

**Have at least 12 GB free before you start.** The earlier draft of this page
said the new data would add "about 200 MB". That was wrong — it came from an
estimate made before anyone measured a real pass row. Measured against your
actual files it is **about 1.6 GB**, because System A stores eleven arrays per
pass, not four:

| | |
|---|---|
| Database now | 3.5 GB |
| Rebuilt, with the new tables | **≈ 5.0 GB** |
| Plus the backup you are keeping beside it | **≈ 8.5 GB total** |

Add SQLite's own page and index overhead and 12 GB free is the safe number.
This matters because the run is unattended: if the disk fills at hour six,
it fails with your old database already moved aside.

### The sequence

1. **`git pull`.**
2. **Back up the current database and move it aside.** Do not delete it —
   move it. `data\analysis.db` → somewhere safe with today's date on it.
3. **Launch the app.** It creates the new schema, empty.
4. **Run every folder, with "incremental" UNCHECKED.** This is the long part.
5. **Retrain when it finishes** (Settings → train models).

Leave it overnight. If it is still going in the morning that is normal.

### What was proven before asking you to do this

You have said you do not want the processor messed up. So the claim that this
changed nothing is not an opinion:

- **645 real files** were parsed by the old code and the new code, and every
  stored value compared. **Zero differences.** (`tests/test_parse_all_models.py`,
  37 seconds — worth running yourself after any pull.)
- A second, deeper proof compares **26 stored database columns** on four real
  workbooks, all the way through the save path, against a baseline captured
  from the tree as it was *before* this work.
- Both proofs were deliberately broken first, to confirm they can actually
  fail. So were the new QA-sweep checks.

One real bug was found and fixed on the way: **a reprocess used to refresh
trim rows but silently skip final-test rows**, so re-running a file did not
actually update its final-test verdict. It does now.

### Still on your list at work

- **Check the 8232-1 station.** You said one of the two stations looks wrong
  and they should not differ. It is the only customer-facing model where the
  laser and final test grade to different limit tables — 29 of the other
  findings are trim-only.
- ~~First real LTS3 file validation.~~ **Already done — 547 real LTS3 files
  are in the database** (2026-03-31 to 2026-08-19), and they parse cleaner
  than either older laser: **0 errors**, against 1 on LTS and 111 on DLTS.
  The 36 tracks with no sigma or verdict are the 36 UNTRIMMED files, which is
  correct. Top models on it: 7281, 7539-2, 7845, 6952. Nothing to validate.

---

## ⚡ 2026-09-17 — the repeat files stop repeating (pull, then one run)

"i dont want to keep processing repeat files. i just want to process new
stuff." The last ~178 files that came back on every single run are the two
classes I left undone on 09-14, and both are closed now:

| | what it was | what it is now |
|---|---|---|
| **67** `_OS_` smoothness exports | parser finds no usable columns → error → **nothing written anywhere**, so the scan called them new again tomorrow | read once more, then recorded with the reason |
| **111** old trim exports (8856, 8888, 6952, 8204-3, 8232-1, 8094-2, 8914) | recorded, but as an ERROR the scan deliberately retries — this is the "111 retrying earlier errors" on every scan line | the ERROR row stays exactly as it is; a second, separate record says "do not offer this path again" |

**The rule: a file that failed to read before, and has not changed on disk
since, is not offered again.**

### What to expect

1. **`git pull`.**
2. **HOME → "Process everything new."** This first run reads those ~178 files
   one last time and records them. The summary line says so:

       3 folders · 214 new files · 4 min 12 s · 178 files could not be read
       and were recorded as unreadable (skipped from now on)

3. **The run after that is the one to check.** The scan line in
   `data\laser_trim.log` should now say **`0 retrying earlier errors`**, and
   the final-test folder should offer only files that genuinely arrived since
   the last run. If it still says 111, send me that line.

Below the FOCUS list, HOME now carries one quiet line while there is anything
to say:

    178 files are being skipped because they failed to read before —
    Settings → Retry unreadable files

It is a caption, not an alarm; it is there so the app never silently decides
not to read something.

### After a parser upgrade: Settings → Database → "Retry unreadable files"

That button is the way back. It offers those files again on the next run, and
any that still cannot be read are recorded again. **It clears only the
could-not-read records** — the ~8,100 files that are not test data at all, and
the duplicates already stored under another path, are left alone. ("Reset
skipped files" next to it is still the blunt one that re-offers everything.)

A file that is simply LOCKED when the run reaches it — you have it open in
Excel, or the share blinks — is never recorded as unreadable, so it is picked
up normally next time. Same for a file a station is still writing: when the
write finishes its size and timestamp change, and the scan offers it again by
itself.

---

## ⚡ 2026-09-14 — FIRST THING TOMORROW: two jobs, in this order, not together

Yesterday's page told you to run the re-grade. You did, at 14:19, and at 14:45
you pressed "Process everything new" on top of it. That was a reasonable thing
to do and the app should not have let you — **the two jobs share one database
lock and one link to the plant share, and together they made each other
slower than either one alone.** Your own log, before and during:

| | on its own | with the other job running |
|---|---|---|
| processed-file index, per folder | 2.6 s | 26 s, 32 s, 88 s, 101 s |
| final-test verify pass | 140 s | **542 s** |
| the ingest | — | cancelled after 0 of 1,371 files |

The app now refuses the second one and says which job is in the way. Nothing
was damaged; the re-grade finished 2,356 records before you stopped it at
15:35, and those stay done.

**Two things added 2026-09-15.** The SECOND run of any day should now report
far fewer "new" files — the day's real arrivals plus the ~67 `_OS_` files the
processor still retries, and nothing else. The two classes that kept coming
back are each read once more after this pull and then recorded: ~370 files a
day that are one export sitting in two folders under different names (parsed,
graded and thrown away every run — that is why yesterday's 08:10 run produced
442 verdicts while the index grew by 69), and the 23 that collided with their
own database row because the station re-saved them in place on 09-10 (16 are
`1844205\Voltage Output\*_VO_*.xlsx`, whose template the reader still cannot
parse — they stay header-only, they just stop being re-read).

One thing to know about that second class: the record now points at the file
as it is today, but **the stored verdict is the one taken from the older
content** — a line saying so, naming the file, goes into the log each time.
For the seven that are not Voltage Output files (7691, 8232-1, 8895) the
re-grade fixes that by itself, because it re-reads each file from the share.

And the re-grade now writes itself into `data\laser_trim.log`: one line when it
starts, one every 500 rows with the rate, the ETA and what has moved so far,
and one when it finishes or is stopped with the totals and the wall time.
Yesterday's six-and-a-half-hour run left no record of itself at all.

### Do this

1. **`git pull`.**

2. **HOME → "Process everything new". Let it finish first.** It should be
   fast now — minutes, not the hour it has been taking. Two lines in
   `data\laser_trim.log` tell you whether the fix landed:

       check 1.4s (170,940 known in memory)     <- was "(0 known in memory)"
       verify 66 files 8.2s                     <- was "verify 171,006 files 542.0s"

   **If it still says `(0 known in memory)`, stop and send me that line.**
   That is the whole bug and it is the one thing I could not test against a
   Windows share from here.

   *What it was.* The folder paths come from the "browse" dialog, which hands
   back forward slashes on Windows. The scan built its index of already-seen
   files under that spelling and then looked them up under the backslash
   spelling the database stores. Nothing ever matched, so every scan decided
   all 171,006 final-test files were unknown and went and touched every one of
   them over the share. Nine minutes, every run, on a folder where nothing had
   changed.

3. **Back up the database.** It is 3.7 GB, so give it a minute:

       copy data\analysis.db data\analysis.db.bak-2026-09-15

4. **Settings → Database → "Re-grade final tests." Start it and leave it
   running.** It asks first and tells you how many. **149,019 records** are
   left (of 151,375; the other 2,356 are yesterday's).

   **It does the recent failures first now.** Yesterday it went in ingest
   order, which is oldest-first, so it spent its whole hour and a quarter on
   2010-era workbooks — the far end of the history, which no screen in the app
   reads. Now it takes currently-FAIL records newest-first, then the rest
   newest-first. Concretely, on your database:

   - **3,959** failing final tests from the last 24 months (1,853 of them
     8232-1, 383 8508, 310 8397-2, 235 8340-1)
   - those are the first rows it touches, so **the last two years of failures
     should be done inside the first half hour**
   - 55,578 failing records in total, then 93,181 passing ones

   Expect **a few files a second** — I measured the file-reading side at three
   seconds per file per thread from your log, and the run now uses eight
   threads instead of four. That is an estimate from your numbers, not
   something I could measure from here; the window tells you the truth as it
   goes:

       12,480 of 149,019 · 2.6 files/s · about 14 h 50 min left · Stop

   **Stop is safe and it resumes.** What is written stays written, and
   starting again continues where it left off — it selects exactly the records
   that have not been done. Stopping at 5pm and restarting tomorrow is a
   supported way to run this. Closing the window stops it cleanly too.

   **The amber line on HOME counts down as it goes** and disappears when there
   is nothing left.

   **Do not press "Process everything new" while it runs.** The app will
   refuse, but the better habit is the order above: ingest first, then the
   re-grade, then leave it alone.

**Prefer the command line?** Same ordering, same ETA line. Dry run writes
nothing and prints per model how many verdicts would move:

```
python scripts\regrade_final_tests.py data\analysis.db
python scripts\regrade_final_tests.py data\analysis.db --apply
```

**Off the work network nothing happens.** Every source file reports
"unreachable" and no row is touched. That is the expected result on the Mac.

### Why the re-grade exists at all (unchanged from 2026-09-13)

A final-test sheet grades a WINDOW of its sweep, not the whole thing. Column I
holds a per-point flag the station writes only on the rows it actually judged,
and the parameter block says how many samples it ignores at each end. The app
had never looked at either, so it graded every row — including the lead-in. On
8232-1 that lead-in is six rows where the pot reads 0 V against a theory of
−0.045 V: a phantom 0.047 "error" against a ±0.010 band, five times the limit,
on a part nobody measured. **98.5% of that model's files failed here at a
station that passed them.**

On the 690 local sample files, 35 files (5.2%) change verdict once the window
is respected: 28 FAIL→PASS, 3 PASS→FAIL (blank cells that used to be stored
as a flattering 0.0 and now count honestly), 4 FAIL→not-graded (Format 2 files
with no limit columns at all, which were never gradeable).

**What did NOT change: the disposition is still the app's own grade.** You
were clear about this — "i dont want to just copy the excel, i want to grade
the error and correct the offset but if cells should be ignored then we should
ignore those cells." So the app still corrects the offset and grades every
point itself. It just no longer grades cells the sheet leaves ungraded. The
sheet's own PASSED/FAILED is now STORED beside the app's verdict as a
reference, and the two are allowed to differ — when the offset correction
rescues a unit the station rejected, that is the app working, and the chart
says so in words instead of hiding it.

**What moves after it runs.** Final-test fail rates. Escapes and overkills
(both directions — the Gap numbers will shift). The FOCUS list, because it
ranks on those. Any ML model trained on final test as ground truth: **retrain
after this**, the labels have changed.

**Two smaller things from the same 09-13 pull.** The unit chart now shades the
rows the station never graded, rings the points the station itself flagged,
and names both verdicts in one line. And "Linearity Spec" on that chart
stopped printing the MEAN of a bowtie band — it shows the real range now
("±0.008–0.010"), which is what sent you looking for a fault that was not
there.

### Also in this pull: the ~1,000 files that were "new" every day

**The first "Process everything new" after this pull still parses those junk
files once — and this time it records them.** Every run after that skips
them, and the run summary line says how many were recorded, e.g.

    3 folders · 214 new files · 4 min 12 s · 931 files could not be read and
    were recorded as unreadable (skipped from now on)

That clause appears only when the count is non-zero, so on a normal day it is
not there at all. If you still see roughly a thousand "new" files on the
SECOND run after this pull, that is the bug not being fixed — send me the
line.

*What it was.* A file the parser cannot read gets recorded as "refused" so
the scan stops offering it — except the record was keyed by the file's
CONTENT, and 833 of those files are empty. Every empty file has the same
content fingerprint, so the one record already on file (for a stray
`~$7029-72.xlsx`) matched all of them, and the app threw the rest away
without saying so. The log even said "recorded as skipped" for each one
while nothing was written. Records are now keyed by the file's PATH, so each
file gets its own, and the reason is stored next to it. **No database
migration and no change to how files are processed** — only which key the
refusal is filed under. A refused file is still re-read the moment its
size or timestamp changes, so if one of those empty files is ever replaced
with a real workbook it will be picked up normally.

**~~One part deliberately left undone:~~ — FIXED 2026-09-17**, see the section
at the top of this page. The 67 `_OS_` files under the Test Station tree used
to be retried on every run: they go to the smoothness parser, which finds no
usable columns, and remembering that needed a change to the processor, which I
left alone that day.

### Still on the list, not fixed today

**~~~1,300 final-test files are classified "new" every single day~~ — FIXED
2026-09-14**, see the section above. The ~930 that never produced a record are
now recorded as refused after one parse. **The 67 `_OS_` smoothness files were
the remainder — FIXED 2026-09-17.**

**~~The 112 ERROR trim rows written today are old junk, not a regression.~~ —
they are still old junk, and since 2026-09-17 they are not retried.**
DLTS files from 2013 (6952), 2017 (8232-1) and 2024 (8856) that the parser
refuses with "Could not find data start", "positions not monotonically
increasing", "limit columns are not a +/- band". They were already ERROR
before the pull — the run said "111 retrying earlier errors" — and that line
should read 0 from the second run after the 09-17 pull.

---

## 🆕 NEW LAPTOP, CLEAN DATABASE — this is the whole checklist (2026-09-02)

You said you'll reprocess every file fresh on the new machine. That is the
best possible path: **every data-repair script further down this page
becomes unnecessary**, because the fixed parser and analyzer produce
correct data on first parse — magnitudes recorded, clock times kept so
trim/FT links are right from the start, corrupt limit columns caught at
ingest, fail-point counts computed correctly. Skip those sections unless
you decide to keep an old database after all.

1. **Install Python 3.12 or newer** — the pinned numpy 2.5.2 and scipy 1.18.1 require 3.12. The
   whole test gate runs on 3.14 (this Mac, and almost certainly your laptop — the app needed 3.14 to
   import until 2026-09-26, and it ran there on 09-22); 3.12 and 3.13 have not been run.
2. **Clone / pull `main`** — it is identical to `V6` now. Run `run_v6.bat`.
   First run builds `.venv` from `requirements-pinned.txt` (a few minutes,
   needs proxy/internet once).
3. **Settings → ingest folders**: add each laser folder and the Final Test
   folder, in the order you want them run. Once.
4. **HOME → "Process everything new"** — **start it at the end of a day
   and let it run overnight.** The first run is the full history (~106k
   trim files, ~150k final-test files). Measured here: 1,308 files in 77 s
   (about 17 files/s), so the whole history is roughly **4 hours on this
   Mac and plausibly 6–8 on the laptop**. Later runs only touch new files
   and take minutes. The summary line tells you folders · new files ·
   time; a folder that is offline is reported and skipped, never silently
   dropped.

   **The window now tells you where it is** (2026-09-08). It walks every
   configured folder first — "Scanning folder 2 of 3…", which on the work
   shares is the slow part — and only then starts processing, so the bar
   has a real denominator for the whole run instead of restarting at each
   folder. While it runs the line above the bar reads:

       Folder 2 of 3 · 1,214 / 8,900 files · 17 files/s · about 7 min left
       · elapsed 12:04

   The rate is an average of the last minute, so a share that goes slow
   shows up within a minute. The ETA says nothing for the first 30 seconds
   and is deliberately coarse after that — "about 2 h 47 min left", never
   a fake "6 min 41 s". On a later incremental run the bar jumps as soon
   as each folder's scan says how many files are already in the database:
   those count as done, because the total counts every file found.

   **There is a Stop button now, and it is safe.** It appears only while a
   run is going. Pressing it finishes the 20 files already in flight,
   saves them normally, does the usual final-test re-linking for them, and
   stops — nothing is killed and nothing is left half-written. Closing the
   window mid-run does the same thing and waits up to two seconds for it.
   Starting again continues: the run is always incremental, so everything
   already saved is skipped. Stopping to go home and resuming tomorrow is
   a supported way to do the first ingest.

   **The window stays usable while it runs** (fixed 2026-09-08). Earlier
   builds froze in bursts during an ingest — the window would stop answering
   for a third to half a second at a time, roughly half the run. Nothing was
   ever stuck: up to four Excel parsers were holding the interpreter lock,
   and the UI could not get a look in edge-wise. The ingest now asks CPython
   to hand that lock around ten times more often while a batch is running,
   and puts the setting back the moment it ends. Measured on the same
   1,308-file run: the worst pause dropped from ~440 ms to ~140 ms and the
   frozen share from 48% to 12%, for two seconds of extra ingest time in
   sixty-eight. If it still stutters on the laptop, say so — that is a bug,
   not a fact of life.
5. **Settings → train the per-model ML** after the ingest, so FOCUS drift
   baselines and the predictor exist on this machine.
6. Then the smoke pass: HOME shows FOCUS; Investigate → 8232-1 → stats
   table with banding; a unit → Final test overlay.

If anything in that flow feels slow, that is a bug, not a fact of life —
`scripts/ui_stall_probe.py` measures it; say what felt slow.

**Known and not yet fixed (2026-09-03):** picking a model on Investigate
pauses ~1.5 s on the Mac (longer on the laptop) while the previous model's
rows are torn down. Window resizes pause ~0.65 s. Everything else — page
switches, scrolling, HOME — is instant. The fix that cuts the model pause
to ~0.5 s exists on branch `wip/deferred-teardown`; it runs cleanly in the
app but its test file hangs pytest, so it was held back rather than shipped
unverified. It lands once that is resolved.

---
*Everything below is for a machine that keeps an EXISTING database.*

## ⚡ 2026-08-31 — 8232-1 never recorded HOW FAR out of spec it was (pull, then one script)

8232-1 recorded whether each track passed linearity and how many points
failed — but never **by how much**. The error magnitude was NULL on all 3,108
tracks since 2023, and on 5,506 going back to 2011. 8770 lost 361 the same
way. That is the zero-tolerance customer metric, missing on the model sitting
at #1 on FOCUS with a 57.8% escape rate.

Nothing looked broken, because every verdict column was intact. And it was
worse than missing: the app reads that column back as `abs(value or 0.0)`, so
a dropped magnitude re-entered charts and exports as **0.000 — a flawless
part**.

**Cause.** These files open with a six-point unmeasured lead-in, so the error
array starts with NaN. The magnitude was taken with `max(abs(e) for e in
errors)`, and Python's `max()` returns NaN when the *first* element is NaN —
a NaN anywhere else is skipped and the answer comes out right. Pure positional
lottery, and the DB agrees exactly: across 42,387 tracks since 2023, NaN at
index 0 → magnitude NULL (3,314 tracks), NaN anywhere else → stored fine (2).

**Pulling fixes every file processed from now on.** The measurements were
never lost, so the old blanks are recomputable exactly from arrays already in
the DB:

> **✅ ALREADY RUN on this machine's `data/analysis.db` (2026-08-31).** Backup
> at `data/analysis.db.bak-2026-08-31-pre-linerror-fix`. Verified after:
> magnitudes 92,819 → **100,585** (+7,766 exactly, matching the dry run),
> 8232-1 4,035 → **9,541** (+5,506), **FAIL count unchanged at 29,455 — no
> verdict moved**, `PRAGMA quick_check` ok. The sweep check it was failing now
> passes. You do NOT need to run it again here. Run it on the WORK machine's
> database when you next pull there — these commands, in this order:

```powershell
.\.venv\Scripts\python scripts\backfill_linearity_error.py --db data\analysis.db --dry-run
```

**Since the 2026-09-22 rebuild this should report nothing to recover** — the rebuild ran the fixed
code (merged 2026-08-31, `8bfa146`), so every magnitude was stored the first time. Only if the dry
run reports values: take the backup, then run it for real (every script now needs the database
named — only the app opens the default one by itself):

```powershell
cp data\analysis.db data\analysis.db.bak-pre-linerror-fix
.\.venv\Scripts\python scripts\backfill_linearity_error.py --db data\analysis.db
```

Recovers 7,766 magnitudes across 20 models (8232-1: 5,506). Rehearsed on a
copy of the work DB — 400 recovered values checked against a fresh analyzer
run, all identical to the last digit. It writes magnitude columns only, so
**no verdict moves**; the code change was separately confirmed not to flip a
single pass/fail across the 2,439 tracks it can touch.

Expect 8232-1 to look bad rather than blank: median 2.3x spec, landing in the
same distribution as the tracks that never broke. That is the real number, and
it has been invisible for years.

The script also names 1,842 older tracks (8084-2, 7458, 8531-1 — all pre-2023)
it deliberately leaves alone: their `optimal_offset` is missing too, so they
need reprocessing, not a backfill.

### One number will move if you ever reprocess those older tracks

Those same 1,842 tracks carry an **inflated fail-point count** today. When the
offset came out NaN, every graded point compared as a failure, so the DB holds
things like **71 fail points where the truth is 13**. The verdict was right
(they really do fail) but the count is manufactured. Reprocessing corrects it;
the backfill deliberately does not touch it, so nothing changes under your feet.

Checked the whole blast radius against the work DB before committing: all
9,633 NaN-carrying tracks re-run — **0 verdict changes, 0 tracks newly marked
ERROR** — and 1,867 fail-point counts corrected downward (1,842 of them the
NULL-offset set above, plus 25 that shift by one). On 2,317 NaN-free control
tracks the new code is byte-for-byte identical to the old.

The sweep now fails if any model ever grades tracks it cannot measure again.

## ⚡ 2026-08-30 night — trim-vs-FT numbers change, and a new stats table

### 1. Trim-vs-FT was reading the wrong file — the pull fixes most of it

A unit that fails linearity gets re-trimmed until it passes, all on the same
day, and a two-track unit writes one file *per track*. The app was reading a
single file for the unit's verdict, which went wrong two ways: it could link
an early failing attempt (scoring a good unit as wrongly rejected), and on a
two-track unit a passing Track B could hide a failing Track A. Linearity is
zero-tolerance, so that second one was calling failed units passed.

**Just pulling gets you most of the correction** — the "every track must
pass" rule needs no repair at all. The numbers, company-wide over 12 months:

| | overkills | escapes |
|---|---|---|
| before | 1257 | 761 |
| **after pulling** | **1304** | **783** |
| after also repairing | 1238 | 806 |

Not all in the direction you'd guess: **6607's overkills go UP, 415 → 486**,
because it's mostly dual-track and its failures were being masked. **8508
gains 20 real escapes** (30 → 50) that were being hidden as agreement.

### 2. Optional, when you want the last few percent

```powershell
.\.venv\Scripts\python scripts\repair_trim_ft_links.py data\analysis.db
```

About six minutes, and it rewrites ~106k rows, so it's your call whether to
run it on the production database. All it adds is correct *ordering* among
same-day attempts — worth a further 66 overkills and 23 escapes company-wide.
Per model the difference is small: 6607 486 → 484, 8340-1 135 → 132, 8232-1
escapes 614 → 619. Look at the corrected numbers first and decide.

Until you run it, two QA sweep checks fail by design, naming this script as
the remedy. That's expected, not a broken build.

> **Correction, 2026-09-18.** Those two checks now **pass**. The sweep still
> exits red, but on three *different* checks, none of them caused by this
> work — they sit in code the capture wave never touched. One was a threshold
> set higher than the table can ever reach (fixed). The other two only fire
> because the newest 4,000 rows happen to contain no unmeasured point inside
> a graded band, and they are selected by `id DESC`.
>
> **So expect the sweep's red lines to CHANGE after the rebuild, for reasons
> that mean nothing** — a fresh database reassigns ids in ingest order, so
> "the newest 4,000 rows" become a different 4,000 rows. If the sweep looks
> different on the far side of the run, compare it against this note before
> assuming the rebuild broke something.

### 2. INVESTIGATE — the stats table that replaces the Excel round-trip

On the Model page: **n · avg · min · max** for untrimmed and trimmed
resistance, electrical angle, linearity error, margin to spec and sigma
gradient — split **ALL units | LIN-PASSING** (lin-passing = PASS + WARNING,
your rule: linearity is the disposition, WARNING is the internal sigma
watch). There's a **lot selector** next to the model and window pickers, and
picking a lot adds that lot's values beside the historical band with a
plain-English verdict per metric. "Export model to Excel" gains a **Stats
table** sheet that mirrors the screen exactly, so what you show an engineer
equals what you saw.

**Read the small print on two rows.** "Tracks that passed linearity" and
"Tracks already in spec before trim" count **tracks, not units** — they're
named that way on purpose. On 6607, 1,087 of 4,841 unit-days have one track
passing while another fails, so a track rate and a unit yield are genuinely
different numbers. Unit yield lives on the Dashboard, computed properly.

**Every cell shows what it threw away.** Your resistance columns contain
readings of 1e12 Ω and 0 — only 38 in the whole database, but on 6607 seven
of them dragged the average from a true 4,282 Ω to 32,079 Ω. Those are now
excluded per model, with the count shown. Same for 94 rows storing a sigma
gradient of 999.999, which turned out to be a marker on records whose
processing errored — they made 8856's average read 433.5 instead of 0.001.

**One thing I inferred, so check it:** "already in spec before trim" means
`untrimmed_error_max <= linearity_spec`. That's my reading of the columns,
not your words. It reads 17 of 9,922 on 6607.

## ⚡ 2026-08-30 evening — FOCUS rows now say WHY, and flag mismatched specs
Same pull, no schema change, nothing to retrain. Three things look different
on screen.

1. **Rows say what's driving them.** Each FOCUS row carries a short tag from
   the drift watch naming the metric most likely behind the excursion —
   so the row tells you where to look, not just that something moved.
2. **A blip that recovered ranks below a fire that's still burning.** If a
   model has run at its own baseline since its last out-of-control lot, the
   row says **"has run at baseline since"** and its rank is divided by the
   number of clean lots since. The failing-units-per-week number you see is
   still the real measured one — only the position in the list is discounted.
   Live example: **6126** blipped once on Jul 31 (33.3% against a 33.2%
   limit) and has run at baseline since; it sat at #3 and now sits at #4,
   below everything actively burning.
   Read "at baseline" literally — it means *back to its own normal rate*, not
   *good*. **8340-1** says it while running 73%, which is exactly its normal.
3. **NEW — the app tells you when trim and final test aren't grading the same
   thing.** Where a model's two stations hold different limits, the Model page
   shows an amber line under the verdict, and the FOCUS row is marked
   **⚠ trim/FT specs differ**. This matters because every cross-station number
   the app prints (escapes, overkills, the Gap) assumes both stations ask the
   same question — where they don't, an "escape" isn't a missed defect, it's
   two different requirements being subtracted.
   **Four of the eleven models on FOCUS are flagged right now, including the
   top two:** 8232-1 (100% of shared positions graded differently), 6126
   (96%), 8340-1 (24%), 6607 (21%).
   This is **visibility only** — nothing was re-graded, no verdict moved, and
   the app does not pick a "correct" spec. What to do about the mismatches is
   your call, and it's the biggest open question on the app right now.
4. **Your turn:** open 6126 and 8340-1 on the Model page. Those two rows are
   where all of this shows at once — the recovery marker, the driver tag, and
   the spec banner. Tell me if any sentence reads wrong.

## ⚡ 2026-08-30 — Triage's card wall is now FOCUS (do nothing but pull)
1. `git pull`, then launch as normal. No new database schema, nothing to
   retrain, nothing to click — the drift detectors you already trained keep
   running exactly as before.
2. **Triage's card wall is gone.** The top of the page is now
   **FOCUS — drifting now, biggest first**: a ranked list of models, biggest
   problem first, measured in extra failing units per week instead of an
   alert tier. A model only shows up while an out-of-control lot sits inside
   its last 5 lots — and it drops off the list BY ITSELF once a few lots run
   clean. No dismiss button, no queue to clear, nothing to acknowledge.
   Underneath FOCUS, a smaller "chronically high, stable" strip holds models
   that run a bad rate consistently but aren't currently drifting — that's a
   different problem (capability, not drift), so it's kept out of FOCUS
   instead of re-alarming on it every morning.
3. **The Model page headline chart changed.** It now opens on the SPC lot
   chart — fail rate per production lot, with a shaded band showing what
   that model's own history says a lot that size can do by chance, and
   flagged lots annotated in plain English. The old unit-dot chart is still
   there, one click away behind a **Lots · SPC / Units** toggle at the top
   of the chart.
4. **Evidence Excel export gains a sheet.** "Export evidence pack" now
   includes a "Lots (SPC)" sheet that mirrors exactly what the FOCUS row and
   the Model-page chart show on screen — same numbers, so the export can
   never contradict what you saw in the app.
5. **Your turn:** do one manual smoke pass after pulling — open Triage,
   click a FOCUS row (it should land you on that model's page, focused on
   the metric that triggered it), then toggle Lots/Units on the Model-page
   chart. That's the only step left undone; it needs eyes on the real GUI.

## ⚡ 2026-08-29 — scanning is fixed (do nothing but pull)
The Final Test folder took 68–75 minutes to scan every time because the app
re-read all 171,000 files to identify them. It no longer needs to.

1. `git pull`, then launch as normal. The database upgrades itself at
   startup — no buttons, no terminal.
2. **The first Final Test scan after the pull is a one-time verification
   pass.** The progress bar says "Verifying changed/legacy files… X/Y".
   Expect roughly 15–30 minutes on the share (it's the old work, done once,
   8 files at a time instead of one). Let it finish.
3. **Every scan after that costs about walk-time — a minute or two** for the
   full FT folder. Small daily folders are near-instant. Nothing to press:
   the records stamp themselves during that first pass.
4. The log now prints one line per batch with every phase and its cost:
   `Batch phases: walk 41.2s (171,006 files) | load 2.1s | check 1.4s
   (170,940 known in memory) | verify 66 files 8.2s | process 66 files 240s |
   rematch skipped (no new trims) | advance 3.2s`
   If anything is ever slow again, that line names the phase — send it over
   and it's diagnosed in one read. Per-file lines moved to DEBUG, so the
   5 MB log now holds days instead of three hours.

## ⚡ 2026-07-14 morning (after tonight's push, commit 3d894fa)
1. `git pull` on main.
2. Settings → ML Training → **Retrain drift detector** once (~1 min). The
   watch now covers 12 metrics including two FINAL-TEST ones: FT lot fail
   rate and escape rate (trim PASS → FT FAIL). Models that only ever appear
   in final-test data train too.
3. Process any folder as normal. The first batch auto-relinks final-test
   records to their trims (the log prints "Unlinked-FT rematch: N of M
   linked" — expect a large N once, since the 7-13 rebuild processed
   everything in one batch and FT files that arrived before their trims
   stayed unlinked). The match window is now 180 days (real trim→assembly→
   test dwell), so link rates jump.
4. What you'll see: Model + Triage pages now separate "WHAT THE APP IS
   TELLING YOU" (verdict, pills) from "WHAT YOU'RE LOOKING AT" (chart,
   units); the drift table groups metrics into process signals / trim
   outcome / final-test outcome; fail rates read as percentages.
5. NEW (7-14 evening): the Model page verdict now answers the wasted-laser
   question — "⚠ N% of trimmed units already met linearity BEFORE trim."
   Work-DB standouts to check first: 8877-4 (84%), 8167 (84%), 8436 (65%),
   8755 (59%), 8863 (50%). Those are candidates for raising the as-fired
   resistance target so the trim disappears. Also: unit charts now show the
   pre-trim dotted line, clicking a Final Test unit opens its sweep, and
   the Dashboard scrolls.

The app is finished and verified on the home copy of the database. Because
your WORK database is a separate copy, three one-time steps run there on day
one. Everything is a button — no terminal needed.

## 1. Get the code onto the work machine
Copy the whole project folder EXCEPT `data/` (or `git pull` if the work
machine tracks the repo). Two rules:
- **Never bring the home `data/analysis.db` to work** — the work database is
  the live one; keep it. Put it at `data\analysis.db` inside the new folder
  (create the `data` folder and copy the DB file over from the old install).
- Don't copy `.venv` — it gets rebuilt on the work machine.

Launch with **`run_v6.bat`** (new, replaces `run_analyzer.bat`): it has no
hardcoded paths, builds `.venv` and installs dependencies on first run, and
starts the V6 UI. The old `run_analyzer.bat` pointed at the 3.0.2 folder and
launched V5 — don't use it.

## 2. First launch (automatic)
The app upgrades the work database by itself the first time it opens:
- adds the new drift-tracking columns,
- tags any LTS3 (third laser) files already in the database as System C.
Nothing to click; it logs what it did.

## 3. Two one-time buttons (Settings page)
1. **Database Cleanup → Recompute unit statuses** — re-grades history under
   the correct rule: linearity decides pass/fail (zero tolerance); sigma is
   only a "watch" flag, never a rejection. On the home copy this re-labeled
   7,840 units that were linearity failures hiding as Warnings. It shows you
   the counts and asks before changing anything.
2. **ML Training → Retrain drift detector** — rebuilds the drift baselines
   with all of this week's fixes (corrupt readings can no longer own the
   alerts; sudden-jump detection now works after restarts).

Done. Process files as normal — Triage now updates itself after every batch.

## 3½. After pulling the 2026-07-10 fixes: rebuild the venv ONCE
Delete the `.venv` folder in the project directory, then launch `run_v6.bat`.
It rebuilds with PINNED library versions — the exact set proven at home.
(Friday's processing failure was an unpinned install resolving a newer
pydantic with different behavior. Pinning ends that class of surprise.)
The app also self-checks its environment at every launch and writes
"Environment OK — …" (or a plain-language failure) at the top of the log.

## 4. Two things to watch the first week
1. ~~**First LTS3 batch.**~~ **DONE — 547 real files processed as of 2026-08-19,
   0 errors. Superseded; the note below is kept only for how the folder
   detection works.** LTS3 support is tested against synthetic files but no
   real third-laser file has been through it yet (no sample existed). Process
   the first LTS3 folder, then check the unit shows System C on the Model
   page. If a file errors, it will say so loudly — send it to Claude.
2. **Fix the mislabeled FT file.** `8074-sn4 blue-1_12-18-2026_9-55 AM.xls`
   (model 8074, SN 4) carries a future date from a typo in the filename. The
   dashboard excludes and flags it; correct the filename to the real test
   date and reprocess (or delete the record). The ⚠ note clears itself.

## What changed since the version you had at work
- **Processing is fast again.** The "checking against database" hang is fixed
  (the scan no longer re-reads every known file over the network).
- **No more freezes.** The intermittent lock-ups had a real cause (background
  work touching the screen); that whole class of bug is gone.
- **Yields tell the customer truth.** Headlines are linearity yield
  (pass + watch), with the clean-pass/watch/fail split underneath. The
  company trend chart on the Dashboard shows it by week/month, split by
  laser system — including the new LTS3 laser as its own line.
- **Third laser (LTS3) supported.** Files under an LTS3 folder are tracked
  as System C automatically. Keep LTS3 files under their LTS3 folder — the
  folder name is how the app knows.
- **Charts read correctly.** Units draw as dots with a daily-median trend
  line; suspect readings are clamped to the edge and counted, never hidden;
  every chart says how fresh its data is.
- **Alerts are trustworthy.** Clicking an alert always lands on the model's
  data (never an empty chart); one corrupt reading can't fake a +16σ alarm;
  σ is explained in plain language on the Model page.
- **Investigation tools.** Unit chart has a track selector for multi-track
  units; "Save chart…" produces the print-ready document with unit info,
  metrics, and a status box (like V5's export, with the status rule fixed);
  "Export evidence pack" gives the model's full history in Excel with a
  monthly better-or-worse summary.
- **Dashboard Gap column.** Trim% − FT% per model: big negative = rejecting
  good product at trim (overkill), positive = escapes reaching final test.
- **Final test overlay, on the unit chart.** Open any unit and flip the
  "Final test overlay" switch: the linked final-test sweep is drawn over the
  trim trace in orange, with its OWN correction and its OWN spec limits (the
  FT station makes its own adjustment — grading it with the trim's would draw
  a curve nobody measured). The caption names the linked file's date and the
  match confidence. If the unit was final-tested more than once, you get the
  NEWEST test and the chart says "newest of N". "Save chart…" includes the
  overlay when it is on. When there is nothing to show — no link, a match
  below 0.70, no stored sweep, or an FT file whose position column isn't a
  position — the switch is greyed out and the caption says which of those it
  is, instead of a blank chart. This was the last thing V5 could do that V6
  could not.
- **Unmeasured points are visible.** A point the tester recorded no value for
  is counted as a failure (a zero-tolerance spec can't call an unmeasured
  point good) — it now shows as a hollow purple square on the axis line at
  the position it belongs to, so the marker count on the chart matches the
  fail count beside it. The document adds "Unmeasured: N (counted as fail)".

## If something looks wrong at work
Tell Claude what you saw — screenshots help. Two self-check programs ship in
`scripts/` and run automatically during development; you never need them,
but they're why each change arrives verified.

## Known items still on the list (not blockers)
- ~~Trim-vs-FT overlay chart inside the unit view~~ — **done 2026-08-31**, see
  above. V5's Compare page no longer holds anything V6 lacks; V5 remains
  launchable as the fallback until you have used the V6 overlay at work.
- ~~Fix Missing Tracks~~ — **closed 2026-08-31.** The tool now lives in V6
  (Settings → Database maintenance), so no V5 fallback needed. What it will
  actually find on your database: **264 final-test + 3 trim records** with no
  stored sweep, re-parseable only at work (the source share). The long-carried
  "NULL-array rows" worry turned out to be by-design: those tracks are the
  untrimmed second tracks of 2-track units and still hold their pre-trim
  sweep. Zero gradeable tracks lack their waveform — now pinned by the
  self-check so it stays true.
- The 2.1e8 Ω-style historical bad readings get flagged at ingest going
  forward; the stored ones are excluded-and-disclosed by the stats table.
