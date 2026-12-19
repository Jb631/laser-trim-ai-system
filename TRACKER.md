# Tracker

What is open, in what order, and who holds the next move. Updated in the same
commit as the work it describes. `BRING_TO_WORK.md` stays the place for
step-by-step instructions at the work machine; this is the index above it.

Last updated: 2026-12-18

## ▶ Where things stand (Claude, 2026-12-18)

**Latest, 2026-12-18 night (G9-G16) — the grading, checked against every stored track.** You
asked whether a file saved with the wrong offset is graded as a fail when it is really a pass. It
is not: the app never uses the file's offset, it finds its own. Every stored PASS (74,857 laser
tracks, 120,086 final-test tracks) is reproduced exactly, and all but 176 of the 64,252 stored
FAILs cannot be passed by ANY offset or angle the rules allow. **Three errors found and fixed in
the code:** the 176 were a search that could miss a passing offset on models with an angle
tolerance; laser 2 and 3 points past the unit's angle were graded (1,283 tracks fail only on
them); 2,956 laser 1 files with no cut and no read voltage were stored as failed trims. **Nothing
stored moves until its file is read again — your move at work: Settings ▸ Database ▸ Read again
what the fixes change…** (7,548 laser files and 79 final tests; BRING_TO_WORK).

**Your ruling, later the same night — "i would only drop points that are past the angle or 10v" —
replaced the second fix.** What I had pushed (`1eb4331`) cut each laser 2/3 sheet at its own point
count. That was wrong both ways against your rule: it dropped real points INSIDE the angle (7281)
and it kept counted points PAST the angle (8863, 8074 — the old G9b). The app now drops a point
only when its theory is above the sheet's test voltage (G9). **Pull again before you run the
re-read** — a file read with `1eb4331` loses rows that the stored numbers cannot find again (you
had not run it: it was pushed that evening). G14 and G16 follow from the same ruling: those points
are inside the angle, so they stay graded as they are; you said you will get copies of those
models. One thing your rule leaves that I want you to see (G9c): on 7065-1 and 7063-A the sheet's
169th row reads 0 V where 9.57 V is expected, inside the angle, and all 72 units fail on it. Still
open and mine: G15 (final-test limit columns read wrong on eight models).

**Latest, 2026-12-17 evening (K8):** one app in the code. The V6 screens and the .exe packaging
are deleted -- you said no coworker ever got the app, and that was the only reason they stayed.
`python -m src` (`run_new.bat`) is unchanged for you; `--v6` now says the old screens are retired
and opens the app. The new unit window prints why no offset rescues a failing unit, which V6 said
and the new screens had dropped. **New: Overview ▸ Export summary** -- the four figures and the
lists for the period on screen, as an Excel workbook, the same numbers as the screen (it replaces
V5's "Export Summary"). **New: Overview ▸ Drift watch** -- the models the drift watch flags now, in
words. **New: Charts to PDF** on a model's Units and Final test lists -- the rows you pick, a page
each, in one PDF. **New: a chart over Overview ▸ Month by month** -- each laser's and final test's
yield, a bar a month (V6's company trend, now counting units).

**New on 2026-12-16 — section K, the upgrade.** You said "i reply on this app for yeild data and
after tonight im concerned my data im using for reports is not correct", then set the goal:
complete the app upgrade. The order is yield first, screens second. **K1 is done:** every yield
per unit now comes from one rule, so the worst-models list and a model's own page give the same
number (the list used to count files: 6607 read 59% where its units were 39%), and files marked
suspect or dated in the future are left out and said so. **K2, K3 and K4 are done too:** a letter
ending a model name is counted as a track or a cup of its model (8508's four tracks are one unit:
52% final over the last twelve months, where its four names each read 68-92%); a final test that
names a letter is linked to that letter's trim (408 old links are moved, once, at the next start);
final-test yield is per unit, every kind of test it needs passed (all models, last twelve months:
88.9% of 6,984 units, where 86.2% of 11,861 files passed); the model export's Monthly summary
leads with units and calls files files. The models that move are listed under K4. **K5 is done
too — the new screens.** Double-click `run_new.bat` at work (`launch_new.command` on the Mac): a
dark window with five places — Overview (where the loss is: units at laser trim and final test,
model by model), Model (one page per model: the four stations, a chart per measurement with its
limits, and the export's lists live — sort, search, copy, open a unit's chart), Findings, Process
and Settings. Its numbers are the same unit rule as K1-K4, and on a model's page the units behind
the trim figure can be re-counted from the list: each row says whether it counts and which unit it
is. `run_v6.bat` still opens the screens you know; nothing was taken from them. **Your move:**
pull, run `run_new.bat` once (it installs the screens' library, about 85 MB, the first time), and
say what is wrong or missing. Steps: `BRING_TO_WORK.md`, 2026-12-16.

**Know this before a number goes in a report:** at final test, first-pass yield can sit ABOVE
final yield. It is not a mistake. A unit's result is its LAST test, and passed units are tested
again all the time (470 re-tests in the last 90 days followed a pass, most the same day) -- so a
unit that passes and then fails a re-test is a failed unit. Last 90 days to 11 Dec 2026: 87.1%
first-pass, 86.2% final, because 46 units passed and then failed a re-test (27 of them 8232-1)
and only 25 failed and then passed. The cards on the new screens now say it under the figure
("46 passed, then failed a re-test"), at laser trim too. If a re-test after a pass should NOT
overrule the pass, say so -- that would be a change to the rule, not a fix.

**Ruled 2026-12-17 — the dollars lost at final test charge each failed UNIT once (K6).** You
picked "Each failed unit once". A unit that failed three times is charged once; a unit that failed
and then passed its re-test is not charged at all. Every screen that shows the figure uses the one
rule now. On the work data (90 days to 11 Dec 2026) that is 320 failed units where 630 failed tests
were charged, so the total reads about 47% of what it did. Before a dollar figure goes in a report,
take it from a screen running this version.

**Opened on the Mac's real database, 2026-12-17, with your go.** A backup was made first
(`data/analysis.before-relink.db`, byte-for-byte the database before; delete it once you are
satisfied). The one-time re-link ran: 408 final tests moved to their own letter's trim, 114
unlinked, 209 linked; no other table changed, and the database checks sound. Every page loaded.
Later the same day, also with your go, D3's repair ran on it (second backup:
`data/analysis.before-d3-repair.db`): 748 final-test links re-pointed, 1,168 newly linked, none
removed. The QA sweep has no red line left.

**New on 2026-10-04 — option B and the finish pass (J8).** With TMOG open you said "this is an
example of a finished peice of solftware", then picked B. The Overview is now a list of models
with the selected model's detail beside it, under the yield-by-laser chart; the top bar's three
pages sit together with icons; every page has a status bar; titles are in Marcellus. You then
asked of the list's rows "these little charts and % dont mean anything?" and picked C: each row
says what changed, shows twelve months as bars on one scale, and gives the 90-day pass %, under
named columns. A finish pass fixed the rough edges from the screenshots (one date format, real
buttons, clearer Model-page tabs, chart axes, the Process page's folder rows). An independent
review found seven things; all are fixed. One older bug turned up on the way and is fixed too:
the Model page's "Export charts (PDF)" could mark fail points on a passing unit the analyzer
had rotated. **Yours: pull and look** — the top of `BRING_TO_WORK.md` says what changed.

**New on 2026-10-02 — section J, from your handoff:** "im just not happy with the app, there is
so much going on its hard to see what is what" and "im also concerned about dirty data and
accuracy of the app telling me things are drifting". **Drift you can trust is done (J1):** four
rules decide what may raise an alarm, and on the home copy the flag list falls from 49 models to 7
— every one the audit called real stays, every one it called false is gone. The app rebuilds its
drift state by itself at the next start (about ten seconds). **The redesign is built too (J2–J4):**
the Graphite look; a top bar (Overview · Models · Settings · one blue "Process new files") instead
of the sidebar; the Overview — 13 cards on the 30 Sep data, each saying why it is there, then
"Everything else"; and each model's page in the layout you picked, C — a header over four tabs.
Triage is retired. An independent review found four real problems in the first cut; all are fixed
(J3). **Yours: look at it** — the top of `BRING_TO_WORK.md` says what changed — and say what reads
wrong. Your J5/J6 answers are in.

**New on 2026-09-30: the app can be packaged as an .exe for your coworker** (section I; the steps
are at the top of `BRING_TO_WORK.md`). You asked for two things — "make sure the code is good for the
database and instruction for me to package when im on my work computer" — and both are on `main`: a
packaged copy opens only the database in the `data` folder beside its own `.exe`, whatever
`config.yaml` names, and one command at work builds it and makes the built app check itself. **It has
never been built** — that needs Windows, and nothing was downloaded on the Mac — so your first build
at work is the test (I5). Your own way of running the app does not change.

**On `main`: everything** (as of 2026-09-26, unchanged since). The /goal of 2026-09-23 — finish the redesign, every parse upgrade and fix,
and the task list — is done on my side. At work: `git pull`, then read the top sections of
`BRING_TO_WORK.md` down to the ones you have already done, and **refresh the findings once** (Settings →
Database → Refresh process findings). Pushed across 2026-09-24/26, each after its reviews and the whole
test gate in the main checkout: facelift steps 1–2 and their follow-ups (F1–F5, incl. your "Inactive"
label); every parse fix (G); the database guard; the findings catalogue — 11 analyzers (B6, B1c); the
ingest speed plan — batched saves, worker processes, workers that come back (A3/A4/A5); and the
`manager.py` split (C2). **Nothing of mine is in flight.** What is left is yours: the save probe and a
two-minute app run at work (A6), and the decisions below; the parked items under A3 and C2 are
optional follow-ups, none urgent.

**The rebuild is done** (B2: 168,501 files in 21.8 hours, finished 2026-09-22) and every number
that rested on a final-test verdict has been re-derived on it (B3).

| Workstream | State | Next move |
|---|---|---|
| **A. Processing speed** | A3/A4/A5 shipped 2026-09-25/26 (batched saves; worker processes; workers that come back) — every stored row identical | your two-minute run and the save probe at work (A6) say what the laptop gains |
| **B. More useful information** | rebuild done; the findings catalogue complete — 11 analyzers (B6, 2026-09-25); laser 1's TrimVolts captured | the back-fill (James, optional) → B7 cut-length model |
| **C. Review and refactor** | C1 done; C2 steps 1–6 done 2026-09-25 (`manager.py` 10,000 → 6,900 lines, moved not changed) | — (§7 says stop there; small candidates below) |
| **D. Checks at the shop** | D1, D4, D5, D6, D7 open (D3 done 2026-12-17) | James |
| **E. Backlog upload** | shipped (E1) | — |
| **F. Facelift** | steps 1 and 2 shipped; F4 follow-ups shipped | F5 "Inactive" models (+ F4's review gaps) — Claude |
| **G. Parse fixes** | all built, reviewed and pushed (`422da7a`) | — (the back-fill is yours, optional) |
| **K. The upgrade: yield you can trust, then new screens** | K1-K5 done 2026-12-16 (one unit rule at both stations; letters are tracks or cups; the new screens, `run_new.bat`); K6 done 2026-12-17 (dollars at final test: each failed unit once) | James: run `run_new.bat` at work and say what is wrong or missing |
| **J. Redesign and drift you can trust** | J1–J6 shipped; option B and the finish pass built, reviewed and pushed 2026-10-04 (J8) | James: look at it; the rest of J5 (Unknown + one-off names); J7 option |
| **I. The app as an .exe for a coworker** | code, build script and steps on `main` (2026-09-30); never built — that needs Windows | James: the first build at work (I5) |

### One thing of mine to own (2026-09-24): the home database was written to

Twice today a verification script run by one of my subagents opened `data/analysis.db` on the Mac
READ-WRITE — the file I had undertaken never to write. Each called the processor on a test file
without redirecting its database first, and the processor looks up model specs in the app's
default database, which on the Mac is that file. Opening it ran the app's start-up migrations.
**What changed** (every figure from read-only queries): five new, EMPTY columns (`error_reason`,
`increment_volts`, `increment_volts_first_row`, `increment_volts_truncated`, `initial_trim_value`)
and two bookkeeping rows in `app_meta`. **Nothing else:** no row in any table carries that day's
date; the ERROR (237), Unknown-model (381) and laser-3 (547) counts equal what was measured before;
the start-up unit_id backfill provably had nothing it could change; SQLite's own `quick_check`
reads "ok". These are the same changes the app makes by itself on its first launch with this code.
**Your WORK database is untouched** — this was the home copy. **What I did about it:** the Mac file
is now read-only (`chmod a-w`), so a stray write fails loudly instead of landing, and every brief
now explains exactly how the processor reaches the database. (I first wrote here that the app would
open it read-only; the final review proved it could not — my check had used an empty database, and an
unguarded start-up backfill stopped the app. That backfill is guarded now, `9d10803`.) **Since
2026-09-25 the code itself prevents a repeat** (`ffd2516`): outside the app, asking for the database
without naming one refuses before any file is opened, and says so once — so a script like those two
stops with a message instead. **Write access is back (2026-09-26, when the session's agent work
ended):** the file is `-rw-r--r--` again, unchanged since 2026-09-24 12:17 (same 6,233,235,456 bytes,
`quick_check` ok). Nothing to run before using the app at home; its first launch adds the one new
column (`track2_parameters`) in seconds.

### Decisions that are yours

**New since 2026-09-23** — D4 (what the old template's `Start Point` / `End point` means), D5 (what
"Micro-Lin max. error slope" is for), D6 (were the 8506A/8506B limits loosened by ECN?), D7 (the work
laptop's screen resolution and Windows scaling), D8 (which element 8397-2's "Section 3_0 Test" files
test) — all in section D. Plus D1 (which 8232-1 limit table is the intended one) and H4 (retire V5). D3 is done
(2026-12-17).

**Ruled on 2026-12-18** ("i would only drop points that are past the angle or 10v, ill have to get
copies of those models"): G9b — a counted point past the angle IS dropped (built, G9). G14 (a limit
row whose two limits are the same number) and G16 (a graded point with no reading) — those points
are inside the angle, so nothing is dropped and they fail as now; you are getting copies of those
models (7965, 7478…) to look at them yourself.

**New from that ruling — G9c:** a row the machine writes after the sheet's own point count, INSIDE
the angle, stays graded. On 7065-1 and 7063-A (laser 2) that row reads 0 V at a theory of 9.57 V:
all 72 units are stored FAIL, 18 of them for that row alone (plus one 8585 and one 8614). Is that
row a reading? (Section G has the numbers; nothing is changed.)

**Still open from 2026-09-20** (none answered yet):

1. **Ungraded final tests count as PASS** at file level and FAIL at track level. Small overall (0.19 %),
   large per model: 8502 reads 27.6 % FT pass, 15.5 % over files that were really graded.
2. **One definition of yield.** The Excel export says 12.3 %, the app says 76.0 %, same data (the
   export counts WARNING as a failure; your rule says sigma is never a rejection).
3. **"Fix Missing Tracks" writes invented numbers** (sigma 0, spec 0.02). Proposal: write blanks.
4. ~~**Five backfill scripts write to the work database by default**~~ — **settled by the guard
   (2026-09-25, `ffd2516`), yours to undo:** each script now needs the database named
   (`… data\analysis.db`); `backfill_trim_effort.py` still has no dry run (its header says back up first).
5. **A full final-test rematch can fire at app startup** after a migration — the shape of the 09-14 night.
6. Sidebar: **Findings** sits third, after Investigate. Say if you would rather it lived on Home.
7. Backlog prices are MERGED on upload (a model that drops off the backlog keeps its last price).
8. A no-cut check sweep is a real measurement of the unit at that moment. Should it count for anything?

## Which laser is which

The shop's numbers do NOT follow the code's letters (James, 2026-09-20):

| Shop name | Folder | Code | Records |
|---|---|---|---|
| **Laser 1** | `LTS` | System B | each pass's sweep + that pass's settings |
| **Laser 2** | `DLTS` | System A | the same, **plus the cut applied, trim current, target output and measured output at every position** |
| **Laser 3** | `LTS3` | System C | laser 2's sheet format (not laser 1's — corrected 2026-09-24; pinned by `tests/test_laser3_is_read_like_laser2.py`), including the per-position cut data |

## A. Processing speed

A full rebuild reported 158 hours. The laptop and the parser were never the
problem — per-file conversations with the share were. Same code, same laptop:
14 files/sec on local files, 0.5 on the share.

- [x] **Read each file once, not six times** — `0add30e`
- [x] **One file-info lookup per file, not twelve** — each costs 113 ms on the
      share — `74924ae`. Together: 1907 → 976 ms/file, measured on the laptop.
- [x] **…then corrected the same day** — `30c66ff`. The first version shared a
      lookup for ten seconds, which let a just-rewritten file look unchanged and
      be skipped; two existing tests caught it. Sharing is now per parse, never
      by clock. Lookups per file: 12 → 4 (the unsafe version reached 2). On the
      VPN expect ~1.2 s/file rather than the 0.98 s measured before the repair.
      Reaching one lookup safely means carrying a read-time snapshot through
      the processor — do it inside A3, where that code is opened anyway.
- [x] **Speed probe** — `scripts/ingest_speed_probe.py`, times each layer
      separately, writes only to a throwaway database.
- [x] **Ping through the tunnel: 54 ms, no loss** (2026-09-20). A file lookup
      costs 113 ms = **two round trips + ~5 ms of server time**. So the server
      and SentinelOne are NOT the slow part; distance is. The VPN is not narrow,
      it is 54 ms away, and the app made ~45 round trips per file (now ~17).
      Claude's earlier "20 Mbps bandwidth ceiling" is withdrawn as unproven —
      robocopy's 2.5 MB/s may be a one-connection limit, not the pipe.
- [ ] **A1 · Run the probe AT WORK, on the office network.** *James · 1 minute.*
      **Prediction, now strong:** round trips at work are under 1 ms, so lookups
      should read ~1–2 ms and the app should run near 14 files/sec.
      `cd C:\dev\laser-trim-ai-system` first, then
      `.\.venv\Scripts\python scripts\ingest_speed_probe.py "\\192.168.66.9\BTXData\Departments\System Data\TEST_DATA\DLTS" 25`
      Read the `stat` figure on the first line:
      **~1 ms** → the VPN was the limit; rebuild at work, expect 5–6 hours.
      **~113 ms** → the file server (or SentinelOne's handling of the share) is
      slow even on the LAN; raise it with IT and go to A2.
- [ ] **A1a · Is the share making PARSING slow?** *James · 2 minutes, safe to run
      while an ingest is going.* `scripts/parse_locality_probe.py` times the SAME
      files where they live and again as local copies. **Why it exists:** the work
      laptop parses at 231–293 ms/file where the Mac does 67.8 ms on comparable
      files, and a 4× CPU gap on a 48 GB laptop is not credible. `raw read` prices
      ONE read; parsing opens the workbook AGAIN through pandas and walks a dozen
      sheets, so anything charging per OPEN (SMB round trips, on-access scanning)
      hides inside the parse number.
          `.\.venv\Scripts\python scripts\parse_locality_probe.py "\\192.168.66.9\BTXData\Departments\System Data\TEST_DATA\DLTS" 25`
      Local much faster → A2 (mirror, ~73 GB). No difference → A3 (processes).
- [x] **A1a · Is the share making PARSING slow? NO — measured at work 2026-09-21.**
      `parse_locality_probe` on 25 real files: on the share 172.8 ms/file, local copies
      **201.1 ms/file — local was SLOWER (0.9x)**. So the share and the scanner are
      cleared, and **A2 is dead: mirroring 73 GB would have bought nothing.** (James:
      "im not copying all the files to the computer thats crazy" — and he was right.)
      Parsing there is CPU-bound at ~173–293 ms/file against the Mac's 67.8, which is a
      real single-core gap between the machines, not a defect.
- [ ] ~~**A2 · Local mirror of the share**~~ **— RULED OUT** (A1a above: local is no
      faster than the share). Kept only so nobody proposes it again. — now UNLIKELY to be needed (the ping
      cleared the server); only if A1 still shows slow lookups on the LAN.
      The idea was one `robocopy /MT:32 /Z` copy, then rebuild at local speed. The
      measurement says there is no local speed to gain.
- [ ] **A6 · Run the save probe at work — James, ~6 minutes** (the top section of BRING_TO_WORK):
      it measures the laptop's own save and flush cost and where the loop's time goes, on a
      read-only copy, and answers the design's one open question (below). Paste the whole output
      back, with the three questions there.
- [ ] **A3 / A4 / A5 — DESIGNED AND PLANNED 2026-09-25**: spec
      `docs/superpowers/specs/2026-09-25-ingest-speed-design.md`, plan
      `docs/superpowers/plans/2026-09-25-ingest-speed.md` (12 tasks). **What it measured, which
      corrects A0 below:** a save into the 6 GB database costs 4–5 ms — the batch line's "save" was
      mostly waiting for Python's lock while four parser threads ran (33 ms wall, 5 ms CPU); A0's
      339 ms "parse" came from probes whose throwaway database had no model specs (the real analysis
      costs ~48% more); and with worker PROCESSES the parse and the save overlap instead of adding,
      so A0's 1.35x cap does not hold — a prototype (8 workers, one consumer saving 20 files per
      transaction) ran laser-2 files at 13.3 ms/file against 102–116 today, on the Mac. Every
      final-test save also scans the whole final-test table (no index on `file_hash`: 22 ms → 3.5 ms
      with one). About 200 ms/file of A0 does not reproduce off the laptop — the probe (A6) says
      whether it is in the code (processes remove it) or in the app and machine (they do not).
      Tasks 1–4 are shipped (the probe; the batch line's save CPU beside its wall time; the
      `file_hash` indexes — 0.085 s to add on the 6 GB database; WAL's safe flush setting and a 64 MB
      page cache — which also made the connection hook that enforces foreign keys actually run, as it
      never had). **Tasks 5–10 — A4, the batched saves — shipped the same evening:** the ingest saves
      20 files per transaction (a savepoint per file, "processed" exactly when committed), the
      worker returns what it found and one writer saves it, and the counts come from what committed.
      Proven on 200 real files, then independently on 112 of every kind, then on 100 with the
      trained models loaded (composite-risk score and predictors): every stored row identical to the
      old per-file path (27,419, 33,093 and 35,003 values). (That last check exists because the tests
      had been reading the trained models from wherever they ran — they now never read a checkout's
      real models, and the app finds its models under its own folder.) On the Mac the save fell 5.4 s → 0.6 s
      per 200 files while the total barely moved — parsing dominates here, as the design said; the
      laptop's slower disk should gain more (A6 will show). Two rules came with it: **a database
      error during a save never marks a file unreadable** (only a problem in the file itself does,
      with its reason; the file stays new and is retried), and **a folder stops, named, when whole
      batches fail to save** instead of marking thousands of files. Tasks 11–12 (worker processes;
      workers that come back) are next — Claude.
- [ ] **A0 · WHERE THE INGEST'S TIME ACTUALLY GOES — measured at work, 2026-09-21.**
      From the app's own batch line: `load 0.0s | check 0.3s (62,323 new) | verify 0
      files 0.0s | process 674 files 520.1s`. **The pre-pass is free** — 0.3 s to
      classify 62,323 files — and every second is inside the per-file loop, at
      **771.7 ms/file**. `pool_probe` on the same machine puts parse+analyse through
      the SAME 4-thread pool at **339.2 ms/file**. So **56% of the ingest, 432 ms a
      file, is spent outside parsing** — and a process pool cannot touch any of it.
      *(Superseded 2026-09-25 by the design: the save is 4–5 ms, not the 432 ms, and processes overlap
      parse and save, so this cap does not hold — see A3 / A4 / A5 above.)*
      By Amdahl that caps A3 alone at `1/(0.57 + 0.43/2.5)` = **1.35x**: 70 hours
      would become 52. **A3 is therefore NOT the first move; it was until this
      measurement.** The prime suspect is the save, which is serial by construction:
      `run_folder` pulls each result off the generator and calls `db.save_analysis`
      one at a time on the consuming thread while four parser threads contend for
      the same GIL — and save cost climbs as the database grows, with
      `cache_size` at SQLite's 2 MB default against a file heading past 5 GB.
      The batch line now prints `of which save Xs (N%, N ms/file)` and `rest`, so the
      next two-minute run says whether the save is the 432 ms or only part of it.
- [x] **A3 · DONE 2026-09-26** — worker processes parse while one writer saves (≥ 200 files; up to 8,
      fewer on low memory; spawn on every platform; they never open a database — a worker that tries
      is refused and named; they exit with the app, even if it is killed; Stop and closing reach them
      while they start). 150 real files with the trained models: old code = threads = processes in
      37,916 values. On the Mac (local copies) parsing ran ~3.6× faster for DLTS, the whole loop ~2.9×;
      at work the share and the laptop's disk set the ceiling — A6 measures it. Parked, not needed now:
      send each worker only its folder's predictors (48 MB → less, a faster start); a one-worker retry
      for a file that kills a worker (today it is re-run in the app, which dies if the file is the
      cause — as before A3); a gate run on Python 3.12 (needs downloads — your permission); a worker
      that dies DURING the pool's start, after the executor last checked, is noticed only at the 120 s
      start limit (CPython's own behaviour; Stop and closing still work, and the folder then runs on
      threads) — the start's wait loop could check for dead workers.
      Was: **A3 · Processes instead of threads.** *Now gated on A0.* *After the rebuild.* Measured on 96
      real files: threads give **1.0×** at 1, 4, 8 or 16; processes give 3.6× at
      4 and **6.8× at 8**. The thread pool and its cap of 4 were built for the
      old 8 GB PC; the new laptop has 48 GB. Needs a design, not a patch:
      the processor writes "skipped" records to the database from inside the
      worker (six places); under tests each worker process would open the REAL
      database; and Windows starts processes differently from the Mac. No gain
      over the VPN (bandwidth-bound) — it pays on local files or a fast LAN.
- [x] **A4 · DONE 2026-09-25** (see A3 / A4 / A5 above). Was: **A4 · Batch the saves** — **promoted above A3** by A0: saving is the SERIAL
      half of the loop, so it is the half a worker pool cannot help. The "~24 ms on
      the laptop" in the old note is stale — the speed probe measured 28.9 ms into an
      empty scratch database and **109 ms under the rebuild's own write load**, and
      the real database is far bigger than either. Pragmas are part of this
      (`synchronous=FULL` fsyncs every commit; `cache_size` is 2 MB). A/B'd on a copy
      of the 3.7 GB work database on the Mac: **3.9 ms/save either way** — a null
      result about THIS disk, not an answer about the laptop's, where a save costs
      7-28x more.
- [x] **A5 · DONE 2026-09-26** — a worker dropped for memory comes back after two calm checks below
      80% (one fewer above 90%, one at a time above 95%), each change logged; Stop now works on the
      memory-critical path too (it was ignored there). Was: **A5 · Worker count only ever goes down.**

## B. More useful information — the original goal

Spec: `docs/superpowers/specs/2026-09-17-process-recommendations-design.md`.
The app tells James what to change about the process to raise yield. It never
screens parts.

- [x] **B1 · Capture what the parser threw away** — every trim pass, the laser
      settings, and on laser 2 (DLTS) the per-position cut length, trim current,
      target output and measured output. 17 commits, `adcc1ce..5f94dc4`. Proven to
      change nothing that existed: 645 real files, 26 stored columns.
- [x] **B2 · Fresh-database rebuild — DONE** (James, finished 2026-09-22; carried home and
      verified 2026-09-23 with `scripts/verify_rebuild.py`: 6.23 GB, a fresh database, so all
      151,793 final-test records were graded by the current code). The copy home took three
      tries through OneDrive; `scripts/snapshot_db.py`
      now makes the one-file copy that avoids a torn journal.
- [x] **B2a · Working from home without the rebuild** (2026-09-20).
      `scripts/pull_model_slice.ps1` copies a few models' folders down the VPN
      (default 8232-1 and 8340-1, ~3 years); `scripts/build_dev_db.py` turns any
      folder into a throwaway development database with the new tables filled
      (refuses the real database by name). A 1,294-file sample database already
      exists on the Mac: `Work Files/dev_db/sample.db`, built in 69 s, 0 errors,
      839 captured trim passes. **8232-1 is the model to go deep on: 86% of its
      tracks need a second pass.**
- [x] **B3 · Re-derive every number that rests on a final-test verdict — DONE 2026-09-23**
      on the rebuilt database. **The resistance-target figures were laser-side numbers**
      (laser linearity verdict AND trimmed resistance inside the station's window), not
      final-test ones, so the re-grade could not move them — and they reproduce: **8232-1
      −0.63** over 30 months (best 2024-11, incoming 4,171 Ω → 73%; worst 2023-11, 4,550 Ω →
      10%), 8340-3 +0.54 (was +0.56), 6607 +0.35 (was +0.38); 6952, 8340-1 and 8202-1 still
      weak. **One changed: 8397-2 is now +0.25 (was −0.45)** — weak, and the other way.
      Against the re-graded FINAL TEST the link is weaker (8232-1 −0.34) — consistent with its
      failures being made at the laser and rescued by hand trim. Unchanged caveat: 8232-1's
      best months coincide with the one-cut → two-cut recipe change, which `ink_target`
      already holds constant. Nothing on the app's screens rests on a pre-rebuild final-test
      number; they compute live.
- [ ] **B4 · Four cheap questions about the trim passes, before any model.**
      *First look at question 1, 2026-09-20 — sample database, laser 2 (DLTS) only,
      482 tracks pooled across ~240 models, measured as error spread (max − min,
      immune to offset shifts):* **the first pass does NOT generally make
      linearity worse** — it did in only 10% of tracks; the median spread falls
      0.15 → 0.048. The one file seen on 09-17 (0.163 → 0.191 → 0.063) was the
      exception. What does stand out: tracks that end up needing 2+ passes START
      worse (0.174 vs 0.143) and the first pass leaves them at 0.065 where
      one-pass tracks reach 0.039. Thin and pooled — redo per model on the
      8232-1 slice. The questions:
      does the first pass make linearity worse (one file: 0.163 → 0.191 →
      0.063)? · which cut lengths pass first time? · was there a cut that
      avoids the second pass (2nd and 3rd passes are 23% of tracks)? · do the
      three lasers differ?
- [x] **B4 on 8232-1, first answers** (2026-09-20, home slice `Work Files/dev_db/slice.db`:
      9,862 files, 19,903 captured passes, 0 errors). Yardstick = best-offset worst
      point against the per-point limits; it matches the app's stored verdict on
      **2,472 of 2,472 tracks**, so it can be trusted on intermediate passes.
      - **"86% need a second pass" is a RECIPE CHANGE, not parts failing.** On laser 1
        (LTS) 8232-1 ran a one-cut recipe until mid-2024 (98% one cut in 2023 H2) and a
        two-cut recipe since (94–98% two cuts from 2025 H1). On laser 2 (DLTS, 2013–22)
        it was always two: 77% exactly two cuts, 15% three.
      - **The second cut is what buys the yield.** Same units, before and after: 18%
        inside limits after cut 1 → **52% after cut 2**. One-cut recipe ended at 23%
        trim PASS; two-cut at 53%. The first cut rarely makes things worse (4–8%).
      - **Incoming resistance still matters with the recipe held constant:** inside the
        two-cut era trim PASS fell 67% → 41% while median incoming R rose 4,136 → 4,660.
        Four half-year points, the first only 82 tracks — suggestive, not proven.
      - **So the 10% → 73% yield history credited to the resistance target has three
        changes tangled in it:** the move from laser 2 to laser 1 (2022–23), the recipe
        change (2024), and the target moves. Untangling them is B3 + finding #9.
      - Even with two cuts about half the tracks leave the laser outside the trim
        limits (median lands AT the limit, 0.99) — that gap is the cut-length model's target.
      - Pending: whether two cuts improve FINAL-TEST yield (needs the Test Station files).
- [x] **The company goal, in James's words (2026-09-20):** "the goal of the company is to not
      have to trim at all and if we do trim as little as possible to not overtrim and not
      tie up capacity at the laser." Hand trim is a fallback and does not guarantee a pass;
      **8232-1 and 8340-1 are hand-trimmed models** (ask for the full list). So the
      cut-length model's objective is **the least trim that lands in spec** — fewest
      passes, smallest cut — not FT yield on hand-trimmed models.
- [x] **How close is "no trim at all"? Graded every UNTRIMMED curve** (same validated yardstick;
      untrimmed sweep shares pass 1's position grid, 3,000/3,000):
      - 8232-1: linearity already inside limits before any cut on **2%** (laser 2, 4,032
        tracks) and **5%** (laser 1, 2,341). 8340-1: **1%** (2,320). Trimming on these
        models is driven by LINEARITY, not by resistance.
      - 8232-1's station settings: incoming 4,200–4,600 Ω, final 5,000–5,500 Ω — the
        windows do not overlap, so every unit must gain ≥ 400 Ω. But the linearity trim
        raises R by ~15–20% anyway (median +656 Ω on laser 1 vs +608 Ω needed to reach the
        floor), so the incoming target looks SET so the linearity trim lands R in spec.
        8340-1 is the opposite case: only 7% arrive below its 800 Ω floor.
      - **One file misled me:** "pass 1 under-cuts, pass 2 goes longer" is FALSE in general
        (under target after pass 1 on 54% of 3,861 tracks). 8232-1 ran a FIXED recipe on
        laser 2 for nine years — cut length 0.75 then 0.88 — and the extra cut in pass 2
        does not respond to where pass 1 landed (correlation +0.02). Nothing adapts to
        the part. That is the opening for a cut-length model.
      - New finding for the catalogue: **trim avoidance** — per model, the share of units
        arriving already in spec. Needs the full rebuild to rank every model.
- [x] **Two corrections from James, 2026-09-20.** (1) There is NO fixed list of hand-trim
      models: "if things fail we will make a determination of whether to try hand trim
      or not" — it is a per-failure decision; 8232-1 and 8340-1 are simply models where
      it happens often. The data can estimate how often per model (laser FAIL → final
      test PASS signature, finding #5). (2) `pred_deltas` / `used_deltas` are NOT "the
      machine's predicted vs actual correction": `pred_delta` is the ideal output step
      between neighbouring positions (+0.91 with the target ramp step, ~4,000 tracks),
      one value per pass; neither follows the resistance change (James's guess, tested:
      +0.01 / +0.07). The per-position data that matters is the cut applied plus the
      output before and after.
- [x] **B5 · Recommendation engine + the first three analyzers — SHIPPED** (2026-09-20, plan
      `docs/superpowers/plans/2026-09-20-process-findings-engine.md`, 11 tasks, every task reviewed).
      What you have: a **Findings** page in the sidebar (every model's findings, ranked by
      recoverable units a year), a **Findings tab** on the Model page (what was measured, then what
      to do about it, then the recipe history and the limit tables), a **Refresh process findings**
      button in Settings → Database, and a post-ingest phase that works them out by itself after
      every batch that saves trims. Three analyzers: ink target, recipe change, trim effort /
      trim avoidance — plus the limit-table analyzer from B6a below.
      On the rebuilt home slice (3 models): 8 findings in 17 s, no analyzer failures.
      It can say nothing, and when an analyzer CRASHES the screen names it instead of going quiet.
- [x] **B6a · Limit tables (catalogue finding #7) — SHIPPED** (2026-09-20, plan
      `docs/superpowers/plans/2026-09-20-limit-tables.md`). Found on your real database: **17
      (model, track, laser) groups are graded against two or more limit tables inside their latest
      12 months.** 8232-1 on laser 1 at 89 graded points until 2025 and 45 since (the 45-point
      table is the one final test uses); 8506A/B with every band loosened from ±0.01 V to ±0.0375 V
      in the first week of July 2025; 8340 with the later table wider at four end positions.
      A pass rate is a verdict against a test, so the analyzer reports these and never claims a
      gain — and `ink_target` now holds the limit table (and the station's final-resistance window)
      constant, because pooling across a change of test had it manufacturing an "aim lower"
      recommendation out of thin air.
- [x] **B6 · The findings catalogue — COMPLETE 2026-09-25** (plan
      `docs/superpowers/plans/2026-09-24-findings-catalogue-completion.md`; six analyzers, each reviewed,
      then a whole-branch review, ONE fix round and a re-review). On the home copy of the work database
      (327 models, refreshed): **176 findings** — yield 12, laser time 57, check 56, what changed 51 —
      and 0 models with analyzer errors. What the new ones found: **machine_compare** 2 (same model,
      same table, same months, two lasers, inside the model's own last two years); **loss_origin** 1
      (6607 laser 1: incoming linearity predicts the laser verdict); **station_setup** 33 (the laser
      and final test grade to different limits — D1's 8232-1 among them); **rework_load** 3 (6607,
      8340-1, 8232-1: laser FAILs that pass final test after hand trim, counted in unit-days, confirmed
      by a one-sided rank test against the same laser's untouched units nearest them — all three far
      below its p < 0.01 line);
      **ink_target** now says when the station's configured incoming window disagrees with the data;
      **setup_change** 39 on 16 models (B1c). Nothing claims a rate. The Findings tab shows the numbers
      behind each; facts cached by the older code read "Not worked out yet by this version" until the
      next refresh. Its review left small residuals for F5's round (below).
- [ ] ~~**B6 · The remaining eight findings**~~, one at a time, each with a test that it
      says nothing when there is nothing to say. The frame is built and proven; each is now a
      day's work. **#7 cut setting jumped the queue** (B6b below): it was the only one of the three
      not waiting on the rebuild — it needs trim data only — and it carries the largest measured
      effect in the data. Next two, in order: **#2 station setup mismatch** (the laser and final test
      grading to different limit tables — D1 below is its first case, and it needs the rebuilt
      final-test data) and **#5 rework load** (hand-trim volume per model).
- [x] **B4 questions 2, 3 and 4 — ANSWERED on the home slice** (2026-09-20, `slice_v2.db`).
      Yardstick = the exact best-offset test (an offset exists that puts every graded point in
      limits iff `max(lower−err) <= min(upper−err)`); it agrees with the app's own stored verdict
      on **1,484 of 1,484** laser-2 tracks, so it can be trusted on intermediate passes.
      - **Q2 · Which cut lengths pass first time? The per-pass cut setting is a STRONG lever —
        the biggest single effect found in this data so far.** Holding model, machine, limit table,
        incoming resistance and period all constant:

            cut setting   tracks   after cut 1   END OF LASER
        8232-1 · laser 2 (DLTS) · 2018-20 · one 45-point table
                   0.55       33          52%           97%
                   0.75      245          34%           78%
                   0.88      476           8%           38%
        8340-1 · laser 1 (LTS) · 2023-09 onward · one 53-point table
                   3000      414          19%           19%
                   3500    1,204          40%           41%   <- optimum
                   4000      408          23%           23%
                   4341       74           5%            5%
        8232-1 falls monotonically as the cut gets longer; 8340-1 has an **optimum at 3500**, and it
        wins in BOTH halves of incoming resistance (48% vs 23/27/7 below the median, 37% vs 19/13/5
        above). Median incoming resistance differs by under 60 Ω across 8340-1's four settings.
      - **The 0.88 setting was an 8-month EXPERIMENT, not the later recipe.** Dec 2018 → Aug 2019,
        inside a nine-year run of 0.75 (52 months at 0.75, 6 at 0.88, 1 month carrying both). Before
        it: 18% / 62%. During: 9% / 38%. After: 36% / 83%. *(Claude had this recorded as "0.75 then
        0.88" — wrong, and now corrected.)*
      - **Q3 · Was there a cut that avoids the second pass? The shop already ran the experiment and
        it went the WRONG way.** A longer cut did not remove the second pass — the median stayed at
        2 passes in every group — it just made both passes land out of limits. Shorter, not longer,
        is where first-pass success lives. This is the same direction as James's stated goal.
      - **Q4 · Do the lasers differ? They do not even store the same quantity.** `laser_cut_length`
        is 0.55–0.88 on laser 2 (DLTS) and 2500–4341 on laser 1 (LTS) — different units, never to be
        compared or pooled. And the lever does not act the same: 8232-1's three laser-1 settings
        (2950 / 4000 / 4100) sit at 43–51% end-of-laser with no separation, while 8340-1's four on
        the same machine span 5–41%.
      - **What this does NOT establish.** Settings are run in blocks: only 8% of 8340-1's 184
        production days and 2% of 8232-1's 86 used more than one setting, so this is a
        between-period comparison and a material-era effect cannot be ruled out from the data alone.
        The same-day pairs that exist are too thin to settle it (1–3 shared days per pair). **So this
        is a specific, cheap thing to TEST at the machine, not a number to act on blindly:** alternate
        3500 and 4000 on 8340-1 by lot for a week and the app will read the answer straight out.
- [x] **The per-POSITION cut column does not carry a model.** `cut_lengths` (laser 2's column 18)
      is nearly constant within a pass — 13.66 → 14.39 across a whole sweep, a ~5% range — and it
      explains nothing about what the sweep did: per-track correlation with the change in error at
      that position is **+0.02** (signed) and **+0.11** (absolute), and with the local step **+0.18**.
      The cumulative form correlates at |r|>0.5 on 50% of tracks — but so does cumulative *trim
      current*, in the same 50/50 split, which is the signature of "any monotone index tracks a
      wandering signal", not physics. Mean per-position cut is identical for tracks that passed on
      cut 1 and tracks that needed a second (14.132 vs 14.139). **Consequence for B7: the cut-length
      model's input is the per-PASS setting plus the incoming curve, not a per-position cut vector.**
      That is the second column in this family whose name promised more than it holds (after
      `pred_deltas` / `used_deltas`) — verify a column against data before believing its header.
- [x] **B6b · Cut setting (a new catalogue finding) — SHIPPED** (2026-09-20). The app now reads the
      B4 answer back out for EVERY model by itself, instead of it living in this file for two.
      It groups on (laser, track name, limit table) — never pooling machines whose cut numbers are
      not even the same quantity, never comparing two tests — finds what the laser is set to NOW,
      and reports a better setting only when it wins **in both halves of incoming resistance**, so
      the ink cannot be credited to the cut. It names the month a setting changed when the change
      was a clean switch, and always says how strong the evidence is: mixed on the same days, run
      side by side across months, or two separate periods.
      On the rebuilt home slice it finds **8232-1 on laser 1: the laser moved from 4100 to 4000 in
      July 2026 and has been 9 points worse since** (53% of 474 tracks vs 43% of 223, winning in
      both resistance halves) — and it stays SILENT on 8340-1, correctly, because the shop already
      moved to that model's best setting (3500) in January 2025. On the work database the engine ran
      over the five busiest models with no analyzer failure.
      Each silence rule was made to FAIL first: 8 mutations, 8 reds. Two tests passed for the wrong
      reason at first and were fixed — one fixture rendered a 35% pass rate as 40%, so the "too
      small to act on" test had a gain of zero and never reached the floor it was meant to exercise.
- [x] **B6c · Multi-pass burden (catalogue #6) — SHIPPED** (2026-09-20). Cuts the RECIPE did not
      ask for, and the laser time they cost — James's "not tie up capacity at the laser", as a
      number per model. The trap it exists to avoid is the one that caught the analysis by hand:
      "86% of 8232-1 needs a second pass" was a recipe change, not parts failing, so counting raw
      passes measures the process sheet. It works inside one laser, one track name and one cut
      setting, takes that group's OWN normal cut count, and reports only the work above it.
      On the home slice: 8232-1's two cuts are correctly silent (1.0% over recipe) while **8340-1
      takes more than its one cut on 28% of tracks — 40 unplanned laser passes per 100 tracks.**
      It claims no yield gain; freeing capacity is not a verdict change. 9 mutations, 9 reds —
      three tests passed for the wrong reason first (one asserted only the laser label, which
      survives pooling; one had no burden to suppress; one inserted the larger cut count first so
      the tie-break rule it meant to pin was never reached). A tie in "normal" now resolves to the
      LARGER count: deterministic, and a coin toss can never manufacture a burden.
- [x] **B1a · The `TrimVolts` sheets — CAPTURED (2026-09-24, `49f865e`, `b80c457`), back-fill yours.**
      Every NEW laser-1 `Trim N` pass stores its sheet as `increment_volts` (one curve per engaged
      position), `increment_volts_first_row` and `increment_volts_truncated`. Column *k* is the
      position at row (*start* + *k*) of `Trim N`, where *start* is `Points From Start` when the
      file names both `Points From Start` and `Points From End`, else `Initial Points Ignored` —
      **held against the machine's own `VOLTAGES` sheet it places 6,263 of 6,263 local passes
      exactly** (the first rule, the ignored counts alone, placed 6,227; the 36 misses were 8340-1
      files one position off). Passes already stored are filled by
      `scripts/backfill_increment_volts.py` at work (optional; `BRING_TO_WORK.md`, 2026-09-24, step 7), which
      checks each capture against `VOLTAGES` before writing and refuses one that disagrees.
      The history below is how it was found.
      **The original finding:**
      *(James, 2026-09-21: "i think it does in the trimvolts sheets?" — he was right and
      the spec, this tracker and CLAUDE.md all said laser 2 was the only machine with
      per-position data.)* **Verified:** 25 of 30 real LTS files carry `TrimVolts N`
      sheets; 0 of 30 DLTS files do; `TrimVolts` appears NOWHERE in `core/`, so the B1
      capture wave missed them entirely. **Layout** (measured on `lts_8232-1_193.xls`,
      49 positions × 25 rows): one COLUMN per trim position, one ROW per successive
      laser increment, each cell the output voltage after that increment. Live readings
      per position run 1-25 (mean 14.7) and climb steadily — so the sheet gives, per
      position, **how many increments were applied AND the material's response curve to
      them.** Real files span 49-120 columns and 14-103 rows.
      **Why this matters more than it sounds:** laser 2's per-position `cut_lengths` was
      captured and turned out to carry no signal (near-constant, corr +0.02). Laser 1's
      is the response curve itself, and **8232-1 has run on laser 1 since 2023** — so the
      model James most wants a cut-length model for has been producing the right data all
      along, into sheets nobody read. Needs: confirm the layout across models (column
      counts vary), decide the stored shape, then capture. Laser 3 unchecked.
      **Layout CONFIRMED and the design settled, 2026-09-23** (4,972 local laser-1 files,
      0 read errors, 32 models): `TrimVolts N` exists if and only if `Trim N` does (4,540
      files, no exception; the 432 without are 431 no-cut templates and 1 touch-up file).
      Column *k* is the position at row (*start* + *k*) of `Trim N` — *start* as above; the
      first version of this line said `Initial Points Ignored` alone, which r = 0.999998 could
      not tell apart from an off-by-one (reversed order refuted). Row 0 is read in every column — the only
      per-position pre-cut reading a laser-1 file has. Zeros are end padding only. **11
      sheets hit the old .xls 256-column limit and lose positions.** The last reading is NOT
      `Trim N`'s measured value (ratio 0.94–1.23): a live reading during the cut vs the
      verification sweep after it. `VOLTAGES`/`ERRORS` repeat what is already read;
      `TRIMDATA` is real but unexplained, so it is not captured. Design:
      `docs/superpowers/specs/2026-09-23-parse-fixes-design.md` §4; build: the parse-fixes
      plan, Tasks 4 (capture as `increment_volts` on each pass row) and 5 (a resumable
      back-fill for stored files, for James to run at work).
      **Laser 3 checked, 2026-09-23:** all 773 laser-3 (LTS3) passes carry cut length, trim
      current and used delta per position (99.8% live values in a 400-pass sample) — the same
      capture as laser 2, whose sheets laser 3 writes. Nothing more to read there.
- [x] **B1b · What the cut PATTERN says — investigated 2026-09-21** (James: "im more
      interested if the cut length or patterns can tell us anything… there is a lot of
      data available that might be able to help us"). Three answers, all on 8232-1's
      laser-2 history, which is the only place per-position data is captured today:
      - **The per-position CUT LENGTH is not adaptive.** It is near-uniform — positions
        given no cut at all are rare (median 0%), and the non-zero cuts spread only
        **4.1%** around their own median. Correlation of the cut at a position with the
        error the laser SAW going into that pass: **+0.027** signed, +0.072 magnitude
        (n=1,953 passes, each pass paired with the sweep that preceded it, not with the
        untrimmed curve — the first version of this test got that wrong).
      - **Because the adaptation is a control loop, not a varying command.** Each
        position has its own `trim_target`, and the laser cuts until it reaches it:
        **94% of positions land within 2 mV of target** (q1 83%, q3 98%).
      - **So the pattern worth having is WHERE IT FAILS TO REACH TARGET — and it is
        strongly directional.** Across 422,879 graded positions the miss rate climbs
        monotonically along the track: **13.7% at −20 → 15.6% at 0 → 17.6% at +20**, and
        38.4% at the far end (n=1,299). More than doubling end to end on the 5-unit
        buckets (8.4% → 19.6%). **Not yet attributable:** `laser_cut_direction` is
        recorded on laser 1 and is NULL on every laser-2 pass, and the miss can only be
        computed where target-vs-achieved exists — which today is laser 2 only. Testing
        whether cut direction explains it needs the `TrimVolts` capture (B1a). That is
        the single most interesting thread open.
- [x] **B1c · DONE 2026-09-25 — `setup_change`**: every captured setting on one (model, laser,
      track), segmented into stable setups (60 days / 100 tracks on each side, one limit table each),
      one finding per change naming every setting that differed, the pass rate stable setup against
      stable setup; per-unit readings (laser 2's `length_theoretical`, `starting_position`,
      `error_split_*` …) excluded by a curated list; the cut recipe left to `recipe_change`; a
      transition longer than 60 days kept as a fact. **The Response alias** (ruling below) is how it
      reads laser 1's `Response` and laser 2's `Response (Linear or Function)`: one setting.
- [ ] ~~**B1c · 46 setup parameters per file are CAPTURED and analysed by nothing.**~~
      `trim_setup.parameters` already holds laser power, duration (ns), pulse repetition
      rate, linearity velocity, inner/outer edge position, laser height, theoretical
      resistance, the error-split indexing setup and the resistance windows — since the
      B1 wave, for every file. **They vary enough to analyse:** 8232-1 on laser 2 shows
      12 distinct laser powers (52×2,899, 216×699, 72×316, 55×230), 12 pulse rates, 5
      durations; **8232-1 on laser 1 shows 8 laser powers** (50×750, 32×734, 36×595,
      70×271) and 8340-1 on laser 1 likewise. The `cut_setting` analyzer found a 9-point
      yield effect from ONE setting; its machinery (hold the limit table constant,
      require the winner in both halves of incoming resistance, grade the evidence,
      name the changeover month) generalises to each of these without redesign.
      **James, 2026-09-21: operators do not touch these; ENGINEERING can** — so they are
      a real lever, at an engineering lead time rather than same-day.
      Needs the fresh-database rebuild: the work database predates `trim_setup`. *(Rebuilt
      2026-09-22 — the data is there now.)* **Ruling (2026-09-23, parse-fixes spec §6):** laser 1's
      `Response` and laser 2's `Response (Linear or Function)` — probably one setting — stay split in
      storage; the setting sweep reads both under one name (a write-time alias would reach the 107,600
      stored rows only through a reprocess).
- [ ] **B7 · Cut-length model — PROMOTED** (James, 2026-09-20: "i want to do the
      cut length model i feel that is important"). No longer waits for the full
      rebuild: the home slice supplies real data now. Still gets its own design
      and approval, and still starts with the B4 questions — they are the cheap
      first step of this work, not a detour. Data for it:
      **Reshaped by the B4 answers above:** the input is the per-PASS cut setting and
      the incoming curve — the per-position cut column is nearly constant and carries no
      signal. The first question is no longer "what does a cut do at position i" but
      "what cut setting does THIS incoming curve want", and the data already shows the
      answer is model-specific (monotone on 8232-1, an optimum at 3500 on 8340-1).
      **laser 2 (DLTS) is the only machine recording the cut at every position.**
      8232-1's laser 2 history is 2013 → 2022-07 (4,178 files; it has run on
      laser 1 (LTS) since 2023-03). Models on laser 2 THIS year with heavy
      second-pass burden — where a recommendation could be acted on at the
      machine today: **7844 (51% need 2+ passes), 7845 (48%), 8762 (30%),
      6828 (27%)**; all of laser 2 is 28% over 11,199 tracks.

Traps the analyzers must respect (all written into the spec's known limits):
on laser 1 (LTS) the last captured pass duplicates the one before, so **pass
counts run one high** · `points_ignored_start/end` are always blank on laser 2 (DLTS)
and must never be read as 0 · `initial_trim_value` has its own column on passes saved
from 2026-09-24 on (G6) but lives inside `recipe` on every older one — read it through
`core/trim_passes.initial_trim_values(row, recipe)`, never the bare column · on a two-track
laser-2 file, track 2's resistance limits are `trim_setup.track2_parameters` (G7), and only on
files processed from 2026-09-24 on.

## C. Review and refactor

Agreed shape: **not** one big rewrite — the outputs go to customers. A review
that produces a ranked list by what each problem costs, then the worst items
one at a time, each proven against the 645-file baseline. *Starts after B2.*

- [x] **C1 · The review itself — DONE** (2026-09-20) → **`docs/CODE_REVIEW_2026-09-20.md`**,
      45 findings ranked by what each costs you, with what was fixed the same night and what needs
      a decision from you. Three reviewers read the whole codebase in parallel and every claim
      about data was checked against a read-only connection to the work database.
      Its one-line answer: **the app does not need a rewrite.** It needs three diseases treated —
      the same rule written in several places that have drifted apart, failures that are allowed
      to look like results, and safety nets that could not fail.
      Nine of the findings were fixed the same night (see "Done recently"); the rest are in §6 and
      §9 of that document, including the four that need your decision.
- [x] **C2 · Refactors — DONE 2026-09-25** (the review's §7 plan, steps 1–6): the dead definitions
      deleted (step 1); then the start-up migrations, model specs, final-test matching, maintenance
      utilities and smoothness readers moved out of `database/manager.py` into their own modules
      (`migrations.py`, `specs.py`, `ft_matching.py`, `maintenance.py`, `smoothness.py`) — every one
      of the 47 moved methods byte-identical by syntax tree, each step gated. `manager.py` 10,064 →
      6,899 lines. The moves' review caught one import left behind (`backfill_max_deviation` would
      have failed silently — fixed, and a test now checks every moved method's names resolve). §7
      says stop there: what remains is where the numbers are made.
      Was: **C2… · Refactors**, from the top of that list. *Not started — the sequencing above
      (after B2) is deliberate: the rebuild runs through this exact code.*
      **Two things measured 2026-09-20, before anyone starts step 1 ("delete the dead lines"):**
      - The honest count is **14 definitions / 669 lines** never named anywhere outside their own
        body, not 853. (A first pass said 96 defs / 5,837 lines — it used a regex that excluded
        matches preceded by a dot, which is exactly how every method is called. If a dead-code
        number ever looks too good, that is the bug to check for.) The 14: the whole unused
        alerts feature (`create_alert`, `get_unresolved_alerts`, `resolve_alert`,
        `acknowledge_alert`), `get_unmatched_ft_diagnostics`, `get_comparison_pairs`,
        `get_final_test`, `get_unprocessed_files`, `get_escape_scatter_data`, `get_trend_data`,
        `get_comparative_model_trends`, `get_cpk_trend_for_model`, `get_analysis`.
      - **`_set_sqlite_pragma` is in that list and MUST NOT be deleted.** It is a SQLAlchemy
        `@event.listens_for(self._engine, "connect")` listener (manager.py:259) — nothing names
        it because SQLAlchemy calls it. Deleting it turns **foreign-key enforcement off on every
        connection**, silently. Any "unreferenced" scan must skip decorated definitions.

- [ ] **C2 candidates parked by the parse-fixes reviews (2026-09-23/24)** — real, small, none urgent
      (**added 2026-09-26:** station_setup compares only 5 units a side — its status flipped on 20 models
      when the sample moved from database order to test dates; a larger sample of the current limit table
      would steady it. A final test whose content is already stored keeps the first-saved file's NAME
      (11,500 duplicates, 316 named differently, e.g. "X - Copy.xls") — the numbers never depend on it.)
      (**added 2026-09-25:** `DatabaseManager.backfill_max_deviation` has no caller anywhere — delete it
      or give it a button?; a malformed final-test file's failure marker carries no reason; a stale
      section header and an unused `timezone` import in `manager.py`):
      - ~~`_update_existing_analysis` never calls `_record_processed_file`~~ — **FIXED 2026-09-25
        (`a6f2085`)**: a reprocess records what THIS run found.
      - ~~Three chart exports default a track's `linearity_pass` to True when it has no error data~~
        — **FIXED 2026-09-25 (`7b283c9`)**: such a track is "not graded" in all three (one shared helper).
      - Several `app_qa_sweep.py` check blocks have no try/except, so one exception ends the sweep
        instead of reporting one FAIL; the ERROR-reason check matches the marker row by exact path.
      - The TrimVolts back-fill re-selects passes whose file has no usable sheet on every run
        (`IS NULL` cannot tell "never tried" from "nothing there") — harmless, a little slow. *Left
        (2026-09-25): it runs once.*
      - `save_batch` does not write `trim_passes` (only `save_analysis` does) — fold into A4.
      - ~~**`get_database()` outside the app opens the production database read-write**~~ —
        **FIXED 2026-09-25 (`ffd2516`, `0250d95`)** after surveying every script: only the app's
        entry point allows the default; everything else names a database or is refused
        (`DefaultDatabaseRefused`, logged once per process). The parser-audit snapshot reads the
        default's `model_specs` read-only, so its numbers are what they were before the guard.
        Also closes code-review #27 (five scripts wrote to `data/analysis.db` by default).

## D. Checks at the shop — James

- [ ] **D1 · 8232-1: the laser and final test grade to different limit
      tables.** The only customer-facing mismatch of 36 found; James believes
      one station is set wrong. Same-day fix at the laser if so.
- [x] **D2 · Model 8706: 41 files skipped, only 2 parsed** — ANSWERED 2026-09-23 from the
      files themselves: **the parser is right.** All 47 skipped 8706 files are serial `0`,
      February 2016, many minutes apart on the same day — laser SETUP runs for a new model.
      They carry the parameter, notes and report sheets but no sweep sheet at all. The
      production variant 8706-3 has its `SEC1 TRK1` sheets and parses.
- [x] **D3 · The QA sweep's one remaining red line — DONE 2026-12-17 on the Mac's database (the
      current work database), with James's go.** Backup first (`data/analysis.before-d3-repair.db`,
      byte-for-byte the database before; delete it once satisfied). `repair_trim_ft_links.py` ran in
      4 minutes: 748 links re-pointed — the 4 below, 741 to a later trim of the same unit on a later
      day (mostly 2011-2016 final tests, 21 from 2026), 3 to another serial or name the matcher now
      prefers — and 1,168 final tests that had no link got one (each to a trim within 30 days
      before the test, mostly 2012-2013); none removed. Yields and dollars do not read links; a
      model's unit list, the overlay and the re-work and escape figures do. It was run on a copy
      first: the full sweep there read 412 checks, 0 FAIL, and the real database's links came out
      identical to the copy's, with every table's row count unchanged and the integrity check ok.
      James ran it on the work laptop's database the same evening: exactly 748 / 1,168 / 153,234
      (12 minutes there), so both databases are in the same state. Its closing "verify with" line
      named the database itself, which the sweep refuses; it now names a copy made with
      `snapshot_db.py` (`tests/test_repair_trim_ft_links.py`). What it was:
      On the rebuild
      (full sweep on a copy, 2026-09-24: 291 checks, 1 FAIL, 8 WARN) it is *trim/FT link points at
      the day's FINAL trim attempt*: **4 final-test links** point at an earlier trim attempt of
      the same unit on the same day. The remedy exists — `.\.venv\Scripts\python
      scripts\repair_trim_ft_links.py data\analysis.db` (it re-reads each trim file's clock time
      from its name, then re-points EVERY final-test link — a full rematch, so a long run; it asks
      before writing; snapshot with `scripts\snapshot_db.py` first) — and until it runs,
      escapes/overkills on those units are close but not exact. Four links: not urgent.
- [ ] **D4 · Laser 1's old template: which starting point does `TrimVolts` follow?** The older
      template of 6607 and 8232-1 labels the slot `Start Point` / `End point` ("points from start
      for reading/measuring" — not trimming). It equals `Initial Points Ignored` on every local
      file, so no workbook here can say which the machine follows when they differ — and they do on
      1,223 old (2011–2016) files on the work database, holding 14 stored `Trim N` passes. The
      capture uses the ignored counts there. **Nothing to do unless the back-fill (B1a) lists one
      of those files under "placement disagrees"** — it checks every curve against the file's own
      `VOLTAGES` sheet and refuses one that does not match, so a wrong rule cannot land silently.
- [ ] **D5 · What is "Micro-Lin max. error slope" for?** A setting/check on about 1% of laser-2
      (DLTS) files, found in the 2026-09-24 survey of what those files carry. Not read today. If it
      is a real acceptance check at the machine, it is worth capturing; if it is a leftover, not.
- [ ] **D7 · What screen resolution and Windows display scaling does the work laptop use?** The app
      lets its window shrink to 960×640, and below 1280×720 some text is cut (the audit counts 261
      clipped widgets at 960×640, on every page). Raising the minimum to 1280×720 would stop that —
      but at 150% scaling (a common laptop default) 1280×720 is the whole screen, so it waits on
      your answer. At your saved size and at 1280×720 nothing is cut.
- [ ] **D6 · 8506A / 8506B on laser 2: were the limits loosened by ECN?** Every band went from
      ±0.01 V to ±0.0375 V in the first week of July 2025 (pass rate 83 → 100 %, 70 → 100 %). The
      limit-table analyzer reports it as a change of TEST, never as a yield gain.
- [ ] **D8 · 8397-2: which element does a "Section 3_0 Test" final-test file test?** Its serials are
      digits only, so the rework-load analyzer (next pull) pairs each one with the unit's one
      trimmed track. If Section 3 is a different element, that pairing is wrong. It changes nothing
      today (only 5 comparable untouched units a year, too few to judge), but it will once there are more.

## E. Settings: one backlog upload instead of two inputs

James, 2026-09-20: Settings has separate "Active models" and "Pricing" inputs; "we should
simplify this and allow me to upload a current backlog to get active models and pricing
all in one." A backlog export is in `Work Files/` (gitignored — it holds customer names,
PO numbers and prices, and must never be committed).

- [x] **E1 · SHIPPED 2026-09-20 (`90f66f0`)** — one upload in Settings sets the active models
      (replaced on each upload) and the prices (merged — decision 7 above). The design, as built:
      What a first look at the file showed: one sheet, one row
      per open order line, with `Item ID`, `Balance`, `Unit Price`, `Need Date`. 178 distinct
      items have an open balance; **98 are models the app knows, and they hold 95% of the
      open units**. The other 80 are mostly variants (`… FAI`, `… LAT`, `… TEST UNITS`) or
      products the app never sees. 31 of the 98 carry more than one unit price, so a price
      rule is needed. The hand-pinned active list is EMPTY today — nobody maintains it,
      which is the case for replacing it. The existing price importer already recognises
      this file's `Item ID` / `Unit Price` columns. Store only model, open quantity, price
      and need date — never customer or PO. Possible bonus: rank Findings by real open
      demand instead of last year's track count. **DESIGN SETTLED by James, 2026-09-20:**
      1. **Price = the LATEST order's unit price** for that model ("that's the current
         price") — latest by `Order Date`, not the most common and not an average.
      2. **`FAI`, `LAT`, `TEST UNITS` and the like are add-ons and are NOT included** —
         neither as models nor folded into a base model. Only an `Item ID` that exactly
         matches a model the app knows counts.
      3. **Each upload REPLACES the active list.** Manual pinning stays for exceptions.
      Queued behind the engine build.

## F. The facelift — James, 2026-09-23

"i think the app needs a facelift or polish, i dont like the design, lastly the finings sheet
i dont like the layout its just a bunch of rows and its hard to see whats important."

- [x] **F1 · Design, step 1 — APPROVED section by section.**
      `docs/superpowers/specs/2026-09-23-design-system-and-findings-page-design.md`, with the
      approved picture beside it (`…-findings-page-mockup.html`). James chose: Findings
      **grouped by issue** (four groups); what is wrong today is **dated or generic** and
      **hard to read**; direction **refined dark** (today's navy, brighter text, bigger
      numbers, teal as the one accent); scope **restyle AND relayout every page**, delivered
      in steps. Measured while designing: three of today's colour pairs fail the basic
      readability minimum, including the out-of-control drift tier; the app has no colour for
      PASS or FAIL at all; only 9 of 96 findings claim a gain and all 96 are drawn the same.
- [x] **F2 · Build step 1 — SHIPPED** (`28a4862..4338b01`, 24 commits). New refined-dark
      palette and a readability test; shared building blocks, sentence-case headers and a
      page caption; chart text on the theme's scale with laser colours kept clear of
      pass/fail meaning; the two `cut_setting` fixes (a short trial cannot be "best", "now
      running" means now — retires 8397-2's "+48 points"); the Findings page's rules as
      tested data; the Findings page rebuilt as four groups with one open row and a
      merged-track table; the Model page's Findings tab on that same view;
      `scripts/render_pages.py` with a mechanical `--audit` for clipped text, plus the 14
      overflow fixes it found. **Final-review fix round (2026-09-24, `4443bbf..8631b34`):**
      the selected tab/segment readable (new `SEGMENT_SELECTED`, 4.8:1; a widget-level
      contrast test that reads what the controls really draw) and dark checkmarks; every
      Findings row opens its own evidence (a key per track/table); a pass-rate move across a
      limit-table change is uncoloured and tagged "different test"; cut_setting says when only
      a TABLE went quiet and never merges two tables; the audit sees squeezed-out and
      past-the-edge text, the real settings and the tab names, and writes before teardown;
      plus the minors (local caption date, Home wraps and notices, four shouting strings).
      Its one open line: at 1280×720 the Triage model list gets no room (left for Triage's step).
      **Task 4, bundled IBM Plex fonts — DONE** (James said yes in chat, 2026-09-24). Six
      files (~0.9 MB, four TTFs plus IBM's `license.txt` and Google's `OFL.txt`, both SIL OFL
      1.1) live in `gui/v6/fonts/`. `font_loader.py` loads them privately for Tk on Windows
      (CustomTkinter's `windows_load_font(..., enumerable=True)` — its own default hides the
      family from `tkinter.font.families()`) and into matplotlib everywhere; a missing or
      failed file logs a warning and stays on the fallback, never raises. `theme.py`'s
      `FONT_FAMILY_MEDIUM` now carries two spellings, because the bundled Medium file's real
      legacy family (read with fontTools) is the abbreviated `"IBM Plex Sans Medm"`, not
      `"IBM Plex Sans Medium"`. `tests/test_font_loader.py` (9 tests) pins file/licence
      presence, the family match against the actual files, the graceful-fallback path, and the
      Windows call itself (faked — this Mac can't take that branch for real). See
      `BRING_TO_WORK.md` for what James will see and how to confirm it at the work machine.
- [x] **F3 · The other six pages — DONE 2026-09-24** (plan `docs/superpowers/plans/2026-09-24-facelift-step2-pages.md`,
      every task reviewed; then a whole-branch review, ONE fix round (9 commits, `f194a2b..e415fcd`) and a
      re-review, 2026-09-25; `render_pages.py --audit --scaling 1.0/1.25/1.5`: 0 clipped at the saved
      size and 1280×720 at each — wrapped text used to be scaled twice, so above 100% Windows scaling
      every wrapped line was cut; every failed load is named, never "0" or "nothing"; one teal button
      on the model page whichever tab is open).
      Each page now leads with its most important thing, in words: **Investigate** — the verdict
      in the caption, "Worth changing on this model" first, then "How it's running"; **Home** —
      N worth changing · M drifting now; **Settings** — Ingest folders first, sentence case, no
      teal; **Dashboard** — every failed query named, never drawn as zero; **Triage** — "Needs a
      look" / "All models", fits at 1280×720; **Process** — one button, "See what changed".
      **The Units chart was redrawn after James said it "looks horrible"** (2026-09-24): faint units,
      one 30-day median line (90-day past 18 months), red = beyond ±3σ, ▲ = months off the chart —
      prototyped on real data first, then built; it shows the window you pick (90 days by default;
      "All" really is all since the fix round). Was: *Relayout each remaining page*, one design round each: Model, Home,
      Dashboard, Triage, Process, Settings. **Designed and planned 2026-09-24** (rulings, yours to
      overturn once you have seen the pages): `docs/superpowers/specs/2026-09-24-facelift-step2-pages-design.md`,
      plan `docs/superpowers/plans/2026-09-24-facelift-step2-pages.md`. Next to build.

- [x] **F5 · DONE 2026-09-25** — 196 of 326 models read Inactive on the home copy (190 by date, 6 "no trims
      on record": every file they have is a no-cut check sweep); nothing hidden, counts unchanged, the
      top-three previews put active models first. With it: F4's review gaps and the findings
      catalogue's re-review residuals below, and a callback that keeps failing is logged once, then
      counted. **A question for you:** a model pinned in Settings → Active Models (the backlog) can
      also read Inactive (not trimmed in two years) — say if either word should change.
      Was: **F5 · "Inactive" models — James, 2026-09-25:** *"models that havnt been trimmed in 2 years should
      show inacative or something but i dont want to hide them as the data is useful if we decide to
      start building the model again."* A model whose newest trim file is more than two years older than
      the newest file in the database is labelled **Inactive · last trimmed Mon YYYY** wherever it appears
      (findings rows, the model page caption, the Triage list); nothing is hidden and every finding and
      number is kept; the short ranked previews (Home's top three) list active models first. 40 of the
      240 findings on the rebuild are on such models today. Claude, next. **With it** (the findings
      catalogue's re-review residuals): one "newest trim file" helper with the engine's future-date
      guard (machine_compare's per-model window has none); the 60-day cap compares whole timedeltas
      (60 d 20 h counts as within today — one finding); the failed-predictor line shows even without a
      loss section; history moves under a point read "±0", not "-0".
- [x] **F4 · Step 2 follow-ups — DONE 2026-09-25** (`dbf57d0..7ab3a67`, 9 commits, reviewed:
      approved; gate 123/123 files, 2,436 tests; audit 0 clipped at 100/125/150%, twice at 150%;
      sweep 299 checks, 1 FAIL = D3). Its review left robustness gaps for **F5's round**: the redraw
      guard has no counting test; the private CustomTkinter override is not named by the version
      pin's message; one crash in the sweep's section 5 shows as three FAILs; Home's FOCUS apply now
      stops the two ingest notices if it raises; the Findings page and the Dashboard's `reload_now`
      lack the stale-load counter; `safe_after` swallows callback errors without logging them.
      Found by the fix round's re-review (2026-09-25); all pre-existing, none blocking:
      - **A scrolling tab comes up blank after you click away and back** (Findings, Drift metrics,
        Smoothness) — seen on the Mac at every scaling; probably not on Windows, unverified.
        Resizing the window brings it back. Fix: nudge the tab's scroll frames when it is shown.
      - A CustomTkinter race: a click on a tab within 100 ms of the app switching tabs itself leaves
        the tab area empty (reachable only right after a findings link).
      - The Findings tab on a failed facts load says "not computed yet" under the banner that names
        the crash — the three-state rule, on the tab itself.
      - Home and Triage can let an older, slower load overwrite a newer one (the Model page guards
        against this; they do not).
      - The Units view's 12-month framing never trims anything now (the page window defaults to 90
        days) — dead code that one test and one chart-QA section still rest on.

## G. Parse fixes — found 2026-09-23, BUILT 2026-09-23/24

Design (rulings, James's to overturn): `docs/superpowers/specs/2026-09-23-parse-fixes-design.md`.
Plan: `docs/superpowers/plans/2026-09-23-parse-fixes.md`. Every item below was made to fail
first and reviewed; the whole test suite is the gate.

- [x] **G1 · A track that failed processing was counted as a linearity FAIL — FIXED** (`b4f640f`,
      `97a8dd4`, `e04f93e`): it carries no verdict now, and one stored the old way reads back with
      none, whatever is stored — no reprocess needed. A track with
      fewer than 10 points is stored ERROR *and* `linearity_pass = 0`, and four Findings
      analyzers count every non-empty verdict. **8856 on laser 2 (DLTS) reads 27.7% when its
      graded tracks pass 49.0%; 8856-1 57.0% vs 72.1%.** Plan Task 1.
- [x] **G2 · V5's Settings → Apply ML would rewrite verdicts.** Its bulk update grades
      status as "both pass → PASS, both fail → FAIL, else WARNING": one click would turn up
      to 1,701 linearity FAILs into WARNING, take all 235 ERRORs out of ERROR and make 6,973
      untrimmed sweeps WARNING. **Not run on the rebuild** (checked). Only V5 has the button.
      Plan Task 2. **FIXED** (`3bc371c`): Apply moves sigma, never the linearity verdict, and
      leaves ERROR and UNTRIMMED alone.
- [x] **G3 · No ERROR says why — FIXED** (`96e2dba`, `c3b9f33`). None of the 237 on the rebuild carries a reason the app can
      show; the words exist on the tracks (140 bad limit columns, 94 too few points) or on a
      separate marker row (3). Plan Task 3 stores one reason and shows it on the Model page — the
      unit list's empty linearity cell reads "not graded: <reason>"; 234 of the 237 explained
      today, the other 3 when next reprocessed.
- [x] **G4 · Laser 1's `TrimVolts` capture** (B1a) and its back-fill. Plan Tasks 4–5 — BUILT;
      the back-fill is yours to run at work (optional).
- [x] **G5 · The database path does not travel — and two small ones. FIXED** (`d391f6a`,
      on `main` since the morning of 2026-09-24): the path is saved relative to the app folder, and one written by the other
      operating system falls back to the default with a warning. `config.yaml` stores
      the path absolute (`C:\dev\…\data\analysis.db`). **On the Mac that string is a relative
      FILE NAME, so the app opens a junk database in the repo folder instead of the rebuilt
      one** (checked 2026-09-23: it would open `C:\dev\…\analysis.db` relative to the current
      folder). Workaround until the fix: set `database: path:` in `data/config.yaml` to
      `data/analysis.db`. The junk file in the Mac repo root holds 1 processed file and 6
      final-test rows written by a local test run, nothing of yours — delete it when
      convenient. Also: `Unknown` (381 test files) is returned as a known model; floats are
      written into two integer columns (measured impact zero). Plan Task 6.
- [x] **G6 · The initial trim value per position gets its own column** (`744df1a`, found by the
      2026-09-24 survey of what laser 2 / laser 3 files carry): laser 2's pass sheets record, per
      position, the trim target, the INITIAL trim value and the final one; the initial was being
      stored inside the pass's `recipe` blob. New passes store it in `initial_trim_value`; the
      ~83,000 existing laser-2/3 passes keep it in `recipe` (no start-up rewrite) and one helper
      reads both the same way (83,264 of 83,488 carry a value; none was lost in the move).
- [x] **G7 · Track 2's own setup on two-track laser-2 files** (`9bb8e40`, same survey): the
      `Track Parameters` sheet carries TRACK 2's whole setup in column C, and it was dropped, so
      Findings judged a track-2 track against TRACK 1's resistance limits. Stored now as
      `trim_setup.track2_parameters` (112 local files, 57 models), and Findings uses it.
      **Not back-filled: the 1,868 two-track analyses already in the database are judged against
      track 1's limits until they are next processed.** Laser 3 (LTS3): 0 of its 547 analyses
      are two-track.
- [x] **G9 · What the final whole-branch review found, fixed** (`9d10803`..`a46b5dc`): a start-up
      backfill that cannot write no longer stops the app opening; **ingest now checks each laser-1
      TrimVolts capture against the workbook's own `VOLTAGES` sheet and refuses one it contradicts**
      (the back-fill's rule, one function for both — a refused pass keeps its sweep, stores no curves,
      and the log names it); the Units tab's "not graded" and sigma dash follow the TRACK, not the
      file; track 2's limits replace the file's as pairs; two sweep checks that would have gone red
      at work on correct data (or passed over nothing) are fixed; V5's Apply stamps its threshold
      only on the tracks it grades. Parse gate: nothing moved.
- [x] **G8 · The customer-value guard cried wolf** (`595d49c`): a real 5-digit PO number
      happened to be the last digits of a long measured decimal in a test baseline. A short PO
      now matches only as a whole number; the whole history stays clean.

### Read-voltage check of every stored track — James, 2026-12-18 (three fixes built; the stored rows move when you run the re-read at work)

"analyze the read voltage to determine if there are problems with the way we are parsing any
models". Read voltage = theory + the sheet's error. All 105,126 stored curves checked (straight
theory, read voltage climbing from ~0 to the test volts, positions in order, error against its
band), and 795 original files (254 models) on the Mac compared cell by cell with what was stored:
119,356 points, every one matched its row, 0 theory and 0 limit differences, every track on its
last sweep sheet. The columns are read right. Lists: `qa_output/read_voltage_check.xlsx` (not in
git).

Then, the same evening: "i think yes to both … im convinces there are errors in the grading, also
im concerned if the file is saved without the offset being set properly that the app is grading
them as a fail but if the offset is adjusted its really a pass". **The answer on the offset:** the
app never uses the offset saved in a file. It finds its own best offset for every laser trim and
every final test (and the angle, only where the model has an angle tolerance). Checked exactly, on
every stored track: of 74,857 laser tracks and 120,086 final-test tracks stored PASS, every one is
reproduced by an allowed offset; of 30,269 + 33,983 stored FAIL, all but 98 + 78 cannot be passed
by ANY allowed offset or angle (G12). The grading errors found are below.

- [x] **G9 · A point past the unit's angle is not a sweep point, and nothing else is dropped
      (laser 2 and 3) — James's ruling, 2026-12-18: "i would only drop points that are past the
      angle or 10v".** On these sheets the theory column is the angle in volts (0 V at its start,
      the sheet's `test volts`, cell B13, at its end), so a last row whose theory is above the test
      voltage lies past the end of the unit's angle. The machine writes such rows on many files —
      the sweep is laid out in whole steps and the unit's length was set a little shorter (8863: 44
      points over 43°, length 42.831°, the last theory 10.04 V), or it writes rows after its own
      `#ofLinPoints` (8492: 4.57 V read at a theory of 10.06 V). They carry limits, so they were
      graded. `trim_passes.rows_in_angle` drops them: final sweep, the sweep before the cut, every
      laser pass. In the work database **4,863 tracks in 4,513 files and 90 models** hold 1-7 such
      points, always the last rows (8492 557, 8863 448, 8074 352, 8877 302, 7539-2 267, 7281 253);
      3,581 of them carried limits; of 2,237 stored FAIL, **1,283 pass without them** (8492 455,
      8863 177, 8074 173, 8555 60, 8506A 58, 8506B 41, 8508-A 40; 112 in the last 12 months), and
      8492's files stop reading as `suspect`.
      - *The tolerance.* A last point up to 0.0001 V over 10 V (ten parts per million of the test
        voltage — it reads 10.0000 on the sheet) is the END of the angle and stays: 2,189 stored
        tracks (692 over by less than a billionth, 1,497 by more, nearly all under 0.00004 V —
        the unit's length within a digit or two of the sweep's). 73 tracks lie between 0.0001 V and 0.001 V over
        and are dropped. Say so if you want the line elsewhere.
      - *What it never does.* More than 8 rows over the test voltage is a sheet whose `test volts`
        is not its own (none stored) and is left alone; a sheet with no `test volts` is left alone
        (every laser 1 sheet: the app takes its largest theory as the test voltage, so nothing can
        be past it); the start of the angle needed nothing (one stored track starts 0.00002 V
        below 0).
      - *The first version was wrong (`767edd1`, pushed in `1eb4331`).* It cut each sheet at its
        own `#ofLinPoints`. That dropped rows INSIDE the angle on 2,193 stored tracks (7281: the
        58th row of a sheet that says 57, at 9.99 V, a good reading with limits) and kept counted
        points past the angle (the old G9b, 746 tracks failing only there). Nothing in any
        database was read with it. The frozen parser baseline: 23 entries move, each checked
        against its sheet — 7063-A and 7065-1 back to what they read before the count rule (their
        extra row is inside the angle), 8585 141 → 136 points and 8652 335 → 331 (four or five
        rows over 10 V), 8656's trimmed sweep 31 → 30 (an ungraded last row at 10.07 V), and 18
        models lose their last 1-4 counted points, all over 10 V (2475-9, 7477, 7539-1, 8071-8,
        8071-9, 8074-1, 8394-6, 8508-A, 8530, 8736-inner, 8767, 8775, 8828, 8852, 8856-1, 8861,
        8863, 8871).
- [x] **G9b · The sheet's LAST COUNTED point past the unit's set length — RULED 2026-12-18: it is
      past the angle, so it is dropped.** Built as G9 (same rule; 8863 177, 8074 173, 8506A 58,
      8506B 41, 8508-A 40 pass without it).
- [ ] **G9c · A row past the sheet's own count but INSIDE the angle stays graded — one thing to
      look at.** 2,193 tracks in 17 models hold such a row (8762 1,641 and 8232-1 46 with no
      limits on it; 7281 308, a good reading every time; 8614, 8035-2, 8707, an error of exactly
      0 — the end stop). **On 7065-1 (41 tracks) and 7063-A (31) the row reads 0.0004 V at a
      theory of 9.57 V** — the sheet says 168 points and this is the 169th, at +159.65° of a unit
      that ends at +176.35°. It carries ±0.015 V limits, so all 72 are stored FAIL; 18 fail for
      that row alone (plus one 8585, whose rows after the count are a straight line the machine
      filled in, and one 8614). Your rule keeps it, so it is NOT changed. Question: is that row a
      reading? If not, the narrow rule would be "a row after the sheet's own count is dropped
      when the machine did not measure it" — I have not built it.
- [x] **G10 · A laser 1 no-cut file with no read voltage is an untrimmed unit (`0bc1547`).** No
      `Trim N` sheet, the `Lin Error` read-voltage column blank, the sheet's error = 0 - theory (to
      -10 V): stored as a failed trim. 2,956 files in 61 models (8340-1 613, 8340 375, 8415-1 307,
      8340-3 204), all already `suspect`, so no yield counted them. They take the UNTRIMMED path
      now and keep their `test` sweep. (The first list had 2,959: three of them -- two files with
      no model number and one 8570 -- have a cut and are a different thing; suspect, not changed.)
- [x] **G12 · The best offset and angle the rules allow is always found (`eae8d64`).** On models
      with an angle tolerance the search (a grid, then a simplex over a step function) could stop
      on a failing pair when a passing one existed: 98 laser tracks (8877 26, 8871 22, 8340 11,
      6126 8; 3 in the last 12 months) and 78 final-test tracks (7965 19, 7539-2 14, 8340 9,
      8877 9; 23 in the last 12 months) were stored FAIL. An exact test now answers when the search
      leaves a point out; tracks that already passed keep their stored offset.
- [x] **G13 · Settings ▸ Read again what the fixes change (this commit).** Nothing stored moves
      until its file is read again, and a full re-process is a night. `core/reread` picks the
      affected files out of the STORED numbers -- 7,548 laser files (2,956 no read voltage, 4,513
      points past the angle, 98 a better fit; 19 for two reasons) and 79 final tests on the 11 Dec
      database, found in about 40 seconds -- asks, then hands the laser files to the ingest the
      Process page runs and the final tests to the re-grade. Points past the angle are found with
      the parser's own rule on the stored theory and the stored test voltage (since the ruling;
      the first version went by the trim setup's point count). Stop is safe and a second run
      finds only what is left. Its line says
      what moved (failed → pass, now untrimmed, same verdict; found but could not be read; could
      not be reached). Sweep:
      `--only reread` (fixtures, each check made to fail first) and `reread-db` (the copy).
      **Your move at work: Settings ▸ Database ▸ Read again what the fixes change… (BRING_TO_WORK).**
      Run end to end on a copy of the 11 Dec database with the 551 selected files that have a copy
      on the Mac (after the ruling): all 291 no-read files are now untrimmed units, 15 files that
      failed now pass, 245 read the same verdict one to four points shorter (the point dropped was
      not what failed them, or they passed anyway), no row stored twice (110,674 before and
      after), and none of the 551 is selected again.
- [ ] **G14 · Limit rows nothing can meet — RULED 2026-12-18: not dropped (they are inside the
      angle); James is getting copies of those models.** A row whose upper and lower limit are
      the same number can only be met by an error of exactly that. Laser trim: 1,201 tracks in 6
      models, 1,057 would pass without those rows -- **7965 on laser 2: all 1,054 tracks since
      2013 are stored FAIL, each with one row at -117.9° whose limits are both 0; 960 pass without
      it** (the station's own pass/fail column flags it too). Also 6925 and 6952 (first 6 rows
      0/0), 6871, 7102, 8513-2. Final test: 7478 851 tracks (row 65, the centre, 0/0; 494 stored
      FAIL), 7539-2 38 (row 90, 0.01/0.01, Jan 2025), 7478-T 28, 6871 18, 7478-L, 7534, 8084 --
      940 tracks in 7 models, 232 would pass without them. Nothing is changed: "i would only drop
      points that are past the angle or 10v". Open only until he has looked at the files.
- [ ] **G15 · Final-test limit columns read wrong on eight models — 180 files, every one stored
      FAIL.** Looked at the stored limits file by file (2026-12-18); they are four different things:
      - **Hand-made summary workbooks, not station files** — 8275 (58 files `8275_Final-sn…xlsx`),
        8879 (42 `8879-sn…_Final.xlsx`), 7063 (3): one sheet with `hi tol` / `lo tol`, then the
        cups side by side (Cup A, Cup B, Cup C) and the tracking columns. The final-test reader
        takes two of the cups' error columns for the limits. They carry no date, so no 30-day,
        90-day or 12-month figure counts them — only "All" does. **Yours: should these be read at
        all?** (the same units' station files are read too.)
      - **Recent station files, limits read as (−tolerance, 0)** — 8914 ×4 (14-20 Apr 2026) and
        7705 ×1 (25 Nov 2026): the upper limit holds the lower one and the lower holds 0, so
        every point fails. These ARE in this year's figures (5 tests). No copy on the Mac —
        **I need one of each from work** (BRING_TO_WORK).
      - **Older station files with the two limit columns the other way round** — 8740 ×36
        (Feb-Apr 2017; lower before upper) and 8699 ×35 (Jun-Sep 2016; both limits +0.1, the
        station's own count of failed points is 0).
      - 8706 ×1 (17 Jun 2025): a "log plot" file, not a linearity sheet.
- [ ] **G16 · A graded point with no reading fails the track — RULED 2026-12-18: not dropped,
      it fails as now; James is getting copies of those models.** Laser: 1,434 tracks
      in 15 models fail only for that (8084-2 797, 7458 283, 8531-1 187; none in the last 12
      months). Final test: 421 (7965 356, 8585 39, 8586 20). CLAUDE.md says a blank is ungraded,
      never 0.0 -- and the app does not make it 0.0, it counts it as a failed point. Nothing is
      changed (the rule drops only 11 such points, on 10 tracks, that are also past the angle).
- [ ] **G11 · Smaller, same check.** 6607 on laser 1, 2011-2016 only: the first and last rows sit
      off the theory line and ARE graded -- about 1 in 5 of those tracks fails only on them (66 of
      300 sampled); on 6952 / 8762 / 8712 the same rows carry no limits. 8513-2: 19 tracks of Aug
      2015 with a stray first row. 540 error values on 8232-1 / 8770 / 8656 / 8407-1 are filled in
      (read - theory) where the sheet's error cell is blank, on rows with no limits.

## J. Redesign and drift you can trust — James, 2026-10-02

From a handoff James pasted (2026-10-02): "im just not happy with the app, there is so much going on
its hard to see what is what, i dont like the way the app presents" — "i dont think its colors or
font its the overall ui" — "i like dark mode" (he picked **Graphite**: neutral near-black, white
text, ONE blue accent, no navy, no teal; IBM Plex kept) — and "im also concerned about dirty data
and accuracy of the app telling me things are drifting". The facelift (F) restyled and reordered
the pages but removed nothing; this one removes.

- [x] **J1 · Drift you can trust (`886df39`).** Four rules: (1) a file marked suspect, and a reading
      that cannot be real (resistance ≥ 10 MΩ or ≤ 0, a resistance change made from one, an angle
      above 400°, the 999.999 marker), never feed drift — counted, and said on the Drift metrics tab;
      (2) a run of fewer than 3 units is judged pooled with the next run (within 90 days) and the
      newest one waits; (3) runs more than 90 days apart do not add up, and a signal with no run in
      the last 90 days cannot flag ("No lot since Mon YYYY"); (4) an improvement on a one-sided
      signal is never an alarm (resistance and angle stay two-sided). The app retrains its drift
      state once at the next start (`ensure_drift_rules`). **On the work database of 30 Sep**
      (James brought it home 2026-10-02): 50 flagged → 7. The audit's six real flags stay (8506,
      8504-2, 2475-8, 7953-1B, 8889, 7845), its six false ones go (7539-2, 8902, 7953-1A, 8415-1,
      2511, 6952), the improvement 8877 goes; of the thin three, 8488B stays (runs of 6 and 3
      units, 4–6σ up). Rebuilding alone, under the old rules, changes 1 of the 50 — the rules do
      the rest. **An independent review** (2026-10-02) found five more, all fixed and each pinned
      by a test that fails without its fix: the page on screen did not really reload after the
      startup rebuild (and would have loaded on the window's thread); a composite too stale to
      alarm still silenced its input signals; a one-sided signal banked improvements without
      limit, so a later worsening alarmed late — now at most one EWMA standard error of credit
      (simulated: false-WARNING rate 4.74 % → 4.97 %, detection after a long improvement lot 25 →
      22; a floor at the baseline would cost 7.13 %); a failed startup rebuild also skipped the
      catch-up; and a waiting small run took one of the three replay slots and pushed a real
      run of a drift into the baseline (8889's resistance, rising since July, fell under the line
      that way). Not applied: angles at or below 0 — the 2,416
      negative angles are −0.1 on the 8340 family and 7715, whose angles all sit near zero. Worth a
      look, not an alarm: 7539-2's escape rate is just under the line (+2.7σ on its 31 Jul run — 8 of
      12 units the laser accepted failed final test in July). **"Drifting now"** (Home, Triage —
      `ml/spc.compute_focus_list`, a separate p-chart of each run's fail rate that already ignored
      small runs and improvements) now ignores suspect files too, so it agrees with the model
      page's run chart — the sweep now compares every row's last five runs with its chart, and
      fails on the old code (4 rows) — and drops a model whose newest bad run is more than 90 days
      old: 7 → 8 on the 30 Sep copy (8340 and 7458-1 join — their old suspect fails had inflated
      their baselines; 8340-1 leaves).
- [x] **J2 · The Graphite look (`202dc02`).** The palette from the approved mockup in
      `gui/v6/theme.py` (bg #0c0c0e, card #151518, border #26262b, text #ededed, secondary #8b8b93,
      accent #3b82f6, chart highlight #60a5fa, history bars #2a3a58, worse #f87171, better
      #4ade80); lasers violet / fuchsia / pink; text on the blue is dark (white on it is 3.7:1).
      No widget holds a colour of its own, so the whole app turned at once; the readability test
      passes 47 of 47 on it.
- [x] **J3 · Overview and a top bar — built 2026-10-02.** The approved structure: a top bar
      (name · Overview · Models · Settings · one blue "Process new files") replaces the sidebar; "N
      models need a look" as one card per model (units, monthly linearity-pass bars, big pass %,
      "was X%"); "Everything else" as a plain list (model · units · pass % · steady/up/down,
      hand-trim models tagged). The 12 metrics, findings, drift and history move inside a model.
      **Which models get a card — James, 2026-10-02 (from the Overview drawn on the home copy's
      real data): "keep all 16 cards (fail rate up, or a signal moved), each with its reason"** —
      the "Drifting now" fail-rate list (11 on the copy) together with the drift detector's flags
      (7; two in both), each card saying in one line why it is there. **As built** (one loader,
      `gui/v6/overview_data.py`): after the drift rebuild the 30 Sep copy has 8 + 7 − 2 = **13
      cards**, 42 models in "Everything else", newest file 29 Sep. Pass % = (PASS + WARNING) /
      graded, suspect and future-dated files out, over the 90 calendar days ending on the newest
      file's day; "was" = the 365 days before; 12 monthly bars. The Model page's header counts the
      same days (two tests). Triage is retired; Findings and Company trends are links at the foot,
      with "Process a specific folder". **The independent review** (read-only, 2026-10-02) found
      four real problems, all fixed with a test each: the folder picker could only be reached by
      the button that starts a run (and the one-off run had no one-job guard); a failed load on
      the Model page was named on Summary only, so the Final test tab could read "no records"
      over a crash; a fail-rate card opened on whatever the previous model had charted; and
      models trimmed 3–24 months ago appeared nowhere — now "Other models on file (N) ▸", folded,
      above "Inactive models" (with the 9 that have smoothness records but no trim file: every
      model the Models picker opens, 333, is on the page exactly once — a sweep check). **Not brought back:** the "Chronically high" strip — on the 30 Sep
      data 4 of its 5 models passed 100% in the last 90 days (it judges them on old runs); the
      one real case, 8914 (0 of 5), is in "Everything else". Say if you want steady high-fail
      models called out another way (for instance "Everything else" sorted by failing units).
      **From James's first look (2026-10-04):** "on the overveiw screen i no longer have each
      laser charted overall?" — the Overview now opens with the Company trends chart, each laser
      and the company over the last 12 months; and that chart's yield is now the Overview's own
      (a file that failed processing no longer counts as a failure, suspect files are out, and a
      future-dated file no longer draws a future month), so Company trends reads the same. And
      "why is there like a halo behind the text" on the Units tab's table: its shaded bands sat
      under the table's own background, so only the shaded labels showed, as boxes; fixed. Then
      "the colors are too similare you cant tell them apart": the lasers are lime, teal and purple
      now (each pair at least 89 degrees of hue apart), each with its own marker; and on the Mac a
      mouse-wheel notch scrolls 30 px instead of 8 ("mouse is not scolling").
- [x] **J4 · The Model page — James picked C ("i like c", 2026-10-02), built the same day.** Of three
      layouts drawn on 8504-2's real runs (A one page top to bottom · B signal list and detail ·
      C four tabs): a header (model, status, pass %, units, lasers) over four tabs — **Summary**
      (the headline in a sentence, the moving signal's run chart, "Also moving", "Worth changing",
      all 12 signals folded away) · **Units** (with smoothness) · **Final test** (with trim vs
      final test) · **History**. Today's seven tabs fold into those four; nothing is lost. **As
      built:** the header says Drifting / Steady / Inactive · last trimmed Mon YYYY, the 90-day pass
      % (the Overview's number, printed the same way), units and lasers. Summary: the headline, the
      run chart (a model on the "Drifting now" list charts its fail rate), "Also moving", "Worth
      changing", and "All 12 signals ▸" folded (with the σ key, "Left out of the drift check" and
      "Requalify baseline…"). Units: the stats table, the units, smoothness. Final test: its units,
      trim vs final test, the prediction. A failed load is named above the tabs. The 12 pills are
      gone. One blue button on screen — the top bar's.
- [x] **J5 · 7953A → 7953-A and 7953B → 7953-B — DONE** (James, 2026-10-02: "yea you can mearge
      7953A with 7953-A. and 7953B with 7953-B"). One stored spelling from now on
      (`core/model_names.MODEL_ALIASES`, applied by every parser and every save); the stored rows
      are renamed once at the next start (unit ids too), and the glued names' per-model state is
      rebuilt for the merged model. On the 30 Sep copy: 7953-A 1,109 → 1,225, 7953-B 1,254 →
      1,340, no final tests under either name. **Still open:** "Unknown" (381 files) and about 25
      one-off names (0001, 0003, 1010, 1111, 1122, …) — each to be listed with its file names for
      you to say what it is. **And 138 names found only on final tests** (30 Sep data; found while
      making the Overview list every model, 2026-10-02): no laser or smoothness file carries them,
      so the Models picker cannot open them. Some may be the same part spelled another way —
      **2475-08** (358 final tests, newest Aug 2026) beside the trim model 2475-8 — and some are
      big: 8084 (8,989, last 2012), 8491-1 (5,414, newest Jul 2025), 8491-14 (1,772, newest Sep
      2026). To list with the J5 names for you to say which is which.
- [x] **J6 · The hand-trim models' line is 20× — DONE** (James, 2026-10-02: "yes those are hand
      trim models and we should use 20X"). On 8232-1 and 8340-1 a linearity error up to 20× its
      band is a real laser-stage error, not "suspect" — everywhere, not only in drift
      (`core/model_names.suspect_error_factor`); files stored as suspect for nothing but such an
      error are re-judged once at the next start. On the 30 Sep copy: 8232-1 484 → 125 suspect
      files, 8340-1 922 → 872; the drift flags stay the same 7, and 8232-1's baseline fail rate
      rises from 34 % to 36 % now that its real fails count.
- [ ] **J7 · Option: the composite risk score is empty on every stored track.** 37 of the 260
      composite risk models are deployed, but no stored file was processed while they were loaded
      (they were trained after the rebuild). New files are scored from now on; a back-fill would
      score the old ones, and until enough runs are scored the composite cannot train for drift (so
      its input signals still alarm on their own, as designed for models without one).

- [x] **J8 · Option B and the finish pass — built 2026-10-04** (James, with TMOG open: "this is an
      example of a finished peice of solftware, this is what im going for"; then "i like B but im
      not saying we need to copy everything"; title font Marcellus, "6"; "go"). Spec
      `docs/superpowers/specs/2026-10-04-option-b-design.md`.
      - **Built in three parallel streams.** Shell: top bar with icons, no repeated page titles, a
        status bar. Overview B: a header line with the dollars lost at final test, the laser
        chart strip, list + detail. Finish: dates, number precision, buttons and dropdowns,
        Model-page tabs and top, chart axes, Process page folders, "Company trends", Settings →
        Backlog for prices.
      - **Reviewed and tested.** The streams were merged and reviewed, then tested in one batch.
        After test windows took over James's Mac, agents ran no window-opening tests (see H7).
      - **The list rows.** James saw the list's first rows: "these little charts and % dont mean
        anything? they dont show anything?". He picked C from three rows drawn on his data: each
        row says what changed (its reason, or the change against the year before), twelve months
        as bars on one scale, the 90-day %, and named columns.
      - **Review findings.** A read-only review found 0 critical, 2 important and 5 minor
        findings; all are fixed. The detail names a failed read instead of drawing it empty. Pages
        off the top bar name themselves again. Two dates were moved to the one format. The pinned
        CustomTkinter internals are all listed. The Process tests check the real folder rows. The
        Model page's name is in Marcellus. A failed drift catch-up no longer reads "updating"
        forever.
      - **Assets.** The 22 icons are images made once from the Tabler set (MIT). Marcellus is
        bundled (OFL). On the Mac the bundled fonts now load: before the window is created,
        because Mac Tk reads its font list only once.
      - **Two date leftovers, found in the QA renders the same evening.** With "Final test
        overlay" switched on, a unit chart still wrote the final test's day the old way
        ("2026-04-07"): in the legend, on the saved document's "Final test:" line, and in the
        line that says why an overlay cannot be drawn. That day is now written once, the app's
        way ("7 Apr 2026"), and all three read it, so the screen and the saved document cannot
        differ. And the QA chart render wrote its own trim date on a unit's chart and document,
        so its pictures were not what the app shows. It now takes a unit's printed words from
        where the app takes them, and a test holds its documents to the app's, word for word.

## K. The upgrade: yield you can trust, then new screens — James, 2026-12-16

"we are getting in the weeds here, i feel like we need to move forward with the app upgrade
because i reply on this app for yeild data and after tonight im concerned my data im using for
reports is not correct." Yield first, in the code the app already has; the new screens after,
on the corrected numbers.

**Ruled on the way (2026-12-16), nothing to build:** the app's best-fit offset on a final test
stays, on absolute linearity too ("the best fit is only picking the index setting an operator
could have landed on by hand ... customer do not abject"). The app adjusts the electrical angle
only where the model has a tolerance on it, and a minimum-only or maximum-only angle is a
tolerance ("min/max are tolerances in themselves") — which is what the code does.

- [x] **K1. One rule for yield per unit** (2026-12-16). A unit is a model, a shop number and a
      day; it passes when every section's trim passes linearity. Three places showed a per-unit
      yield and they did not agree: the Dashboard's worst-models list counted FILES (a unit
      trimmed three times was three units), and the Model page's "first-pass → final" line
      counted files marked suspect that the Overview leaves out. All three now read one
      grouping (`core/yield_stats._unit_attempts`, `_unit_outcome`). Suspect files and files
      dated in the future are left out, counted, and named beside the number
      (`left_out_note`). The list shows first-pass next to final. 13 tests
      (`tests/test_unit_yield.py::TestOneUnitYieldRule`) and two sweep checks: each list row
      must equal the Model page's figure, and its unit count must match the database counted a
      third way.
- [x] **K2. A letter ending a model name is a track or a cup, never the model** (2026-12-16).
      "our models use -1,-2 ect not A/B/C we use that for track desination"; "that could be cup
      A cup B". 29 trim names are 13 models. Stored names are NOT rewritten: the rule reads them
      (`core/model_names.split_part`, `model_of` — a letter A-E after the number, either case,
      with or without the hyphen; `2475-08` is `2475-8`).
      * **8508** is the one model whose letters are trimmed together (92% of its unit-days
        carry two or more letters; no other model is above 7%), so its four tracks are ONE unit
        that passes when all four do (`TRACKS_ON_ONE_ELEMENT`). Everywhere else each letter is
        an element with shop numbers of its own, counted as its own unit under its model.
      * **Final-test links.** The matcher threw the letter away ("12B" matched the newest trim
        with shop number 12, usually track D's). It now looks for that letter's trim first
        (`database/ft_matching`, method `part_letter`) and never links a lettered final test to
        another letter's trim; the bulk matcher does the same. The old links are put right once
        at the next start (`relink_final_tests_of_lettered_models`): on a copy of the work
        data, 2,930 checked, 408 moved to their own letter, 114 unlinked (that letter has no
        trim on file), 209 newly linked, in a few seconds. The drift state is rebuilt once
        after it (`DRIFT_RULES_VERSION`).
      * The worst-models list has one row per model; a model's export is the whole model, each
        row saying which stored name it came from.
- [x] **K3. A unit passes final test only when every test it needs has passed** (2026-12-16).
      Final-test yield counted FILES everywhere. Now (`core/yield_stats.compute_ft_unit_yield`):
      a unit is a model and a shop number, its tests chained while the next comes within 30
      days of the one before (63% of repeat tests fall inside 30 days, 32% beyond 60 — the shop
      number used again); its kinds of test are the letter after the shop number and the words
      in the file's name (Section 3.0, pre cycle, post cycle, primary, redundant, inner,
      outer); first-pass is the first test of every kind, final the last. Files with no unit
      number (the golden unit, trial runs) and files dated in the future are left out and
      counted. The worst-models list and the export's Monthly summary read it; the summary now
      leads with units ("Units trimmed", "Units final-tested") and every file count says
      "files" — its old "Units" column was trim files.
      The dollars lost at final test were left counting every failed TEST here; James ruled
      them per unit on 2026-12-17 (K6).
- [x] **K4. Every model whose yield moves** (2026-12-16; work data to 11 Dec 2026, last twelve
      months, read-only). All models: laser trim 8,418 units, 79.2% first-pass, 80.4% final.
      Final test: 86.2% of 11,861 files before; now 6,984 units, 88.3% first-pass, 88.9% final,
      1,711 re-tested. Laser trim moves only where names carry letters — 8508: 68%, 92%, 88%,
      81% by track before, 52% of 93 units now; the cups keep their own numbers under one
      model. Final test, files → units (final): 8874 68→88, 8316 87→70, 8877 56→72, 8922
      86→98, 8071-8 93→83, 8878 79→71, 8879 19→12, 8914 49→56, 1844205 86→78, 7928 71→78,
      8232-1 74→68 (77 first-pass), 7539-2 78→84, 8895 78→83, 8506 25→30, 8492 98→94, 7458
      33→30, 8508 70→66, 7953 36→32. 23 of the 56 models with 20 or more files move by three
      points or more. Down means a unit needs more than one kind of test and one failed, or a
      re-test failed again; up means failures were re-tested until they passed.
- [x] **K5. The new screens** (2026-12-16). "the whole idea was to modernize and make it look
      better." Our own screens, rebuilt as a Python app (PySide6, no browser), in the dark look
      of the sample James called "interesting". `python -m src --qt`; `run_new.bat` at work,
      `launch_new.command` on the Mac. Code: `src/laser_trim_analyzer/gui/qt/`.
      - **Overview** — "Where the loss is": final yield per unit at laser trim and at final
        test, smoothness, and the dollars lost at final test, for 30 days / 90 days / 12 months
        / all; under them every model on one sortable list. Double-click a model to open it.
      - **Model** — one page per model, its lettered tracks or cups under it (a switch picks one).
        Four stations across the top; every measurement on a list with its mean, spread, spec and
        how many lots are out; the picked measurement charted lot by lot with its limits, and as a
        spread. Click a lot or a bar and the unit list narrows to those readings. The lists are
        the export's sheets, live: Summary, Units, Final test, Smoothness, By month, Findings —
        sort by any column, search, copy rows into Excel, or "Export to Excel" for the workbook.
        Double-click a unit for its chart (the app's own print-ready chart; save PNG, PDF or SVG).
      - **Findings** — every finding on file on one list, by kind; a row opens its model.
      - **Process** — your folders in order, "Process new files", Stop, a specific folder, live
        progress with time left. The same pipeline as before (`core/ingest_run`), so the re-link,
        the drift watch and the findings refresh all still run.
      - **Settings** — the folders (add, remove, reorder), where the data is, and a button that
        opens the classic screens.
      - **Still on the classic screens, on purpose:** per-model specs, model training, alert
        thresholds, the backlog upload (unit prices), database clean-up and Fix Missing Tracks,
        the company trend chart and yield by laser. They are used a few times a year; say if any
        of them belongs on the new screens.
      - **A first-pass figure above the final one says why.** Under the laser-trim and final-test
        figures, on the plant page and on a model's: "N passed, then failed a re-trim / re-test"
        (`yield_stats.fell_back_note`; both yields now return `passed_then_failed_units`). The
        sweep fails if the line names a different number than the rule, or fewer units than
        first-pass exceeds final by.
      - **A long heading takes two lines.** A column was as wide as its heading on one line, so
        the plant list's nine columns of short numbers ran about 1,400 px wide and its dollars
        column sat behind a sideways scroll on every screen, a 1920-wide one included. A heading
        longer than its column's contents now turns onto a second line (`grid.two_lines`: the
        same words, broken where the longer line is shortest); one that fits stays as it was, and
        a copy into Excel keeps the title on one line. The plant list's figures now need about
        920 px and fit a 1280 x 720 window; every list on a model's page shows more columns too.
      - **Checked on the Mac, not on Windows.** The pushed commit, exported fresh and started
        through the app's own entry point on a copy of the work database with the work settings:
        the window is up in about 10 seconds (opening the database included), every page loads,
        it exits cleanly. The new-screen and unit-rule tests also pass on Python 3.11 (the Mac
        runs 3.14; work runs 3.12 or newer), every source file parses on 3.11 and 3.12, and both
        Qt packages have Windows builds on the package index for Python 3.10-3.15. What nobody
        has done yet: run `run_new.bat` on the work machine.
      - **Every figure opens to its rows.** The unit list has "Counts in yield" (yes, or why not)
        and "Unit" (name · shop number · day — the yield's own key, `yield_stats.trim_unit_key`).
        On the work data the distinct units of the rows that count equal the trim figure for all
        308 models with trim files. The sweep holds this, the plant figures and the month-by-month
        sums (`check_new_screens_on_database`, made to fail first in
        `tests/test_sweep_new_screens.py`).
      - **The coworker's .exe is unchanged:** it stays the V6 screens and carries no Qt
        (`selfcheck.NOT_IN_A_BUILD`; the spec excludes PySide6).
      - **One new library:** `PySide6-Essentials==6.12.1` (with `shiboken6`), pinned in
        `requirements-pinned.txt`. `run_new.bat` installs it into the existing `.venv` the first
        time; `run_v6.bat` does not need it.
      - Not in it: the other quality logs (inspection, RMA, turnback, MRB) from the "Where the
        loss is" sample — they are spreadsheets outside the database, and nothing reads them yet.
- [x] **K6. The dollars lost at final test: each failed unit once** (James, 2026-12-17, picked
      "Each failed unit once"). Until now every failed final TEST was charged: a unit that failed
      twice cost twice its price, and a unit that failed and then passed its re-test was charged
      for the failure. Now the dollars are the unit rule's failed units (K3: a model and a unit
      number, the last test of each kind standing) x unit price x cost ratio. One rule,
      `core/cost_priorities.lost_at_final_test`, in all three places that show it:
      - the new screens' Overview: the tile ("N failed units x unit price x cost ratio · M more on
        K models with no price") and the list's "Lost at final test ($, each failed unit once)"
        column. The dollars now follow the period buttons; they were fixed at 90 days.
      - the classic Overview: the header's total and a model's detail ("$… · 2 units failed final
        test"). A row that is one track or cup of a model says "counted under 7953": final test is
        counted on the assembled unit, under the model, and charged once there.
      - the classic Dashboard's priorities panel: "Units failed" and "% of units", ranked by
        dollars, the models with no price after them.
      - A backlog price written under another spelling ("2475-08") now finds its model ("2475-8").
      - On the work data, 90 days to 11 Dec 2026: 630 failed tests over 33 names were charged
        before; 320 failed units over 30 models are now. The total reads about 47% of what it did.
      - Not changed: the old V5 screens' cost summary and the Excel executive summary's "Est.
        Cost" charge laser-TRIM failures from the linearity priority list, a different figure.
      - Held by `tests/test_lost_at_final_test.py`, and by the sweep: the classic Overview's
        dollar check and the priorities check now hold the screens to the unit rule (made to fail
        by charging every failed test), and a new check of the new Overview prices each half of
        its list in turn with invented prices (`tests/test_sweep_new_screens.py`). Twelve
        deliberate breaks of the rule, each in its own copy, are all caught.
- [ ] **K7. One app, and the quality logs in it** (James at work, 2026-12-17, after opening the
      new screens: "why do i have a button for classic screens, i thought we were updating the app,
      i dont want 2 or 3 apps living inside each other?" · "what about my logs i thought we were
      intoducing?" · "the logs all live in different places at work").
      - [x] The classic Settings tools' logic moved out of the classic screens into core
        (`core/backlog`, `core/maintenance`, `ml/drift_types.METRIC_GLOSS`), so both screens
        call one body (`tests/test_one_body_for_settings.py`).
      - [x] The quality logs are read: inspection reports, returns (RMA list), element turnback,
        MRB — ONE FILE each, wherever it is kept (`config.quality_logs.paths`), into two tables
        (`quality_log_rows`, `quality_log_files`). A log is read again only when its file changes;
        a log that cannot be read keeps what was read before and the reason is stored and shown.
        Nothing that names a customer, vendor or inspector, no PO number and no price is read in.
        On the copies brought home 16 Dec all four read in 3.5 s and reproduce the trust check
        of that day (element plate 7,548 lost of 13,967 checked, 1 Dec 2025 – 30 Nov 2026; returns
        for a problem with the unit 311 of 590 units). Rules: stations in James's order; RMAs
        never received are not counted (James, 12-15); a return counts only when it came back for
        a problem with the unit (James, 12-15: a return is not a failure) — the split of the rest
        into paperwork / customer side / not decided is MY reading of the log's own labels, shown
        beside the count; the turnback log repeats the inspection reports' element rejects, so it
        adds causes and element types, not counts (`tests/test_quality_logs.py`).
      - [x] New Settings with every classic tool, down the left: Files to read (folders and the
        four logs), Prices and active models (the backlog upload), Model specs, Drift alerts,
        Training, Database (scan, clean-up, skipped and unreadable files, findings, statuses,
        missing tracks, the final-test re-grade with Stop), This copy of the app. The button that
        opened the classic screens is gone. One long run at a time across the whole window
        (Process or a Settings job), and the window will not close while one runs. A delete asks
        first; a job counts first and says what came of the answer (`tests/test_qt_settings.py`).
      - [x] Process new files reads the changed logs after the folders; a log alone is something to
        run. A log that cannot be read is named in the summary and on its Settings row, in red.
      - [x] Overview: the list below the four figures switches three ways. Model by model gains
        each model's losses at element plate, element machined, sub-assembly, final inspection and
        its returns (after the dollars: all in view on a 1920 screen, a short scroll on a laptop).
        Station by station is the line in James's order -- units checked, lost, lost %, the models
        losing the most, and where each number comes from (the app's unit rule for trim and final
        test, the logs for the rest; what the returns leave out is said). Month by month is trim
        yield on each laser and all together, and final test, on the unit rule, at least the last
        12 months, a part-month labelled as one (`core/yield_stats.unit_yield_by_month`: a unit is
        its first laser's). On the 11 Dec copy, 12 months: element plate 7,612 lost of 14,070
        (54.1%), laser trim 1,649 of 8,418, final test 772 of 6,985 -- the same as the tiles.
      - [x] A model's page has "Inspections & returns": every log row counted under it, newest
        first, following the period; the model export carries the same list as a sheet
        (`core/quality_logs.model_table`, one body). A cell cut short shows in full on hover.
      - [x] A code review of K7 (read-only) found five real bugs, each fixed test-first: "Stop
        reading it" could be undone by a read in flight (it now waits for a running job, and is
        one); the month list started a year back at the newest file's TIME of day, so its first
        morning's units were missing (now from midnight: 8,418 units, the same as the 12-month
        period, where it said 8,419); a failure reading the logs threw away the folders' report;
        a workbook whose own size tag is wrong ("A1") was refused as having no headings; and the
        RMA list's received date, defect and root-cause columns were optional, so a renamed heading
        would have re-sorted every return in silence -- they are required now, and a file without
        one is refused by name. Also: a re-grade refused at the last moment no longer leaves Stop lit.
        Left as it is: a read hung on a share that has gone keeps the window from closing (it says why).
      - [x] Sweep: `app_qa_sweep.py <copy> --only quality-lines` (and in the full sweep) holds every
        log read into the copy to what its file gives now, Station by station to this file's own
        SQL and to the unit rule, and Month by month to the unit rule, lasers adding up to all.
        Made to fail first (`tests/test_sweep_quality_lines.py`). On the 11 Dec copy with the 16 Dec
        logs read in: 15 PASS, 0 FAIL (inspection reports 17,610 rows / 16,991 counted, as the file).
      - [x] One launcher: `python -m src` IS the app (`run_new.bat` / `launch_new.command`, which
        no longer pass `--qt`; it is still accepted). `run_v6.bat`, `run_v5.bat` and
        `launch_v6.command` are gone; `scripts\build_exe.ps1` asks for `run_new.bat`'s .venv. A
        packaged build starts the V6 screens whatever it is asked -- it carries no Qt. `--v6` stays,
        with no launcher, for that build (`tests/test_spec3a_shell.py`).
      - [x] The V5 screens' code is gone: `app.py`, `gui/pages/` (12 pages), and the drop-down
        widget only they used -- about 18,000 lines, with the tests that drove only them. The V6
        CODE stays only because the coworker's .exe is built from it. Two things only V5 offered
        went with it, unreachable since V6 became the daily screens: the Dashboard's "Export
        Summary" workbook and the Trends PDFs. Both rest on V5's FILE-level figures, not the unit
        rule, so they were not carried over as they were; their library functions
        (`export/excel.export_executive_summary`, `export/trends_pdf`) are left untouched.

- [ ] **K8. The V6 screens and the packaging retired** (James, 2026-12-17: "im the only one who
      uses the app, no coworker ever got the app" -- the .exe was the one reason they stayed).
      - [x] What the app's screens took from V6 moved out of it first, unchanged: a unit chart's
        grading and loading (`core/unit_track`), the date formatter (`core/formats`), the fonts
        (`gui/qt/fonts`). Then `gui/v6`, `gui/widgets/chart.py`, `packaging/`,
        `scripts/build_exe.ps1`, `build_icons.py`, `render_pages.py` and `ui_stall_probe.py` were
        deleted, with customtkinter from the pinned set. `python -m src --v6` says the V6 screens
        are retired and opens the app; `--check` is gone with the build it checked;
        `selfcheck.py` keeps only the start-up library check. The database rule for a copy carried
        to another computer (I1) stays: the work database comes home and goes back.
      - [x] About 900 tests that drove only the V6 screens or the build went with them (3,524 →
        about 2,600). Rule tests that only reached their rule through a V6 screen were kept and
        pointed at the rule: the backlog upload (`core/backlog`), a rotated unit's grading
        (`core/unit_track`), trained predictors on another computer, "no screen says Dashboard"
        (the app's screens now). No test opens a Tk window any more: the gate cannot take the Mac's
        focus (`tests/test_qt_pages.py` pins that nothing imports Tk).
      - [x] Found while moving it: V6's unit window said WHY no offset could rescue a failing unit
        ("Why offset can't fix this: clearing point #3 needs ..."), and the new unit window had
        dropped the sentence. It prints it again under the chart, trim and final test, and the
        station-disagreement note on a final test (`tests/test_qt_unit_chart_note.py`).
      - [x] Sweeps: `app_qa_sweep.py` lost its V6 screen checks (its overview, money, status bar,
        screen counts, drift tab and packaging checks); the dollars and the plant page were already
        held by the new-screens check. Its glosses now pin the app's own decoder lines -- each made
        to fail first. `chart_qa_render_all.py` renders what the app draws: a unit's chart through
        the unit window's own function (held to it by `tests/test_finish_pass_pages.py`) and every
        page off-screen. `--only` names: `new-screens`, `summary`, `lot-limits`, `drift-watch`, `charts-pdf`, `month-chart`, `quality-lines`, `inactive`, `config`.
      - [x] The plant summary workbook, on the unit rule: **Overview ▸ Export summary** writes the
        four figures for the period on screen (with the words under each) and the Overview's three
        lists -- model by model, station by station, month by month -- cell for cell, numbers as
        numbers (`export/overview_summary`; it works nothing out again, so it cannot disagree with
        the screen). A part that could not be worked out is named, never an empty sheet. It replaces
        V5's "Export Summary" workbook and the Trends PDFs, which rested on per-FILE pass rates; their
        code is deleted (`export_executive_summary`, `export/trends_pdf.py`). Not carried over: V5's
        Cpk sheet and its "recommendations" (the new screens show neither). Sweep:
        `app_qa_sweep.py <copy> --only summary` writes it from the copy and reads it back -- made to
        fail first (a row left out, numbers as words, a figure left off;
        `tests/test_sweep_new_screens.py`).
      - [x] Text that starts with "=" stays text in both Excel exports (the model's and the plant
        summary): openpyxl stored such text as a live formula, and serials, model names and the
        logs' words come from files. One helper, `export/excel.keep_text_as_text`, run on the
        finished workbook (found by a security review of the summary; the model export had it too).
      - [x] The QA render waited ten minutes for a model stored under a lettered name ("5409B"
        opens as 5409), then wrote "not drawn" and still exited 0. It waits for the model's page,
        stops at once when a page says it cannot load, and a page not drawn fails the run.
      - [x] The same render found two faults on a model's lot chart (older than tonight): a model
        with two lots drew one on a scale a fraction of an ohm tall and the other "off the scale"
        (5409: the 10th and 90th percentile both picked the first lot), and the axis read
        "2,700 / 2,700 / 2,700". Both lots are on the scale now, one lot gets a scale around it,
        and an axis label never repeats a number (`model_page.lot_scale`, `theme.tick_texts`).
        A security review also caught that a model export breaking partway left a file with a live
        formula in it: the text guard now runs however the writer closes.
      - [x] 6607's trimmed-resistance lot limits read -1,349 .. 11,537 Ω around lots near 4,900 Ω.
        The limits are ±3σ of the model's own lot medians, and one lot set σ: six units trimmed on
        laser 2 (DLTS) on 18 Apr 2018 read 25-30 kΩ before trim and 30-35 kΩ after (6-7× the
        model; **James: worth a look at that day's files** -- a higher-value element filed under
        6607?). A lot beyond 3σ of all the baseline lots is now left out, ONCE, and the chart says
        so ("1 outlying lot left out"): 6607 reads 4,564 .. 5,292 Ω. Not again and
        again -- tried first, that peeled the honest long tail off lopsided measurements (44 of
        6607's 384 final-test linearity lots); never when what is left has no spread (trim passes).
        Across the 11 Dec copy: limits move on 189 of 978 lot charts (281 lots left out on 63
        models), none gains or loses its limits, the focus list is unchanged, and 12 charts now show
        a recent lot outside limits that the inflated band hid. Sweep: `--only lot-limits` works
        the limits out again on the busiest five models -- 25 of their 38 charts fail on the old
        code; made to fail first (`tests/test_sweep_new_screens.py`).
      - [x] A file that failed to read says why on the Units list: "no: failed to read — <reason>",
        the file's own reason, else (rows stored before that column) its track's warning or anomaly.
        Sweep: the model with the most such files, against SQL -- made to fail first.
      - [x] **Overview ▸ Drift watch**, the fourth list: the models the drift watch flags NOW
        (`ml/manager.get_drifting_models`), worst first, in words -- state, measurement, a step change
        or a slow drift, its trained level beside the average of its last lots (up to 5), each in its
        unit. The watch kept running after V6's drift tab went (ingest advances it, Settings retrains
        it) but no screen said what it flagged. The line under the list says which empty an empty
        list is: none flagged, or a watch never trained -- never a blank. In the summary workbook as
        a sheet, with that line on the Summary sheet. 17 models on the 11 Dec copy; 0.1 s. Sweep
        `--only drift-watch` (the watch's own answer, SQL for "trained") and the summary check's
        drift line -- each made to fail first.
      - [x] **Model ▸ Units / Final test ▸ Charts to PDF**: the rows picked in the list, else every
        row it shows, as one PDF, a page each -- V6's "Export charts (PDF)" (you, 2026-07-14: "pick a
        subset, and PDF not image"), which the new screens had dropped. Each page is the unit
        window's own drawing (`unit_chart.unit_figure`); a row with nothing to draw is named with
        its reason on a last page and in the status line, never dropped. One file holds up to 500
        (about 0.08 s and 11 KB a page; 8232-1's whole Units list is 10,052 rows) -- more asks for a
        pick. Sweep `--only charts-pdf` holds the pages to the sweeps on file by SQL, on real rows of
        every kind (drawn, a track with no sweep, a final test with no track, a failed file); the
        QA render writes one and saves its last page -- each made to fail first.
      - [x] **Overview ▸ Month by month's chart**: V6's company trend chart and its mini trends, on
        the unit rule -- a panel a station (every laser together, each laser, final test), a bar a
        month of final yield, oldest left, one 0-100% scale; the newest month solid, a month under
        10 units faint, a month with none a tick, never a 0% bar; hover a bar for its words, click it
        for its row. Drawn from the list's own cells (`overview_data.month_trends`), so it cannot
        disagree with the list; the list moves below it. V6 counted FILES; this counts units. Sweep
        `--only month-chart` (90 days and the whole record, 208 months on the 11 Dec copy); the QA
        render draws the whole record -- each made to fail first. Every V6 feature is now carried
        over or deliberately retired (V5's file-counted exec workbook and Trends PDFs, told 12-17).
      - [x] **Overview ▸ Station by station is the "Where the loss is" screen** (you, at work,
        2026-12-18: "i pulled at work and pointed it to my logs but i dont have the screen on the
        app that shows all the processes"). The screen you saw four times on 12-16/17 had never been
        built: K7 shipped a plain eight-row list behind the second button instead. Now: seven cards
        across the top in your order -- plate, machined, laser trim ⇄ sub-assembly ("order varies
        by model"), final test, final inspection, returns -- each lost of checked in its own unit
        and the rate on one 0-100% scale (a card with nothing says whether its log is not read in
        or the period is empty; the returns card says what it does not count); below, every model at
        every station, each cell lost of checked with the rate and a bar, red for the three models
        losing the most there, and where the model ranks; models in the top five at the most
        stations first. Click a card (or a heading) to rank the models by that station. A card
        counts every row of its log; the list only models the app has files of (12 months on the
        11 Dec copy with the 16 Dec logs: 134 models; 43 of the 90-day 80 sub-assembly losses are on
        part numbers with no trim or test file). In Excel the station totals get their own sheet
        ("Stations along the line") and each Station by station cell is three numbers: lost,
        checked, lost %. `overview_data._by_model_along_the_line`, `model_data.Loss`, `grid.LossCell`.
        Sweep `--only quality-lines` adds the cards, the trim and final test cells against the
        rule, every model's log cells against SQL (142 cells / 95 models at 90 days), and the
        ranks; `--only summary` reads the three numbers -- each made to fail first.

## I. The app as an .exe for a coworker — James, 2026-09-30 — RETIRED 2026-12-17

**Closed (K8):** "im the only one who uses the app, no coworker ever got the app". The build, its
check and the packaged-only rules (I2-I4) were deleted; I1 stays, for the work database carried
home and back. Kept below as the record.

A coworker needs the app — "Look and analyse only"; if she processes, "just the daily files, not
large batches". James copies what she needs onto her computer himself: "i dont want her reading my
db", and "i dont want to make her some other kind of copy i was just going to give her the app". So:
the same app, packaged; a full copy of the database and his `config.yaml` (prices included) placed
beside it by hand; no special variant and no data-copying machinery. His own deployment stays
`git pull` + `run_v6.bat` (`run_new.bat` since 2026-12-17, K7). Steps: `BRING_TO_WORK.md`, 2026-09-30.

- [x] **I1 · A copied `data` folder opens where it lands (`36be9ac`).** His `config.yaml` names
      `C:\dev\laser-trim-ai-system\data\analysis.db`. On another Windows computer that file is not
      there, and the app would have made an EMPTY database at that path and ignored the copy sitting
      beside it. Now, from source: the named file if it exists; else the one beside the app, with a
      warning; else the default beside the app.
- [x] **I2 · A packaged build opens ONLY the database beside its exe (`804d289`).** I1 follows a
      named file that exists — right for James from source, and exactly how a packaged copy started
      on his own laptop would have opened his real database. Packaged, the path in `config.yaml` is
      never followed (the log says so while it differs), and no V6 screen can choose a database.
- [x] **I3 · The packaged build parses on threads and guards its entry point (`3a937aa`).** No
      worker processes when packaged (the batch line says why); `freeze_support()` runs first, so a
      stray spawn can never open a second window; a windowed build, which has no console, logs to
      the file only.
- [x] **I4 · A self-check, a launcher, a build file and a one-command build (`0e3b994`).**
      `LaserTrimAnalyzer.exe --check` (`selfcheck.py`) tries every part a packaged build can lack —
      every page and widget, the fonts, a chart to PNG/PDF/SVG, an `.xls` read, the estimators, Tk,
      a scratch database — names what is missing, and says which database the app would open
      without opening it. `packaging/laser_trim_v6.spec` builds a FOLDER (never one file, no UPX),
      with its hidden imports taken from a from-source run of that same check.
      `scripts\build_exe.ps1` installs PyInstaller if missing, builds, stamps `build_info.txt`, runs
      the check, and copies no data. The customer-value guard reads `.spec` files since 2026-09-30
      (its own test caught that it did not, once the build file was tracked).
- [ ] ~~**I5 · The first Windows build — James.**~~ *Withdrawn 2026-12-17 (K8): no build.* Everything in I4 was written on the Mac. NOT
      VERIFIED until this runs: the PowerShell script (never parsed or run); the build file against
      a real PyInstaller (it ran only against stand-ins); PyInstaller's handling of matplotlib, Tk,
      numpy, scipy, scikit-learn and pandas on the laptop's Python; the packaged window itself; what
      the IT scanner makes of it. If it stops, the last lines (or `check_result.txt`) say where.
      *To fix in the same round as whatever the first build turns up (Claude):* her
      `READ ME FIRST.txt` says "the Desktop or Documents is fine", which is wrong on a laptop where
      OneDrive syncs those folders — a live 6 GB database must not sit in a synced folder.
      `BRING_TO_WORK.md` step 4 already says where to put it (`C:\LaserTrimAnalyzer`).
- Known and left as they are — say if you want any changed: a fatal start-up error in the windowed
  build shows nothing on screen (it is in `data\laser_trim.log`; the `-Console` build prints it);
  trained predictors do not load on another computer, so her Predictor panel says to train, and
  ones she trains stop loading if her folder is moved or renamed; her copy is a snapshot and does
  not follow his.

## Housekeeping

- [x] **H5 · Test windows no longer flash on screen (James, 2026-10-02):** "why does the test need
      to flash the app on screen, cant we hide it so can continue to work while its running". The
      app window was shown the moment CustomTkinter created it and stayed up while V6App built its
      pages; `tests/conftest.py` now hides every test window the instant it exists (withdrawn and
      transparent; dialogs transparent). Keyboard focus was never taken (measured). And one test
      run at a time: agents run only the tests for what they change, the whole gate runs once per
      push, and reviewers read code instead of starting their own runs ("it just seems wasteful
      to be running 3 test instances at once").

- [x] **H7 · Test windows take the Mac's focus (2026-10-04)** — James: "the tests have the computer
      essentually looked up because it keeps switching to python". On macOS every Tk window a test
      or script opens makes Python the active app (measured; the H5 note that focus was never taken
      was wrong). Five ways to stop it inside Tk were tried and failed (two crashed Tk). The rule
      now: agents run no window-opening tests; the controller runs them in one batch, when James
      says he is stepping away.

- [x] **H6 · Dead Settings code removed (2026-10-04, after the redesign retired Triage).** Two
      V6 Settings modules that no screen built: `sections/active_models.py` (the old "Active
      Models (MPS)" editor; its docstring said Triage read it) and `sections/pricing.py` (the old
      price upload, replaced by the Backlog section in E1, 2026-09-20, which reads prices through
      `core/backlog`). Nothing imported either one but two tests of `pricing.py` itself, and the
      packaged build lists its modules by walking the source, so no build file named them. With
      them goes `ml.manager.active_model_set`, which only those two screens called; its own
      unit test and the sweep's "active set" check went too. Which models are active is the
      Overview's now, and its sweep check holds them to independent SQL. `config.active_models.
      recent_days` stays: the V5 Settings page still shows and saves it.

- [x] **H1 · `CLAUDE.md` step 1 breaks the git remote — FIXED (`fce84ee`):** the step now runs
      only when `.env` exists and holds a token. There is no `.env`, so
      the command sets the remote to `https://@github.com/…` and the next push
      fails. The plain URL plus the keychain works. *James's call to delete it.*
- [x] **H2 · Leftovers from July — DONE (`ede629e`):** the script is kept, its stale renders
      are ignored. Were:
      `docs/chart_rep_review_2026-07-16/` and `scripts/chart_rep_review.py`.
      Keep, commit or delete?
- [ ] **H3 · The decision logs: READ (2026-09-20), do NOT delete yet.** *(2026-09-24: the ten
      citing lines below now point at `docs/decisions/2026-09-ledger-decisions.md`, which carries
      what each cited note said — so deleting the workspaces no longer breaks a tracked file. It
      stays your call; nothing needs them deleted.)* All five ledgers were
      read and every judgement call checked against the code, the tests and this file: **130 calls,
      56 already written down somewhere durable, 51 pure process, 23 that would have been lost.**
      Two things came out of it that change the job:
      - **Deleting the workspaces breaks ten tracked files that cite them** — `utils/threads.py`,
        `tests/conftest.py`, `tests/test_tk_thread_safety.py`, `tests/test_model_page_failures.py`,
        `config.py`, `gui/v6/sections/backlog.py`, `tests/test_backlog_section.py`,
        `tests/test_trim_capture_db.py`, `TRACKER.md` itself — and
        `docs/superpowers/plans/2026-09-20-limit-tables.md` says "the patches ARE the code", so
        deleting them makes that plan unexecutable. **So: inline the cited substance first, or keep
        `H5-report.md`, `M1-brief.md`, `task-E1-brief.md`, `task-7-brief.md` and the limit-tables
        patches.** Not a five-second delete.
      - **One latent defect that nobody had carried forward** — see the next line; it was the most
        dangerous of the 23 and is now fixed.
      **Two of the 23 are now closed** (see "Done recently"): the `pass_index=None` hole, which
      could have rolled back a whole file's analysis save mid-rebuild, and the duplicated
      pass-sheet regex, now pinned by a test instead of merged.
      The other 20 are small (a `Response` field that may be the same field on two machines and is
      now split; two differently-scoped pass
      rates on one screen from `limit_tables`; a float stored into an Integer column). They are
      written up in the ledgers, which is why the ledgers stay until their substance is inlined.
- [x] **A blank THEORY cell can no longer become an error of 0.0** (2026-09-20, found while
      reading the ledgers). `final_test_parser.py` honours "blank is ungraded, never 0.0" in the
      branch that uses the file's own error column — and the branch 20 lines below substituted the
      MEASURED value for a blank theory cell, making `measured − measured` exactly 0.0: dead centre
      of every band, on a zero-tolerance metric. The same branch wrote 0.0 for every point of a
      track with fewer than two points, handing it a flawless sweep. **Measured impact: zero** —
      608 real final-test tracks parsed before and after, 0 changed, 0 verdict flips, and the
      645-file gate is unchanged. It is LATENT, not active; it is fixed because the rebuild runs
      this code over ~151,000 final-test records rather than 608. Both branches are pinned by tests
      that go red when reverted.
- [x] **H4 · Retire V5?** Retired 2026-12-17 (K7), and V6 after it (K8).

## Parked — real, not scheduled

- 35 models have a position column that does not run in order in stored
  data — a suspected ingest fault, its own investigation.
- The model specifications table is empty in production; resistance limits
  come from the laser files and the ATP documents.
- ATP audit: 36 real differences, 29 of them trim-only
  (`scripts/atp_spec_audit.py`).

## Done recently

**2026-12-18:** the grading checked against every stored track (G9-G13): the best offset the rules
allow is always found, a laser 2/3 point past the unit's angle is not a sweep point (James's
ruling the same night replaced the first version, which cut at the sheet's point count), a laser
1 no-cut file with no read voltage is an untrimmed unit, and Settings ▸ Read again what the fixes
change re-reads the 7,548 stored files those change.

**2026-12-16:** one rule for yield per unit (K1): the worst-models list, the Model page and the
Dashboard's unit line read the same units, and say which files they left out.
The same day, K2-K4: a letter ending a model name is a track or a cup of its model; final tests
link to their own letter's trim; final-test yield is per unit; the export leads with units.
And K5, the new screens (`run_new.bat`): Overview, Model, Findings, Process, Settings in the dark
look, on the same unit rule; the classic screens and the coworker's .exe are unchanged.
Then, from running the pushed commit end to end on a copy of the work data: the new screens say
how many units passed and then failed a re-trim or re-test, which is why first-pass can sit above
final yield at final test.

**2026-12-17:** long headings on the new screens' lists take two lines, so the plant list shows
every figure -- the dollars column included -- without a sideways scroll, down to a 1280 x 720
window. The new screens opened on the Mac's real database (backup first; the re-link moved 408
links). And K6: the dollars lost at final test charge each failed unit once, on every screen.
Then D3, with James's go: the final-test links repaired on the same database (748 re-pointed, 1,168
newly linked, none removed; backup beside it), so the QA sweep has no red line left.

**2026-10-04:** in the morning, the redesign's follow-ups: each laser charted on the Overview,
lime / teal / purple lasers, the Mac scroll step, dead Settings code removed (H6). Then option B
and the finish pass (J8): the Overview as a list with its detail, the list's rows as James
picked them (C), a status bar, icons, Marcellus, one date format. A review's seven findings
fixed, and the PDF of many charts now grades a rotated unit as the analyzer did. Test windows
taking the Mac's focus has its rule (H7). Last, two date leftovers: the final test's day on a
unit chart's overlay, and the QA chart render's own trim date.

**2026-10-02:** drift you can trust (J1) — dirty readings, small runs, old evidence and
improvements no longer raise alarms; 49 → 7 flagged on the home copy. The 7953 names merged (J5)
and the hand-trim models' 20× line (J6). Then the redesign (J2–J4): Graphite, a top bar, the
Overview's 13 cards, the Model page in layout C; Triage retired; an independent review's four
real findings fixed.

**2026-09-30:** the app packaged for a coworker (section I) — the database rules for a copied
`data` folder and for a packaged build, the self-check, the build file and the one-command build.
Not built yet: that is I5, at work.

**2026-09-24 night:** facelift step 2 (F3) — the other six pages, and the Units chart redrawn after
James's "that chart looks horrible"; three streams ran at once in separate worktrees after James
asked why only one task ran at a time (pages, findings analyzers, refactors). C2 step 1: 13 unused
`DatabaseManager` definitions deleted (683 lines), each re-proved unused by a separate reviewer.

**2026-09-23/24** (every item made to fail first and reviewed; the whole suite green at each step):

- **Facelift step 1 finished** (F2 + fonts): the dark theme, readable text, the Findings page grouped
  by issue, and IBM Plex bundled — loaded privately on Windows, no install; charts use it everywhere.
- **Parse fixes G1–G8** (section G): a failed track is never a FAIL, V5's Apply keeps verdicts, every
  ERROR says why, laser 1's TrimVolts captured with a back-fill ready, the database path travels,
  the initial trim value and track 2's own setup stored, the customer guard no longer cries wolf.
- **B3 re-derived on the rebuild**, **D2 answered** (8706's skipped files are laser setup runs).
- **The home database was written to by two of my scripts** — schema and bookkeeping only, proven;
  the file is read-only on the Mac now. See the top of this file.

**The night of 2026-09-20** (one session; every item tested, each fix made to fail first):

- **Four fixes to what gets STORED**, all described at the top of this file: final tests the station
  failed being stored as passes; units that were never cut being stored as flawless; a thread race
  in the morning's speed fix that could record a good file as an ERROR; `999.999` markers being
  averaged into the evidence workbook and the drift detector.
- **The findings engine and the limit-table analyzer** (B5, B6a above).
- **One backlog upload** replaces the active-models and pricing inputs in Settings.
- **The test suite runs**: it never took 2.5 hours, it hung. ~1,800 tests in about 3 minutes;
  `python scripts/run_test_gate.py` is the gate now.
- **The 645-file parse gate compares every value**, not just whether a file parsed. It had been
  described as a full diff in two places, including by me.
- **One production-database guard** (`scripts/_db_guard.py`) compares the FILE, not the path text,
  and no test names the real database any more.
- **Screens stop lying when a query fails**: the Model page names what could not be loaded instead
  of rendering "no data", never leaves the previous model's verdict on screen, and no longer says
  "NOT TRAINED" when the drift query simply failed.
- Claude's own mistake, fixed: an example price in a test was a real one from the backlog export.
  Scrubbed from local history before the push; **`python scripts/check_no_customer_values.py`**
  now scans every version of every file in a commit range, plus every commit message, for a real
  price beside its model, a customer name or a PO number — and prints only WHERE, never the value.
  Proven on a throwaway repository: it passes invented data and fails a real price and a real
  customer name.

- **The customer-value guard had two defects of its own, and now has tests.** Scanning the whole
  history turned up one report — against a commit from April that had been on `main` for months.
  It was a FALSE POSITIVE: model 8035-2 has a zero-priced backlog line, and `0.00` matched the "00"
  of a `9-00 AM` timestamp inside a data filename. Fixed twice over (a zero unit price is not
  customer information; a number inside a path, filename or date is not a price) — each fix alone
  clears it, measured. `tests/test_customer_value_guard.py` now pins it: 14 tests, and all four
  rules were mutated to prove they bite. Two of those tests passed for the wrong reason when first
  written and were rebuilt. **Nothing leaked; the whole history scans clean.**

- **Two latent faults closed before the rebuild, both found by reading the build ledgers.**
  A trim pass with no `pass_index` would have hit `nullable=False` at flush and rolled back the
  WHOLE analysis save — every track's verdict for that file — to save one pass row; the guard
  written to prevent exactly that did not catch it, because `None` is a perfectly good set member.
  And the two copies of the pass-sheet regex (`parser.py`, `trim_passes.py`) that decide which
  sheets are trim passes are now pinned by a test, so they cannot answer differently about the
  same workbook. Both proven by reverting the fix and watching the test go red.

- 2026-09-20 · the app now SHOWS the shop's laser names — "Laser 1 (LTS)",
  "Laser 2 (DLTS)", "Laser 3 (LTS3)" — on the company trend chart (legend in
  shop order), the Excel and unit-chart exports, and the V5 classic screens.
  Stored letters and parsing logic untouched; one function, `laser_label()`.

- 2026-09-20 · speed: one read and one lookup per file; skip warning no longer
  blames laser 3; LTS3 confirmed long since validated (547 files, 0 errors)
- 2026-09-18 · capture build shipped; disk estimate corrected 200 MB → 1.6 GB
- 2026-09-17 · repeat files stop repeating; ATP audit corrected 248 → 36
