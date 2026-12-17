"""The new screens (2026-12-16): the app's own pages, rebuilt in Qt (PySide6).

`python -m src --qt` (run_new.bat / launch_new.command). Since 2026-12-17 they are the one app
(James: "i dont want 2 or 3 apps living inside each other"): every Settings tool the classic
screens had is here, and nothing here opens them. Nothing here replaces a rule -- every figure is worked out by the same functions V6 calls
(core/yield_stats, ml/spc, findings, core/ingest_run, export/evidence). What is new is where things
are: one page per MODEL (its lettered tracks and cups under it), every list of the export live on
that page, and every figure opening to the rows behind it.

  theme.py          colours, type and the few drawing helpers every page shares
  model_data.py     a model's page as data -- no Qt, tested against a database without a window
  overview_data.py  the plant's page and the findings list as data -- no Qt
  grid.py           one list: the table model the pages' lists share (sort, find, copy)
  overview_page.py  the plant's page ("Where the loss is") and the findings page
  model_page.py     a model's page
  process_page.py   read new files in (core/ingest_run on a worker thread)
  settings_page.py  the files to read (folders, quality logs), prices, specs, alerts, training, the database
  unit_chart.py     a unit's document: the app's own print-ready chart, shown and saved
  app.py            the window: the rail, the pages, the status line, work off the window's thread

A packaged build does not carry this package (selfcheck.NOT_IN_A_BUILD): it is the V6 screens.
"""
