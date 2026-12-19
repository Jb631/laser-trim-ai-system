"""The quality logs (2026-12-17): inspection reports, the RMA list, the element turnback log and the
MRB disposition log, each ONE file the user chooses ("the logs all live in different places at
work"), read into the database so the app can count loss station by station.

Every workbook here is INVENTED and built by the test: the headings are the logs' own (a heading is
not customer data), the models are made-up numbers, and there is no customer, vendor, inspector,
PO number or price anywhere -- the reader is not supposed to keep those even when they are there.
"""
import os
import time
from datetime import datetime

import openpyxl
import pytest

from laser_trim_analyzer.core import quality_logs as QL

D = datetime


def _book(path, sheet, head_row, headings, rows, *, before=None, other_sheet=True):
    wb = openpyxl.Workbook()
    if other_sheet:
        wb.active.title = "Dashboard"
        wb.active["A1"] = "a summary sheet the reader must look past"
        ws = wb.create_sheet(sheet)
    else:
        ws = wb.active
        ws.title = sheet
    for i, line in enumerate(before or [], 1):
        ws.cell(row=i, column=1, value=line)
    for j, h in enumerate(headings, 1):
        ws.cell(row=head_row, column=j, value=h)
    for i, r in enumerate(rows, head_row + 1):
        for j, v in enumerate(r, 1):
            ws.cell(row=i, column=j, value=v)
    wb.save(path)
    return str(path)


INSPECTION_HEAD = ["ir_number", "date", "inspection_category", "model_number", "model_number_stripped",
                   "parent_model", "qty_inspected", "qty_rejected", "defect_category", "vendor_clean",
                   "inspector_name_clean", "purchase_order"]


def inspection_file(tmp_path, name="Inspection_Reports_v3.xlsx", rows=None):
    rows = rows if rows is not None else INSPECTION_ROWS
    return _book(tmp_path / name, "Inspection_Reports_Full", 1, INSPECTION_HEAD, rows)


INSPECTION_ROWS = [
        [101, D(2026, 3, 2), "Element Plate", "9001-1 REV B", "9001-1", None, 100, 40, "Resistance Failure", "VENDOR X", "INSPECTOR Y", 555],
        [102, D(2026, 3, 3), "Element Machined", "9001-1", "9001-1", None, 50, 5, "None", None, None, None],
        [103, D(2026, 3, 4), "Sub-Assembly", "9002-A", "9002-A", None, 20, 1, "Dimensional Failure", None, None, None],
        [104, D(2026, 3, 5), "Final Inspection", "", None, "9002", 30, 3, "Surface Defect - Scratches", None, None, None],
        [105, D(2026, 3, 6), "Receiving", "W-77", "W-77", None, 10, 0, "None", None, None, None],
        [106, D(2026, 3, 7), "Final Inspection", "9003", "9003", None, None, 2, "None", None, None, None],
        [107, D(2026, 3, 8), "Final Inspection", "9003", "9003", None, 2, 5, "None", None, None, None],
        [108, None, "Final Inspection", "9003", "9003", None, 9, 0, "None", None, None, None],
]


RMA_HEAD = ["RA #", "Issued Date", "Receiv'd Date", "Closed Date", "Status", "Customer Name", "Betatronix Model #",
            "Original QTY.", "Defect Category", "Root cause Category"]


def returns_file(tmp_path):
    rows = [
        [9, D(2026, 4, 1), D(2026, 4, 9), None, "Closed", "SOME CUSTOMER", 9001, 4, "Linearity Issue", "Assembly"],
        [10, D(2026, 4, 2), None, None, "Old Issue", "SOME CUSTOMER", "9001-1", 7, "Electrical Issue", "Test Escape"],
        [11, D(2026, 4, 3), D(2026, 4, 10), None, "Closed", None, "9002-B", 2, "EIDP Issue(Quality)", "Docs"],
        [12, D(2026, 4, 4), D(2026, 4, 11), None, "Closed", None, "9002", 3, "Customer Damage", "Customer"],
        [13, D(2026, 4, 5), D(2026, 4, 12), None, "Received", None, "9003", 1, "Not Yet Assigned", "Pending"],
        [None, None, None, None, None, None, None, None, None, None],      # a template line, formulas only
    ]
    return _book(tmp_path / "RMA Spreadsheet - Report.xlsx", "RMA List", 1, RMA_HEAD, rows)


def turnback_file(tmp_path):
    head = ["Date", "IR", "Element LOT#", "Model Number", "Element Part No.", "Rev", "Shift, AM/PM",
            "Type of Element", "Elements per Sheet", "Lot Qty - Total", "Qty Accepted", "Qty Rejected",
            "Summary cause", "Part Classification"]
    rows = [[D(2026, 5, 1), 201, 7, "9001-1", "E-1", "A", "AM", "BLUE", 10, 60, 50, 10, "50 HIGH", "Non-EM Parts"],
            [None, None, None, None, None, None, None, None, None, None, None, None, None, "Non-EM Parts"],
            [D(2026, 5, 2), 202, 8, "2475-8/-10", "E-2", "A", "PM", "Black", 10, 20, 20, 0, None, "EM Parts"]]
    return _book(tmp_path / "Element Insp Turnback Data.xlsx", "LOG", 2, head, rows, before=["QSR-000 turnback log"])


def mrb_file(tmp_path):
    head = ["MRB Date", "IR #", "Date Entered", "Model / Part No.", "Qty", "Customer", "Nonconforming Condition",
            "Disposition", "Cust. Appr. Req'd", "Date Closed", "Days Open", "Status", "Notes / Follow-Up"]
    rows = [[D(2026, 6, 1), 101, D(2026, 6, 1), "9001-1", 6, "SOME CUSTOMER", "Resistance out of tolerance", "Scrap",
             "No", D(2026, 6, 3), 2, "Closed", "call them back"],
            [D(2026, 6, 2), 104, D(2026, 6, 2), 9002, 3, None, "Scratched housing", "rework", "No", None, 1, "Closed", None]]
    return _book(tmp_path / "MRB_Disposition_Log.xlsx", "MRB Log", 4, head, rows,
                 before=["MRB DISPOSITION LOG", "a form number", "an instruction line"], other_sheet=False)


# ---- reading each log ------------------------------------------------------------------------------
def test_inspection_reports_land_on_the_stations_in_james_order(tmp_path):
    read = QL.read_log("inspection", inspection_file(tmp_path))
    by_ref = {r.ref: r for r in read.rows}
    assert read.sheet == "Inspection_Reports_Full"                 # found past the summary sheet
    assert [by_ref[str(i)].station for i in (101, 102, 103, 104, 105)] == [
        "plate", "machined", "subassembly", "final_inspection", "other_inspection"]
    assert (by_ref["101"].checked, by_ref["101"].lost) == (100, 40)
    assert by_ref["101"].model == "9001-1" and by_ref["101"].category == "Resistance Failure"
    assert by_ref["102"].category is None                          # "None" is no defect, not a defect called None
    assert by_ref["103"].model == "9002"                           # a lettered name is a track or cup of 9002
    assert by_ref["104"].model == "9002"                           # no stripped name: the parent model
    assert [by_ref[r].why_not for r in ("106", "107", "108")] == [
        "no inspected quantity", "more rejected than inspected", "no date"]
    assert not any(by_ref[r].counted for r in ("106", "107", "108"))


def test_the_reader_keeps_no_names_orders_or_prices(tmp_path):
    rows = QL.read_log("inspection", inspection_file(tmp_path)).rows + QL.read_log("returns", returns_file(tmp_path)).rows \
        + QL.read_log("mrb", mrb_file(tmp_path)).rows
    kept = " ".join(str(v) for r in rows for v in vars(r).values())
    for word in ("VENDOR", "INSPECTOR", "CUSTOMER", "555", "call them back"):
        assert word not in kept


def test_a_return_counts_only_when_it_came_back_for_a_problem_with_the_unit(tmp_path):
    read = QL.read_log("returns", returns_file(tmp_path))
    by_ref = {r.ref: r for r in read.rows}
    assert len(read.rows) == 5 and read.blank_rows == 1            # the template line is not a return
    assert by_ref["9"].counted and by_ref["9"].lost == 4 and by_ref["9"].model == "9001"
    assert by_ref["10"].why_not == QL.NEVER_RECEIVED               # James: never received, never counted
    assert by_ref["11"].why_not == QL.PAPERWORK and by_ref["11"].model == "9002"
    assert by_ref["12"].why_not == QL.CUSTOMER_SIDE
    assert by_ref["13"].why_not == QL.UNDECIDED
    assert [r.ref for r in read.rows if r.counted] == ["9"]


def test_the_turnback_log_reads_below_its_title_and_skips_week_lines(tmp_path):
    read = QL.read_log("turnback", turnback_file(tmp_path))
    assert [r.ref for r in read.rows] == ["201", "202"] and read.blank_rows == 1
    first, second = read.rows
    assert (first.checked, first.lost, first.category, first.cause) == (60, 10, "Blue", "50 HIGH")
    assert second.model == "2475-8"                                # "2475-8/-10": the model before the slash
    assert all(r.station == "turnback" for r in read.rows)


def test_the_mrb_log_reads_its_heading_on_row_four(tmp_path):
    read = QL.read_log("mrb", mrb_file(tmp_path))
    assert [(r.ref, r.model, r.lost, r.disposition) for r in read.rows] == [
        ("101", "9001-1", 6, "Scrap"), ("104", "9002", 3, "Rework")]
    assert read.rows[0].cause == "Resistance out of tolerance"


def test_a_file_that_is_not_the_log_says_which_headings_it_lacks(tmp_path):
    path = mrb_file(tmp_path)
    with pytest.raises(QL.LogFormatError, match="ir_number"):
        QL.read_log("inspection", path)
    text = tmp_path / "notes.txt"
    text.write_text("hello")
    with pytest.raises(QL.LogFormatError, match="not an Excel workbook"):
        QL.read_log("mrb", str(text))


# ---- where the file is ------------------------------------------------------------------------------
def test_a_newer_numbered_copy_beside_the_file_is_found(tmp_path):
    for n in ("v8", "v9", "v10"):
        (tmp_path / f"Consolidated_Reports_{n}.xlsx").write_bytes(b"x")
    (tmp_path / "Other_Report_v99.xlsx").write_bytes(b"x")
    (tmp_path / "Consolidated_Reports_v12.csv").write_bytes(b"x")
    assert QL.newer_copy(str(tmp_path / "Consolidated_Reports_v9.xlsx")) == str(tmp_path / "Consolidated_Reports_v10.xlsx")
    assert QL.newer_copy(str(tmp_path / "Consolidated_Reports_v10.xlsx")) is None
    assert QL.newer_copy(str(tmp_path / "MRB_Disposition_Log.xlsx")) is None
    assert QL.newer_copy(str(tmp_path / "gone" / "Consolidated_Reports_v1.xlsx")) is None


# ---- into the database, and back -------------------------------------------------------------------
@pytest.fixture
def db(tmp_path):
    from laser_trim_analyzer.database.manager import DatabaseManager
    d = DatabaseManager(tmp_path / "scratch.db")
    yield d
    d.close()


def test_a_log_is_read_once_and_again_only_when_it_changes(tmp_path, db):
    path = inspection_file(tmp_path)
    line = QL.read_into(db, "inspection", path)
    assert line.startswith("Inspection reports: 8 rows read, 5 counted")
    assert "3 left out" in line and "no inspected quantity" in line
    rec = db.quality_log_files()["inspection"]
    assert (rec["path"], rec["rows"], rec["counted"], rec["error"]) == (path, 8, 5, None)
    assert QL.read_into(db, "inspection", path).startswith("Inspection reports: unchanged since")
    inspection_file(tmp_path, rows=[[301, D(2026, 3, 9), "Element Plate", "9004", "9004", None, 10, 1, "None",
                                     None, None, None]])
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert QL.read_into(db, "inspection", path).startswith("Inspection reports: 1 rows read, 1 counted")
    assert db.quality_log_files()["inspection"]["rows"] == 1   # replaced, not added to


def test_a_log_that_cannot_be_read_keeps_what_was_read_and_says_why(tmp_path, db):
    path = inspection_file(tmp_path)
    QL.read_into(db, "inspection", path)
    os.remove(path)
    line = QL.read_into(db, "inspection", path)
    assert "cannot be opened" in line and "not there" in line and "What was read before stays" in line
    rec = db.quality_log_files()["inspection"]
    assert rec["rows"] == 8 and "not there" in rec["error"]
    assert "Could not be read" in QL.state_line("inspection", path, rec, None)
    assert "8 rows" in QL.state_line("inspection", path, rec, None)


def test_losses_count_stations_from_counted_rows_in_the_period(tmp_path, db):
    QL.read_into(db, "inspection", inspection_file(tmp_path))
    QL.read_into(db, "returns", returns_file(tmp_path))
    QL.read_into(db, "turnback", turnback_file(tmp_path))
    QL.read_into(db, "mrb", mrb_file(tmp_path))
    loss = db.quality_losses(D(2026, 1, 1), D(2027, 1, 1))
    assert loss["plate"] == {"9001-1": [40, 100]}
    assert loss["subassembly"] == {"9002": [1, 20]}
    assert loss["final_inspection"] == {"9002": [3, 30]}           # the 9003 rows were not counted
    assert loss["returns"] == {"9001": [4, 0]}                     # only the return for a unit problem
    assert "turnback" not in loss and "mrb" not in loss            # details, not stations
    assert db.quality_losses(D(2026, 3, 3), D(2026, 3, 5))["machined"] == {"9001-1": [5, 50]}
    assert "plate" not in db.quality_losses(D(2026, 3, 3), D(2026, 3, 5))
    why = db.quality_return_reasons(D(2026, 1, 1), D(2027, 1, 1))
    assert why == {None: 4, QL.NEVER_RECEIVED: 7, QL.PAPERWORK: 2, QL.CUSTOMER_SIDE: 3, QL.UNDECIDED: 1}
    rows = db.quality_rows_for_model("9001-1")
    assert {(r["log"], r["ref"]) for r in rows} == {("inspection", "101"), ("inspection", "102"),
                                                    ("turnback", "201"), ("mrb", "101"), ("returns", "10")}
    assert rows[0]["day"] >= rows[-1]["day"]                       # newest first
    assert db.forget_quality_log("mrb") == 2 and "mrb" not in db.quality_log_files()


def test_the_settings_remember_one_file_per_log(tmp_path, monkeypatch):
    from laser_trim_analyzer.config import Config
    cfg = Config()
    cfg.quality_logs.paths["returns"] = r"\\server\share\Quality\RMA Spreadsheet - Report.xlsx"
    cfg.quality_logs.paths["nonsense"] = "x"
    path = tmp_path / "config.yaml"
    cfg.save(path)
    back = Config.load(path)
    assert back.quality_logs.paths == {"returns": r"\\server\share\Quality\RMA Spreadsheet - Report.xlsx"}


def test_a_read_time_is_shown_in_local_time_not_utc():
    from datetime import timezone
    rec = {"path": "x.xlsx", "size": 1, "mtime": 1.0, "rows": 2, "counted": 2, "left_out": {},
           "read_at": datetime(2026, 1, 1, 12, 0), "error": None, "error_at": None}   # stored as UTC
    local = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc).astimezone()
    assert f"Read {local.day} {local:%b %Y %H:%M}:" in QL.state_line("inspection", "x.xlsx", rec, (1, 1.0))


def test_rows_with_no_model_still_count_in_the_station_totals(tmp_path, db):
    path = inspection_file(tmp_path, rows=[
        [1, D(2026, 3, 2), "Final Inspection", None, None, None, 10, 2, "None", None, None, None],
        [2, D(2026, 3, 2), "Final Inspection", "9001", "9001", None, 5, 1, "None", None, None, None]])
    QL.read_into(db, "inspection", path)
    assert db.quality_losses(None, None)["final_inspection"] == {None: [2, 10], "9001": [1, 5]}


def test_a_sheet_that_misstates_its_own_size_is_still_read_whole(tmp_path):
    """Some programs write a size tag that says "A1" whatever the sheet holds, and a read-only
    openpyxl read trusts it. The reader reads to the end of the sheet (review, 2026-12-17)."""
    import re
    import zipfile
    from pathlib import Path
    from laser_trim_analyzer.core import quality_logs as QL
    good = Path(inspection_file(tmp_path))
    bad = tmp_path / "Inspection_Reports_v4.xlsx"
    with zipfile.ZipFile(good) as zin, zipfile.ZipFile(bad, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.startswith("xl/worksheets/"):
                data = re.sub(rb'<dimension ref="[^"]*"', b'<dimension ref="A1"', data)
            zout.writestr(item, data)
    assert b'<dimension ref="A1"' in zipfile.ZipFile(bad).read("xl/worksheets/sheet2.xml")
    assert len(QL.read_log("inspection", str(bad)).rows) == len(QL.read_log("inspection", str(good)).rows) == 8


def test_a_returns_list_without_the_columns_that_decide_a_return_is_refused_by_name(tmp_path):
    """The received date, the defect category and the root cause decide whether a return counts.
    Without one, every return would quietly become never-received, or a unit problem: the file is
    refused instead, and the message names the headings (review, 2026-12-17)."""
    from laser_trim_analyzer.core import quality_logs as QL
    row = [9, D(2026, 4, 1), D(2026, 4, 9), None, "Closed", None, 9001, 4, "Linearity Issue", "Assembly"]
    for drop in ("Receiv'd Date", "Defect Category", "Root cause Category"):
        i = RMA_HEAD.index(drop)
        path = _book(tmp_path / f"RMA {i}.xlsx", "RMA List", 1, RMA_HEAD[:i] + RMA_HEAD[i + 1:], [row[:i] + row[i + 1:]])
        with pytest.raises(QL.LogFormatError) as err:
            QL.read_log("returns", path)
        said = str(err.value)
        assert "has no sheet with the Returns (RMA list) headings" in said and "received date" in said, said
