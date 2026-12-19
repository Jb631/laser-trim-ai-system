"""A row past the sheet's own point count is not a sweep point (laser 2 and laser 3).

A laser 2 (DLTS) sweep sheet says how many linearity points it holds: `#ofLinPoints`, beside the
sheet's other settings in columns A and B. On most files the sweep has exactly that many rows. On
some the machine writes one to six MORE rows after it -- the wiper has run off the end of the
element: a theory above the test voltage, a read voltage that has fallen back (to 4.6 V at a
theory of 10.06 V on one model; to the first row's 0.0004 V on another). They carry limits, so
the app graded them, and units failed on a point that is not on the element.

Measured on every laser 2/3 sheet on the development machine (2026-12-18, 14,478 sheets with a
count): 14,275 end at their count, 200 run 1, 2, 3 or 6 rows past it, and 3 run 54 or 170 past it
-- sheets written at one resolution in a file saved at another, where the count is simply not
that sheet's. So: up to `MAX_ROWS_PAST_COUNT` rows past the count are dropped; more than that,
or no count at all (older files), and the sheet is read exactly as before.

What this does NOT touch, pinned below: the sheet's own LAST COUNTED point. On some models it
sits a fraction of a step past the measured length, with a theory above the test voltage, and
units fail on it too -- but the machine counts it as a linearity point, and whether to grade it
is the owner's ruling, not a parsing matter.

James, 2026-12-18, asked whether rows past the end of the sweep should stop being graded:
"i think yes".  Every workbook here is invented and built under tmp_path.
"""
import logging
import math

import pandas as pd
import pytest

from laser_trim_analyzer.core import trim_passes as tp
from laser_trim_analyzer.core.models import SystemType
from laser_trim_analyzer.core.parser import ExcelParser

# Laser 2 sweep sheet (utils.constants.SYSTEM_A_COLUMNS, 0-based): D measured volts, E index,
# F theory volts, G error, H position, I upper limit, J lower limit, K the station's pass/fail.
_MEAS, _INDEX, _THEORY, _ERROR, _POSITION, _UPPER, _LOWER, _FLAG = 3, 4, 5, 6, 7, 8, 9, 10
_HEADINGS = {_MEAS: "Meas Volts", _INDEX: "Index", _THEORY: "Theory Volts", _ERROR: "Lin Error",
             _POSITION: "Position", _UPPER: "Upper Lin Lim", _LOWER: "Lower Lin Lim",
             _FLAG: "pass/fail?"}

_COUNT = 41              # the sweep: 41 points, 2 degrees apart, -40 .. +40
_STEP = 2.0
_LENGTH = 80.0
_TEST_VOLTS = 10.0
_BAND = 0.05


def _theory(i: int, length: float = _LENGTH) -> float:
    return _TEST_VOLTS * (i * _STEP) / length


def _measured(i: int) -> float:
    """A real, slightly noisy reading for a point on the element."""
    return _theory(i) + 0.012 * math.sin(i / 4.0)


def _sweep_sheet(ws, *, rows=_COUNT, count=_COUNT, past=(), length=_LENGTH, step=_STEP,
                 label="#ofLinPoints"):
    """One sweep sheet. `rows` on-element points, then one row per (measured, theory) in `past`.
    `count` is what the sheet says in `#ofLinPoints` (None: the label is not there at all)."""
    for col, text in _HEADINGS.items():
        ws.cell(row=1, column=col + 1, value=text)
    settings = {8: ("length value", length), 9: ("meas value", length), 10: ("resistance", 5000.0),
                13: ("test volts", _TEST_VOLTS)}
    if count is not None:
        settings[14] = (label, count)
    for row, (name, value) in settings.items():
        ws.cell(row=row, column=1, value=name)
        ws.cell(row=row, column=2, value=value)

    def write(i, measured, theory):
        row = i + 2
        ws.cell(row=row, column=_MEAS + 1, value=measured)
        ws.cell(row=row, column=_INDEX + 1, value=i)
        ws.cell(row=row, column=_THEORY + 1, value=theory)
        ws.cell(row=row, column=_ERROR + 1, value=measured - theory)
        ws.cell(row=row, column=_POSITION + 1, value=-length / 2.0 + i * step)
        ws.cell(row=row, column=_UPPER + 1, value=_BAND)
        ws.cell(row=row, column=_LOWER + 1, value=-_BAND)
        if abs(measured - theory) > _BAND:
            ws.cell(row=row, column=_FLAG + 1, value=measured - theory)   # the station flags it too

    for i in range(rows):
        write(i, _TEST_VOLTS * (i * step) / length + 0.012 * math.sin(i / 4.0),
              _TEST_VOLTS * (i * step) / length)
    for j, (measured, theory) in enumerate(past):
        write(rows + j, measured, theory)


# What the machine writes after the sweep: off the end, the voltage has fallen back.
OFF_THE_END = (4.57, 10.0625)


def _workbook(tmp_path, **final):
    """`SEC1 TRK1 0` (before the cut) and `SEC1 TRK1 1 TRM1` (the final sweep, built from `final`).
    `before` (a dict) overrides the first sheet's own arguments."""
    from openpyxl import Workbook
    before = final.pop("before", {})
    name_of_file = final.pop("filename", "9999_7_TEST DATA_1-2-2026_9-00 AM.xlsx")
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "SEC1 TRK1 0"
    _sweep_sheet(ws0, **before)
    _sweep_sheet(wb.create_sheet("SEC1 TRK1 1 TRM1"), **final)
    # The setup the machine was run with. Its number of linearity positions is the length plus
    # one at this step, so it carries a fraction; the sheets' own #ofLinPoints is its whole part.
    setup = wb.create_sheet("Track Parameters")
    for row, (name, value) in enumerate([("Track Parameters", "SEC1-TRK1"), ("Length Theoretical", _LENGTH),
                                         ("Starting Position", -_LENGTH / 2),
                                         ("# of Lin Positions", (final.get("count") or _COUNT) + 0.235)], start=1):
        setup.cell(row=row, column=1, value=name)
        setup.cell(row=row, column=2, value=value)
    path = tmp_path / name_of_file
    wb.save(path)
    return path


def _track(path):
    result = ExcelParser().parse_file(path)
    assert result["metadata"].system == SystemType.A, "the fixture must read as a laser 2 file"
    assert len(result["tracks"]) == 1
    return result["tracks"][0]


# --------------------------------------------------------------------------
# the defect
# --------------------------------------------------------------------------

def test_the_fixture_reads_as_a_whole_sweep_when_nothing_is_past_the_count(tmp_path):
    track = _track(_workbook(tmp_path))
    assert len(track["positions"]) == _COUNT
    assert track["positions"][0] == pytest.approx(-40.0) and track["positions"][-1] == pytest.approx(40.0)
    assert max(abs(e) for e in track["errors"]) < _BAND


@pytest.mark.parametrize("extra", [1, 2, 6, 8])
def test_rows_past_the_sheets_own_point_count_are_not_sweep_points(tmp_path, extra):
    track = _track(_workbook(tmp_path, past=[OFF_THE_END] * extra))

    assert len(track["positions"]) == _COUNT, (
        f"the sheet says {_COUNT} linearity points; {extra} more row(s) after them are not on "
        f"the element (got {len(track['positions'])})")
    assert track["positions"][-1] == pytest.approx(40.0)
    for key in ("errors", "upper_limits", "lower_limits", "theory_volts"):
        assert len(track[key]) == _COUNT, f"{key} must end with the sweep (got {len(track[key])})"
    assert max(abs(e) for e in track["errors"]) < _BAND, (
        "the -5.5 V 'error' of a row past the sweep must not reach the app")


def test_a_unit_that_was_out_only_on_a_row_past_the_sweep_grades_as_passing(tmp_path):
    """What it was costing: one point, not on the element, failing the unit."""
    from laser_trim_analyzer.core.analyzer import Analyzer
    track = _track(_workbook(tmp_path, past=[OFF_THE_END]))
    analyzer = Analyzer()
    offset = analyzer._calculate_optimal_offset(track["errors"], track["upper_limits"], track["lower_limits"])
    shifted = [e + offset for e in track["errors"]]
    assert analyzer._count_fail_points(shifted, track["upper_limits"], track["lower_limits"]) == 0


def test_the_sweep_before_the_cut_ends_at_its_count_too(tmp_path):
    track = _track(_workbook(tmp_path, before={"past": [OFF_THE_END, OFF_THE_END]}))
    assert len(track["untrimmed_positions"]) == _COUNT
    assert len(track["untrimmed_errors"]) == _COUNT
    assert max(abs(e) for e in track["untrimmed_errors"]) < _BAND


def test_each_laser_pass_ends_at_its_count_and_says_nothing_about_overflow(tmp_path, caplog):
    """`trim_passes._aligned` warns LOUDLY when a column outruns the positions -- rows dropped
    on purpose must not set that off on every such file."""
    with caplog.at_level(logging.WARNING):
        track = _track(_workbook(tmp_path, past=[OFF_THE_END, OFF_THE_END]))
    passes = track.get("trim_passes") or []
    assert passes, "the final sweep is also laser pass 1"
    for p in passes:
        assert len(p["positions"]) == _COUNT
        assert len(p["errors"]) == _COUNT and len(p["upper_limits"]) == _COUNT
        assert max(abs(e) for e in p["errors"] if e is not None) < _BAND
    assert not [r for r in caplog.records if "dropping the last" in r.getMessage()]


def test_the_settings_beside_a_short_sweep_are_still_read(tmp_path):
    """The settings (length, test volts) sit in columns A and B on rows 8-14. On a 10-point sweep
    they are BELOW the last sweep row, and cutting the sheet there must not lose them."""
    short = dict(rows=10, count=10, step=8.0)          # 10 points over 72 of the 80 degrees
    track = _track(_workbook(tmp_path, past=[OFF_THE_END], before=dict(short), **short))
    assert len(track["positions"]) == 10
    assert max(track["theory_volts"]) == pytest.approx(9.0)
    assert track["unit_length"] == pytest.approx(_LENGTH)
    assert track["test_volts"] == pytest.approx(_TEST_VOLTS), (
        "test volts is cell B13; losing it falls back to the largest theory value (9.0)")


def test_it_is_said_once_at_info_with_the_file_and_how_many(tmp_path, caplog):
    path = _workbook(tmp_path, past=[OFF_THE_END, OFF_THE_END])
    with caplog.at_level(logging.INFO, logger="laser_trim_analyzer.core.parser"):
        _track(path)
    hits = [r for r in caplog.records
            if "past the sheet's point count" in r.getMessage() and path.name in r.getMessage()
            and "SEC1 TRK1 1 TRM1" in r.getMessage()]
    assert len(hits) == 1 and hits[0].levelno == logging.INFO
    assert "2 row" in hits[0].getMessage()


# --------------------------------------------------------------------------
# what must NOT move
# --------------------------------------------------------------------------

def test_a_sheet_with_no_point_count_is_read_as_before(tmp_path):
    """Older files have no `#ofLinPoints`. No count, no claim."""
    track = _track(_workbook(tmp_path, past=[OFF_THE_END], count=None))
    assert len(track["positions"]) == _COUNT + 1


def test_a_count_that_is_not_this_sheets_is_left_alone(tmp_path):
    """A sheet swept at twice the resolution in a file saved at the coarser one: 81 real rows
    under a count of 41. Forty rows past the count are a sweep, not the end of one."""
    track = _track(_workbook(tmp_path, rows=81, count=41, step=1.0))
    assert len(track["positions"]) == 81
    assert track["positions"][-1] == pytest.approx(40.0)


def test_nine_rows_past_the_count_is_already_too_many_to_be_the_end_of_a_sweep(tmp_path):
    track = _track(_workbook(tmp_path, past=[OFF_THE_END] * (tp.MAX_ROWS_PAST_COUNT + 1)))
    assert len(track["positions"]) == _COUNT + tp.MAX_ROWS_PAST_COUNT + 1


def test_a_count_larger_than_the_sweep_changes_nothing(tmp_path):
    track = _track(_workbook(tmp_path, count=_COUNT + 20))
    assert len(track["positions"]) == _COUNT


def test_the_last_counted_point_is_kept_even_past_the_measured_length(tmp_path):
    """NOT this rule. The sheet counts 41 points over 80 degrees, but this unit's length was set
    to 79.2: its last counted point sits 0.4 degrees past the end, with a theory of 10.10 V on a
    10 V supply. The machine counts it and grades it, and so does the app until the owner rules."""
    track = _track(_workbook(tmp_path, length=79.2))
    assert len(track["positions"]) == _COUNT
    assert track["positions"][-1] > 79.2 / 2
    assert track["theory_volts"][-1] > _TEST_VOLTS


# --------------------------------------------------------------------------
# the rule on its own
# --------------------------------------------------------------------------

def _frame(count, label="#ofLinPoints", at_row=13):
    cells = [[None, None] for _ in range(30)]
    cells[7] = ["length value", 80.0]
    if label is not None:
        cells[at_row] = [label, count]
    return pd.DataFrame(cells)


@pytest.mark.parametrize("rows, expected", [(41, 41), (42, 41), (43, 41), (49, 41), (50, 50), (211, 211), (40, 40), (12, 12)])
def test_rows_in_sweep(rows, expected):
    assert tp.rows_in_sweep(_frame(41), rows) == expected


@pytest.mark.parametrize("count", [41.0, "41", " 41 "])
def test_the_count_may_be_a_float_or_text(count):
    assert tp.rows_in_sweep(_frame(count), 43) == 41


@pytest.mark.parametrize("label", ["#ofLinPoints", "#OfLinPoints", "# of Lin Points", " #ofLinPoints "])
def test_the_label_is_matched_whatever_its_spacing_and_case(label):
    assert tp.rows_in_sweep(_frame(41, label=label), 42) == 41


@pytest.mark.parametrize("count", [None, float("nan"), "n/a", 0, -3, 41.5, True])
def test_a_count_that_is_not_a_whole_positive_number_claims_nothing(count):
    assert tp.rows_in_sweep(_frame(count), 43) == 43


def test_no_label_claims_nothing():
    assert tp.rows_in_sweep(_frame(41, label=None), 43) == 43
    assert tp.rows_in_sweep(pd.DataFrame(), 43) == 43
    assert tp.rows_in_sweep(pd.DataFrame({0: ["#ofLinPoints"]}), 43) == 43      # no column B


def test_the_label_is_only_looked_for_among_the_settings():
    """Row 200 of column A is data, not a setting."""
    assert tp.rows_in_sweep(_frame(41, at_row=29).reindex(range(300)), 43) == 41
    far = pd.DataFrame([[None, None]] * 200 + [["#ofLinPoints", 41]])
    assert tp.rows_in_sweep(far, 43) == 43
