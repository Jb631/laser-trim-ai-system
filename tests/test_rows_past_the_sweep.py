"""A point past the angle or past the test voltage is not a sweep point (laser 2 and laser 3).

James, 2026-12-18: "i would only drop points that are past the angle or 10v".

On a laser 2 (DLTS) sweep sheet the theory column IS the angle in volts: 0 V at its start, the
sheet's `test volts` (cell B13) at its end. A row whose theory is ABOVE the test voltage lies
past the end of the unit's angle -- the unit cannot put that voltage out, so its "error" is the
distance to a place it was never meant to reach. Such rows carry limits, so the app graded them:
on the work database of 11 Dec 2026, 4,863 laser 2/3 tracks in 90 models hold one to seven of
them, always the last rows of the sweep, and 1,283 stored FAILs pass without them.

Two kinds of row are the same thing by this rule and are both dropped:
  * rows the machine writes after its own `#ofLinPoints` (8492: 4.57 V read at a theory of
    10.06 V);
  * the sheet's own LAST COUNTED point, when the unit's length was set a little short of the
    sweep (8863: 44 points over 43 degrees, length 42.831 -- the last theory is 10.04 V).

And one kind is NOT, which the first version of this fix (cut at `#ofLinPoints`, 767edd1) got
wrong: a row past the sheet's count that is still INSIDE the angle (7281: the 58th row of a
sheet that says 57, at 9.99 V, a good reading with limits). Only the theory decides.

A last point within 0.0001 V of a 10 V test voltage (it reads 10.0000 on the sheet; 2,189 stored
tracks) is the end of the angle itself and stays. More than `MAX_ROWS_PAST_ANGLE` rows past the test voltage is a
sheet whose `test volts` does not describe its theory, and is left alone; so is a sheet that
states no test voltage.

Every workbook here is invented and built under tmp_path.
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
                 label="#ofLinPoints", test_volts=_TEST_VOLTS, volts_label="test volts"):
    """One sweep sheet. `rows` points 2 degrees apart from the start of the angle, then one row
    per (measured, theory) in `past`. `length` is the unit's angle: the theory reaches the test
    voltage there. `count` is what the sheet says in `#ofLinPoints`, `test_volts` what it says
    in B13 (None: that label is not there at all)."""
    for col, text in _HEADINGS.items():
        ws.cell(row=1, column=col + 1, value=text)
    settings = {8: ("length value", length), 9: ("meas value", length), 10: ("resistance", 5000.0)}
    if test_volts is not None:
        settings[13] = (volts_label, test_volts)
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

def test_a_whole_sweep_is_read_whole_and_its_last_point_at_the_test_voltage_stays(tmp_path):
    track = _track(_workbook(tmp_path))
    assert len(track["positions"]) == _COUNT
    assert track["positions"][0] == pytest.approx(-40.0) and track["positions"][-1] == pytest.approx(40.0)
    assert track["theory_volts"][-1] == pytest.approx(_TEST_VOLTS), "the end of the angle is a point of it"
    assert max(abs(e) for e in track["errors"]) < _BAND


@pytest.mark.parametrize("extra", [1, 2, 6, 8])
def test_rows_past_the_test_voltage_are_not_sweep_points(tmp_path, extra):
    track = _track(_workbook(tmp_path, past=[OFF_THE_END] * extra))

    assert len(track["positions"]) == _COUNT, (
        f"{extra} row(s) with a theory of 10.06 V on a 10 V supply are past the angle "
        f"(got {len(track['positions'])} points)")
    assert track["positions"][-1] == pytest.approx(40.0)
    for key in ("errors", "upper_limits", "lower_limits", "theory_volts"):
        assert len(track[key]) == _COUNT, f"{key} must end with the angle (got {len(track[key])})"
    assert max(abs(e) for e in track["errors"]) < _BAND, (
        "the -5.5 V 'error' of a row past the angle must not reach the app")


def test_a_unit_that_was_out_only_on_a_row_past_the_angle_grades_as_passing(tmp_path):
    """What it was costing: one point, not on the element, failing the unit."""
    from laser_trim_analyzer.core.analyzer import Analyzer
    track = _track(_workbook(tmp_path, past=[OFF_THE_END]))
    analyzer = Analyzer()
    offset = analyzer._calculate_optimal_offset(track["errors"], track["upper_limits"], track["lower_limits"])
    shifted = [e + offset for e in track["errors"]]
    assert analyzer._count_fail_points(shifted, track["upper_limits"], track["lower_limits"]) == 0


def test_the_last_counted_point_goes_too_when_the_units_angle_ends_before_it(tmp_path):
    """The sheet counts 41 points over 80 degrees, but this unit's length was set to 79.2: its
    last counted point sits 0.4 degrees past the end of its angle, at a theory of 10.10 V. The
    machine counts it; James's rule drops it (the first version of this fix kept it)."""
    track = _track(_workbook(tmp_path, length=79.2))
    assert len(track["positions"]) == _COUNT - 1
    assert track["theory_volts"][-1] < _TEST_VOLTS
    assert all(t <= _TEST_VOLTS for t in track["theory_volts"])


def test_the_sweep_before_the_cut_ends_with_the_angle_too(tmp_path):
    track = _track(_workbook(tmp_path, before={"past": [OFF_THE_END, OFF_THE_END]}))
    assert len(track["untrimmed_positions"]) == _COUNT
    assert len(track["untrimmed_errors"]) == _COUNT
    assert max(abs(e) for e in track["untrimmed_errors"]) < _BAND


def test_each_laser_pass_ends_with_the_angle_and_says_nothing_about_overflow(tmp_path, caplog):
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
            if "past the test voltage" in r.getMessage() and path.name in r.getMessage()
            and "SEC1 TRK1 1 TRM1" in r.getMessage()]
    assert len(hits) == 1 and hits[0].levelno == logging.INFO
    assert "2 row" in hits[0].getMessage()


# --------------------------------------------------------------------------
# what must NOT be dropped: "i would ONLY drop points that are past the angle or 10v"
# --------------------------------------------------------------------------

def test_a_row_past_the_sheets_count_but_inside_the_angle_is_a_sweep_point(tmp_path):
    """The sheet says 40 linearity points and holds 41, the last at exactly the test voltage --
    a real reading, with limits (7281, 8762, 8614). The count does not decide; the angle does."""
    track = _track(_workbook(tmp_path, count=_COUNT - 1))
    assert len(track["positions"]) == _COUNT
    assert track["positions"][-1] == pytest.approx(40.0)


def test_a_bad_reading_inside_the_angle_is_still_graded(tmp_path):
    """The last row reads 0 V at a theory of 9.5 V, one row past the sheet's count but well
    inside the angle (7065-1). It is not past the angle or the test voltage, so it stays, and
    the unit fails on it as before."""
    from laser_trim_analyzer.core.analyzer import Analyzer
    track = _track(_workbook(tmp_path, rows=38, count=38, past=[(0.0004, 9.5)]))
    assert len(track["positions"]) == 39
    assert track["errors"][-1] == pytest.approx(0.0004 - 9.5)
    analyzer = Analyzer()
    offset = analyzer._calculate_optimal_offset(track["errors"], track["upper_limits"], track["lower_limits"])
    shifted = [e + offset for e in track["errors"]]
    assert analyzer._count_fail_points(shifted, track["upper_limits"], track["lower_limits"]) > 0


@pytest.mark.parametrize("theory, kept", [(10.00003, True), (10.0000999, True), (10.0002, False), (10.001, False)])
def test_a_last_point_within_rounding_of_the_test_voltage_is_the_end_of_the_angle(tmp_path, theory, kept):
    """The last theory is a hair over the test voltage on 2,189 stored tracks (7458:
    10.000003 V). That is the end of the angle, not a point past it."""
    track = _track(_workbook(tmp_path, rows=_COUNT - 1, past=[(theory + 0.004, theory)]))
    assert len(track["positions"]) == (_COUNT if kept else _COUNT - 1)


def test_a_sheet_that_states_no_test_voltage_is_read_as_before(tmp_path):
    """No `test volts`, no claim: the parser falls back to the largest theory it sees, and
    nothing can be past that."""
    track = _track(_workbook(tmp_path, past=[OFF_THE_END], test_volts=None, before={"test_volts": None}))
    assert len(track["positions"]) == _COUNT + 1


def test_a_test_voltage_that_is_not_this_sheets_is_left_alone(tmp_path):
    """Nine rows over the test voltage is not the end of a sweep: the cell says 10 V and the
    theory says otherwise (a sheet swept to 12 V, say). Nothing is dropped."""
    past = [(_TEST_VOLTS + 0.25 * k, _TEST_VOLTS + 0.25 * k) for k in range(1, tp.MAX_ROWS_PAST_ANGLE + 2)]
    track = _track(_workbook(tmp_path, past=past))
    assert len(track["positions"]) == _COUNT + tp.MAX_ROWS_PAST_ANGLE + 1


def test_a_laser_1_sheet_is_never_touched(tmp_path):
    """Laser 1 (LTS) states no test voltage: the parser takes the largest theory as the test
    voltage, so nothing there can be past it. Pinned on the rule itself."""
    theory = [0.0, 2.5, 5.0, 7.5, 10.0, 10.3]
    assert tp.rows_in_angle(theory, None) == len(theory)
    assert tp.rows_in_angle(theory, max(theory)) == len(theory)


# --------------------------------------------------------------------------
# the rule on its own
# --------------------------------------------------------------------------

_SWEEP = [0.0, 2.5, 5.0, 7.5, 10.0]


@pytest.mark.parametrize("theory, expected", [
    (_SWEEP, 5),                                         # ends at the test voltage
    (_SWEEP + [10.06], 5),                               # one row past it
    (_SWEEP + [10.06, 10.12, 10.19], 5),
    (_SWEEP[:-1] + [10.04], 4),                          # the last counted point is the one past it
    (_SWEEP[:-1], 4),                                    # a sweep that stops short of the end
    (_SWEEP + [10.0], 6),                                # the end stop, read twice: not PAST 10 V
    (_SWEEP + [10.00003], 6),                            # rounding
    (_SWEEP + [10.0002], 5),
    ([0.0, 2.5, 10.4, 7.5, 10.0], 5),                    # an odd value mid-sweep is not the end of one
    (_SWEEP + [None, 10.06], 6),                         # only a row whose own theory says so
    ([0.0, 2.5, None, 7.5, 10.0], 5),                    # a blank inside the angle stays where it is
    (_SWEEP + [10.06] * 8, 5),
    (_SWEEP + [10.06] * 9, 14),                          # too many: the test voltage is not this sheet's
    ([], 0),
    ([None, None], 2),
])
def test_rows_in_angle(theory, expected):
    assert tp.rows_in_angle(theory, 10.0) == expected


def test_the_tolerance_is_a_share_of_the_test_voltage():
    assert tp.rows_in_angle([0.0, 2.5, 5.0, 5.00003], 5.0) == 4            # 6 parts per million over 5 V
    assert tp.rows_in_angle([0.0, 2.5, 5.0, 5.0001], 5.0) == 3             # 20 parts per million


@pytest.mark.parametrize("volts", [None, 0, -10.0, float("nan"), float("inf"), "ten", True])
def test_a_test_voltage_that_is_not_a_positive_number_claims_nothing(volts):
    assert tp.rows_in_angle(_SWEEP + [10.06], volts) == 6


def test_text_numbers_and_numpy_numbers_in_the_theory_column_are_read():
    import numpy as np
    assert tp.rows_in_angle([np.float64(0.0), np.float64(10.0), np.float64(10.06)], 10.0) == 2
    assert tp.rows_in_angle([0.0, 10.0, float("nan")], 10.0) == 3          # a blank last row: no theory, no claim


def _frame(volts, label="test volts", at_row=12):
    cells = [[None, None] for _ in range(30)]
    cells[7] = ["length value", 80.0]
    if label is not None:
        cells[at_row] = [label, volts]
    return pd.DataFrame(cells)


@pytest.mark.parametrize("volts, expected", [(10.0, 10.0), (10, 10.0), ("10", 10.0), (" 5.5 ", 5.5)])
def test_the_sheets_test_voltage(volts, expected):
    assert tp.sheet_test_volts(_frame(volts)) == pytest.approx(expected)


@pytest.mark.parametrize("label", ["test volts", "Test Volts", " test  volts ", "TESTVOLTS"])
def test_the_label_is_matched_whatever_its_spacing_and_case(label):
    assert tp.sheet_test_volts(_frame(10.0, label=label)) == pytest.approx(10.0)


@pytest.mark.parametrize("volts", [None, float("nan"), "n/a", 0, -3, True])
def test_a_test_voltage_cell_that_holds_no_positive_number_is_none(volts):
    assert tp.sheet_test_volts(_frame(volts)) is None


def test_no_label_is_none():
    assert tp.sheet_test_volts(_frame(10.0, label=None)) is None
    assert tp.sheet_test_volts(pd.DataFrame()) is None
    assert tp.sheet_test_volts(pd.DataFrame({0: ["test volts"]})) is None        # no column B


def test_the_label_is_only_looked_for_among_the_settings():
    """Row 200 of column A is data, not a setting."""
    assert tp.sheet_test_volts(_frame(10.0, at_row=29).reindex(range(300))) == pytest.approx(10.0)
    far = pd.DataFrame([[None, None]] * 200 + [["test volts", 10.0]])
    assert tp.sheet_test_volts(far) is None
