"""The best adjustment the rules allow is always found.

A model with an electrical-angle tolerance is graded with two adjustments at once: the best-fit
offset (always allowed) and a theory rotation `k` held inside the angle tolerance. The search for
that pair was a coarse grid followed by Nelder-Mead on a step function (a count of points out of
limits). It could stop on a plateau one point short of a pass -- even on a track a plain offset
passes. Measured on the work database (2026-12-18): 98 laser-trim tracks and 78 final-test tracks
were stored FAIL although an allowed adjustment puts every graded point inside its limits.

Whether such a pair exists is not a matter of search: with `k` fixed, the offsets that pass are
the interval [max(lower - error - theory*k), min(upper - error - theory*k)], and its width is a
concave function of `k`. `Analyzer._passing_offset_and_k` finds its maximum, so a pass that
exists is always found, and a track nothing can pass still fails.

Every number here is invented.
"""
import math

import pytest

from laser_trim_analyzer.core.analyzer import Analyzer

BAND = 0.02
K_BOUNDS = (-0.0112, 0.0110)        # what a symmetric angle tolerance of about 1.1 % allows

# A 19-point track a plain offset passes (the offsets that pass are 0.0025 V wide); the old
# search answered (offset 0, k -0.00245) and left one point out.
OFFSET_PASSES = [0.01971, 0.00814, 0.00409, -0.00314, -0.00305, -0.00123, 0.02182, 0.0105, 0.02661,
                 0.0344, -0.00086, 0.01987, 0.01926, 0.03268, -0.00093, 0.02535, 0.01097, 0.00366,
                 0.03425]
THEORY_19 = [0.0, 0.5556, 1.1111, 1.6667, 2.2222, 2.7778, 3.3333, 3.8889, 4.4444, 5.0, 5.5556,
             6.1111, 6.6667, 7.2222, 7.7778, 8.3333, 8.8889, 9.4444, 10.0]

# A 21-point track with a tilt: no offset alone passes it, an allowed rotation does (0.0029 V of
# room); the old search answered (offset 0.0288, k -0.00547) and left one point out.
NEEDS_THE_ANGLE = [-0.04058, -0.02358, -0.01626, -0.03173, -0.01485, -0.01727, -0.01814, -0.03103,
                   0.01033, -0.00218, 0.00955, -0.00027, 0.02403, 0.00433, 0.01248, 0.02444,
                   0.01717, 0.03155, 0.03455, 0.02232, 0.02417]
THEORY_21 = [0.5 * i for i in range(21)]


@pytest.fixture
def analyzer():
    return Analyzer.__new__(Analyzer)        # the search reads no state


def _limits(n):
    return [BAND] * n, [-BAND] * n


def _fail_points(analyzer, errors, theory, offset, k):
    upper, lower = _limits(len(errors))
    shifted = [e + t * k + offset for e, t in zip(errors, theory)]
    return analyzer._count_fail_points(shifted, upper, lower)


def _offset_only_room(errors):
    return min(BAND - e for e in errors) - max(-BAND - e for e in errors)


def test_the_first_fixture_is_what_it_says(analyzer):
    assert _offset_only_room(OFFSET_PASSES) > 0.002, "a plain offset must pass this track"


def test_the_second_fixture_is_what_it_says(analyzer):
    assert _offset_only_room(NEEDS_THE_ANGLE) < 0, "no offset alone may pass this track"


def test_a_track_a_plain_offset_passes_is_not_failed_by_the_joint_search(analyzer):
    upper, lower = _limits(19)
    offset, k = analyzer._optimize_offset_and_k(OFFSET_PASSES, upper, lower, THEORY_19, k_bounds=K_BOUNDS)
    assert _fail_points(analyzer, OFFSET_PASSES, THEORY_19, offset, k) == 0
    assert K_BOUNDS[0] <= k <= K_BOUNDS[1]


def test_a_pass_that_needs_the_angle_adjustment_is_found(analyzer):
    upper, lower = _limits(21)
    offset, k = analyzer._optimize_offset_and_k(NEEDS_THE_ANGLE, upper, lower, THEORY_21, k_bounds=K_BOUNDS)
    assert _fail_points(analyzer, NEEDS_THE_ANGLE, THEORY_21, offset, k) == 0
    assert k != 0.0 and K_BOUNDS[0] <= k <= K_BOUNDS[1]


def test_the_angle_adjustment_is_not_used_past_its_tolerance(analyzer):
    """The same tilted track with a quarter of the tolerance: nothing allowed passes it, so it
    still fails, and k stays inside what the tolerance allows."""
    upper, lower = _limits(21)
    tight = (K_BOUNDS[0] / 4, K_BOUNDS[1] / 4)
    offset, k = analyzer._optimize_offset_and_k(NEEDS_THE_ANGLE, upper, lower, THEORY_21, k_bounds=tight)
    assert tight[0] <= k <= tight[1]
    assert _fail_points(analyzer, NEEDS_THE_ANGLE, THEORY_21, offset, k) > 0


def test_a_track_nothing_can_pass_still_fails(analyzer):
    errors = list(OFFSET_PASSES)
    errors[9] += 0.05                       # one point 0.05 V further out than any band can take
    upper, lower = _limits(19)
    offset, k = analyzer._optimize_offset_and_k(errors, upper, lower, THEORY_19, k_bounds=K_BOUNDS)
    assert _fail_points(analyzer, errors, THEORY_19, offset, k) > 0
    assert analyzer._passing_offset_and_k(errors, upper, lower, THEORY_19, K_BOUNDS) is None


def test_the_exact_answer_passes_with_room_on_both_sides(analyzer):
    """It sits in the middle of the offsets that pass, not on an edge a rounding error could cross."""
    upper, lower = _limits(21)
    offset, k = analyzer._passing_offset_and_k(NEEDS_THE_ANGLE, upper, lower, THEORY_21, K_BOUNDS)
    shifted = [e + t * k + offset for e, t in zip(NEEDS_THE_ANGLE, THEORY_21)]
    assert max(shifted) < BAND - 0.001 and min(shifted) > -BAND + 0.001


def test_a_graded_point_with_no_reading_cannot_be_passed(analyzer):
    """`_count_fail_points` counts a blank reading at a graded point as a fail, so no adjustment
    passes such a track and the exact search must not say one does."""
    errors = list(OFFSET_PASSES)
    errors[4] = float("nan")
    upper, lower = _limits(19)
    assert analyzer._passing_offset_and_k(errors, upper, lower, THEORY_19, K_BOUNDS) is None


def test_an_excluded_or_unlimited_point_does_not_count(analyzer):
    errors = list(OFFSET_PASSES)
    errors[9] += 0.05                       # far out ...
    errors[3] = float("nan")                # ... and a blank reading
    upper, lower = _limits(19)
    upper[3] = lower[3] = None              # the blank has no limits: not graded
    found = analyzer._passing_offset_and_k(errors, upper, lower, THEORY_19, K_BOUNDS, exclude_indices={9})
    assert found is not None
    offset, k = found
    shifted = [e + t * k + offset for e, t in zip(errors, THEORY_19)]
    assert analyzer._count_fail_points(shifted, upper, lower, {9}) == 0


def test_a_pass_the_search_already_found_is_left_exactly_as_it_was(analyzer, monkeypatch):
    """Stored figures of tracks that already pass must not move: the exact search runs only when
    the old one left a point out."""
    def never(*_a, **_k):
        raise AssertionError("the exact search ran on a track the old search already passed")
    monkeypatch.setattr(Analyzer, "_passing_offset_and_k", never)
    errors = [0.004 * math.sin(i / 3.0) for i in range(21)]
    upper, lower = _limits(21)
    offset, k = analyzer._optimize_offset_and_k(errors, upper, lower, THEORY_21, k_bounds=K_BOUNDS)
    assert _fail_points(analyzer, errors, THEORY_21, offset, k) == 0


def test_a_whole_track_graded_with_an_angle_tolerance_passes(analyzer):
    """End to end through the grading itself."""
    upper, lower = _limits(19)
    offset, k, _err, passed, fail_points, _raw, _raw_fail = analyzer._calculate_linearity(
        [float(i) for i in range(19)], OFFSET_PASSES, upper, lower, BAND,
        angle_spec=340.0, angle_tol=3.8, angle_tol_type="symmetric", theory_volts=THEORY_19)
    assert passed is True and fail_points == 0
