"""Interpolation: linear, nearest, Lagrange, Newton and cubic spline, hand-derived values."""

from collections.abc import Callable
import contextlib

import numpy as np
from numpy.typing import ArrayLike
import pytest

from puremaths.numerical import interpolation
from puremaths.numerical.interpolation import (
    cubic_spline,
    lagrange_interpolation,
    linear_interpolation,
    nearest_interpolation,
    newton_divided_differences,
    newton_interpolation,
)


LIST_X_KINK = [0.0, 1.0, 3.0]
LIST_Y_KINK = [0.0, 2.0, 2.0]
LIST_X_SQUARE = [0.0, 1.0, 2.0]
LIST_Y_SQUARE = [0.0, 1.0, 4.0]
LIST_X_TENT = [0.0, 1.0, 2.0]
LIST_Y_TENT = [0.0, 1.0, 0.0]


@pytest.mark.parametrize(
    ("float_x", "float_expected"),
    [(0.5, 1.0), (2.0, 2.0), (1.0, 2.0)],
    ids=["mid", "flat", "knot"],
)
def test_linear_interpolation_inside_range_matches_chord(
    *, float_x: float, float_expected: float
) -> None:
    """Values between knots lie on the chord joining the neighbouring knots.

    Parameters
    ----------
    float_x : float
        Query point.
    float_expected : float
        Hand-computed chord value.
    """
    assert linear_interpolation(
        LIST_X_KINK, arr_y=LIST_Y_KINK, arr_x_new=float_x
    ) == pytest.approx(float_expected)


def test_linear_interpolation_extrapolate_extends_first_segment() -> None:
    """The ``extrapolate`` policy continues the first segment (slope 2) to the left."""
    arr_out = linear_interpolation(
        LIST_X_KINK, arr_y=LIST_Y_KINK, arr_x_new=-1.0, str_extrapolation="extrapolate"
    )
    assert arr_out == pytest.approx(-2.0)


def test_linear_interpolation_clamp_holds_end_value() -> None:
    """The ``clamp`` policy returns the last ordinate beyond the last knot."""
    assert linear_interpolation(
        LIST_X_KINK, arr_y=LIST_Y_KINK, arr_x_new=5.0, str_extrapolation="clamp"
    ) == pytest.approx(2.0)


def test_linear_interpolation_outside_range_raises_by_default() -> None:
    """Extrapolation is never silent: the default policy raises."""
    with pytest.raises(ValueError, match="outside the knot range"):
        linear_interpolation(LIST_X_KINK, arr_y=LIST_Y_KINK, arr_x_new=5.0)


def test_linear_interpolation_unknown_policy_raises() -> None:
    """A misspelled policy is rejected rather than treated as a default."""
    with pytest.raises(ValueError, match="unknown extrapolation policy"):
        linear_interpolation(
            LIST_X_KINK,
            arr_y=LIST_Y_KINK,
            arr_x_new=0.5,
            str_extrapolation="silent",  # type: ignore[arg-type]
        )


def test_linear_interpolation_unsorted_knots_raise() -> None:
    """Abscissae must be strictly increasing."""
    with pytest.raises(ValueError, match="strictly increasing"):
        linear_interpolation([0.0, 2.0, 1.0], arr_y=[0.0, 1.0, 2.0], arr_x_new=0.5)


def test_linear_interpolation_length_mismatch_raises() -> None:
    """Abscissae and ordinates must have the same length."""
    with pytest.raises(ValueError, match="same length"):
        linear_interpolation([0.0, 1.0], arr_y=[0.0, 1.0, 2.0], arr_x_new=0.5)


def test_linear_interpolation_single_knot_raises() -> None:
    """At least two knots are needed."""
    with pytest.raises(ValueError, match="at least two knots"):
        linear_interpolation([0.0], arr_y=[1.0], arr_x_new=0.0, str_extrapolation="clamp")


def test_linear_interpolation_preserves_query_shape() -> None:
    """A 2-D query returns a 2-D result."""
    arr_query = np.array([[0.5, 1.0], [2.0, 3.0]])
    assert linear_interpolation(LIST_X_KINK, arr_y=LIST_Y_KINK, arr_x_new=arr_query).shape == (
        2,
        2,
    )


def test_linear_interpolation_reproduces_a_linear_function() -> None:
    """A line ``2x + 1`` sampled at uneven knots is recovered exactly between them."""
    assert linear_interpolation(
        [0.0, 0.3, 2.0], arr_y=[1.0, 1.6, 5.0], arr_x_new=1.7
    ) == pytest.approx(4.4)


@pytest.mark.parametrize(
    ("float_x", "float_expected"),
    [(0.5, 10.0), (0.6, 20.0), (1.9, 20.0), (2.1, 30.0)],
    ids=["tie-lower", "above-mid", "below-mid", "upper-knot"],
)
def test_nearest_interpolation_returns_nearest_knot_value(
    *, float_x: float, float_expected: float
) -> None:
    """The ordinate of the closest knot is returned, ties going to the lower one.

    Parameters
    ----------
    float_x : float
        Query point.
    float_expected : float
        Ordinate of the nearest knot.
    """
    assert nearest_interpolation(
        LIST_X_KINK, arr_y=[10.0, 20.0, 30.0], arr_x_new=float_x
    ) == pytest.approx(float_expected)


def test_nearest_interpolation_outside_range_raises_by_default() -> None:
    """The same explicit extrapolation policy applies to nearest."""
    with pytest.raises(ValueError, match="outside the knot range"):
        nearest_interpolation(LIST_X_KINK, arr_y=[10.0, 20.0, 30.0], arr_x_new=-0.1)


def test_lagrange_interpolation_recovers_parabola_outside_knots() -> None:
    """Three points of ``x^2`` determine it, so the value at 3 is 9."""
    assert lagrange_interpolation(
        LIST_X_SQUARE, arr_y=LIST_Y_SQUARE, arr_x_new=3.0
    ) == pytest.approx(9.0)


def test_lagrange_interpolation_accepts_unsorted_knots() -> None:
    """Order of the knots does not change the polynomial."""
    assert lagrange_interpolation(
        [2.0, 0.0, 1.0], arr_y=[4.0, 0.0, 1.0], arr_x_new=3.0
    ) == pytest.approx(9.0)


@pytest.mark.parametrize("float_knot", [0.0, 1.0, 2.0])
def test_lagrange_interpolation_passes_through_every_knot(*, float_knot: float) -> None:
    """The interpolant returns the given ordinate at each knot.

    Parameters
    ----------
    float_knot : float
        One of the abscissae.
    """
    float_y = dict(zip(LIST_X_SQUARE, LIST_Y_SQUARE, strict=True))[float_knot]
    assert lagrange_interpolation(
        LIST_X_SQUARE, arr_y=LIST_Y_SQUARE, arr_x_new=float_knot
    ) == pytest.approx(float_y)


def test_lagrange_interpolation_duplicate_knots_raise() -> None:
    """Repeated abscissae make the polynomial undefined."""
    with pytest.raises(ValueError, match="distinct"):
        lagrange_interpolation([0.0, 1.0, 1.0], arr_y=[0.0, 1.0, 2.0], arr_x_new=0.5)


def test_newton_divided_differences_match_hand_table() -> None:
    """Points of ``x^3`` at 1, 2, 3 give the coefficients 1, 7, 6."""
    arr_coef = newton_divided_differences([1.0, 2.0, 3.0], arr_y=[1.0, 8.0, 27.0])
    assert arr_coef.tolist() == pytest.approx([1.0, 7.0, 6.0])


def test_newton_interpolation_matches_lagrange() -> None:
    """Both forms are the same polynomial: the value at 3 is 9."""
    assert newton_interpolation(
        LIST_X_SQUARE, arr_y=LIST_Y_SQUARE, arr_x_new=3.0
    ) == pytest.approx(9.0)


def test_newton_interpolation_evaluates_many_points() -> None:
    """A vector of queries is evaluated pointwise on ``x^2``."""
    arr_out = newton_interpolation(LIST_X_SQUARE, arr_y=LIST_Y_SQUARE, arr_x_new=[-1.0, 0.5, 3.0])
    assert arr_out.tolist() == pytest.approx([1.0, 0.25, 9.0])


def test_cubic_spline_natural_matches_hand_solution() -> None:
    """Tent data give moments (0, -3, 0), so S(0.5) = 0.5 + 0.1875."""
    assert cubic_spline(LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=0.5) == pytest.approx(0.6875)


def test_cubic_spline_natural_second_derivative_at_knot_is_hand_moment() -> None:
    """The tent's middle knot carries the second derivative -3."""
    assert cubic_spline(
        LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=1.0, int_derivative=2
    ) == pytest.approx(-3.0)


def test_cubic_spline_natural_has_zero_curvature_at_the_ends() -> None:
    """The natural condition sets the second derivative to zero at both ends."""
    assert cubic_spline(
        LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=2.0, int_derivative=2
    ) == pytest.approx(0.0)


def test_cubic_spline_first_derivative_is_zero_at_symmetric_peak() -> None:
    """The symmetric tent has a flat peak at its middle knot."""
    assert cubic_spline(
        LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=1.0, int_derivative=1
    ) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("float_knot", [0.0, 1.0, 2.0, 4.0])
def test_cubic_spline_passes_through_every_knot(*, float_knot: float) -> None:
    """The spline returns the given ordinate at each knot.

    Parameters
    ----------
    float_knot : float
        One of the abscissae.
    """
    list_x, list_y = [0.0, 1.0, 2.0, 4.0], [1.0, 3.0, 2.0, 5.0]
    float_y = dict(zip(list_x, list_y, strict=True))[float_knot]
    assert cubic_spline(list_x, arr_y=list_y, arr_x_new=float_knot) == pytest.approx(float_y)


@pytest.mark.parametrize("int_derivative", [0, 1, 2])
def test_cubic_spline_is_c2_at_interior_knots(*, int_derivative: int) -> None:
    """Value, slope and curvature agree on both sides of an interior knot.

    Parameters
    ----------
    int_derivative : int
        Derivative order compared across the knot at x = 2.
    """
    list_x, list_y = [0.0, 1.0, 2.0, 4.0], [1.0, 3.0, 2.0, 5.0]
    arr_sides = cubic_spline(
        list_x, arr_y=list_y, arr_x_new=[2.0 - 1e-9, 2.0 + 1e-9], int_derivative=int_derivative
    )
    assert arr_sides[0] == pytest.approx(arr_sides[1], abs=1e-6)


def test_cubic_spline_natural_reproduces_a_linear_function() -> None:
    """Data on ``2x + 1`` give zero moments, so the spline is that line."""
    arr_out = cubic_spline([0.0, 0.3, 2.0, 3.0], arr_y=[1.0, 1.6, 5.0, 7.0], arr_x_new=1.7)
    assert arr_out == pytest.approx(4.4)


def test_cubic_spline_clamped_single_piece_is_smoothstep() -> None:
    """With zero end slopes on [0, 1] the cubic is ``3t^2 - 2t^3``; at 0.25 it is 0.15625."""
    arr_out = cubic_spline([0.0, 1.0], arr_y=[0.0, 1.0], arr_x_new=0.25, str_boundary="clamped")
    assert arr_out == pytest.approx(0.15625)


def test_cubic_spline_clamped_honours_end_slopes() -> None:
    """The first derivative at the right end equals the prescribed slope."""
    arr_out = cubic_spline(
        [0.0, 1.0, 2.0],
        arr_y=[0.0, 1.0, 0.0],
        arr_x_new=2.0,
        str_boundary="clamped",
        float_slope_start=0.5,
        float_slope_end=-1.0,
        int_derivative=1,
    )
    assert arr_out == pytest.approx(-1.0)


def test_cubic_spline_clamped_reproduces_a_linear_function() -> None:
    """Clamping to the true slope recovers ``2x + 1`` exactly."""
    arr_out = cubic_spline(
        [0.0, 0.3, 2.0],
        arr_y=[1.0, 1.6, 5.0],
        arr_x_new=1.7,
        str_boundary="clamped",
        float_slope_start=2.0,
        float_slope_end=2.0,
    )
    assert arr_out == pytest.approx(4.4)


def test_cubic_spline_two_knots_natural_is_the_chord() -> None:
    """Two knots leave no curvature to fit: the natural spline is the line."""
    assert cubic_spline([0.0, 2.0], arr_y=[1.0, 5.0], arr_x_new=0.5) == pytest.approx(2.0)


def test_cubic_spline_outside_range_raises_by_default() -> None:
    """Extrapolation is never silent for the spline either."""
    with pytest.raises(ValueError, match="outside the knot range"):
        cubic_spline(LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=2.5)


def test_cubic_spline_extrapolate_continues_the_last_cubic() -> None:
    """At x = 2.5 the end cubic gives -0.6875, where the last chord would give -0.5."""
    assert cubic_spline(
        LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=2.5, str_extrapolation="extrapolate"
    ) == pytest.approx(-0.6875)


def test_cubic_spline_unknown_boundary_raises() -> None:
    """Only ``natural`` and ``clamped`` are defined."""
    with pytest.raises(ValueError, match="unknown boundary"):
        cubic_spline(
            LIST_X_TENT,
            arr_y=LIST_Y_TENT,
            arr_x_new=0.5,
            str_boundary="periodic",  # type: ignore[arg-type]
        )


def test_cubic_spline_bad_derivative_order_raises() -> None:
    """Derivative orders above 2 are rejected."""
    with pytest.raises(ValueError, match="int_derivative"):
        cubic_spline(LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=0.5, int_derivative=3)


def test_linear_interpolation_scalar_clamp_holds_first_value() -> None:
    """A scalar query below the range returns the first ordinate under ``clamp``."""
    assert linear_interpolation(
        LIST_X_KINK, arr_y=LIST_Y_KINK, arr_x_new=-5.0, str_extrapolation="clamp"
    ) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("float_x", "float_expected"), [(-4.0, 10.0), (9.0, 30.0)], ids=["below", "above"]
)
@pytest.mark.parametrize("str_policy", ["clamp", "extrapolate"])
def test_nearest_interpolation_outside_range_returns_end_ordinate(
    *, str_policy: str, float_x: float, float_expected: float
) -> None:
    """Both non-raising policies return the nearest end ordinate.

    Parameters
    ----------
    str_policy : str
        Extrapolation policy.
    float_x : float
        Query outside the knot range.
    float_expected : float
        Ordinate of the nearest end knot.
    """
    assert nearest_interpolation(
        LIST_X_KINK,
        arr_y=[10.0, 20.0, 30.0],
        arr_x_new=float_x,
        str_extrapolation=str_policy,  # type: ignore[arg-type]
    ) == pytest.approx(float_expected)


@pytest.mark.parametrize("fn_method", [lagrange_interpolation, newton_interpolation])
def test_polynomial_forms_length_mismatch_raise(*, fn_method: Callable[..., object]) -> None:
    """Abscissae and ordinates must have the same length.

    Parameters
    ----------
    fn_method : Callable[..., object]
        A polynomial interpolation function.
    """
    with pytest.raises(ValueError, match="same length"):
        fn_method([0.0, 1.0], arr_y=[0.0, 1.0, 2.0], arr_x_new=0.5)


@pytest.mark.parametrize("fn_method", [lagrange_interpolation, newton_interpolation])
def test_polynomial_forms_single_knot_raise(*, fn_method: Callable[..., object]) -> None:
    """At least two knots are needed.

    Parameters
    ----------
    fn_method : Callable[..., object]
        A polynomial interpolation function.
    """
    with pytest.raises(ValueError, match="at least two knots"):
        fn_method([0.0], arr_y=[1.0], arr_x_new=0.0)


ARR_QUERY_2D = np.array([[0.5, 1.0], [1.5, 2.0]])


def test_nearest_interpolation_preserves_query_shape() -> None:
    """A 2-D query returns a 2-D result."""
    arr_out = nearest_interpolation(LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=ARR_QUERY_2D)
    assert arr_out.shape == (2, 2)


def test_cubic_spline_preserves_query_shape() -> None:
    """A 2-D query returns a 2-D result."""
    arr_out = cubic_spline(LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=ARR_QUERY_2D)
    assert arr_out.shape == (2, 2)


def test_lagrange_interpolation_preserves_query_shape() -> None:
    """A 2-D query returns a 2-D result."""
    arr_out = lagrange_interpolation(LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=ARR_QUERY_2D)
    assert arr_out.shape == (2, 2)


def test_newton_interpolation_preserves_query_shape() -> None:
    """A 2-D query returns a 2-D result."""
    arr_out = newton_interpolation(LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=ARR_QUERY_2D)
    assert arr_out.shape == (2, 2)


@pytest.mark.parametrize("int_derivative", [1, 2])
def test_cubic_spline_clamp_with_derivative_raises(*, int_derivative: int) -> None:
    """``clamp`` holds the end value, so asking for its derivative is rejected.

    Parameters
    ----------
    int_derivative : int
        Derivative order, above 0.
    """
    with pytest.raises(ValueError, match="clamp"):
        cubic_spline(
            LIST_X_TENT,
            arr_y=LIST_Y_TENT,
            arr_x_new=3.0,
            str_extrapolation="clamp",
            int_derivative=int_derivative,
        )


def test_cubic_spline_extrapolate_derivative_continues_the_last_cubic() -> None:
    """For the tent, S'(3) = 0: S'(2) = -1.5 plus the integral of S'' = 1.5 over [2, 3]."""
    assert cubic_spline(
        LIST_X_TENT,
        arr_y=LIST_Y_TENT,
        arr_x_new=3.0,
        str_extrapolation="extrapolate",
        int_derivative=1,
    ) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("float_bad", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_linear_interpolation_non_finite_query_raises(*, float_bad: float) -> None:
    """A NaN or infinite query is rejected, never returned as NaN.

    Parameters
    ----------
    float_bad : float
        Non-finite query.
    """
    with pytest.raises(ValueError, match="finite"):
        linear_interpolation(
            LIST_X_KINK, arr_y=LIST_Y_KINK, arr_x_new=float_bad, str_extrapolation="extrapolate"
        )


def test_linear_interpolation_nan_knot_raises() -> None:
    """A NaN abscissa is rejected instead of passing the ordering check."""
    with pytest.raises(ValueError, match="finite"):
        linear_interpolation([0.0, float("nan"), 2.0], arr_y=[0.0, 1.0, 2.0], arr_x_new=0.5)


def test_lagrange_interpolation_inf_ordinate_raises() -> None:
    """An infinite ordinate is rejected."""
    with pytest.raises(ValueError, match="finite"):
        lagrange_interpolation([0.0, 1.0], arr_y=[0.0, float("inf")], arr_x_new=0.5)


def test_linear_interpolation_complex_query_raises() -> None:
    """A complex query is rejected instead of silently losing its imaginary part."""
    with pytest.raises(TypeError, match="complex"):
        linear_interpolation(
            LIST_X_KINK, arr_y=LIST_Y_KINK, arr_x_new=np.array([complex(0.5, float("inf"))])
        )


def test_linear_interpolation_huge_interval_weight_does_not_overflow() -> None:
    """The midpoint of [-1e308, 1e308] is 0.5 even though the width overflows."""
    arr_out = linear_interpolation([-1e308, 1e308], arr_y=[0.0, 1.0], arr_x_new=0.0)
    assert arr_out == pytest.approx(0.5)


def test_linear_interpolation_final_knot_returns_stored_ordinate() -> None:
    """At the last knot the stored ordinate comes back exactly, not a rounded chord."""
    assert linear_interpolation([0.0, 1.0], arr_y=[1.0, 1e-17], arr_x_new=1.0) == 1e-17


def test_nearest_interpolation_picks_upper_knot_when_distances_round_equal() -> None:
    """Query 1 is closer to 1e16 than to -1e16 although both distances round to 1e16."""
    assert nearest_interpolation([-1e16, 1e16], arr_y=[0.0, 1.0], arr_x_new=1.0) == 1.0


def test_nearest_interpolation_tie_goes_to_lower_knot_on_opposite_sign_interval() -> None:
    """Query 0 is the exact midpoint of [-1e16, 1e16], so the lower knot wins."""
    assert nearest_interpolation([-1e16, 1e16], arr_y=[0.0, 1.0], arr_x_new=0.0) == 0.0


@pytest.mark.parametrize(
    "fn_method",
    [linear_interpolation, nearest_interpolation, lagrange_interpolation, newton_interpolation],
)
def test_scalar_query_returns_a_zero_dimensional_array(
    *, fn_method: Callable[..., object]
) -> None:
    """A scalar query yields a 0-D ndarray, as the signature promises.

    Parameters
    ----------
    fn_method : Callable[..., object]
        An interpolation function.
    """
    assert isinstance(fn_method([0.0, 1.0, 2.0], arr_y=[0.0, 1.0, 0.0], arr_x_new=0.5), np.ndarray)


def test_cubic_spline_scalar_query_returns_a_zero_dimensional_array() -> None:
    """A scalar query yields a 0-D ndarray."""
    assert isinstance(cubic_spline(LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=0.5), np.ndarray)


def test_lagrange_interpolation_tiny_knots_do_not_underflow() -> None:
    """The middle basis at a knot is 1 even when the products would underflow."""
    arr_out = lagrange_interpolation([-1e-200, 0.0, 1e-200], arr_y=[0.0, 1.0, 0.0], arr_x_new=0.0)
    assert arr_out == pytest.approx(1.0)


def test_newton_interpolation_huge_ordinates_do_not_overflow() -> None:
    """The slope 1e308 is representable, so the midpoint value is 0, not infinity."""
    arr_out = newton_interpolation([0.0, 2.0], arr_y=[-1e308, 1e308], arr_x_new=1.0)
    assert arr_out == pytest.approx(0.0)


class _ShiftingKnots:
    """Array-like whose conversion returns a different grid on every call."""

    int_calls = 0

    def __array__(  # noqa: PLR0917, PLW3201
        self, dtype: object = None, copy: object = None
    ) -> np.ndarray:
        type(self).int_calls += 1
        return np.array([0.0, 1.0]) + (type(self).int_calls - 1)


def test_newton_interpolation_converts_knots_once() -> None:
    """Coefficients and evaluator share one knot grid, so linear data stays exact."""
    _ShiftingKnots.int_calls = 0
    arr_out = newton_interpolation(_ShiftingKnots(), arr_y=[0.0, 1.0], arr_x_new=0.5)
    assert arr_out == pytest.approx(0.5)


def test_cubic_spline_huge_interval_zero_moments_do_not_give_nan() -> None:
    """Two natural knots 1e155 apart give the chord 0.5, not NaN from width squared."""
    arr_out = cubic_spline([0.0, 1e155], arr_y=[0.0, 1.0], arr_x_new=5e154)
    assert arr_out == pytest.approx(0.5)


@pytest.mark.parametrize("str_side", ["float_slope_start", "float_slope_end"])
def test_cubic_spline_clamped_non_finite_slope_raises(*, str_side: str) -> None:
    """A NaN end slope is rejected for the clamped boundary.

    Parameters
    ----------
    str_side : str
        Name of the slope argument set to NaN.
    """
    with pytest.raises(ValueError, match="finite"):
        cubic_spline(
            [0.0, 1.0],
            arr_y=[0.0, 1.0],
            arr_x_new=0.5,
            str_boundary="clamped",
            **{str_side: float("nan")},
        )


def test_cubic_spline_natural_ignores_slope_arguments() -> None:
    """The slope arguments are unused for the natural boundary, even when NaN."""
    arr_out = cubic_spline(
        [0.0, 1.0], arr_y=[0.0, 1.0], arr_x_new=0.5, float_slope_start=float("nan")
    )
    assert arr_out == pytest.approx(0.5)


ALL_METHODS = [
    linear_interpolation,
    nearest_interpolation,
    lagrange_interpolation,
    newton_interpolation,
    cubic_spline,
]


@pytest.mark.parametrize("fn_method", ALL_METHODS)
@pytest.mark.parametrize(("float_x", "float_expected"), [(0.0, 0.0), (5e-324, 1.0)])
def test_subnormal_knot_spacing_returns_knot_ordinates(
    *, fn_method: Callable[..., object], float_x: float, float_expected: float
) -> None:
    """Knots one subnormal apart still return their own ordinates.

    Parameters
    ----------
    fn_method : Callable[..., object]
        An interpolation function.
    float_x : float
        One of the knots.
    float_expected : float
        Its ordinate.
    """
    assert fn_method([0.0, 5e-324], arr_y=[0.0, 1.0], arr_x_new=float_x) == float_expected


@pytest.mark.parametrize(
    "fn_method",
    [linear_interpolation, lagrange_interpolation, newton_interpolation, cubic_spline],
)
@pytest.mark.parametrize(("float_x", "float_expected"), [(0.0, 0.5), (-5e307, 0.25), (1e308, 1.0)])
def test_overflowing_interval_width_stays_on_the_line(
    *, fn_method: Callable[..., object], float_x: float, float_expected: float
) -> None:
    """A width of 2e308 is not representable, yet the values on the line are.

    Parameters
    ----------
    fn_method : Callable[..., object]
        An interpolation function.
    float_x : float
        Query point.
    float_expected : float
        Value of the line at the query.
    """
    arr_out = fn_method([-1e308, 1e308], arr_y=[0.0, 1.0], arr_x_new=float_x)
    assert arr_out == pytest.approx(float_expected)


@pytest.mark.parametrize(
    ("fn_method", "float_expected"),
    [(newton_interpolation, 0.75), (cubic_spline, 0.6875)],
)
def test_huge_spacing_keeps_the_curvature(
    *, fn_method: Callable[..., object], float_expected: float
) -> None:
    """Terms of order 1 / h^2 must not underflow and flatten the curve into its chord.

    Parameters
    ----------
    fn_method : Callable[..., object]
        A curved interpolation function.
    float_expected : float
        Value on the unit-spaced tent, unchanged by rescaling the abscissae.
    """
    arr_out = fn_method([0.0, 1e200, 2e200], arr_y=[0.0, 1.0, 0.0], arr_x_new=5e199)
    assert arr_out == pytest.approx(float_expected)


def test_cubic_spline_derivative_is_in_the_original_units() -> None:
    """The unit tent has slope 1.125 at 0.5; widening by 1e200 divides it by 1e200."""
    arr_out = cubic_spline(
        [0.0, 1e200, 2e200], arr_y=LIST_Y_TENT, arr_x_new=5e199, int_derivative=1
    )
    assert arr_out == pytest.approx(1.125e-200, abs=0.0)


@pytest.mark.parametrize("fn_method", [newton_interpolation, cubic_spline])
def test_unresolvable_knot_spacing_raises(*, fn_method: Callable[..., object]) -> None:
    """A spacing that vanishes against the knot span is rejected, never returned as NaN.

    Parameters
    ----------
    fn_method : Callable[..., object]
        A function that needs every spacing in one common unit.
    """
    with pytest.raises(ValueError, match="too small"):
        fn_method([0.0, 5e-324, 1.0], arr_y=[0.0, 1.0, 0.0], arr_x_new=0.5)


def test_newton_interpolation_complex_knots_raise() -> None:
    """Complex knots are rejected instead of losing their imaginary part."""
    with pytest.raises(TypeError, match="complex"):
        newton_interpolation(np.array([0j, 1 + 1j]), arr_y=[0.0, 1.0], arr_x_new=0.5)


def test_nearest_interpolation_upper_knot_returns_its_own_ordinate() -> None:
    """The midpoint of adjacent floats rounds onto the upper knot, which still wins there."""
    float_low = 1.0 + 2.0**-52
    float_high = 1.0 + 2.0**-51
    arr_out = nearest_interpolation(
        [float_low, float_high], arr_y=[0.0, 1.0], arr_x_new=float_high
    )
    assert arr_out == 1.0


@pytest.mark.parametrize("float_h", [1e70, 1e-70], ids=["wide", "narrow"])
def test_newton_interpolation_many_knots_keeps_the_last_coefficient(*, float_h: float) -> None:
    """A degree-5 coefficient of order h^-5 must neither underflow nor overflow.

    Parameters
    ----------
    float_h : float
        Knot spacing.
    """
    list_x = [int_i * float_h for int_i in range(6)]
    arr_out = newton_interpolation(list_x, arr_y=[0, 0, 0, 0, 0, 1], arr_x_new=list_x[-1])
    assert arr_out == pytest.approx(1.0)


@pytest.mark.parametrize("fn_method", [newton_interpolation, cubic_spline])
def test_unrepresentable_coefficients_raise(*, fn_method: Callable[..., object]) -> None:
    """Clustered knots whose coefficients overflow are rejected, never returned as NaN.

    Parameters
    ----------
    fn_method : Callable[..., object]
        A function that solves for coefficients.
    """
    with pytest.raises(ValueError, match="overflow"):
        fn_method([0.0, 1e-200, 2e-200, 1.0], arr_y=[0.0, 1.0, 0.0, 0.0], arr_x_new=5e-201)


def test_cubic_spline_huge_ordinate_differences_raise() -> None:
    """The curvature between ordinates of opposite huge sign, -6e308, is not representable."""
    with pytest.raises(ValueError, match="overflow"):
        cubic_spline(
            [0.0, 1.0, 2.0], arr_y=[-1e308, 1e308, -1e308], arr_x_new=1.0, int_derivative=2
        )


@pytest.mark.parametrize(
    ("float_top", "float_expected"),
    [(1.0, 1.0), (1.0 + 2.0**-52, 1.0 + 1e17 * 2.0**-52)],
    ids=["flat", "near-flat"],
)
def test_linear_interpolation_far_extrapolation_does_not_cancel(
    *, float_top: float, float_expected: float
) -> None:
    """Far from the knots the two large weights must not cancel the ordinates away.

    Parameters
    ----------
    float_top : float
        Ordinate of the upper knot.
    float_expected : float
        Value of the line at 1e17.
    """
    arr_out = linear_interpolation(
        [0.0, 1.0], arr_y=[1.0, float_top], arr_x_new=1e17, str_extrapolation="extrapolate"
    )
    assert arr_out == pytest.approx(float_expected)


@pytest.mark.parametrize(
    ("fn_method", "dict_policy"),
    [
        (linear_interpolation, {"str_extrapolation": "extrapolate"}),
        (lagrange_interpolation, {}),
        (newton_interpolation, {}),
        (cubic_spline, {"str_extrapolation": "extrapolate"}),
    ],
    ids=["linear", "lagrange", "newton", "spline"],
)
def test_query_overflowing_the_evaluation_raises(
    *, fn_method: Callable[..., object], dict_policy: dict[str, str]
) -> None:
    """A query so far from tiny knots that the arithmetic overflows never returns NaN.

    Parameters
    ----------
    fn_method : Callable[..., object]
        An interpolation function.
    dict_policy : dict[str, str]
        Arguments that allow extrapolation.
    """
    with pytest.raises(ValueError, match="overflow"):
        fn_method([0.0, 1e-300], arr_y=[0.0, 1.0], arr_x_new=1e10, **dict_policy)


@pytest.mark.parametrize("fn_method", [linear_interpolation, cubic_spline])
@pytest.mark.parametrize(
    ("list_x", "list_y", "float_query", "float_expected"),
    [
        ([0.0, 1.0], [1.0, 1.0], 1e17, 1.0),
        ([0.0, 1.0, 2.0], [3.0, 3.0, 3.0], 1e200, 3.0),
        ([0.0, 1e-10], [1.0, 1.0], 1e300, 1.0),
    ],
    ids=["cancelling-weights", "overflowing-cube", "overflowing-weight"],
)
def test_far_extrapolation_of_a_flat_line_stays_flat(
    *,
    fn_method: Callable[..., object],
    list_x: list[float],
    list_y: list[float],
    float_query: float,
    float_expected: float,
) -> None:
    """A representable value is returned, however large the intermediate weights are.

    Parameters
    ----------
    fn_method : Callable[..., object]
        Linear or spline interpolation.
    list_x : list[float]
        Knots.
    list_y : list[float]
        Equal ordinates.
    float_query : float
        Far query.
    float_expected : float
        The common ordinate.
    """
    arr_out = fn_method(
        list_x, arr_y=list_y, arr_x_new=float_query, str_extrapolation="extrapolate"
    )
    assert arr_out == float_expected


@pytest.mark.parametrize("int_derivative", [1, 2])
def test_far_extrapolation_of_a_flat_spline_has_zero_derivatives(*, int_derivative: int) -> None:
    """Zero moments stay zero when the squared weights overflow.

    Parameters
    ----------
    int_derivative : int
        Derivative order.
    """
    arr_out = cubic_spline(
        [0.0, 1.0, 2.0],
        arr_y=[3.0, 3.0, 3.0],
        arr_x_new=1e200,
        str_extrapolation="extrapolate",
        int_derivative=int_derivative,
    )
    assert arr_out == 0.0


@pytest.mark.parametrize("float_query", [1e17, -1e17], ids=["right", "left"])
@pytest.mark.parametrize(
    ("int_derivative", "fn_expected"),
    [(0, lambda q: q * q), (1, lambda q: 2.0 * q), (2, lambda q: 2.0)],
    ids=["value", "slope", "curvature"],
)
def test_far_extrapolation_of_a_clamped_parabola_does_not_cancel(
    *, float_query: float, int_derivative: int, fn_expected: Callable[[float], float]
) -> None:
    """Clamped to the slopes of x^2 the spline is x^2 everywhere, however far out.

    Parameters
    ----------
    float_query : float
        Far query.
    int_derivative : int
        Derivative order.
    fn_expected : Callable[[float], float]
        The matching derivative of x^2.
    """
    arr_out = cubic_spline(
        [0.0, 1.0],
        arr_y=[0.0, 1.0],
        arr_x_new=float_query,
        str_boundary="clamped",
        float_slope_start=0.0,
        float_slope_end=2.0,
        str_extrapolation="extrapolate",
        int_derivative=int_derivative,
    )
    assert arr_out == pytest.approx(fn_expected(float_query))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("fn_method", [linear_interpolation, cubic_spline])
def test_representable_far_value_emits_no_warning(*, fn_method: Callable[..., object]) -> None:
    """An intermediate weight that overflows does not leak a warning from a correct result.

    Parameters
    ----------
    fn_method : Callable[..., object]
        Linear or spline interpolation.
    """
    arr_out = fn_method(
        [0.0, 1e-10], arr_y=[1.0, 1.0], arr_x_new=1e300, str_extrapolation="extrapolate"
    )
    assert arr_out == 1.0


@pytest.mark.parametrize("fn_method", [lagrange_interpolation, newton_interpolation, cubic_spline])
def test_ordinary_queries_skip_exact_arithmetic(
    *, fn_method: Callable[..., object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Queries inside and just outside the knots are proven accurate in floating point.

    Parameters
    ----------
    fn_method : Callable[..., object]
        An interpolation function.
    monkeypatch : pytest.MonkeyPatch
        Replaces the exact evaluators with recorders.
    """
    list_calls: list[str] = []
    monkeypatch.setattr(
        interpolation,
        "_evaluate_polynomial_exactly",
        lambda arr_q, **_: list_calls.append("polynomial"),
    )
    monkeypatch.setattr(
        interpolation, "_evaluate_spline_exactly", lambda arr_q, **_: list_calls.append("spline")
    )
    dict_policy = {cubic_spline: {"str_extrapolation": "extrapolate"}}
    fn_method(
        LIST_X_TENT,
        arr_y=[1.0, 3.0, 2.0],
        arr_x_new=[-0.5, 0.5, 1.5, 2.5],
        **dict_policy.get(fn_method, {}),
    )
    assert not list_calls


@pytest.mark.parametrize("fn_method", [lagrange_interpolation, newton_interpolation, cubic_spline])
def test_far_extrapolation_of_a_constant_stays_constant(
    *, fn_method: Callable[..., object]
) -> None:
    """Cancelling terms never turn a constant into another number.

    Parameters
    ----------
    fn_method : Callable[..., object]
        An interpolation function.
    """
    dict_policy = {cubic_spline: {"str_extrapolation": "extrapolate"}}
    arr_out = fn_method(
        [0.0, 0.3, 2.0], arr_y=[1.0, 1.0, 1.0], arr_x_new=1e70, **dict_policy.get(fn_method, {})
    )
    assert arr_out == 1.0


@pytest.mark.parametrize("fn_method", [lagrange_interpolation, newton_interpolation, cubic_spline])
def test_far_value_with_overflowing_intermediates_is_returned(
    *, fn_method: Callable[..., object]
) -> None:
    """A representable value is returned although the floating-point steps overflow.

    Parameters
    ----------
    fn_method : Callable[..., object]
        An interpolation function.
    """
    dict_policy = {cubic_spline: {"str_extrapolation": "extrapolate"}}
    arr_out = fn_method(
        [0.0, 1e-300], arr_y=[0.0, 1e-300], arr_x_new=1e10, **dict_policy.get(fn_method, {})
    )
    assert arr_out == 1e10


def test_nearest_interpolation_ordinary_queries_skip_exact_arithmetic(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nearest decides its midpoints in floating point, building no fraction.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces ``Fraction`` with a recorder.
    """
    list_calls: list[float] = []
    monkeypatch.setattr(interpolation, "Fraction", list_calls.append)
    nearest_interpolation(LIST_X_KINK, arr_y=LIST_Y_KINK, arr_x_new=[0.3, 0.5, 1.2, 2.0, 3.0])
    assert not list_calls


def test_linear_interpolation_flat_segment_is_flat() -> None:
    """Two equal ordinates give that ordinate at every query between them."""
    float_y = 0.8450311758458678
    arr_out = linear_interpolation(
        [0.0, 1.0], arr_y=[float_y, float_y], arr_x_new=np.linspace(0.0, 1.0, 1001)
    )
    assert np.all(arr_out == float_y)


def test_linear_interpolation_stays_between_neighbouring_ordinates() -> None:
    """No value leaves the range of its two neighbouring ordinates, not even by rounding."""
    cls_rng = np.random.default_rng(1)
    arr_x = np.arange(201.0)
    arr_y = np.repeat(cls_rng.random(101), 2)[:201]
    arr_q = cls_rng.uniform(0.0, 200.0, 100_000)
    arr_i = np.minimum(arr_q.astype(int), 199)
    arr_out = linear_interpolation(arr_x, arr_y=arr_y, arr_x_new=arr_q)
    assert np.all(
        (arr_out >= np.minimum(arr_y[arr_i], arr_y[arr_i + 1]))
        & (arr_out <= np.maximum(arr_y[arr_i], arr_y[arr_i + 1]))
    )


def test_nearest_interpolation_resolves_a_midpoint_that_rounds() -> None:
    """The query is just past the exact midpoint although the rounded midpoint equals it."""
    arr_out = nearest_interpolation(
        [6.246707962225081, 3357.7881114270253],
        arr_y=[0.0, 1.0],
        arr_x_new=1682.0174096946253,
    )
    assert arr_out == 1.0


def test_nearest_interpolation_picks_closer_knot_when_midpoint_rounds_up() -> None:
    """With knots 3 ulp apart, the point 2 ulp above the lower one is nearer the upper."""
    float_ulp = 2.0**-52
    arr_out = nearest_interpolation(
        [1.0, 1.0 + 3 * float_ulp], arr_y=[0.0, 1.0], arr_x_new=1.0 + 2 * float_ulp
    )
    assert arr_out == 1.0


def test_cubic_spline_slope_between_huge_ordinates_is_representable() -> None:
    """The rise of 2e308 overflows, but over a width of 4 the slope is 5e307."""
    arr_out = cubic_spline([0.0, 4.0], arr_y=[-1e308, 1e308], arr_x_new=1.0, int_derivative=1)
    assert arr_out == pytest.approx(5e307)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("fn_method", "list_x", "list_y", "float_query", "dict_extra"),
    [
        (lagrange_interpolation, [0.0, 1.0, 2.0], [0.0, 1.0, 0.0], 1e200, {}),
        (lagrange_interpolation, [0.0, 1.0], [-1e308, 1e308], 3.0, {}),
        (newton_interpolation, [0.0, 1.0, 2.0], [0.0, 1.0, 0.0], 1e200, {}),
        (
            newton_interpolation,
            [0.0, 1e-300],
            [1.0, 2.0],
            1e300,
            {},
        ),
        (
            cubic_spline,
            [0.0, 1e-300],
            [0.0, 1.0],
            1e300,
            {"str_extrapolation": "extrapolate"},
        ),
        (cubic_spline, [0.0, 1.0, 2.0], [-1e308, 1e308, -1e308], 1.0, {"int_derivative": 2}),
        (
            cubic_spline,
            [0.0, 1e300],
            [0.0, 1.0],
            5e299,
            {"str_boundary": "clamped", "float_slope_start": 1e300},
        ),
        (
            cubic_spline,
            [0.0, 1e-300],
            [0.0, 1e300],
            5e-301,
            {"int_derivative": 1},
        ),
    ],
    ids=[
        "lagrange-product",
        "lagrange-sum",
        "newton-product",
        "newton-rescaled-query",
        "spline-rescaled-query",
        "spline-differences",
        "spline-scaled-end-slope",
        "spline-scaled-back-derivative",
    ],
)
def test_overflow_raises_without_a_warning(
    *,
    fn_method: Callable[..., object],
    list_x: list[float],
    list_y: list[float],
    float_query: float,
    dict_extra: dict[str, object],
) -> None:
    """An overflowing evaluation reports itself only through ``ValueError``.

    Parameters
    ----------
    fn_method : Callable[..., object]
        An interpolation function.
    list_x : list[float]
        Knots.
    list_y : list[float]
        Ordinates.
    float_query : float
        Query point.
    dict_extra : dict[str, object]
        Further arguments.
    """
    with pytest.raises(ValueError, match="overflow"):
        fn_method(list_x, arr_y=list_y, arr_x_new=float_query, **dict_extra)


def test_cubic_spline_huge_ordinates_return_the_knot_value() -> None:
    """The moment system is solved in scaled units, so a representable value is returned."""
    arr_out = cubic_spline([0.0, 2.0, 4.0], arr_y=[-1e308, 1e308, -1e308], arr_x_new=2.0)
    assert arr_out == 1e308


def test_cubic_spline_small_ordinates_on_wide_knots_keep_their_moments() -> None:
    """A moment of -3e-340 would underflow to 0 and turn 1e-200 into -2e-200."""
    arr_out = cubic_spline(
        [0.0, 1e70, 2e70],
        arr_y=[0.0, 1e-200, 0.0],
        arr_x_new=4e70,
        str_extrapolation="extrapolate",
    )
    assert arr_out == pytest.approx(1e-200, abs=0.0)


def test_newton_interpolation_subnormal_ordinate_far_query_is_not_zero() -> None:
    """The slope of the line through 0 and 5e-324 over 3 would round to 0 unscaled."""
    arr_out = newton_interpolation([0.0, 3.0], arr_y=[0.0, 5e-324], arr_x_new=3e100)
    assert arr_out == pytest.approx(5e-224, rel=2e-2, abs=0.0)


@pytest.mark.parametrize(("int_derivative", "float_expected"), [(1, 1.125), (2, -1.5)])
def test_cubic_spline_scalar_derivative_returns_a_zero_dimensional_array(
    *, int_derivative: int, float_expected: float
) -> None:
    """A scalar query works for both derivatives.

    Parameters
    ----------
    int_derivative : int
        Derivative order.
    float_expected : float
        Hand value on the tent at 0.5.
    """
    arr_out = cubic_spline(
        LIST_X_TENT, arr_y=LIST_Y_TENT, arr_x_new=0.5, int_derivative=int_derivative
    )
    assert (arr_out.shape, float(arr_out)) == ((), pytest.approx(float_expected))


ARR_GAUSS_X = np.linspace(0.0, 40.0, 40)


@pytest.mark.parametrize(
    ("fn_method", "arr_x", "arr_y"),
    [
        (cubic_spline, ARR_GAUSS_X, np.exp(-(ARR_GAUSS_X**2))),
        (cubic_spline, ARR_GAUSS_X, 0.0 * ARR_GAUSS_X),
        (lagrange_interpolation, ARR_GAUSS_X[:8], 0.0 * ARR_GAUSS_X[:8]),
        (newton_interpolation, ARR_GAUSS_X[:8], 0.0 * ARR_GAUSS_X[:8]),
        (lagrange_interpolation, [0.0, 1.0, 2.0], [1.0, 0.5, 5e-324]),
        (newton_interpolation, [0.0, 1.0, 2.0], [1.0, 0.5, 5e-324]),
    ],
    ids=[
        "spline-underflowing-tail",
        "spline-zeros",
        "lagrange-zeros",
        "newton-zeros",
        "lagrange-lost-ordinate",
        "newton-lost-ordinate",
    ],
)
def test_ordinary_data_does_not_take_the_exact_path(
    *,
    fn_method: Callable[..., object],
    arr_x: ArrayLike,
    arr_y: ArrayLike,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negligible ordinates and all-zero data are answered in floating point.

    Parameters
    ----------
    fn_method : Callable[..., object]
        An interpolation function.
    arr_x : ArrayLike
        Knots.
    arr_y : ArrayLike
        Ordinates.
    monkeypatch : pytest.MonkeyPatch
        Replaces ``Fraction`` with a recorder.
    """
    list_calls: list[float] = []
    monkeypatch.setattr(interpolation, "Fraction", list_calls.append)
    fn_method(arr_x, arr_y=arr_y, arr_x_new=np.linspace(float(arr_x[0]), float(arr_x[-1]), 50))
    assert not list_calls


def test_cubic_spline_vanishing_spacing_in_a_wide_span_is_right() -> None:
    """A spacing of 1e-300 in a span of 1e50 is answered in the data's units, and correctly."""
    arr_out = cubic_spline([0.0, 1e-300, 1e50], arr_y=[0.0, 1.0, 0.0], arr_x_new=5e-301)
    assert arr_out == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("float_query", "float_expected"),
    [(-1e-200, 1.4821969375237395e77), (0.5e-200, -7.410984687618698e76)],
    ids=["outside", "inside"],
)
def test_cubic_spline_keeps_a_subnormal_ordinate_beside_tiny_spacing(
    *, float_query: float, float_expected: float
) -> None:
    """A 5e-324 ordinate divided by a spacing of 1e-200 squared decides the curvature.

    Parameters
    ----------
    float_query : float
        Query outside or inside the knots.
    float_expected : float
        Curvature from rational arithmetic.
    """
    arr_out = cubic_spline(
        [0.0, 1e-200, 2e-200, 1.0],
        arr_y=[0.0, 5e-324, 0.0, 1e10],
        arr_x_new=float_query,
        int_derivative=2,
        str_extrapolation="extrapolate",
    )
    assert arr_out == pytest.approx(float_expected)


@pytest.mark.filterwarnings("error")
def test_newton_divided_differences_huge_knots_emit_no_warning() -> None:
    """Knots whose difference overflows are handled without a warning."""
    arr_coef = newton_divided_differences([-1e308, 1e308], arr_y=[0.0, 1.0])
    assert arr_coef.tolist() == [0.0, 5e-309]


def test_cubic_spline_knot_curvature_survives_a_huge_neighbouring_ordinate() -> None:
    """A 1e-25 ordinate beside 1e300 keeps its full precision."""
    arr_out = cubic_spline(
        [0.0, 1e-162, 2e-162, 1.0],
        arr_y=[0.0, 1e-25, 0.0, 1e300],
        arr_x_new=1e-162,
        int_derivative=2,
    )
    assert arr_out == pytest.approx(-1.05e300)


def test_cubic_spline_inside_queries_never_take_the_exact_path(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On 2000 rough knots the curvature at every knot and between them is floating point.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces the exact evaluator with a recorder.
    """
    list_calls: list[int] = []
    monkeypatch.setattr(
        interpolation, "_evaluate_spline_exactly", lambda arr_q, **_: list_calls.append(arr_q.size)
    )
    arr_x = np.linspace(0.0, 1.0, 2000)
    arr_y = np.where(np.arange(2000) % 2, -1.0, 1.0)
    cubic_spline(
        arr_x, arr_y=arr_y, arr_x_new=np.append(arr_x, arr_x[:-1] + 1e-4), int_derivative=2
    )
    assert not list_calls


def test_newton_interpolation_overflow_runs_the_exact_path_once(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value that overflows is computed exactly at most once before it is refused.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces the exact evaluator with a recorder.
    """
    list_calls: list[int] = []
    monkeypatch.setattr(
        interpolation,
        "_evaluate_polynomial_exactly",
        lambda arr_q, **_: list_calls.append(arr_q.size) or [np.inf],
    )
    with contextlib.suppress(ValueError):
        newton_interpolation([0.0, 1.0, 2.0], arr_y=[0.0, 1.0, 0.0], arr_x_new=1e200)
    assert list_calls == [1]


def test_cubic_spline_inside_the_knots_keeps_moments_that_would_underflow() -> None:
    """Curvature ``y / h**2 = 1e-370`` is below ``float64``; the value is ``0.6875 y``."""
    arr_out = cubic_spline([0.0, 1e40, 2e40], arr_y=[0.0, 1e-290, 0.0], arr_x_new=5e39)
    assert arr_out == pytest.approx(6.875e-291, rel=1e-12, abs=0.0)


def test_cubic_spline_inside_the_knots_is_exact_where_a_moment_would_underflow() -> None:
    """The knot ``1e-300`` is lost by unit scaling and the moment ``3e-400`` by ``float64``.

    The natural spline is ``0.3125 y`` in the middle of the wide interval; dropping the moment
    gives ``0.5 y``.
    """
    arr_out = cubic_spline([0.0, 1e-300, 1e50], arr_y=[0.0, 0.0, 1e-300], arr_x_new=5e49)
    assert arr_out == pytest.approx(3.125e-301, rel=1e-8, abs=0.0)
