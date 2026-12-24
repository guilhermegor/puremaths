"""Finite differences against exact polynomial and analytic derivatives."""

from collections.abc import Callable
import math
import sys

import numpy as np
import pytest

from puremaths.numerical.differentiation import (
    backward_difference,
    central_difference,
    forward_difference,
    optimal_step,
    richardson_extrapolation,
    second_derivative,
)


LIST_ESTIMATORS = [
    forward_difference,
    backward_difference,
    central_difference,
    second_derivative,
    richardson_extrapolation,
]
FLOAT_EPS = sys.float_info.epsilon


def _line(x: float) -> float:
    return 3 * x - 2


def _parabola(x: float) -> float:
    return 5 * x**2 + 3 * x - 2


def _cubic(x: float) -> float:
    return x**3 - 4 * x**2 + x


def _zero_coupon_price(rate: float) -> float:
    return 100 / (1 + rate) ** 5


@pytest.mark.parametrize(
    ("estimator", "func", "expected"),
    [
        (forward_difference, _line, 3.0),
        (backward_difference, _line, 3.0),
        (central_difference, _parabola, 23.0),
        (second_derivative, _cubic, 4.0),
    ],
)
def test_estimator_polynomial_of_method_order_is_exact(
    *, estimator: Callable[..., float], func: Callable[[float], float], expected: float
) -> None:
    """Return the analytic derivative at 2; a power-of-two step keeps the values exact.

    Parameters
    ----------
    estimator : Callable[..., float]
        Finite-difference routine.
    func : Callable[[float], float]
        Polynomial.
    expected : float
        Its derivative at 2.
    """
    assert estimator(func, x=2.0, h=0.25) == expected


def test_richardson_three_levels_is_exact_for_degree_six() -> None:
    """Differentiate x**6 at 2, giving 6 * 2**5, despite a step as large as 0.5."""
    float_slope = richardson_extrapolation(lambda x: x**6, x=2.0, h=0.5)

    assert float_slope == pytest.approx(192.0, rel=1e-13)


@pytest.mark.parametrize(
    ("estimator", "func", "exact", "ratio"),
    [
        (forward_difference, math.exp, math.e, 2.0),
        (backward_difference, math.exp, math.e, 2.0),
        (central_difference, math.sin, math.cos(1.0), 4.0),
        (second_derivative, math.sin, -math.sin(1.0), 4.0),
    ],
)
def test_estimator_halved_step_shrinks_error_by_its_order(
    *,
    estimator: Callable[..., float],
    func: Callable[[float], float],
    exact: float,
    ratio: float,
) -> None:
    """Halving h divides the error by 2 to the power of the method order.

    Parameters
    ----------
    estimator : Callable[..., float]
        Finite-difference routine.
    func : Callable[[float], float]
        Function with a known derivative at 1.
    exact : float
        That derivative.
    ratio : float
        Expected error ratio.
    """
    list_errors = [abs(estimator(func, x=1.0, h=h) - exact) for h in (1e-2, 5e-3)]

    assert list_errors[0] / list_errors[1] == pytest.approx(ratio, rel=0.02)


def test_richardson_two_levels_has_fourth_order_error() -> None:
    """Two levels divide the error by 16 when h is halved."""
    list_errors = [
        abs(richardson_extrapolation(math.exp, x=1.0, h=h, levels=2) - math.e) for h in (0.2, 0.1)
    ]

    assert list_errors[0] / list_errors[1] == pytest.approx(16.0, rel=0.02)


@pytest.mark.parametrize(
    ("estimator", "tolerance"),
    [
        (forward_difference, 1e-7),
        (backward_difference, 1e-7),
        (central_difference, 1e-9),
        (second_derivative, 1e-6),
        (richardson_extrapolation, 1e-11),
    ],
)
def test_estimator_default_step_reaches_expected_accuracy(
    *, estimator: Callable[..., float], tolerance: float
) -> None:
    """Each tolerance is about ten times eps**(p/(d+p)), what the default step aims at.

    Parameters
    ----------
    estimator : Callable[..., float]
        Finite-difference routine.
    tolerance : float
        Relative tolerance.
    """
    assert estimator(math.exp, x=1.0) == pytest.approx(math.e, rel=tolerance)


def test_central_difference_gives_bond_modified_duration() -> None:
    """A five-year zero-coupon bond has modified duration 5 / (1 + y)."""
    float_slope = central_difference(_zero_coupon_price, x=0.05)

    assert -float_slope / _zero_coupon_price(0.05) == pytest.approx(5 / 1.05, rel=1e-9)


def test_second_derivative_gives_bond_convexity() -> None:
    """A five-year zero-coupon bond has convexity 5 * 6 / (1 + y)**2."""
    float_curvature = second_derivative(_zero_coupon_price, x=0.05)

    assert float_curvature / _zero_coupon_price(0.05) == pytest.approx(30 / 1.05**2, rel=1e-6)


@pytest.mark.parametrize(
    ("x", "derivative", "error_order", "expected"),
    [
        (0.0, 1, 2, FLOAT_EPS ** (1 / 3)),
        (-100.0, 1, 2, 100 * FLOAT_EPS ** (1 / 3)),
        (1.0, 1, 1, FLOAT_EPS**0.5),
        (1.0, 2, 2, FLOAT_EPS**0.25),
    ],
)
def test_optimal_step_scales_with_method_and_point(
    *, x: float, derivative: int, error_order: int, expected: float
) -> None:
    """The exponent is 1 / (d + p) and the scale is max(1, |x|).

    Parameters
    ----------
    x : float
        Point.
    derivative : int
        Derivative order.
    error_order : int
        Truncation order.
    expected : float
        Step from the formula.
    """
    assert optimal_step(x, derivative=derivative, error_order=error_order) == expected


@pytest.mark.parametrize("estimator", LIST_ESTIMATORS)
@pytest.mark.parametrize(
    ("x", "h"),
    [
        (math.nan, None),
        (math.inf, None),
        (1.0, math.nan),
        (1.0, math.inf),
        (1.0, 0.0),
        (1.0, -0.1),
        (1e20, 1.0),
    ],
)
def test_estimator_invalid_point_or_step_raises(
    *, estimator: Callable[..., float], x: float, h: float | None
) -> None:
    """NaN, infinity, a non-positive step and a step lost in rounding are rejected.

    Parameters
    ----------
    estimator : Callable[..., float]
        Finite-difference routine.
    x : float
        Point.
    h : float | None
        Step.
    """
    with pytest.raises(ValueError, match="finite|too small"):
        estimator(math.atan, x=x, h=h)


@pytest.mark.parametrize("estimator", LIST_ESTIMATORS)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_estimator_step_leaving_float_range_raises(
    *, estimator: Callable[..., float], sign: float
) -> None:
    """atan(inf) is finite, so only the check on the point stops a silent wrong slope.

    Parameters
    ----------
    estimator : Callable[..., float]
        Finite-difference routine.
    sign : float
        Side of the float range.
    """
    with pytest.raises(ValueError, match="finite"):
        estimator(math.atan, x=sign * sys.float_info.max, h=sys.float_info.max / 2)


@pytest.mark.parametrize("estimator", LIST_ESTIMATORS)
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_estimator_non_finite_function_value_raises(
    *, estimator: Callable[..., float], value: float
) -> None:
    """A NaN or infinite function value never reaches the result.

    Parameters
    ----------
    estimator : Callable[..., float]
        Finite-difference routine.
    value : float
        Value returned by the function.
    """
    with pytest.raises(ValueError, match="not finite"):
        estimator(lambda _: value, x=1.0)


@pytest.mark.parametrize("estimator", LIST_ESTIMATORS)
@pytest.mark.parametrize("value", [1j, np.complex128(1j), np.complex128(1 + 0j)])
def test_estimator_complex_function_value_raises(
    *, estimator: Callable[..., float], value: complex
) -> None:
    """A complex function value is refused instead of losing its imaginary part.

    Parameters
    ----------
    estimator : Callable[..., float]
        Finite-difference routine.
    value : complex
        Value returned by the function.
    """
    with pytest.raises(TypeError, match=r"func\(.+\) returned a complex value"):
        estimator(lambda _: value, x=1.0)


@pytest.mark.parametrize("estimator", LIST_ESTIMATORS)
@pytest.mark.parametrize("cast", [int, np.float32, np.int64])
def test_estimator_real_scalar_function_value_is_accepted(
    *, estimator: Callable[..., float], cast: type
) -> None:
    """Integers and real NumPy scalars are still valid function values.

    Parameters
    ----------
    estimator : Callable[..., float]
        Finite-difference routine.
    cast : type
        Type of the returned value.
    """
    assert estimator(lambda _: cast(2), x=1.0) == 0.0


@pytest.mark.parametrize("estimator", LIST_ESTIMATORS)
def test_estimator_overflowing_quotient_raises(*, estimator: Callable[..., float]) -> None:
    """Values near +-1e308 around the point overflow the quotient.

    Parameters
    ----------
    estimator : Callable[..., float]
        Finite-difference routine.
    """
    with pytest.raises(ArithmeticError):
        estimator(lambda x: 1e308 * ((x - 1.0) * 1000.0), x=1.0, h=1e-3)


@pytest.mark.parametrize("estimator", LIST_ESTIMATORS)
def test_estimator_subnormal_difference_raises(*, estimator: Callable[..., float]) -> None:
    """Subnormal function values hold too few digits to give a derivative.

    Parameters
    ----------
    estimator : Callable[..., float]
        Finite-difference routine.
    """
    with pytest.raises(ArithmeticError):
        estimator(lambda x: 1e-315 * x**2, x=1.0)


def test_second_derivative_tiny_step_does_not_underflow() -> None:
    """h**2 = 1e-400 underflows to zero; the two-slope form never builds it."""
    assert second_derivative(abs, x=0.0, h=1e-200) == pytest.approx(2e200)


@pytest.mark.parametrize("levels", [0, 17])
def test_richardson_levels_out_of_range_raises(*, levels: int) -> None:
    """Only 1 to 16 levels are accepted.

    Parameters
    ----------
    levels : int
        Rejected level count.
    """
    with pytest.raises(ValueError, match="levels"):
        richardson_extrapolation(math.exp, x=1.0, levels=levels)


@pytest.mark.parametrize(("derivative", "error_order"), [(0, 1), (1, 0)])
def test_optimal_step_order_below_one_raises(*, derivative: int, error_order: int) -> None:
    """Both orders must be at least 1.

    Parameters
    ----------
    derivative : int
        Derivative order.
    error_order : int
        Truncation order.
    """
    with pytest.raises(ValueError, match="at least 1"):
        optimal_step(1.0, derivative=derivative, error_order=error_order)
