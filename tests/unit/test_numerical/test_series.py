"""Taylor coefficients against the analytic series."""

from collections.abc import Callable
import math

import numpy as np
import pytest

from puremaths.numerical.differentiation import optimal_step
from puremaths.numerical.series import taylor_coefficients


LIST_CUBICS = np.random.default_rng(31).uniform(-2, 2, size=(20, 5)).tolist()


def _sin_series(x: float) -> list[float]:
    return [math.sin(x + k * math.pi / 2) / math.factorial(k) for k in range(5)]


def _geometric(x: float) -> float:
    return 1 / (1 - x)


@pytest.mark.parametrize(
    ("func", "x", "exact"),
    [
        (math.exp, 0.0, [1 / math.factorial(k) for k in range(5)]),
        (math.exp, 5.0, [math.exp(5) / math.factorial(k) for k in range(5)]),
        (math.sin, 1.0, _sin_series(1.0)),
        (math.sin, 0.0, _sin_series(0.0)),
        (_geometric, 0.0, [1.0] * 5),
        (_geometric, 0.5, [2.0 ** (k + 1) for k in range(5)]),
    ],
)
def test_taylor_coefficients_match_analytic_series(
    *, func: Callable[[float], float], x: float, exact: list[float]
) -> None:
    """The measured limit: relative error below 2e-4 up to order 4.

    Parameters
    ----------
    func : Callable[[float], float]
        Function with a known series.
    x : float
        Centre.
    exact : list[float]
        Analytic coefficients.
    """
    arr_got = taylor_coefficients(func, x=x, order=4)

    np.testing.assert_allclose(arr_got, exact, rtol=2e-4, atol=1e-12)


@pytest.mark.parametrize("cubic", LIST_CUBICS)
def test_taylor_coefficients_random_cubic_recovers_shifted_cubic(*, cubic: list[float]) -> None:
    """A cubic in (t - x) has exactly those coefficients and a zero fourth one.

    Parameters
    ----------
    cubic : list[float]
        Four coefficients followed by the centre.
    """
    *list_coefficients, float_centre = cubic

    arr_got = taylor_coefficients(
        lambda t: sum(c * (t - float_centre) ** k for k, c in enumerate(list_coefficients)),
        x=float_centre,
        order=4,
    )

    np.testing.assert_allclose(arr_got, [*list_coefficients, 0.0], rtol=0, atol=2e-3)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
def test_taylor_coefficients_returns_order_plus_one_values(*, order: int) -> None:
    """The constant term comes first and the length follows the order.

    Parameters
    ----------
    order : int
        Degree.
    """
    assert taylor_coefficients(math.exp, x=0.0, order=order).shape == (order + 1,)


@pytest.mark.parametrize("order", [-1, 5])
def test_taylor_coefficients_order_out_of_range_raises(*, order: int) -> None:
    """Orders above 4 are noise and are refused.

    Parameters
    ----------
    order : int
        Rejected degree.
    """
    with pytest.raises(ValueError, match="between 0 and 4"):
        taylor_coefficients(math.exp, x=0.0, order=order)


@pytest.mark.parametrize("x", [math.nan, math.inf])
@pytest.mark.parametrize("order", [0, 2])
def test_taylor_coefficients_non_finite_centre_raises(*, x: float, order: int) -> None:
    """Arctangent is finite at infinity, so the centre itself has to be checked.

    Parameters
    ----------
    x : float
        Centre.
    order : int
        Degree.
    """
    with pytest.raises(ValueError, match="finite"):
        taylor_coefficients(math.atan, x=x, order=order)


def test_taylor_coefficients_non_finite_value_raises() -> None:
    """A NaN function value never reaches the result."""
    with pytest.raises(ValueError, match="finite"):
        taylor_coefficients(lambda _: math.nan, x=0.0, order=0)


def test_taylor_coefficients_explicit_step_is_used() -> None:
    """A power-of-two step on a parabola is exact, so no noise remains."""
    arr_got = taylor_coefficients(lambda t: t * t, x=1.0, order=2, h=0.25)

    np.testing.assert_array_equal(arr_got, [1.0, 2.0, 1.0])


@pytest.mark.parametrize(
    ("func", "x", "order"),
    [
        (math.sin, 1000.0, 3),
        (math.sin, 1000.0, 4),
        (math.sin, 10000.0, 2),
        (math.sin, 1e6, 1),
        (_geometric, 0.99, 4),
        (_geometric, 0.999, 3),
    ],
)
def test_taylor_coefficients_unreliable_default_step_raises(
    *, func: Callable[[float], float], x: float, order: int
) -> None:
    """Cases whose default step is off by 10% or more are refused.

    Parameters
    ----------
    func : Callable[[float], float]
        Function.
    x : float
        Centre.
    order : int
        Degree.
    """
    with pytest.raises(ArithmeticError, match="pass h"):
        taylor_coefficients(func, x=x, order=order)


@pytest.mark.parametrize(
    ("func", "x", "order"),
    [
        (math.exp, 20.0, 4),
        (math.exp, 100.0, 4),
        (math.sin, 100.0, 4),
        (math.sin, math.pi, 4),
        (math.sin, 1000.0, 2),
        (_geometric, 0.9, 4),
        (_geometric, 0.99, 2),
        (math.log, 1e6, 4),
        (math.sqrt, 100.0, 4),
        (lambda _: 7.0, 3.0, 4),
        (lambda t: 2 * t + 3, 0.3, 4),
    ],
)
def test_taylor_coefficients_reliable_default_step_returns(
    *, func: Callable[[float], float], x: float, order: int
) -> None:
    """The check lets accurate results and true zeros through.

    Parameters
    ----------
    func : Callable[[float], float]
        Function.
    x : float
        Centre.
    order : int
        Degree.
    """
    assert taylor_coefficients(func, x=x, order=order).shape == (order + 1,)


def test_taylor_coefficients_explicit_step_is_not_checked() -> None:
    """The step refused by default is used as given when passed."""
    float_h = optimal_step(1000.0, derivative=4)

    assert taylor_coefficients(math.sin, x=1000.0, order=4, h=float_h).shape == (5,)


@pytest.mark.parametrize("value", [1 + 2j, np.complex128(1)], ids=["python", "numpy-real"])
@pytest.mark.parametrize("order", [0, 2])
def test_taylor_coefficients_complex_value_raises(*, order: int, value: complex) -> None:
    """A complex value is refused, at order 0 too.

    Parameters
    ----------
    order : int
        Degree.
    value : complex
        What the function returns.
    """
    with pytest.raises(TypeError, match="returned a complex value"):
        taylor_coefficients(lambda _: value, x=0.0, order=order)
