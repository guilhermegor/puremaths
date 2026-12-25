"""Taylor coefficients against the analytic series."""

from collections.abc import Callable
import math

import numpy as np
import pytest

from puremaths.numerical.differentiation import optimal_step
from puremaths.numerical.series import _require_agreement, taylor_coefficients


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
    ("func", "x", "exact", "atol"),
    [
        (math.exp, 20.0, [math.exp(20) / math.factorial(k) for k in range(5)], 0.0),
        (math.exp, 100.0, [math.exp(100) / math.factorial(k) for k in range(5)], 0.0),
        (math.sin, 100.0, _sin_series(100.0), 0.0),
        (math.sin, math.pi, _sin_series(math.pi), 1e-10),
        (math.sin, 1000.0, _sin_series(1000.0)[:3], 0.0),
        (_geometric, 0.9, [10.0 ** (k + 1) for k in range(5)], 0.0),
        (_geometric, 0.99, [100.0 ** (k + 1) for k in range(3)], 0.0),
        (math.log, 1e6, [math.log(1e6), 1e-6, -5e-13, 1e-18 / 3, -2.5e-25], 0.0),
        (math.sqrt, 100.0, [10.0, 0.05, -1.25e-4, 6.25e-7, -3.90625e-9], 0.0),
        (lambda _: 7.0, 3.0, [7.0, 0.0, 0.0, 0.0, 0.0], 0.0),
        (lambda t: 2 * t + 3, 0.3, [3.6, 2.0, 0.0, 0.0, 0.0], 1e-6),
    ],
)
def test_taylor_coefficients_reliable_default_step_returns(
    *, func: Callable[[float], float], x: float, exact: list[float], atol: float
) -> None:
    """The check lets accurate results and true zeros through.

    Each coefficient is compared with the analytic one, within the relative error the study
    page documents for its order.

    Parameters
    ----------
    func : Callable[[float], float]
        Function.
    x : float
        Centre.
    exact : list[float]
        Analytic coefficients.
    atol : float
        Absolute allowance, for coefficients that are exactly or nearly zero.
    """
    arr_got = taylor_coefficients(func, x=x, order=len(exact) - 1)

    arr_allowed = np.asarray([1e-12, 1e-5, 2e-3, 2e-3, 2e-2][: len(exact)]) * np.abs(exact)
    np.testing.assert_array_less(np.abs(arr_got - exact), arr_allowed + atol + 1e-300)


def test_taylor_coefficients_large_low_order_does_not_hide_error() -> None:
    """A slope of 1e4 used to set a floor that let a 66% error of c_4 through."""
    with pytest.raises(ArithmeticError, match="pass h"):
        taylor_coefficients(lambda t: 1e4 * t + math.sin(t), x=1000.0, order=4)


@pytest.mark.parametrize("h", [-1.0, 0.0, math.nan, math.inf])
@pytest.mark.parametrize("order", [0, 2])
def test_taylor_coefficients_invalid_step_raises(*, h: float, order: int) -> None:
    """The step is checked at order 0 too, where no difference uses it.

    Parameters
    ----------
    h : float
        Rejected step.
    order : int
        Degree.
    """
    with pytest.raises(ValueError, match="h must be positive and finite"):
        taylor_coefficients(math.exp, x=0.0, order=order, h=h)


@pytest.mark.parametrize("float_bad", [math.nan, math.inf])
def test_require_agreement_non_finite_estimate_raises(*, float_bad: float) -> None:
    """NaN and infinity never count as agreement.

    Parameters
    ----------
    float_bad : float
        Non-finite estimate at both steps.
    """
    arr_estimate = np.asarray([1.0, float_bad])

    with pytest.raises(ArithmeticError, match="coefficient 2 is"):
        _require_agreement(arr_estimate, arr_half=arr_estimate, list_steps=[1e-5, 1e-4])


@pytest.mark.parametrize(
    ("func", "error", "message"),
    [
        (lambda t: t**0.5, TypeError, "returned a complex value"),
        (lambda t: math.nan if t else 1.0, ValueError, "is not finite"),
    ],
    ids=["complex", "nan"],
)
def test_taylor_coefficients_bad_value_off_centre_raises(
    *, func: Callable[[float], float], error: type[Exception], message: str
) -> None:
    """A function fine at the centre but not beside it is still refused.

    Parameters
    ----------
    func : Callable[[float], float]
        Function.
    error : type[Exception]
        Expected exception.
    message : str
        Expected text.
    """
    with pytest.raises(error, match=message):
        taylor_coefficients(func, x=0.0, order=2)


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


@pytest.mark.parametrize("order", [1, 2])
def test_taylor_coefficients_lone_true_zero_is_refused(*, order: int) -> None:
    """With nothing larger to set the scale, the zero slope of a cube at 0 is refused.

    Parameters
    ----------
    order : int
        Degree.
    """
    with pytest.raises(ArithmeticError, match="coefficient 1 is"):
        taylor_coefficients(lambda t: t**3, x=0.0, order=order)


@pytest.mark.parametrize("order", [3, 4])
def test_taylor_coefficients_true_zero_beside_larger_term_returns(*, order: int) -> None:
    """The same cube passes once the cubic coefficient is asked for.

    Parameters
    ----------
    order : int
        Degree.
    """
    arr_got = taylor_coefficients(lambda t: t**3, x=0.0, order=order)

    np.testing.assert_allclose(arr_got, [0, 0, 0, 1, 0][: order + 1], rtol=0, atol=1e-6)


def test_taylor_coefficients_known_limit_returns_wrong_third_coefficient() -> None:
    """Known limit, not wanted behaviour: a large slope lets a c_3 about 13% off through."""
    arr_got = taylor_coefficients(lambda t: 1e4 * t + math.sin(t), x=1000.0, order=3)

    assert abs(arr_got[3] / (-math.cos(1000.0) / 6) - 1) == pytest.approx(0.13, abs=0.01)


@pytest.mark.filterwarnings("error")
def test_require_agreement_huge_steps_emit_no_warning() -> None:
    """``h**4`` overflows for a step near 1e80, without a ``RuntimeWarning``."""
    arr_zero = np.zeros(4)

    assert _require_agreement(arr_zero, arr_half=arr_zero, list_steps=[1e80] * 4) is None


def test_taylor_coefficients_checks_centre_before_calling_function() -> None:
    """``math.sin`` would raise its own error at infinity."""
    with pytest.raises(ValueError, match="x must be finite"):
        taylor_coefficients(math.sin, x=math.inf, order=2)
