"""Tests for ``puremaths.numerical.integration``.

Reference values come from three places: closed forms (``math.erf``, antiderivatives of
polynomials), ``scipy.integrate`` as an independent implementation, and exact rational
arithmetic (``fractions``) where uneven spacing makes floating-point oracles unreliable.
"""

from fractions import Fraction
import functools
import math
import sys

import numpy as np
import pytest
from scipy import integrate

from puremaths.numerical.integration import (
    adaptive_simpson,
    cumulative_trapezoid,
    gauss_legendre,
    simpson,
    trapezoid,
)


FLOAT_GAUSSIAN = math.sqrt(math.pi) / 2 * math.erf(1.0)
TUPLE_SAMPLED = (trapezoid, cumulative_trapezoid, simpson)
TUPLE_FUNCTION = (gauss_legendre, adaptive_simpson)


def _bell(x: float) -> float:
    return math.exp(-x * x)


def _random_samples(int_seed: int, *, int_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Return uneven points (rising or falling, neighbouring widths within 10x) and values."""
    cls_rng = np.random.default_rng(seed=int_seed)
    array_steps = np.concatenate([[0.0], cls_rng.uniform(0.1, 1.0, int_points - 1)])
    array_x = cls_rng.uniform(-5, 5) + cls_rng.choice([1.0, -1.0]) * np.cumsum(array_steps)
    return array_x, cls_rng.uniform(-10, 10, int_points)


def _smooth_value(x: float, *, array_c: np.ndarray) -> float:
    """Return a cubic plus a sine plus an exponential, weighted by ``array_c``."""
    float_wave = array_c[2] * math.sin(3 * x + array_c[3])
    return float(array_c[0] + array_c[1] * x**3 + float_wave + array_c[4] * math.exp(x / 2))


def _smooth(int_seed: int) -> tuple:
    """Return a random smooth function and interval."""
    cls_rng = np.random.default_rng(seed=int_seed)
    func = functools.partial(_smooth_value, array_c=cls_rng.uniform(-2, 2, 5))
    return func, float(cls_rng.uniform(-3, 3)), float(cls_rng.uniform(-3, 3))


@pytest.mark.parametrize(
    ("float_result", "float_tol"),
    [
        (trapezoid([_bell(i / 100) for i in range(101)], dx=0.01), 2e-5),
        (simpson([_bell(i / 100) for i in range(101)], dx=0.01), 1e-9),
        (gauss_legendre(_bell, low=0, high=1), 1e-15),
        (adaptive_simpson(_bell, low=0, high=1), 1e-10),
    ],
    ids=["trapezoid", "simpson", "gauss_legendre", "adaptive_simpson"],
)
def test_integration_matches_erf(*, float_result: float, float_tol: float) -> None:
    """Every rule reaches the closed form of the Gaussian integral within its order.

    Parameters
    ----------
    float_result : float
        The rule's estimate of the Gaussian integral.
    float_tol : float
        Absolute tolerance for this case.
    """
    assert float_result == pytest.approx(FLOAT_GAUSSIAN, abs=float_tol, rel=0)


@pytest.mark.parametrize("int_points", [2, 3, 4, 7, 50])
@pytest.mark.parametrize("int_seed", range(10))
def test_trapezoid_rules_match_scipy(*, int_seed: int, int_points: int) -> None:
    """Both trapezoid rules agree with scipy on uneven data, in either direction.

    Parameters
    ----------
    int_seed : int
        Seed of the random case.
    int_points : int
        Number of points or nodes.
    """
    list_x, list_y = _random_samples(int_seed, int_points=int_points)
    list_got = [*cumulative_trapezoid(list_y, x=list_x), trapezoid(list_y, x=list_x)]
    list_want = [
        *integrate.cumulative_trapezoid(list_y, x=list_x),
        integrate.trapezoid(list_y, x=list_x),
    ]
    assert list_got == pytest.approx(list_want, rel=1e-12, abs=1e-11)


@pytest.mark.parametrize("int_points", [3, 4, 5, 6, 51, 52])
@pytest.mark.parametrize("int_seed", range(10))
def test_simpson_matches_scipy(*, int_seed: int, int_points: int) -> None:
    """Odd and even point counts agree with scipy, which uses the same end correction.

    Parameters
    ----------
    int_seed : int
        Seed of the random case.
    int_points : int
        Number of points or nodes.
    """
    list_x, list_y = _random_samples(int_seed, int_points=int_points)
    assert simpson(list_y, x=list_x) == pytest.approx(
        integrate.simpson(list_y, x=list_x), rel=1e-10, abs=1e-9
    )


def _lagrange_area(
    *, tuple_point: tuple, tuple_others: tuple, low: Fraction, high: Fraction
) -> Fraction:
    """Integrate one Lagrange basis parabola, times its value, over ``[low, high]``."""
    (x_i, y_i), (a, b) = tuple_point, tuple_others
    fn_primitive = lambda t: t**3 / 3 - (a + b) * t**2 / 2 + a * b * t  # noqa: E731
    return y_i * (fn_primitive(high) - fn_primitive(low)) / ((x_i - a) * (x_i - b))


def _exact_parabola(*, list_x: list, list_y: list, low: Fraction, high: Fraction) -> Fraction:
    """Integrate the parabola through three points over ``[low, high]`` exactly."""
    return sum(
        _lagrange_area(
            tuple_point=(list_x[i], list_y[i]),
            tuple_others=(list_x[i - 1], list_x[i - 2]),
            low=low,
            high=high,
        )
        for i in range(3)
    )


def _exact_simpson(list_x: list[float], *, list_y: list[float]) -> Fraction:
    """Composite Simpson in rational arithmetic, derived from Lagrange's form."""
    x, y = [Fraction(v) for v in list_x], [Fraction(v) for v in list_y]
    fraction_pairs = sum(
        _exact_parabola(list_x=x[i : i + 3], list_y=y[i : i + 3], low=x[i], high=x[i + 2])
        for i in range(0, len(x) - 2, 2)
    )
    return fraction_pairs + sum(
        _exact_parabola(list_x=x[-3:], list_y=y[-3:], low=x[-2], high=x[-1])
        for _ in range(1 - len(x) % 2)
    )


@pytest.mark.parametrize("int_seed", range(200))
def test_simpson_on_very_uneven_spacing_stays_within_the_documented_error(int_seed: int) -> None:
    """Widths spread over 12 orders of magnitude: rounding grows with their ratio, no more.

    Parameters
    ----------
    int_seed : int
        Seed of the random case.
    """
    cls_rng = np.random.default_rng(seed=int_seed)
    array_widths = 10 ** cls_rng.uniform(-6, 6, cls_rng.integers(2, 8))
    list_x = np.concatenate([[0.0], np.cumsum(array_widths)]).tolist()
    array_noise = cls_rng.uniform(-1, 1, len(list_x))
    list_y = np.where(cls_rng.random(len(list_x)) < 0.5, 1.0, array_noise).tolist()
    array_h = np.diff(list_x)
    float_ratio = float(array_h.max() / array_h.min())
    float_bound = 64 * sys.float_info.epsilon * list_x[-1] * float_ratio
    assert abs(simpson(list_y, x=list_x) - _exact_simpson(list_x, list_y=list_y)) <= float_bound


@pytest.mark.parametrize("int_points", [3, 4])
def test_simpson_integrates_a_constant_exactly_on_extreme_spacing(int_points: int) -> None:
    """A width ratio of 1e17 must not cancel the constant away.

    Parameters
    ----------
    int_points : int
        Number of points or nodes.
    """
    list_x = [0.0, 1e-17, 1.0, 2.0][:int_points]
    assert simpson([1.0] * int_points, x=list_x) == list_x[-1]


@pytest.mark.parametrize("int_points", [3, 5, 11])
def test_simpson_is_exact_on_cubics_with_odd_points(int_points: int) -> None:
    """Evenly spaced pairs integrate cubics exactly (antiderivative of x^3 - 2x + 1).

    Parameters
    ----------
    int_points : int
        Number of points or nodes.
    """
    list_x = np.linspace(-1.0, 3.0, int_points)
    assert simpson(list_x**3 - 2 * list_x + 1, x=list_x) == pytest.approx(16.0, abs=1e-12)


@pytest.mark.parametrize("int_points", [3, 4, 9, 10])
@pytest.mark.parametrize("int_seed", range(5))
def test_simpson_is_exact_on_quadratics_however_spaced(*, int_seed: int, int_points: int) -> None:
    """The end correction for even counts keeps quadratic exactness.

    Parameters
    ----------
    int_seed : int
        Seed of the random case.
    int_points : int
        Number of points or nodes.
    """
    list_x, _ = _random_samples(int_seed, int_points=int_points)
    first, last = list_x[0], list_x[-1]
    float_want = (last**3 - first**3) / 3 + (last - first)
    assert simpson([v * v + 1 for v in list_x], x=list_x) == pytest.approx(float_want, rel=1e-11)


@pytest.mark.parametrize("int_points", [1, 2, 3, 5, 20, 64, 200, 1000])
@pytest.mark.parametrize("int_seed", range(3))
def test_gauss_legendre_matches_scipy_fixed_quad(*, int_seed: int, int_points: int) -> None:
    """Same rule as scipy's ``fixed_quad``, up to the largest supported size.

    Parameters
    ----------
    int_seed : int
        Seed of the random case.
    int_points : int
        Number of points or nodes.
    """
    func, low, high = _smooth(int_seed)
    float_want = integrate.fixed_quad(np.vectorize(func), low, high, n=int_points)[0]
    assert gauss_legendre(func, low=low, high=high, points=int_points) == pytest.approx(
        float_want, rel=1e-11, abs=1e-11
    )


@pytest.mark.parametrize("int_points", range(1, 13))
def test_gauss_legendre_is_exact_to_degree_two_n_minus_one(int_points: int) -> None:
    """The defining property of the rule, against the antiderivative on [0, 2].

    Parameters
    ----------
    int_points : int
        Number of points or nodes.
    """
    int_degree = 2 * int_points - 1
    float_got = gauss_legendre(lambda x: x**int_degree, low=0, high=2, points=int_points)
    assert float_got == pytest.approx(2 ** (int_degree + 1) / (int_degree + 1), rel=1e-13)


@pytest.mark.parametrize("float_tol", [1e-4, 1e-8, 1e-11])
@pytest.mark.parametrize("int_seed", range(30))
def test_adaptive_simpson_matches_scipy_quad(*, int_seed: int, float_tol: float) -> None:
    """On smooth functions it converges, within the tolerance of scipy's ``quad``.

    Parameters
    ----------
    int_seed : int
        Seed of the random case.
    float_tol : float
        Absolute tolerance for this case.
    """
    func, low, high = _smooth(int_seed)
    assert adaptive_simpson(func, low=low, high=high, tol=float_tol) == pytest.approx(
        integrate.quad(func, low, high)[0], abs=float_tol + 1e-12, rel=0
    )


@pytest.mark.parametrize("int_seed", range(30))
def test_adaptive_simpson_resolves_or_rejects_a_peak(int_seed: int) -> None:
    """A peak no narrower than the sample spacing is integrated to tolerance.

    Parameters
    ----------
    int_seed : int
        Seed of the random case.
    """
    cls_rng = np.random.default_rng(seed=int_seed)
    center, width = float(cls_rng.uniform()), float(10 ** cls_rng.uniform(-1.5, 0))
    float_want = (
        width
        * math.sqrt(math.pi)
        / 2
        * (math.erf((1 - center) / width) + math.erf(center / width))
    )
    float_got = adaptive_simpson(
        lambda x: math.exp(-(((x - center) / width) ** 2)), low=0, high=1, tol=1e-8
    )
    assert float_got == pytest.approx(float_want, abs=1e-8, rel=0)


@pytest.mark.parametrize("int_seed", range(10))
def test_adaptive_simpson_raises_at_a_jump(int_seed: int) -> None:
    """A jump never meets the tolerance, so no value is returned.

    Parameters
    ----------
    int_seed : int
        Seed of the random case.
    """
    float_jump = float(np.random.default_rng(seed=int_seed).uniform(0.01, 0.99))
    with pytest.raises(ArithmeticError, match="tolerance not reached"):
        adaptive_simpson(lambda x: float(x > float_jump), low=0, high=1)


@pytest.mark.parametrize(
    "dict_options",
    [{"tol": 1e-300}, {"max_evaluations": 10}],
    ids=["below-rounding", "too-few-evaluations"],
)
def test_adaptive_simpson_raises_when_the_tolerance_is_out_of_reach(dict_options: dict) -> None:
    """An unreachable target raises instead of returning a rough value.

    Parameters
    ----------
    dict_options : dict
        Options passed to the rule.
    """
    with pytest.raises(ArithmeticError, match="tolerance not reached"):
        adaptive_simpson(math.exp, low=0, high=1, **dict_options)


@pytest.mark.parametrize("fn_rule", TUPLE_FUNCTION)
def test_function_rules_reversed_limits_change_the_sign(fn_rule: object) -> None:
    """Swapping the limits negates the result exactly.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    """
    assert fn_rule(math.exp, low=1, high=0) == -fn_rule(math.exp, low=0, high=1)


@pytest.mark.parametrize("fn_rule", TUPLE_FUNCTION)
def test_function_rules_equal_limits_give_zero_without_evaluating(fn_rule: object) -> None:
    """An empty interval is 0.0 even where ``func`` is undefined.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    """
    assert fn_rule(lambda x: 1 / x, low=0, high=0) == 0.0


@pytest.mark.parametrize("fn_rule", TUPLE_SAMPLED)
def test_sampled_rules_reversed_data_change_the_sign(fn_rule: object) -> None:
    """Falling ``x`` integrates backwards.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    """
    list_backward = np.atleast_1d(fn_rule([4.0, 1.0, 0.0], x=[2.0, 1.0, 0.0]))
    list_forward = np.atleast_1d(fn_rule([0.0, 1.0, 4.0], x=[0.0, 1.0, 2.0]))
    assert list_backward[-1] == -list_forward[-1]


@pytest.mark.parametrize("fn_rule", TUPLE_SAMPLED)
@pytest.mark.parametrize(
    "dict_call",
    [
        {"y": [1.0, math.nan, 1.0]},
        {"y": [1.0, math.inf, 1.0]},
        {"y": [1.0]},
        {"y": [[1.0, 2.0, 3.0]]},
        {"y": np.array([1j, 2j, 3j])},
        {"y": [1, 2, 3], "x": [0, 1]},
        {"y": [1, 2, 3], "x": [0, 1, 1]},
        {"y": [1, 2, 3], "x": [0, 2, 1]},
        {"y": [1, 2, 3], "x": [0, math.nan, 2]},
        {"y": [1, 2, 3], "x": [0, 1, math.inf]},
        {"y": [1, 2, 3], "x": [-1.5e308, 0, 1.5e308]},
        {"y": [1, 2, 3], "x": [0, 1, 2], "dx": 1.0},
        {"y": [1, 2, 3], "dx": 0.0},
        {"y": [1, 2, 3], "dx": math.nan},
        {"y": [1, 2, 3], "dx": 1.5e308},
    ],
)
def test_sampled_rules_reject_invalid_input(*, fn_rule: object, dict_call: dict) -> None:
    """Data outside the documented domain raises ``ValueError``.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    dict_call : dict
        Keyword arguments outside the documented domain.
    """
    with pytest.raises(ValueError, match="must|not both"):
        fn_rule(**dict_call)


@pytest.mark.parametrize("fn_rule", TUPLE_SAMPLED)
def test_sampled_rules_raise_on_overflow(fn_rule: object) -> None:
    """Finite samples whose integral is not representable raise.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    """
    with pytest.raises(ArithmeticError):
        fn_rule([1e308, 1e308, 1e308], dx=10.0)


@pytest.mark.parametrize("fn_rule", TUPLE_FUNCTION)
@pytest.mark.parametrize(
    ("func", "low", "high"),
    [
        (math.exp, 0.0, math.inf),
        (math.exp, math.nan, 1.0),
        (lambda _x: math.nan, 0.0, 1.0),
        (lambda _x: math.inf, 0.0, 1.0),
    ],
    ids=["inf-limit", "nan-limit", "nan-value", "inf-value"],
)
def test_function_rules_reject_non_finite(
    *, fn_rule: object, func: object, low: float, high: float
) -> None:
    """Non-finite limits and values raise ``ValueError``.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    func : object
        Function to integrate.
    low : float
        Lower limit.
    high : float
        Upper limit.
    """
    with pytest.raises(ValueError, match="finite"):
        fn_rule(func, low=low, high=high)


@pytest.mark.parametrize("fn_rule", TUPLE_FUNCTION)
def test_function_rules_raise_on_overflow(fn_rule: object) -> None:
    """A finite function whose integral is not representable raises.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    """
    with pytest.raises(ArithmeticError):
        fn_rule(lambda _x: 1e308, low=0, high=10)


@pytest.mark.parametrize(
    ("fn_rule", "dict_options"),
    [
        (gauss_legendre, {"points": 0}),
        (gauss_legendre, {"points": 1001}),
        (adaptive_simpson, {"tol": 0.0}),
        (adaptive_simpson, {"tol": math.inf}),
    ],
    ids=["no-points", "too-many-points", "zero-tol", "infinite-tol"],
)
def test_function_rules_reject_bad_options(*, fn_rule: object, dict_options: dict) -> None:
    """Out-of-range options raise ``ValueError``.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    dict_options : dict
        Options passed to the rule.
    """
    with pytest.raises(ValueError, match="must"):
        fn_rule(math.exp, low=0, high=1, **dict_options)
