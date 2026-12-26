"""Tests for ``puremaths.numerical.integration``.

Reference values come from three places: closed forms (``math.erf``, antiderivatives of
polynomials), ``scipy.integrate`` as an independent implementation, and exact rational
arithmetic (``fractions``) where uneven spacing makes floating-point oracles unreliable.
"""

import contextlib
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
    ("fn_estimate", "float_tol"),
    [
        (functools.partial(trapezoid, [_bell(i / 100) for i in range(101)], dx=0.01), 2e-5),
        (functools.partial(simpson, [_bell(i / 100) for i in range(101)], dx=0.01), 1e-9),
        (functools.partial(gauss_legendre, _bell, low=0, high=1), 1e-15),
        (functools.partial(adaptive_simpson, _bell, low=0, high=1), 1e-10),
    ],
    ids=["trapezoid", "simpson", "gauss_legendre", "adaptive_simpson"],
)
def test_integration_matches_erf(*, fn_estimate: functools.partial, float_tol: float) -> None:
    """Every rule reaches the closed form of the Gaussian integral within its order.

    Parameters
    ----------
    fn_estimate : functools.partial
        The rule bound to the Gaussian integral.
    float_tol : float
        Absolute tolerance for this case.
    """
    assert fn_estimate() == pytest.approx(FLOAT_GAUSSIAN, abs=float_tol, rel=0)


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
    """At the default tolerance a jump is not accepted, so no value is returned.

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
    [{"tol": 1e-300}, {"max_evaluations": 65}],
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
def test_sampled_rules_reject_complex_samples(fn_rule: object) -> None:
    """Complex samples are refused as a wrong type, as by every array parameter.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    """
    with pytest.raises(TypeError, match="complex values are not accepted"):
        fn_rule(np.array([1j, 2j, 3j]))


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
        (adaptive_simpson, {"max_evaluations": 64}),
        (adaptive_simpson, {"max_evaluations": 1}),
        (adaptive_simpson, {"max_evaluations": 0}),
    ],
    ids=[
        "no-points",
        "too-many-points",
        "zero-tol",
        "infinite-tol",
        "one-below-minimum",
        "one-evaluation",
        "no-evaluations",
    ],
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


def _returned(fn_rule: object, **dict_call: object) -> list:
    """Return ``[result]``, or ``[]`` when the rule refuses with a documented error."""
    list_result = []
    with contextlib.suppress(ValueError, ArithmeticError):
        list_result.append(fn_rule(**dict_call))
    return list_result


def _keep(array_x: np.ndarray, *, array_y: np.ndarray) -> None:
    """Leave the samples valid."""


def _spoil_value(_array_x: np.ndarray, *, array_y: np.ndarray) -> None:
    """Put a NaN in the values."""
    array_y[0] = math.nan


def _spoil_point(array_x: np.ndarray, *, array_y: np.ndarray) -> None:
    """Put an infinity in the points."""
    array_x[0] = math.inf


def _repeat_point(array_x: np.ndarray, *, array_y: np.ndarray) -> None:
    """Repeat the last point."""
    array_x[-1] = array_x[-2]


def _turn_back(array_x: np.ndarray, *, array_y: np.ndarray) -> None:
    """Send the last point behind the first."""
    array_x[-1] = 2 * array_x[0] - array_x[1]


TUPLE_SPOIL = (_keep,) * 6 + (_spoil_value, _spoil_point, _repeat_point, _turn_back)


def _wild_samples(int_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return samples at any scale from 1e-100 to 1e100, sometimes invalid."""
    cls_rng = np.random.default_rng(seed=int_seed)
    int_points = int(cls_rng.integers(2, 10))
    float_width, float_height = 10 ** cls_rng.uniform(-100, 100, 2)
    array_steps = np.concatenate([[0.0], cls_rng.uniform(0.1, 1.0, int_points - 1)])
    array_x = cls_rng.choice([1.0, -1.0]) * float_width * np.cumsum(array_steps)
    array_y = float_height * cls_rng.uniform(-1, 1, int_points)
    TUPLE_SPOIL[cls_rng.integers(len(TUPLE_SPOIL))](array_x, array_y=array_y)
    return array_x, array_y


def _sampled_ratios(fn_rule: object, *, fn_oracle: object, int_seed: int) -> list[float]:
    """Return the disagreement over the stated tolerance, or ``[]`` for a refused case."""
    array_x, array_y = _wild_samples(int_seed)
    return [
        float(np.max(np.abs(result - fn_oracle(array_y, x=array_x))))
        / float(1e-10 * np.ptp(array_x) * np.abs(array_y).max())
        for result in _returned(fn_rule, y=array_y, x=array_x)
    ]


@pytest.mark.parametrize(
    ("fn_rule", "fn_oracle"),
    [
        (trapezoid, integrate.trapezoid),
        (cumulative_trapezoid, integrate.cumulative_trapezoid),
        (simpson, integrate.simpson),
    ],
    ids=["trapezoid", "cumulative_trapezoid", "simpson"],
)
def test_sampled_rules_raise_or_agree_with_scipy(*, fn_rule: object, fn_oracle: object) -> None:
    """A call raises, or agrees with scipy within 1e-10 of span times largest value.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    fn_oracle : object
        The scipy rule.
    """
    list_ratio = [
        ratio
        for int_seed in range(500)
        for ratio in _sampled_ratios(fn_rule, fn_oracle=fn_oracle, int_seed=int_seed)
    ]
    assert 250 <= sum(ratio <= 1 for ratio in list_ratio) == len(list_ratio)


def _gauss_ratios(int_seed: int) -> list[float]:
    """Return the disagreement with ``fixed_quad`` over the stated tolerance."""
    cls_rng = np.random.default_rng(seed=int_seed)
    func, low, high = _smooth(int_seed)
    float_scale = float(cls_rng.choice([10 ** cls_rng.uniform(-200, 200), 1e308, math.nan]))
    int_points = int(cls_rng.integers(1, 100))
    fn_scaled = lambda x: float_scale * func(x)  # noqa: E731
    return [
        abs(result - float_scale * float_unscaled) / (1e-11 * float_scale * abs(high - low) * 30)
        for result in _returned(
            gauss_legendre, func=fn_scaled, low=low, high=high, points=int_points
        )
        for float_unscaled in integrate.fixed_quad(np.vectorize(func), low, high, n=int_points)[:1]
    ]


def test_gauss_legendre_raises_or_agrees_with_scipy() -> None:
    """A call raises, or agrees with ``fixed_quad`` to 1e-11 of the integrand's size."""
    list_ratio = [ratio for int_seed in range(300) for ratio in _gauss_ratios(int_seed)]
    assert 100 <= sum(ratio <= 1 for ratio in list_ratio) == len(list_ratio)


def _smooth_case(cls_rng: np.random.Generator) -> tuple:
    """Return a smooth integrand with its limits and no break points."""
    func, low, high = _smooth(int(cls_rng.integers(10_000)))
    return func, low, high, None


def _end_singular_value(x: float, *, power: float) -> float:
    """Return ``x**power``, and 0 at the origin."""
    return float(x != 0) and x**power


def _end_case(cls_rng: np.random.Generator) -> tuple:
    """Return a power with an unbounded value or slope at the origin."""
    func = functools.partial(_end_singular_value, power=float(cls_rng.uniform(-0.2, 2)))
    return func, 0.0, 1.0, None


def _cusp_case(cls_rng: np.random.Generator) -> tuple:
    """Return ``|x - c|**p``, with a cusp inside the interval."""
    center, power = float(cls_rng.uniform()), float(cls_rng.uniform(0.25, 1))
    return (lambda x: abs(x - center) ** power), 0.0, 1.0, [center]


def _jump_case(cls_rng: np.random.Generator) -> tuple:
    """Return a step function."""
    center = float(cls_rng.uniform())
    return (lambda x: float(x > center)), 0.0, 1.0, [center]


def _peak_case(cls_rng: np.random.Generator) -> tuple:
    """Return a Gaussian peak no narrower than 1/32 of the interval."""
    center, width = float(cls_rng.uniform()), float(10 ** cls_rng.uniform(-1.5, 0))
    return (lambda x: math.exp(-(((x - center) / width) ** 2))), 0.0, 1.0, [center]


def _adaptive_ratios(fn_case: object, *, int_seed: int, float_factor: float) -> list[float]:
    """Return the disagreement with ``quad`` over ``float_factor * tol``."""
    cls_rng = np.random.default_rng(seed=int_seed)
    func, low, high, list_break = fn_case(cls_rng)
    float_tol = float(10 ** cls_rng.uniform(-10, -2))
    return [
        abs(
            result
            - integrate.quad(
                func, low, high, points=list_break, epsabs=1e-13, epsrel=1e-13, limit=200
            )[0]
        )
        / (float_factor * float_tol)
        for result in _returned(adaptive_simpson, func=func, low=low, high=high, tol=float_tol)
    ]


@pytest.mark.parametrize(
    ("fn_case", "float_factor", "int_min"),
    [
        (_smooth_case, 2, 190),
        (_peak_case, 2, 190),
        (_end_case, 2, 150),
        (_cusp_case, 30, 100),
        (_jump_case, 30, 5),
    ],
    ids=["smooth", "peak", "end-singularity", "cusp", "jump"],
)
def test_adaptive_simpson_raises_or_agrees_with_scipy(
    *, fn_case: object, float_factor: float, int_min: int
) -> None:
    """A call raises, or agrees with ``quad`` within a stated multiple of ``tol``.

    Parameters
    ----------
    fn_case : object
        Builder of one random integrand.
    float_factor : float
        Allowed multiple of ``tol``.
    int_min : int
        Fewest cases, of 200, that must return a value.
    """
    list_ratio = [
        ratio
        for int_seed in range(200)
        for ratio in _adaptive_ratios(fn_case, int_seed=int_seed, float_factor=float_factor)
    ]
    assert int_min <= sum(ratio <= 1 for ratio in list_ratio) == len(list_ratio)


@pytest.mark.parametrize("fn_rule", TUPLE_FUNCTION)
def test_function_rules_accept_numpy_scalars(fn_rule: object) -> None:
    """``np.float64`` limits are floats and integrate like them.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    """
    float_got = fn_rule(math.exp, low=np.float64(0), high=np.float64(1))
    assert float_got == fn_rule(math.exp, low=0, high=1)


def test_adaptive_simpson_accepts_a_numpy_tolerance() -> None:
    """A ``np.float64`` tolerance is a float too."""
    float_got = adaptive_simpson(math.exp, low=0, high=1, tol=np.float64(1e-8))
    assert float_got == pytest.approx(math.e - 1, abs=1e-8, rel=0)


@pytest.mark.parametrize("fn_rule", TUPLE_FUNCTION)
@pytest.mark.parametrize(
    "value",
    [1j, complex(1, 0), np.complex128(1 + 2j), np.complex64(1), np.array(1 + 0j)],
    ids=["imaginary", "python-real", "complex128", "complex64-real", "array-real"],
)
def test_function_rules_reject_complex_values(*, fn_rule: object, value: object) -> None:
    """A complex callback value raises, even with a zero imaginary part.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    value : object
        What the integrand returns.
    """
    with pytest.raises(TypeError, match="returned a complex value"):
        fn_rule(lambda _x: value, low=0, high=1)


@pytest.mark.parametrize(
    ("dx", "float_want"),
    [(2, 4.0), (np.int8(100), 200.0), (2**62, 2.0**63), (2**63, 2.0**64)],
    ids=["int", "numpy-int8", "sum-past-int64", "int-past-int64"],
)
def test_simpson_takes_an_integer_spacing_as_a_float(*, dx: int, float_want: float) -> None:
    """An integer ``dx`` never wraps around in integer arithmetic.

    Parameters
    ----------
    dx : int
        Constant spacing.
    float_want : float
        Integral of 1 over two intervals.
    """
    assert simpson([1, 1, 1], dx=dx) == float_want


@pytest.mark.parametrize(
    ("func", "low", "high", "float_want"),
    [
        (math.exp, 1.0, 1.0 + 1e-15, math.e * ((1.0 + 1e-15) - 1.0)),
        (math.exp, 1.0, math.nextafter(1.0, 2.0), math.e * sys.float_info.epsilon),
        (math.ceil, 1e16, 1e16 + 8, 8e16 + 32),
    ],
    ids=["few-floats", "adjacent-floats", "large-limits"],
)
def test_adaptive_simpson_integrates_a_very_short_interval(
    *, func: object, low: float, high: float, float_want: float
) -> None:
    """An interval too short to bisect is accepted when its samples meet the tolerance.

    Parameters
    ----------
    func : object
        Function to integrate.
    low : float
        Lower limit.
    high : float
        Upper limit.
    float_want : float
        The integral.
    """
    float_tol = 1e-10 if float_want < 1 else 1e3
    float_got = adaptive_simpson(func, low=low, high=high, tol=float_tol)
    assert float_got == pytest.approx(float_want, rel=1e-12, abs=0)


def test_adaptive_simpson_raises_on_a_short_interval_that_can_miss_the_tolerance() -> None:
    """A jump inside an interval too short to bisect is refused when it can exceed ``tol``."""
    with pytest.raises(ArithmeticError, match="cannot be split further"):
        adaptive_simpson(lambda x: float(x > 1.0), low=1.0, high=1.0 + 1e-15, tol=1e-300)


def test_adaptive_simpson_needs_only_the_minimum_evaluations_for_a_line() -> None:
    """The smallest accepted ``max_evaluations`` is enough when nothing needs refining."""
    assert adaptive_simpson(lambda x: x, low=0, high=1, max_evaluations=65) == 0.5


@pytest.mark.parametrize("int_seed", range(100))
def test_gauss_legendre_reversal_is_exact_on_random_cases(int_seed: int) -> None:
    """Swapping the limits negates the result bit for bit.

    Parameters
    ----------
    int_seed : int
        Seed of the random case.
    """
    func, low, high = _smooth(int_seed)
    int_points = 1 + int_seed % 40
    float_back = gauss_legendre(func, low=high, high=low, points=int_points)
    assert float_back == -gauss_legendre(func, low=low, high=high, points=int_points)


def test_gauss_legendre_returns_a_representable_integral_of_huge_values() -> None:
    """The weighted sum does not overflow before the short interval scales it down."""
    float_got = gauss_legendre(lambda _x: 1e308, low=0, high=1e-3)
    assert float_got == pytest.approx(1e305, rel=1e-12, abs=0)


def test_adaptive_simpson_integrates_zero_over_a_span_that_overflows() -> None:
    """``high - low`` is infinite here, and the integral is still 0."""
    assert adaptive_simpson(lambda _x: 0.0, low=-1e308, high=1e308) == 0.0


FLOAT_ULP = math.ulp(0.0)


@pytest.mark.parametrize(
    ("fn_estimate", "float_want"),
    [
        (functools.partial(trapezoid, [FLOAT_ULP] * 3, dx=5e307), 2 * 5e307 * FLOAT_ULP),
        (functools.partial(trapezoid, [FLOAT_ULP] * 4, dx=5e307), 3 * 5e307 * FLOAT_ULP),
        (functools.partial(simpson, [FLOAT_ULP] * 3, dx=5e307), 2 * 5e307 * FLOAT_ULP),
        (functools.partial(simpson, [FLOAT_ULP] * 4, dx=5e307), 3 * 5e307 * FLOAT_ULP),
        (
            functools.partial(gauss_legendre, lambda _x: 1e308, low=0, high=2 * FLOAT_ULP),
            1e308 * (2 * FLOAT_ULP),
        ),
        (
            functools.partial(gauss_legendre, lambda _x: FLOAT_ULP, low=0, high=1e308, points=3),
            1e308 * FLOAT_ULP,
        ),
        (
            functools.partial(
                adaptive_simpson, lambda _x: 1e308, low=0, high=FLOAT_ULP, tol=1e-30
            ),
            1e308 * FLOAT_ULP,
        ),
        (
            functools.partial(adaptive_simpson, lambda _x: FLOAT_ULP, low=0, high=1e308),
            1e308 * FLOAT_ULP,
        ),
    ],
    ids=[
        "trapezoid-3",
        "trapezoid-4",
        "simpson-3",
        "simpson-4",
        "gauss-tiny-interval",
        "gauss-tiny-values",
        "adaptive-tiny-interval",
        "adaptive-tiny-values",
    ],
)
def test_rules_keep_subnormal_values_and_widths(
    *, fn_estimate: functools.partial, float_want: float
) -> None:
    """A representable integral of subnormal samples or widths is not lost.

    Parameters
    ----------
    fn_estimate : functools.partial
        The rule bound to a constant integrand.
    float_want : float
        Constant times width.
    """
    assert fn_estimate() == pytest.approx(float_want, rel=1e-12, abs=0)


def test_cumulative_trapezoid_keeps_subnormal_samples() -> None:
    """Every running entry keeps the scale of the samples."""
    array_got = cumulative_trapezoid([FLOAT_ULP] * 3, dx=5e307)
    assert array_got.tolist() == pytest.approx(
        [5e307 * FLOAT_ULP, 2 * 5e307 * FLOAT_ULP], rel=1e-12, abs=0
    )


@pytest.mark.parametrize(
    "fn_estimate",
    [
        functools.partial(trapezoid, [1e-200] * 3, dx=1e-200),
        functools.partial(cumulative_trapezoid, [1e-200] * 3, dx=1e-200),
        functools.partial(simpson, [1e-200] * 3, dx=1e-200),
        functools.partial(gauss_legendre, lambda _x: 1e-200, low=0, high=1e-200),
        functools.partial(adaptive_simpson, lambda _x: 1e-200, low=0, high=1e-200),
    ],
    ids=["trapezoid", "cumulative_trapezoid", "simpson", "gauss_legendre", "adaptive_simpson"],
)
def test_rules_raise_instead_of_returning_an_underflowed_zero(
    fn_estimate: functools.partial,
) -> None:
    """An integral of 1e-400 has no float, so it is not reported as 0.

    Parameters
    ----------
    fn_estimate : functools.partial
        The rule bound to the integrand.
    """
    with pytest.raises(ArithmeticError, match="underflows"):
        fn_estimate()


def test_gauss_legendre_never_evaluates_a_limit() -> None:
    """With one float between the limits, every node is moved onto it."""
    float_high = 1 + 2**-51
    float_got = gauss_legendre(lambda x: 1 / ((x - 1) * (float_high - x)), low=1, high=float_high)
    assert float_got == pytest.approx(2.0**-51 * 2.0**104, rel=1e-12, abs=0)


def test_gauss_legendre_raises_when_no_float_lies_inside() -> None:
    """Adjacent limits leave nowhere to evaluate."""
    with pytest.raises(ArithmeticError, match="strictly between"):
        gauss_legendre(lambda x: 1 / (x - 1), low=1, high=1 + 2**-52, points=1)


@pytest.mark.parametrize("fn_rule", TUPLE_FUNCTION)
@pytest.mark.parametrize("value", [np.array([[1.0]]), np.array([1.0])], ids=["1x1", "length-1"])
def test_function_rules_reject_non_scalar_values(*, fn_rule: object, value: np.ndarray) -> None:
    """An array is not read as a number, whatever the NumPy version allows.

    Parameters
    ----------
    fn_rule : object
        The integration rule under test.
    value : np.ndarray
        What the integrand returns.
    """
    with pytest.raises(ValueError, match="must return a scalar"):
        fn_rule(lambda _x: value, low=0, high=1)
