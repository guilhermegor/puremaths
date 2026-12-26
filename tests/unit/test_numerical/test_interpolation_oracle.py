"""Interpolation against ``scipy.interpolate`` as the oracle, over seeded random knots."""

from collections.abc import Callable
from contextlib import suppress
from fractions import Fraction
import functools
import math
import sys

import numpy as np
from numpy.typing import NDArray
import pytest
from scipy.interpolate import BarycentricInterpolator, CubicSpline, interp1d, lagrange

from puremaths.numerical.interpolation import (
    cubic_spline,
    lagrange_interpolation,
    linear_interpolation,
    nearest_interpolation,
    newton_interpolation,
)


INT_TRIALS = 200
FLOAT_TOLERANCE = 1e-8


def _clip_to_knots(
    arr_q: NDArray[np.float64], *, arr_x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Clip the queries to the knot range.

    Parameters
    ----------
    arr_q : NDArray[np.float64]
        Queries.
    arr_x : NDArray[np.float64]
        Increasing knots.

    Returns
    -------
    NDArray[np.float64]
        Clipped queries.
    """
    return np.clip(arr_q, arr_x[0], arr_x[-1])


def _keep_queries(
    arr_q: NDArray[np.float64], *, arr_x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the queries unchanged.

    Parameters
    ----------
    arr_q : NDArray[np.float64]
        Queries.
    arr_x : NDArray[np.float64]
        Increasing knots.

    Returns
    -------
    NDArray[np.float64]
        The queries.
    """
    return arr_q


_QUERY_PREPARERS = {"raise": _clip_to_knots, "clamp": _keep_queries, "extrapolate": _keep_queries}
_SPLINE_ORACLE_POINTS = {
    "raise": _keep_queries,
    "clamp": _clip_to_knots,
    "extrapolate": _keep_queries,
}
_ORACLE_BOUNDARIES = {
    "natural": lambda float_start, float_end: "natural",
    "clamped": lambda float_start, float_end: ((1, float_start), (1, float_end)),
}


def _random_data(
    *, int_seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Draw 2 to 8 uneven knots, their ordinates and queries reaching past both ends.

    Parameters
    ----------
    int_seed : int
        Seed of the trial.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]
        Increasing knots, ordinates, queries and the knot spacing scale.
    """
    cls_rng = np.random.default_rng(int_seed)
    int_n = int(cls_rng.integers(2, 9))
    float_scale = 10.0 ** int(cls_rng.integers(-3, 4))
    arr_x = np.cumsum(cls_rng.uniform(0.5, 1.5, int_n)) * float_scale
    arr_y = cls_rng.uniform(-10.0, 10.0, int_n)
    float_span = arr_x[-1] - arr_x[0]
    arr_q = cls_rng.uniform(arr_x[0] - 0.2 * float_span, arr_x[-1] + 0.2 * float_span, 20)
    return arr_x, arr_y, arr_q, float_scale


def _error(
    arr_got: NDArray[np.float64], *, arr_want: NDArray[np.float64], float_floor: float
) -> float:
    """Return the worst difference, relative to the larger of the data and result magnitudes.

    Parameters
    ----------
    arr_got : NDArray[np.float64]
        puremaths result.
    arr_want : NDArray[np.float64]
        SciPy result.
    float_floor : float
        Magnitude of the data, so that an exact zero is not compared with rounding noise.

    Returns
    -------
    float
        The scaled error.
    """
    float_error = np.max(np.abs(arr_got - arr_want)) / max(np.max(np.abs(arr_want)), float_floor)
    return float(np.nan_to_num(float_error, nan=np.inf))


def _piecewise_error(
    *,
    fn_method: Callable[..., NDArray[np.float64]],
    str_kind: str,
    str_policy: str,
    int_seed: int,
) -> float:
    """Return the error of one linear or nearest trial against ``interp1d``.

    ``interp1d`` extends the last segment (linear) or repeats the end ordinate (nearest); for
    ``clamp`` it is queried at the clipped points.

    Parameters
    ----------
    fn_method : Callable[..., NDArray[np.float64]]
        puremaths function.
    str_kind : str
        Matching ``interp1d`` kind.
    str_policy : str
        Extrapolation policy.
    int_seed : int
        Seed of the trial.

    Returns
    -------
    float
        The scaled error.
    """
    arr_x, arr_y, arr_q, _ = _random_data(int_seed=int_seed)
    arr_q = _QUERY_PREPARERS[str_policy](arr_q, arr_x=arr_x)
    arr_at = _SPLINE_ORACLE_POINTS[str_policy](arr_q, arr_x=arr_x)
    fn_oracle = interp1d(arr_x, arr_y, kind=str_kind, fill_value="extrapolate")
    arr_got = fn_method(arr_x, arr_y=arr_y, arr_x_new=arr_q, str_extrapolation=str_policy)
    return _error(arr_got, arr_want=fn_oracle(arr_at), float_floor=10.0)


def _polynomial_error(*, fn_method: Callable[..., NDArray[np.float64]], int_seed: int) -> float:
    """Return the error of one Lagrange or Newton trial against SciPy's barycentric form.

    Parameters
    ----------
    fn_method : Callable[..., NDArray[np.float64]]
        puremaths function.
    int_seed : int
        Seed of the trial.

    Returns
    -------
    float
        The scaled error.
    """
    arr_x, arr_y, arr_q, _ = _random_data(int_seed=int_seed)
    fn_oracle = BarycentricInterpolator(arr_x, arr_y, random_state=0)
    arr_got = fn_method(arr_x, arr_y=arr_y, arr_x_new=arr_q)
    return _error(arr_got, arr_want=fn_oracle(arr_q), float_floor=10.0)


def _spline_error(
    *, int_derivative: int, str_boundary: str, str_policy: str, int_seed: int
) -> float:
    """Return the error of one spline trial against ``CubicSpline``.

    Parameters
    ----------
    int_derivative : int
        Derivative order.
    str_boundary : str
        Boundary condition.
    str_policy : str
        Extrapolation policy.
    int_seed : int
        Seed of the trial.

    Returns
    -------
    float
        The scaled error.
    """
    arr_x, arr_y, arr_q, float_scale = _random_data(int_seed=int_seed)
    arr_q = _QUERY_PREPARERS[str_policy](arr_q, arr_x=arr_x)
    float_start, float_end = arr_y[:2] / float_scale
    obj_oracle = CubicSpline(
        arr_x, arr_y, bc_type=_ORACLE_BOUNDARIES[str_boundary](float_start, float_end)
    )
    arr_got = cubic_spline(
        arr_x,
        arr_y=arr_y,
        arr_x_new=arr_q,
        str_boundary=str_boundary,
        float_slope_start=float(float_start),
        float_slope_end=float(float_end),
        int_derivative=int_derivative,
        str_extrapolation=str_policy,
    )
    arr_at = _SPLINE_ORACLE_POINTS[str_policy](arr_q, arr_x=arr_x)
    return _error(
        arr_got,
        arr_want=obj_oracle(arr_at, int_derivative),
        float_floor=10.0 / float_scale**int_derivative,
    )


def _extreme_error(
    *, fn_method: Callable[..., NDArray[np.float64]], fn_oracle: Callable, int_seed: int
) -> float | None:
    """Return the error at a spacing of 2**-1000 to 2**1000, ``None`` when rejected.

    Values do not depend on the knot scale, so SciPy on the unit grid is the oracle.

    Parameters
    ----------
    fn_method : Callable[..., NDArray[np.float64]]
        puremaths function.
    fn_oracle : Callable
        Builds the SciPy interpolant from knots and ordinates.
    int_seed : int
        Seed of the trial.

    Returns
    -------
    float | None
        The scaled error, or ``None`` after a ``ValueError``.
    """
    cls_rng = np.random.default_rng(int_seed)
    int_n = int(cls_rng.integers(2, 8))
    arr_u = np.cumsum(cls_rng.uniform(0.5, 1.5, int_n))
    arr_y = cls_rng.uniform(-10.0, 10.0, int_n)
    arr_q = cls_rng.uniform(arr_u[0], arr_u[-1], 10)
    float_scale = 2.0 ** int(cls_rng.integers(-1000, 1000))
    arr_want = fn_oracle(arr_u, arr_y)(arr_q)
    arr_got = None
    with suppress(ValueError):
        arr_got = fn_method(arr_u * float_scale, arr_y=arr_y, arr_x_new=arr_q * float_scale)
    return None if arr_got is None else _error(arr_got, arr_want=arr_want, float_floor=10.0)


@pytest.mark.parametrize(
    ("fn_method", "str_kind"),
    [(linear_interpolation, "linear"), (nearest_interpolation, "nearest")],
)
@pytest.mark.parametrize("str_policy", ["raise", "clamp", "extrapolate"])
def test_piecewise_matches_interp1d(
    *, fn_method: Callable[..., NDArray[np.float64]], str_kind: str, str_policy: str
) -> None:
    """Every extrapolation policy agrees with the ``interp1d`` equivalent.

    Parameters
    ----------
    fn_method : Callable[..., NDArray[np.float64]]
        puremaths function.
    str_kind : str
        Matching ``interp1d`` kind.
    str_policy : str
        Extrapolation policy.
    """
    float_worst = max(
        _piecewise_error(
            fn_method=fn_method, str_kind=str_kind, str_policy=str_policy, int_seed=int_seed
        )
        for int_seed in range(INT_TRIALS)
    )
    assert float_worst <= FLOAT_TOLERANCE


@pytest.mark.parametrize("fn_method", [lagrange_interpolation, newton_interpolation])
def test_polynomial_forms_match_barycentric(
    *, fn_method: Callable[..., NDArray[np.float64]]
) -> None:
    """Both polynomial forms agree with SciPy's barycentric evaluation.

    Parameters
    ----------
    fn_method : Callable[..., NDArray[np.float64]]
        puremaths function.
    """
    float_worst = max(
        _polynomial_error(fn_method=fn_method, int_seed=int_seed) for int_seed in range(INT_TRIALS)
    )
    assert float_worst <= FLOAT_TOLERANCE


def test_lagrange_interpolation_matches_scipy_lagrange() -> None:
    """``scipy.interpolate.lagrange``, the function replaced, gives the same parabola."""
    list_x, list_y = [0.0, 0.5, 2.0], [1.0, -1.0, 4.0]
    arr_q = np.linspace(-1.0, 3.0, 9)
    np.testing.assert_allclose(
        lagrange_interpolation(list_x, arr_y=list_y, arr_x_new=arr_q),
        lagrange(list_x, list_y)(arr_q),
        atol=1e-12,
    )


@pytest.mark.parametrize("str_boundary", ["natural", "clamped"])
@pytest.mark.parametrize(
    ("str_policy", "int_derivative"),
    [
        ("raise", 0),
        ("raise", 1),
        ("raise", 2),
        ("clamp", 0),
        ("extrapolate", 0),
        ("extrapolate", 1),
        ("extrapolate", 2),
    ],
)
def test_cubic_spline_matches_scipy(
    *, int_derivative: int, str_boundary: str, str_policy: str
) -> None:
    """Values and derivatives agree with ``CubicSpline`` under every policy and boundary.

    Parameters
    ----------
    int_derivative : int
        Derivative order.
    str_boundary : str
        Boundary condition.
    str_policy : str
        Extrapolation policy.
    """
    float_worst = max(
        _spline_error(
            int_derivative=int_derivative,
            str_boundary=str_boundary,
            str_policy=str_policy,
            int_seed=int_seed,
        )
        for int_seed in range(INT_TRIALS)
    )
    assert float_worst <= FLOAT_TOLERANCE


@pytest.mark.parametrize(
    ("fn_method", "fn_oracle"),
    [
        (linear_interpolation, interp1d),
        (lagrange_interpolation, BarycentricInterpolator),
        (newton_interpolation, BarycentricInterpolator),
        (cubic_spline, lambda arr_x, arr_y: CubicSpline(arr_x, arr_y, bc_type="natural")),
    ],
    ids=["linear", "lagrange", "newton", "spline"],
)
def test_extreme_spacing_is_accepted_and_agrees_with_the_unit_grid(
    *, fn_method: Callable[..., NDArray[np.float64]], fn_oracle: Callable
) -> None:
    """Every one of the seeded grids is accepted, and agrees with the oracle.

    Parameters
    ----------
    fn_method : Callable[..., NDArray[np.float64]]
        puremaths function.
    fn_oracle : Callable
        Builds the SciPy interpolant.
    """
    list_outcomes = [
        _extreme_error(fn_method=fn_method, fn_oracle=fn_oracle, int_seed=int_seed)
        for int_seed in range(INT_TRIALS)
    ]
    arr_errors = np.array(list_outcomes, dtype=np.float64)
    arr_compared = arr_errors[~np.isnan(arr_errors)]
    tuple_verdict = (
        arr_compared.size == INT_TRIALS,
        bool(np.all(arr_compared <= FLOAT_TOLERANCE)),
    )
    assert tuple_verdict == (True, True)


def _exact_polynomial(*, list_x: list[Fraction], list_y: list[Fraction], cls_q: Fraction) -> float:
    """Evaluate the Lagrange formula in rational arithmetic.

    Parameters
    ----------
    list_x : list[Fraction]
        Knots.
    list_y : list[Fraction]
        Ordinates.
    cls_q : Fraction
        Query.

    Returns
    -------
    float
        The correctly rounded value.
    """
    return float(
        sum(
            cls_y
            * math.prod((cls_q - cls_m) / (cls_x - cls_m) for cls_m in list_x if cls_m != cls_x)
            for cls_x, cls_y in zip(list_x, list_y, strict=True)
        )
    )


def _exact_natural_spline(
    *, list_x: list[Fraction], list_y: list[Fraction], cls_q: Fraction
) -> float:
    """Evaluate a three-knot natural spline to the right of its knots, in rational arithmetic.

    The only unknown moment is the middle one, ``M1 = 3 (s1 - s0) / (h0 + h1)``.

    Parameters
    ----------
    list_x : list[Fraction]
        Three increasing knots.
    list_y : list[Fraction]
        Ordinates.
    cls_q : Fraction
        Query right of the last knot.

    Returns
    -------
    float
        The correctly rounded value.
    """
    cls_h0, cls_h1 = list_x[1] - list_x[0], list_x[2] - list_x[1]
    cls_slopes = (list_y[2] - list_y[1]) / cls_h1 - (list_y[1] - list_y[0]) / cls_h0
    cls_m1 = 3 * cls_slopes / (cls_h0 + cls_h1)
    cls_b = (cls_q - list_x[1]) / cls_h1
    cls_a = 1 - cls_b
    cls_bend = (cls_a**3 - cls_a) * cls_m1 * cls_h1**2 / 6
    return float(cls_a * list_y[1] + cls_b * list_y[2] + cls_bend)


def _far_error(
    *,
    fn_method: Callable[..., NDArray[np.float64]],
    fn_exact: Callable,
    dict_policy: dict[str, str],
    int_seed: int,
) -> float:
    """Return the error of one query 1e-1 to 1e60 knot spans beyond the last knot.

    Parameters
    ----------
    fn_method : Callable[..., NDArray[np.float64]]
        puremaths function.
    fn_exact : Callable
        Rational oracle.
    dict_policy : dict[str, str]
        Arguments that allow extrapolation.
    int_seed : int
        Seed of the trial.

    Returns
    -------
    float
        The scaled error.
    """
    cls_rng = np.random.default_rng(int_seed)
    arr_x = np.cumsum(cls_rng.uniform(0.1, 1.5, 3))
    arr_y = cls_rng.uniform(-10.0, 10.0, 3)
    arr_y = [arr_y, np.full(3, arr_y[0]), 2.0 * arr_x + 1.0][int_seed % 3]
    float_q = float(arr_x[-1] + 10.0 ** cls_rng.uniform(-1.0, 60.0))
    float_want = fn_exact(
        list_x=[Fraction(float(float_x)) for float_x in arr_x],
        list_y=[Fraction(float(float_y)) for float_y in arr_y],
        cls_q=Fraction(float_q),
    )
    arr_got = fn_method(arr_x, arr_y=arr_y, arr_x_new=float_q, **dict_policy)
    return _error(arr_got, arr_want=np.asarray(float_want), float_floor=10.0)


@pytest.mark.parametrize(
    ("fn_method", "fn_exact", "dict_policy"),
    [
        (lagrange_interpolation, _exact_polynomial, {}),
        (newton_interpolation, _exact_polynomial, {}),
        (cubic_spline, _exact_natural_spline, {"str_extrapolation": "extrapolate"}),
    ],
    ids=["lagrange", "newton", "spline"],
)
def test_far_extrapolation_agrees_with_rational_arithmetic(
    *,
    fn_method: Callable[..., NDArray[np.float64]],
    fn_exact: Callable,
    dict_policy: dict[str, str],
) -> None:
    """However far the query, every value is returned and is accurate.

    Parameters
    ----------
    fn_method : Callable[..., NDArray[np.float64]]
        puremaths function.
    fn_exact : Callable
        Rational oracle.
    dict_policy : dict[str, str]
        Arguments that allow extrapolation.
    """
    arr_errors = np.array(
        [
            _far_error(
                fn_method=fn_method, fn_exact=fn_exact, dict_policy=dict_policy, int_seed=int_seed
            )
            for int_seed in range(INT_TRIALS)
        ]
    )
    assert np.all(arr_errors <= FLOAT_TOLERANCE)


def _midpoint_cases(*, int_seed: int) -> list[tuple[float, float, float]]:
    """Return ``(low, high, query)`` triples at and next to the midpoint of one random pair.

    Parameters
    ----------
    int_seed : int
        Seed of the trial; the pair is tiny, huge, adjacent or ordinary.

    Returns
    -------
    list[tuple[float, float, float]]
        Triples whose query lies on or beside the midpoint.
    """
    cls_rng = np.random.default_rng(int_seed)
    float_scale = float(cls_rng.choice([5e-324, 1e-310, 1e-200, 1.0, 1e16, 1e200, 8e307]))
    float_a, float_b = cls_rng.uniform(-2.0, 2.0, 2) * float_scale
    float_low = float(min(float_a, float_b))
    float_next = float(np.nextafter(float_low, np.inf))
    float_high = [float(max(float_a, float_b, float_next)), float_next][int_seed % 2]
    float_mid = float_low * 0.5 + float_high * 0.5
    return [
        (float_low, float_high, float(float_q))
        for float_q in (
            float_mid,
            np.nextafter(float_mid, -np.inf),
            np.nextafter(float_mid, np.inf),
            float_low,
            float_high,
        )
    ]


def test_nearest_interpolation_midpoints_match_rational_arithmetic() -> None:
    """The vectorised comparison decides every midpoint as exact fractions do, ties going low."""
    list_cases = [
        case
        for int_seed in range(2000)
        for case in _midpoint_cases(int_seed=int_seed)
        if case[0] < case[1]
    ]
    list_got = [
        float(
            nearest_interpolation(
                [float_low, float_high],
                arr_y=[0.0, 1.0],
                arr_x_new=float_q,
                str_extrapolation="extrapolate",
            )
        )
        for float_low, float_high, float_q in list_cases
    ]
    list_want = [
        float(2 * Fraction(float_q) > Fraction(float_low) + Fraction(float_high))
        for float_low, float_high, float_q in list_cases
    ]
    assert list_got == list_want


def _exact_moments(
    *,
    list_h: list[Fraction],
    list_s: list[Fraction],
    tuple_slopes: tuple[Fraction, Fraction] | None,
) -> list[Fraction]:
    """Solve the 3 by 3 moment system of a three-knot spline in closed form.

    Parameters
    ----------
    list_h : list[Fraction]
        The two knot spacings.
    list_s : list[Fraction]
        The two chord slopes.
    tuple_slopes : tuple[Fraction, Fraction] | None
        End slopes of the clamped spline, ``None`` for the natural one.

    Returns
    -------
    list[Fraction]
        The three second derivatives.
    """
    bool_clamped = tuple_slopes is not None
    cls_start, cls_end = tuple_slopes or (list_s[0], list_s[1])
    list_diag = [[Fraction(1), 2 * cls_h][bool_clamped] for cls_h in list_h]
    list_side = [cls_h * bool_clamped for cls_h in list_h]
    list_rhs = [6 * (list_s[0] - cls_start), 6 * (cls_end - list_s[1])]
    cls_middle = (
        6 * (list_s[1] - list_s[0])
        - sum(
            cls_h * cls_r / cls_d
            for cls_h, cls_r, cls_d in zip(list_h, list_rhs, list_diag, strict=True)
        )
    ) / (
        2 * sum(list_h)
        - sum(
            cls_h * cls_o / cls_d
            for cls_h, cls_o, cls_d in zip(list_h, list_side, list_diag, strict=True)
        )
    )
    cls_first, cls_last = (
        (cls_r - cls_o * cls_middle) / cls_d
        for cls_r, cls_o, cls_d in zip(list_rhs, list_side, list_diag, strict=True)
    )
    return [cls_first, cls_middle, cls_last]


def _exact_spline(
    *,
    list_x: list[Fraction],
    list_y: list[Fraction],
    cls_q: Fraction,
    tuple_slopes: tuple[Fraction, Fraction] | None,
    int_derivative: int,
) -> Fraction:
    """Evaluate a three-knot spline in rational arithmetic.

    Parameters
    ----------
    list_x : list[Fraction]
        Three increasing knots.
    list_y : list[Fraction]
        Ordinates.
    cls_q : Fraction
        Query.
    tuple_slopes : tuple[Fraction, Fraction] | None
        End slopes of the clamped spline, ``None`` for the natural one.
    int_derivative : int
        Derivative order.

    Returns
    -------
    Fraction
        The exact value.
    """
    list_h = [list_x[1] - list_x[0], list_x[2] - list_x[1]]
    list_s = [(list_y[1] - list_y[0]) / list_h[0], (list_y[2] - list_y[1]) / list_h[1]]
    list_m = _exact_moments(list_h=list_h, list_s=list_s, tuple_slopes=tuple_slopes)
    i = int(cls_q >= list_x[1])
    cls_h, cls_slope = list_h[i], list_s[i]
    cls_b = (cls_q - list_x[i]) / cls_h
    cls_a = 1 - cls_b
    cls_m, cls_next = list_m[i], list_m[i + 1]
    dict_orders = {
        0: lambda: (
            cls_a * list_y[i]
            + cls_b * list_y[i + 1]
            + ((cls_a**3 - cls_a) * cls_m + (cls_b**3 - cls_b) * cls_next) * cls_h**2 / 6
        ),
        1: lambda: (
            cls_slope + ((3 * cls_b**2 - 1) * cls_next - (3 * cls_a**2 - 1) * cls_m) * cls_h / 6
        ),
        2: lambda: cls_a * cls_m + cls_b * cls_next,
    }
    return dict_orders[int_derivative]()


def _small_data_case(
    *, int_seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, tuple[float, float]]:
    """Draw knots of any width, ordinates from subnormal to 1e300, and a query anywhere.

    Parameters
    ----------
    int_seed : int
        Seed of the trial.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], float, tuple[float, float]]
        Three knots, ordinates, a query inside, right of or left of them, and end slopes.
    """
    cls_rng = np.random.default_rng(int_seed)
    arr_x = np.cumsum(cls_rng.uniform(0.5, 1.5, 3)) * 10.0 ** int(cls_rng.integers(-100, 101))
    float_size = 10.0 ** int(cls_rng.choice([-323, -320, -200, 0, 200, 300]))
    arr_y = cls_rng.uniform(-1.0, 1.0, 3) * float_size
    float_span = arr_x[-1] - arr_x[0]
    float_away = float(10.0 ** cls_rng.uniform(-1.0, 60.0)) * float_span
    float_q = [
        float(cls_rng.uniform(arr_x[0], arr_x[-1])),
        float(arr_x[-1] + float_away),
        float(arr_x[0] - float_away),
    ][int_seed % 3]
    float_slope = min(float(np.max(np.abs(arr_y))) / float(float_span), 1e307)
    return arr_x, arr_y, float_q, (float_slope, -2.0 * float_slope)


def _is_right(
    *, fn_call: Callable[[], NDArray[np.float64]], cls_want: Fraction, cls_floor: Fraction
) -> bool:
    """Return whether the result is within tolerance, or refused for being unrepresentable.

    Parameters
    ----------
    fn_call : Callable[[], NDArray[np.float64]]
        The puremaths call.
    cls_want : Fraction
        Exact value.
    cls_floor : Fraction
        Magnitude of the data.

    Returns
    -------
    bool
        ``True`` when right; a value below the subnormal range may come back as 0.
    """
    arr_got = None
    with suppress(ValueError):
        arr_got = fn_call()
    cls_allowed = Fraction(1, 10**8) * max(abs(cls_want), cls_floor) + 2 * Fraction(5e-324)
    return (
        abs(cls_want) >= Fraction(sys.float_info.max)
        if arr_got is None
        else abs(Fraction(float(arr_got)) - cls_want) <= cls_allowed
    )


def _is_spline_trial_right(*, bool_clamped: bool, int_derivative: int, int_seed: int) -> bool:
    """Run one spline trial against the rational oracle.

    Parameters
    ----------
    bool_clamped : bool
        Whether the end slopes are prescribed.
    int_derivative : int
        Derivative order.
    int_seed : int
        Seed of the trial.

    Returns
    -------
    bool
        ``True`` when the result is right.
    """
    arr_x, arr_y, float_q, tuple_slopes = _small_data_case(int_seed=int_seed)
    list_x = [Fraction(float(float_x)) for float_x in arr_x]
    list_y = [Fraction(float(float_y)) for float_y in arr_y]
    dict_clamped = {
        "str_boundary": "clamped",
        "float_slope_start": tuple_slopes[0],
        "float_slope_end": tuple_slopes[1],
    }
    return _is_right(
        fn_call=functools.partial(
            cubic_spline,
            arr_x,
            arr_y=arr_y,
            arr_x_new=float_q,
            str_extrapolation="extrapolate",
            int_derivative=int_derivative,
            **[{}, dict_clamped][bool_clamped],
        ),
        cls_want=_exact_spline(
            list_x=list_x,
            list_y=list_y,
            cls_q=Fraction(float_q),
            tuple_slopes=[None, tuple(map(Fraction, tuple_slopes))][bool_clamped],
            int_derivative=int_derivative,
        ),
        cls_floor=max(map(abs, list_y)) / (list_x[-1] - list_x[0]) ** int_derivative,
    )


def _is_polynomial_trial_right(
    *, fn_method: Callable[..., NDArray[np.float64]], int_seed: int
) -> bool:
    """Run one Lagrange or Newton trial against the rational oracle.

    Parameters
    ----------
    fn_method : Callable[..., NDArray[np.float64]]
        puremaths function.
    int_seed : int
        Seed of the trial.

    Returns
    -------
    bool
        ``True`` when the result is right.
    """
    arr_x, arr_y, float_q, _ = _small_data_case(int_seed=int_seed)
    list_x = [Fraction(float(float_x)) for float_x in arr_x]
    list_y = [Fraction(float(float_y)) for float_y in arr_y]
    cls_q = Fraction(float_q)
    cls_want = sum(
        cls_y * math.prod((cls_q - cls_m) / (cls_x - cls_m) for cls_m in list_x if cls_m != cls_x)
        for cls_x, cls_y in zip(list_x, list_y, strict=True)
    )
    return _is_right(
        fn_call=functools.partial(fn_method, arr_x, arr_y=arr_y, arr_x_new=float_q),
        cls_want=cls_want,
        cls_floor=max(map(abs, list_y)),
    )


@pytest.mark.parametrize("bool_clamped", [False, True], ids=["natural", "clamped"])
@pytest.mark.parametrize("int_derivative", [0, 1, 2])
def test_cubic_spline_is_right_for_any_magnitude(
    *, bool_clamped: bool, int_derivative: int
) -> None:
    """Both boundaries and all derivatives, on both sides of the knots, against rationals.

    Parameters
    ----------
    bool_clamped : bool
        Whether the end slopes are prescribed.
    int_derivative : int
        Derivative order.
    """
    list_wrong = [
        int_seed
        for int_seed in range(INT_TRIALS)
        if int_seed % 3
        and not _is_spline_trial_right(
            bool_clamped=bool_clamped, int_derivative=int_derivative, int_seed=int_seed
        )
    ]
    assert not list_wrong


@pytest.mark.parametrize("fn_method", [lagrange_interpolation, newton_interpolation])
def test_polynomial_forms_are_right_for_any_magnitude(
    *, fn_method: Callable[..., NDArray[np.float64]]
) -> None:
    """Tiny and huge ordinates, inside and on both sides of the knots, against rationals.

    Parameters
    ----------
    fn_method : Callable[..., NDArray[np.float64]]
        puremaths function.
    """
    list_wrong = [
        int_seed
        for int_seed in range(INT_TRIALS)
        if not _is_polynomial_trial_right(fn_method=fn_method, int_seed=int_seed)
    ]
    assert not list_wrong


def _inside_case(*, int_seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Draw three uneven knots, ordinates of mixed size and a query between the end knots.

    Parameters
    ----------
    int_seed : int
        Seed of the trial; the ordinates are ordinary, of mixed scales or partly subnormal.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], float]
        Knots, ordinates and query.
    """
    cls_rng = np.random.default_rng(int_seed)
    float_scale = 10.0 ** int(cls_rng.integers(-30, 31))
    arr_x = np.cumsum(10.0 ** cls_rng.uniform(-3.0, 3.0, 3)) * float_scale
    arr_sizes = 10.0 ** cls_rng.integers(-20, 21, 3).astype(float)
    arr_y = cls_rng.uniform(-1.0, 1.0, 3) * [np.ones(3), arr_sizes, arr_sizes][int_seed % 3]
    arr_y[0] = [arr_y[0], arr_y[0], 5e-324][int_seed % 3]
    return arr_x, arr_y, float(cls_rng.uniform(arr_x[0], arr_x[-1]))


def _is_inside_trial_right(*, bool_clamped: bool, int_derivative: int, int_seed: int) -> bool:
    """Run one query between the knots against the rational oracle.

    Parameters
    ----------
    bool_clamped : bool
        Whether the end slopes are prescribed.
    int_derivative : int
        Derivative order.
    int_seed : int
        Seed of the trial.

    Returns
    -------
    bool
        ``True`` when the result is right.
    """
    arr_x, arr_y, float_q = _inside_case(int_seed=int_seed)
    list_x = [Fraction(float(float_x)) for float_x in arr_x]
    list_y = [Fraction(float(float_y)) for float_y in arr_y]
    dict_clamped = {
        "str_boundary": "clamped",
        "float_slope_start": 1.0,
        "float_slope_end": -2.0,
    }
    return _is_right(
        fn_call=functools.partial(
            cubic_spline,
            arr_x,
            arr_y=arr_y,
            arr_x_new=float_q,
            int_derivative=int_derivative,
            **[{}, dict_clamped][bool_clamped],
        ),
        cls_want=_exact_spline(
            list_x=list_x,
            list_y=list_y,
            cls_q=Fraction(float_q),
            tuple_slopes=[None, (Fraction(1), Fraction(-2))][bool_clamped],
            int_derivative=int_derivative,
        ),
        cls_floor=max(map(abs, list_y)) / (list_x[-1] - list_x[0]) ** int_derivative,
    )


@pytest.mark.parametrize("bool_clamped", [False, True], ids=["natural", "clamped"])
@pytest.mark.parametrize("int_derivative", [0, 1, 2])
def test_cubic_spline_inside_the_knots_agrees_with_rationals(
    *, bool_clamped: bool, int_derivative: int
) -> None:
    """Uneven knots, mixed scales and subnormal ordinates, all between the end knots.

    Parameters
    ----------
    bool_clamped : bool
        Whether the end slopes are prescribed.
    int_derivative : int
        Derivative order.
    """
    list_wrong = [
        int_seed
        for int_seed in range(INT_TRIALS)
        if not _is_inside_trial_right(
            bool_clamped=bool_clamped, int_derivative=int_derivative, int_seed=int_seed
        )
    ]
    assert not list_wrong
