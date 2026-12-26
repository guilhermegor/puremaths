"""Interpolation of tabulated data: linear, nearest, Lagrange, Newton and cubic spline.

Every function takes the abscissae and the ordinates (never a "curve") and returns the
interpolant evaluated at the requested points. Binary64 floats are used on purpose: the results
are approximations, so ``Decimal`` would only add digits to an approximate value.
"""

from bisect import bisect_right
from collections.abc import Callable
from fractions import Fraction
import functools
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import type_checker


Extrapolation = Literal["raise", "clamp", "extrapolate"]
Boundary = Literal["natural", "clamped"]

_MIN_KNOTS = 2
_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2.0
_ACCURACY = 1e-8
_OVERFLOW_RISK_EXPONENT = 900
_SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)
_SMALLEST_SUBNORMAL = float(np.finfo(np.float64).smallest_subnormal)
_UNDERFLOW_RISK_EXPONENT = -1000
_SAFE_SPAN_EXPONENT = 256

_EXTRAPOLATION_POLICY: dict[
    str, Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]
] = {
    "raise": lambda arr_x, arr_q: arr_q,
    "extrapolate": lambda arr_x, arr_q: arr_q,
    "clamp": lambda arr_x, arr_q: np.asarray(np.clip(arr_q, arr_x[0], arr_x[-1])),
}


@type_checker
def _require(*, bool_ok: bool, str_message: str) -> None:
    """Raise ``ValueError`` with ``str_message`` unless ``bool_ok`` holds."""
    if not bool_ok:
        raise ValueError(str_message)


@type_checker
def _as_finite_array(arr_input: ArrayLike, *, str_name: str) -> NDArray[np.float64]:
    """Return ``arr_input`` as floats, failing on NaN or infinity (no silent propagation)."""
    arr_f = as_float_array(arr_input)
    _require(bool_ok=bool(np.all(np.isfinite(arr_f))), str_message=f"{str_name} must be finite")
    return arr_f


@type_checker
def _validate_knots(
    arr_x: ArrayLike, *, arr_y: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the knots as float arrays, failing unless they are 1-D, equal-length, 2 or more.

    Parameters
    ----------
    arr_x : ArrayLike
        Abscissae.
    arr_y : ArrayLike
        Ordinates, one per abscissa.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The abscissae and the ordinates as 1-D float arrays.

    Raises
    ------
    ValueError
        If the arrays are not 1-D of the same length with at least two knots.
    """
    arr_x_f = _as_finite_array(arr_x, str_name="arr_x")
    arr_y_f = _as_finite_array(arr_y, str_name="arr_y")
    _require(
        bool_ok=arr_x_f.ndim == 1 and arr_x_f.shape == arr_y_f.shape,
        str_message="arr_x and arr_y must be 1-D arrays of the same length",
    )
    _require(bool_ok=arr_x_f.size >= _MIN_KNOTS, str_message="at least two knots are required")
    return arr_x_f, arr_y_f


@type_checker
def _validate_sorted_knots(
    arr_x: ArrayLike, *, arr_y: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate the knots and require strictly increasing abscissae."""
    arr_x_f, arr_y_f = _validate_knots(arr_x, arr_y=arr_y)
    _require(
        bool_ok=not np.any(arr_x_f[1:] <= arr_x_f[:-1]),
        str_message="arr_x must be strictly increasing",
    )
    return arr_x_f, arr_y_f


@type_checker
def _validate_distinct_knots(
    arr_x: ArrayLike, *, arr_y: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate the knots and require distinct abscissae, in any order."""
    arr_x_f, arr_y_f = _validate_knots(arr_x, arr_y=arr_y)
    _require(
        bool_ok=np.unique(arr_x_f).size == arr_x_f.size,
        str_message="arr_x must hold distinct values",
    )
    return arr_x_f, arr_y_f


@type_checker
def _apply_extrapolation(
    arr_x: NDArray[np.float64], *, arr_x_new: ArrayLike, str_extrapolation: str
) -> NDArray[np.float64]:
    """Apply the extrapolation policy to the query points.

    Parameters
    ----------
    arr_x : NDArray[np.float64]
        Sorted knot abscissae.
    arr_x_new : ArrayLike
        Query points.
    str_extrapolation : str
        ``"raise"``, ``"clamp"`` (hold the end value) or ``"extrapolate"`` (leave untouched).

    Returns
    -------
    NDArray[np.float64]
        The query points, clipped to the knot range when the policy is ``"clamp"``.

    Raises
    ------
    ValueError
        If the policy is unknown, or is ``"raise"`` and a point lies outside the knot range.
    """
    _require(
        bool_ok=str_extrapolation in _EXTRAPOLATION_POLICY,
        str_message=f"unknown extrapolation policy: {str_extrapolation!r}",
    )
    arr_q = _as_finite_array(arr_x_new, str_name="arr_x_new")
    bool_outside = bool(np.any((arr_q < arr_x[0]) | (arr_q > arr_x[-1])))
    _require(
        bool_ok=not (str_extrapolation == "raise" and bool_outside),
        str_message="query point outside the knot range; choose an extrapolation policy",
    )
    return _EXTRAPOLATION_POLICY[str_extrapolation](arr_x, arr_q)


@type_checker
def _segment_index(arr_x: NDArray[np.float64], *, arr_q: NDArray[np.float64]) -> NDArray[np.intp]:
    """Return, for each query point, the index of the knot interval that contains it."""
    arr_i = np.searchsorted(arr_x, arr_q, side="right") - 1
    return np.asarray(np.clip(arr_i, 0, arr_x.size - 2))


@type_checker
def _quotient_of_differences(
    arr_a: NDArray[np.float64] | float,
    *,
    arr_b: NDArray[np.float64] | float,
    arr_c: NDArray[np.float64] | float,
    arr_d: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Return ``(a - b) / (c - d)``, halving only the elements whose subtraction overflows.

    Halving everything would round subnormal differences to zero.
    """
    with np.errstate(over="ignore"):
        arr_overflow = np.isinf(np.subtract(arr_a, arr_b)) | np.isinf(np.subtract(arr_c, arr_d))
    arr_s = np.where(arr_overflow, 0.5, 1.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return np.asarray((arr_a * arr_s - arr_b * arr_s) / (arr_c * arr_s - arr_d * arr_s))


@type_checker
def _retry_on_value_error(
    fn_first: Callable[[], NDArray[np.float64]],
    *,
    fn_second: Callable[[], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Return the first evaluation, or the second when the first one raises ``ValueError``."""
    try:
        return fn_first()
    except ValueError:
        return fn_second()


@type_checker
def _require_finite_result(arr_value: ArrayLike) -> NDArray[np.float64]:
    """Return ``arr_value``, raising ``ValueError`` when the evaluation overflowed."""
    _require(
        bool_ok=bool(np.all(np.isfinite(arr_value))),
        str_message="interpolant evaluation overflows binary64 at the requested points",
    )
    return np.asarray(arr_value)


@type_checker
def _blend_segment(
    arr_t: NDArray[np.float64],
    *,
    arr_y0: ArrayLike,
    arr_y1: ArrayLike,
) -> NDArray[np.float64]:
    """Evaluate the chord at weight ``t``.

    Inside the segment the two-weight form returns both ordinates exactly, and is clipped to
    them because its rounding can step one unit outside. Outside the segment those weights are
    large and cancel, so the ordinate difference is used while it is finite.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        arr_delta = np.subtract(arr_y1, arr_y0)
        arr_outside = ((arr_t < 0.0) | (arr_t > 1.0)) & np.isfinite(arr_delta)
        arr_weighted = np.multiply(arr_y0, 1.0 - arr_t) + np.multiply(arr_y1, arr_t)
        arr_within = np.clip(arr_weighted, np.minimum(arr_y0, arr_y1), np.maximum(arr_y0, arr_y1))
        arr_inside = (arr_t >= 0.0) & (arr_t <= 1.0)
        return np.asarray(
            np.where(
                arr_outside,
                np.add(arr_y0, arr_t * arr_delta),
                np.where(arr_inside, arr_within, arr_weighted),
            )
        )


@type_checker
def _evaluate_chord(
    arr_q: ArrayLike,
    *,
    arr_x0: ArrayLike,
    arr_x1: ArrayLike,
    arr_y0: ArrayLike,
    arr_y1: ArrayLike,
) -> NDArray[np.float64]:
    """Evaluate the line through two knots at ``q``.

    When the weight ``(q - x0) / (x1 - x0)`` itself overflows, the slope is formed first, so a
    representable value of a flat or gentle line is still returned.
    """
    arr_low = as_float_array(arr_x0)
    arr_t = _quotient_of_differences(
        as_float_array(arr_q), arr_b=arr_low, arr_c=as_float_array(arr_x1), arr_d=arr_low
    )
    arr_blend = _blend_segment(arr_t, arr_y0=arr_y0, arr_y1=arr_y1)
    with np.errstate(over="ignore", invalid="ignore"):
        arr_slope = np.subtract(arr_y1, arr_y0) / np.subtract(arr_x1, arr_x0)
        arr_by_slope = np.add(arr_y0, np.subtract(arr_q, arr_x0) * arr_slope)
    return np.asarray(np.where(np.isfinite(arr_t), arr_blend, arr_by_slope))


@type_checker
def _weigh_moment(arr_weight: ArrayLike, *, arr_m: ArrayLike) -> NDArray[np.float64]:
    """Return ``weight * moment``, zero for a zero moment even when the weight overflowed."""
    with np.errstate(invalid="ignore"):
        return np.asarray(np.where(np.equal(arr_m, 0.0), 0.0, np.multiply(arr_weight, arr_m)))


@type_checker
def _bend_value(
    *,
    arr_a: ArrayLike,
    arr_b: ArrayLike,
    arr_m0: ArrayLike,
    arr_m1: ArrayLike,
) -> NDArray[np.float64]:
    """Return ``(a^3 - a) m0 + (b^3 - b) m1``, with ``a = 1 - b``.

    Outside the segment the two terms are huge and cancel, so the sum is expanded in ``b``.
    """
    arr_left, arr_right = as_float_array(arr_a), as_float_array(arr_b)
    arr_first, arr_second = as_float_array(arr_m0), as_float_array(arr_m1)
    with np.errstate(over="ignore", invalid="ignore"):
        arr_inside = _weigh_moment(
            np.power(arr_left, 3) - arr_left, arr_m=arr_first
        ) + _weigh_moment(np.power(arr_right, 3) - arr_right, arr_m=arr_second)
        arr_square = (
            _weigh_moment(arr_right, arr_m=np.subtract(arr_second, arr_first)) + 3.0 * arr_first
        )
        arr_linear = _weigh_moment(arr_right, arr_m=arr_square) - (2.0 * arr_first + arr_second)
        arr_outside = _weigh_moment(arr_right, arr_m=arr_linear)
        bool_inside = (np.greater_equal(arr_right, 0.0)) & (np.less_equal(arr_right, 1.0))
        return np.asarray(np.where(bool_inside, arr_inside, arr_outside))


@type_checker
def _bend_slope(
    *,
    arr_a: ArrayLike,
    arr_b: ArrayLike,
    arr_m0: ArrayLike,
    arr_m1: ArrayLike,
) -> NDArray[np.float64]:
    """Return ``(3 b^2 - 1) m1 - (3 a^2 - 1) m0``, with ``a = 1 - b``, expanded outside."""
    arr_left, arr_right = as_float_array(arr_a), as_float_array(arr_b)
    arr_first, arr_second = as_float_array(arr_m0), as_float_array(arr_m1)
    with np.errstate(over="ignore", invalid="ignore"):
        arr_inside = _weigh_moment(
            3.0 * np.power(arr_right, 2) - 1.0, arr_m=arr_second
        ) - _weigh_moment(3.0 * np.power(arr_left, 2) - 1.0, arr_m=arr_first)
        arr_linear = (
            _weigh_moment(arr_right, arr_m=3.0 * np.subtract(arr_second, arr_first))
            + 6.0 * arr_first
        )
        arr_outside = _weigh_moment(arr_right, arr_m=arr_linear) - (2.0 * arr_first + arr_second)
        bool_inside = (np.greater_equal(arr_right, 0.0)) & (np.less_equal(arr_right, 1.0))
        return np.asarray(np.where(bool_inside, arr_inside, arr_outside))


@type_checker
def _is_nearer_upper(
    arr_q: NDArray[np.float64], *, arr_low: ArrayLike, arr_high: ArrayLike
) -> NDArray[np.bool_]:
    """Return where each query is strictly closer to ``arr_high`` than to ``arr_low``.

    That is ``2 q > low + high`` in exact arithmetic. The sum is split into its rounded value and
    the exact rounding error (Fast2Sum), so ``2 q`` is compared with both. Where the sum
    overflows, all three are halved first, which is exact for numbers that large.
    """
    arr_low_f, arr_high_f = as_float_array(arr_low), as_float_array(arr_high)
    with np.errstate(over="ignore", invalid="ignore"):
        arr_scale = np.where(np.isinf(arr_low_f + arr_high_f), 0.5, 1.0)
        arr_a, arr_b = arr_low_f * arr_scale, arr_high_f * arr_scale
        arr_sum = arr_a + arr_b
        arr_big = np.where(np.abs(arr_a) >= np.abs(arr_b), arr_a, arr_b)
        arr_small = np.where(np.abs(arr_a) >= np.abs(arr_b), arr_b, arr_a)
        arr_rest = arr_small - (arr_sum - arr_big)
        arr_twice = 2.0 * arr_scale * arr_q
    return np.asarray((arr_twice > arr_sum) | ((arr_twice == arr_sum) & (arr_rest < 0.0)))


@type_checker
def _round_fraction(cls_value: Fraction) -> float:
    """Return the nearest float, or a signed infinity when it is not representable."""
    try:
        return float(cls_value)
    except OverflowError:
        return np.inf if cls_value > 0 else -np.inf


@type_checker
def _divide_differences_exactly(
    list_x: list[Fraction], *, list_y: list[Fraction]
) -> list[Fraction]:
    """Return the Newton coefficients in rational arithmetic."""
    list_coef = list(list_y)
    for int_j in range(1, len(list_x)):
        list_coef[int_j:] = [
            (list_coef[int_i] - list_coef[int_i - 1]) / (list_x[int_i] - list_x[int_i - int_j])
            for int_i in range(int_j, len(list_x))
        ]
    return list_coef


@type_checker
def _nest_newton_form_exactly(
    cls_q: Fraction, *, list_x: list[Fraction], list_coef: list[Fraction]
) -> Fraction:
    """Evaluate the Newton form at ``cls_q`` by nested multiplication."""
    cls_value = list_coef[-1]
    for int_k in range(len(list_x) - 2, -1, -1):
        cls_value = cls_value * (cls_q - list_x[int_k]) + list_coef[int_k]
    return cls_value


@type_checker
def _evaluate_polynomial_exactly(
    arr_q: NDArray[np.float64], *, arr_x: NDArray[np.float64], arr_y: NDArray[np.float64]
) -> list[float]:
    """Evaluate the interpolating polynomial in rational arithmetic, then round once."""
    list_x = [Fraction(float(float_x)) for float_x in arr_x]
    list_coef = _divide_differences_exactly(
        list_x, list_y=[Fraction(float(float_y)) for float_y in arr_y]
    )
    return [
        _round_fraction(
            _nest_newton_form_exactly(Fraction(float(float_q)), list_x=list_x, list_coef=list_coef)
        )
        for float_q in arr_q
    ]


@type_checker
def _replace_inaccurate(
    arr_value: ArrayLike,
    *,
    arr_bad: ArrayLike,
    arr_q: NDArray[np.float64],
    fn_exact: Callable[[NDArray[np.float64]], list[float]],
) -> NDArray[np.float64]:
    """Recompute exactly the values whose error bound does not prove them accurate."""
    arr_out = np.array(arr_value, dtype=np.float64)
    arr_redo = np.asarray(arr_bad)
    if np.any(arr_redo):
        arr_out[arr_redo] = fn_exact(arr_q[arr_redo])
    return arr_out


@type_checker
def _is_unproven(
    arr_value: ArrayLike, *, arr_error: ArrayLike, float_scale: float
) -> NDArray[np.bool_]:
    """Return where ``arr_error`` exceeds the accuracy relative to the value or the data."""
    arr_allowed = _ACCURACY * np.maximum(np.abs(arr_value), float_scale)
    return np.asarray(~(np.less_equal(arr_error, arr_allowed) & np.isfinite(arr_value)))


@type_checker
def _span_exponent(arr_x: NDArray[np.float64]) -> int:
    """Return the base-2 exponent of the knot span, 1025 when the span itself overflows."""
    with np.errstate(over="ignore"):
        float_span = float(np.max(arr_x) - np.min(arr_x))
    return int(np.frexp(float_span)[1]) if np.isfinite(float_span) else 1025


@type_checker
def _scale_exactly(
    arr_value: NDArray[np.float64], *, int_exponent: int
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Divide by ``2**int_exponent`` and report where that lost bits or overflowed."""
    arr_scaled = np.asarray(np.ldexp(arr_value, -int_exponent))
    return arr_scaled, np.asarray(np.ldexp(arr_scaled, int_exponent) != arr_value)


@type_checker
def _keep_ordinates_exact(arr_y: NDArray[np.float64], *, int_exponent: int) -> int:
    """Return ``int_exponent``, or 0 when dividing by it would drop bits of an ordinate.

    A lost bit is magnified by a small knot spacing, so the ordinates are only scaled inexactly
    when they are so large that unscaled arithmetic would overflow.
    """
    bool_lossy = bool(np.any(_scale_exactly(arr_y, int_exponent=int_exponent)[1]))
    return 0 if bool_lossy and int_exponent <= _OVERFLOW_RISK_EXPONENT else int_exponent


@type_checker
def _ordinate_exponent(arr_y: NDArray[np.float64]) -> int:
    """Return the base-2 exponent that brings the largest ordinate to about 1, when exact."""
    int_top = int(np.frexp(np.max(np.abs(arr_y)))[1])
    return _keep_ordinates_exact(arr_y, int_exponent=int_top)


@type_checker
def _sum_lagrange_terms(
    arr_x: NDArray[np.float64], *, arr_y: NDArray[np.float64], arr_q: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    """Return the sum, the term magnitudes, where a product underflowed and the total weight."""
    arr_column = arr_q.reshape(-1, 1)
    arr_total = np.zeros(arr_q.size)
    arr_magnitude = np.zeros(arr_q.size)
    arr_underflowed = np.zeros(arr_q.size, dtype=bool)
    arr_weights = np.zeros(arr_q.size)
    for int_j in range(arr_x.size):
        arr_others = np.delete(arr_x, int_j)
        arr_ratio = _quotient_of_differences(
            arr_column, arr_b=arr_others, arr_c=arr_x[int_j], arr_d=arr_others
        )
        arr_product = np.prod(arr_ratio, axis=1)
        arr_underflowed |= (np.abs(arr_product) < _SMALLEST_NORMAL) & np.all(
            arr_ratio != 0.0, axis=1
        )
        arr_term = arr_y[int_j] * arr_product
        arr_total += arr_term
        arr_magnitude += np.abs(arr_term)
        arr_weights += np.abs(arr_product)
    return arr_total, arr_magnitude, arr_underflowed, arr_weights


@type_checker
def _rescale_abscissae(
    arr_x: NDArray[np.float64], *, arr_q: NDArray[np.float64], int_exponent: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Divide knots and queries by ``2**int_exponent``.

    Keeps the widths, and the ``h`` powers built from them, inside the binary64 range.

    Parameters
    ----------
    arr_x : NDArray[np.float64]
        Distinct knot abscissae.
    arr_q : NDArray[np.float64]
        Query points.
    int_exponent : int
        Base-2 exponent to divide out.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The scaled knots and the scaled queries.

    Raises
    ------
    ValueError
        If two scaled knots are closer than the smallest normal float, so ``1 / h`` overflows.
    """
    arr_u = np.ldexp(arr_x, -int_exponent)
    _require(
        bool_ok=bool(np.min(np.diff(np.sort(arr_u))) >= np.finfo(np.float64).tiny),
        str_message="arr_x spacing is too small relative to the knot span",
    )
    return arr_u, np.asarray(np.ldexp(arr_q, -int_exponent))


@type_checker
def linear_interpolation(
    arr_x: ArrayLike,
    *,
    arr_y: ArrayLike,
    arr_x_new: ArrayLike,
    str_extrapolation: Extrapolation = "raise",
) -> NDArray[np.float64]:
    """Interpolate piecewise linearly between consecutive knots.

    Cost is O(n) to validate the knots plus O(m log n) to look up m query points over n knots.

    Parameters
    ----------
    arr_x : ArrayLike
        Strictly increasing abscissae.
    arr_y : ArrayLike
        Ordinates, one per abscissa.
    arr_x_new : ArrayLike
        Query points.
    str_extrapolation : Extrapolation
        ``"raise"`` (default) fails outside the knot range, ``"clamp"`` holds the end ordinate
        and ``"extrapolate"`` extends the first or last segment.

    Returns
    -------
    NDArray[np.float64]
        Interpolated values, shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed knots, an unknown policy, an out-of-range point under ``"raise"``, or
        when evaluating the interpolant overflows binary64 at a query.
    """
    arr_x_f, arr_y_f = _validate_sorted_knots(arr_x, arr_y=arr_y)
    arr_q = _apply_extrapolation(arr_x_f, arr_x_new=arr_x_new, str_extrapolation=str_extrapolation)
    arr_i = _segment_index(arr_x_f, arr_q=arr_q)
    return _require_finite_result(
        _evaluate_chord(
            arr_q,
            arr_x0=arr_x_f[arr_i],
            arr_x1=arr_x_f[arr_i + 1],
            arr_y0=arr_y_f[arr_i],
            arr_y1=arr_y_f[arr_i + 1],
        )
    )


@type_checker
def nearest_interpolation(
    arr_x: ArrayLike,
    *,
    arr_y: ArrayLike,
    arr_x_new: ArrayLike,
    str_extrapolation: Extrapolation = "raise",
) -> NDArray[np.float64]:
    """Return the ordinate of the nearest knot; a tie goes to the lower knot.

    Parameters
    ----------
    arr_x : ArrayLike
        Strictly increasing abscissae.
    arr_y : ArrayLike
        Ordinates, one per abscissa.
    arr_x_new : ArrayLike
        Query points.
    str_extrapolation : Extrapolation
        ``"raise"`` (default) fails outside the knot range; ``"clamp"`` and ``"extrapolate"``
        both return the end ordinate, which is the nearest knot.

    Returns
    -------
    NDArray[np.float64]
        Ordinates of the nearest knots, shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed knots, an unknown policy, or an out-of-range point under ``"raise"``.
    """
    arr_x_f, arr_y_f = _validate_sorted_knots(arr_x, arr_y=arr_y)
    arr_q = _apply_extrapolation(arr_x_f, arr_x_new=arr_x_new, str_extrapolation=str_extrapolation)
    arr_i = _segment_index(arr_x_f, arr_q=arr_q)
    arr_upper = _is_nearer_upper(arr_q, arr_low=arr_x_f[arr_i], arr_high=arr_x_f[arr_i + 1])
    return np.asarray(arr_y_f[arr_i + arr_upper.astype(int)])


@type_checker
@np.errstate(over="ignore", invalid="ignore")
def lagrange_interpolation(
    arr_x: ArrayLike, *, arr_y: ArrayLike, arr_x_new: ArrayLike
) -> NDArray[np.float64]:
    """Evaluate the unique polynomial of degree n-1 through n knots, in Lagrange form [1]_.

    Cost is O(m n^2) for m query points. Runge phenomenon: on equispaced knots the error of
    a high-degree interpolant can grow without bound near the ends of the interval (the
    classic case is ``1 / (1 + 25 x^2)`` on [-1, 1]). Keep the degree low, use Chebyshev
    knots, or prefer ``cubic_spline``. The query points are not restricted to the knot range,
    but extrapolating a polynomial is unreliable as a model. The value is within ``1e-8`` of the
    exact polynomial through the given floats, relative to the larger of it and ``max|y|``:
    where the floating-point error bound does not prove that, the query is evaluated in exact
    rational arithmetic, which is much slower.

    Parameters
    ----------
    arr_x : ArrayLike
        Distinct abscissae, in any order.
    arr_y : ArrayLike
        Ordinates, one per abscissa.
    arr_x_new : ArrayLike
        Query points.

    Returns
    -------
    NDArray[np.float64]
        Polynomial values, shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed knots, or when the value at a query is beyond the
        binary64 range.

    References
    ----------
    .. [1] BURDEN, R. L.; FAIRES, J. D. *Numerical Analysis*. 9th ed. Boston: Brooks/Cole,
       2011. ISBN 978-0-538-73351-9. Chap. 3, Sec. 3.1 (Lagrange polynomial).
    """
    arr_x_f, arr_y_f = _validate_distinct_knots(arr_x, arr_y=arr_y)
    arr_q = _as_finite_array(arr_x_new, str_name="arr_x_new")
    int_x, int_y = _span_exponent(arr_x_f) - 2, _ordinate_exponent(arr_y_f)
    arr_u, arr_lost_x = _scale_exactly(arr_x_f, int_exponent=int_x)
    arr_s, arr_lost_y = _scale_exactly(arr_y_f, int_exponent=int_y)
    if not np.any(arr_y_f):
        return np.zeros(arr_q.shape)
    arr_v = _scale_exactly(arr_q.reshape(-1), int_exponent=int_x)[0]
    arr_total, arr_magnitude, arr_underflowed, arr_weights = _sum_lagrange_terms(
        arr_u, arr_y=arr_s, arr_q=arr_v
    )
    arr_bad = arr_underflowed | _scale_exactly(arr_q.reshape(-1), int_exponent=int_x)[1]
    arr_bad |= np.any(arr_lost_x)
    arr_bad |= _is_unproven(
        arr_total,
        arr_error=5 * arr_u.size * (_UNIT_ROUNDOFF * arr_magnitude + _SMALLEST_SUBNORMAL)
        + _SMALLEST_SUBNORMAL * np.any(arr_lost_y) * arr_weights,
        float_scale=float(np.max(np.abs(arr_s))),
    )
    return _require_finite_result(
        _replace_inaccurate(
            np.ldexp(arr_total, int_y).reshape(arr_q.shape),
            arr_bad=arr_bad.reshape(arr_q.shape),
            arr_q=arr_q,
            fn_exact=lambda arr_far: _evaluate_polynomial_exactly(
                arr_far, arr_x=arr_x_f, arr_y=arr_y_f
            ),
        )
    )


@type_checker
def _difference_table(
    arr_x: NDArray[np.float64], *, arr_y: NDArray[np.float64], float_y_error: float = 0.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the Newton coefficients and a bound on the rounding error of each."""
    arr_coef = arr_y.copy()
    arr_error = np.full(arr_y.size, float_y_error)
    for int_j in range(1, arr_x.size):
        arr_error[int_j:] = (arr_error[int_j:] + arr_error[int_j - 1 : -1]) / np.abs(
            arr_x[int_j:] - arr_x[:-int_j]
        )
        arr_coef[int_j:] = _quotient_of_differences(
            arr_coef[int_j:],
            arr_b=arr_coef[int_j - 1 : -1],
            arr_c=arr_x[int_j:],
            arr_d=arr_x[:-int_j],
        )
        arr_error[int_j:] += 4 * _UNIT_ROUNDOFF * np.abs(arr_coef[int_j:]) + _SMALLEST_SUBNORMAL
    _require(
        bool_ok=bool(np.all(np.isfinite(arr_coef))),
        str_message="divided differences overflow binary64 for these knots and ordinates",
    )
    return arr_coef, arr_error


@type_checker
@np.errstate(over="ignore", invalid="ignore")
def newton_divided_differences(arr_x: ArrayLike, *, arr_y: ArrayLike) -> NDArray[np.float64]:
    """Return the Newton coefficients ``f[x0], f[x0,x1], ..., f[x0,...,xn-1]`` [1]_.

    Cost is O(n^2). The coefficients depend on the order of the knots, not on the query.

    A coefficient below the binary64 range is returned as zero without an error: for knots
    ``[0, 1e200, 2e200]`` and ordinates ``[0, 1, 0]`` the last one is about ``-1e-400``.
    ``newton_interpolation`` rescales the knots and does not have this limit.

    Parameters
    ----------
    arr_x : ArrayLike
        Distinct abscissae.
    arr_y : ArrayLike
        Ordinates, one per abscissa.

    Returns
    -------
    NDArray[np.float64]
        The divided-difference coefficients, one per knot.

    Raises
    ------
    ValueError
        On malformed knots, or a coefficient that overflows binary64.

    References
    ----------
    .. [1] BURDEN, R. L.; FAIRES, J. D. *Numerical Analysis*. 9th ed. Boston: Brooks/Cole,
       2011. ISBN 978-0-538-73351-9. Chap. 3, Sec. 3.3 (divided differences).
    """
    arr_x_f, arr_y_f = _validate_distinct_knots(arr_x, arr_y=arr_y)
    return _difference_table(arr_x_f, arr_y=arr_y_f)[0]


@type_checker
def _nest_newton_form(
    arr_x: NDArray[np.float64],
    *,
    arr_y: NDArray[np.float64],
    arr_q: NDArray[np.float64],
    float_y_error: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate the Newton form and a bound on its rounding error."""
    arr_coef, arr_coef_error = _difference_table(arr_x, arr_y=arr_y, float_y_error=float_y_error)
    arr_value = np.full(arr_q.shape, arr_coef[-1])
    arr_error = np.full(arr_q.shape, arr_coef_error[-1])
    for int_k in range(arr_x.size - 2, -1, -1):
        arr_step = arr_q - arr_x[int_k]
        arr_product = arr_value * arr_step
        arr_value = arr_product + arr_coef[int_k]
        arr_error = arr_error * np.abs(arr_step) + arr_coef_error[int_k]
        arr_error += _UNIT_ROUNDOFF * (3 * np.abs(arr_product) + np.abs(arr_value))
        arr_error += _SMALLEST_SUBNORMAL
    return np.asarray(arr_value), np.asarray(arr_error)


@type_checker
def _choose_newton_units(arr_x: NDArray[np.float64], *, arr_y: NDArray[np.float64]) -> int:
    """Return the ordinate exponent, 0 when the scaled coefficient table overflows."""
    int_y = _ordinate_exponent(arr_y)
    try:
        _difference_table(arr_x, arr_y=np.asarray(np.ldexp(arr_y, -int_y)))
    except ValueError:
        return 0
    return int_y


@type_checker
@np.errstate(over="ignore", invalid="ignore")
def newton_interpolation(
    arr_x: ArrayLike, *, arr_y: ArrayLike, arr_x_new: ArrayLike
) -> NDArray[np.float64]:
    """Evaluate the Newton form of the interpolating polynomial by nested multiplication [1]_.

    Same polynomial as ``lagrange_interpolation`` (and the same Runge-phenomenon caveat), but
    the O(n^2) coefficient pass is done once and each query then costs O(n). A query whose
    floating-point error bound exceeds ``1e-8`` (relative to the larger of the value and
    ``max|y|``) is evaluated in exact rational arithmetic instead, which is much slower.

    Parameters
    ----------
    arr_x : ArrayLike
        Distinct abscissae.
    arr_y : ArrayLike
        Ordinates, one per abscissa.
    arr_x_new : ArrayLike
        Query points.

    Returns
    -------
    NDArray[np.float64]
        Polynomial values, shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed knots, a knot spacing that vanishes against the knot span, a
        coefficient that overflows binary64, or when the value at a query is beyond the
        binary64 range.

    References
    ----------
    .. [1] BURDEN, R. L.; FAIRES, J. D. *Numerical Analysis*. 9th ed. Boston: Brooks/Cole,
       2011. ISBN 978-0-538-73351-9. Chap. 3, Sec. 3.3 (divided differences).
    """
    arr_x_f, arr_y_f = _validate_distinct_knots(arr_x, arr_y=arr_y)
    arr_q = _as_finite_array(arr_x_new, str_name="arr_x_new")
    if not np.any(arr_y_f):
        return np.zeros(arr_q.shape)
    int_x = _span_exponent(arr_x_f) - 2
    arr_u, arr_v = _rescale_abscissae(arr_x_f, arr_q=arr_q, int_exponent=int_x)
    int_y = _choose_newton_units(arr_u, arr_y=arr_y_f)
    arr_s, arr_lost_y = _scale_exactly(arr_y_f, int_exponent=int_y)
    arr_bad = _scale_exactly(arr_q, int_exponent=int_x)[1] | np.any(
        _scale_exactly(arr_x_f, int_exponent=int_x)[1]
    )
    arr_value, arr_error = _nest_newton_form(
        arr_u, arr_y=arr_s, arr_q=arr_v, float_y_error=_SMALLEST_SUBNORMAL * np.any(arr_lost_y)
    )
    arr_bad |= _is_unproven(
        arr_value, arr_error=arr_error, float_scale=float(np.max(np.abs(arr_s)))
    )
    return _require_finite_result(
        _replace_inaccurate(
            np.ldexp(arr_value, int_y),
            arr_bad=arr_bad,
            arr_q=arr_q,
            fn_exact=functools.partial(_evaluate_polynomial_exactly, arr_x=arr_x_f, arr_y=arr_y_f),
        )
    )


@type_checker
def _forward_sweep(
    *,
    arr_lower: NDArray[np.float64],
    arr_diag: NDArray[np.float64],
    arr_upper: NDArray[np.float64],
    arr_rhs: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Eliminate the sub-diagonal; ``arr_upper`` is padded with a trailing zero (length n)."""
    arr_c = np.zeros(arr_diag.size)
    arr_d = np.zeros(arr_diag.size)
    arr_c[0] = arr_upper[0] / arr_diag[0]
    arr_d[0] = arr_rhs[0] / arr_diag[0]
    for int_i in range(1, arr_diag.size):
        float_den = arr_diag[int_i] - arr_lower[int_i - 1] * arr_c[int_i - 1]
        arr_c[int_i] = arr_upper[int_i] / float_den
        arr_d[int_i] = (arr_rhs[int_i] - arr_lower[int_i - 1] * arr_d[int_i - 1]) / float_den
    return arr_c, arr_d


@type_checker
def _back_substitute(
    *, arr_c: NDArray[np.float64], arr_d: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Recover the solution from the swept coefficients, last row first."""
    arr_sol = arr_d.copy()
    for int_i in range(arr_d.size - 2, -1, -1):
        arr_sol[int_i] = arr_d[int_i] - arr_c[int_i] * arr_sol[int_i + 1]
    return arr_sol


@type_checker
def _solve_tridiagonal(
    *,
    arr_lower: NDArray[np.float64],
    arr_diag: NDArray[np.float64],
    arr_upper: NDArray[np.float64],
    arr_rhs: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Solve a tridiagonal system with the Thomas algorithm in O(n).

    No pivoting is done: the spline systems are strictly diagonally dominant, so it is stable
    [1]_.

    Parameters
    ----------
    arr_lower : NDArray[np.float64]
        Sub-diagonal, length n-1.
    arr_diag : NDArray[np.float64]
        Diagonal, length n.
    arr_upper : NDArray[np.float64]
        Super-diagonal, length n-1.
    arr_rhs : NDArray[np.float64]
        Right-hand side, length n.

    Returns
    -------
    NDArray[np.float64]
        The solution, length n.

    References
    ----------
    .. [1] WIKIPEDIA. *Tridiagonal matrix algorithm*.
       https://en.wikipedia.org/wiki/Tridiagonal_matrix_algorithm (accessed 24 December 2026).
    """
    arr_c, arr_d = _forward_sweep(
        arr_lower=arr_lower,
        arr_diag=arr_diag,
        arr_upper=np.append(arr_upper, 0.0),
        arr_rhs=arr_rhs,
    )
    return _back_substitute(arr_c=arr_c, arr_d=arr_d)


@type_checker
def _apply_natural_rows(
    *,
    arr_h: NDArray[np.float64],
    arr_slope: NDArray[np.float64],
    list_system: list[NDArray[np.float64]],
    tuple_end_slopes: tuple[float, float],
) -> None:
    """Natural condition: ``M = 0`` at both ends, which the identity end rows already encode."""


@type_checker
def _apply_clamped_rows(
    *,
    arr_h: NDArray[np.float64],
    arr_slope: NDArray[np.float64],
    list_system: list[NDArray[np.float64]],
    tuple_end_slopes: tuple[float, float],
) -> None:
    """Clamped condition: rewrite the first and last rows to prescribe the end slopes."""
    arr_lower, arr_diag, arr_upper, arr_rhs = list_system
    arr_diag[0], arr_upper[0] = 2.0 * arr_h[0], arr_h[0]
    arr_rhs[0] = 6.0 * (arr_slope[0] - tuple_end_slopes[0])
    arr_diag[-1], arr_lower[-1] = 2.0 * arr_h[-1], arr_h[-1]
    arr_rhs[-1] = 6.0 * (tuple_end_slopes[1] - arr_slope[-1])


_BOUNDARY_ENDS = {"natural": _apply_natural_rows, "clamped": _apply_clamped_rows}


@type_checker
def _spline_second_derivatives(
    arr_x: NDArray[np.float64],
    *,
    arr_y: NDArray[np.float64],
    str_boundary: str,
    tuple_end_slopes: tuple[float, float],
) -> NDArray[np.float64]:
    """Return the spline's second derivatives at the knots (the "moments")."""
    arr_h = np.diff(arr_x)
    arr_slope = np.diff(arr_y) / arr_h
    arr_diag = np.ones(arr_x.size)
    arr_diag[1:-1] = 2.0 * (arr_h[:-1] + arr_h[1:])
    arr_upper = np.zeros(arr_x.size - 1)
    arr_upper[1:] = arr_h[1:]
    arr_lower = np.zeros(arr_x.size - 1)
    arr_lower[:-1] = arr_h[:-1]
    arr_rhs = np.zeros(arr_x.size)
    arr_rhs[1:-1] = 6.0 * (arr_slope[1:] - arr_slope[:-1])
    list_system = [arr_lower, arr_diag, arr_upper, arr_rhs]
    _BOUNDARY_ENDS[str_boundary](
        arr_h=arr_h,
        arr_slope=arr_slope,
        list_system=list_system,
        tuple_end_slopes=tuple_end_slopes,
    )
    arr_m = _solve_tridiagonal(
        arr_lower=arr_lower, arr_diag=arr_diag, arr_upper=arr_upper, arr_rhs=arr_rhs
    )
    _require(
        bool_ok=bool(np.all(np.isfinite(arr_m))),
        str_message="spline moments overflow binary64 for these knots and ordinates",
    )
    return arr_m


@type_checker
def _spline_terms(
    arr_x: NDArray[np.float64], *, arr_q: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the interval index, its width and the weights ``a`` and ``b`` for each query."""
    arr_i = _segment_index(arr_x, arr_q=arr_q)
    arr_h = arr_x[arr_i + 1] - arr_x[arr_i]
    with np.errstate(over="ignore"):
        return arr_i, arr_h, (arr_x[arr_i + 1] - arr_q) / arr_h, (arr_q - arr_x[arr_i]) / arr_h


@type_checker
def _spline_value(
    arr_x: NDArray[np.float64],
    *,
    arr_y: NDArray[np.float64],
    arr_m: NDArray[np.float64],
    arr_q: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate S(x) on each query's interval."""
    arr_i, arr_h, arr_a, arr_b = _spline_terms(arr_x, arr_q=arr_q)
    arr_cubic = _bend_value(
        arr_a=arr_a,
        arr_b=arr_b,
        arr_m0=arr_m[arr_i] * arr_h * arr_h,
        arr_m1=arr_m[arr_i + 1] * arr_h * arr_h,
    )
    arr_chord = _evaluate_chord(
        arr_q,
        arr_x0=arr_x[arr_i],
        arr_x1=arr_x[arr_i + 1],
        arr_y0=arr_y[arr_i],
        arr_y1=arr_y[arr_i + 1],
    )
    return np.asarray(arr_chord + arr_cubic / 6.0)


@type_checker
def _spline_slope(
    arr_x: NDArray[np.float64],
    *,
    arr_y: NDArray[np.float64],
    arr_m: NDArray[np.float64],
    arr_q: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate S'(x) on each query's interval."""
    arr_i, arr_h, arr_a, arr_b = _spline_terms(arr_x, arr_q=arr_q)
    arr_chord = _quotient_of_differences(
        arr_y[arr_i + 1], arr_b=arr_y[arr_i], arr_c=arr_x[arr_i + 1], arr_d=arr_x[arr_i]
    )
    arr_bend = _bend_slope(
        arr_a=arr_a, arr_b=arr_b, arr_m0=arr_m[arr_i] * arr_h, arr_m1=arr_m[arr_i + 1] * arr_h
    )
    return arr_chord + arr_bend / 6.0


@type_checker
def _spline_curvature(
    arr_x: NDArray[np.float64],
    *,
    arr_y: NDArray[np.float64],
    arr_m: NDArray[np.float64],
    arr_q: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate S''(x), linear on each interval between the moments."""
    arr_i = _segment_index(arr_x, arr_q=arr_q)
    return _evaluate_chord(
        arr_q,
        arr_x0=arr_x[arr_i],
        arr_x1=arr_x[arr_i + 1],
        arr_y0=arr_m[arr_i],
        arr_y1=arr_m[arr_i + 1],
    )


_SPLINE_DERIVATIVE = {0: _spline_value, 1: _spline_slope, 2: _spline_curvature}


@type_checker
def _bound_clamped_rows(
    *,
    arr_h: NDArray[np.float64],
    arr_slope: NDArray[np.float64],
    arr_abs: NDArray[np.float64],
    list_system: list[NDArray[np.float64]],
    tuple_end_slopes: tuple[float, float],
) -> None:
    """Rewrite the residual and dominance of the two end rows for the clamped condition."""
    arr_residual, arr_margin = list_system
    for int_row, int_next, float_end in zip((0, -1), (1, -2), tuple_end_slopes, strict=True):
        arr_margin[int_row] = arr_h[int_row]
        arr_residual[int_row] = 24.0 * (arr_slope[int_row] + abs(float_end)) + 8.0 * (
            arr_h[int_row] * (2.0 * arr_abs[int_row] + arr_abs[int_next])
        )


@type_checker
def _bound_moment_error(
    arr_x: NDArray[np.float64],
    *,
    arr_y: NDArray[np.float64],
    arr_m: NDArray[np.float64],
    tuple_end_slopes: tuple[float, float] | None,
) -> float:
    """Return a bound on the error of the solved moments.

    The system is strictly diagonally dominant by rows, so the error is at most the largest
    ratio of a row residual to its dominance ``diagonal - |off-diagonals|`` (Varah bound).
    """
    arr_h = np.diff(arr_x)
    arr_slope = np.abs(np.diff(arr_y) / arr_h)
    arr_abs = np.abs(arr_m)
    arr_residual = np.zeros(arr_x.size)
    arr_margin = np.ones(arr_x.size)
    arr_margin[1:-1] = arr_h[:-1] + arr_h[1:]
    arr_residual[1:-1] = 24.0 * (arr_slope[1:] + arr_slope[:-1]) + 8.0 * (
        arr_h[:-1] * arr_abs[:-2]
        + 2.0 * (arr_h[:-1] + arr_h[1:]) * arr_abs[1:-1]
        + arr_h[1:] * arr_abs[2:]
    )
    if tuple_end_slopes is not None:
        _bound_clamped_rows(
            arr_h=arr_h,
            arr_slope=arr_slope,
            arr_abs=arr_abs,
            list_system=[arr_residual, arr_margin],
            tuple_end_slopes=tuple_end_slopes,
        )
    return float(_UNIT_ROUNDOFF * np.max(arr_residual / arr_margin))


@type_checker
def _bound_value_terms(
    *,
    arr_a: NDArray[np.float64],
    arr_b: NDArray[np.float64],
    arr_h: NDArray[np.float64],
    list_ends: list[NDArray[np.float64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the term magnitudes and the moment-error gain of S(x)."""
    arr_y0, arr_rise, arr_m0, arr_jump, arr_sum = list_ends
    arr_bend = arr_b * (arr_b * (arr_b * arr_jump + 3.0 * arr_m0) + arr_sum)
    arr_terms = arr_y0 + arr_b * arr_rise + arr_bend * arr_h * arr_h / 6.0
    return arr_terms, (arr_a**3 + arr_a + arr_b**3 + arr_b) * arr_h * arr_h / 6.0


@type_checker
def _bound_slope_terms(
    *,
    arr_a: NDArray[np.float64],
    arr_b: NDArray[np.float64],
    arr_h: NDArray[np.float64],
    list_ends: list[NDArray[np.float64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the term magnitudes and the moment-error gain of S'(x)."""
    _, arr_rise, arr_m0, arr_jump, arr_sum = list_ends
    arr_bend = arr_b * (3.0 * arr_b * arr_jump + 6.0 * arr_m0) + arr_sum
    arr_terms = arr_rise / arr_h + arr_bend * arr_h / 6.0
    return arr_terms, (3.0 * arr_a**2 + 3.0 * arr_b**2 + 2.0) * arr_h / 6.0


@type_checker
def _bound_curvature_terms(
    *,
    arr_a: NDArray[np.float64],
    arr_b: NDArray[np.float64],
    arr_h: NDArray[np.float64],
    list_ends: list[NDArray[np.float64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the term magnitudes and the moment-error gain of S''(x)."""
    _, _, arr_m0, arr_jump, _ = list_ends
    return arr_m0 + arr_b * arr_jump, arr_a + arr_b


_SPLINE_BOUNDS = {0: _bound_value_terms, 1: _bound_slope_terms, 2: _bound_curvature_terms}


@type_checker
def _bound_spline_error(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    arr_m: NDArray[np.float64],
    float_moment_error: float,
    int_derivative: int,
) -> NDArray[np.float64]:
    """Bound the evaluation error: rounding of each term plus the effect of the moment error."""
    arr_i, arr_h, arr_a, arr_b = _spline_terms(arr_x, arr_q=arr_q)
    arr_m0, arr_m1 = arr_m[arr_i], arr_m[arr_i + 1]
    arr_terms, arr_gain = _SPLINE_BOUNDS[int_derivative](
        arr_a=np.asarray(np.abs(arr_a)),
        arr_b=np.asarray(np.abs(arr_b)),
        arr_h=np.asarray(arr_h),
        list_ends=[
            np.asarray(np.abs(arr_y[arr_i])),
            np.asarray(np.abs(arr_y[arr_i + 1] - arr_y[arr_i])),
            np.asarray(np.abs(arr_m0)),
            np.asarray(np.abs(arr_m1 - arr_m0)),
            np.asarray(np.abs(2.0 * arr_m0 + arr_m1)),
        ],
    )
    return np.asarray(16.0 * _UNIT_ROUNDOFF * arr_terms + float_moment_error * arr_gain)


@type_checker
def _build_rows_exactly(
    list_h: list[Fraction],
    *,
    list_slope: list[Fraction],
    tuple_end_slopes: tuple[float, float] | None,
) -> list[list[Fraction]]:
    """Return one ``[lower, diagonal, upper, right-hand side]`` row per knot."""
    list_natural = [Fraction(0), Fraction(1), Fraction(0), Fraction(0)]
    list_rows = [list(list_natural)]
    list_rows += [
        [
            list_h[i - 1],
            2 * (list_h[i - 1] + list_h[i]),
            list_h[i],
            6 * (list_slope[i] - list_slope[i - 1]),
        ]
        for i in range(1, len(list_h))
    ]
    list_rows.append(list(list_natural))
    if tuple_end_slopes is not None:
        cls_start, cls_end = (Fraction(float(float_end)) for float_end in tuple_end_slopes)
        list_rows[0] = [Fraction(0), 2 * list_h[0], list_h[0], 6 * (list_slope[0] - cls_start)]
        cls_rhs = 6 * (cls_end - list_slope[-1])
        list_rows[-1] = [list_h[-1], 2 * list_h[-1], Fraction(0), cls_rhs]
    return list_rows


@type_checker
def _eliminate_exactly(list_rows: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the rows with the sub-diagonal eliminated."""
    list_swept = [list_rows[0]]
    for cls_lower, cls_diag, cls_upper, cls_rhs in list_rows[1:]:
        cls_factor = cls_lower / list_swept[-1][1]
        list_swept.append(
            [
                cls_lower,
                cls_diag - cls_factor * list_swept[-1][2],
                cls_upper,
                cls_rhs - cls_factor * list_swept[-1][3],
            ]
        )
    return list_swept


@type_checker
def _solve_moments_exactly(
    list_x: list[Fraction],
    *,
    list_y: list[Fraction],
    tuple_end_slopes: tuple[float, float] | None,
) -> list[Fraction]:
    """Solve the spline system for the second derivatives in rational arithmetic."""
    list_h = [list_x[i + 1] - list_x[i] for i in range(len(list_x) - 1)]
    list_slope = [(list_y[i + 1] - list_y[i]) / list_h[i] for i in range(len(list_h))]
    list_swept = _eliminate_exactly(
        _build_rows_exactly(list_h, list_slope=list_slope, tuple_end_slopes=tuple_end_slopes)
    )
    list_m = [list_swept[-1][3] / list_swept[-1][1]]
    for _, cls_diag, cls_upper, cls_rhs in reversed(list_swept[:-1]):
        list_m.append((cls_rhs - cls_upper * list_m[-1]) / cls_diag)
    return list_m[::-1]


@type_checker
def _evaluate_piece_exactly(
    cls_q: Fraction,
    *,
    list_x: list[Fraction],
    list_y: list[Fraction],
    list_m: list[Fraction],
    int_derivative: int,
) -> Fraction:
    """Evaluate the cubic piece that holds, or is nearest to, ``cls_q``."""
    i = min(max(bisect_right(list_x, cls_q) - 1, 0), len(list_x) - 2)
    cls_h, cls_m0, cls_m1 = list_x[i + 1] - list_x[i], list_m[i], list_m[i + 1]
    cls_b = (cls_q - list_x[i]) / cls_h
    cls_a = 1 - cls_b
    dict_orders = {
        0: lambda: (
            cls_a * list_y[i]
            + cls_b * list_y[i + 1]
            + ((cls_a**3 - cls_a) * cls_m0 + (cls_b**3 - cls_b) * cls_m1) * cls_h**2 / 6
        ),
        1: lambda: (
            (list_y[i + 1] - list_y[i]) / cls_h
            + ((3 * cls_b**2 - 1) * cls_m1 - (3 * cls_a**2 - 1) * cls_m0) * cls_h / 6
        ),
        2: lambda: cls_a * cls_m0 + cls_b * cls_m1,
    }
    return dict_orders[int_derivative]()


@type_checker
def _evaluate_spline_exactly(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    tuple_end_slopes: tuple[float, float] | None,
    int_derivative: int,
) -> list[float]:
    """Solve the spline system and evaluate it in rational arithmetic, then round once."""
    list_x = [Fraction(float(float_x)) for float_x in arr_x]
    list_y = [Fraction(float(float_y)) for float_y in arr_y]
    list_m = _solve_moments_exactly(list_x, list_y=list_y, tuple_end_slopes=tuple_end_slopes)
    return [
        _round_fraction(
            _evaluate_piece_exactly(
                Fraction(float(float_q)),
                list_x=list_x,
                list_y=list_y,
                list_m=list_m,
                int_derivative=int_derivative,
            )
        )
        for float_q in arr_q
    ]


@type_checker
def _find_inaccurate_values(
    arr_scaled: NDArray[np.float64],
    *,
    arr_v: NDArray[np.float64],
    arr_u: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    arr_m: NDArray[np.float64],
    tuple_end_slopes: tuple[float, float] | None,
    int_derivative: int,
) -> NDArray[np.bool_]:
    """Return the queries whose spline value is not proven accurate."""
    arr_error = _bound_spline_error(
        arr_v,
        arr_x=arr_u,
        arr_y=arr_y,
        arr_m=arr_m,
        float_moment_error=_SMALLEST_NORMAL
        + _bound_moment_error(arr_u, arr_y=arr_y, arr_m=arr_m, tuple_end_slopes=tuple_end_slopes),
        int_derivative=int_derivative,
    )
    float_data_scale = float(np.max(np.abs(arr_y)) / (arr_u[-1] - arr_u[0]) ** int_derivative)
    return _is_unproven(
        arr_scaled, arr_error=arr_error + _SMALLEST_NORMAL, float_scale=float_data_scale
    )


@type_checker
def _spline_ordinate_exponent(
    arr_y: NDArray[np.float64], *, arr_slopes: NDArray[np.float64], int_x: int
) -> int:
    """Return the exponent that brings both the ordinates and the end rises to about 1.

    A prescribed slope times the knot span is a rise, so it counts like an ordinate.
    """
    arr_values = np.concatenate([np.abs(arr_y), np.abs(arr_slopes)])
    arr_exponents = np.frexp(arr_values)[1]
    arr_exponents[arr_y.size :] += int_x + 1
    arr_present = arr_exponents[arr_values != 0.0]
    int_top = int(np.max(arr_present)) if arr_present.size else 0
    return _keep_ordinates_exact(arr_y, int_exponent=int_top)


@type_checker
def _evaluate_spline_scaled(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    str_boundary: str,
    tuple_slopes: tuple[float, float],
    int_derivative: int,
    tuple_exponents: tuple[int, int],
) -> NDArray[np.float64]:
    """Evaluate in floating point with the knots and data divided by powers of two."""
    int_x, int_y = tuple_exponents
    arr_u, arr_v = _rescale_abscissae(arr_x, arr_q=arr_q, int_exponent=int_x)
    arr_s = np.asarray(np.ldexp(arr_y, -int_y))
    tuple_scaled = (
        float(np.ldexp(tuple_slopes[0], int_x - int_y)),
        float(np.ldexp(tuple_slopes[1], int_x - int_y)),
    )
    arr_m = _spline_second_derivatives(
        arr_u, arr_y=arr_s, str_boundary=str_boundary, tuple_end_slopes=tuple_scaled
    )
    arr_scaled = _SPLINE_DERIVATIVE[int_derivative](arr_u, arr_y=arr_s, arr_m=arr_m, arr_q=arr_v)
    return _require_finite_result(np.ldexp(arr_scaled, int_y - int_x * int_derivative))


@type_checker
def _evaluate_spline_plain(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    str_boundary: str,
    tuple_slopes: tuple[float, float],
    int_derivative: int,
) -> NDArray[np.float64]:
    """Evaluate in the units of the data; only an extreme knot span is rescaled."""
    int_x = _span_exponent(arr_x)
    if abs(int_x) <= _SAFE_SPAN_EXPONENT:
        int_x = 0
    return _evaluate_spline_scaled(
        arr_q,
        arr_x=arr_x,
        arr_y=arr_y,
        str_boundary=str_boundary,
        tuple_slopes=tuple_slopes,
        int_derivative=int_derivative,
        tuple_exponents=(int_x, 0),
    )


@type_checker
def _choose_spline_units(
    arr_x: NDArray[np.float64],
    *,
    arr_y: NDArray[np.float64],
    arr_slopes: NDArray[np.float64],
) -> tuple[int, int, bool]:
    """Return unit-sized exponents for knots and ordinates, and whether they lose bits."""
    int_x = _span_exponent(arr_x) - 1
    int_y = _spline_ordinate_exponent(arr_y, arr_slopes=arr_slopes, int_x=int_x)
    bool_lossy = (
        np.any(_scale_exactly(arr_x, int_exponent=int_x)[1])
        | np.any(_scale_exactly(arr_y, int_exponent=int_y)[1])
        | np.any(_scale_exactly(arr_slopes, int_exponent=int_y - int_x)[1])
    )
    return int_x, int_y, bool(bool_lossy)


@type_checker
def _rescale_spline(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    str_boundary: str,
    tuple_slopes: tuple[float, float],
    int_derivative: int,
) -> NDArray[np.float64]:
    """Evaluate in unit-sized units, refusing a scaling that would drop bits."""
    int_x, int_y, bool_lossy = _choose_spline_units(
        arr_x, arr_y=arr_y, arr_slopes=np.asarray(tuple_slopes, dtype=np.float64)
    )
    _require(
        bool_ok=not bool_lossy,
        str_message="spline overflows binary64 and cannot be rescaled without losing precision",
    )
    return _evaluate_spline_scaled(
        arr_q,
        arr_x=arr_x,
        arr_y=arr_y,
        str_boundary=str_boundary,
        tuple_slopes=tuple_slopes,
        int_derivative=int_derivative,
        tuple_exponents=(int_x, int_y),
    )


@type_checker
def _screen_spline(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    str_boundary: str,
    tuple_slopes: tuple[float, float],
    int_derivative: int,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return the floating-point values and where their error bound does not prove them."""
    int_x, int_y, bool_lossy = _choose_spline_units(
        arr_x, arr_y=arr_y, arr_slopes=np.asarray(tuple_slopes, dtype=np.float64)
    )
    arr_u, arr_v = _rescale_abscissae(arr_x, arr_q=arr_q, int_exponent=int_x)
    arr_s = np.asarray(np.ldexp(arr_y, -int_y))
    tuple_scaled = (
        float(np.ldexp(tuple_slopes[0], int_x - int_y)),
        float(np.ldexp(tuple_slopes[1], int_x - int_y)),
    )
    arr_m = _spline_second_derivatives(
        arr_u, arr_y=arr_s, str_boundary=str_boundary, tuple_end_slopes=tuple_scaled
    )
    arr_scaled = np.asarray(
        _SPLINE_DERIVATIVE[int_derivative](arr_u, arr_y=arr_s, arr_m=arr_m, arr_q=arr_v)
    )
    arr_bad = _find_inaccurate_values(
        arr_scaled,
        arr_v=arr_v,
        arr_u=arr_u,
        arr_y=arr_s,
        arr_m=arr_m,
        tuple_end_slopes=tuple_scaled if str_boundary == "clamped" else None,
        int_derivative=int_derivative,
    )
    arr_bad |= bool_lossy | _scale_exactly(arr_q, int_exponent=int_x)[1]
    return np.asarray(np.ldexp(arr_scaled, int_y - int_x * int_derivative)), arr_bad


@type_checker
def _screen_or_reject_spline(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    str_boundary: str,
    tuple_slopes: tuple[float, float],
    int_derivative: int,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Screen the floating-point values, rejecting every query if they cannot be computed."""
    try:
        return _screen_spline(
            arr_q,
            arr_x=arr_x,
            arr_y=arr_y,
            str_boundary=str_boundary,
            tuple_slopes=tuple_slopes,
            int_derivative=int_derivative,
        )
    except ValueError:
        return np.zeros(arr_q.shape), np.ones(arr_q.shape, dtype=bool)


@type_checker
def _evaluate_spline_outside(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    str_boundary: str,
    tuple_slopes: tuple[float, float],
    int_derivative: int,
) -> NDArray[np.float64]:
    """Evaluate outside the knots, going exact once for whatever floating point cannot prove."""
    if not (np.any(arr_y) or any(tuple_slopes)):
        return np.zeros(arr_q.shape)
    arr_value, arr_bad = _screen_or_reject_spline(
        arr_q,
        arr_x=arr_x,
        arr_y=arr_y,
        str_boundary=str_boundary,
        tuple_slopes=tuple_slopes,
        int_derivative=int_derivative,
    )
    return _require_finite_result(
        _replace_inaccurate(
            arr_value,
            arr_bad=arr_bad,
            arr_q=arr_q,
            fn_exact=functools.partial(
                _evaluate_spline_exactly,
                arr_x=arr_x,
                arr_y=arr_y,
                tuple_end_slopes=tuple_slopes if str_boundary == "clamped" else None,
                int_derivative=int_derivative,
            ),
        )
    )


@type_checker
def _may_underflow(
    arr_x: NDArray[np.float64],
    *,
    arr_y: NDArray[np.float64],
    tuple_slopes: tuple[float, float],
) -> bool:
    """Return whether slopes or curvatures in the units of the data can underflow.

    True when the largest ordinate (or end rise), divided by the knot span up to twice, is
    below about ``1e-301``.
    """
    int_span = _span_exponent(arr_x)
    float_largest = max(
        float(np.max(np.abs(arr_y))), *(float(np.ldexp(abs(s), int_span)) for s in tuple_slopes)
    )
    return math.frexp(float_largest)[1] - 2 * max(int_span, 0) < _UNDERFLOW_RISK_EXPONENT


@type_checker
def _evaluate_spline_unscaled(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    str_boundary: str,
    tuple_slopes: tuple[float, float],
    int_derivative: int,
) -> NDArray[np.float64]:
    """Evaluate queries that unit-sized units could not hold.

    The units of the data are used, unless a slope or curvature there can underflow: then the
    queries are evaluated as outside the knots, which goes exact.
    """
    fn_evaluate = (_evaluate_spline_plain, _evaluate_spline_outside)[
        _may_underflow(arr_x, arr_y=arr_y, tuple_slopes=tuple_slopes)
    ]
    return fn_evaluate(
        arr_q,
        arr_x=arr_x,
        arr_y=arr_y,
        str_boundary=str_boundary,
        tuple_slopes=tuple_slopes,
        int_derivative=int_derivative,
    )


@type_checker
def _evaluate_spline_inside(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    str_boundary: str,
    tuple_slopes: tuple[float, float],
    int_derivative: int,
) -> NDArray[np.float64]:
    """Evaluate inside the knots, in floating point wherever that is safe.

    Unit-sized units come first, so curvatures do not underflow. See
    ``_evaluate_spline_unscaled`` for data that scaling cannot hold.
    """
    fn_rescaled, fn_unscaled = (
        functools.partial(
            fn_evaluate,
            arr_q,
            arr_x=arr_x,
            arr_y=arr_y,
            str_boundary=str_boundary,
            tuple_slopes=tuple_slopes,
            int_derivative=int_derivative,
        )
        for fn_evaluate in (_rescale_spline, _evaluate_spline_unscaled)
    )
    return _retry_on_value_error(fn_rescaled, fn_second=fn_unscaled)


@type_checker
def _evaluate_spline(
    arr_q: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
    str_boundary: str,
    tuple_end_slopes: tuple[float, float],
    int_derivative: int,
) -> NDArray[np.float64]:
    """Evaluate the validated spline, treating queries inside and outside the knots apart."""
    tuple_slopes = tuple_end_slopes if str_boundary == "clamped" else (0.0, 0.0)
    arr_inside = np.asarray((arr_q >= arr_x[0]) & (arr_q <= arr_x[-1]))
    arr_out = np.zeros(arr_q.shape)
    list_parts = [
        (arr_inside, _evaluate_spline_inside),
        (np.asarray(~arr_inside), _evaluate_spline_outside),
    ]
    for arr_where, fn_evaluate in [part for part in list_parts if np.any(part[0])]:
        arr_out[arr_where] = fn_evaluate(
            arr_q[arr_where],
            arr_x=arr_x,
            arr_y=arr_y,
            str_boundary=str_boundary,
            tuple_slopes=tuple_slopes,
            int_derivative=int_derivative,
        )
    return arr_out


@type_checker
@np.errstate(over="ignore", invalid="ignore")
def cubic_spline(
    arr_x: ArrayLike,
    *,
    arr_y: ArrayLike,
    arr_x_new: ArrayLike,
    str_boundary: Boundary = "natural",
    float_slope_start: float = 0.0,
    float_slope_end: float = 0.0,
    int_derivative: int = 0,
    str_extrapolation: Extrapolation = "raise",
) -> NDArray[np.float64]:
    """Evaluate the cubic spline through the knots, or one of its derivatives [1]_.

    The spline is C2 at the knots. The second derivatives at the knots solve a tridiagonal
    system, handled by the Thomas algorithm: O(n) to build, O(m log n) to evaluate m points.

    Parameters
    ----------
    arr_x : ArrayLike
        Strictly increasing abscissae.
    arr_y : ArrayLike
        Ordinates, one per abscissa.
    arr_x_new : ArrayLike
        Query points.
    str_boundary : Boundary
        ``"natural"`` (default) sets the second derivative to zero at both ends; ``"clamped"``
        prescribes the first derivative there.
    float_slope_start : float
        First derivative at ``arr_x[0]``; used only when ``str_boundary`` is ``"clamped"``.
    float_slope_end : float
        First derivative at ``arr_x[-1]``; used only when ``str_boundary`` is ``"clamped"``.
    int_derivative : int
        Order of the derivative to evaluate: 0 (value), 1 or 2.
    str_extrapolation : Extrapolation
        ``"raise"`` (default) fails outside the knot range, ``"clamp"`` evaluates at the
        nearest end knot (values only, rejected with ``int_derivative`` above 0) and
        ``"extrapolate"`` continues the first or last cubic piece. Inside the knots the value is
        floating point only. Outside them, a value whose floating-point error bound exceeds
        ``1e-8`` (relative to the larger of it and the data scale) is computed in exact rational
        arithmetic instead.

    Returns
    -------
    NDArray[np.float64]
        Spline values (or derivatives), shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed or non-finite knots or queries, an unknown boundary, policy or derivative
        order, ``"clamp"`` with ``int_derivative`` above 0, an out-of-range point under
        ``"raise"``, or when the value at a query is beyond the binary64 range. Queries
        inside the knots also raise for a knot spacing that vanishes against the knot span
        and for moments that overflow binary64; outside them the exact path answers.

    References
    ----------
    .. [1] BURDEN, R. L.; FAIRES, J. D. *Numerical Analysis*. 9th ed. Boston: Brooks/Cole,
       2011. ISBN 978-0-538-73351-9. Chap. 3, Sec. 3.5 (cubic spline interpolation).
    """
    arr_x_f, arr_y_f = _validate_sorted_knots(arr_x, arr_y=arr_y)
    _require(
        bool_ok=str_boundary in _BOUNDARY_ENDS,
        str_message=f"unknown boundary condition: {str_boundary!r}",
    )
    _require(
        bool_ok=int_derivative in _SPLINE_DERIVATIVE,
        str_message="int_derivative must be 0, 1 or 2",
    )
    _require(
        bool_ok=not (str_extrapolation == "clamp" and int_derivative > 0),
        str_message="clamp holds the end value, so its derivative is undefined; use 'extrapolate'",
    )
    arr_q = _apply_extrapolation(arr_x_f, arr_x_new=arr_x_new, str_extrapolation=str_extrapolation)
    _require(
        bool_ok=str_boundary != "clamped"
        or bool(np.isfinite([float_slope_start, float_slope_end]).all()),
        str_message="clamped end slopes must be finite",
    )
    return _evaluate_spline(
        arr_q,
        arr_x=arr_x_f,
        arr_y=arr_y_f,
        str_boundary=str_boundary,
        tuple_end_slopes=(float_slope_start, float_slope_end),
        int_derivative=int_derivative,
    )
