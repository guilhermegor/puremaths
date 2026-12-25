"""Interpolation of tabulated data: linear, nearest, Lagrange, Newton and cubic spline.

Every function takes the abscissae and the ordinates (never a "curve") and returns the
interpolant evaluated at the requested points. Binary64 floats are used on purpose: the results
are approximations, so ``Decimal`` would only add digits to an approximate value.
"""

from collections.abc import Callable
from fractions import Fraction
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import type_checker


Extrapolation = Literal["raise", "clamp", "extrapolate"]
Boundary = Literal["natural", "clamped"]

_MIN_KNOTS = 2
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
def _is_past_midpoint(float_q: float, *, float_low: float, float_high: float) -> bool:
    """Return whether ``float_q`` is strictly closer to ``float_high``, in exact arithmetic."""
    return 2 * Fraction(float_q) > Fraction(float_low) + Fraction(float_high)


@type_checker
def _is_nearer_upper(
    arr_q: NDArray[np.float64], *, arr_low: ArrayLike, arr_high: ArrayLike
) -> NDArray[np.bool_]:
    """Return where each query is strictly closer to ``arr_high`` than to ``arr_low``.

    Rounding is monotonic, so two different rounded distances are already in the right order.
    Only equal ones can hide a difference, and those are compared in exact arithmetic.
    """
    arr_low_f, arr_high_f = as_float_array(arr_low), as_float_array(arr_high)
    with np.errstate(over="ignore"):
        arr_below, arr_above = arr_q - arr_low_f, arr_high_f - arr_q
    arr_upper = np.array(arr_below > arr_above)
    arr_tied = np.asarray(arr_below == arr_above)
    arr_upper[arr_tied] = [
        _is_past_midpoint(float_q, float_low=float_low, float_high=float_high)
        for float_q, float_low, float_high in zip(
            arr_q[arr_tied], arr_low_f[arr_tied], arr_high_f[arr_tied], strict=True
        )
    ]
    return arr_upper


@type_checker
def _span_exponent(arr_x: NDArray[np.float64]) -> int:
    """Return the base-2 exponent of the knot span, 1025 when the span itself overflows."""
    with np.errstate(over="ignore"):
        float_span = float(np.max(arr_x) - np.min(arr_x))
    return int(np.frexp(float_span)[1]) if np.isfinite(float_span) else 1025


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
    but extrapolating a polynomial is unreliable.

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
        On malformed knots, or when evaluating the interpolant overflows binary64 at a
        query.

    References
    ----------
    .. [1] BURDEN, R. L.; FAIRES, J. D. *Numerical Analysis*. 9th ed. Boston: Brooks/Cole,
       2011. ISBN 978-0-538-73351-9. Chap. 3, Sec. 3.1 (Lagrange polynomial).
    """
    arr_x_f, arr_y_f = _validate_distinct_knots(arr_x, arr_y=arr_y)
    arr_q = _as_finite_array(arr_x_new, str_name="arr_x_new")
    arr_column = arr_q.reshape(-1, 1)
    arr_total = np.zeros(arr_q.size)
    for int_j in range(arr_x_f.size):
        arr_others = np.delete(arr_x_f, int_j)
        arr_ratio = _quotient_of_differences(
            arr_column, arr_b=arr_others, arr_c=arr_x_f[int_j], arr_d=arr_others
        )
        arr_total += arr_y_f[int_j] * np.prod(arr_ratio, axis=1)
    return _require_finite_result(arr_total.reshape(arr_q.shape))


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
    arr_coef = arr_y_f.copy()
    for int_j in range(1, arr_x_f.size):
        arr_coef[int_j:] = _quotient_of_differences(
            arr_coef[int_j:],
            arr_b=arr_coef[int_j - 1 : -1],
            arr_c=arr_x_f[int_j:],
            arr_d=arr_x_f[:-int_j],
        )
    _require(
        bool_ok=bool(np.all(np.isfinite(arr_coef))),
        str_message="divided differences overflow binary64 for these knots and ordinates",
    )
    return arr_coef


@type_checker
@np.errstate(over="ignore", invalid="ignore")
def newton_interpolation(
    arr_x: ArrayLike, *, arr_y: ArrayLike, arr_x_new: ArrayLike
) -> NDArray[np.float64]:
    """Evaluate the Newton form of the interpolating polynomial by nested multiplication [1]_.

    Same polynomial as ``lagrange_interpolation`` (and the same Runge-phenomenon caveat), but
    the O(n^2) coefficient pass is done once and each query then costs O(n).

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
        coefficient that overflows binary64, or when evaluating the interpolant overflows
        binary64 at a query.

    References
    ----------
    .. [1] BURDEN, R. L.; FAIRES, J. D. *Numerical Analysis*. 9th ed. Boston: Brooks/Cole,
       2011. ISBN 978-0-538-73351-9. Chap. 3, Sec. 3.3 (divided differences).
    """
    arr_x_f, arr_y_f = _validate_distinct_knots(arr_x, arr_y=arr_y)
    arr_q = _as_finite_array(arr_x_new, str_name="arr_x_new")
    arr_u, arr_v = _rescale_abscissae(
        arr_x_f, arr_q=arr_q, int_exponent=_span_exponent(arr_x_f) - 2
    )
    arr_coef = newton_divided_differences(arr_u, arr_y=arr_y_f)
    arr_value = np.full(arr_v.shape, arr_coef[-1])
    for int_k in range(arr_u.size - 2, -1, -1):
        arr_value = arr_value * (arr_v - arr_u[int_k]) + arr_coef[int_k]
    return _require_finite_result(arr_value)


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

    No pivoting is done: the spline systems are strictly diagonally dominant, so it is stable.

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
        ``"extrapolate"`` continues the first or last cubic piece.

    Returns
    -------
    NDArray[np.float64]
        Spline values (or derivatives), shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed or non-finite knots or queries, an unknown boundary, policy or derivative
        order, ``"clamp"`` with ``int_derivative`` above 0, an out-of-range point under
        ``"raise"``, a knot spacing that vanishes against the knot span, moments that
        overflow binary64, or when evaluating the interpolant overflows binary64 at a query.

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
    int_exponent = _span_exponent(arr_x_f)
    if abs(int_exponent) <= _SAFE_SPAN_EXPONENT:
        int_exponent = 0
    arr_u, arr_v = _rescale_abscissae(arr_x_f, arr_q=arr_q, int_exponent=int_exponent)
    arr_m = _spline_second_derivatives(
        arr_u,
        arr_y=arr_y_f,
        str_boundary=str_boundary,
        tuple_end_slopes=(
            float(np.ldexp(float_slope_start, int_exponent)),
            float(np.ldexp(float_slope_end, int_exponent)),
        ),
    )
    fn_evaluate = _SPLINE_DERIVATIVE[int_derivative]
    arr_scaled = fn_evaluate(arr_u, arr_y=arr_y_f, arr_m=arr_m, arr_q=arr_v)
    return _require_finite_result(np.ldexp(arr_scaled, -int_exponent * int_derivative))
