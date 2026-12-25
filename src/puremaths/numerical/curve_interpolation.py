r"""Curve interpolation: log-linear (flat forward) and monotone cubic.

Plain ``x`` and ``y`` arrays, with no rates and no day counts. Both functions take the same
arguments as :func:`puremaths.numerical.interpolation.linear_interpolation`.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import type_checker
from puremaths.numerical.interpolation import (
    Extrapolation,
    _apply_extrapolation,
    _segment_index,
    _validate_sorted_knots,
    linear_interpolation,
)


_TINY = np.finfo(np.float64).tiny


@type_checker
def _require_representable(arr_value: NDArray[np.float64], *, str_message: str) -> None:
    """Raise ``ArithmeticError`` with ``str_message`` when a value is NaN or infinite."""
    if not np.all(np.isfinite(arr_value)):
        raise ArithmeticError(str_message)


@type_checker
def _require_positive(arr_y: NDArray[np.float64]) -> None:
    """Raise ``ValueError`` unless every ordinate is above zero, as a logarithm needs."""
    if not np.all(arr_y > 0):
        raise ValueError("array_y must be strictly positive")


@type_checker
def log_linear_interpolation(
    array_x: ArrayLike,
    *,
    array_y: ArrayLike,
    array_x_new: ArrayLike,
    str_extrapolation: Extrapolation = "raise",
) -> NDArray[np.float64]:
    r"""Interpolate linearly on the logarithm of the ordinates.

    On :math:`[x_i, x_{i+1}]`, with :math:`t = (x - x_i)/(x_{i+1} - x_i)`,

    .. math::

        y(x) = \exp\left((1 - t) \ln y_i + t \ln y_{i+1}\right)

    so :math:`(\ln y)'` is constant between knots. On discount factors this is **flat forward**
    interpolation: the continuously compounded forward rate :math:`-(\ln y)'` of each interval
    is constant.

    Parameters
    ----------
    array_x : ArrayLike
        Strictly increasing abscissae.
    array_y : ArrayLike
        Strictly positive ordinates, one per abscissa.
    array_x_new : ArrayLike
        Query points.
    str_extrapolation : Extrapolation
        ``"raise"`` (default) fails outside the knot range, ``"clamp"`` holds the end ordinate
        and ``"extrapolate"`` keeps the growth rate of the first or last interval.

    Returns
    -------
    NDArray[np.float64]
        Interpolated values, shaped like ``array_x_new``.

    Raises
    ------
    ValueError
        On malformed or non-finite input, a non-positive ordinate, an unknown policy, or an
        out-of-range point under ``"raise"``.
    ArithmeticError
        If a value overflows, or falls below the smallest normal float.

    Notes
    -----
    The work is :func:`~puremaths.numerical.interpolation.linear_interpolation` on
    :math:`\ln y`: O(n + m log n) time and O(n + m) memory for n knots and m queries. A knot
    is returned to within rounding of the logarithm, not bit for bit.
    """
    arr_y = as_float_array(array_y)
    _require_positive(arr_y)
    arr_log = linear_interpolation(
        array_x, arr_y=np.log(arr_y), arr_x_new=array_x_new, str_extrapolation=str_extrapolation
    )
    with np.errstate(over="ignore", under="ignore"):
        arr_value = np.asarray(np.exp(arr_log))
    _require_representable(
        np.where(arr_value >= _TINY, arr_value, np.inf),
        str_message="the value overflows or underflows binary64",
    )
    return arr_value


@type_checker
def _share(
    arr_first: NDArray[np.float64], *, arr_second: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return ``first / (first + second)`` for positive widths, without overflowing the sum."""
    return arr_first / 2 / (arr_first / 2 + arr_second / 2)


@type_checker
def _interior_slopes(
    arr_h: NDArray[np.float64], *, arr_d: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the weighted harmonic mean of adjacent secants, zero unless their signs agree.

    The smaller secant is factored out, so that no reciprocal can overflow.
    """
    arr_left, arr_right = arr_d[:-1], arr_d[1:]
    arr_part = _share(arr_h[:-1], arr_second=arr_h[1:])
    arr_small = np.where(np.abs(arr_left) < np.abs(arr_right), arr_left, arr_right)
    with np.errstate(invalid="ignore"):
        arr_mean = arr_small / (
            (2 - arr_part) / 3 * (arr_small / arr_left)
            + (1 + arr_part) / 3 * (arr_small / arr_right)
        )
    return np.asarray(np.where(np.sign(arr_left) * np.sign(arr_right) > 0, arr_mean, 0.0))


@type_checker
def _end_slope(arr_h: NDArray[np.float64], *, arr_d: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the one-sided three-point slope at an end, limited so the shape is kept.

    ``arr_h`` and ``arr_d`` hold the widths and secants of the end interval and its neighbour.
    """
    float_end, float_next = arr_d[0], arr_d[-1]
    with np.errstate(over="ignore"):
        float_slope = float_end + _share(arr_h[:1], arr_second=arr_h[-1:]) * (
            float_end - float_next
        )
        arr_steep = (np.sign(float_end) != np.sign(float_next)) & (
            np.abs(float_slope) > 3 * np.abs(float_end)
        )
        arr_limited = np.where(arr_steep, 3 * float_end, float_slope)
    return np.asarray(np.where(np.sign(float_slope) == np.sign(float_end), arr_limited, 0.0))


@type_checker
def _knot_slopes(arr_h: NDArray[np.float64], *, arr_d: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the PCHIP slope at every knot; two knots give the straight line."""
    int_near = min(1, arr_d.size - 1)
    list_first, list_last = [0, int_near], [-1, -1 - int_near]
    return np.concatenate(
        [
            _end_slope(arr_h[list_first], arr_d=arr_d[list_first]),
            _interior_slopes(arr_h, arr_d=arr_d),
            _end_slope(arr_h[list_last], arr_d=arr_d[list_last]),
        ]
    )


@type_checker
def _secants(
    arr_x: NDArray[np.float64], *, arr_y: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the widths and secant slopes, raising when binary64 cannot hold them."""
    with np.errstate(over="ignore", under="ignore"):
        arr_h, arr_rise = np.diff(arr_x), np.diff(arr_y)
        arr_d = arr_rise / arr_h
    arr_lost = (arr_rise != 0) & (np.abs(arr_d) < _TINY)
    _require_representable(
        np.where(arr_lost | np.isinf(arr_h), np.inf, arr_d),
        str_message="a knot width or secant slope overflows or underflows binary64",
    )
    return arr_h, arr_d


@type_checker
def _hermite_value(
    arr_t: NDArray[np.float64],
    *,
    arr_y0: NDArray[np.float64],
    arr_y1: NDArray[np.float64],
    arr_tangent0: NDArray[np.float64],
    arr_tangent1: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate the cubic Hermite piece; tangents are slopes times the interval width.

    Inside the interval the piece is monotone, so clipping to the end ordinates only removes
    rounding.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        arr_rise_weight = arr_t * arr_t * (3 - 2 * arr_t)
        arr_value = (
            arr_y0 * (1 - arr_rise_weight)
            + arr_y1 * arr_rise_weight
            + arr_tangent0 * (arr_t * (1 - arr_t) ** 2)
            + arr_tangent1 * (arr_t * arr_t * (arr_t - 1))
        )
    arr_clipped = np.clip(arr_value, np.minimum(arr_y0, arr_y1), np.maximum(arr_y0, arr_y1))
    return np.asarray(np.where((arr_t >= 0) & (arr_t <= 1), arr_clipped, arr_value))


@type_checker
def monotone_cubic_interpolation(
    array_x: ArrayLike,
    *,
    array_y: ArrayLike,
    array_x_new: ArrayLike,
    str_extrapolation: Extrapolation = "raise",
) -> NDArray[np.float64]:
    r"""Interpolate with a shape-preserving piecewise cubic (PCHIP slopes).

    The curve is a cubic Hermite spline [1]_. With widths :math:`h_k = x_{k+1} - x_k` and
    secants :math:`d_k`, the slope :math:`m_k` at an interior knot is zero when
    :math:`d_{k-1}` and :math:`d_k` differ in sign or one is zero, and otherwise the weighted
    harmonic mean [2]_

    .. math::

        \frac{w_1 + w_2}{m_k} = \frac{w_1}{d_{k-1}} + \frac{w_2}{d_k},
        \qquad w_1 = 2 h_k + h_{k-1},\quad w_2 = h_k + 2 h_{k-1}

    The end slopes use a limited three-point formula [2]_. Each interval is then monotone
    between its ordinates, so there is no overshoot. The first derivative is continuous; the
    second may jump.

    Parameters
    ----------
    array_x : ArrayLike
        Strictly increasing abscissae.
    array_y : ArrayLike
        Ordinates, one per abscissa.
    array_x_new : ArrayLike
        Query points.
    str_extrapolation : Extrapolation
        ``"raise"`` (default) fails outside the knot range, ``"clamp"`` holds the end ordinate
        and ``"extrapolate"`` continues the end cubic, which **need not stay monotone**.

    Returns
    -------
    NDArray[np.float64]
        Interpolated values, shaped like ``array_x_new``.

    Raises
    ------
    ValueError
        On malformed or non-finite input, an unknown policy, or an out-of-range point under
        ``"raise"``.
    ArithmeticError
        If a width, secant slope or value is beyond binary64.

    Notes
    -----
    O(n) time for the slopes and O(m log n) for m queries; O(n + m) memory. This is the rule
    of ``scipy.interpolate.PchipInterpolator``, not the Hyman filter of a given spline.

    References
    ----------
    .. [1] CUBIC Hermite spline. In: *Wikipedia*. Available at:
       https://en.wikipedia.org/wiki/Cubic_Hermite_spline. Accessed: 25 Dec. 2026.
    .. [2] SCIPY. ``scipy/interpolate/_cubic.py``, class ``PchipInterpolator``. Available at:
       https://github.com/scipy/scipy/blob/main/scipy/interpolate/_cubic.py. Accessed:
       25 Dec. 2026.
    """
    arr_x, arr_y = _validate_sorted_knots(array_x, arr_y=array_y)
    arr_q = _apply_extrapolation(arr_x, arr_x_new=array_x_new, str_extrapolation=str_extrapolation)
    arr_h, arr_d = _secants(arr_x, arr_y=arr_y)
    arr_m = _knot_slopes(arr_h, arr_d=arr_d)
    arr_i = _segment_index(arr_x, arr_q=arr_q)
    with np.errstate(over="ignore", invalid="ignore"):
        arr_value = _hermite_value(
            np.asarray((arr_q - arr_x[arr_i]) / arr_h[arr_i]),
            arr_y0=np.asarray(arr_y[arr_i]),
            arr_y1=np.asarray(arr_y[arr_i + 1]),
            arr_tangent0=np.asarray(arr_m[arr_i] * arr_h[arr_i]),
            arr_tangent1=np.asarray(arr_m[arr_i + 1] * arr_h[arr_i]),
        )
    _require_representable(arr_value, str_message="the value overflows binary64")
    return arr_value
