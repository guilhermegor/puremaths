r"""Curve interpolation: log-linear (flat forward) and monotone cubic.

Plain ``x`` and ``y`` arrays, with no rates and no day counts. Both functions behave like
:func:`puremaths.numerical.interpolation.linear_interpolation`, but their keywords are
``array_y`` and ``array_x_new`` where it still has ``arr_y`` and ``arr_x_new``.

Data of extreme magnitude is first scaled by a power of two, which is exact, and each query is
measured from the nearer knot of its interval.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.typing import type_checker
from puremaths.numerical.interpolation import (
    Extrapolation,
    _apply_extrapolation,
    _segment_index,
    _validate_sorted_knots,
)


_TINY = np.finfo(np.float64).tiny
_EPS = np.finfo(np.float64).eps
_SAFE_EXPONENT = 256
_LOST_ACCURACY = 1e-8
_MIDDLE = 0.5
_CLOSE_RATIOS = (0.5, 2.0)
_LARGEST_POWER = 700.0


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
def _extreme_exponent(arr_value: NDArray[np.float64]) -> int:
    """Return the binary exponent of the largest magnitude, or 0 when it is moderate."""
    int_exponent = int(np.frexp(np.max(np.abs(arr_value)))[1])
    return int_exponent * int(abs(int_exponent) > _SAFE_EXPONENT)


@type_checker
def _scale_down(arr_value: NDArray[np.float64], *, int_exponent: int) -> NDArray[np.float64]:
    """Return ``arr_value * 2**-int_exponent``, refusing to change any entry."""
    arr_scaled = np.asarray(np.ldexp(arr_value, -int_exponent))
    if not np.array_equal(np.ldexp(arr_scaled, int_exponent), arr_value):
        raise ArithmeticError("the data spans more orders of magnitude than binary64 holds")
    return arr_scaled


@type_checker
def _locate(
    arr_x: NDArray[np.float64], *, arr_q: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    """Return each query's interval, its width, the nearer knot and the offset from it.

    The offset is in widths, from the right knot where the flag is set and from the left
    knot elsewhere. Queries are scaled like the knots, which are extreme or left alone.
    """
    int_exponent = _extreme_exponent(arr_x)
    arr_knots = _scale_down(arr_x, int_exponent=int_exponent)
    arr_points = np.asarray(np.ldexp(arr_q, -int_exponent))
    arr_i = _segment_index(arr_knots, arr_q=arr_points)
    arr_h = np.asarray(arr_knots[arr_i + 1] - arr_knots[arr_i])
    arr_from_left = np.asarray((arr_points - arr_knots[arr_i]) / arr_h)
    arr_right = np.asarray(arr_from_left > _MIDDLE)
    arr_offset = np.where(arr_right, (arr_points - arr_knots[arr_i + 1]) / arr_h, arr_from_left)
    return arr_i, arr_h, arr_right, np.asarray(arr_offset)


@type_checker
def _log_step(arr_y0: NDArray[np.float64], *, arr_y1: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``ln(y1 / y0)``, accurate also when the two are close."""
    arr_ratio = arr_y1 / arr_y0
    return np.asarray(
        np.where(
            (arr_ratio > _CLOSE_RATIOS[0]) & (arr_ratio < _CLOSE_RATIOS[1]),
            np.log1p((arr_y1 - arr_y0) / arr_y0),
            np.log(arr_y1) - np.log(arr_y0),
        )
    )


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
        If a value overflows or falls below the smallest normal float, or the abscissae
        cannot be scaled without loss.

    Notes
    -----
    The value is ``y * exp(u * ln(y1 / y0))`` from the nearer knot, with ``u`` the offset in
    widths, so a knot is returned exactly and nothing cancels far away. O(n + m log n) time
    and O(n + m) memory for n knots and m queries.
    """
    arr_x, arr_y = _validate_sorted_knots(array_x, arr_y=array_y)
    _require_positive(arr_y)
    arr_q = _apply_extrapolation(arr_x, arr_x_new=array_x_new, str_extrapolation=str_extrapolation)
    with np.errstate(all="ignore"):
        arr_i, _, arr_right, arr_offset = _locate(arr_x, arr_q=arr_q)
        arr_y0, arr_y1 = np.asarray(arr_y[arr_i]), np.asarray(arr_y[arr_i + 1])
        arr_near = np.where(arr_right, arr_y1, arr_y0)
        arr_power = _log_step(arr_y0, arr_y1=arr_y1) * arr_offset
        arr_value = np.asarray(
            np.where(
                np.abs(arr_power) < _LARGEST_POWER,
                arr_near * np.exp(arr_power),
                np.exp(np.log(arr_near) + arr_power),
            )
        )
    _require_representable(
        np.where(arr_value >= _TINY, arr_value, np.inf),
        str_message="the value overflows or underflows binary64",
    )
    return arr_value


@type_checker
def _share(
    arr_first: NDArray[np.float64], *, arr_second: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return ``first / (first + second)`` for positive widths, without overflow or underflow."""
    arr_top = np.maximum(arr_first, arr_second)
    return np.asarray((arr_first / arr_top) / (arr_first / arr_top + arr_second / arr_top))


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
    arr_mean = arr_small / (
        (2 - arr_part) / 3 * (arr_small / arr_left) + (1 + arr_part) / 3 * (arr_small / arr_right)
    )
    return np.asarray(np.where(np.sign(arr_left) * np.sign(arr_right) > 0, arr_mean, 0.0))


@type_checker
def _end_slope(arr_h: NDArray[np.float64], *, arr_d: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the one-sided three-point slope at an end, limited so the shape is kept.

    ``arr_h`` and ``arr_d`` hold the widths and secants of the end interval and its neighbour.
    """
    float_end, float_next = arr_d[0], arr_d[-1]
    float_slope = float_end + _share(arr_h[:1], arr_second=arr_h[-1:]) * (float_end - float_next)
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
    arr_offset: NDArray[np.float64],
    *,
    arr_right: NDArray[np.bool_],
    arr_y0: NDArray[np.float64],
    arr_y1: NDArray[np.float64],
    arr_tangent0: NDArray[np.float64],
    arr_tangent1: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate the cubic piece expanded about its nearer knot, refusing a cancelled result.

    Tangents are slopes times the width. A constant piece has zero coefficients, so it gives
    its ordinate at any distance. Inside the interval the piece is monotone, so clipping to
    the ordinates only removes rounding. Outside it, the rounding error of the terms is
    bounded and compared with the value and the ordinates.
    """
    arr_rise = arr_y1 - arr_y0
    arr_near = np.where(arr_right, arr_y1, arr_y0)
    arr_linear = np.where(arr_right, arr_tangent1, arr_tangent0)
    arr_square = np.where(
        arr_right,
        2 * arr_tangent1 + arr_tangent0 - 3 * arr_rise,
        3 * arr_rise - 2 * arr_tangent0 - arr_tangent1,
    )
    arr_cube = arr_tangent0 + arr_tangent1 - 2 * arr_rise
    arr_value = arr_near + arr_offset * (
        arr_linear + arr_offset * (arr_square + arr_offset * arr_cube)
    )
    arr_far = np.abs(arr_offset)
    arr_tangents = np.abs(arr_tangent0) + np.abs(arr_tangent1)
    arr_bound = (
        16
        * _EPS
        * (
            np.abs(arr_near)
            + arr_far
            * (
                np.abs(arr_linear)
                + np.abs(arr_rise)
                + arr_far
                * (
                    3 * np.abs(arr_rise)
                    + 2 * arr_tangents
                    + arr_far * (arr_tangents + 2 * np.abs(arr_rise))
                )
            )
        )
    )
    arr_outside = np.where(arr_right, arr_offset > 0, arr_offset < 0)
    arr_scale = np.maximum(np.abs(arr_value), np.maximum(np.abs(arr_y0), np.abs(arr_y1)))
    _require_representable(
        np.where(arr_outside & ~(arr_bound <= _LOST_ACCURACY * arr_scale), np.inf, 0.0),
        str_message="too far from the knots: the value overflows or loses its accuracy",
    )
    arr_clipped = np.clip(arr_value, np.minimum(arr_y0, arr_y1), np.maximum(arr_y0, arr_y1))
    return np.asarray(np.where(arr_outside, arr_value, arr_clipped))


@type_checker
def _cubic_on_scaled(
    arr_x: NDArray[np.float64], *, arr_y: NDArray[np.float64], arr_q: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Evaluate PCHIP with the ordinates scaled to a moderate size."""
    int_x, int_y = _extreme_exponent(arr_x), _extreme_exponent(arr_y)
    arr_scaled = _scale_down(arr_y, int_exponent=int_y)
    arr_h, arr_d = _secants(_scale_down(arr_x, int_exponent=int_x), arr_y=arr_scaled)
    arr_m = _knot_slopes(arr_h, arr_d=arr_d)
    _require_representable(arr_m, str_message="a knot slope overflows binary64")
    arr_i, arr_width, arr_right, arr_offset = _locate(arr_x, arr_q=arr_q)
    arr_value = _hermite_value(
        arr_offset,
        arr_right=arr_right,
        arr_y0=np.asarray(arr_scaled[arr_i]),
        arr_y1=np.asarray(arr_scaled[arr_i + 1]),
        arr_tangent0=np.asarray(arr_m[arr_i] * arr_width),
        arr_tangent1=np.asarray(arr_m[arr_i + 1] * arr_width),
    )
    arr_result = np.asarray(np.ldexp(arr_value, int_y))
    arr_lost = (np.abs(arr_result) < _TINY) & (np.ldexp(arr_result, -int_y) != arr_value)
    _require_representable(
        np.where(arr_lost, np.inf, arr_result),
        str_message="the value overflows or underflows binary64",
    )
    return arr_result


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
        If a secant slope or value is beyond binary64, the data cannot be scaled without
        loss, or an extrapolated value would lose its accuracy to cancellation.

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
    with np.errstate(all="ignore"):
        return _cubic_on_scaled(arr_x, arr_y=arr_y, arr_q=arr_q)
