r"""Quadrature: trapezoid, Simpson, Gauss-Legendre and adaptive Simpson rules.

Replaces ``scipy.integrate.trapezoid``, ``cumulative_trapezoid`` and ``simpson`` for sampled
data, and ``fixed_quad`` / ``quad`` for a scalar function on a finite interval.

Sampled-data rules take the values ``y`` and either the points ``x`` (strictly increasing or
strictly decreasing, evenly spaced or not) or a constant spacing ``dx``. Function rules take
finite limits; reversed limits change the sign and equal limits give 0.0. A NaN or infinite
input or function value raises ``ValueError``; an overflow raises ``ArithmeticError``; a
complex sample or function value raises ``TypeError``.
"""

from collections.abc import Callable
from itertools import accumulate
import math
import sys
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import type_checker


INT_DEFAULT_POINTS = 20
INT_MAX_POINTS = 1000
INT_NEWTON_STEPS = 10
FLOAT_DEFAULT_TOL = 1e-10
INT_DEFAULT_MAX_EVALUATIONS = 100_000
INT_MIN_DEPTH = 4
INT_MIN_EVALUATIONS = 2 ** (INT_MIN_DEPTH + 2) + 1


@type_checker
def _require(bool_ok: bool, *, message: str) -> None:
    """Raise ``ValueError`` with ``message`` unless ``bool_ok``."""
    if not bool_ok:
        raise ValueError(message)


@type_checker
def _require_finite(array_values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``array_values``, raising when an operation on finite inputs overflowed."""
    if not np.isfinite(array_values).all():
        raise ArithmeticError("the quadrature overflows")
    return array_values


@type_checker
def _total(array_terms: NDArray[np.float64]) -> float:
    """Return the exactly rounded sum of the terms; ``fsum`` raises on overflow."""
    return math.fsum(_require_finite(array_terms).tolist())


@type_checker
def _sampled(
    y: ArrayLike, *, x: ArrayLike | None, dx: float | None, min_points: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the validated samples and the signed width of each interval."""
    array_y = as_float_array(y)
    _require(
        array_y.ndim == 1 and array_y.size >= min_points,
        message=f"y must be one-dimensional with at least {min_points} points",
    )
    _require(bool(np.isfinite(array_y).all()), message="y must be finite")
    _require(x is None or dx is None, message="pass x or dx, not both")
    with np.errstate(over="ignore", invalid="ignore"):
        if x is None:
            array_h = np.full(array_y.size - 1, 1.0 if dx is None else dx, dtype=np.float64)
        else:
            array_x = as_float_array(x)
            _require(array_x.shape == array_y.shape, message="x must have the shape of y")
            array_h = array_x[1:] - array_x[:-1]
        bool_monotonic = (array_h > 0).all() or (array_h < 0).all()
        bool_ok = bool(bool_monotonic and np.isfinite(array_h.sum()))
    _require(
        bool_ok,
        message="x must be strictly monotonic (dx non-zero), with a finite span",
    )
    return array_y, array_h


@type_checker
def _trapezoids(
    array_y: NDArray[np.float64], *, array_h: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the area of the trapezoid on each interval."""
    with np.errstate(over="ignore"):
        return array_h * (0.5 * array_y[:-1] + 0.5 * array_y[1:])


@type_checker
def trapezoid(y: ArrayLike, *, x: ArrayLike | None = None, dx: float | None = None) -> float:
    r"""Integrate samples by the composite trapezoidal rule [1]_ [2]_.

    .. math::

        \int y \approx \sum_i h_i \frac{y_i + y_{i+1}}{2}, \qquad h_i = x_{i+1} - x_i

    Exact for straight lines; the error is :math:`O(h^2)`.

    Parameters
    ----------
    y : ArrayLike
        At least 2 finite sample values, one-dimensional.
    x : ArrayLike | None
        Sample points, strictly increasing or decreasing, same length as ``y``.
    dx : float | None
        Constant non-zero spacing, used when ``x`` is ``None``; 1.0 when both are ``None``.

    Returns
    -------
    float
        The integral from the first sample to the last, negated for decreasing ``x``.

    Raises
    ------
    TypeError
        If ``y`` or ``x`` holds complex values, or is a ``dict`` or a ``set``.
    ValueError
        If the samples or the spacing are outside the domain above, or both ``x`` and ``dx``
        are given.
    ArithmeticError
        If the computation overflows.

    References
    ----------
    .. [1] NIST. *Digital Library of Mathematical Functions*. Sec. 3.5(i), eq. 3.5.2.
       Available at: https://dlmf.nist.gov/3.5.i. Accessed: 24 Dec. 2026.
    .. [2] MØRKEN, K. *Numerical Algorithms and Digital Representation*. Lecture notes.
       Oslo: University of Oslo, 2017. Sec. 12.3.2. Available at:
       https://www.uio.no/studier/emner/matnat/math/MAT-INF1100/h21/kompendiet/matinf1100.pdf
    """
    array_y, array_h = _sampled(y, x=x, dx=dx, min_points=2)
    return _total(_trapezoids(array_y, array_h=array_h))


@type_checker
def cumulative_trapezoid(
    y: ArrayLike, *, x: ArrayLike | None = None, dx: float | None = None
) -> NDArray[np.float64]:
    r"""Return the running trapezoidal integral of samples [1]_ [2]_.

    Entry ``k`` is the integral from the first sample to sample ``k + 1``, so the result has
    one element fewer than ``y``. Running sums are not compensated: the last entry can differ
    from :func:`trapezoid` by rounding.

    Parameters
    ----------
    y : ArrayLike
        At least 2 finite sample values, one-dimensional.
    x : ArrayLike | None
        Sample points, strictly increasing or decreasing, same length as ``y``.
    dx : float | None
        Constant non-zero spacing, used when ``x`` is ``None``; 1.0 when both are ``None``.

    Returns
    -------
    NDArray[np.float64]
        ``float64`` array of length ``len(y) - 1``.

    Raises
    ------
    TypeError
        If ``y`` or ``x`` holds complex values, or is a ``dict`` or a ``set``.
    ValueError
        If the samples or the spacing are outside the domain above, or both ``x`` and ``dx``
        are given.
    ArithmeticError
        If the computation overflows.

    References
    ----------
    .. [1] NIST. *Digital Library of Mathematical Functions*. Sec. 3.5(i), eq. 3.5.2.
       Available at: https://dlmf.nist.gov/3.5.i. Accessed: 24 Dec. 2026.
    .. [2] MØRKEN, K. *Numerical Algorithms and Digital Representation*. Lecture notes.
       Oslo: University of Oslo, 2017. Sec. 12.3.2. Available at:
       https://www.uio.no/studier/emner/matnat/math/MAT-INF1100/h21/kompendiet/matinf1100.pdf
    """
    array_y, array_h = _sampled(y, x=x, dx=dx, min_points=2)
    list_terms = _trapezoids(array_y, array_h=array_h).tolist()
    return _require_finite(np.array(list(accumulate(list_terms))))


@type_checker
def _parabolas(
    array_y: NDArray[np.float64], *, array_h: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the integral of the parabola through each consecutive pair of intervals.

    It is the chord's trapezoid minus the bend, written with width ratios only, so constant
    data integrates exactly however uneven the spacing is.
    """
    int_end = array_h.size - array_h.size % 2
    array_left, array_right = array_h[0:int_end:2], array_h[1:int_end:2]
    array_first, array_mid = array_y[0:int_end:2], array_y[1:int_end:2]
    array_last = array_y[2 : int_end + 1 : 2]
    array_bend = (array_last - array_mid) * (1 + array_left / array_right) - (
        array_mid - array_first
    ) * (1 + array_right / array_left)
    return (array_left + array_right) * (0.5 * array_first + 0.5 * array_last - array_bend / 6)


@type_checker
def _last_interval(
    array_y: NDArray[np.float64], *, array_h: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the last interval's area under the parabola through the last three samples."""
    array_left, array_right = array_h[-2:-1], array_h[-1:]
    array_bend = (array_y[-1:] - array_y[-2:-1]) - (array_y[-2:-1] - array_y[-3:-2]) * (
        array_right / array_left
    )
    array_share = array_right / (array_left + array_right)
    return array_right * (0.5 * array_y[-2:-1] + 0.5 * array_y[-1:] - array_bend * array_share / 6)


@type_checker
def simpson(y: ArrayLike, *, x: ArrayLike | None = None, dx: float | None = None) -> float:
    r"""Integrate samples by the composite Simpson rule [1]_ [2]_.

    A parabola is fitted to each consecutive pair of intervals [2]_; for uneven spacing it
    is the parabola through the same three samples. With an **odd** number of
    points the pairs cover the data: the result is exact for quadratics, and for cubics when
    the spacing is even. With an **even** number of points one interval is left over; it is
    integrated under the parabola through the last three samples, which keeps exactness
    for quadratics but not for cubics.

    ``scipy.integrate.simpson`` 1.16 applies the same correction. This function differs by
    design: it raises for 2 points (SciPy uses the trapezoid), for repeated or unordered
    ``x`` and for NaN or infinity (SciPy accepts them), and it keeps constant data exact
    on very uneven spacing.

    Very uneven neighbouring intervals amplify noise in ``y`` (and rounding) by about the
    ratio of their widths.

    Parameters
    ----------
    y : ArrayLike
        At least 3 finite sample values, one-dimensional.
    x : ArrayLike | None
        Sample points, strictly increasing or decreasing, same length as ``y``.
    dx : float | None
        Constant non-zero spacing, used when ``x`` is ``None``; 1.0 when both are ``None``.

    Returns
    -------
    float
        The integral from the first sample to the last, negated for decreasing ``x``.

    Raises
    ------
    TypeError
        If ``y`` or ``x`` holds complex values, or is a ``dict`` or a ``set``.
    ValueError
        If the samples or the spacing are outside the domain above, or both ``x`` and ``dx``
        are given.
    ArithmeticError
        If the computation overflows.

    References
    ----------
    .. [1] NIST. *Digital Library of Mathematical Functions*. Sec. 3.5(ii), eq. 3.5.7.
       Available at: https://dlmf.nist.gov/3.5.ii. Accessed: 24 Dec. 2026.
    .. [2] MØRKEN, K. *Numerical Algorithms and Digital Representation*. Lecture notes.
       Oslo: University of Oslo, 2017. Sec. 12.3.3. Available at:
       https://www.uio.no/studier/emner/matnat/math/MAT-INF1100/h21/kompendiet/matinf1100.pdf
    """
    array_y, array_h = _sampled(y, x=x, dx=dx, min_points=3)
    with np.errstate(over="ignore", invalid="ignore"):
        array_terms = _parabolas(array_y, array_h=array_h)
        if array_h.size % 2:
            array_terms = np.append(array_terms, _last_interval(array_y, array_h=array_h))
    return _total(array_terms)


@type_checker
def _check_limits(*, low: float, high: float) -> None:
    """Reject a NaN or infinite integration limit."""
    _require(
        math.isfinite(low) and math.isfinite(high),
        message=f"the limits must be finite, got low={low}, high={high}",
    )


@type_checker
def _evaluate(func: Callable[[float], float], *, x: float) -> float:
    """Return ``func(x)``, raising when the value is complex, NaN or infinite."""
    value = func(x)
    if np.iscomplexobj(value):
        raise TypeError(f"func({x}) returned a complex value: {value}")
    float_value = float(value)
    _require(math.isfinite(float_value), message=f"func({x}) = {float_value} is not finite")
    return float_value


@type_checker
def _legendre(
    array_x: NDArray[np.float64], *, degree: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the Legendre polynomial of ``degree`` and its derivative at interior points."""
    array_before, array_value = np.ones_like(array_x), array_x
    for int_k in range(1, degree):
        array_before, array_value = (
            array_value,
            ((2 * int_k + 1) * array_x * array_value - int_k * array_before) / (int_k + 1),
        )
    array_slope = degree * (array_before - array_x * array_value) / ((1 - array_x) * (1 + array_x))
    return array_value, array_slope


@type_checker
def _nodes_and_weights(points: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the Gauss-Legendre rule on [-1, 1], by Newton's method on all roots at once."""
    array_x = np.cos(np.pi * (np.arange(1, points + 1) - 0.25) / (points + 0.5))
    for _ in range(INT_NEWTON_STEPS):
        array_value, array_slope = _legendre(array_x, degree=points)
        array_x -= array_value / array_slope
    array_slope = _legendre(array_x, degree=points)[1]
    return array_x, 2 / ((1 - array_x) * (1 + array_x) * array_slope**2)


@type_checker
def gauss_legendre(
    func: Callable[[float], float],
    *,
    low: float,
    high: float,
    points: int = INT_DEFAULT_POINTS,
) -> float:
    r"""Integrate ``func`` by the Gauss-Legendre rule with ``points`` nodes [1]_.

    .. math::

        \int_a^b f \approx \frac{b-a}{2} \sum_{i=1}^{n}
        w_i f\!\left(\frac{a+b}{2} + \frac{b-a}{2} t_i\right),
        \qquad w_i = \frac{2}{(1 - t_i^2)\,P_n'(t_i)^2}

    The nodes :math:`t_i` are the roots of the Legendre polynomial :math:`P_n`, found by
    Newton's method [2]_ on the recurrence [3]_ and derivative [4]_ of :math:`P_n`, starting
    between the known bounds of each root [5]_.

    The rule is exact for polynomials of degree up to ``2 * points - 1``. It gives **no error
    estimate**: for a kink, a jump, a singularity or a sharp peak the result can be far off.
    The ends are never evaluated.

    Parameters
    ----------
    func : Callable[[float], float]
        Function, smooth on the interval.
    low : float
        Lower limit, finite.
    high : float
        Upper limit, finite; below ``low`` the sign changes.
    points : int
        Number of nodes, from 1 to 1000. Cost is ``points`` evaluations of ``func`` and
        O(points^2) work for the nodes.

    Returns
    -------
    float
        The integral estimate; 0.0, without evaluating ``func``, when ``low == high``.

    Raises
    ------
    ValueError
        If a limit or a value of ``func`` is not finite, or ``points`` is out of range.
    TypeError
        If ``func`` returns a complex value, even with a zero imaginary part.
    ArithmeticError
        If the sum overflows.

    References
    ----------
    .. [1] NIST. *Digital Library of Mathematical Functions*. Sec. 3.5(v), eq. 3.5.21.
       Available at: https://dlmf.nist.gov/3.5.v. Accessed: 24 Dec. 2026.
    .. [2] JOHANSSON, F.; MEZZAROBBA, M. Fast and rigorous arbitrary-precision
       computation of Gauss-Legendre quadrature nodes and weights. *arXiv:1802.03948*.
       Sec. 1, eq. (3) and (4). Available at: https://arxiv.org/abs/1802.03948.
    .. [3] NIST. *Digital Library of Mathematical Functions*. Sec. 18.9(i), eq. 18.9.1 and
       table 18.9.1. Available at: https://dlmf.nist.gov/18.9. Accessed: 24 Dec. 2026.
    .. [4] NIST. *Digital Library of Mathematical Functions*. Sec. 18.9(iii), eq. 18.9.17.
       Available at: https://dlmf.nist.gov/18.9. Accessed: 24 Dec. 2026.
    .. [5] NIST. *Digital Library of Mathematical Functions*. Sec. 18.16(ii), eq. 18.16.2.
       Available at: https://dlmf.nist.gov/18.16. Accessed: 24 Dec. 2026.
    """
    _check_limits(low=low, high=high)
    _require(
        1 <= points <= INT_MAX_POINTS,
        message=f"points must be between 1 and {INT_MAX_POINTS}, got {points}",
    )
    if low == high:
        return 0.0
    float_low, float_high = min(low, high), max(low, high)
    float_half = 0.5 * float_high - 0.5 * float_low
    float_mid = 0.5 * float_low + 0.5 * float_high
    float_outer = max(float_half, 1.0)
    array_nodes, array_weights = _nodes_and_weights(points)
    list_values = [_evaluate(func, x=float_mid + float_half * t) for t in array_nodes.tolist()]
    array_scaled = array_weights * (float_half / float_outer)
    with np.errstate(over="ignore"):
        float_result = float_outer * _total(array_scaled * np.array(list_values))
    float_area = float(_require_finite(np.array(float_result)))
    return float_area if low < high else -float_area


class _Panel(NamedTuple):
    low: float
    mid: float
    high: float
    f_low: float
    f_mid: float
    f_high: float
    area: float


@type_checker
def _panel(low: float, *, high: float, f_low: float, f_mid: float, f_high: float) -> _Panel:
    """Return the interval with its midpoint and its Simpson area."""
    float_sixth = (0.5 * high - 0.5 * low) / 3
    float_area = _total(
        np.array([float_sixth * f_low, float_sixth * f_mid * 4, float_sixth * f_high])
    )
    return _Panel(low, 0.5 * low + 0.5 * high, high, f_low, f_mid, f_high, float_area)


@type_checker
def _midpoints(panel: _Panel) -> tuple[float, float]:
    """Return the midpoints of the two halves of an interval."""
    return 0.5 * panel.low + 0.5 * panel.mid, 0.5 * panel.mid + 0.5 * panel.high


@type_checker
def _is_splittable(panel: _Panel) -> bool:
    """Whether there are floats for the midpoints of both halves."""
    float_left, float_right = _midpoints(panel)
    return panel.low < float_left < panel.mid < float_right < panel.high


@type_checker
def _sliver_area(panel: _Panel, *, tol: float) -> float:
    """Return the area of an interval too narrow to split, raising when it can miss ``tol``."""
    tuple_values = (panel.f_low, panel.f_mid, panel.f_high)
    if (panel.high - panel.low) * (max(tuple_values) - min(tuple_values)) > tol:
        raise ArithmeticError(
            f"tolerance not reached: [{panel.low}, {panel.high}] cannot be split further"
        )
    return panel.area


@type_checker
def _halves(func: Callable[[float], float], *, panel: _Panel) -> tuple[_Panel, _Panel]:
    """Split an interval in two, evaluating ``func`` at the two new midpoints."""
    float_left, float_right = _midpoints(panel)
    return (
        _panel(
            panel.low,
            high=panel.mid,
            f_low=panel.f_low,
            f_mid=_evaluate(func, x=float_left),
            f_high=panel.f_mid,
        ),
        _panel(
            panel.mid,
            high=panel.high,
            f_low=panel.f_mid,
            f_mid=_evaluate(func, x=float_right),
            f_high=panel.f_high,
        ),
    )


@type_checker
def _split(
    func: Callable[[float], float],
    *,
    item: tuple[_Panel, float, int],
    list_pending: list[tuple[_Panel, float, int]],
    list_areas: list[float],
) -> None:
    """Bisect an interval, then keep its areas or queue both halves."""
    cls_panel, float_tol, int_depth = item
    cls_left, cls_right = _halves(func, panel=cls_panel)
    float_change = cls_left.area + cls_right.area - cls_panel.area
    if int_depth >= INT_MIN_DEPTH and abs(float_change) <= 15 * float_tol:
        list_areas += [cls_left.area, cls_right.area, float_change / 15]
        return
    list_pending += [
        (cls_right, float_tol / 2, int_depth + 1),
        (cls_left, float_tol / 2, int_depth + 1),
    ]


@type_checker
def _bisect_next(
    func: Callable[[float], float],
    *,
    list_pending: list[tuple[_Panel, float, int]],
    list_areas: list[float],
) -> None:
    """Settle the last pending interval, by bisecting it when floats allow."""
    cls_panel, float_tol, int_depth = list_pending.pop()
    if not _is_splittable(cls_panel):
        list_areas.append(_sliver_area(cls_panel, tol=float_tol))
        return
    _split(
        func,
        item=(cls_panel, float_tol, int_depth),
        list_pending=list_pending,
        list_areas=list_areas,
    )


@type_checker
def _require_drained(int_pending: int, *, max_evaluations: int) -> None:
    """Raise when intervals are still pending, so the evaluation limit was hit."""
    if int_pending:
        raise ArithmeticError(f"tolerance not reached in {max_evaluations} evaluations")


@type_checker
def _refine(
    func: Callable[[float], float], *, root: _Panel, tol: float, max_evaluations: int
) -> float:
    """Bisect depth first until every interval meets its share of ``tol``."""
    list_pending = [(root, tol, 0)]
    list_areas: list[float] = []
    int_evaluations = 3
    while list_pending and int_evaluations + 2 <= max_evaluations:
        _bisect_next(func, list_pending=list_pending, list_areas=list_areas)
        int_evaluations += 2
    _require_drained(len(list_pending), max_evaluations=max_evaluations)
    return _checked_total(np.array(list_areas), tol=tol)


@type_checker
def _checked_total(array_areas: NDArray[np.float64], *, tol: float) -> float:
    """Return the sum of the areas, raising when ``tol`` is below its rounding error."""
    float_floor = sys.float_info.epsilon * _total(np.abs(array_areas))
    if tol < float_floor:
        raise ArithmeticError(
            f"tolerance not reached: tol={tol} is below the rounding error {float_floor}"
        )
    return _total(array_areas)


@type_checker
def adaptive_simpson(
    func: Callable[[float], float],
    *,
    low: float,
    high: float,
    tol: float = FLOAT_DEFAULT_TOL,
    max_evaluations: int = INT_DEFAULT_MAX_EVALUATIONS,
) -> float:
    r"""Integrate ``func`` by Simpson's rule, bisecting until ``tol`` is met [1]_.

    An interval is accepted when the areas of its halves, :math:`S_l + S_r`, differ from its
    own area :math:`S` by at most :math:`15\,\varepsilon`, and then contributes
    :math:`S_l + S_r + (S_l + S_r - S)/15`, one extrapolation step [1]_. The 15 comes from
    the error of Simpson's rule being of order :math:`h^4` [2]_: halving :math:`h` divides
    it by 16. Each bisection halves :math:`\varepsilon`, which starts at ``tol``.

    ``tol`` is an **absolute** target for an error *estimate*, not a bound. No adaptive rule
    is foolproof [1]_, and these results can be wrong **without an error**:

    - a peak narrower than about ``(high - low) / 32`` can miss ``tol``, and one much
      narrower than the sample spacing ``(high - low) / 64`` can be missed entirely;
    - an oscillation in step with the samples is not seen: ``sin(64 pi x)**2`` on
      ``[0, 1]`` gives 0 instead of 0.5;
    - with a cusp, kink or jump inside the interval the error can exceed ``tol`` by more
      than 10 times. Split the interval there.

    A singularity at an end needs ``func`` to return a finite value there; the call then
    often raises. When ``tol`` cannot be reached the function raises instead of returning.
    An interval too narrow to bisect is accepted when its width times the spread of its three
    values is within its share of ``tol``.
    Rounding sets a floor: ``tol`` below about :math:`2.2 \times 10^{-16} \int |f|` raises,
    so scale ``tol`` with the size of the integral.

    Parameters
    ----------
    func : Callable[[float], float]
        Function, finite on the closed interval; its ends are evaluated.
    low : float
        Lower limit, finite.
    high : float
        Upper limit, finite; below ``low`` the sign changes.
    tol : float
        Absolute tolerance, positive and finite.
    max_evaluations : int
        Limit on the evaluations of ``func``, at least 65: that is what the forced bisections
        of a normal interval take.

    Returns
    -------
    float
        The integral estimate; 0.0, without evaluating ``func``, when ``low == high``.

    Raises
    ------
    ValueError
        If a limit or a value of ``func`` is not finite, ``tol`` is invalid, or
        ``max_evaluations`` is below 65.
    TypeError
        If ``func`` returns a complex value, even with a zero imaginary part.
    ArithmeticError
        If the tolerance is not reached within ``max_evaluations``, is below the rounding
        floor, an interval too narrow to bisect can miss it, or a sum overflows.

    References
    ----------
    .. [1] GANDER, W.; GAUTSCHI, W. Adaptive quadrature: revisited. *BIT Numerical
       Mathematics*, v. 40, n. 1, p. 84-101, 2000. Sec. 1 and 3.
       https://doi.org/10.1023/A:1022318402393
    .. [2] NIST. *Digital Library of Mathematical Functions*. Sec. 3.5(ii), eq. 3.5.8.
       Available at: https://dlmf.nist.gov/3.5.ii. Accessed: 24 Dec. 2026.
    """
    _check_limits(low=low, high=high)
    _require(math.isfinite(tol) and tol > 0, message=f"tol must be positive and finite: {tol}")
    _require(
        max_evaluations >= INT_MIN_EVALUATIONS,
        message=f"max_evaluations must be at least {INT_MIN_EVALUATIONS}, got {max_evaluations}",
    )
    if low == high:
        return 0.0
    float_low, float_high = min(low, high), max(low, high)
    cls_root = _panel(
        float_low,
        high=float_high,
        f_low=_evaluate(func, x=float_low),
        f_mid=_evaluate(func, x=0.5 * float_low + 0.5 * float_high),
        f_high=_evaluate(func, x=float_high),
    )
    float_area = _refine(func, root=cls_root, tol=tol, max_evaluations=max_evaluations)
    return float_area if low < high else -float_area
