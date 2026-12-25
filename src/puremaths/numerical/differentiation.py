r"""Finite differences: first and second derivatives, and Richardson extrapolation.

Replaces ``numdifftools`` and ``numpy.gradient`` for scalar functions. Every routine takes
the function and a point. A step left as ``None`` comes from :func:`optimal_step`; any step
is rounded so that ``x`` plus and minus it are (up to rounding) equally spaced.
"""

from collections.abc import Callable
import math
import sys

import numpy as np

from puremaths._internal.utils.typing import type_checker


INT_MAX_LEVELS = 16


@type_checker
def optimal_step(x: float, *, derivative: int = 1, error_order: int = 2) -> float:
    r"""Return the heuristic step :math:`\varepsilon^{1/(d+p)} \max(1, |x|)`.

    ``d`` is the order of the derivative, ``p`` the order of the truncation error and
    :math:`\varepsilon` the double-precision machine epsilon. A large step grows the
    truncation error (:math:`h^p`), a small one the rounding error
    (:math:`\varepsilon / h^d`); this exponent balances the two [1]_. The defaults give the
    cube-root step of the central difference.

    Parameters
    ----------
    x : float
        Point where the derivative is wanted.
    derivative : int
        Order of the derivative, at least 1.
    error_order : int
        Order of the truncation error of the formula, at least 1.

    Returns
    -------
    float
        The suggested step.

    Raises
    ------
    ValueError
        If ``x`` is not finite or an order is below 1.

    Notes
    -----
    The constant of the optimum depends on higher derivatives of the function, which are
    unknown here, so it is taken as 1 and ``max(1, |x|)`` stands for the scale of ``x``.
    Pass ``h`` yourself when the function varies on a much shorter scale.

    References
    ----------
    .. [1] MØRKEN, K. *Numerical Algorithms and Digital Representation*. Lecture notes.
       Oslo: University of Oslo, 2017. Sec. 11.2.4 and 11.4, eq. (11.25) and (11.30).
       Available at:
       https://www.uio.no/studier/emner/matnat/math/MAT-INF1100/h21/kompendiet/matinf1100.pdf
    """
    if not math.isfinite(x) or derivative < 1 or error_order < 1:
        raise ValueError(
            f"x must be finite and both orders at least 1, got {x}, {derivative}, {error_order}"
        )
    return sys.float_info.epsilon ** (1 / (derivative + error_order)) * max(1.0, abs(x))


@type_checker
def _require(bool_ok: bool, *, message: str) -> None:
    """Raise ``ValueError`` with ``message`` unless ``bool_ok``."""
    if not bool_ok:
        raise ValueError(message)


@type_checker
def _representable_step(x: float, *, h: float) -> float:
    """Return ``h`` rounded to the spacing of the floats around ``x``, rejecting a lost step."""
    _require(
        math.isfinite(x) and math.isfinite(h) and h > 0,
        message=f"x must be finite and h positive and finite, got x={x}, h={h}",
    )
    float_step = (abs(x) + h) - abs(x)
    _require(float_step != 0, message=f"h={h} is too small to change x={x} in floating point")
    return float_step


@type_checker
def _evaluate(func: Callable[[float], float], *, x: float) -> float:
    """Return ``func(x)``, raising when the value is complex or either number is not finite."""
    _require(math.isfinite(x), message=f"the step leaves the finite floating-point range: x={x}")
    value = func(x)
    if np.iscomplexobj(value):
        raise TypeError(f"func({x}) returned a complex value: {value}")
    float_value = float(value)
    _require(math.isfinite(float_value), message=f"func({x}) = {float_value} is not finite")
    return float_value


@type_checker
def _quotient(rise: float, *, run: float) -> float:
    """Return ``rise / run``, raising instead of returning an overflowed or underflowed value."""
    float_result = rise / run
    float_min = sys.float_info.min
    bool_underflow = rise != 0 and (abs(rise) < float_min or abs(float_result) < float_min)
    if bool_underflow or not math.isfinite(float_result):
        raise ArithmeticError(f"difference quotient {rise} / {run} overflows or underflows")
    return float_result


@type_checker
def _central(func: Callable[[float], float], *, x: float, step: float) -> float:
    """Return the central difference of ``func`` at ``x`` for an already rounded step."""
    float_rise = _evaluate(func, x=x + step) - _evaluate(func, x=x - step)
    return _quotient(_quotient(float_rise, run=step), run=2.0)


@type_checker
def _require_no_overflow(float_value: float) -> float:
    """Return ``float_value``, raising when the extrapolation overflowed."""
    if not math.isfinite(float_value):
        raise ArithmeticError("the extrapolation overflows")
    return float_value


@type_checker
def forward_difference(
    func: Callable[[float], float], *, x: float, h: float | None = None
) -> float:
    r"""Return :math:`f'(x) \approx (f(x+h) - f(x)) / h`, with error :math:`O(h)` [1]_.

    Parameters
    ----------
    func : Callable[[float], float]
        Function to differentiate.
    x : float
        Point of evaluation.
    h : float | None
        Positive step; ``optimal_step(x, error_order=1)`` when ``None``.

    Returns
    -------
    float
        The derivative estimate.

    Raises
    ------
    TypeError
        If ``func`` returns a complex value, even with a zero imaginary part.
    ValueError
        If ``x`` or ``h`` is invalid, ``h`` does not change ``x``, or ``func`` is not finite.
    ArithmeticError
        If the difference quotient overflows or underflows.

    References
    ----------
    .. [1] MØRKEN, K. *Numerical Algorithms and Digital Representation*. Lecture notes.
       Oslo: University of Oslo, 2017. Sec. 11.1.
    """
    float_h = optimal_step(x, error_order=1) if h is None else h
    float_step = _representable_step(x, h=float_h)
    float_rise = _evaluate(func, x=x + float_step) - _evaluate(func, x=x)
    return _quotient(float_rise, run=float_step)


@type_checker
def backward_difference(
    func: Callable[[float], float], *, x: float, h: float | None = None
) -> float:
    r"""Return :math:`f'(x) \approx (f(x) - f(x-h)) / h`, with error :math:`O(h)` [1]_.

    Use it when ``func`` is not defined to the right of ``x``.

    Parameters
    ----------
    func : Callable[[float], float]
        Function to differentiate.
    x : float
        Point of evaluation.
    h : float | None
        Positive step; ``optimal_step(x, error_order=1)`` when ``None``.

    Returns
    -------
    float
        The derivative estimate.

    Raises
    ------
    TypeError
        If ``func`` returns a complex value, even with a zero imaginary part.
    ValueError
        If ``x`` or ``h`` is invalid, ``h`` does not change ``x``, or ``func`` is not finite.
    ArithmeticError
        If the difference quotient overflows or underflows.

    References
    ----------
    .. [1] MØRKEN, K. *Numerical Algorithms and Digital Representation*. Lecture notes.
       Oslo: University of Oslo, 2017. Sec. 11.4.
    """
    float_h = optimal_step(x, error_order=1) if h is None else h
    float_step = _representable_step(x, h=float_h)
    float_rise = _evaluate(func, x=x) - _evaluate(func, x=x - float_step)
    return _quotient(float_rise, run=float_step)


@type_checker
def central_difference(
    func: Callable[[float], float], *, x: float, h: float | None = None
) -> float:
    r"""Return :math:`f'(x) \approx (f(x+h) - f(x-h)) / 2h`, with error :math:`O(h^2)` [1]_.

    Parameters
    ----------
    func : Callable[[float], float]
        Function to differentiate.
    x : float
        Point of evaluation.
    h : float | None
        Positive step; ``optimal_step(x)``, the cube-root scale, when ``None``.

    Returns
    -------
    float
        The derivative estimate.

    Raises
    ------
    TypeError
        If ``func`` returns a complex value, even with a zero imaginary part.
    ValueError
        If ``x`` or ``h`` is invalid, ``h`` does not change ``x``, or ``func`` is not finite.
    ArithmeticError
        If the difference quotient overflows or underflows.

    References
    ----------
    .. [1] MØRKEN, K. *Numerical Algorithms and Digital Representation*. Lecture notes.
       Oslo: University of Oslo, 2017. Sec. 11.4.1, eq. (11.22).
    """
    float_h = optimal_step(x) if h is None else h
    return _central(func, x=x, step=_representable_step(x, h=float_h))


@type_checker
def second_derivative(
    func: Callable[[float], float], *, x: float, h: float | None = None
) -> float:
    r"""Return :math:`f''(x) \approx (f(x+h) - 2f(x) + f(x-h)) / h^2` [1]_.

    The error is :math:`O(h^2)`. It is computed as a difference of two one-sided slopes,
    so :math:`h^2` is never formed and cannot underflow.

    Parameters
    ----------
    func : Callable[[float], float]
        Function to differentiate.
    x : float
        Point of evaluation.
    h : float | None
        Positive step; ``optimal_step(x, derivative=2)``, the fourth-root scale, when
        ``None``.

    Returns
    -------
    float
        The second derivative estimate.

    Raises
    ------
    TypeError
        If ``func`` returns a complex value, even with a zero imaginary part.
    ValueError
        If ``x`` or ``h`` is invalid, ``h`` does not change ``x``, or ``func`` is not finite.
    ArithmeticError
        If a difference quotient overflows or underflows.

    References
    ----------
    .. [1] MØRKEN, K. *Numerical Algorithms and Digital Representation*. Lecture notes.
       Oslo: University of Oslo, 2017. Sec. 11.4.3 and 11.4.4.
    """
    float_h = optimal_step(x, derivative=2) if h is None else h
    float_step = _representable_step(x, h=float_h)
    float_mid = _evaluate(func, x=x)
    float_right = _quotient(_evaluate(func, x=x + float_step) - float_mid, run=float_step)
    float_left = _quotient(float_mid - _evaluate(func, x=x - float_step), run=float_step)
    return _quotient(float_right - float_left, run=float_step)


@type_checker
def richardson_extrapolation(
    func: Callable[[float], float], *, x: float, h: float | None = None, levels: int = 3
) -> float:
    r"""Return :math:`f'(x)` by Richardson extrapolation of central differences.

    The central difference is taken at the steps :math:`h, h/2, \dots, h/2^{n-1}`. Its
    error holds only even powers of the step, so each column of the table removes one of
    them [1]_:

    .. math::

        D_{j}(h) = D_{j-1}(h/2) + \frac{D_{j-1}(h/2) - D_{j-1}(h)}{4^j - 1}

    With ``n`` levels the error is :math:`O(h^{2n})`, for ``2n`` evaluations of ``func``.

    Parameters
    ----------
    func : Callable[[float], float]
        Function to differentiate, smooth on ``[x - h, x + h]``.
    x : float
        Point of evaluation.
    h : float | None
        Largest step; ``optimal_step(x, error_order=2 * levels)`` when ``None``.
    levels : int
        Number of step sizes, from 1 (the plain central difference) to 16.

    Returns
    -------
    float
        The derivative estimate.

    Raises
    ------
    TypeError
        If ``func`` returns a complex value, even with a zero imaginary part.
    ValueError
        If ``levels``, ``x`` or ``h`` is invalid, the smallest step does not change ``x``,
        or ``func`` is not finite.
    ArithmeticError
        If a difference quotient or the extrapolation overflows or underflows.

    References
    ----------
    .. [1] RICHARDSON extrapolation. In: *Wikipedia*. Available at:
       https://en.wikipedia.org/wiki/Richardson_extrapolation. Accessed: 24 Dec. 2026.
    """
    _require(
        1 <= levels <= INT_MAX_LEVELS,
        message=f"levels must be between 1 and {INT_MAX_LEVELS}, got {levels}",
    )
    float_h = optimal_step(x, error_order=2 * levels) if h is None else h
    float_small = _representable_step(x, h=math.ldexp(float_h, 1 - levels))
    list_table = [
        _central(func, x=x, step=math.ldexp(float_small, int_k))
        for int_k in reversed(range(levels))
    ]
    for int_j in range(1, levels):
        float_factor = 4.0**int_j - 1.0
        list_table = [
            float_fine + (float_fine - float_coarse) / float_factor
            for float_coarse, float_fine in zip(list_table, list_table[1:], strict=False)
        ]
    return _require_no_overflow(list_table[0])
