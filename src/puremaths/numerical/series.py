r"""Taylor polynomial coefficients of a function, by finite differences.

The derivatives come from :mod:`puremaths.numerical.differentiation`. Rounding noise grows
with the order, so orders above ``INT_MAX_ORDER`` are refused.
"""

from collections.abc import Callable
import math

import numpy as np
from numpy.typing import NDArray

from puremaths._internal.utils.typing import type_checker
from puremaths.numerical.differentiation import (
    central_difference,
    optimal_step,
    second_derivative,
)


_DERIVATIVES: tuple[Callable[[Callable[[float], float], float, float], float], ...] = (
    lambda func, x, h: central_difference(func, x=x, h=h),
    lambda func, x, h: second_derivative(func, x=x, h=h),
    lambda func, x, h: central_difference(lambda t: second_derivative(func, x=t, h=h), x=x, h=h),
    lambda func, x, h: second_derivative(lambda t: second_derivative(func, x=t, h=h), x=x, h=h),
)
INT_MAX_ORDER = len(_DERIVATIVES)


@type_checker
def _value(func: Callable[[float], float], *, x: float) -> float:
    """Return ``func(x)``, raising when the point or the value is NaN or infinite."""
    float_value = float(func(x))
    if not (math.isfinite(x) and math.isfinite(float_value)):
        raise ValueError(f"x and func(x) must be finite, got x={x}, func(x)={float_value}")
    return float_value


@type_checker
def _coefficient(
    func: Callable[[float], float], *, x: float, order: int, h: float | None
) -> float:
    """Return the Taylor coefficient of one ``order`` from 1 to ``INT_MAX_ORDER``."""
    float_h = optimal_step(x, derivative=order) if h is None else h
    return _DERIVATIVES[order - 1](func, x, float_h) / math.factorial(order)


@type_checker
def taylor_coefficients(
    func: Callable[[float], float], *, x: float, order: int, h: float | None = None
) -> NDArray[np.float64]:
    r"""Return :math:`c_k = f^{(k)}(x) / k!` for :math:`k = 0, \dots, n` [1]_.

    The Taylor polynomial around ``x`` is :math:`\sum_k c_k (t - x)^k`. The first derivative
    is a central difference, the second a second difference, and the third and fourth nest
    those two [2]_, all with error :math:`O(h^2)`.

    Parameters
    ----------
    func : Callable[[float], float]
        Function, smooth around ``x``. It is evaluated up to ``2 h`` away from ``x``.
    x : float
        Centre of the expansion.
    order : int
        Degree of the polynomial, from 0 to 4.
    h : float | None
        Positive step for every order; ``optimal_step(x, derivative=k)`` for order ``k`` when
        ``None``.

    Returns
    -------
    NDArray[np.float64]
        The ``order + 1`` coefficients, constant term first.

    Raises
    ------
    ValueError
        If ``order`` is outside 0 to 4, ``x`` or ``h`` is invalid, or ``func`` is not finite.
    ArithmeticError
        If a difference quotient overflows or underflows.

    Notes
    -----
    Accuracy falls with the order: with the default step, on ``exp``, ``sin`` and
    ``1/(1-x)`` at points up to 5 and at least 0.5 from the pole, the relative error of
    :math:`c_4` stays below ``2e-4``. It is much worse for large ``|x|``, because the step
    grows with ``|x|``, and near a singularity; pass ``h`` there. A too small ``h`` returns
    noise that cannot be detected. At most 21 evaluations of ``func``.

    References
    ----------
    .. [1] TAYLOR series. In: *Wikipedia*. Sec. "Definition". Available at:
       https://en.wikipedia.org/wiki/Taylor_series. Accessed: 24 Dec. 2026.
    .. [2] FINITE difference. In: *Wikipedia*. Sec. "Higher-order differences". Available
       at: https://en.wikipedia.org/wiki/Finite_difference. Accessed: 24 Dec. 2026.
    """
    if not 0 <= order <= INT_MAX_ORDER:
        raise ValueError(f"order must be between 0 and {INT_MAX_ORDER}, got {order}")
    list_higher = [_coefficient(func, x=x, order=k, h=h) for k in range(1, order + 1)]
    return np.asarray([_value(func, x=x), *list_higher])
