r"""Taylor polynomial coefficients of a function, by finite differences.

The derivatives come from :mod:`puremaths.numerical.differentiation`. Rounding noise grows
with the order, so orders above ``INT_MAX_ORDER`` are refused. With the default step every
coefficient is computed again at half the step, and a disagreement raises.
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
FLOAT_RELATIVE_TOLERANCE = 2e-2
FLOAT_ABSOLUTE_TOLERANCE = 1e-4


@type_checker
def _require_finite_pair(float_value: float, *, x: float) -> float:
    """Return ``float_value``, raising when it or the point ``x`` is NaN or infinite."""
    if not (math.isfinite(x) and math.isfinite(float_value)):
        raise ValueError(f"x and func(x) must be finite, got x={x}, func(x)={float_value}")
    return float_value


@type_checker
def _value(func: Callable[[float], float], *, x: float) -> float:
    """Return ``func(x)``, raising when it is complex or either number is not finite."""
    value = func(x)
    if np.iscomplexobj(value):
        raise TypeError(f"func({x}) returned a complex value: {value}")
    return _require_finite_pair(float(value), x=x)


@type_checker
def _coefficients(
    func: Callable[[float], float], *, x: float, steps: list[float]
) -> NDArray[np.float64]:
    """Return the Taylor coefficients of orders ``1`` to ``len(steps)``, one step per order."""
    return np.asarray(
        [
            _DERIVATIVES[k](func, x, float_h) / math.factorial(k + 1)
            for k, float_h in enumerate(steps)
        ]
    )


@type_checker
def _require_agreement(full: NDArray[np.float64], *, half: NDArray[np.float64]) -> None:
    """Raise when the estimates at the step and at half the step differ beyond tolerance."""
    float_floor = FLOAT_ABSOLUTE_TOLERANCE * np.max(np.abs(full), initial=0.0)
    arr_allowed = np.maximum(
        FLOAT_RELATIVE_TOLERANCE * np.maximum(np.abs(full), np.abs(half)), float_floor
    )
    arr_bad = np.flatnonzero(np.abs(full - half) > arr_allowed)
    if arr_bad.size:
        int_k = int(arr_bad[0])
        raise ArithmeticError(
            f"coefficient {int_k + 1} is unreliable with the default step: {full[int_k]} and "
            f"{half[int_k]} at half the step; pass h"
        )


@type_checker
def _checked_coefficients(
    func: Callable[[float], float], *, x: float, order: int
) -> NDArray[np.float64]:
    """Return the coefficients at the default steps, verified against half of them."""
    list_steps = [optimal_step(x, derivative=k) for k in range(1, order + 1)]
    arr_full = _coefficients(func, x=x, steps=list_steps)
    _require_agreement(arr_full, half=_coefficients(func, x=x, steps=[s / 2 for s in list_steps]))
    return arr_full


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
        Positive step for every order, used as given: **no error check is made**. When
        ``None``, order ``k`` takes ``optimal_step(x, derivative=k)`` and is checked against
        half that step.

    Returns
    -------
    NDArray[np.float64]
        The ``order + 1`` coefficients, constant term first.

    Raises
    ------
    TypeError
        If ``func`` returns a complex value, even with a zero imaginary part.
    ValueError
        If ``order`` is outside 0 to 4, ``x`` or ``h`` is invalid, or ``func`` is not finite.
    ArithmeticError
        If a difference quotient overflows or underflows, or, with ``h=None``, a coefficient
        changes by more than 2% (and by more than ``1e-4`` of the largest coefficient past
        the constant) when the step is halved.

    Notes
    -----
    Accuracy falls with the order: with the default step, on ``exp``, ``sin`` and
    ``1/(1-x)`` at points up to 5 and at least 0.5 from the pole, the relative error of
    :math:`c_4` stays below ``2e-4``. The default step grows with ``|x|`` and ignores
    singularities, so it can be far too long; the check then raises. It is a heuristic: two
    steps can agree and both be wrong, for instance on a periodic function sampled near a
    multiple of its period. At most 42 evaluations of ``func``, 21 when ``h`` is given.

    References
    ----------
    .. [1] TAYLOR series. In: *Wikipedia*. Sec. "Definition". Available at:
       https://en.wikipedia.org/wiki/Taylor_series. Accessed: 24 Dec. 2026.
    .. [2] FINITE difference. In: *Wikipedia*. Sec. "Higher-order differences". Available
       at: https://en.wikipedia.org/wiki/Finite_difference. Accessed: 24 Dec. 2026.
    """
    if not 0 <= order <= INT_MAX_ORDER:
        raise ValueError(f"order must be between 0 and {INT_MAX_ORDER}, got {order}")
    float_value = _value(func, x=x)
    arr_higher = (
        _checked_coefficients(func, x=x, order=order)
        if h is None
        else _coefficients(func, x=x, steps=[h] * order)
    )
    return np.asarray([float_value, *arr_higher])
