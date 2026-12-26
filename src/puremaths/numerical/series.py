r"""Taylor polynomial coefficients of a function, by finite differences.

The derivatives come from :mod:`puremaths.numerical.differentiation`. Rounding noise grows
with the order, so orders above ``INT_MAX_ORDER`` are refused. With the default step every
coefficient is computed again at half the step, and a disagreement beyond tolerance
raises. That check is a heuristic: it can miss a wrong value and refuse a good one.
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
def _require_finite(float_value: float, *, str_name: str) -> float:
    """Return ``float_value``, raising when it is NaN or infinite."""
    if not math.isfinite(float_value):
        raise ValueError(f"{str_name} must be finite, got {float_value}")
    return float_value


@type_checker
def _value(func: Callable[[float], float], *, x: float) -> float:
    """Return ``func(x)``, raising when it is complex or either number is not finite."""
    _require_finite(x, str_name="x")
    obj_value = func(x)
    if np.iscomplexobj(obj_value):
        raise TypeError(f"func({x}) returned a complex value: {obj_value}")
    return _require_finite(float(obj_value), str_name=f"func({x})")


@type_checker
def _coefficients(
    func: Callable[[float], float], *, x: float, list_steps: list[float]
) -> NDArray[np.float64]:
    """Return the Taylor coefficients of orders ``1`` to ``len(list_steps)``."""
    return np.asarray(
        [
            _DERIVATIVES[k](func, x, float_h) / math.factorial(k + 1)
            for k, float_h in enumerate(list_steps)
        ]
    )


@type_checker
def _require_agreement(
    arr_full: NDArray[np.float64], *, arr_half: NDArray[np.float64], list_steps: list[float]
) -> None:
    """Raise when an estimate is not finite or differs from the one at half the step.

    The floor that lets true zeros through is the smaller of one taken from the largest
    coefficient and one taken from the largest term ``|c_k| h_k^k``, so that a large low
    order does not hide the error of a higher one.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        arr_powers = np.asarray(list_steps) ** np.arange(1, arr_full.size + 1)
        arr_magnitude = np.where(np.isfinite(arr_full), np.abs(arr_full), 0.0)
        float_largest = np.max(arr_magnitude, initial=0.0)
        float_term = np.max(arr_magnitude * arr_powers, initial=0.0)
        arr_floor = FLOAT_ABSOLUTE_TOLERANCE * np.fmin(float_largest, float_term / arr_powers)
        arr_allowed = np.maximum(
            FLOAT_RELATIVE_TOLERANCE * np.maximum(np.abs(arr_full), np.abs(arr_half)), arr_floor
        )
        arr_agree = np.isfinite(arr_full) & np.isfinite(arr_half)
        arr_agree &= np.abs(arr_full - arr_half) <= arr_allowed
    arr_bad = np.flatnonzero(~arr_agree)
    if arr_bad.size:
        int_k = int(arr_bad[0])
        raise ArithmeticError(
            f"coefficient {int_k + 1} is unreliable with the default step: {arr_full[int_k]} and "
            f"{arr_half[int_k]} at half the step; pass h"
        )


@type_checker
def _checked_coefficients(
    func: Callable[[float], float], *, x: float, order: int
) -> NDArray[np.float64]:
    """Return the coefficients at the default steps, verified against half of them."""
    list_steps = [optimal_step(x, derivative=k) for k in range(1, order + 1)]
    arr_full = _coefficients(func, x=x, list_steps=list_steps)
    arr_half = _coefficients(func, x=x, list_steps=[s / 2 for s in list_steps])
    _require_agreement(arr_full, arr_half=arr_half, list_steps=list_steps)
    return arr_full


@type_checker
def _require_step(h: float | None) -> None:
    """Raise ``ValueError`` for a step that is not positive and finite, at every order."""
    if h is not None and not (math.isfinite(h) and h > 0):
        raise ValueError(f"h must be positive and finite, got {h}")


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
        changes by more than 2% and by more than a floor when the step is halved. The floor
        is ``1e-4`` of the smaller of the largest coefficient past the constant and the
        largest term ``|c_j| h_j^j`` divided by ``h_k^k``. A large low order can still hide
        an error: ``1e4*t + sin(t)`` at 1000, order 3, returns a ``c_3`` that is 13% off.
        A true zero with no larger coefficient beside it is refused, so the outcome can
        depend on ``order``: ``t**3`` at 0 raises for orders 1 and 2 (``c_1`` estimates
        ``h**2`` and ``h**2 / 4``) and returns for orders 3 and 4.

    Notes
    -----
    Accuracy falls with the order: with the default step, on ``exp``, ``sin`` and
    ``1/(1-x)`` at points up to 5 and at least 0.5 from the pole, the relative error of
    :math:`c_4` stays below ``2e-4``. The default step grows with ``|x|`` and ignores
    singularities, so it can be far too long; the check then raises. It is a heuristic: two
    steps can agree and both be wrong, for instance on a periodic function sampled near a
    multiple of its period. At most 41 evaluations of ``func``, 21 when ``h`` is given.
    The default step never goes below the one for ``|x| = 1``, so near a domain boundary it
    can leave the domain: ``math.log`` at ``x = 0.001`` raises its own ``ValueError``, with
    no hint. Pass ``h`` there.

    References
    ----------
    .. [1] TAYLOR series. In: *Wikipedia*. Sec. "Definition". Available at:
       https://en.wikipedia.org/wiki/Taylor_series. Accessed: 24 Dec. 2026.
    .. [2] FINITE difference. In: *Wikipedia*. Sec. "Higher-order differences". Available
       at: https://en.wikipedia.org/wiki/Finite_difference. Accessed: 24 Dec. 2026.
    """
    if not 0 <= order <= INT_MAX_ORDER:
        raise ValueError(f"order must be between 0 and {INT_MAX_ORDER}, got {order}")
    _require_step(h)
    float_value = _value(func, x=x)
    arr_higher = (
        _checked_coefficients(func, x=x, order=order)
        if h is None
        else _coefficients(func, x=x, list_steps=[h] * order)
    )
    return np.asarray([float_value, *arr_higher])
