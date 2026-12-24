"""Quantiles of a law on the integers, found by searching its own ``cdf`` or ``sf``."""

from collections.abc import Callable
import math
import sys

from puremaths._internal.utils.probability_checks import check_probability
from puremaths._internal.utils.typing import type_checker


_INT_LARGEST = int(sys.float_info.max)


@type_checker
def _check_not_nan(float_x: float) -> None:
    """Raise ``ValueError`` when the point of evaluation is NaN.

    Parameters
    ----------
    float_x : float
        The point given to ``pmf``, ``cdf`` or ``sf``.

    Raises
    ------
    ValueError
        If ``float_x`` is NaN.
    """
    if math.isnan(float_x):
        raise ValueError("x must not be NaN")


@type_checker
def _rise_to_reached(
    fn_reached: Callable[[float], bool], *, int_low: int, int_high: int
) -> tuple[int, int]:
    """Double the step upwards until ``fn_reached(int_high)``, or ``float64`` ends."""
    int_step = 1
    while int_high < _INT_LARGEST and not fn_reached(float(int_high)):
        int_low = int_high + 1
        int_high = min(int_high + int_step, _INT_LARGEST)
        int_step *= 2
    return int_low, int_high


@type_checker
def _fall_to_missed(
    fn_reached: Callable[[float], bool], *, int_low: int, int_high: int
) -> tuple[int, int]:
    """Double the step downwards while the point there is still reached."""
    int_step = 1
    while int_high - int_step >= int_low and fn_reached(float(int_high - int_step)):
        int_high -= int_step
        int_step *= 2
    return max(int_low, int_high - int_step + 1), int_high


@type_checker
def _bracket(
    fn_reached: Callable[[float], bool], *, int_low: int, int_guess: int
) -> tuple[int, int]:
    """Return ``(low, high)`` around the first reached integer, searching out from the guess."""
    int_above, int_high = _rise_to_reached(fn_reached, int_low=int_low, int_high=int_guess)
    if int_high != int_guess:
        return int_above, int_high
    return _fall_to_missed(fn_reached, int_low=int_low, int_high=int_high)


@type_checker
def _first_integer(
    fn_reached: Callable[[float], bool], *, int_low: int, float_guess: float
) -> float:
    """Return the smallest integer ``k >= int_low`` with ``fn_reached(k)``, else ``inf``.

    ``fn_reached`` is false and then true. The search doubles its step away from the guess
    until it brackets the change, then bisects, on exact integers.
    """
    int_guess = max(int(min(float_guess, sys.float_info.max)), int_low)
    int_low, int_high = _bracket(fn_reached, int_low=int_low, int_guess=int_guess)
    while int_low < int_high:
        int_middle = (int_low + int_high) // 2
        int_low, int_high = (
            (int_low, int_middle) if fn_reached(float(int_middle)) else (int_middle + 1, int_high)
        )
    bool_exhausted = int_high == _INT_LARGEST and not fn_reached(float(int_high))
    return math.inf if bool_exhausted else float(int_high)


@type_checker
def _quantile(
    fn_cdf: Callable[[float], float],
    *,
    float_q: float,
    int_lower: int,
    float_upper: float,
    float_guess: float,
) -> float:
    """Return the smallest integer ``k`` with ``fn_cdf(k) >= float_q``.

    Parameters
    ----------
    fn_cdf : Callable[[float], float]
        The law's own ``cdf``.
    float_q : float
        A probability in ``[0, 1]``, already validated.
    int_lower : int
        The first point of the support.
    float_upper : float
        The last point with positive mass, returned for ``q = 1``, where a rounded ``cdf``
        would reach 1 too early.
    float_guess : float
        Where the search starts, such as the mean.

    Returns
    -------
    float
        The quantile, ``inf`` when it is beyond ``float64``.
    """
    if float_q == 1.0:
        return float(float_upper)
    return _first_integer(
        lambda k: fn_cdf(k) >= float_q, int_low=int_lower, float_guess=float_guess
    )


@type_checker
def _inverse_survival(
    fn_sf: Callable[[float], float],
    *,
    float_q: float,
    int_lower: int,
    float_upper: float,
    float_guess: float,
) -> float:
    """Return the smallest integer ``k`` with ``fn_sf(k) <= float_q``.

    Parameters
    ----------
    fn_sf : Callable[[float], float]
        The law's own ``sf``.
    float_q : float
        A probability in ``[0, 1]``.
    int_lower : int
        The first point of the support.
    float_upper : float
        The last point with positive mass, returned for ``q = 0``, where an underflowed
        ``sf`` would reach 0 too early.
    float_guess : float
        Where the search starts, such as the mean.

    Returns
    -------
    float
        The point, ``inf`` when it is beyond ``float64``.

    Raises
    ------
    ValueError
        If ``float_q`` is outside ``[0, 1]``.
    """
    check_probability(float_q, str_name="q")
    if float_q == 0.0:
        return float(float_upper)
    return _first_integer(
        lambda k: fn_sf(k) <= float_q, int_low=int_lower, float_guess=float_guess
    )
