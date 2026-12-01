"""Private helpers shared by the distribution base classes."""

import math

from puremaths._internal.utils.typing import type_checker


@type_checker
def log_or_neg_inf(value: float) -> float:
    """Return the natural logarithm of ``value``, or ``-inf`` at zero.

    Parameters
    ----------
    value : float
        A non-negative number, typically a probability or a density.

    Returns
    -------
    float
        ``log(value)``; ``-inf`` when ``value`` is zero.
    """
    return math.log(value) if value > 0.0 else -math.inf


@type_checker
def check_probability(value: float, *, name: str, open_bounds: bool = False) -> None:
    """Raise ``ValueError`` unless ``value`` lies in the unit interval.

    Parameters
    ----------
    value : float
        The number to check.
    name : str
        The argument name, used in the error message.
    open_bounds : bool, optional
        When True the interval is the open ``(0, 1)``; otherwise (the default) the
        closed ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``value`` is outside the interval.
    """
    bool_inside = 0.0 < value < 1.0 if open_bounds else 0.0 <= value <= 1.0
    if not bool_inside:
        raise ValueError(f"{name} must be in {'(0, 1)' if open_bounds else '[0, 1]'}, got {value}")
