"""Private checks shared by the distribution base classes."""

import math

from puremaths._internal.utils.typing import type_checker


@type_checker
def check_non_negative(float_value: float, *, str_name: str) -> None:
    """Raise ``ValueError`` when ``float_value`` is negative.

    NaN passes: it is not negative, and the caller decides what to do with it.

    Parameters
    ----------
    float_value : float
        The number to check.
    str_name : str
        The quantity's name, used in the error message.

    Raises
    ------
    ValueError
        If ``float_value`` is below zero.
    """
    if float_value < 0.0:
        raise ValueError(f"{str_name} must be non-negative, got {float_value}")


@type_checker
def log_or_neg_inf(float_value: float) -> float:
    """Return the natural logarithm of a probability or density.

    Only an exact zero gives ``-inf``; a negative value is a bug upstream and raises, and NaN
    stays NaN instead of passing for "zero probability".

    Parameters
    ----------
    float_value : float
        A probability or density.

    Returns
    -------
    float
        ``log(float_value)``; ``-inf`` when it is exactly zero.

    Raises
    ------
    ValueError
        If ``float_value`` is negative.
    """
    check_non_negative(float_value, str_name="probability or density")
    return -math.inf if float_value == 0.0 else math.log(float_value)


@type_checker
def check_probability(
    float_value: float, *, str_name: str, bool_open_bounds: bool = False
) -> None:
    """Raise ``ValueError`` unless ``float_value`` lies in the unit interval.

    Parameters
    ----------
    float_value : float
        The number to check.
    str_name : str
        The argument name, used in the error message.
    bool_open_bounds : bool, optional
        When True the interval is the open ``(0, 1)``, otherwise the closed ``[0, 1]``.
        The default is False.

    Raises
    ------
    ValueError
        If ``float_value`` is outside the interval.
    """
    bool_inside = 0.0 < float_value < 1.0 if bool_open_bounds else 0.0 <= float_value <= 1.0
    if not bool_inside:
        str_interval = "(0, 1)" if bool_open_bounds else "[0, 1]"
        raise ValueError(f"{str_name} must be in {str_interval}, got {float_value}")


@type_checker
def check_nonempty_support(tuple_support: tuple[float, ...], *, str_method: str) -> None:
    """Raise ``ValueError`` when a discrete law has no support points.

    Parameters
    ----------
    tuple_support : tuple[float, ...]
        The support points.
    str_method : str
        The summation default that needs them, named in the error message.

    Raises
    ------
    ValueError
        If ``tuple_support`` is empty.
    """
    if not tuple_support:
        raise ValueError(f"{str_method}() needs a non-empty support, got an empty one")


@type_checker
def check_finite_support(tuple_support: tuple[float, ...], *, str_method: str) -> None:
    """Raise ``ValueError`` when a support point is infinite or NaN.

    Summation over the listed points is only the law's moment when the points are all of its
    atoms, which an infinite support cannot be.

    Parameters
    ----------
    tuple_support : tuple[float, ...]
        The support points.
    str_method : str
        The summation default to override with a closed form, named in the error message.

    Raises
    ------
    ValueError
        If any point is not finite.
    """
    if not all(map(math.isfinite, tuple_support)):
        raise ValueError(
            f"{str_method}() sums over a finite support and this one is not finite: "
            f"override {str_method}() with its closed form"
        )
