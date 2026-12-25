"""Private checks shared by the distribution base classes."""

import math

from puremaths._internal.utils.typing import type_checker


FLOAT_MAX_EXCESS_MASS = 1e-6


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
    """Raise ``ValueError`` when a finite discrete law has no points.

    Parameters
    ----------
    tuple_support : tuple[float, ...]
        The law's points.
    str_method : str
        The summation default that needs them, named in the error message.

    Raises
    ------
    ValueError
        If ``tuple_support`` is empty.
    """
    if not tuple_support:
        raise ValueError(f"{str_method}() needs a non-empty support, got no points")


@type_checker
def check_finite_support(tuple_support: tuple[float, ...], *, str_method: str) -> None:
    """Raise ``ValueError`` when a point of a finite law is infinite or NaN.

    A sum over such a point is meaningless, and NaN would also break the sorting.

    Parameters
    ----------
    tuple_support : tuple[float, ...]
        The law's points.
    str_method : str
        The summation default to override with a closed form, named in the error message.

    Raises
    ------
    ValueError
        If any point is not finite.
    """
    if not all(map(math.isfinite, tuple_support)):
        raise ValueError(
            f"{str_method}() sums over finite points and one is not finite: for infinitely "
            f"many, subclass DiscreteDistribution and override {str_method}()"
        )


@type_checker
def check_unique_points(list_point: list[float], *, str_method: str) -> None:
    """Raise ``ValueError`` when a point of a finite law is listed twice.

    Parameters
    ----------
    list_point : list[float]
        The law's points.
    str_method : str
        The method that needs them, named in the error message.

    Raises
    ------
    ValueError
        If a point repeats.
    """
    if len(set(list_point)) != len(list_point):
        raise ValueError(f"{str_method}() needs each point listed once, got a repeated one")


@type_checker
def check_masses(list_mass: list[float], *, str_method: str) -> None:
    """Raise ``ValueError`` when a mass of a finite law cannot be a probability.

    Parameters
    ----------
    list_mass : list[float]
        The mass at each point.
    str_method : str
        The method that needs them, named in the error message.

    Raises
    ------
    ValueError
        If a mass is negative or not finite.
    """
    if not all(math.isfinite(p) and p >= 0.0 for p in list_mass):
        raise ValueError(f"{str_method}() needs finite and non-negative masses")


@type_checker
def check_total_mass(list_mass: list[float], *, str_method: str) -> None:
    """Raise ``ValueError`` when the masses of a finite law total clearly more than 1.

    A total below 1 is accepted, and so is one above it by at most ``FLOAT_MAX_EXCESS_MASS``:
    masses computed through ``lgamma`` for a large ``n`` miss 1 by far more than rounding.

    Parameters
    ----------
    list_mass : list[float]
        The mass at each point.
    str_method : str
        The method that needs them, named in the error message.

    Raises
    ------
    ValueError
        If the total is above ``1 + FLOAT_MAX_EXCESS_MASS``.
    """
    float_total = math.fsum(list_mass)
    if float_total > 1.0 + FLOAT_MAX_EXCESS_MASS:
        raise ValueError(f"{str_method}() got masses with a total above 1: {float_total}")
