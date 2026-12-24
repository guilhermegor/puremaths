"""Quantiles on the positive half-line, by bisection."""

from collections.abc import Callable
import math
import struct
import sys

from puremaths._internal.utils.typing import type_checker


@type_checker
def _float_at(int_ordinal: int) -> float:
    """Return the non-negative ``float64`` whose bit pattern is ``int_ordinal``."""
    return struct.unpack("<d", struct.pack("<q", int_ordinal))[0]


_INFINITY_ORDINAL = struct.unpack("<q", struct.pack("<d", math.inf))[0]


@type_checker
def _bisect_bits(fn_reached: Callable[[float], bool]) -> float:
    """Return the first float in ``(0, inf]`` where ``fn_reached`` turns true.

    Bisects the bit patterns, so it needs no bracket or tolerance and ends on adjacent
    floats after at most 63 evaluations. It stands in for the public root finders of
    puremaths#57, which replace it once merged.
    """
    int_low, int_high = 0, _INFINITY_ORDINAL
    while int_high - int_low > 1:
        int_middle = (int_low + int_high) // 2
        bool_reached = bool(fn_reached(_float_at(int_middle)))
        int_low, int_high = ((int_middle, int_high), (int_low, int_middle))[bool_reached]
    return _float_at(int_high)


@type_checker
def _smallest_positive(fn_reached: Callable[[float], bool]) -> float:
    """Return the smallest positive float where ``fn_reached`` turns true.

    Raises
    ------
    ArithmeticError
        If that point is beyond the normal ``float64`` range, above or below.
    """
    float_x = _bisect_bits(fn_reached)
    if not sys.float_info.min < float_x < math.inf:
        raise ArithmeticError("the quantile is not representable in float64")
    return float_x


@type_checker
def _positive_quantile(
    fn_cdf: Callable[[float], float],
    *,
    fn_sf: Callable[[float], float],
    float_mass_below: float,
    float_mass_above: float,
) -> float:
    """Return ``x >= 0`` with the given mass on each side, solving on the smaller one."""
    if float_mass_below == 0.0 or float_mass_above == 0.0:
        return 0.0 if float_mass_below == 0.0 else math.inf
    tuple_reached = (
        lambda float_x: fn_sf(float_x) <= float_mass_above,
        lambda float_x: fn_cdf(float_x) >= float_mass_below,
    )
    return _smallest_positive(tuple_reached[float_mass_below <= float_mass_above])
