"""Sample quantiles (nine Hyndman-Fan definitions, by quickselect) and the empirical cdf."""

from collections.abc import Callable
import math

import numpy as np
from numpy.typing import ArrayLike

from puremaths._internal.utils.arrays import as_sample
from puremaths._internal.utils.typing import type_checker
from puremaths.statistics.descriptive._vector import select_kth


FLOAT_FUZZ = 4.0 * float(np.finfo(np.float64).eps)

DICT_OFFSET: dict[int, Callable[[float], float]] = {
    1: lambda float_p: 0.0,
    2: lambda float_p: 0.0,
    3: lambda float_p: -0.5,
    4: lambda float_p: 0.0,
    5: lambda float_p: 0.5,
    6: lambda float_p: float_p,
    7: lambda float_p: 1.0 - float_p,
    8: lambda float_p: (float_p + 1.0) / 3.0,
    9: lambda float_p: float_p / 4.0 + 3.0 / 8.0,
}

DICT_WEIGHT: dict[int, Callable[[float, int], float]] = {
    1: lambda float_g, int_j: float(float_g > 0.0),
    2: lambda float_g, int_j: 0.5 + 0.5 * float(float_g > 0.0),
    3: lambda float_g, int_j: float(not (float_g == 0.0 and int_j % 2 == 0)),
    4: lambda float_g, int_j: float_g,
    5: lambda float_g, int_j: float_g,
    6: lambda float_g, int_j: float_g,
    7: lambda float_g, int_j: float_g,
    8: lambda float_g, int_j: float_g,
    9: lambda float_g, int_j: float_g,
}

TUPLE_TYPES = tuple(sorted(DICT_OFFSET.keys() & DICT_WEIGHT.keys()))


@type_checker
def _check_probability(float_q: float) -> None:
    """Raise ``ValueError`` for a probability outside ``[0, 1]``."""
    if not 0.0 <= float_q <= 1.0:
        raise ValueError("float_q must lie in [0, 1]")


@type_checker
def _check_type(int_type: int) -> None:
    """Raise ``ValueError`` for an unknown Hyndman-Fan type."""
    if int_type not in TUPLE_TYPES:
        raise ValueError(f"int_type must be one of {TUPLE_TYPES}")


@type_checker
def _locate(int_size: int, *, float_q: float, int_type: int) -> tuple[int, float]:
    """Return the 1-based index ``j`` below the quantile and the weight on ``x[j + 1]``."""
    float_position = int_size * float_q + DICT_OFFSET[int_type](float_q)
    float_fuzz = FLOAT_FUZZ * max(1.0, abs(float_position))
    int_j = math.floor(float_position + float_fuzz)
    float_g = float_position - int_j
    float_g *= float_g >= float_fuzz
    return int_j, DICT_WEIGHT[int_type](float_g, int_j)


@type_checker
def _interpolate(float_lower: float, *, float_upper: float, float_weight: float) -> float:
    """Return ``(1 - w) * lower + w * upper``, exactly ``lower`` when the two are equal.

    The equality guard matters: ``(1 - w) * a + w * a`` can miss ``a`` by one ulp, and the Q1
    and Q3 weights of types 4-9 are not complementary, so quartiles inside one run of ties
    could differ by one ulp and make Bowley skewness divide by it.
    """
    return (
        float_lower
        if float_lower == float_upper
        else (1.0 - float_weight) * float_lower + float_weight * float_upper
    )


@type_checker
def quantile(array_input: ArrayLike, *, float_q: float, int_type: int = 7) -> float:
    """Return the ``float_q`` quantile under Hyndman-Fan definition ``int_type``.

    Each order statistic is found by quickselect, so the cost is O(n) on average and no sort is
    performed. Types 1-3 are discontinuous (inverse empirical CDF); types 4-9 interpolate
    linearly between order statistics. Type 7 is the default of R and NumPy; type 6 is the
    default of Minitab and SPSS.

    Parameters
    ----------
    array_input : ArrayLike
        A non-empty one-dimensional sample of finite values.
    float_q : float
        The probability, in ``[0, 1]``.
    int_type : int, optional
        The Hyndman-Fan definition, 1 to 9.

    Returns
    -------
    float
        The sample quantile.

    Raises
    ------
    ValueError
        If the sample is invalid, ``float_q`` is outside ``[0, 1]`` or ``int_type`` is unknown.

    Notes
    -----
    Type definitions follow [1]_.

    References
    ----------
    .. [1] HYNDMAN, R. J.; FAN, Y. Sample quantiles in statistical packages.
       *The American Statistician*, v. 50, n. 4, p. 361-365, 1996.
       DOI 10.1080/00031305.1996.10473566.
    """
    _check_probability(float_q)
    _check_type(int_type)
    array_sample = as_sample(array_input)
    int_j, float_weight = _locate(array_sample.size, float_q=float_q, int_type=int_type)
    int_last = array_sample.size - 1
    float_lower = select_kth(array_sample, int_k=min(max(int_j, 1), array_sample.size) - 1)
    if float_weight == 0.0:
        return float_lower
    float_upper = select_kth(array_sample, int_k=min(max(int_j + 1, 1), int_last + 1) - 1)
    return _interpolate(float_lower, float_upper=float_upper, float_weight=float_weight)


@type_checker
def ecdf(array_sample: ArrayLike, *, float_x: float) -> float:
    r"""Return the empirical cdf of the sample at ``float_x``, :math:`\#\{x_i \le x\} / n` [1]_.

    The inverse of the type 1 quantile. One pass over the sample, O(n) time and memory.

    Parameters
    ----------
    array_sample : ArrayLike
        A non-empty one-dimensional sample of finite values.
    float_x : float
        The point at which to evaluate; the infinities are allowed.

    Returns
    -------
    float
        The share of observations at or below ``float_x``.

    Raises
    ------
    ValueError
        If the sample is invalid or ``float_x`` is NaN.

    References
    ----------
    .. [1] HYNDMAN, R. J.; FAN, Y. Sample quantiles in statistical packages.
       *The American Statistician*, v. 50, n. 4, p. 361-365, 1996.
       DOI 10.1080/00031305.1996.10473566.
    """
    if math.isnan(float_x):
        raise ValueError("float_x must not be NaN")
    arr_sample = as_sample(array_sample)
    return float(np.sum(arr_sample <= float_x)) / arr_sample.size
