"""Loader's saddle-point pieces, shared by the binomial and Poisson mass functions [1]_.

Writing ``ln x!`` through them avoids the difference of huge ``ln Γ`` values, which loses
about seven digits at ``n = 2e6``.

References
----------
.. [1] LOADER, C. Fast and accurate computation of binomial probabilities. 2002.
   https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf
"""

import math

from puremaths._internal.utils.typing import type_checker


_SERIES_FROM = 80
_NEAR_MEAN = 0.1


@type_checker
def _stirling_error(int_n: int) -> float:
    """Return ``delta(n) = ln n! - (ln(2 pi n) / 2 + n ln n - n)`` for ``n >= 1``.

    Parameters
    ----------
    int_n : int
        A positive integer. Below 80 it is computed from the exact factorial (error about
        2e-13), from 80 on by the three-term series of [1]_ (error below 1e-16).

    Returns
    -------
    float
        The remainder of Stirling's approximation.

    References
    ----------
    .. [1] LOADER, C. Fast and accurate computation of binomial probabilities. 2002.
       Sec. 2, eq. (4). https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf
    """
    if int_n < _SERIES_FROM:
        float_leading = (int_n + 0.5) * math.log(int_n) - int_n + 0.5 * math.log(2.0 * math.pi)
        return math.log(math.factorial(int_n)) - float_leading
    float_square = float(int_n) * float(int_n)
    return (1.0 / 12.0 - (1.0 / 360.0 - 1.0 / (1260.0 * float_square)) / float_square) / int_n


@type_checker
def _deviance(float_x: float, *, float_mean: float) -> float:
    """Return ``x ln(x / mean) + mean - x`` without cancellation near the mean.

    Parameters
    ----------
    float_x : float
        A positive count.
    float_mean : float
        A positive mean.

    Returns
    -------
    float
        The non-negative deviance term, ``np D0(x / np)`` of [1]_.

    References
    ----------
    .. [1] LOADER, C. Fast and accurate computation of binomial probabilities. 2002.
       Sec. 2, eq. (6) and the series after it.
       https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf
    """
    float_gap = float_x - float_mean
    if abs(float_gap) < _NEAR_MEAN * (float_x + float_mean):
        return _deviance_series(float_x, float_mean=float_mean)
    float_ratio = float_x / float_mean
    float_log = (
        math.log(float_ratio)
        if math.isfinite(float_ratio)
        else math.log(float_x) - math.log(float_mean)
    )
    return float_x * float_log - float_gap


@type_checker
def _deviance_series(float_x: float, *, float_mean: float) -> float:
    """Return the deviance by its series in ``v = (x - mean) / (x + mean)``."""
    float_gap = float_x - float_mean
    float_v = float_gap / (float_x + float_mean)
    float_total = float_gap * float_v
    float_power = 2.0 * float_x * float_v
    float_previous = math.nan
    int_j = 0
    while float_total != float_previous:
        int_j += 1
        float_power *= float_v * float_v
        float_previous, float_total = float_total, float_total + float_power / (2 * int_j + 1)
    return float_total
