"""Measures of spread: sample and population variance (Welford) and EWMA variance."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.typing import type_checker
from puremaths.statistics.descriptive._vector import as_sample


@type_checker
def _welford_sum_of_squares(array_sample: NDArray[np.float64]) -> float:
    """Return ``sum((x - mean)**2)`` from a single pass with Welford's update."""
    float_mean = 0.0
    float_sum_squares = 0.0
    for int_count, float_value in enumerate(array_sample, start=1):
        float_delta = float_value - float_mean
        float_mean += float_delta / int_count
        float_sum_squares += float_delta * (float_value - float_mean)
    return float_sum_squares


@type_checker
def _scaled_variance(array_input: ArrayLike, *, int_ddof: int) -> tuple[float, int]:
    """Return ``(v, e)`` such that the variance of the sample is ``v * 4**e``.

    The sample is divided by ``2**e``, which is exact, so no square overflows, and then
    shifted by its first value, so a large offset does not round the spread away.
    """
    array_sample = as_sample(array_input)
    if int_ddof < 0 or array_sample.size <= int_ddof:
        raise ValueError("need 0 <= int_ddof < number of observations")
    int_exponent = math.frexp(float(np.abs(array_sample).max(axis=0)))[1]
    array_scaled = np.ldexp(array_sample, -int_exponent)
    float_sum = _welford_sum_of_squares(array_scaled - array_scaled[0])
    return float(float_sum / (array_sample.size - int_ddof)), int_exponent


@type_checker
def variance(array_input: ArrayLike, *, int_ddof: int = 1) -> float:
    """Return the variance with Welford's one-pass update, stable under a large offset.

    Parameters
    ----------
    array_input : ArrayLike
        A one-dimensional sample of finite values.
    int_ddof : int, optional
        Delta degrees of freedom: ``1`` for the sample variance, ``0`` for the population one.

    Returns
    -------
    float
        ``sum((x - mean)**2) / (n - int_ddof)``.

    Raises
    ------
    ValueError
        If the sample is invalid, ``int_ddof`` is negative, or ``n <= int_ddof``.

    Notes
    -----
    The one-pass update is Welford's [1]_.

    References
    ----------
    .. [1] WELFORD, B. P. Note on a method for calculating corrected sums of
       squares and products. *Technometrics*, v. 4, n. 3, p. 419-420, 1962.
    """
    float_scaled, int_exponent = _scaled_variance(array_input, int_ddof=int_ddof)
    return float(np.ldexp(float_scaled, 2 * int_exponent))


@type_checker
def standard_deviation(array_input: ArrayLike, *, int_ddof: int = 1) -> float:
    """Return the standard deviation, the square root of :func:`variance`.

    Parameters
    ----------
    array_input : ArrayLike
        A one-dimensional sample of finite values.
    int_ddof : int, optional
        Delta degrees of freedom: ``1`` for the sample, ``0`` for the population.

    Returns
    -------
    float
        ``sqrt(variance)``.

    Raises
    ------
    ValueError
        If the sample is invalid, ``int_ddof`` is negative, or ``n <= int_ddof``.
    """
    float_scaled, int_exponent = _scaled_variance(array_input, int_ddof=int_ddof)
    return float(np.ldexp(math.sqrt(float_scaled), int_exponent))


@type_checker
def _check_decay(float_decay: float) -> None:
    """Raise ``ValueError`` unless ``float_decay`` lies strictly inside ``(0, 1)``."""
    if not 0.0 < float_decay < 1.0:
        raise ValueError("float_decay must lie strictly between 0 and 1")


@type_checker
def ewma_variance(array_returns: ArrayLike, *, float_decay: float = 0.94) -> NDArray[np.float64]:
    """Return the exponentially weighted variance series (RiskMetrics recursion).

    ``v[0] = r[0]**2`` and ``v[t] = decay * v[t-1] + (1 - decay) * r[t]**2``; returns are
    taken as zero-mean, as in RiskMetrics.

    Parameters
    ----------
    array_returns : ArrayLike
        A non-empty one-dimensional series of returns, oldest first.
    float_decay : float, optional
        The decay factor in ``(0, 1)``; ``0.94`` is the RiskMetrics daily value.

    Returns
    -------
    NDArray[np.float64]
        The variance estimate at every time step, same length as the input.

    Raises
    ------
    ValueError
        If the series is invalid or ``float_decay`` is outside ``(0, 1)``.

    Notes
    -----
    The recursion is the RiskMetrics one [1]_.

    References
    ----------
    .. [1] J.P. MORGAN; REUTERS. *RiskMetrics: technical document*. 4th ed.
       New York: Morgan Guaranty Trust Company, 1996.
    """
    array_sample = as_sample(array_returns)
    _check_decay(float_decay)
    array_weighted = (1.0 - float_decay) * array_sample * array_sample
    array_variance = np.empty_like(array_sample)
    array_variance[0] = array_sample[0] ** 2
    for int_t in range(1, array_sample.size):
        array_variance[int_t] = float_decay * array_variance[int_t - 1] + array_weighted[int_t]
    return array_variance
