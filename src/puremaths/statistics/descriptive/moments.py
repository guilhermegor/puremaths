"""Shape of a distribution: skewness and kurtosis estimators and Bowley quartile skewness."""

from collections.abc import Callable
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.typing import type_checker
from puremaths.statistics.descriptive._vector import as_sample
from puremaths.statistics.descriptive.quantiles import quantile


@type_checker
def _central_moment(array_sample: NDArray[np.float64], *, int_order: int) -> float:
    """Return ``mean((x - mean(x))**order)`` with exactly summed terms."""
    float_mean = math.fsum(array_sample) / array_sample.size
    return math.fsum((array_sample - float_mean) ** int_order) / array_sample.size


DICT_SKEWNESS_FACTOR: dict[str, Callable[[int], float]] = {
    "g": lambda int_n: 1.0,
    "G": lambda int_n: math.sqrt(int_n * (int_n - 1)) / (int_n - 2),
    "b": lambda int_n: ((int_n - 1) / int_n) ** 1.5,
}

DICT_MIN_SIZE_SKEWNESS: dict[str, int] = {"g": 1, "G": 3, "b": 1}

DICT_MIN_SIZE_KURTOSIS: dict[str, int] = {"g": 1, "G": 4, "b": 1}

DICT_KURTOSIS_EXCESS: dict[str, Callable[[int, float], float]] = {
    "g": lambda int_n, float_ratio: float_ratio - 3.0,
    "G": lambda int_n, float_ratio: (
        (int_n - 1) / ((int_n - 2) * (int_n - 3)) * ((int_n + 1) * (float_ratio - 3.0) + 6.0)
    ),
    "b": lambda int_n, float_ratio: float_ratio * ((int_n - 1) / int_n) ** 2 - 3.0,
}


@type_checker
def _check_estimator(str_estimator: str, *, dict_min_size: dict[str, int]) -> None:
    """Raise ``ValueError`` for an estimator the statistic's own table does not hold."""
    if str_estimator not in dict_min_size:
        raise ValueError(f"str_estimator must be one of {tuple(dict_min_size)}")


@type_checker
def _require_min_size(array_sample: NDArray[np.float64], *, int_min_size: int) -> None:
    """Raise ``ValueError`` for a sample shorter than ``int_min_size``."""
    if array_sample.size < int_min_size:
        raise ValueError(f"need at least {int_min_size} observations")


@type_checker
def _scale_varying_sample(
    array_input: ArrayLike, *, dict_min_size: dict[str, int], str_estimator: str
) -> NDArray[np.float64]:
    """Return the checked sample, divided by a power of two and shifted by its first value.

    Skewness and kurtosis ignore scale and offset. A power of two divides exactly; it keeps
    ``m2`` of ``[1e-200, 2e-200]`` from underflowing to zero and the fourth powers of ``1e200``
    from overflowing. The shift keeps the mean of nearly equal observations from rounding onto
    one of them.
    """
    _check_estimator(str_estimator, dict_min_size=dict_min_size)
    array_sample = as_sample(array_input)
    _require_min_size(array_sample, int_min_size=dict_min_size[str_estimator])
    _require_varying(array_sample)
    array_scaled = np.ldexp(array_sample, -np.frexp(np.abs(array_sample).max())[1])
    return array_scaled - array_scaled[0]


@type_checker
def _require_varying(array_sample: NDArray[np.float64]) -> None:
    """Raise ``ValueError`` when every value equals the first.

    Constancy is tested on the values, not on ``m2 == 0``: ``fsum(x) / n`` can miss a repeated
    value by one ulp (``[0.1] * 3``), leaving every deviation a tiny non-zero ``d``.
    """
    if (array_sample == array_sample[0]).all():
        raise ValueError("need observations that are not all equal")


@type_checker
def skewness(array_input: ArrayLike, *, str_estimator: str = "g") -> float:
    """Return the sample skewness under one of the three estimators of Joanes and Gill.

    Parameters
    ----------
    array_input : ArrayLike
        A one-dimensional sample of finite values, not all equal.
    str_estimator : str, optional
        ``"g"`` for ``g1 = m3 / m2**1.5`` (default), ``"G"`` for
        ``G1 = g1 * sqrt(n (n - 1)) / (n - 2)`` (needs ``n >= 3``), ``"b"`` for
        ``b1 = g1 * ((n - 1) / n)**1.5``. Here ``m_k`` is the central moment with ``1 / n``.

    Returns
    -------
    float
        The skewness; positive when the right tail is longer.

    Raises
    ------
    ValueError
        If the sample is invalid, all values are equal, ``n`` is too small or the estimator
        is unknown.

    Notes
    -----
    The three estimators are those of [1]_.

    References
    ----------
    .. [1] JOANES, D. N.; GILL, C. A. Comparing measures of sample skewness
       and kurtosis. *Journal of the Royal Statistical Society: Series D
       (The Statistician)*, v. 47, n. 1, p. 183-189, 1998.
    """
    array_sample = _scale_varying_sample(
        array_input, dict_min_size=DICT_MIN_SIZE_SKEWNESS, str_estimator=str_estimator
    )
    float_m2 = _central_moment(array_sample, int_order=2)
    float_g1 = _central_moment(array_sample, int_order=3) / float_m2**1.5
    return float_g1 * DICT_SKEWNESS_FACTOR[str_estimator](array_sample.size)


@type_checker
def kurtosis(
    array_input: ArrayLike, *, str_estimator: str = "g", bool_fisher: bool = True
) -> float:
    """Return the sample kurtosis under one of the three estimators of Joanes and Gill.

    Parameters
    ----------
    array_input : ArrayLike
        A one-dimensional sample of finite values, not all equal.
    str_estimator : str, optional
        ``"g"`` for ``g2 = m4 / m2**2 - 3`` (default), ``"G"`` for
        ``G2 = ((n + 1) g2 + 6) (n - 1) / ((n - 2) (n - 3))`` (needs ``n >= 4``), ``"b"`` for
        ``b2 = (m4 / m2**2) ((n - 1) / n)**2 - 3``.
    bool_fisher : bool, optional
        ``True`` returns the excess kurtosis (a normal gives 0); ``False`` adds 3 to give
        Pearson's kurtosis (a normal gives 3).

    Returns
    -------
    float
        The kurtosis.

    Raises
    ------
    ValueError
        If the sample is invalid, all values are equal, ``n`` is too small or the estimator
        is unknown.

    Notes
    -----
    The three estimators are those of [1]_.

    References
    ----------
    .. [1] JOANES, D. N.; GILL, C. A. Comparing measures of sample skewness
       and kurtosis. *Journal of the Royal Statistical Society: Series D
       (The Statistician)*, v. 47, n. 1, p. 183-189, 1998.
    """
    array_sample = _scale_varying_sample(
        array_input, dict_min_size=DICT_MIN_SIZE_KURTOSIS, str_estimator=str_estimator
    )
    float_m2 = _central_moment(array_sample, int_order=2)
    float_ratio = _central_moment(array_sample, int_order=4) / float_m2**2
    float_excess = DICT_KURTOSIS_EXCESS[str_estimator](array_sample.size, float_ratio)
    return float_excess + 3.0 * (not bool_fisher)


@type_checker
def bowley_skewness(array_input: ArrayLike, *, int_type: int = 7) -> float:
    """Return Bowley's quartile skewness ``(Q3 + Q1 - 2 Q2) / (Q3 - Q1)``.

    Parameters
    ----------
    array_input : ArrayLike
        A non-empty one-dimensional sample of finite values.
    int_type : int, optional
        The Hyndman-Fan quantile definition used for the three quartiles (default 7, linear
        interpolation); see :func:`puremaths.statistics.descriptive.quantiles.quantile`.

    Returns
    -------
    float
        The coefficient, in ``[-1, 1]``; zero for symmetric quartiles.

    Raises
    ------
    ValueError
        If the sample is invalid, ``int_type`` is unknown, or ``Q3 == Q1``.
    """
    float_q1 = quantile(array_input, float_q=0.25, int_type=int_type)
    float_q2 = quantile(array_input, float_q=0.5, int_type=int_type)
    float_q3 = quantile(array_input, float_q=0.75, int_type=int_type)
    if float_q3 == float_q1:
        raise ValueError("the quartiles coincide, so Bowley skewness is undefined")
    int_exponent = math.frexp(max(abs(float_q1), abs(float_q3)))[1]
    float_q1, float_q2, float_q3 = (
        math.ldexp(float_value, -int_exponent) for float_value in (float_q1, float_q2, float_q3)
    )
    return ((float_q3 - float_q2) - (float_q2 - float_q1)) / (float_q3 - float_q1)
