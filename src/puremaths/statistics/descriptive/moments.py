"""Shape of a distribution: sample skewness and kurtosis from central moments."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.typing import type_checker
from puremaths.statistics.descriptive._vector import as_sample


@type_checker
def _central_moment(array_sample: NDArray[np.float64], *, int_order: int) -> float:
    """Return ``mean((x - mean(x))**order)`` with exactly summed terms."""
    float_mean = math.fsum(array_sample) / array_sample.size
    return math.fsum((array_sample - float_mean) ** int_order) / array_sample.size


@type_checker
def _check_moment_inputs(array_sample: NDArray[np.float64], *, int_min_size: int) -> float:
    """Return the second central moment, raising if it is zero or the sample is too small."""
    float_m2 = _central_moment(array_sample, int_order=2)
    if array_sample.size < int_min_size or float_m2 == 0.0:
        raise ValueError(f"need at least {int_min_size} observations that are not all equal")
    return float_m2


@type_checker
def skewness(array_input: ArrayLike, *, bool_bias: bool = True) -> float:
    """Return the sample skewness: biased ``g1 = m3 / m2**1.5`` or its unbiased form ``G1``.

    Parameters
    ----------
    array_input : ArrayLike
        A one-dimensional sample of finite values, not all equal.
    bool_bias : bool, optional
        ``True`` for the Fisher-Pearson coefficient ``g1``; ``False`` applies the
        ``sqrt(n (n - 1)) / (n - 2)`` correction (needs ``n >= 3``).

    Returns
    -------
    float
        The skewness; positive when the right tail is longer.

    Raises
    ------
    ValueError
        If the sample is invalid, all values are equal, or ``n`` is too small.

    Notes
    -----
    The biased and unbiased forms are those of [1]_.

    References
    ----------
    .. [1] JOANES, D. N.; GILL, C. A. Comparing measures of sample skewness
       and kurtosis. *Journal of the Royal Statistical Society: Series D
       (The Statistician)*, v. 47, n. 1, p. 183-189, 1998.
    """
    array_sample = as_sample(array_input)
    int_n = array_sample.size
    float_m2 = _check_moment_inputs(array_sample, int_min_size=1 if bool_bias else 3)
    float_g1 = _central_moment(array_sample, int_order=3) / float_m2**1.5
    if bool_bias:
        return float_g1
    return float_g1 * math.sqrt(int_n * (int_n - 1)) / (int_n - 2)


@type_checker
def kurtosis(array_input: ArrayLike, *, bool_fisher: bool = True, bool_bias: bool = True) -> float:
    """Return the sample kurtosis ``m4 / m2**2``, by default as excess over a normal's 3.

    Parameters
    ----------
    array_input : ArrayLike
        A one-dimensional sample of finite values, not all equal.
    bool_fisher : bool, optional
        ``True`` returns the excess kurtosis (a normal gives 0); ``False`` returns Pearson's
        kurtosis (a normal gives 3).
    bool_bias : bool, optional
        ``True`` for the plain moment ratio ``g2``; ``False`` applies the standard unbiased
        correction ``G2`` (needs ``n >= 4``).

    Returns
    -------
    float
        The kurtosis.

    Raises
    ------
    ValueError
        If the sample is invalid, all values are equal, or ``n`` is too small.

    Notes
    -----
    The biased and unbiased forms are those of [1]_.

    References
    ----------
    .. [1] JOANES, D. N.; GILL, C. A. Comparing measures of sample skewness
       and kurtosis. *Journal of the Royal Statistical Society: Series D
       (The Statistician)*, v. 47, n. 1, p. 183-189, 1998.
    """
    array_sample = as_sample(array_input)
    int_n = array_sample.size
    float_m2 = _check_moment_inputs(array_sample, int_min_size=1 if bool_bias else 4)
    float_g2 = _central_moment(array_sample, int_order=4) / float_m2**2 - 3.0
    float_excess = float_g2
    if not bool_bias:
        float_excess = (int_n - 1) / ((int_n - 2) * (int_n - 3)) * ((int_n + 1) * float_g2 + 6.0)
    return float_excess + 3.0 * (not bool_fisher)
