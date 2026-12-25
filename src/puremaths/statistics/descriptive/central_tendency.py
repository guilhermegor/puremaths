"""Measures of location: arithmetic, geometric and harmonic means, median and mode."""

from collections import Counter
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_sample
from puremaths._internal.utils.typing import type_checker
from puremaths.statistics.descriptive._vector import select_kth


@type_checker
def _require_positive(array_sample: NDArray[np.float64], *, str_name: str) -> None:
    """Raise ``ValueError`` unless every value is strictly positive."""
    if (array_sample <= 0).any():
        raise ValueError(f"the {str_name} mean needs strictly positive values")


@type_checker
def arithmetic_mean(array_input: ArrayLike) -> float:
    """Return the arithmetic mean, summed with compensated (exact-partials) addition.

    Parameters
    ----------
    array_input : ArrayLike
        A non-empty one-dimensional sample of finite values.

    Returns
    -------
    float
        ``sum(x) / n``.

    Raises
    ------
    ValueError
        If the sample is empty, not one-dimensional or not finite.

    Notes
    -----
    When the exact sum overflows, the terms are divided by the largest magnitude, averaged and
    scaled back: the mean of finite values is always finite, at the cost of one rounding per term.
    """
    array_sample = as_sample(array_input)
    try:
        return math.fsum(array_sample) / array_sample.size
    except OverflowError:
        float_scale = float(np.abs(array_sample).max(axis=0))
        return float_scale * (math.fsum(array_sample / float_scale) / array_sample.size)


@type_checker
def geometric_mean(array_input: ArrayLike) -> float:
    """Return the geometric mean, computed as ``exp(mean(log(x)))`` to avoid overflow.

    Parameters
    ----------
    array_input : ArrayLike
        A non-empty one-dimensional sample of strictly positive values.

    Returns
    -------
    float
        The ``n``-th root of the product.

    Raises
    ------
    ValueError
        If the sample is invalid or holds a value that is not strictly positive.
    """
    array_sample = as_sample(array_input)
    _require_positive(array_sample, str_name="geometric")
    return math.exp(math.fsum(np.log(array_sample)) / array_sample.size)


@type_checker
def harmonic_mean(array_input: ArrayLike) -> float:
    """Return the harmonic mean, ``n / sum(1 / x)``.

    Parameters
    ----------
    array_input : ArrayLike
        A non-empty one-dimensional sample of strictly positive values.

    Returns
    -------
    float
        The reciprocal of the mean of the reciprocals.

    Raises
    ------
    ValueError
        If the sample is invalid or holds a value that is not strictly positive.
    """
    array_sample = as_sample(array_input)
    _require_positive(array_sample, str_name="harmonic")
    float_min = float(array_sample.min(axis=0))
    return float(float_min * (array_sample.size / math.fsum(float_min / array_sample)))


@type_checker
def median(array_input: ArrayLike) -> float:
    """Return the median by quickselect, O(n) on average and O(n) extra space.

    Parameters
    ----------
    array_input : ArrayLike
        A non-empty one-dimensional sample of finite values.

    Returns
    -------
    float
        The middle value, or the mean of the two middle values for an even count.

    Raises
    ------
    ValueError
        If the sample is empty, not one-dimensional or not finite.

    Notes
    -----
    Selection follows Hoare's Find [1]_.

    References
    ----------
    .. [1] HOARE, C. A. R. Algorithm 65: Find. *Communications of the ACM*,
       v. 4, n. 7, p. 321-322, 1961.
    """
    array_sample = as_sample(array_input)
    float_upper = select_kth(array_sample, int_k=array_sample.size // 2)
    return (
        float_upper
        if array_sample.size % 2
        else arithmetic_mean(
            [select_kth(array_sample, int_k=array_sample.size // 2 - 1), float_upper]
        )
    )


@type_checker
def mode(array_input: ArrayLike) -> float:
    """Return the most frequent value; ties resolve to the smallest value.

    Parameters
    ----------
    array_input : ArrayLike
        A non-empty one-dimensional sample of finite values.

    Returns
    -------
    float
        The value with the highest count, the smallest one among equals.

    Raises
    ------
    ValueError
        If the sample is empty, not one-dimensional or not finite.
    """
    dict_counts = Counter(as_sample(array_input).tolist())
    int_highest = max(dict_counts.values())
    return min(
        float_value for float_value, int_count in dict_counts.items() if int_count == int_highest
    )
