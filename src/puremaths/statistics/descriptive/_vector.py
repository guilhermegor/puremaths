"""Shared input checks and order-statistic selection for the descriptive modules."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import type_checker


@type_checker
def as_sample(array_input: ArrayLike) -> NDArray[np.float64]:
    """Return ``array_input`` as a non-empty, one-dimensional, finite ``float64`` sample.

    Parameters
    ----------
    array_input : ArrayLike
        The observations.

    Returns
    -------
    NDArray[np.float64]
        The sample as a float array.

    Raises
    ------
    ValueError
        If the input is empty, not one-dimensional, or holds a NaN or an infinity.
    """
    array_sample = as_float_array(array_input)
    if array_sample.ndim != 1 or array_sample.size == 0 or not np.isfinite(array_sample).all():
        raise ValueError("expected a non-empty one-dimensional array of finite values")
    return array_sample


@type_checker
def select_kth(array_sample: NDArray[np.float64], *, int_k: int) -> float:
    """Return the ``int_k``-th smallest value (0-based) by three-way quickselect.

    Parameters
    ----------
    array_sample : NDArray[np.float64]
        A non-empty one-dimensional sample; it is not modified.
    int_k : int
        The rank to select, with ``0 <= int_k < array_sample.size``.

    Returns
    -------
    float
        The value that would sit at index ``int_k`` after sorting.

    Notes
    -----
    The loop is iterative, so an adversarial input costs O(n^2) time but never a
    ``RecursionError``.
    """
    array_part, int_rank, float_pivot, bool_found = _partition(array_sample, int_k=int_k)
    while not bool_found:
        array_part, int_rank, float_pivot, bool_found = _partition(array_part, int_k=int_rank)
    return float_pivot


@type_checker
def _partition(
    array_sample: NDArray[np.float64], *, int_k: int
) -> tuple[NDArray[np.float64], int, float, bool]:
    """Split around the middle element and return the part holding rank ``int_k``.

    Returns the narrowed part, the rank within it, the pivot, and whether the pivot itself
    is the answer.
    """
    float_pivot = float(array_sample[array_sample.size // 2])
    array_less = array_sample[array_sample < float_pivot]
    if int_k < array_less.size:
        return array_less, int_k, float_pivot, False
    array_greater = array_sample[array_sample > float_pivot]
    int_not_above = array_sample.size - array_greater.size
    return array_greater, int_k - int_not_above, float_pivot, int_k < int_not_above
