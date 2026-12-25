"""Normal samples by the Box-Muller transform, and correlated normals from a factor."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.probability_checks import check_non_negative
from puremaths._internal.utils.typing import type_checker
from puremaths.linear_algebra.core import matrix_multiply
from puremaths.probability.random_generation.generator import Generator


__all__ = [
    "box_muller",
    "correlated_normals",
]


_INT_MATRIX_RANK = 2


@type_checker
def box_muller(int_size: int, *, cls_generator: Generator) -> NDArray[np.float64]:
    r"""Return ``int_size`` independent standard normal draws by the Box-Muller transform [1]_.

    Two uniforms give two normals, :math:`\sqrt{-2 \ln U_1}` times the cosine and the sine of
    :math:`2 \pi U_2`. An odd ``int_size`` discards the last sine, so two calls of size 1 do not
    give the same values as one call of size 2.

    Parameters
    ----------
    int_size : int
        How many draws.
    cls_generator : Generator
        The source of uniforms; its state advances.

    Returns
    -------
    NDArray[np.float64]
        The draws. None exceeds 8.6 in absolute value, since no uniform is below ``2**-53``.

    Raises
    ------
    ValueError
        If ``int_size`` is negative.

    References
    ----------
    .. [1] WIKIPEDIA. Box-Muller transform, "Basic form".
       en.wikipedia.org/wiki/Box%E2%80%93Muller_transform.
    """
    check_non_negative(int_size, str_name="int_size")
    arr_pair = cls_generator.uniform((int_size + 1) // 2 * 2).reshape(-1, 2)
    arr_radius = np.sqrt(-2.0 * np.log(arr_pair[:, 0]))
    arr_angle = 2.0 * math.pi * arr_pair[:, 1]
    arr_normal = np.column_stack([arr_radius * np.cos(arr_angle), arr_radius * np.sin(arr_angle)])
    return arr_normal.ravel()[:int_size]


@type_checker
def correlated_normals(
    array_factor: ArrayLike, *, int_size: int, cls_generator: Generator
) -> NDArray[np.float64]:
    r"""Return draws of :math:`A Z`, with :math:`Z` independent standard normals.

    The draws are normal with mean zero and covariance :math:`A A^T`; add the mean vector to
    the result. ``array_factor`` is :math:`A`: the lower Cholesky factor of the covariance
    wanted, or any other matrix with that product, so a rank-deficient one works.

    Parameters
    ----------
    array_factor : ArrayLike
        The factor, one row per variable and one column per independent normal.
    int_size : int
        How many draws.
    cls_generator : Generator
        The source of uniforms; its state advances.

    Returns
    -------
    NDArray[np.float64]
        Shape ``(int_size, number of rows of array_factor)``.

    Raises
    ------
    TypeError
        If ``array_factor`` is a ``dict`` or ``set``, or holds complex values.
    ValueError
        If ``int_size`` is negative, or ``array_factor`` is not a non-empty finite matrix.
    OverflowError
        If a product exceeds the ``float64`` range.
    """
    arr_factor = as_float_array(array_factor)
    if arr_factor.ndim != _INT_MATRIX_RANK or arr_factor.size == 0:
        raise ValueError(f"array_factor must be a non-empty matrix, got shape {arr_factor.shape}")
    check_non_negative(int_size, str_name="int_size")
    int_columns = arr_factor.shape[1]
    arr_normal = box_muller(int_size * int_columns, cls_generator=cls_generator)
    return matrix_multiply(arr_normal.reshape(int_size, int_columns), arr_right=arr_factor.T)
