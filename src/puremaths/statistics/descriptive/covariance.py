"""Covariance and Pearson correlation, for two series and as matrices over many variables."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import type_checker
from puremaths.statistics.descriptive._vector import as_sample


INT_MATRIX_NDIM = 2
INT_MIN_OBSERVATIONS = 2


@type_checker
def _as_observations(array_input: ArrayLike) -> NDArray[np.float64]:
    """Return a finite two-dimensional array with at least two rows (observations)."""
    array_data = as_float_array(array_input)
    if (
        array_data.ndim != INT_MATRIX_NDIM
        or array_data.shape[0] < INT_MIN_OBSERVATIONS
        or not np.isfinite(array_data).all()
    ):
        raise ValueError(
            "expected a finite 2-D array with at least two observations in rows and "
            "variables in columns"
        )
    return array_data


@type_checker
def _stack_pair(array_x: ArrayLike, *, array_y: ArrayLike) -> NDArray[np.float64]:
    """Return two equal-length series as the two columns of one matrix."""
    array_first = as_sample(array_x)
    array_second = as_sample(array_y)
    if array_first.shape != array_second.shape:
        raise ValueError("the two series must have the same length")
    return np.column_stack((array_first, array_second))


@type_checker
def _scaled_covariance(
    array_observations: NDArray[np.float64], *, int_ddof: int
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Return ``(c, e)`` with the covariance of columns ``j, k`` as ``c[j, k] * 2**(e_j+e_k)``.

    Each column is divided by ``2**e_j``, which is exact, so no product overflows, and then
    shifted by its first value before the mean, so a large offset does not round the spread away.
    """
    int_n = array_observations.shape[0]
    if int_ddof < 0 or int_n <= int_ddof:
        raise ValueError("need 0 <= int_ddof < number of observations")
    array_exponents = np.frexp(np.abs(array_observations).max(axis=0))[1]
    array_shifted = np.ldexp(array_observations, -array_exponents)
    array_shifted -= array_shifted[0]
    array_centred = array_shifted - array_shifted.sum(axis=0) / int_n
    array_products = np.array(
        [(array_centred * array_column[:, None]).sum(axis=0) for array_column in array_centred.T]
    )
    return array_products / (int_n - int_ddof), array_exponents


@type_checker
def covariance_matrix(array_data: ArrayLike, *, int_ddof: int = 1) -> NDArray[np.float64]:
    """Return the covariance matrix of the columns of ``array_data``.

    Parameters
    ----------
    array_data : ArrayLike
        A 2-D array with one observation per row and one variable per column. This is the
        pandas orientation, the transpose of ``numpy.cov``'s default.
    int_ddof : int, optional
        Delta degrees of freedom: ``1`` for the sample covariance, ``0`` for the population one.

    Returns
    -------
    NDArray[np.float64]
        The symmetric ``(p, p)`` matrix ``X_c' X_c / (n - int_ddof)`` of mean-centred columns.

    Raises
    ------
    ValueError
        If the data is not a finite 2-D array of at least two rows, or ``n <= int_ddof``.
    """
    array_scaled, array_exponents = _scaled_covariance(
        _as_observations(array_data), int_ddof=int_ddof
    )
    return np.ldexp(array_scaled, array_exponents[:, None] + array_exponents)


@type_checker
def correlation_matrix(array_data: ArrayLike) -> NDArray[np.float64]:
    """Return the Pearson correlation matrix of the columns of ``array_data``.

    Parameters
    ----------
    array_data : ArrayLike
        A 2-D array with one observation per row and one variable per column.

    Returns
    -------
    NDArray[np.float64]
        The symmetric ``(p, p)`` matrix with a unit diagonal, entries clipped to ``[-1, 1]``.

    Raises
    ------
    ValueError
        If the data is not a finite 2-D array of at least two rows, or a column is constant.
    """
    array_observations = _as_observations(array_data)
    if (array_observations == array_observations[0]).all(axis=0).any():
        raise ValueError("correlation is undefined for a constant column")
    array_cov = _scaled_covariance(array_observations, int_ddof=1)[0]
    array_std = np.sqrt(np.diag(array_cov))
    array_corr = np.clip(array_cov / np.outer(array_std, array_std), -1.0, 1.0)
    np.fill_diagonal(array_corr, 1.0)
    return array_corr


@type_checker
def covariance(array_x: ArrayLike, *, array_y: ArrayLike, int_ddof: int = 1) -> float:
    """Return the covariance of two series of equal length.

    Parameters
    ----------
    array_x : ArrayLike
        The first one-dimensional series.
    array_y : ArrayLike
        The second one-dimensional series, same length as ``array_x``.
    int_ddof : int, optional
        Delta degrees of freedom: ``1`` for the sample covariance, ``0`` for the population one.

    Returns
    -------
    float
        The covariance of the pair.

    Raises
    ------
    ValueError
        If the series differ in length or fail the checks of :func:`covariance_matrix`.
    """
    array_pair = _as_observations(_stack_pair(array_x, array_y=array_y))
    array_scaled, array_exponents = _scaled_covariance(array_pair, int_ddof=int_ddof)
    return float(np.ldexp(array_scaled[0, 1], array_exponents.sum(axis=0)))


@type_checker
def correlation(array_x: ArrayLike, *, array_y: ArrayLike) -> float:
    """Return the Pearson correlation coefficient of two series of equal length.

    Parameters
    ----------
    array_x : ArrayLike
        The first one-dimensional series.
    array_y : ArrayLike
        The second one-dimensional series, same length as ``array_x``.

    Returns
    -------
    float
        The coefficient, in ``[-1, 1]``.

    Raises
    ------
    ValueError
        If the series differ in length, or either is constant.
    """
    array_pair = _stack_pair(array_x, array_y=array_y)
    return float(correlation_matrix(array_pair)[0, 1])
