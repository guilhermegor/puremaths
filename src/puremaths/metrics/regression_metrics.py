"""Scores of a regression fit and information criteria for model selection."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_sample
from puremaths._internal.utils.typing import type_checker


@type_checker
def _as_pair(
    array_y: ArrayLike, *, array_y_predicted: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the two inputs as finite one-dimensional samples of one length."""
    arr_observed = as_sample(array_y)
    arr_predicted = as_sample(array_y_predicted)
    if arr_observed.shape != arr_predicted.shape:
        raise ValueError("the observed and predicted values must have the same length")
    return arr_observed, arr_predicted


@type_checker
def _compute_residuals(array_y: ArrayLike, *, array_y_predicted: ArrayLike) -> NDArray[np.float64]:
    """Return ``array_y - array_y_predicted``, refusing a difference that overflows."""
    arr_observed, arr_predicted = _as_pair(array_y, array_y_predicted=array_y_predicted)
    with np.errstate(over="ignore"):
        arr_residuals = arr_observed - arr_predicted
    if not np.isfinite(arr_residuals).all():
        raise ArithmeticError("a residual is not representable in float64")
    return arr_residuals


@type_checker
def _split_exponent(arr_values: NDArray[np.float64]) -> tuple[NDArray[np.float64], int]:
    """Return ``(v, e)`` with ``arr_values = v * 2**e`` and every ``|v|`` at most 1."""
    int_exponent = int(np.frexp(np.abs(arr_values).max())[1])
    return np.ldexp(arr_values, -int_exponent), int_exponent


@type_checker
def _sum_squares(arr_values: NDArray[np.float64]) -> tuple[float, int]:
    """Return ``(s, e)`` with the sum of squares equal to ``s * 4**e``, without overflow."""
    arr_scaled, int_exponent = _split_exponent(arr_values)
    return float((arr_scaled * arr_scaled).sum()), int_exponent


@type_checker
def _restore_scale(float_value: float, *, int_exponent: int) -> float:
    """Return ``float_value * 2**int_exponent``, refusing a product ``float64`` cannot hold.

    Scaling back gives ``float_value`` again unless the product overflowed, vanished or lost
    bits as a subnormal. An exact subnormal passes.
    """
    with np.errstate(over="ignore"):
        float_result = float(np.ldexp(float_value, int_exponent))
    if float(np.ldexp(float_result, -int_exponent)) != float_value:
        raise ArithmeticError("the result is not representable in float64")
    return float_result


@type_checker
def _require_finite(float_result: float) -> float:
    """Return ``float_result``, refusing a value that overflowed ``float64``."""
    if not math.isfinite(float_result):
        raise ArithmeticError("the result is not representable in float64")
    return float_result


@type_checker
def _sum_squared_deviations(arr_observed: NDArray[np.float64]) -> tuple[float, int]:
    """Return ``(s, e)`` with the total sum of squares of the values equal to ``s * 4**e``.

    The values are scaled by a power of two and shifted by the first one before the mean is
    taken, so a large offset does not round the spread away.
    """
    if (arr_observed == arr_observed[0]).all():
        raise ValueError("R squared is undefined for constant observations")
    arr_shifted, int_offset = _split_exponent(arr_observed)
    arr_shifted -= arr_shifted[0]
    float_total, int_exponent = _sum_squares(arr_shifted - arr_shifted.sum() / arr_shifted.size)
    return float_total, int_exponent + int_offset


@type_checker
def mean_squared_error(array_y: ArrayLike, *, array_y_predicted: ArrayLike) -> float:
    r"""Return the mean of the squared residuals [1]_.

    Parameters
    ----------
    array_y : ArrayLike
        The observed values, one-dimensional.
    array_y_predicted : ArrayLike
        The predicted values, same length as ``array_y``.

    Returns
    -------
    float
        :math:`\frac{1}{n}\sum_i (y_i - \hat y_i)^2`, zero for a perfect fit.

    Raises
    ------
    ValueError
        If an input is empty, not one-dimensional or not finite, or the lengths differ.
    ArithmeticError
        If the result, or a residual, overflows ``float64``, or the result is below the normal
        range and cannot be held exactly.

    References
    ----------
    .. [1] WIKIPEDIA. *Mean squared error*, section "Definition and basic properties".
       https://en.wikipedia.org/wiki/Mean_squared_error
    """
    arr_residuals = _compute_residuals(array_y, array_y_predicted=array_y_predicted)
    float_sum, int_exponent = _sum_squares(arr_residuals)
    return _restore_scale(float_sum / arr_residuals.size, int_exponent=2 * int_exponent)


@type_checker
def mean_absolute_error(array_y: ArrayLike, *, array_y_predicted: ArrayLike) -> float:
    r"""Return the mean of the absolute residuals [1]_.

    Parameters
    ----------
    array_y : ArrayLike
        The observed values, one-dimensional.
    array_y_predicted : ArrayLike
        The predicted values, same length as ``array_y``.

    Returns
    -------
    float
        :math:`\frac{1}{n}\sum_i |y_i - \hat y_i|`, zero for a perfect fit.

    Raises
    ------
    ValueError
        If an input is empty, not one-dimensional or not finite, or the lengths differ.
    ArithmeticError
        If a residual overflows ``float64``, or the result is below the normal range and cannot
        be held exactly.

    References
    ----------
    .. [1] WIKIPEDIA. *Mean absolute error*.
       https://en.wikipedia.org/wiki/Mean_absolute_error
    """
    arr_residuals = _compute_residuals(array_y, array_y_predicted=array_y_predicted)
    arr_scaled, int_exponent = _split_exponent(np.abs(arr_residuals))
    return _restore_scale(float(arr_scaled.sum()) / arr_scaled.size, int_exponent=int_exponent)


@type_checker
def r_squared(array_y: ArrayLike, *, array_y_predicted: ArrayLike) -> float:
    r"""Return the coefficient of determination :math:`R^2` [1]_.

    Parameters
    ----------
    array_y : ArrayLike
        The observed values, one-dimensional and not all equal.
    array_y_predicted : ArrayLike
        The predicted values, same length as ``array_y``.

    Returns
    -------
    float
        :math:`1 - SS_{res}/SS_{tot}`: 1 for a perfect fit, 0 for predicting the mean, and
        negative for anything worse than the mean.

    Raises
    ------
    ValueError
        If an input is empty, not one-dimensional or not finite, the lengths differ, or the
        observed values are all equal (which includes a single observation).
    ArithmeticError
        If a residual or the ratio of the two sums of squares overflows ``float64``.

    Notes
    -----
    For constant observations :math:`SS_{tot} = 0` and the ratio is undefined.
    ``sklearn.metrics.r2_score`` returns 1.0 or 0.0 there by default; this raises instead.

    References
    ----------
    .. [1] WIKIPEDIA. *Coefficient of determination*, section "Definitions".
       https://en.wikipedia.org/wiki/Coefficient_of_determination
    """
    arr_residuals = _compute_residuals(array_y, array_y_predicted=array_y_predicted)
    float_total, int_total = _sum_squared_deviations(as_sample(array_y))
    float_residual, int_residual = _sum_squares(arr_residuals)
    with np.errstate(over="ignore"):
        float_ratio = np.ldexp(float_residual / float_total, 2 * (int_residual - int_total))
    return 1.0 - _require_finite(float(float_ratio))


@type_checker
def gaussian_log_likelihood(array_y: ArrayLike, *, array_y_predicted: ArrayLike) -> float:
    r"""Return the maximized log-likelihood of a fit with i.i.d. normal errors [1]_.

    Parameters
    ----------
    array_y : ArrayLike
        The observed values, one-dimensional.
    array_y_predicted : ArrayLike
        The predicted values, same length as ``array_y``.

    Returns
    -------
    float
        :math:`-\frac{n}{2}\left(\ln 2\pi + \ln\frac{RSS}{n} + 1\right)`.

    Raises
    ------
    ValueError
        If an input is empty, not one-dimensional or not finite, the lengths differ, or the
        fit is perfect: the likelihood then grows without bound.
    ArithmeticError
        If a residual overflows ``float64``.

    Notes
    -----
    The error variance is replaced by its maximum-likelihood estimate :math:`RSS/n` [1]_.
    It is one more estimated parameter: count it in ``int_parameters`` of the criteria.

    References
    ----------
    .. [1] WIKIPEDIA. *Akaike information criterion*, section "Comparison with least squares".
       https://en.wikipedia.org/wiki/Akaike_information_criterion
    """
    arr_residuals = _compute_residuals(array_y, array_y_predicted=array_y_predicted)
    float_sum, int_exponent = _sum_squares(arr_residuals)
    if float_sum == 0.0:
        raise ValueError("the log-likelihood is unbounded for a perfect fit")
    float_log_variance = math.log(float_sum / arr_residuals.size) + 2 * int_exponent * math.log(2)
    return -0.5 * arr_residuals.size * (math.log(2 * math.pi) + float_log_variance + 1.0)


@type_checker
def _penalize_likelihood(
    float_log_likelihood: float, *, int_parameters: int, float_weight: float
) -> float:
    """Return ``float_weight * int_parameters - 2 * float_log_likelihood``, checked."""
    if not math.isfinite(float_log_likelihood) or int_parameters < 0:
        raise ValueError("need a finite log-likelihood and int_parameters >= 0")
    return _require_finite(float_weight * int_parameters - 2.0 * float_log_likelihood)


@type_checker
def akaike_information_criterion(float_log_likelihood: float, *, int_parameters: int) -> float:
    r"""Return Akaike's information criterion, :math:`2k - 2\ln\hat L` [1]_.

    Parameters
    ----------
    float_log_likelihood : float
        The maximized log-likelihood :math:`\ln\hat L`.
    int_parameters : int
        :math:`k`, the number of estimated parameters: the coefficients, the intercept and,
        for a least-squares fit, the error variance [1]_.

    Returns
    -------
    float
        The criterion; of several models of the same data, prefer the smallest.

    Raises
    ------
    ValueError
        If the log-likelihood is not finite or ``int_parameters`` is negative.
    ArithmeticError
        If the result overflows ``float64``.

    References
    ----------
    .. [1] WIKIPEDIA. *Akaike information criterion*, sections "Definition" and "Counting
       parameters". https://en.wikipedia.org/wiki/Akaike_information_criterion
    """
    return _penalize_likelihood(
        float_log_likelihood, int_parameters=int_parameters, float_weight=2.0
    )


@type_checker
def bayesian_information_criterion(
    float_log_likelihood: float, *, int_parameters: int, int_observations: int
) -> float:
    r"""Return the Bayesian (Schwarz) information criterion, :math:`k\ln n - 2\ln\hat L` [1]_.

    Parameters
    ----------
    float_log_likelihood : float
        The maximized log-likelihood :math:`\ln\hat L`.
    int_parameters : int
        :math:`k`, counted as in :func:`akaike_information_criterion`.
    int_observations : int
        :math:`n`, the number of observations.

    Returns
    -------
    float
        The criterion; of several models of the same data, prefer the smallest.

    Raises
    ------
    ValueError
        If the log-likelihood is not finite, ``int_parameters`` is negative or
        ``int_observations`` is below 1.
    ArithmeticError
        If the result overflows ``float64``.

    References
    ----------
    .. [1] WIKIPEDIA. *Bayesian information criterion*, section "Definition".
       https://en.wikipedia.org/wiki/Bayesian_information_criterion
    """
    if int_observations < 1:
        raise ValueError("int_observations must be at least 1")
    return _penalize_likelihood(
        float_log_likelihood,
        int_parameters=int_parameters,
        float_weight=math.log(int_observations),
    )
