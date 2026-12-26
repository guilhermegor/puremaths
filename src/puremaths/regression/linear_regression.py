"""Ordinary least squares on one or more features."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array, as_sample
from puremaths._internal.utils.typing import TypeChecker, type_checker
from puremaths.regression._least_squares import (
    RegressionResult,
    _build_result,
    _exact,
    _round_exact,
    _Solution,
    _solve,
)


_INT_MATRIX_NDIM = 2


class LinearRegression(metaclass=TypeChecker):
    """Ordinary least squares, ``y = X b + e`` [1]_.

    Parameters
    ----------
    bool_intercept : bool, optional
        Fit a constant term, reported as the first coefficient.

    References
    ----------
    .. [1] WIKIPEDIA. *Ordinary least squares*, sections "Matrix/vector formulation",
       "Estimation" and "Finite sample properties".
       https://en.wikipedia.org/wiki/Ordinary_least_squares
    """

    def __init__(self, *, bool_intercept: bool = True) -> None:
        """Store the model choice; nothing is fitted yet.

        Parameters
        ----------
        bool_intercept : bool, optional
            Fit a constant term.
        """
        self._bool_intercept = bool_intercept
        self._tuple_fitted: tuple[RegressionResult, NDArray[np.float64], _Solution] | None = None

    @property
    def result(self) -> RegressionResult:
        """The last fit.

        Returns
        -------
        RegressionResult
            Coefficients, standard errors, residuals, degrees of freedom and R squared.

        Raises
        ------
        RuntimeError
            If ``fit`` has not succeeded yet.
        """
        return self._fitted()[0]

    def fit(self, array_x: ArrayLike, *, array_y: ArrayLike) -> Self:
        """Fit the coefficients by Householder QR.

        Parameters
        ----------
        array_x : ArrayLike
            One row per observation and one column per feature; a 1-D input is one feature.
        array_y : ArrayLike
            The observations, one per row.

        Returns
        -------
        Self
            This model, fitted.

        Raises
        ------
        ValueError
            If the inputs are not finite or do not match, there are more parameters than
            observations, or the design is rank-deficient.
        ArithmeticError
            If a coefficient, standard error or residual is not representable in ``float64``.
        """
        arr_design = _as_design(array_x)
        arr_y = as_sample(array_y)
        cls_solution = _solve(arr_design, arr_y=arr_y, bool_intercept=self._bool_intercept)
        cls_result = _build_result(
            cls_solution,
            arr_y=arr_y,
            arr_params=cls_solution.arr_params,
            arr_root=cls_solution.arr_root,
            arr_exponents=cls_solution.int_y - cls_solution.arr_shift,
        )
        arr_slopes = cls_result.arr_coefficients[int(self._bool_intercept) :].copy()
        self._tuple_fitted = (cls_result, arr_slopes, cls_solution)
        return self

    def predict(self, array_x: ArrayLike) -> NDArray[np.float64]:
        """Return the fitted values at new features.

        Parameters
        ----------
        array_x : ArrayLike
            Features shaped like those given to ``fit``.

        Returns
        -------
        NDArray[np.float64]
            One prediction per row, computed about the training means. A row whose
            intermediate values overflow is redone in exact rational arithmetic.

        Raises
        ------
        RuntimeError
            If ``fit`` has not succeeded yet.
        ValueError
            If the input is not finite or has another number of features.
        ArithmeticError
            If a prediction overflows ``float64``.
        """
        _, arr_slopes, cls_solution = self._fitted()
        arr_design = _as_design(array_x)
        _require_width(arr_design, int_width=arr_slopes.size)
        with np.errstate(over="ignore", invalid="ignore"):
            arr_origin = np.ldexp(cls_solution.arr_origin, cls_solution.arr_first)
            arr_rest = np.ldexp(cls_solution.arr_rest, cls_solution.arr_first)
            arr_shifted = (arr_design - arr_origin) - arr_rest
            arr_predicted = np.ldexp(cls_solution.float_origin, cls_solution.int_y) + (
                np.ldexp(cls_solution.float_rest, cls_solution.int_y)
                + (arr_shifted * arr_slopes).sum(axis=1)
            )
        arr_over = ~np.isfinite(arr_predicted)
        arr_predicted[arr_over] = [
            _exact_prediction(arr_row, arr_slopes=arr_slopes, cls_solution=cls_solution)
            for arr_row in arr_design[arr_over]
        ]
        return arr_predicted

    def _fitted(self) -> tuple[RegressionResult, NDArray[np.float64], _Solution]:
        """Return the fitted state, refusing an unfitted model."""
        if self._tuple_fitted is None:
            raise RuntimeError("call fit before reading the model")
        return self._tuple_fitted


@type_checker
def _exact_prediction(
    arr_row: NDArray[np.float64], *, arr_slopes: NDArray[np.float64], cls_solution: _Solution
) -> float:
    """Return ``mean(y) + (row - means) . slopes`` in exact arithmetic, rounded once."""
    cls_mean = _exact(cls_solution.float_origin, int_exponent=cls_solution.int_y) + _exact(
        cls_solution.float_rest, int_exponent=cls_solution.int_y
    )
    return _round_exact(
        cls_mean
        + sum(
            _exact(float_slope, int_exponent=0)
            * (
                _exact(float_x, int_exponent=0)
                - _exact(float_origin, int_exponent=int_first)
                - _exact(float_rest, int_exponent=int_first)
            )
            for float_x, float_slope, float_origin, float_rest, int_first in zip(
                arr_row,
                arr_slopes,
                cls_solution.arr_origin,
                cls_solution.arr_rest,
                cls_solution.arr_first,
                strict=True,
            )
        )
    )


@type_checker
def _require_design(arr_design: NDArray[np.float64]) -> None:
    """Refuse anything but a finite, non-empty, two-dimensional design."""
    if (
        arr_design.ndim != _INT_MATRIX_NDIM
        or arr_design.size == 0
        or not np.isfinite(arr_design).all()
    ):
        raise ValueError("array_x must be a finite non-empty 1-D or 2-D array")


# type-checker-ok: as_float_array validates ArrayLike, see puremaths._internal.utils.arrays
def _as_design(array_x: ArrayLike) -> NDArray[np.float64]:
    """Return the features as a finite ``(n, p)`` array, a 1-D input being one column."""
    arr_x = as_float_array(array_x)
    arr_design = arr_x[:, None] if arr_x.ndim == 1 else arr_x
    _require_design(arr_design)
    return arr_design


@type_checker
def _require_width(arr_design: NDArray[np.float64], *, int_width: int) -> None:
    """Refuse features of another width than the fitted ones."""
    if arr_design.shape[1] != int_width:
        raise ValueError(f"expected {int_width} features per row")
