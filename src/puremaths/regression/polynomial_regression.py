"""Ordinary least squares on the powers of one variable."""

from fractions import Fraction
import math
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_sample
from puremaths._internal.utils.typing import TypeChecker, type_checker
from puremaths.regression._least_squares import (
    RegressionResult,
    _build_result,
    _change_basis,
    _exact,
    _round_exact,
    _Solution,
    _solve,
)


_FLOAT_AGREEMENT = 1e-8


class PolynomialRegression(metaclass=TypeChecker):
    """Least-squares polynomial ``y = b0 + b1 x + ... + bd x**d`` [1]_.

    The fit is made in ``t = (x - c) / 2**k``, which lies in ``(-1, 1)``, then converted to
    powers of ``x``.

    Parameters
    ----------
    int_degree : int
        The degree ``d``, at least 1.

    Raises
    ------
    ValueError
        If ``int_degree`` is below 1.

    References
    ----------
    .. [1] WIKIPEDIA. *Ordinary least squares*, sections "Matrix/vector formulation" and
       "Estimation". https://en.wikipedia.org/wiki/Ordinary_least_squares
    """

    def __init__(self, *, int_degree: int) -> None:
        """Store the degree; nothing is fitted yet.

        Parameters
        ----------
        int_degree : int
            The degree, at least 1.

        Raises
        ------
        ValueError
            If ``int_degree`` is below 1.
        """
        if int_degree < 1:
            raise ValueError("int_degree must be at least 1")
        self._int_degree = int_degree
        self._tuple_fitted: (
            tuple[RegressionResult, NDArray[np.float64], float, int, int] | None
        ) = None

    @property
    def result(self) -> RegressionResult:
        """The last fit.

        Returns
        -------
        RegressionResult
            Coefficients of ``x**0 ... x**d``, their standard errors, residuals, degrees of
            freedom and R squared.

        Raises
        ------
        RuntimeError
            If ``fit`` has not succeeded yet.
        """
        return self._fitted()[0]

    def fit(self, array_x: ArrayLike, *, array_y: ArrayLike) -> Self:
        """Fit the polynomial.

        Parameters
        ----------
        array_x : ArrayLike
            The variable, one-dimensional, with at least ``int_degree + 1`` distinct values.
        array_y : ArrayLike
            The observations, same length.

        Returns
        -------
        Self
            This model, fitted.

        Raises
        ------
        ValueError
            If the inputs are invalid, have too few distinct values, or lie so far from zero
            relative to their spread that the coefficients of the powers of ``x`` do not
            reproduce the fit: subtract a constant near the mean from ``x`` first.
        ArithmeticError
            If a coefficient, standard error or residual is not representable in ``float64``.
        """
        arr_x = as_sample(array_x)
        arr_y = as_sample(array_y)
        _require_distinct(arr_x, int_needed=self._int_degree + 1)
        float_center, int_scale = _locate(arr_x)
        arr_t = np.ldexp(arr_x - float_center, -int_scale)
        arr_design = np.column_stack([arr_t**k for k in range(1, self._int_degree + 1)])
        cls_solution = _solve(arr_design, arr_y=arr_y, bool_intercept=True)
        cls_result = _to_powers_of_x(
            cls_solution,
            arr_y=arr_y,
            float_shift=-math.ldexp(float_center, -int_scale),
            int_scale=int_scale,
        )
        _require_agreement(cls_result, arr_x=arr_x, arr_y=arr_y)
        self._tuple_fitted = (
            cls_result,
            np.ldexp(cls_solution.arr_params, -cls_solution.arr_shift),
            float_center,
            int_scale,
            cls_solution.int_y,
        )
        return self

    def predict(self, array_x: ArrayLike) -> NDArray[np.float64]:
        """Return the polynomial at new points, evaluated in the fitting variable.

        Parameters
        ----------
        array_x : ArrayLike
            The points, one-dimensional.

        Returns
        -------
        NDArray[np.float64]
            One prediction per point. A point whose intermediate values overflow is redone in
            exact rational arithmetic.

        Raises
        ------
        RuntimeError
            If ``fit`` has not succeeded yet.
        ValueError
            If the input is empty, not one-dimensional or not finite.
        ArithmeticError
            If a prediction overflows ``float64``.
        """
        _, arr_working, float_center, int_scale, int_y = self._fitted()
        arr_x = as_sample(array_x)
        with np.errstate(over="ignore", invalid="ignore"):
            arr_t = np.ldexp(arr_x - float_center, -int_scale)
            arr_value = np.ldexp(_horner(arr_working, arr_x=arr_t), int_y)
        arr_over = ~np.isfinite(arr_value)
        arr_value[arr_over] = [
            _exact_horner(
                arr_working,
                cls_t=(_exact(float_x, int_exponent=0) - _exact(float_center, int_exponent=0))
                * _exact(1.0, int_exponent=-int_scale),
                int_y=int_y,
            )
            for float_x in arr_x[arr_over]
        ]
        return arr_value

    def _fitted(self) -> tuple[RegressionResult, NDArray[np.float64], float, int, int]:
        """Return the fitted state, refusing an unfitted model."""
        if self._tuple_fitted is None:
            raise RuntimeError("call fit before reading the model")
        return self._tuple_fitted


@type_checker
def _require_distinct(arr_x: NDArray[np.float64], *, int_needed: int) -> None:
    """Refuse too few distinct points to determine the polynomial."""
    if len(set(arr_x.tolist())) < int_needed:
        raise ValueError(f"rank-deficient design: need at least {int_needed} distinct values")


@type_checker
def _locate(arr_x: NDArray[np.float64]) -> tuple[float, int]:
    """Return the midrange ``c`` and ``k`` with every ``|x - c| <= 2**k``, without overflow."""
    float_low = float(arr_x.min(axis=0))
    float_high = float(arr_x.max(axis=0))
    float_center = float_low / 2.0 + float_high / 2.0
    return float_center, math.frexp(float_high / 2.0 - float_low / 2.0)[1]


@type_checker
def _horner(
    arr_coefficients: NDArray[np.float64], *, arr_x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Evaluate the polynomial with coefficients in increasing powers."""
    arr_value = np.zeros_like(arr_x)
    for float_coefficient in arr_coefficients[::-1]:
        arr_value = arr_value * arr_x + float_coefficient
    return arr_value


@type_checker
def _exact_horner(arr_coefficients: NDArray[np.float64], *, cls_t: Fraction, int_y: int) -> float:
    """Return ``2**int_y`` times the polynomial at ``t`` in exact arithmetic, rounded once."""
    cls_value = Fraction(0)
    for float_coefficient in arr_coefficients[::-1]:
        cls_value = cls_value * cls_t + _exact(float_coefficient, int_exponent=0)
    return _round_exact(cls_value * _exact(1.0, int_exponent=int_y))


@type_checker
def _to_powers_of_x(
    cls_solution: _Solution, *, arr_y: NDArray[np.float64], float_shift: float, int_scale: int
) -> RegressionResult:
    """Convert from powers of ``t = x * 2**-k + shift`` to powers of ``x``.

    The coefficient of ``x**i`` is ``2**(-k i) * sum_j C(j, i) shift**(j - i) c_j``.
    """
    int_size = cls_solution.arr_params.size
    with np.errstate(over="ignore"):
        arr_powers = np.asarray(float_shift) ** np.arange(int_size)
    arr_transform = np.array(
        [
            [math.comb(j, i) * arr_powers[max(j - i, 0)] for j in range(int_size)]
            for i in range(int_size)
        ]
    )
    arr_params = np.ldexp(cls_solution.arr_params, -cls_solution.arr_shift)
    arr_root = np.ldexp(cls_solution.arr_root, -cls_solution.arr_shift[:, None])
    return _build_result(
        cls_solution,
        arr_y=arr_y,
        arr_params=_change_basis(arr_transform, arr_values=arr_params[:, None])[:, 0],
        arr_root=_change_basis(arr_transform, arr_values=arr_root),
        arr_exponents=cls_solution.int_y - int_scale * np.arange(int_size, dtype=np.int64),
    )


@type_checker
def _require_agreement(
    cls_result: RegressionResult, *, arr_x: NDArray[np.float64], arr_y: NDArray[np.float64]
) -> None:
    """Refuse coefficients of ``x`` whose polynomial does not reproduce the fitted values.

    The allowance is a fraction of the spread of ``y``, plus the rounding of its magnitude.
    """
    float_spread = _FLOAT_AGREEMENT * arr_y.max(axis=0) - _FLOAT_AGREEMENT * arr_y.min(axis=0)
    float_rounding = 8.0 * np.finfo(np.float64).eps * np.abs(arr_y).max(axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        arr_value = _horner(cls_result.arr_coefficients, arr_x=arr_x)
        arr_error = np.abs(arr_value - (arr_y - cls_result.arr_residuals))
    if not (arr_error <= float_spread + float_rounding).all():
        raise ValueError(
            "the coefficients of the powers of x lose too many digits here: subtract a "
            "constant near the mean from x first"
        )
