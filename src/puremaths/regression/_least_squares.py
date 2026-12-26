"""Least squares by Householder QR with column scaling, shared by the regression models.

The normal equations are not formed: they square the condition number. Each column is divided
by a power of two (exact), shifted by its first value and centred when there is an intercept,
then factored with column pivoting [1]_.

shortcut: a private QR; share it with ``linear_algebra`` and ``numerical`` in puremaths#90.

References
----------
.. [1] WIKIPEDIA. *QR decomposition*, sections "Using Householder reflections" and "Column
   pivoting". https://en.wikipedia.org/wiki/QR_decomposition
"""

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np
from numpy.typing import NDArray

from puremaths._internal.utils.typing import TypeChecker, type_checker
from puremaths.linear_algebra.core import matrix_multiply
from puremaths.metrics.regression_metrics import r_squared


@dataclass(frozen=True, eq=False)
class RegressionResult(metaclass=TypeChecker):
    """What a least-squares fit returns.

    Parameters
    ----------
    arr_coefficients : NDArray[np.float64]
        The fitted parameters, the intercept first when the model has one.
    arr_standard_errors : NDArray[np.float64] | None
        Their standard errors, in the same order; ``None`` without degrees of freedom.
    arr_residuals : NDArray[np.float64]
        Observed minus fitted, one per observation.
    int_degrees_of_freedom : int
        Observations minus parameters.
    float_r_squared : float | None
        The coefficient of determination; ``None`` for constant observations.
    """

    arr_coefficients: NDArray[np.float64]
    arr_standard_errors: NDArray[np.float64] | None
    arr_residuals: NDArray[np.float64]
    int_degrees_of_freedom: int
    float_r_squared: float | None


@dataclass(frozen=True, eq=False)
class _Solution(metaclass=TypeChecker):
    """A fit in working units.

    Parameter ``j`` in data units is ``arr_params[j] * 2**(int_y - arr_shift[j])``, and the
    covariance of ``arr_params`` is ``s**2 G G'`` with ``G = arr_root``.

    Parameters
    ----------
    arr_params : NDArray[np.float64]
        The fitted parameters in working units.
    arr_root : NDArray[np.float64]
        The square root ``G`` of their unscaled covariance.
    arr_shift : NDArray[np.int64]
        The power of two dividing each column.
    int_y : int
        The power of two dividing the observations.
    arr_observed : NDArray[np.float64]
        The observations in working units, centred when there is an intercept.
    arr_residuals : NDArray[np.float64]
        The residuals in working units.
    arr_first : NDArray[np.int64]
        The power of two dividing ``arr_origin`` and ``arr_rest``.
    arr_origin : NDArray[np.float64]
        The first row in units of ``2**arr_first``, zero without an intercept.
    arr_rest : NDArray[np.float64]
        The column means about ``arr_origin``, kept apart so that no digits are lost. In data
        units this offset can exceed ``float64``.
    float_origin : float
        The first observation in units of ``2**int_y``, zero without an intercept.
    float_rest : float
        The mean observation about ``float_origin``.
    """

    arr_params: NDArray[np.float64]
    arr_root: NDArray[np.float64]
    arr_shift: NDArray[np.int64]
    int_y: int
    arr_observed: NDArray[np.float64]
    arr_residuals: NDArray[np.float64]
    arr_first: NDArray[np.int64]
    arr_origin: NDArray[np.float64]
    arr_rest: NDArray[np.float64]
    float_origin: float
    float_rest: float


@type_checker
def _rescale(
    arr_values: NDArray[np.float64],
    *,
    arr_exponents: NDArray[np.int64] | int,
    float_floor: float,
) -> NDArray[np.float64]:
    """Return ``arr_values * 2**arr_exponents``, refusing what ``float64`` cannot hold.

    A value no larger than ``float_floor`` in working units is rounding noise: it may be rounded
    or become zero.
    """
    with np.errstate(over="ignore"):
        arr_result = np.ldexp(arr_values, arr_exponents)
    arr_exact = np.ldexp(arr_result, np.negative(arr_exponents)) == arr_values
    if not (arr_exact | (np.abs(arr_values) <= float_floor)).all():
        raise ArithmeticError("a result is not representable in float64")
    return _require_finite(arr_result)


@type_checker
def _require_finite(arr_values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``arr_values``, refusing an overflow."""
    if not np.isfinite(arr_values).all():
        raise ArithmeticError("a result is not representable in float64")
    return arr_values


@type_checker
def _scale_estimate(
    arr_values: NDArray[np.float64], *, arr_exponents: NDArray[np.int64] | int
) -> NDArray[np.float64]:
    """Return ``arr_values * 2**arr_exponents`` for quantities that already carry rounding.

    Overflow and a value flushed to zero are refused; a subnormal result may be rounded.
    """
    with np.errstate(over="ignore"):
        arr_result = np.ldexp(arr_values, arr_exponents)
    if not np.array_equal(arr_result == 0.0, arr_values == 0.0):
        raise ArithmeticError("a result is not representable in float64")
    return _require_finite(arr_result)


@type_checker
def _exact(float_value: float, *, int_exponent: int) -> Fraction:
    """Return ``float_value * 2**int_exponent`` as an exact rational, which never overflows."""
    return Fraction(float(float_value)) * Fraction(2) ** int(int_exponent)


@type_checker
def _round_exact(cls_value: Fraction) -> float:
    """Return the nearest ``float64``, refusing a value beyond its range."""
    try:
        return float(cls_value)
    except OverflowError as cls_error:
        raise ArithmeticError("a result is not representable in float64") from cls_error


@type_checker
def _exponents(arr_values: NDArray[np.float64]) -> NDArray[np.int64]:
    """Return, per column, ``e`` with the largest ``|value| * 2**-e`` in ``[0.5, 1)``."""
    return np.asarray(np.frexp(np.abs(arr_values).max(axis=0))[1], dtype=np.int64)


@type_checker
def _equilibrate(
    arr_design: NDArray[np.float64], *, bool_intercept: bool
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Scale and centre the columns.

    Returns the columns, their shifts, the first power of two, the first row and the means about
    it (both in units of that power), and the rounding level of each column: the factor
    ``max|x| / max|x - mean|`` by which an offset magnifies the rounding already in the data, or 1
    without an intercept.
    """
    arr_first = _exponents(arr_design)
    arr_scaled = np.ldexp(arr_design, -arr_first)
    arr_origin = arr_scaled[0] * bool_intercept
    arr_shifted = arr_scaled - arr_origin
    arr_mean = arr_shifted.sum(axis=0) / arr_design.shape[0] * bool_intercept
    arr_centred = arr_shifted - arr_mean
    arr_spread = np.abs(arr_centred).max(axis=0)
    arr_ratio = np.abs(arr_scaled).max(axis=0) / np.where(arr_spread > 0.0, arr_spread, np.inf)
    arr_second = _exponents(arr_centred)
    return (
        np.ldexp(arr_centred, -arr_second),
        arr_first + arr_second,
        arr_first,
        arr_origin,
        arr_mean,
        np.where(bool_intercept, np.maximum(arr_ratio, 1.0), 1.0),
    )


@type_checker
def _pivot(arr_work: NDArray[np.float64], *, arr_order: NDArray[np.int64], int_k: int) -> float:
    """Bring the column with the largest remaining norm to position ``k``; return the norm."""
    arr_norms = np.sqrt((arr_work[int_k:, int_k:] ** 2).sum(axis=0))
    int_best = int_k + int(np.argmax(arr_norms))
    arr_work[:, [int_k, int_best]] = arr_work[:, [int_best, int_k]]
    arr_order[[int_k, int_best]] = arr_order[[int_best, int_k]]
    return float(arr_norms[int_best - int_k])


@type_checker
def _reflect(
    arr_work: NDArray[np.float64], *, float_norm: float, int_k: int
) -> NDArray[np.float64]:
    """Zero column ``k`` below the diagonal in place and return the unit Householder vector."""
    arr_vector = arr_work[int_k:, int_k].copy()
    arr_vector[0] += math.copysign(float_norm, arr_vector[0])
    arr_vector /= math.sqrt(float((arr_vector * arr_vector).sum()))
    arr_block = arr_work[int_k:, int_k:]
    arr_block -= 2.0 * arr_vector[:, None] * (arr_vector[:, None] * arr_block).sum(axis=0)
    return arr_vector


@type_checker
def _require_rank(float_norm: float, *, float_tolerance: float) -> None:
    """Refuse a remaining column that is zero to within its rounding."""
    if float_norm <= float_tolerance:
        raise ValueError(
            "rank-deficient design: a column is constant or a combination of the others, "
            "to within float64 rounding"
        )


@type_checker
def _weigh_rounding(
    arr_design: NDArray[np.float64], *, arr_level: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return, per column, the norm that rounding alone could give it.

    The first term is the rounding in the data, magnified by the column's offset; the second is
    the rounding of the factorisation.
    """
    int_n = arr_design.shape[0]
    arr_norms = np.sqrt((arr_design**2).sum(axis=0))
    return float(np.finfo(np.float64).eps) * (
        math.sqrt(int_n) * arr_level + max(arr_design.shape) * arr_norms
    )


@type_checker
def _bound_noise(
    arr_work: NDArray[np.float64],
    *,
    arr_weight: NDArray[np.float64],
    arr_order: NDArray[np.int64],
    int_k: int,
) -> float:
    """Return the rounding left in column ``k`` after the earlier ones are taken out of it.

    Only the columns it is made of count, each by its share in the combination.
    """
    arr_share = _back_substitute(
        arr_work[:int_k, :int_k], arr_right=arr_work[:int_k, int_k : int_k + 1]
    )[:, 0]
    float_earlier = float((np.abs(arr_share) * arr_weight[arr_order[:int_k]]).sum(axis=0))
    return float(arr_weight[arr_order[int_k]]) + float_earlier


@type_checker
def _factor(
    arr_design: NDArray[np.float64], *, arr_level: NDArray[np.float64]
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]], NDArray[np.int64]]:
    """Return ``R``, the Householder vectors and the column order of ``X P = Q R``."""
    arr_work = arr_design.copy()
    int_p = arr_work.shape[1]
    arr_order = np.arange(int_p, dtype=np.int64)
    arr_weight = _weigh_rounding(arr_design, arr_level=arr_level)
    list_vectors = []
    for int_k in range(int_p):
        float_norm = _pivot(arr_work, arr_order=arr_order, int_k=int_k)
        float_noise = _bound_noise(
            arr_work, arr_weight=arr_weight, arr_order=arr_order, int_k=int_k
        )
        _require_rank(float_norm, float_tolerance=float_noise)
        list_vectors.append(_reflect(arr_work, float_norm=float_norm, int_k=int_k))
    return arr_work[:int_p], list_vectors, arr_order


@type_checker
def _apply_transpose(
    list_vectors: list[NDArray[np.float64]], *, arr_values: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the first ``p`` entries of ``Q' y``."""
    arr_out = arr_values.copy()
    for int_k, arr_vector in enumerate(list_vectors):
        arr_out[int_k:] -= 2.0 * arr_vector * (arr_vector * arr_out[int_k:]).sum()
    return arr_out[: len(list_vectors)]


@type_checker
def _back_substitute(
    arr_upper: NDArray[np.float64], *, arr_right: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Solve ``R Z = B`` for upper-triangular ``R`` and a two-dimensional ``B``."""
    arr_out = arr_right.copy()
    for int_k in range(arr_upper.shape[0] - 1, -1, -1):
        arr_solved = (arr_upper[int_k, int_k + 1 :][:, None] * arr_out[int_k + 1 :]).sum(axis=0)
        arr_out[int_k] = (arr_out[int_k] - arr_solved) / arr_upper[int_k, int_k]
    return arr_out


@type_checker
def _solve_centred(
    arr_design: NDArray[np.float64],
    *,
    arr_observed: NDArray[np.float64],
    arr_level: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the coefficients, the root ``P R^-1`` of the covariance, and the residuals.

    One step of iterative refinement on the residuals removes most of the rounding of the first
    solve.
    """
    arr_upper, list_vectors, arr_order = _factor(arr_design, arr_level=arr_level)
    int_p = arr_design.shape[1]
    arr_inverse = np.argsort(arr_order)
    arr_root = _back_substitute(arr_upper, arr_right=np.eye(int_p))[arr_inverse]
    arr_coefficients = np.zeros(int_p)
    arr_residuals = arr_observed
    for _ in range(2):
        arr_projected = _apply_transpose(list_vectors, arr_values=arr_residuals)
        arr_step = _back_substitute(arr_upper, arr_right=arr_projected[:, None])[arr_inverse, 0]
        arr_coefficients += arr_step
        arr_residuals = arr_observed - (arr_design * arr_coefficients).sum(axis=1)
    return arr_coefficients, arr_root, arr_residuals


@type_checker
def _add_intercept(
    arr_coefficients: NDArray[np.float64],
    *,
    arr_root: NDArray[np.float64],
    arr_means: NDArray[np.float64],
    float_mean: float,
    int_n: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Prepend the intercept ``mean(y) - means . b`` to the coefficients and the root."""
    float_intercept = float_mean - float((arr_means * arr_coefficients).sum())
    arr_top = np.concatenate(
        ([1.0 / math.sqrt(int_n)], -(arr_means[:, None] * arr_root).sum(axis=0))
    )
    arr_below = np.column_stack((np.zeros(arr_coefficients.size), arr_root))
    return (
        np.concatenate(([float_intercept], arr_coefficients)),
        np.vstack((arr_top, arr_below)),
    )


@type_checker
def _require_shape(arr_design: NDArray[np.float64], *, int_n: int, int_parameters: int) -> None:
    """Refuse a design that cannot determine its parameters."""
    if arr_design.shape[0] != int_n or int_n < int_parameters:
        raise ValueError("need one observation per row and no more parameters than rows")


@type_checker
def _centre_target(
    arr_y: NDArray[np.float64], *, bool_intercept: bool
) -> tuple[NDArray[np.float64], float, float, int]:
    """Return the scaled observations about their mean, its two parts, and the exponent."""
    int_y = int(_exponents(arr_y))
    arr_target = np.ldexp(arr_y, -int_y)
    float_origin = float(arr_target[0]) * bool_intercept
    arr_shifted = arr_target - float_origin
    float_offset = float(arr_shifted.sum(axis=0)) / arr_y.size * bool_intercept
    return arr_shifted - float_offset, float_origin, float_offset, int_y


@type_checker
def _solve(
    arr_design: NDArray[np.float64], *, arr_y: NDArray[np.float64], bool_intercept: bool
) -> _Solution:
    """Fit ``y`` on the columns of ``arr_design``, a finite non-empty 2-D array."""
    int_n = arr_y.size
    _require_shape(arr_design, int_n=int_n, int_parameters=arr_design.shape[1] + bool_intercept)
    arr_scaled, arr_shift, arr_first, arr_origin, arr_rest, arr_level = _equilibrate(
        arr_design, bool_intercept=bool_intercept
    )
    arr_observed, float_origin, float_offset, int_y = _centre_target(
        arr_y, bool_intercept=bool_intercept
    )
    arr_params, arr_root, arr_residuals = _solve_centred(
        arr_scaled, arr_observed=arr_observed, arr_level=arr_level
    )
    if bool_intercept:
        arr_params, arr_root = _add_intercept(
            arr_params,
            arr_root=arr_root,
            arr_means=np.ldexp(arr_origin + arr_rest, arr_first - arr_shift),
            float_mean=float_origin + float_offset,
            int_n=int_n,
        )
        arr_shift = np.concatenate((np.zeros(1, dtype=np.int64), arr_shift))
    return _Solution(
        arr_params=arr_params,
        arr_root=arr_root,
        arr_shift=arr_shift,
        int_y=int_y,
        arr_observed=arr_observed,
        arr_residuals=arr_residuals,
        arr_first=arr_first,
        arr_origin=arr_origin,
        arr_rest=arr_rest,
        float_origin=float_origin,
        float_rest=float_offset,
    )


@type_checker
def _score(cls_solution: _Solution, *, arr_y: NDArray[np.float64]) -> float | None:
    """Return R squared from the working values, which shift and scale leave unchanged."""
    if (arr_y == arr_y[0]).all():
        return None
    arr_observed = cls_solution.arr_observed
    return r_squared(arr_observed, array_y_predicted=arr_observed - cls_solution.arr_residuals)


@type_checker
def _standard_errors(
    cls_solution: _Solution, *, arr_root: NDArray[np.float64], arr_exponents: NDArray[np.int64]
) -> NDArray[np.float64] | None:
    """Return ``s * ||root row||`` in data units, or ``None`` without degrees of freedom.

    The residuals are divided by a power of two before being squared, so tiny ones do not
    become zero.
    """
    int_dof = cls_solution.arr_residuals.size - arr_root.shape[0]
    if int_dof == 0:
        return None
    int_residual = int(_exponents(cls_solution.arr_residuals))
    arr_unit = np.ldexp(cls_solution.arr_residuals, -int_residual)
    float_variance = float((arr_unit**2).sum(axis=0)) / int_dof
    return _scale_estimate(
        math.sqrt(float_variance) * np.sqrt((arr_root**2).sum(axis=1)),
        arr_exponents=arr_exponents + int_residual,
    )


@type_checker
def _build_result(
    cls_solution: _Solution,
    *,
    arr_y: NDArray[np.float64],
    arr_params: NDArray[np.float64],
    arr_root: NDArray[np.float64],
    arr_exponents: NDArray[np.int64],
) -> RegressionResult:
    """Return the result for the parameters ``arr_params * 2**arr_exponents``.

    ``arr_params`` and ``arr_root`` are in working units, in the basis the caller reports.
    """
    float_floor = max(cls_solution.arr_residuals.size, arr_params.size) * float(
        np.finfo(np.float64).eps
    )
    with np.errstate(over="ignore"):
        arr_residuals = np.ldexp(cls_solution.arr_residuals, cls_solution.int_y)
    return RegressionResult(
        arr_coefficients=_rescale(
            arr_params, arr_exponents=arr_exponents, float_floor=float_floor
        ),
        arr_standard_errors=_standard_errors(
            cls_solution, arr_root=arr_root, arr_exponents=arr_exponents
        ),
        arr_residuals=_require_finite(arr_residuals),
        int_degrees_of_freedom=cls_solution.arr_residuals.size - arr_params.size,
        float_r_squared=_score(cls_solution, arr_y=arr_y),
    )


@type_checker
def _change_basis(
    arr_transform: NDArray[np.float64], *, arr_values: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return ``T M`` for a change of parameter basis."""
    return matrix_multiply(arr_transform, arr_right=arr_values)
