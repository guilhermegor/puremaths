r"""Matrix decompositions written by hand: Cholesky, Jacobi eigendecomposition and relatives.

Symmetric inputs are never symmetrised in silence: an asymmetry beyond ``FLOAT_SYMMETRY``
(and, for the eigendecomposition and the square root, beyond rounding of the largest entry)
raises, and below it only the lower triangle is read.

The Jacobi sweeps visit the pairs in rounds of disjoint pairs, whose rotations commute, so a
round is applied with array operations.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.typing import TypeChecker, type_checker
from puremaths.linear_algebra.core import _matrix, _square, matrix_multiply


FLOAT_SYMMETRY = 1e-10
INT_MAX_SWEEPS = 30
_LARGEST_EXPONENT = 256
_EPS = float(np.finfo(np.float64).eps)
_PROJECT_ABOVE = 1e150
_Pair = tuple[NDArray[np.intp], NDArray[np.intp]]


@dataclass(frozen=True, eq=False)
class EigenDecomposition(metaclass=TypeChecker):
    """Eigenvalues and eigenvectors of a symmetric matrix.

    Attributes
    ----------
    array_eigenvalues : NDArray[np.float64]
        Eigenvalues in ascending order.
    array_eigenvectors : NDArray[np.float64]
        Orthonormal eigenvectors in the columns, in the same order. The entry of largest
        magnitude of each column is positive (the first one on a tie).
    """

    array_eigenvalues: NDArray[np.float64]
    array_eigenvectors: NDArray[np.float64]


@type_checker
def _require(bool_ok: bool, *, str_message: str) -> None:
    """Raise ``ValueError`` with ``str_message`` unless ``bool_ok``."""
    if not bool_ok:
        raise ValueError(str_message)


@type_checker
def _symmetric(arr_matrix: ArrayLike, *, bool_floor: bool) -> NDArray[np.float64]:
    """Return the lower triangle mirrored, refusing a matrix that is not symmetric.

    The allowed difference is relative to the two entries and to the geometric mean of their
    diagonal entries, so rescaling rows and columns together does not change the verdict.
    With ``bool_floor`` a difference of rounding size beside the largest entry also passes.
    """
    arr_a = _square(arr_matrix)
    float_floor = bool_floor * 4 * arr_a.shape[0] * _EPS * float(np.max(np.abs(arr_a)))
    arr_root = np.sqrt(np.abs(np.diag(arr_a)))
    arr_scale = np.maximum(np.abs(arr_a), np.abs(arr_a.T))
    with np.errstate(over="ignore", under="ignore"):
        arr_scale = np.maximum(arr_scale, np.outer(arr_root, arr_root))
        arr_allowed = np.maximum(FLOAT_SYMMETRY * arr_scale, float_floor)
        bool_symmetric = bool(np.all(np.abs(arr_a - arr_a.T) <= arr_allowed))
    _require(bool_symmetric, str_message="arr_matrix is not symmetric")
    return np.asarray(np.tril(arr_a) + np.tril(arr_a, -1).T)


@type_checker
def _rescale(arr_a: NDArray[np.float64]) -> tuple[NDArray[np.float64], int]:
    """Return ``arr_a * 2**-e`` and ``e``, putting the largest entry just below ``2**256``.

    The scale follows the data, so the same matrix times a power of two is treated alike.
    """
    int_exponent = int(np.frexp(np.max(np.abs(arr_a), initial=0.0))[1]) - _LARGEST_EXPONENT
    with np.errstate(under="ignore"):
        arr_scaled = np.ldexp(arr_a, -int_exponent)
        bool_exact = np.array_equal(np.ldexp(arr_scaled, int_exponent), arr_a)
    if not bool_exact:
        raise ArithmeticError("the entries span more orders of magnitude than float64 holds")
    return np.asarray(arr_scaled), int_exponent


@type_checker
def _make_rounds(int_size: int) -> list[_Pair]:
    """Return every pair of indices once, grouped in rounds of disjoint pairs (round robin)."""
    int_seats = int_size + int_size % 2
    list_rounds = []
    for int_turn in range(int_seats - 1):
        arr_others = np.roll(np.arange(1, int_seats), int_turn)
        arr_order = np.concatenate([np.zeros(1, dtype=np.intp), arr_others])
        arr_first = arr_order[: int_seats // 2]
        arr_second = arr_order[int_seats // 2 :][::-1]
        arr_low = np.minimum(arr_first, arr_second)
        arr_high = np.maximum(arr_first, arr_second)
        list_rounds.append((arr_low[arr_high < int_size], arr_high[arr_high < int_size]))
    return list_rounds


@type_checker
def _sweep_outcomes(
    arr_work: NDArray[np.float64],
    *,
    fn_round: Callable[[_Pair], None],
    list_rounds: list[_Pair],
) -> Iterator[bool]:
    """Sweep again and again, telling after each sweep whether it left the matrix as it was."""
    for _ in range(INT_MAX_SWEEPS):
        arr_before = arr_work.copy()
        list(map(fn_round, list_rounds))
        yield np.array_equal(arr_work, arr_before)


@type_checker
def _sweep_until_still(
    arr_work: NDArray[np.float64], *, fn_round: Callable[[_Pair], None]
) -> None:
    """Sweep until a whole sweep rotates nothing."""
    list_rounds = _make_rounds(arr_work.shape[1])
    if not any(_sweep_outcomes(arr_work, fn_round=fn_round, list_rounds=list_rounds)):
        raise RuntimeError(f"Jacobi did not converge in {INT_MAX_SWEEPS} sweeps")


@type_checker
def _rotate_columns(
    arr_columns: NDArray[np.float64], *, tuple_pair: _Pair, arr_tangent: NDArray[np.float64]
) -> None:
    """Rotate each pair of columns by its tangent, in place; a zero tangent changes nothing."""
    arr_p, arr_q = tuple_pair
    arr_cos = 1.0 / np.hypot(1.0, arr_tangent)
    arr_sin = arr_cos * arr_tangent
    arr_first, arr_second = arr_columns[:, arr_p], arr_columns[:, arr_q]
    arr_columns[:, arr_p] = arr_cos * arr_first - arr_sin * arr_second
    arr_columns[:, arr_q] = arr_sin * arr_first + arr_cos * arr_second


@type_checker
def _small_tangents(arr_zeta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the smaller root of ``t**2 + 2 zeta t - 1 = 0`` for each ``zeta``."""
    return np.asarray(np.copysign(1.0, arr_zeta) / (np.abs(arr_zeta) + np.hypot(1.0, arr_zeta)))


@type_checker
def _annihilate_round(
    arr_a: NDArray[np.float64],
    *,
    arr_v: NDArray[np.float64],
    tuple_pair: _Pair,
    float_floor: float,
) -> None:
    """Zero every non-negligible ``a[p, q]`` of a round by two-sided rotations."""
    arr_p, arr_q = tuple_pair
    arr_pq = arr_a[arr_p, arr_q]
    arr_pp, arr_qq = arr_a[arr_p, arr_p], arr_a[arr_q, arr_q]
    arr_local = np.sqrt(np.abs(arr_pp)) * np.sqrt(np.abs(arr_qq))
    arr_active = np.abs(arr_pq) > _EPS * np.maximum(arr_local, float_floor)
    arr_zeta = (arr_qq - arr_pp) / (2.0 * np.where(arr_active, arr_pq, 1.0))
    arr_tangent = np.where(arr_active, _small_tangents(arr_zeta), 0.0)
    _rotate_columns(arr_a, tuple_pair=tuple_pair, arr_tangent=arr_tangent)
    _rotate_columns(arr_a.T, tuple_pair=tuple_pair, arr_tangent=arr_tangent)
    _rotate_columns(arr_v, tuple_pair=tuple_pair, arr_tangent=arr_tangent)
    arr_a[arr_p, arr_q] = arr_a[arr_q, arr_p] = np.where(arr_active, 0.0, arr_pq)
    arr_a[arr_p, arr_p] = arr_pp - arr_tangent * arr_pq
    arr_a[arr_q, arr_q] = arr_qq + arr_tangent * arr_pq


@type_checker
def _jacobi(arr_a: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the eigenvalues and eigenvectors of a symmetric matrix, unordered."""
    arr_work, int_exponent = _rescale(arr_a)
    arr_v = np.eye(arr_a.shape[0])
    float_floor = _EPS * float(np.max(np.abs(arr_work)))
    with np.errstate(under="ignore"):
        _sweep_until_still(
            arr_work,
            fn_round=lambda pair: _annihilate_round(
                arr_work, arr_v=arr_v, tuple_pair=pair, float_floor=float_floor
            ),
        )
    with np.errstate(over="ignore", under="ignore"):
        arr_values = np.ldexp(np.diag(arr_work), int_exponent)
    if not np.all(np.isfinite(arr_values)):
        raise OverflowError("an eigenvalue exceeds the float64 range")
    return np.asarray(arr_values), arr_v


@type_checker
def symmetric_eigendecomposition(arr_matrix: ArrayLike) -> EigenDecomposition:
    r"""Return :math:`A = V \Lambda V^T` of a symmetric matrix by cyclic Jacobi rotations [1]_.

    Parameters
    ----------
    arr_matrix : ArrayLike
        Symmetric ``n x n`` matrix.

    Returns
    -------
    EigenDecomposition
        Eigenvalues in ascending order and the matching eigenvectors.

    Raises
    ------
    ValueError
        If the matrix is not square, finite and symmetric.
    ArithmeticError
        If the entries span more than float64 can scale, or an eigenvalue overflows.
    RuntimeError
        If 30 sweeps do not converge.

    Notes
    -----
    Sweeps go row by row and rotate while
    :math:`|a_{pq}| > \varepsilon \sqrt{|a_{pp} a_{qq}|}`, with a floor of
    :math:`\varepsilon^2 \max |A|`. O(n^3) per sweep, typically under ten sweeps; O(n^2)
    memory.

    References
    ----------
    .. [1] JACOBI eigenvalue algorithm. In: *Wikipedia*. Available at:
       https://en.wikipedia.org/wiki/Jacobi_eigenvalue_algorithm. Accessed: 25 Dec. 2026.
    """
    arr_values, arr_vectors = _jacobi(_symmetric(arr_matrix, bool_floor=True))
    arr_order = np.argsort(arr_values, kind="stable")
    arr_vectors = arr_vectors[:, arr_order]
    arr_largest = arr_vectors[
        np.argmax(np.abs(arr_vectors), axis=0), np.arange(arr_vectors.shape[1])
    ]
    return EigenDecomposition(arr_values[arr_order], arr_vectors * np.sign(arr_largest))


@type_checker
def _cholesky_column(
    arr_b: NDArray[np.float64], *, arr_lower: NDArray[np.float64], int_j: int
) -> None:
    """Fill column ``int_j`` of the factor, refusing a pivot that is not clearly positive."""
    arr_row = arr_lower[int_j, :int_j]
    float_pivot = float(arr_b[int_j, int_j] - np.sum(arr_row * arr_row))
    _require(
        float_pivot > arr_b.shape[0] * _EPS * float(arr_b[int_j, int_j]),
        str_message="arr_matrix is not positive definite to working precision",
    )
    arr_lower[int_j, int_j] = math.sqrt(float_pivot)
    arr_lower[int_j + 1 :, int_j] = (
        arr_b[int_j + 1 :, int_j] - np.sum(arr_lower[int_j + 1 :, :int_j] * arr_row, axis=1)
    ) / arr_lower[int_j, int_j]


@type_checker
def cholesky_decomposition(arr_matrix: ArrayLike) -> NDArray[np.float64]:
    r"""Return the lower triangular :math:`L` with :math:`A = L L^T` [1]_.

    Parameters
    ----------
    arr_matrix : ArrayLike
        Symmetric positive definite ``n x n`` matrix.

    Returns
    -------
    NDArray[np.float64]
        ``L``, with a positive diagonal and zeros above it.

    Raises
    ------
    ValueError
        If the matrix is not square, finite and symmetric, or is not positive definite: a
        diagonal entry is not positive, or a pivot is at most ``n * eps`` times its diagonal
        entry. A singular positive semi-definite matrix is refused.

    Notes
    -----
    Rows and columns are first scaled by powers of two that bring the diagonal near 1, which
    is exact and makes the result independent of the units. O(n^3) time, O(n^2) memory.

    References
    ----------
    .. [1] CHOLESKY decomposition. In: *Wikipedia*. Available at:
       https://en.wikipedia.org/wiki/Cholesky_decomposition. Accessed: 25 Dec. 2026.
    """
    arr_a = _symmetric(arr_matrix, bool_floor=False)
    _require(
        bool(np.all(np.diag(arr_a) > 0)),
        str_message="arr_matrix is not positive definite: a diagonal entry is not positive",
    )
    arr_half = np.frexp(np.diag(arr_a))[1] // 2
    arr_lower = np.zeros_like(arr_a)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        arr_b = np.ldexp(arr_a, -(arr_half[:, None] + arr_half[None, :]))
        for int_j in range(arr_a.shape[0]):
            _cholesky_column(arr_b, arr_lower=arr_lower, int_j=int_j)
        return np.asarray(np.ldexp(arr_lower, arr_half[:, None]))


@type_checker
def matrix_square_root(arr_matrix: ArrayLike) -> NDArray[np.float64]:
    r"""Return the symmetric positive semi-definite :math:`S` with :math:`S^2 = A` [1]_.

    Parameters
    ----------
    arr_matrix : ArrayLike
        Symmetric positive semi-definite ``n x n`` matrix.

    Returns
    -------
    NDArray[np.float64]
        :math:`V \sqrt{\Lambda} V^T`.

    Raises
    ------
    ValueError
        If the matrix is not square, finite and symmetric, or has an eigenvalue below
        ``-n (4 eps max|eigenvalue| + max|a_ij - a_ji|)``. A negative diagonal entry inside
        that bound is accepted.
    ArithmeticError
        If the entries span more than float64 can scale, or an eigenvalue overflows.
    RuntimeError
        If Jacobi does not converge.

    Notes
    -----
    Negative eigenvalues within that bound are rounding of zero and are taken as zero; the
    asymmetry the input arrived with measures its own noise. The error of :math:`S^2` is of
    order ``eps max|A|`` plus that noise; for a singular matrix the entries of
    :math:`S` are only good to about ``sqrt(eps max|A|)``. O(n^3) time, O(n^2) memory.

    References
    ----------
    .. [1] SQUARE root of a matrix. In: *Wikipedia*. Available at:
       https://en.wikipedia.org/wiki/Square_root_of_a_matrix. Accessed: 25 Dec. 2026.
    """
    arr_a = _symmetric(arr_matrix, bool_floor=True)
    arr_input = _square(arr_matrix)
    float_asymmetry = float(np.max(np.abs(arr_input - arr_input.T)))
    str_message = "arr_matrix is not positive semi-definite"
    arr_values, arr_vectors = _jacobi(arr_a)
    float_rounding = 4 * _EPS * float(np.max(np.abs(arr_values)))
    float_bound = arr_a.shape[0] * (float_rounding + float_asymmetry)
    _require(bool(np.min(arr_values) >= -float_bound), str_message=str_message)
    arr_scaled = arr_vectors * np.sqrt(np.clip(arr_values, 0.0, None))
    arr_root = matrix_multiply(arr_scaled, arr_right=arr_vectors.T)
    return np.asarray(0.5 * arr_root + 0.5 * arr_root.T)


@type_checker
def _column_norms(arr_a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the Euclidean norm of every column, without squaring the raw entries."""
    arr_top = np.max(np.abs(arr_a), axis=0)
    arr_unit = arr_a / np.where(arr_top > 0, arr_top, 1.0)
    return np.asarray(arr_top * np.sqrt(np.sum(arr_unit * arr_unit, axis=0)))


@type_checker
def _project_out(
    arr_a: NDArray[np.float64],
    *,
    tuple_pair: _Pair,
    arr_cos: NDArray[np.float64],
    arr_norms: NDArray[np.float64],
) -> None:
    """Remove from the much smaller column of each pair its part along the larger one.

    This is the limit of the rotation when its tangent is too small for float64.
    """
    arr_p, arr_q = tuple_pair
    arr_first_is_small = arr_norms[0] <= arr_norms[1]
    arr_small = np.where(arr_first_is_small, arr_p, arr_q)
    arr_big = np.where(arr_first_is_small, arr_q, arr_p)
    arr_a[:, arr_small] -= (arr_cos * np.min(arr_norms, axis=0)) * (
        arr_a[:, arr_big] / np.max(arr_norms, axis=0)
    )


@type_checker
def _orthogonalise_round(arr_a: NDArray[np.float64], *, tuple_pair: _Pair) -> None:
    """Make every pair of columns of a round orthogonal, unless it already is."""
    arr_p, arr_q = tuple_pair
    arr_norms = np.stack([_column_norms(arr_a[:, arr_p]), _column_norms(arr_a[:, arr_q])])
    arr_safe = np.where(arr_norms > 0, arr_norms, 1.0)
    arr_cos = np.sum((arr_a[:, arr_p] / arr_safe[0]) * (arr_a[:, arr_q] / arr_safe[1]), axis=0)
    arr_active = np.abs(arr_cos) > arr_a.shape[0] * _EPS
    with np.errstate(over="ignore"):
        arr_zeta = (arr_safe[1] / arr_safe[0] - arr_safe[0] / arr_safe[1]) / (
            2.0 * np.where(arr_active, arr_cos, 1.0)
        )
        arr_far = arr_active & (np.abs(arr_zeta) > _PROJECT_ABOVE)
        arr_tangent = np.where(arr_active & ~arr_far, _small_tangents(arr_zeta), 0.0)
    _rotate_columns(arr_a, tuple_pair=tuple_pair, arr_tangent=arr_tangent)
    _project_out(
        arr_a,
        tuple_pair=(arr_p[arr_far], arr_q[arr_far]),
        arr_cos=arr_cos[arr_far],
        arr_norms=arr_safe[:, arr_far],
    )


@type_checker
def _singular_values(arr_a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the singular values of a tall matrix by one-sided (Hestenes) Jacobi."""
    arr_work = arr_a.copy()
    with np.errstate(under="ignore"):
        _sweep_until_still(
            arr_work, fn_round=lambda pair: _orthogonalise_round(arr_work, tuple_pair=pair)
        )
        return _column_norms(arr_work)


@type_checker
def _is_rank_deficient(arr_a: NDArray[np.float64]) -> bool:
    """Return whether the matrix, its columns made unit length, is singular to precision."""
    arr_norms = _column_norms(arr_a)
    if not np.all(arr_norms > 0):
        return True
    with np.errstate(under="ignore"):
        arr_values = _singular_values(arr_a / arr_norms)
    return bool(np.min(arr_values) <= max(arr_a.shape) * _EPS * np.max(arr_values))


@type_checker
def _decidable_side(arr_tall: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Return the matrix, or its transpose if square, whose unit columns have full rank."""
    list_sides = [arr_tall, arr_tall.T][: 1 + (arr_tall.shape[0] == arr_tall.shape[1])]
    return next((side for side in list_sides if not _is_rank_deficient(side)), None)


@type_checker
def _ratio_of_extremes(arr_values: NDArray[np.float64]) -> float:
    """Return the largest singular value over the smallest, refusing an overflow."""
    with np.errstate(over="ignore", divide="ignore"):
        float_ratio = float(np.max(arr_values) / np.min(arr_values))
    if not math.isfinite(float_ratio):
        raise OverflowError("the condition number exceeds the float64 range")
    return float_ratio


@type_checker
def condition_number(arr_matrix: ArrayLike) -> float:
    r"""Return the 2-norm condition number :math:`\sigma_{max} / \sigma_{min}`.

    Parameters
    ----------
    arr_matrix : ArrayLike
        Matrix of any shape ``m x n``.

    Returns
    -------
    float
        At least 1, or ``inf`` when rank cannot be told from float64: with the columns made
        unit length (and also the rows, for a square matrix) the smallest singular value is at
        most ``max(m, n) eps`` times the largest.

    Raises
    ------
    ValueError
        If the input is not a non-empty finite matrix.
    ArithmeticError
        If the entries span more than float64 can scale, or the ratio overflows.
    RuntimeError
        If Jacobi does not converge.

    Notes
    -----
    One-sided Jacobi rotates the columns of :math:`A` itself [1]_. Going through
    :math:`A^T A` would square the condition number and lose every digit above about 1e8.
    O(m n^2) per sweep for :math:`m \ge n`, O(m n) memory.

    References
    ----------
    .. [1] JACOBI eigenvalue algorithm. In: *Wikipedia*. Sec. "Generalizations".
       Available at:
       https://en.wikipedia.org/wiki/Jacobi_eigenvalue_algorithm. Accessed: 25 Dec. 2026.
    """
    arr_a = _matrix(arr_matrix)
    _require(arr_a.size > 0, str_message="arr_matrix must not be empty")
    arr_tall = arr_a if arr_a.shape[0] >= arr_a.shape[1] else arr_a.T
    arr_scaled, _ = _rescale(np.asarray(arr_tall))
    arr_side = _decidable_side(arr_scaled)
    if arr_side is None:
        return math.inf
    with np.errstate(under="ignore"):
        return _ratio_of_extremes(_singular_values(arr_side))
