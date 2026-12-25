r"""Matrix decompositions written by hand: Cholesky, Jacobi eigendecomposition and relatives.

Symmetric inputs are never symmetrised in silence: an asymmetry beyond ``FLOAT_SYMMETRY``
raises, and below it only the lower triangle is read.
"""

from collections.abc import Callable
from dataclasses import dataclass
import itertools
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.typing import TypeChecker, type_checker
from puremaths.linear_algebra.core import _matrix, _square, matrix_multiply


FLOAT_SYMMETRY = 1e-10
INT_MAX_SWEEPS = 30
_SAFE_EXPONENT = 256
_EPS = float(np.finfo(np.float64).eps)
_TINY = float(np.finfo(np.float64).tiny)
_PROJECT_ABOVE = 1e150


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
def _symmetric(array_matrix: ArrayLike, *, bool_floor: bool) -> NDArray[np.float64]:
    """Return the lower triangle mirrored, refusing a matrix that is not symmetric.

    The allowed difference is relative to the two entries and to the geometric mean of their
    diagonal entries, so rescaling rows and columns together does not change the verdict.
    With ``bool_floor`` a difference of rounding size beside the largest entry also passes.
    """
    arr_a = _square(array_matrix)
    float_floor = bool_floor * 4 * arr_a.shape[0] * _EPS * float(np.max(np.abs(arr_a)))
    arr_root = np.sqrt(np.abs(np.diag(arr_a)))
    arr_scale = np.maximum(np.abs(arr_a), np.abs(arr_a.T))
    with np.errstate(over="ignore", under="ignore"):
        arr_scale = np.maximum(arr_scale, np.outer(arr_root, arr_root))
        arr_allowed = np.maximum(FLOAT_SYMMETRY * arr_scale, float_floor)
        bool_symmetric = bool(np.all(np.abs(arr_a - arr_a.T) <= arr_allowed))
    _require(bool_symmetric, str_message="array_matrix is not symmetric")
    return np.asarray(np.tril(arr_a) + np.tril(arr_a, -1).T)


@type_checker
def _rescale(arr_a: NDArray[np.float64]) -> tuple[NDArray[np.float64], int]:
    """Return ``arr_a * 2**-e`` and ``e``, with ``e = 0`` unless the magnitudes are extreme."""
    int_exponent = int(np.frexp(np.max(np.abs(arr_a), initial=0.0))[1])
    int_exponent *= int(abs(int_exponent) > _SAFE_EXPONENT)
    with np.errstate(under="ignore"):
        arr_scaled = np.ldexp(arr_a, -int_exponent)
        bool_exact = np.array_equal(np.ldexp(arr_scaled, int_exponent), arr_a)
    if not bool_exact:
        raise ArithmeticError("the entries span more orders of magnitude than float64 holds")
    return np.asarray(arr_scaled), int_exponent


@type_checker
def _sweep_until_still(fn_rotate: Callable[[int, int], bool], *, int_size: int) -> None:
    """Sweep every pair of indices until a whole sweep rotates nothing."""
    list_pairs = list(itertools.combinations(range(int_size), 2))
    bool_still = any(
        not sum([fn_rotate(int_p, int_q) for int_p, int_q in list_pairs])
        for _ in range(INT_MAX_SWEEPS)
    )
    if not bool_still:
        raise RuntimeError(f"Jacobi did not converge in {INT_MAX_SWEEPS} sweeps")


@type_checker
def _rotate_pair(
    arr_columns: NDArray[np.float64], *, int_p: int, int_q: int, float_tangent: float
) -> None:
    """Apply the plane rotation with tangent ``float_tangent`` to two columns, in place."""
    float_cos = 1.0 / math.hypot(1.0, float_tangent)
    float_sin = float_cos * float_tangent
    arr_p, arr_q = arr_columns[:, int_p].copy(), arr_columns[:, int_q].copy()
    arr_columns[:, int_p] = float_cos * arr_p - float_sin * arr_q
    arr_columns[:, int_q] = float_sin * arr_p + float_cos * arr_q


@type_checker
def _small_tangent(float_zeta: float) -> float:
    """Return the smaller root of ``t**2 + 2 zeta t - 1 = 0``."""
    return math.copysign(1.0, float_zeta) / (abs(float_zeta) + math.hypot(1.0, float_zeta))


@type_checker
def _annihilate(
    arr_a: NDArray[np.float64],
    *,
    arr_v: NDArray[np.float64],
    int_p: int,
    int_q: int,
    float_floor: float,
) -> bool:
    """Zero ``a[p, q]`` by a two-sided rotation, unless it is already negligible."""
    float_pq = float(arr_a[int_p, int_q])
    float_pp, float_qq = float(arr_a[int_p, int_p]), float(arr_a[int_q, int_q])
    float_local = math.sqrt(abs(float_pp)) * math.sqrt(abs(float_qq))
    if abs(float_pq) <= _EPS * max(float_local, float_floor):
        return False
    float_tangent = _small_tangent((float_qq - float_pp) / (2.0 * float_pq))
    _rotate_pair(arr_a, int_p=int_p, int_q=int_q, float_tangent=float_tangent)
    _rotate_pair(arr_a.T, int_p=int_p, int_q=int_q, float_tangent=float_tangent)
    _rotate_pair(arr_v, int_p=int_p, int_q=int_q, float_tangent=float_tangent)
    arr_a[int_p, int_q] = arr_a[int_q, int_p] = 0.0
    arr_a[int_p, int_p] = float_pp - float_tangent * float_pq
    arr_a[int_q, int_q] = float_qq + float_tangent * float_pq
    return True


@type_checker
def _jacobi(arr_a: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the eigenvalues and eigenvectors of a symmetric matrix, unordered."""
    arr_work, int_exponent = _rescale(arr_a)
    arr_work = arr_work.copy()
    arr_v = np.eye(arr_a.shape[0])
    float_floor = _EPS * float(np.max(np.abs(arr_work)))
    with np.errstate(under="ignore"):
        _sweep_until_still(
            lambda int_p, int_q: _annihilate(
                arr_work, arr_v=arr_v, int_p=int_p, int_q=int_q, float_floor=float_floor
            ),
            int_size=arr_a.shape[0],
        )
    with np.errstate(over="ignore", under="ignore"):
        arr_values = np.ldexp(np.diag(arr_work), int_exponent)
    if not np.all(np.isfinite(arr_values)):
        raise OverflowError("an eigenvalue exceeds the float64 range")
    return np.asarray(arr_values), arr_v


@type_checker
def symmetric_eigendecomposition(array_matrix: ArrayLike) -> EigenDecomposition:
    r"""Return :math:`A = V \Lambda V^T` of a symmetric matrix by cyclic Jacobi rotations [1]_.

    Parameters
    ----------
    array_matrix : ArrayLike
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
    arr_values, arr_vectors = _jacobi(_symmetric(array_matrix, bool_floor=True))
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
        str_message="array_matrix is not positive definite to working precision",
    )
    arr_lower[int_j, int_j] = math.sqrt(float_pivot)
    arr_lower[int_j + 1 :, int_j] = (
        arr_b[int_j + 1 :, int_j] - np.sum(arr_lower[int_j + 1 :, :int_j] * arr_row, axis=1)
    ) / arr_lower[int_j, int_j]


@type_checker
def cholesky_decomposition(array_matrix: ArrayLike) -> NDArray[np.float64]:
    r"""Return the lower triangular :math:`L` with :math:`A = L L^T` [1]_.

    Parameters
    ----------
    array_matrix : ArrayLike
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
    arr_a = _symmetric(array_matrix, bool_floor=False)
    _require(
        bool(np.all(np.diag(arr_a) > 0)),
        str_message="array_matrix is not positive definite: a diagonal entry is not positive",
    )
    arr_half = np.frexp(np.diag(arr_a))[1] // 2
    arr_lower = np.zeros_like(arr_a)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        arr_b = np.ldexp(arr_a, -(arr_half[:, None] + arr_half[None, :]))
        for int_j in range(arr_a.shape[0]):
            _cholesky_column(arr_b, arr_lower=arr_lower, int_j=int_j)
        return np.asarray(np.ldexp(arr_lower, arr_half[:, None]))


@type_checker
def matrix_square_root(array_matrix: ArrayLike) -> NDArray[np.float64]:
    r"""Return the symmetric positive semi-definite :math:`S` with :math:`S^2 = A` [1]_.

    Parameters
    ----------
    array_matrix : ArrayLike
        Symmetric positive semi-definite ``n x n`` matrix.

    Returns
    -------
    NDArray[np.float64]
        :math:`V \sqrt{\Lambda} V^T`.

    Raises
    ------
    ValueError
        If the matrix is not square, finite and symmetric, or has an eigenvalue below
        ``-4 n eps max|eigenvalue|``. A negative diagonal entry inside that bound is accepted.
    ArithmeticError
        If the entries span more than float64 can scale, or an eigenvalue overflows.
    RuntimeError
        If Jacobi does not converge.

    Notes
    -----
    Negative eigenvalues within that bound are rounding of zero and are taken as zero. The
    error of :math:`S^2` is of order ``eps max|A|``; for a singular matrix the entries of
    :math:`S` are only good to about ``sqrt(eps max|A|)``. O(n^3) time, O(n^2) memory.

    References
    ----------
    .. [1] SQUARE root of a matrix. In: *Wikipedia*. Available at:
       https://en.wikipedia.org/wiki/Square_root_of_a_matrix. Accessed: 25 Dec. 2026.
    """
    arr_a = _symmetric(array_matrix, bool_floor=True)
    str_message = "array_matrix is not positive semi-definite"
    arr_values, arr_vectors = _jacobi(arr_a)
    float_bound = 4 * arr_a.shape[0] * _EPS * float(np.max(np.abs(arr_values)))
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
def _cosine(arr_a: NDArray[np.float64], *, int_p: int, int_q: int) -> tuple[float, float, float]:
    """Return the cosine between two columns (0 if one is zero) and their norms."""
    float_p, float_q = (float(x) for x in _column_norms(arr_a[:, [int_p, int_q]]))
    if float_p == 0.0 or float_q == 0.0:
        return 0.0, float_p, float_q
    float_cos = float(np.sum((arr_a[:, int_p] / float_p) * (arr_a[:, int_q] / float_q)))
    return float_cos, float_p, float_q


@type_checker
def _project_out(
    arr_a: NDArray[np.float64], *, tuple_columns: tuple[int, int], float_cos: float
) -> None:
    """Remove from the much smaller column its part along the larger one.

    This is the limit of the rotation when its tangent is too small for float64.
    """
    arr_norms = _column_norms(arr_a[:, list(tuple_columns)])
    int_small = tuple_columns[int(np.argmin(arr_norms))]
    int_big = tuple_columns[int(np.argmax(arr_norms))]
    arr_a[:, int_small] -= (
        float_cos * float(np.min(arr_norms)) * (arr_a[:, int_big] / float(np.max(arr_norms)))
    )


@type_checker
def _rotate_or_project(
    arr_a: NDArray[np.float64],
    *,
    tuple_columns: tuple[int, int],
    tuple_angle: tuple[float, float],
) -> None:
    """Rotate the two columns, or project when the rotation's tangent would be lost."""
    float_cos, float_zeta = tuple_angle
    if abs(float_zeta) > _PROJECT_ABOVE:
        _project_out(arr_a, tuple_columns=tuple_columns, float_cos=float_cos)
        return
    int_p, int_q = tuple_columns
    _rotate_pair(arr_a, int_p=int_p, int_q=int_q, float_tangent=_small_tangent(float_zeta))


@type_checker
def _orthogonalise(arr_a: NDArray[np.float64], *, int_p: int, int_q: int) -> bool:
    """Rotate two columns until orthogonal, unless they already are."""
    float_cos, float_p, float_q = _cosine(arr_a, int_p=int_p, int_q=int_q)
    if abs(float_cos) <= arr_a.shape[0] * _EPS:
        return False
    float_zeta = (float_q / float_p - float_p / float_q) / (2.0 * float_cos)
    _rotate_or_project(arr_a, tuple_columns=(int_p, int_q), tuple_angle=(float_cos, float_zeta))
    return True


@type_checker
def _singular_values(arr_a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the singular values of a tall matrix by one-sided (Hestenes) Jacobi."""
    arr_work = arr_a.copy()
    with np.errstate(under="ignore"):
        _sweep_until_still(
            lambda int_p, int_q: _orthogonalise(arr_work, int_p=int_p, int_q=int_q),
            int_size=arr_work.shape[1],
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
def _require_normal_columns(arr_a: NDArray[np.float64]) -> None:
    """Refuse a column so small beside the rest that float64 holds only some of its digits."""
    if np.any(_column_norms(arr_a) < _TINY):
        raise ArithmeticError("a column is below the normal float64 range beside the others")


@type_checker
def _ratio_of_extremes(arr_values: NDArray[np.float64]) -> float:
    """Return the largest singular value over the smallest, refusing an overflow."""
    with np.errstate(over="ignore", divide="ignore"):
        float_ratio = float(np.max(arr_values) / np.min(arr_values))
    if not math.isfinite(float_ratio):
        raise OverflowError("the condition number exceeds the float64 range")
    return float_ratio


@type_checker
def condition_number(array_matrix: ArrayLike) -> float:
    r"""Return the 2-norm condition number :math:`\sigma_{max} / \sigma_{min}`.

    Parameters
    ----------
    array_matrix : ArrayLike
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
        If the entries span more than float64 can scale, a column is below the normal range
        beside the others, or the ratio overflows.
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
    arr_a = _matrix(array_matrix)
    _require(arr_a.size > 0, str_message="array_matrix must not be empty")
    arr_tall = arr_a if arr_a.shape[0] >= arr_a.shape[1] else arr_a.T
    arr_scaled, _ = _rescale(np.asarray(arr_tall))
    arr_side = _decidable_side(arr_scaled)
    if arr_side is None:
        return math.inf
    _require_normal_columns(arr_side)
    with np.errstate(under="ignore"):
        return _ratio_of_extremes(_singular_values(arr_side))
