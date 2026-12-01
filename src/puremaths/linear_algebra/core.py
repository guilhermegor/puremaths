"""Core matrix and vector operations, written by hand over NumPy arrays.

NumPy is a container here: elementwise arithmetic, slicing, ``argmax`` and ``sum`` are used,
while ``numpy.linalg`` is banned (ruff ``TID251``).

**Decision on ``@``:** the matrix product is the algorithm, not a container operation, so
``matrix_multiply`` builds it itself as a sum of rank-one outer products (one loop over the
inner dimension, elementwise arithmetic only) and the rest of the module reuses it. No other
function in this module calls ``@``, ``numpy.dot`` or ``numpy.matmul``. Ruff cannot ban an
operator, and a global ban on ``numpy.dot`` would hit unrelated subpackages, so the rule
lives here and in review.

LU decomposition with partial pivoting is the workhorse for ``solve``, ``determinant`` and
``inverse``.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import type_checker


_INT_MATRIX_NDIM = 2


@type_checker
def _matrix(arr_input: ArrayLike) -> NDArray[np.float64]:
    """Coerce to a 2-D float array, rejecting any other rank."""
    arr_matrix = as_float_array(arr_input)
    if arr_matrix.ndim != _INT_MATRIX_NDIM:
        raise ValueError(f"expected a 2-D matrix, got {arr_matrix.ndim}-D input")
    return arr_matrix


@type_checker
def _square(arr_input: ArrayLike) -> NDArray[np.float64]:
    """Coerce to a square 2-D float array."""
    arr_matrix = _matrix(arr_input)
    if arr_matrix.shape[0] != arr_matrix.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {arr_matrix.shape}")
    return arr_matrix


@type_checker
def _vectors(
    arr_left: ArrayLike, *, arr_right: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Coerce two inputs to 1-D float arrays of equal length."""
    arr_a, arr_b = as_float_array(arr_left), as_float_array(arr_right)
    if arr_a.ndim != 1 or arr_a.shape != arr_b.shape:
        raise ValueError(
            f"expected two 1-D vectors of equal length, got {arr_a.shape} and {arr_b.shape}"
        )
    return arr_a, arr_b


@type_checker
def _tolerance(arr_matrix: NDArray[np.float64]) -> float:
    """Return the default singularity threshold, ``max(shape) * eps * max|a|``."""
    return (
        max(arr_matrix.shape)
        * float(np.finfo(np.float64).eps)
        * float(np.max(np.abs(arr_matrix), initial=0.0))
    )


@type_checker
def _lu_decompose(  # complexity-ok: the pivot search, swap and skip are the algorithm
    arr_matrix: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int64], int]:
    """Factor ``P A = L U`` with partial pivoting, in place on a copy.

    Parameters
    ----------
    arr_matrix : NDArray[np.float64]
        A square matrix.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.int64], int]
        ``L`` (unit diagonal, below) and ``U`` (on and above) packed in one array, the row
        permutation, and the permutation sign (+1 or -1).
    """
    arr_lu = arr_matrix.copy()
    int_n = arr_lu.shape[0]
    arr_perm = np.arange(int_n)
    int_sign = 1
    for int_k in range(int_n):
        int_pivot = int_k + int(np.argmax(np.abs(arr_lu[int_k:, int_k])))
        if int_pivot != int_k:
            arr_lu[[int_k, int_pivot]] = arr_lu[[int_pivot, int_k]]
            arr_perm[[int_k, int_pivot]] = arr_perm[[int_pivot, int_k]]
            int_sign = -int_sign
        if arr_lu[int_k, int_k] != 0.0:
            arr_lu[int_k + 1 :, int_k] /= arr_lu[int_k, int_k]
            arr_lu[int_k + 1 :, int_k + 1 :] -= (
                arr_lu[int_k + 1 :, int_k : int_k + 1] * arr_lu[int_k : int_k + 1, int_k + 1 :]
            )
    return arr_lu, arr_perm, int_sign


@type_checker
def _forward_substitute(
    arr_lu: NDArray[np.float64], *, arr_rhs: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Solve ``L y = rhs`` for the unit lower triangle packed in ``arr_lu``."""
    arr_y = arr_rhs.copy()
    for int_i in range(1, arr_y.shape[0]):
        arr_y[int_i] -= np.sum(arr_lu[int_i, :int_i, None] * arr_y[:int_i], axis=0)
    return arr_y


@type_checker
def _back_substitute(
    arr_lu: NDArray[np.float64], *, arr_rhs: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Solve ``U x = rhs`` for the upper triangle packed in ``arr_lu``."""
    arr_x = arr_rhs.copy()
    for int_i in range(arr_x.shape[0] - 1, -1, -1):
        arr_x[int_i] = (
            arr_x[int_i] - np.sum(arr_lu[int_i, int_i + 1 :, None] * arr_x[int_i + 1 :], axis=0)
        ) / arr_lu[int_i, int_i]
    return arr_x


@type_checker
def add(arr_left: ArrayLike, *, arr_right: ArrayLike) -> NDArray[np.float64]:
    """Return the elementwise sum of two arrays of the same shape.

    Parameters
    ----------
    arr_left : ArrayLike
        First addend.
    arr_right : ArrayLike
        Second addend, same shape as ``arr_left``.

    Returns
    -------
    NDArray[np.float64]
        ``arr_left + arr_right``.

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    arr_a, arr_b = as_float_array(arr_left), as_float_array(arr_right)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"shapes differ: {arr_a.shape} and {arr_b.shape}")
    return arr_a + arr_b


@type_checker
def scalar_multiply(arr_input: ArrayLike, *, float_scalar: float) -> NDArray[np.float64]:
    """Return ``arr_input`` with every element multiplied by ``float_scalar``.

    Parameters
    ----------
    arr_input : ArrayLike
        A vector or matrix.
    float_scalar : float
        The factor.

    Returns
    -------
    NDArray[np.float64]
        The scaled array.
    """
    return as_float_array(arr_input) * float_scalar


@type_checker
def transpose(arr_matrix: ArrayLike) -> NDArray[np.float64]:
    """Return the transpose of a matrix, as a new array.

    Parameters
    ----------
    arr_matrix : ArrayLike
        A 2-D matrix.

    Returns
    -------
    NDArray[np.float64]
        The transpose, shape ``(columns, rows)``.

    Raises
    ------
    ValueError
        If the input is not 2-D.
    """
    return _matrix(arr_matrix).T.copy()


@type_checker
def identity(int_size: int) -> NDArray[np.float64]:
    """Return the ``int_size`` by ``int_size`` identity matrix.

    Parameters
    ----------
    int_size : int
        The order, at least 1.

    Returns
    -------
    NDArray[np.float64]
        Ones on the diagonal, zeros elsewhere.

    Raises
    ------
    ValueError
        If ``int_size`` is below 1.
    """
    if int_size < 1:
        raise ValueError(f"size must be at least 1, got {int_size}")
    arr_out = np.zeros((int_size, int_size))
    arr_out[np.arange(int_size), np.arange(int_size)] = 1.0
    return arr_out


@type_checker
def matrix_multiply(  # complexity-ok: shape guard plus accumulation loop
    arr_left: ArrayLike, *, arr_right: ArrayLike
) -> NDArray[np.float64]:
    """Return the matrix product ``arr_left`` times ``arr_right``.

    Built as a sum of rank-one outer products, one per column of ``arr_left``:
    O(m n p) time for ``(m, n)`` by ``(n, p)``, O(m p) extra space.

    Parameters
    ----------
    arr_left : ArrayLike
        A matrix of shape ``(m, n)``.
    arr_right : ArrayLike
        A matrix of shape ``(n, p)``.

    Returns
    -------
    NDArray[np.float64]
        The product, shape ``(m, p)``.

    Raises
    ------
    ValueError
        If either input is not 2-D or the inner dimensions differ.
    """
    arr_a, arr_b = _matrix(arr_left), _matrix(arr_right)
    if arr_a.shape[1] != arr_b.shape[0]:
        raise ValueError(f"inner dimensions differ: {arr_a.shape} and {arr_b.shape}")
    arr_out = np.zeros((arr_a.shape[0], arr_b.shape[1]))
    for int_k in range(arr_a.shape[1]):
        arr_out += arr_a[:, int_k : int_k + 1] * arr_b[int_k : int_k + 1, :]
    return arr_out


@type_checker
def matrix_power(
    arr_matrix: ArrayLike, *, int_exponent: int
) -> NDArray[np.float64]:  # complexity-ok: squaring loop with a bit test
    """Return a square matrix raised to an integer power by repeated squaring.

    O(log k) multiplications for exponent ``k``. A negative exponent inverts first.

    Parameters
    ----------
    arr_matrix : ArrayLike
        A square matrix.
    int_exponent : int
        The exponent; 0 gives the identity.

    Returns
    -------
    NDArray[np.float64]
        ``arr_matrix ** int_exponent``.

    Raises
    ------
    ValueError
        If the matrix is not square, or is singular with a negative exponent.

    Notes
    -----
    Repeated squaring, as in [1]_.

    References
    ----------
    .. [1] KNUTH, D. E. *The Art of Computer Programming*, v. 2:
       Seminumerical Algorithms. 3rd ed. Reading: Addison-Wesley, 1997.
       ISBN 978-0-201-89684-8. Sec. 4.6.3.
    """
    arr_base = _square(arr_matrix)
    if int_exponent < 0:
        arr_base = inverse(arr_base)
    arr_result = identity(arr_base.shape[0])
    int_left = abs(int_exponent)
    while int_left:
        if int_left & 1:
            arr_result = matrix_multiply(arr_result, arr_right=arr_base)
        arr_base = matrix_multiply(arr_base, arr_right=arr_base)
        int_left >>= 1
    return arr_result


@type_checker
def determinant(arr_matrix: ArrayLike) -> float:
    """Return the determinant, from the LU factors: the pivot product times the row-swap sign.

    O(n^3) time.

    Parameters
    ----------
    arr_matrix : ArrayLike
        A square matrix.

    Returns
    -------
    float
        The determinant.

    Raises
    ------
    ValueError
        If the matrix is not square.

    Notes
    -----
    Product of the LU pivots, as in [1]_.

    References
    ----------
    .. [1] GOLUB, G. H.; VAN LOAN, C. F. *Matrix Computations*. 4th ed.
       Baltimore: Johns Hopkins University Press, 2013. ISBN 978-1-4214-0794-4. Chap. 3.
    """
    arr_lu, _, int_sign = _lu_decompose(_square(arr_matrix))
    return int_sign * float(np.prod(np.diag(arr_lu)))


@type_checker
def solve(  # complexity-ok: two input guards and the singularity guard
    arr_coefficients: ArrayLike, *, arr_constants: ArrayLike
) -> NDArray[np.float64]:
    """Solve ``A x = b`` by LU decomposition with partial pivoting.

    O(n^3) for the factorisation plus O(n^2) per right-hand side.

    Parameters
    ----------
    arr_coefficients : ArrayLike
        The square coefficient matrix ``A``, shape ``(n, n)``.
    arr_constants : ArrayLike
        The right-hand side ``b``: a vector of length ``n`` or a matrix ``(n, m)``.

    Returns
    -------
    NDArray[np.float64]
        ``x``, with the same shape as ``arr_constants``.

    Raises
    ------
    ValueError
        If ``A`` is not square, ``b`` does not match, or ``A`` is singular within
        ``max(n) * eps * max|A|``.

    Notes
    -----
    LU with partial pivoting, as in [1]_.

    References
    ----------
    .. [1] GOLUB, G. H.; VAN LOAN, C. F. *Matrix Computations*. 4th ed.
       Baltimore: Johns Hopkins University Press, 2013. ISBN 978-1-4214-0794-4. Chap. 3.
    """
    arr_a = _square(arr_coefficients)
    arr_b = as_float_array(arr_constants)
    if arr_b.ndim not in {1, 2} or arr_b.shape[0] != arr_a.shape[0]:
        raise ValueError(f"constants shape {arr_b.shape} does not match matrix {arr_a.shape}")
    arr_lu, arr_perm, _ = _lu_decompose(arr_a)
    if np.min(np.abs(np.diag(arr_lu))) <= _tolerance(arr_a):
        raise ValueError("matrix is singular to working precision")
    arr_rhs = arr_b.reshape(arr_b.shape[0], -1)[arr_perm]
    arr_x = _back_substitute(arr_lu, arr_rhs=_forward_substitute(arr_lu, arr_rhs=arr_rhs))
    return arr_x.reshape(arr_b.shape)


@type_checker
def inverse(arr_matrix: ArrayLike) -> NDArray[np.float64]:
    """Return the matrix inverse, by solving ``A X = I``.

    Parameters
    ----------
    arr_matrix : ArrayLike
        A square, non-singular matrix.

    Returns
    -------
    NDArray[np.float64]
        ``A`` inverse.

    Raises
    ------
    ValueError
        If the matrix is not square or is singular.

    Notes
    -----
    Solves against the identity with the LU of [1]_.

    References
    ----------
    .. [1] GOLUB, G. H.; VAN LOAN, C. F. *Matrix Computations*. 4th ed.
       Baltimore: Johns Hopkins University Press, 2013. ISBN 978-1-4214-0794-4. Chap. 3.
    """
    arr_a = _square(arr_matrix)
    return solve(arr_a, arr_constants=identity(arr_a.shape[0]))


@type_checker
def matrix_rank(
    arr_matrix: ArrayLike, *, float_tolerance: float | None = None
) -> int:  # complexity-ok: elimination with a pivot test
    """Return the rank by Gaussian elimination with row pivoting and a tolerance.

    Parameters
    ----------
    arr_matrix : ArrayLike
        Any 2-D matrix.
    float_tolerance : float, optional
        Pivots whose magnitude is at or below this count as zero. Defaults to
        ``max(shape) * eps * max|a|``.

    Returns
    -------
    int
        The number of pivots found.

    Raises
    ------
    ValueError
        If the input is not 2-D.

    Notes
    -----
    Gaussian elimination with pivoting, as in [1]_.

    References
    ----------
    .. [1] GOLUB, G. H.; VAN LOAN, C. F. *Matrix Computations*. 4th ed.
       Baltimore: Johns Hopkins University Press, 2013. ISBN 978-1-4214-0794-4.
    """
    arr_work = _matrix(arr_matrix).copy()
    float_tol = _tolerance(arr_work) if float_tolerance is None else float_tolerance
    int_row = 0
    for int_col in range(arr_work.shape[1]):
        if int_row == arr_work.shape[0]:
            break
        int_pivot = int_row + int(np.argmax(np.abs(arr_work[int_row:, int_col])))
        if abs(arr_work[int_pivot, int_col]) > float_tol:
            arr_work[[int_row, int_pivot]] = arr_work[[int_pivot, int_row]]
            arr_work[int_row + 1 :] -= (
                arr_work[int_row + 1 :, int_col : int_col + 1] / arr_work[int_row, int_col]
            ) * arr_work[int_row : int_row + 1]
            int_row += 1
    return int_row


@type_checker
def distance(arr_left: ArrayLike, *, arr_right: ArrayLike, float_order: float = 2.0) -> float:
    """Return the Minkowski distance of order ``float_order`` between two vectors.

    Parameters
    ----------
    arr_left : ArrayLike
        First vector.
    arr_right : ArrayLike
        Second vector, same length.
    float_order : float, optional
        The order ``p``, at least 1. 1 is Manhattan, 2 is Euclidean. Defaults to 2.

    Returns
    -------
    float
        ``(sum |a_i - b_i|^p)^(1/p)``.

    Raises
    ------
    ValueError
        If the vectors are not 1-D of equal length, or the order is below 1.
    """
    if float_order < 1.0:
        raise ValueError(f"order must be at least 1, got {float_order}")
    arr_a, arr_b = _vectors(arr_left, arr_right=arr_right)
    return float(np.sum(np.abs(arr_a - arr_b) ** float_order) ** (1.0 / float_order))


@type_checker
def euclidean_distance(arr_left: ArrayLike, *, arr_right: ArrayLike) -> float:
    """Return the Euclidean distance between two vectors.

    Parameters
    ----------
    arr_left : ArrayLike
        First vector.
    arr_right : ArrayLike
        Second vector, same length.

    Returns
    -------
    float
        ``sqrt(sum (a_i - b_i)^2)``.

    Raises
    ------
    ValueError
        If the vectors are not 1-D of equal length.
    """
    return distance(arr_left, arr_right=arr_right, float_order=2.0)


@type_checker
def angle_between(arr_left: ArrayLike, *, arr_right: ArrayLike) -> float:
    """Return the angle between two vectors, in radians within ``[0, pi]``.

    Parameters
    ----------
    arr_left : ArrayLike
        First vector.
    arr_right : ArrayLike
        Second vector, same length.

    Returns
    -------
    float
        ``arccos(a . b / (|a| |b|))``, with the cosine clipped to ``[-1, 1]`` against rounding.

    Raises
    ------
    ValueError
        If the vectors are not 1-D of equal length, or either is the zero vector.
    """
    arr_a, arr_b = _vectors(arr_left, arr_right=arr_right)
    float_norms = float(np.sqrt(np.sum(arr_a * arr_a) * np.sum(arr_b * arr_b)))
    if float_norms == 0.0:
        raise ValueError("angle is undefined for a zero vector")
    return float(np.arccos(np.clip(np.sum(arr_a * arr_b) / float_norms, -1.0, 1.0)))


@type_checker
def shape(arr_input: ArrayLike) -> tuple[int, ...]:
    """Return the shape of an array-like as a tuple of ints.

    Parameters
    ----------
    arr_input : ArrayLike
        A vector or matrix.

    Returns
    -------
    tuple[int, ...]
        The dimensions, e.g. ``(2, 3)`` for two rows and three columns.
    """
    return tuple(int(int_dim) for int_dim in as_float_array(arr_input).shape)
