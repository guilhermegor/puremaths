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

from collections.abc import Callable
from functools import partial
import math
from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import type_checker


_INT_MATRIX_NDIM = 2
_T = TypeVar("_T")


@type_checker
def _finite(arr_input: ArrayLike) -> NDArray[np.float64]:
    """Coerce to a float array, rejecting NaN and infinite entries."""
    arr_out = as_float_array(arr_input)
    if not np.all(np.isfinite(arr_out)):
        raise ValueError("entries must be finite, got NaN or infinity")
    return arr_out


@type_checker
def _require_in_range(arr_result: NDArray[np.float64], *, str_name: str) -> None:
    """Raise ``OverflowError`` when a computed result left the float64 range."""
    if not np.all(np.isfinite(arr_result)):
        raise OverflowError(f"{str_name} exceeds the float64 range")


@type_checker
def _matrix(arr_input: ArrayLike) -> NDArray[np.float64]:
    """Coerce to a finite 2-D float array, rejecting any other rank."""
    arr_matrix = _finite(arr_input)
    if arr_matrix.ndim != _INT_MATRIX_NDIM:
        raise ValueError(f"expected a 2-D matrix, got shape {arr_matrix.shape}")
    return arr_matrix


@type_checker
def _square(arr_input: ArrayLike) -> NDArray[np.float64]:
    """Coerce to a non-empty square 2-D float array."""
    arr_matrix = _matrix(arr_input)
    if arr_matrix.size == 0 or arr_matrix.shape[0] != arr_matrix.shape[1]:
        raise ValueError(f"expected a non-empty square matrix, got shape {arr_matrix.shape}")
    return arr_matrix


@type_checker
def _vectors(
    arr_left: ArrayLike, *, arr_right: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Coerce two inputs to non-empty finite 1-D float arrays of equal length."""
    arr_a, arr_b = _finite(arr_left), _finite(arr_right)
    if arr_a.ndim != 1 or arr_a.size == 0 or arr_a.shape != arr_b.shape:
        raise ValueError(
            "expected two non-empty 1-D vectors of equal length, "
            f"got {arr_a.shape} and {arr_b.shape}"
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
def _binary_exponent(arr_input: NDArray[np.float64]) -> int:
    """Return ``e`` with ``max|a| * 2**-e`` in ``[0.5, 1)``, or 0 for an all-zero array.

    Scaling by ``2**-e`` is exact except for entries some 2**1022 below the largest.
    """
    return int(np.frexp(np.max(np.abs(arr_input), initial=0.0))[1])


@type_checker
def _scale_exactly(arr_input: NDArray[np.float64], *, int_scale: int) -> NDArray[np.float64]:
    """Return ``arr_input * 2**-int_scale``, refusing to change any entry's value."""
    with np.errstate(all="ignore"):
        arr_out = np.ldexp(arr_input, -int_scale)
        if not np.array_equal(np.ldexp(arr_out, int_scale), arr_input):
            raise FloatingPointError("scaling would lose an entry")
    return arr_out


@type_checker
def _trapped(fn_compute: Callable[[], _T]) -> _T:
    """Run a computation, turning overflow, NaN or a harmful underflow into ``OverflowError``."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            return fn_compute()
    except FloatingPointError as cls_error:
        raise OverflowError(
            f"elimination or matrix power leaves the float64 range: {cls_error}"
        ) from cls_error


@type_checker
def _with_fallback(fn_compute: Callable[[int], _T], *, int_scale: int) -> _T:
    """Compute unscaled, or scaled up if tiny, and only if that fails by ``2**-int_scale``."""
    try:
        return _trapped(partial(fn_compute, min(int_scale, 0)))
    except OverflowError:
        return _trapped(partial(fn_compute, int_scale))


@type_checker
def _require_multipliers(
    arr_entries: NDArray[np.float64], *, arr_multipliers: NDArray[np.float64]
) -> None:
    """Refuse a non-zero entry whose elimination multiplier is zero or subnormal."""
    bool_small = np.abs(arr_multipliers) < np.finfo(np.float64).smallest_normal
    if np.any((arr_entries != 0.0) & bool_small):
        raise FloatingPointError("underflow in an elimination multiplier")


@type_checker
def _require_updates(
    arr_multipliers: NDArray[np.float64],
    *,
    arr_pivot_row: NDArray[np.float64],
    arr_target: NDArray[np.float64],
    bool_enabled: bool = True,
) -> None:
    """Refuse a product that vanishes below the float range onto a target holding nothing."""
    float_tiny = np.finfo(np.float64).smallest_normal
    bool_lost = (
        (arr_multipliers != 0.0)
        & (arr_pivot_row != 0.0)
        & (np.abs(arr_multipliers * arr_pivot_row) < float_tiny)
    )
    if bool_enabled and np.any(bool_lost & (np.abs(arr_target) < float_tiny)):
        raise FloatingPointError("underflow lost an elimination update")


@type_checker
def _lu_decompose(
    arr_matrix: NDArray[np.float64], *, bool_check_updates: bool = False
) -> tuple[NDArray[np.float64], NDArray[np.int64], int]:
    """Factor ``P A = L U`` with partial pivoting, in place on a copy.

    Parameters
    ----------
    arr_matrix : NDArray[np.float64]
        A square matrix.
    bool_check_updates : bool, optional
        Also refuse lost updates; ``determinant`` needs it, ``solve`` does not.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.int64], int]
        ``L`` (unit diagonal, below) and ``U`` (on and above) packed in one array, the row
        permutation, and the permutation sign (+1 or -1).
    """
    arr_lu = arr_matrix.copy()
    int_n = arr_lu.shape[0]
    arr_perm = np.arange(int_n, dtype=np.int64)
    int_sign = 1
    for int_k in range(int_n):
        int_pivot = int_k + int(np.argmax(np.abs(arr_lu[int_k:, int_k])))
        arr_lu[[int_k, int_pivot]] = arr_lu[[int_pivot, int_k]]
        arr_perm[[int_k, int_pivot]] = arr_perm[[int_pivot, int_k]]
        int_sign *= 1 - 2 * int(int_pivot != int_k)
        arr_entries = arr_lu[int_k + 1 :, int_k].copy()
        arr_lu[int_k + 1 :, int_k] /= arr_lu[int_k, int_k] or 1.0
        _require_multipliers(arr_entries, arr_multipliers=arr_lu[int_k + 1 :, int_k])
        _require_updates(
            arr_lu[int_k + 1 :, int_k : int_k + 1],
            arr_pivot_row=arr_lu[int_k : int_k + 1, int_k + 1 :],
            arr_target=arr_lu[int_k + 1 :, int_k + 1 :],
            bool_enabled=bool_check_updates,
        )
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
def _factor(
    arr_matrix: NDArray[np.float64], *, int_scale: int
) -> tuple[NDArray[np.float64], int, int]:
    """Return the LU factors of the scaled matrix, the swap sign and the scale used."""
    arr_lu, _, int_sign = _lu_decompose(
        _scale_exactly(arr_matrix, int_scale=int_scale), bool_check_updates=True
    )
    return arr_lu, int_sign, int_scale


@type_checker
def _solve_system(
    arr_matrix: NDArray[np.float64], *, arr_constants: NDArray[np.float64], int_scale: int
) -> NDArray[np.float64]:
    """Solve the system with both sides scaled by ``2**-int_scale``, which keeps ``x``."""
    arr_a = _scale_exactly(arr_matrix, int_scale=int_scale)
    arr_b = _scale_exactly(arr_constants, int_scale=int_scale)
    arr_lu, arr_perm, _ = _lu_decompose(arr_a)
    if np.min(np.abs(np.diag(arr_lu))) <= _tolerance(arr_a):
        raise ValueError("matrix is singular to working precision")
    arr_y = _forward_substitute(arr_lu, arr_rhs=arr_b[arr_perm])
    return _back_substitute(arr_lu, arr_rhs=arr_y)


@type_checker
def _conformable(arr_left: NDArray[np.float64], *, arr_right: NDArray[np.float64]) -> None:
    """Raise unless the inner dimensions of a matrix product agree."""
    if arr_left.shape[1] != arr_right.shape[0]:
        raise ValueError(f"inner dimensions differ: {arr_left.shape} and {arr_right.shape}")


@type_checker
def _constants(arr_matrix: NDArray[np.float64], *, arr_input: ArrayLike) -> NDArray[np.float64]:
    """Coerce a right-hand side that matches ``arr_matrix`` in its leading dimension."""
    arr_b = _finite(arr_input)
    if arr_b.ndim not in {1, 2} or arr_b.shape[0] != arr_matrix.shape[0]:
        raise ValueError(f"constants shape {arr_b.shape} does not match matrix {arr_matrix.shape}")
    return arr_b


@type_checker
def _non_negative(float_tolerance: float) -> float:
    """Return the tolerance, rejecting a negative or NaN value."""
    if not float_tolerance >= 0.0:
        raise ValueError(f"tolerance must be non-negative, got {float_tolerance}")
    return float_tolerance


@type_checker
def _pivot_row(
    arr_work: NDArray[np.float64], *, int_row: int, int_col: int, float_tol: float
) -> int | None:
    """Return the row of the largest pivot at or below ``int_row``, or None if none exceeds tol."""
    arr_column = np.abs(arr_work[int_row:, int_col])
    if arr_column.size == 0 or np.max(arr_column) <= float_tol:
        return None
    return int_row + int(np.argmax(arr_column))


@type_checker
def _eliminate(
    arr_work: NDArray[np.float64], *, int_row: int, int_col: int, int_pivot: int | None
) -> None:
    """Swap the pivot into ``int_row`` and clear column ``int_col`` below it, in place.

    A column with no pivot is left as it is.
    """
    if int_pivot is None:
        return
    arr_work[[int_row, int_pivot]] = arr_work[[int_pivot, int_row]]
    arr_entries = arr_work[int_row + 1 :, int_col : int_col + 1]
    arr_multipliers = arr_entries / arr_work[int_row, int_col]
    _require_multipliers(arr_entries, arr_multipliers=arr_multipliers)
    _require_updates(
        arr_multipliers,
        arr_pivot_row=arr_work[int_row : int_row + 1],
        arr_target=arr_work[int_row + 1 :],
    )
    arr_work[int_row + 1 :] -= arr_multipliers * arr_work[int_row : int_row + 1]


@type_checker
def _count_pivots(
    arr_matrix: NDArray[np.float64], *, float_tolerance: float | None, int_scale: int
) -> int:
    """Return the number of pivots of the matrix scaled by ``2**-int_scale``."""
    arr_work = _scale_exactly(arr_matrix, int_scale=int_scale)
    float_tol = (
        _tolerance(arr_work)
        if float_tolerance is None
        else float(_scale_exactly(np.asarray(float_tolerance), int_scale=int_scale))
    )
    int_row = 0
    for int_col in range(arr_work.shape[1]):
        int_pivot = _pivot_row(arr_work, int_row=int_row, int_col=int_col, float_tol=float_tol)
        _eliminate(arr_work, int_row=int_row, int_col=int_col, int_pivot=int_pivot)
        int_row += int_pivot is not None
    return int_row


@type_checker
def _unit_scaled(arr_vector: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the vector divided by its largest magnitude, so squaring cannot overflow."""
    float_scale = float(np.max(np.abs(arr_vector)))
    if float_scale == 0.0:
        raise ValueError("angle is undefined for a zero vector")
    return arr_vector / float_scale


@type_checker
def _product(
    arr_left: NDArray[np.float64], *, arr_right: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Multiply two conformable matrices as a sum of rank-one outer products."""
    arr_out = np.zeros((arr_left.shape[0], arr_right.shape[1]))
    for int_k in range(arr_left.shape[1]):
        arr_out += arr_left[:, int_k : int_k + 1] * arr_right[int_k : int_k + 1, :]
    return arr_out


@type_checker
def _scaled_norm(arr_gap: NDArray[np.float64], *, float_order: float) -> float:
    """Return the ``float_order`` norm of non-negative gaps, scaled by the largest one."""
    float_scale = float(np.max(arr_gap))
    if not np.isfinite(float_scale):
        return float_scale
    with np.errstate(under="ignore"):
        return float_scale * float(
            np.sum((arr_gap / (float_scale or 1.0)) ** float_order) ** (1.0 / float_order)
        )


@type_checker
def _squared_step(
    arr_result: NDArray[np.float64], *, arr_base: NDArray[np.float64], str_bit: str
) -> NDArray[np.float64]:
    """Square the running result, then multiply by the base when the bit is ``1``."""
    arr_squared = _product(arr_result, arr_right=arr_result)
    return _product(arr_squared, arr_right=arr_base) if str_bit == "1" else arr_squared


@type_checker
def _power(arr_base: NDArray[np.float64], *, int_exponent: int) -> NDArray[np.float64]:
    """Raise a square matrix to a non-negative power by repeated squaring."""
    arr_result = arr_base.copy() if int_exponent else identity(arr_base.shape[0])
    for str_bit in bin(int_exponent)[3:]:
        arr_result = _squared_step(arr_result, arr_base=arr_base, str_bit=str_bit)
    return arr_result


@type_checker
def _signed_base(arr_matrix: NDArray[np.float64], *, int_exponent: int) -> NDArray[np.float64]:
    """Return the matrix, inverted first when the exponent is negative."""
    return inverse(arr_matrix) if int_exponent < 0 else arr_matrix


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
        If the shapes differ or an entry is not finite.
    OverflowError
        If the sum exceeds the float64 range.
    """
    arr_a, arr_b = _finite(arr_left), _finite(arr_right)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"shapes differ: {arr_a.shape} and {arr_b.shape}")
    with np.errstate(over="ignore"):
        arr_out = np.asarray(arr_a + arr_b)
    _require_in_range(arr_out, str_name="sum")
    return arr_out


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

    Raises
    ------
    ValueError
        If an entry or the factor is not finite.
    OverflowError
        If the product exceeds the float64 range.
    """
    with np.errstate(over="ignore", under="ignore"):
        arr_out = np.asarray(_finite(arr_input) * _finite(float_scalar))
    _require_in_range(arr_out, str_name="scalar product")
    return arr_out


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
        If the input is not 2-D or not finite.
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
def matrix_multiply(arr_left: ArrayLike, *, arr_right: ArrayLike) -> NDArray[np.float64]:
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
        If either input is not 2-D or not finite, or the inner dimensions differ.
    OverflowError
        If the product, or an intermediate sum, exceeds the float64 range. Values below the
        range are flushed to zero.
    """
    arr_a, arr_b = _matrix(arr_left), _matrix(arr_right)
    _conformable(arr_a, arr_right=arr_b)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        arr_out = _product(arr_a, arr_right=arr_b)
    _require_in_range(arr_out, str_name="matrix product")
    return arr_out


@type_checker
def matrix_power(arr_matrix: ArrayLike, *, int_exponent: int) -> NDArray[np.float64]:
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
        ``arr_matrix`` to the power ``int_exponent``.

    Raises
    ------
    ValueError
        If the matrix is not square or not finite, or is singular with a negative exponent.
    OverflowError
        If the result, or an intermediate value, overflows float64. Values below the float
        range are flushed to zero, as in ``matrix_multiply``.

    Notes
    -----
    Repeated squaring, as in [1]_.

    References
    ----------
    .. [1] KNUTH, D. E. *The Art of Computer Programming*, v. 2:
       Seminumerical Algorithms. 3rd ed. Reading: Addison-Wesley, 1997.
       ISBN 978-0-201-89684-8. Sec. 4.6.3.
    """
    arr_base = _signed_base(_square(arr_matrix), int_exponent=int_exponent)
    return _trapped(partial(_power, arr_base, int_exponent=abs(int_exponent)))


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
        The determinant; ``+-inf`` when it exceeds the float64 range.

    Raises
    ------
    ValueError
        If the matrix is not square or not finite.
    OverflowError
        If the elimination overflows, a multiplier is below about ``2e-308``, or a product
        below that would be lost onto a zero target, with and without scaling.

    Notes
    -----
    Product of the LU pivots, as in [1]_. The pivot product is kept as mantissa and
    exponent. The matrix is factored as given (a tiny one is scaled up). If that fails it is
    scaled by an exact power of two and factored once more; otherwise ``OverflowError`` is
    raised.

    There is no singularity guard: rounding can leave a singular matrix with a small non-zero
    determinant, so do not test singularity with ``determinant(A) == 0``.

    References
    ----------
    .. [1] GOLUB, G. H.; VAN LOAN, C. F. *Matrix Computations*. 4th ed.
       Baltimore: Johns Hopkins University Press, 2013. ISBN 978-1-4214-0794-4. Chap. 3.
    """
    arr_a = _square(arr_matrix)
    arr_lu, int_sign, int_scale = _with_fallback(
        lambda int_scale: _factor(arr_a, int_scale=int_scale),
        int_scale=_binary_exponent(arr_a),
    )
    arr_mantissas, arr_exponents = np.frexp(np.diag(arr_lu))
    float_mantissa, int_exponent = float(int_sign), int_scale * arr_a.shape[0]
    int_exponent += int(np.sum(arr_exponents))
    for float_factor in arr_mantissas:
        float_mantissa, int_carry = math.frexp(float_mantissa * float(float_factor))
        int_exponent += int_carry
    with np.errstate(over="ignore", under="ignore"):
        return float(np.ldexp(float_mantissa, int_exponent))


@type_checker
def solve(arr_coefficients: ArrayLike, *, arr_constants: ArrayLike) -> NDArray[np.float64]:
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
        If ``A`` is not square, ``b`` does not match, an entry is not finite, or ``A`` is
        singular within ``max(n) * eps * max|A|``.
    OverflowError
        If an intermediate or final value overflows float64, or a non-zero entry gives an
        elimination multiplier below about ``2e-308``. This can happen even when ``x`` itself
        is representable: a loud error is preferred to a wrong value.

    Notes
    -----
    LU with partial pivoting, as in [1]_. The system is solved as given, except that a matrix
    with no entry of 0.5 or more in magnitude is first scaled up with ``b``. If that leaves the
    float64 range, ``A`` and ``b`` are scaled by the same exact power of two and solved again.

    The singularity test is relative to the largest entry of ``A``, so a solvable but badly
    scaled system such as ``diag(1e20, 1)`` is rejected. Rescale rows and columns first:
    divide each equation (row of ``A`` and of ``b``) by its largest magnitude, then each
    column of ``A`` by its largest magnitude, and divide each computed unknown by its column's
    factor. Rows alone are not enough for ``[[1e20, 1], [1e20, 2]]``. The test can also miss a
    nearly singular matrix whose pivots are all large. An unknown below the float64 range comes
    back as zero or subnormal. Products lost below the float range are not checked here, so an
    unknown well inside the range can also come back as zero: with ``A = [[1, 0, 0],
    [0, 1e-15, 1], [1e-25, 0, 1e-15]]`` and ``b = [1e-300, 0, 0]``, ``x[1]`` is 0 instead of
    about ``1e-295``. This is unlike
    in ``determinant`` and ``matrix_rank``.

    References
    ----------
    .. [1] GOLUB, G. H.; VAN LOAN, C. F. *Matrix Computations*. 4th ed.
       Baltimore: Johns Hopkins University Press, 2013. ISBN 978-1-4214-0794-4. Chap. 3.
    """
    arr_a = _square(arr_coefficients)
    arr_b = _constants(arr_a, arr_input=arr_constants)
    arr_columns = arr_b.reshape(arr_b.shape[0], -1)
    arr_x = _with_fallback(
        lambda int_scale: _solve_system(arr_a, arr_constants=arr_columns, int_scale=int_scale),
        int_scale=_binary_exponent(arr_a),
    )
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
        If the matrix is not square, not finite, or singular.
    OverflowError
        If an intermediate or final value overflows float64, or a non-zero entry gives an
        elimination multiplier below about ``2e-308``.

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
def matrix_rank(arr_matrix: ArrayLike, *, float_tolerance: float | None = None) -> int:
    """Return the rank by Gaussian elimination with row pivoting and a tolerance.

    Parameters
    ----------
    arr_matrix : ArrayLike
        Any 2-D matrix.
    float_tolerance : float, optional
        Pivots whose magnitude is at or below this count as zero; must be non-negative. Defaults to
        ``max(shape) * eps * max|a|``.

    Returns
    -------
    int
        The number of pivots found.

    Raises
    ------
    ValueError
        If the input is not 2-D or not finite, or the tolerance is negative or NaN.
    OverflowError
        If the elimination overflows, a multiplier is below about ``2e-308``, or a product
        below that would be lost onto a zero target, with and without scaling.

    Notes
    -----
    Gaussian elimination with pivoting, as in [1]_.

    Counting pivots is not a reliable test of near singularity: a unit upper triangular
    matrix with -1 above the diagonal has all pivots 1 at any size, yet at 60 by 60 it is
    singular to working precision. Even with ``float_tolerance=0``, rounding can absorb a
    tiny entry and lose a pivot, so the count can fall below the exact rank.

    References
    ----------
    .. [1] GOLUB, G. H.; VAN LOAN, C. F. *Matrix Computations*. 4th ed.
       Baltimore: Johns Hopkins University Press, 2013. ISBN 978-1-4214-0794-4.
    """
    arr_a = _matrix(arr_matrix)
    if float_tolerance is not None:
        _non_negative(float_tolerance)
    return _with_fallback(
        lambda int_scale: _count_pivots(
            arr_a, float_tolerance=float_tolerance, int_scale=int_scale
        ),
        int_scale=_binary_exponent(arr_a),
    )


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
        The order ``p``, at least 1; ``inf`` gives the Chebyshev distance. 1 is Manhattan,
        2 is Euclidean. Defaults to 2.

    Returns
    -------
    float
        ``(sum |a_i - b_i|^p)^(1/p)``; ``inf`` when it exceeds the float64 range.

    Raises
    ------
    ValueError
        If the vectors are not non-empty, finite and 1-D of equal length, or the order is
        below 1.
    """
    if not float_order >= 1.0:
        raise ValueError(f"order must be at least 1, got {float_order}")
    arr_a, arr_b = _vectors(arr_left, arr_right=arr_right)
    with np.errstate(over="ignore"):
        arr_gap = np.abs(arr_a - arr_b)
    return _scaled_norm(arr_gap, float_order=float_order)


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
        ``sqrt(sum (a_i - b_i)^2)``; ``inf`` when it exceeds the float64 range.

    Raises
    ------
    ValueError
        If the vectors are not non-empty, finite and 1-D of equal length.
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
        ``2 atan2(|u - v|, |u + v|)`` for the unit vectors ``u`` and ``v``.

    Raises
    ------
    ValueError
        If the vectors are not non-empty, finite and 1-D of equal length, or either is the
        zero vector.

    Notes
    -----
    The formula of [1]_, accurate near 0 and pi where ``arccos`` of the cosine is not.

    References
    ----------
    .. [1] KAHAN, W. *How Futile are Mindless Assessments of Roundoff in Floating-Point
       Computation?* 2006. Sec. 12, "Mangled Angles".
       https://people.eecs.berkeley.edu/~wkahan/Mindless.pdf
    """
    arr_a, arr_b = _vectors(arr_left, arr_right=arr_right)
    with np.errstate(under="ignore"):
        arr_ua, arr_ub = _unit_scaled(arr_a), _unit_scaled(arr_b)
        arr_ua /= np.sqrt(np.sum(arr_ua * arr_ua))
        arr_ub /= np.sqrt(np.sum(arr_ub * arr_ub))
    float_gap = _scaled_norm(np.abs(arr_ua - arr_ub), float_order=2.0)
    float_total = _scaled_norm(np.abs(arr_ua + arr_ub), float_order=2.0)
    return 2.0 * math.atan2(float_gap, float_total)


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
