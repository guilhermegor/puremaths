"""Decompositions against NumPy and SciPy, and their reconstruction properties."""

from collections.abc import Callable
from decimal import Decimal, localcontext
import math

import numpy as np
import pytest
from scipy import linalg

from puremaths.linear_algebra.decompositions import (
    cholesky_decomposition,
    condition_number,
    matrix_square_root,
    symmetric_eigendecomposition,
)


LIST_SYMMETRIC_FUNCTIONS = [
    cholesky_decomposition,
    matrix_square_root,
    symmetric_eigendecomposition,
]
LIST_FUNCTIONS = [*LIST_SYMMETRIC_FUNCTIONS, condition_number]
ARRAY_SPD = np.array([[2.0, 1.0], [1.0, 2.0]])


def _random_matrix(int_seed: int) -> np.ndarray:
    cls_rng = np.random.default_rng(int_seed)
    int_size = int(cls_rng.integers(1, 9))
    return cls_rng.standard_normal((int_size, int_size))


def _random_spd(int_seed: int) -> np.ndarray:
    arr_m = _random_matrix(int_seed)
    return arr_m @ arr_m.T + 1e-3 * np.eye(arr_m.shape[0])


def _block_values(arr_block: np.ndarray) -> list[Decimal]:
    a, b, c, d = (Decimal(float(v)) for v in arr_block.ravel())
    cls_total, cls_det = a * a + b * b + c * c + d * d, abs(a * d - b * c)
    cls_root = max(cls_total * cls_total - 4 * cls_det * cls_det, Decimal(0)).sqrt()
    cls_top = ((cls_total + cls_root) / 2).sqrt()
    return [cls_top, cls_det / cls_top]


def _scaled_blocks(int_seed: int) -> tuple[np.ndarray, float]:
    cls_rng = np.random.default_rng(int_seed)
    list_blocks = [
        np.array([[1.0, cls_rng.integers(0, 4)], [1.0, 5.0]])
        * 10.0 ** -float(cls_rng.choice([0, 20, 150, 170, 200, 300]))
        for _ in range(int(cls_rng.integers(2, 4)))
    ]
    int_size = 2 * len(list_blocks)
    arr_matrix = _place_blocks(list_blocks)
    with localcontext(prec=60):
        list_values = [v for arr_block in list_blocks for v in _block_values(arr_block)]
        float_true = float(max(list_values) / min(list_values))
    return arr_matrix[cls_rng.permutation(int_size)][:, cls_rng.permutation(int_size)], float_true


def _place_blocks(list_blocks: list) -> np.ndarray:
    return sum(
        np.kron(np.diag(np.eye(len(list_blocks))[i]), arr_block)
        for i, arr_block in enumerate(list_blocks)
    )


def _known_condition(int_seed: int, *, float_condition: float) -> np.ndarray:
    cls_rng = np.random.default_rng(int_seed)
    arr_left = linalg.qr(cls_rng.standard_normal((5, 5)))[0]
    arr_right = linalg.qr(cls_rng.standard_normal((5, 5)))[0]
    return (arr_left * np.geomspace(1, 1 / float_condition, 5)) @ arr_right


@pytest.mark.parametrize("int_seed", range(100))
def test_cholesky_random_matrix_matches_numpy(*, int_seed: int) -> None:
    """The factor of a random positive definite matrix is the one NumPy finds.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    arr_a = _random_spd(int_seed)

    np.testing.assert_allclose(
        cholesky_decomposition(arr_a),
        np.linalg.cholesky(arr_a),
        rtol=0,
        atol=1e-10 * np.sqrt(np.abs(arr_a).max()),
    )


@pytest.mark.parametrize("int_seed", range(100))
def test_cholesky_random_matrix_reconstructs(*, int_seed: int) -> None:
    """L L^T gives back the matrix.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    arr_a = _random_spd(int_seed)
    arr_lower = cholesky_decomposition(arr_a)

    np.testing.assert_allclose(
        arr_lower @ arr_lower.T, arr_a, rtol=0, atol=1e-14 * np.abs(arr_a).max()
    )


@pytest.mark.parametrize("int_seed", range(100))
def test_eigendecomposition_random_matrix_matches_scipy(*, int_seed: int) -> None:
    """Eigenvalues come out ascending and equal to SciPy's.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    arr_a = _random_matrix(int_seed)
    arr_a += arr_a.T.copy()

    np.testing.assert_allclose(
        symmetric_eigendecomposition(arr_a).array_eigenvalues,
        linalg.eigvalsh(arr_a),
        rtol=0,
        atol=1e-13 * np.abs(arr_a).max(),
    )


@pytest.mark.parametrize("int_seed", range(100))
def test_eigendecomposition_random_matrix_reconstructs(*, int_seed: int) -> None:
    """V Lambda V^T gives back the matrix.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    arr_a = _random_matrix(int_seed)
    arr_a += arr_a.T.copy()
    cls_result = symmetric_eigendecomposition(arr_a)
    arr_v = cls_result.array_eigenvectors

    np.testing.assert_allclose(
        (arr_v * cls_result.array_eigenvalues) @ arr_v.T,
        arr_a,
        rtol=0,
        atol=1e-13 * np.abs(arr_a).max(),
    )


@pytest.mark.parametrize("int_seed", range(100))
def test_eigendecomposition_vectors_are_orthonormal(*, int_seed: int) -> None:
    """V^T V is the identity, also with repeated eigenvalues.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    arr_m = _random_matrix(int_seed)
    arr_a = arr_m[:, :1] @ arr_m[:, :1].T + np.eye(arr_m.shape[0])
    arr_v = symmetric_eigendecomposition(arr_a).array_eigenvectors

    np.testing.assert_allclose(arr_v.T @ arr_v, np.eye(arr_a.shape[0]), rtol=0, atol=1e-13)


@pytest.mark.parametrize("int_seed", range(50))
def test_eigendecomposition_largest_entry_of_each_vector_is_positive(*, int_seed: int) -> None:
    """The sign convention fixes each eigenvector.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    arr_a = _random_matrix(int_seed)
    arr_v = symmetric_eigendecomposition(arr_a + arr_a.T).array_eigenvectors

    assert np.all(np.max(arr_v, axis=0) == np.max(np.abs(arr_v), axis=0))


@pytest.mark.parametrize("int_seed", range(100))
def test_matrix_square_root_of_semi_definite_matrix_squares_back(*, int_seed: int) -> None:
    """S S gives back the matrix, for every rank down to zero.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    arr_m = _random_matrix(int_seed)
    int_rank = int_seed % (arr_m.shape[0] + 1)
    arr_a = arr_m[:, :int_rank] @ arr_m[:, :int_rank].T
    arr_root = matrix_square_root(arr_a)

    np.testing.assert_allclose(
        arr_root @ arr_root, arr_a, rtol=0, atol=1e-13 * max(1.0, np.abs(arr_a).max())
    )


@pytest.mark.parametrize("int_seed", range(50))
def test_matrix_square_root_of_definite_matrix_matches_scipy(*, int_seed: int) -> None:
    """The principal square root is SciPy's ``sqrtm``.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    arr_a = _random_spd(int_seed)

    np.testing.assert_allclose(
        matrix_square_root(arr_a),
        linalg.sqrtm(arr_a).real,
        rtol=0,
        atol=1e-9 * np.sqrt(np.abs(arr_a).max()),
    )


@pytest.mark.parametrize(
    ("float_condition", "float_tolerance"),
    [(1e2, 1e-13), (1e6, 1e-9), (1e10, 1e-5), (1e13, 1e-2)],
)
@pytest.mark.parametrize("int_seed", range(10))
def test_condition_number_known_singular_values_is_accurate(
    *, int_seed: int, float_condition: float, float_tolerance: float
) -> None:
    """The error grows like eps times the condition number, not its square.

    Parameters
    ----------
    int_seed : int
        Seed.
    float_condition : float
        True condition number.
    float_tolerance : float
        Relative tolerance.
    """
    arr_a = _known_condition(int_seed, float_condition=float_condition)

    assert condition_number(arr_a) == pytest.approx(float_condition, rel=float_tolerance)


@pytest.mark.parametrize("int_seed", range(30))
def test_condition_number_random_rectangular_matrix_matches_numpy(*, int_seed: int) -> None:
    """Tall and wide matrices agree with NumPy.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    cls_rng = np.random.default_rng(int_seed)
    arr_a = cls_rng.standard_normal(tuple(cls_rng.integers(1, 8, size=2)))

    assert condition_number(arr_a) == pytest.approx(np.linalg.cond(arr_a), rel=1e-10)


@pytest.mark.parametrize(
    "list_matrix",
    [
        [[1, 2], [2, 4]],
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
        [[0, 0], [0, 0]],
        [[1, 0], [1, 0]],
    ],
)
def test_condition_number_singular_matrix_is_infinite(*, list_matrix: list) -> None:
    """Singular to working precision gives inf.

    Parameters
    ----------
    list_matrix : list
        Singular matrix.
    """
    assert condition_number(list_matrix) == math.inf


def test_condition_number_graded_diagonal_is_exact() -> None:
    """A badly scaled but regular matrix is not called singular."""
    assert condition_number([[1.0, 0.0], [0.0, 1e-20]]) == pytest.approx(1e20, rel=1e-15)


@pytest.mark.parametrize("float_scale", [1e300, 1e-300])
@pytest.mark.parametrize(
    ("fn_compute", "float_power"),
    [
        (cholesky_decomposition, 0.5),
        (matrix_square_root, 0.5),
        (lambda a: symmetric_eigendecomposition(a).array_eigenvalues, 1.0),
        (condition_number, 0.0),
    ],
)
def test_decompositions_extreme_magnitudes_scale_with_the_input(
    *, float_scale: float, fn_compute: Callable[[np.ndarray], object], float_power: float
) -> None:
    """Nothing overflows or vanishes at 1e300 or 1e-300.

    Parameters
    ----------
    float_scale : float
        Factor applied to the matrix.
    fn_compute : Callable[[np.ndarray], object]
        Decomposition.
    float_power : float
        Power of the factor carried by the result.
    """
    np.testing.assert_allclose(
        fn_compute(ARRAY_SPD * float_scale),
        np.multiply(fn_compute(ARRAY_SPD), float_scale**float_power),
        rtol=1e-13,
    )


def test_cholesky_mixed_magnitudes_on_the_diagonal_is_exact() -> None:
    """Rows of very different units factor exactly."""
    arr_got = cholesky_decomposition([[1e300, 0.0], [0.0, 1e-300]])

    np.testing.assert_allclose(arr_got, [[1e150, 0.0], [0.0, 1e-150]], rtol=1e-15)


@pytest.mark.parametrize(
    "list_matrix",
    [
        [[1, 2], [2, 1]],
        [[1, 1], [1, 1]],
        [[0, 0], [0, 1]],
        [[-1, 0], [0, 1]],
        [[1, 1e300], [1e300, 1]],
    ],
)
def test_cholesky_not_positive_definite_raises(*, list_matrix: list) -> None:
    """Indefinite, singular and negative matrices are refused.

    Parameters
    ----------
    list_matrix : list
        Matrix.
    """
    with pytest.raises(ValueError, match="positive definite"):
        cholesky_decomposition(list_matrix)


@pytest.mark.parametrize("list_matrix", [[[1, 2], [2, 1]], [[1e20, 0], [0, -1e6]]])
def test_matrix_square_root_indefinite_matrix_raises(*, list_matrix: list) -> None:
    """A negative eigenvalue or diagonal entry is refused.

    Parameters
    ----------
    list_matrix : list
        Matrix.
    """
    with pytest.raises(ValueError, match="semi-definite"):
        matrix_square_root(list_matrix)


@pytest.mark.parametrize("fn_compute", LIST_SYMMETRIC_FUNCTIONS)
@pytest.mark.parametrize(
    "list_matrix", [[[2, 1], [1.001, 2]], [[1e8, 0], [1e-3, 1e-8]], [[1, 1e308], [-1e308, 1]]]
)
def test_decompositions_asymmetric_matrix_raises(
    *, fn_compute: Callable[[list], object], list_matrix: list
) -> None:
    """Asymmetry beyond the tolerance is never averaged away.

    Parameters
    ----------
    fn_compute : Callable[[list], object]
        Decomposition.
    list_matrix : list
        Matrix.
    """
    with pytest.raises(ValueError, match="not symmetric"):
        fn_compute(list_matrix)


def test_decompositions_rounding_asymmetry_reads_the_lower_triangle() -> None:
    """An upper entry off by rounding changes nothing."""
    np.testing.assert_array_equal(
        cholesky_decomposition([[2.0, 1.0 + 1e-13], [1.0, 2.0]]),
        cholesky_decomposition(ARRAY_SPD),
    )


@pytest.mark.parametrize("fn_compute", LIST_FUNCTIONS)
@pytest.mark.parametrize("list_matrix", [[[np.nan]], [[np.inf]], [], [[[1]]], [1, 2]])
def test_decompositions_malformed_input_raises(
    *, fn_compute: Callable[[list], object], list_matrix: list
) -> None:
    """Non-finite, empty and non-2-D inputs are refused.

    Parameters
    ----------
    fn_compute : Callable[[list], object]
        Decomposition.
    list_matrix : list
        Input.
    """
    with pytest.raises(ValueError, match="matrix|finite"):
        fn_compute(list_matrix)


@pytest.mark.parametrize("fn_compute", [symmetric_eigendecomposition, condition_number])
def test_decompositions_unscalable_entries_raise(*, fn_compute: Callable[[list], object]) -> None:
    """A range of 600 orders cannot be scaled without losing an entry.

    Parameters
    ----------
    fn_compute : Callable[[list], object]
        Decomposition.
    """
    with pytest.raises(ArithmeticError, match="orders of magnitude"):
        fn_compute([[1e300, 0.0], [0.0, 1e-300]])


def test_eigendecomposition_overflowing_eigenvalue_raises() -> None:
    """The largest eigenvalue of an all-huge matrix is beyond float64."""
    with pytest.raises(OverflowError, match="eigenvalue"):
        symmetric_eigendecomposition(np.full((2, 2), 1.5e308))


def test_eigendecomposition_without_convergence_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Running out of sweeps raises instead of returning a partial answer.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Lowers the sweep limit.
    """
    monkeypatch.setattr("puremaths.linear_algebra.decompositions.INT_MAX_SWEEPS", 1)

    with pytest.raises(RuntimeError, match="did not converge"):
        symmetric_eigendecomposition(ARRAY_SPD)


@pytest.mark.parametrize("int_seed", range(200))
def test_condition_number_blocks_of_very_different_scale_is_exact(*, int_seed: int) -> None:
    """Never a wrong finite value: each block has singular values known to 60 digits.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    arr_a, float_true = _scaled_blocks(int_seed)

    assert condition_number(arr_a) == pytest.approx(float_true, rel=1e-12)


@pytest.mark.parametrize(
    ("list_matrix", "float_expected"),
    [
        ([[1, 0, 0], [0, 1e-170, 1e-170], [0, 1e-170, 2e-170]], 2.618033988749895e170),
        ([[1, 1], [1e-20, 2e-20]], 2e20),
        ([[1, 1e-20], [1, 2e-20]], 2e20),
        ([[1e77, 1e-231], [0, 1e-231]], 1e308),
    ],
)
def test_condition_number_graded_rows_or_columns_is_accurate(
    *, list_matrix: list, float_expected: float
) -> None:
    """Rows and columns are treated alike, and tiny norms are not multiplied.

    Parameters
    ----------
    list_matrix : list
        Matrix.
    float_expected : float
        Exact condition number.
    """
    assert condition_number(list_matrix) == pytest.approx(float_expected, rel=1e-12)


def test_condition_number_beyond_float64_raises_overflow() -> None:
    """A ratio of 1.4e309 is the documented overflow, not a failure to converge."""
    with pytest.raises(OverflowError, match="condition number"):
        condition_number([[1e77, 1e-232], [0, 1e-232]])


@pytest.mark.parametrize("fn_compute", [symmetric_eigendecomposition, matrix_square_root])
def test_decompositions_rounding_asymmetry_beside_zero_diagonal_is_accepted(
    *, fn_compute: Callable[[list], object]
) -> None:
    """An asymmetry of 1e-17 of the largest entry is rounding, whatever the diagonal.

    Parameters
    ----------
    fn_compute : Callable[[list], object]
        Decomposition.
    """
    assert fn_compute([[2, 1e-17, 0], [2e-17, 0, 0], [0, 0, 1]]) is not None


def test_matrix_square_root_rounded_zero_on_the_diagonal_is_accepted() -> None:
    """A diagonal of -1e-18 is inside the eigenvalue bound."""
    np.testing.assert_array_equal(matrix_square_root([[1, 0], [0, -1e-18]]), [[1, 0], [0, 0]])


def test_eigendecomposition_results_compare_by_identity() -> None:
    """Array fields have no single truth value, so equality is identity."""
    cls_result = symmetric_eigendecomposition(ARRAY_SPD)

    assert cls_result != symmetric_eigendecomposition(ARRAY_SPD)


@pytest.mark.parametrize("float_top", [1e80, 1e77, 1.0, 1e-70, 1e-80])
@pytest.mark.parametrize(
    "fn_compute",
    [condition_number, lambda a: symmetric_eigendecomposition(a).array_eigenvalues],
)
def test_decompositions_wide_ratio_is_accepted_at_every_scale(
    *, float_top: float, fn_compute: Callable[[np.ndarray], object]
) -> None:
    """A ratio of 1e-230 between entries works whatever the largest one is.

    Parameters
    ----------
    float_top : float
        Largest entry.
    fn_compute : Callable[[np.ndarray], object]
        Decomposition.
    """
    np.testing.assert_allclose(
        fn_compute(np.diag([float_top, float_top * 1e-230])) / fn_compute(np.diag([1.0, 1e-230])),
        fn_compute(np.diag([float_top, float_top])) / fn_compute(np.eye(2)),
        rtol=1e-12,
    )


@pytest.mark.parametrize("float_top", [1e250, 1e100, 1.0])
@pytest.mark.parametrize("fn_compute", [symmetric_eigendecomposition, condition_number])
def test_decompositions_ratio_beyond_the_range_raises_at_every_scale(
    *, float_top: float, fn_compute: Callable[[np.ndarray], object]
) -> None:
    """An entry 2**-1400 of the largest one cannot be kept beside it, at any scale.

    Parameters
    ----------
    float_top : float
        Largest entry, times 2**400.
    fn_compute : Callable[[np.ndarray], object]
        Decomposition.
    """
    float_large = float(np.ldexp(float_top, 400 if float_top <= 1.0 else 0))
    arr_a = np.diag([float_large, float(np.ldexp(float_large, -1400)) * (1 + 2.0**-40)])

    with pytest.raises(ArithmeticError):
        fn_compute(arr_a)


@pytest.mark.parametrize("int_seed", range(200))
def test_matrix_square_root_semi_definite_with_accepted_asymmetry_returns(
    *, int_seed: int
) -> None:
    """Noise of 1e-12 on a singular matrix is not indefiniteness.

    Parameters
    ----------
    int_seed : int
        Seed.
    """
    cls_rng = np.random.default_rng(int_seed)
    arr_b = cls_rng.standard_normal((4, 2))
    arr_a = arr_b @ arr_b.T * (1 + 1e-12 * cls_rng.standard_normal((4, 4)))
    arr_root = matrix_square_root(arr_a)

    np.testing.assert_allclose(
        arr_root @ arr_root, arr_a, rtol=0, atol=1e-10 * np.abs(arr_a).max()
    )


@pytest.mark.parametrize("float_negative", [-1e-6, -1.0])
def test_matrix_square_root_indefinite_with_asymmetry_raises(*, float_negative: float) -> None:
    """Accepted asymmetry does not hide a truly negative eigenvalue.

    Parameters
    ----------
    float_negative : float
        Eigenvalue.
    """
    with pytest.raises(ValueError, match="semi-definite"):
        matrix_square_root([[1.0, 1e-12, 0.0], [2e-12, 1.0, 0.0], [0.0, 0.0, float_negative]])


@pytest.mark.parametrize("int_size", [33, 64])
def test_eigendecomposition_larger_matrix_reconstructs(*, int_size: int) -> None:
    """Odd and even sizes visit every pair.

    Parameters
    ----------
    int_size : int
        Order.
    """
    arr_a = np.random.default_rng(int_size).standard_normal((int_size, int_size))
    arr_a += arr_a.T.copy()
    cls_result = symmetric_eigendecomposition(arr_a)
    arr_v = cls_result.array_eigenvectors

    np.testing.assert_allclose(
        (arr_v * cls_result.array_eigenvalues) @ arr_v.T, arr_a, rtol=0, atol=1e-12
    )
