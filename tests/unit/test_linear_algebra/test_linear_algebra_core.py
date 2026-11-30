"""Core linear algebra: textbook values, properties and rejected inputs."""

import numpy as np
import pytest

from puremaths.linear_algebra.core import (
    add,
    angle_between,
    determinant,
    distance,
    euclidean_distance,
    identity,
    inverse,
    matrix_multiply,
    matrix_power,
    matrix_rank,
    scalar_multiply,
    shape,
    solve,
    transpose,
)


ARR_A = [[2.0, 1.0, 1.0], [1.0, 3.0, 2.0], [1.0, 0.0, 0.0]]
ARR_B = [[1.0, 2.0, 0.0], [0.0, 1.0, 4.0], [3.0, 0.0, 1.0]]
ARR_SINGULAR = [[1.0, 2.0], [2.0, 4.0]]


def test_add_returns_elementwise_sum() -> None:
    """Elementwise sum of two matrices."""
    np.testing.assert_array_equal(
        add([[1, 2], [3, 4]], arr_right=[[5, 6], [7, 8]]), [[6.0, 8.0], [10.0, 12.0]]
    )


def test_add_rejects_shape_mismatch() -> None:
    """Different shapes raise."""
    with pytest.raises(ValueError, match="shapes differ"):
        add([1, 2], arr_right=[1, 2, 3])


def test_scalar_multiply_scales_every_element() -> None:
    """Every element is scaled."""
    np.testing.assert_array_equal(
        scalar_multiply([[1, 2], [3, 4]], float_scalar=-2.0), [[-2.0, -4.0], [-6.0, -8.0]]
    )


def test_transpose_swaps_axes() -> None:
    """A 2x3 matrix becomes 3x2."""
    np.testing.assert_array_equal(
        transpose([[1, 2, 3], [4, 5, 6]]), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    )


def test_transpose_rejects_vector() -> None:
    """A 1-D input is not a matrix."""
    with pytest.raises(ValueError, match="2-D"):
        transpose([1, 2, 3])


def test_identity_has_unit_diagonal() -> None:
    """Order 2 identity."""
    np.testing.assert_array_equal(identity(2), [[1.0, 0.0], [0.0, 1.0]])


def test_identity_rejects_zero_size() -> None:
    """Size below 1 raises."""
    with pytest.raises(ValueError, match="at least 1"):
        identity(0)


def test_matrix_multiply_matches_hand_product() -> None:
    """[[1,2],[3,4]] times [[5,6],[7,8]] is [[19,22],[43,50]]."""
    np.testing.assert_array_equal(
        matrix_multiply([[1, 2], [3, 4]], arr_right=[[5, 6], [7, 8]]), [[19.0, 22.0], [43.0, 50.0]]
    )


def test_matrix_multiply_rectangular_shape() -> None:
    """(2,3) times (3,1) is (2,1)."""
    assert matrix_multiply([[1, 2, 3], [4, 5, 6]], arr_right=[[1], [0], [1]]).tolist() == [
        [4.0],
        [10.0],
    ]


def test_matrix_multiply_rejects_inner_mismatch() -> None:
    """Incompatible inner dimensions raise."""
    with pytest.raises(ValueError, match="inner dimensions"):
        matrix_multiply([[1, 2]], arr_right=[[1, 2]])


@pytest.mark.parametrize(
    ("int_exponent", "list_expected"),
    [
        (0, [[1.0, 0.0], [0.0, 1.0]]),
        (1, [[1.0, 1.0], [1.0, 0.0]]),
        (10, [[89.0, 55.0], [55.0, 34.0]]),
    ],
)
def test_matrix_power_fibonacci(*, int_exponent: int, list_expected: list) -> None:
    """Powers of the Fibonacci matrix carry Fibonacci numbers.

    Parameters
    ----------
    int_exponent : int
        The exponent.
    list_expected : list
        The literal result.
    """
    np.testing.assert_allclose(
        matrix_power([[1, 1], [1, 0]], int_exponent=int_exponent), list_expected
    )


def test_matrix_power_negative_inverts() -> None:
    """[[2,0],[0,4]] to the power -1 is [[0.5,0],[0,0.25]]."""
    np.testing.assert_allclose(
        matrix_power([[2, 0], [0, 4]], int_exponent=-1), [[0.5, 0.0], [0.0, 0.25]]
    )


def test_matrix_power_rejects_non_square() -> None:
    """A rectangular matrix has no power."""
    with pytest.raises(ValueError, match="square"):
        matrix_power([[1, 2, 3]], int_exponent=2)


@pytest.mark.parametrize(
    ("list_matrix", "float_expected"),
    [
        ([[3.0]], 3.0),
        ([[1, 2], [3, 4]], -2.0),
        ([[0, 1], [1, 0]], -1.0),
        (ARR_A, -1.0),
        (ARR_SINGULAR, 0.0),
    ],
)
def test_determinant_known_values(*, list_matrix: list, float_expected: float) -> None:
    """Determinants pinned to hand-computed values, including a row-swap sign.

    Parameters
    ----------
    list_matrix : list
        The matrix.
    float_expected : float
        Its determinant.
    """
    assert determinant(list_matrix) == pytest.approx(float_expected)


def test_determinant_of_product_is_product_of_determinants() -> None:
    """det(AB) = det(A) det(B), with det(B) = 13."""
    float_product = determinant(matrix_multiply(ARR_A, arr_right=ARR_B))
    assert float_product == pytest.approx(determinant(ARR_A) * determinant(ARR_B))


def test_determinant_matches_numpy_oracle() -> None:
    """Agrees with the oracle ``numpy.linalg.det``."""
    assert determinant(ARR_B) == pytest.approx(float(np.linalg.det(ARR_B)))


def test_solve_vector_known_solution() -> None:
    """The system x + y = 3, x - y = 1 gives (2, 1)."""
    np.testing.assert_allclose(solve([[1, 1], [1, -1]], arr_constants=[3, 1]), [2.0, 1.0])


def test_solve_needs_pivoting() -> None:
    """A zero leading entry is handled by the row swap."""
    np.testing.assert_allclose(solve([[0, 1], [1, 0]], arr_constants=[5, 7]), [7.0, 5.0])


def test_solve_matrix_right_hand_side_keeps_shape() -> None:
    """A (2,2) right-hand side gives a (2,2) solution."""
    assert solve([[2, 0], [0, 2]], arr_constants=[[2, 4], [6, 8]]).tolist() == [
        [1.0, 2.0],
        [3.0, 4.0],
    ]


def test_solve_residual_is_small() -> None:
    """||A x - b|| is at rounding level."""
    arr_x = solve(ARR_A, arr_constants=[1, 2, 3])
    arr_residual = np.asarray(matrix_multiply(ARR_A, arr_right=arr_x.reshape(3, 1))).ravel() - [
        1,
        2,
        3,
    ]
    assert float(np.max(np.abs(arr_residual))) < 1e-12


def test_solve_matches_numpy_oracle() -> None:
    """Agrees with the oracle ``numpy.linalg.solve``."""
    np.testing.assert_allclose(
        solve(ARR_A, arr_constants=[1, 2, 3]), np.linalg.solve(ARR_A, [1, 2, 3])
    )


def test_solve_rejects_singular() -> None:
    """A singular system raises."""
    with pytest.raises(ValueError, match="singular"):
        solve(ARR_SINGULAR, arr_constants=[1, 2])


def test_solve_rejects_wrong_rhs_length() -> None:
    """A right-hand side of the wrong length raises."""
    with pytest.raises(ValueError, match="does not match"):
        solve(ARR_A, arr_constants=[1, 2])


def test_inverse_known_value() -> None:
    """The inverse of [[4,7],[2,6]] = [[0.6,-0.7],[-0.2,0.4]]."""
    np.testing.assert_allclose(inverse([[4, 7], [2, 6]]), [[0.6, -0.7], [-0.2, 0.4]])


def test_inverse_times_matrix_is_identity() -> None:
    """A A^-1 = I."""
    np.testing.assert_allclose(
        matrix_multiply(ARR_A, arr_right=inverse(ARR_A)), identity(3), atol=1e-12
    )


def test_inverse_rejects_singular() -> None:
    """A singular matrix has no inverse."""
    with pytest.raises(ValueError, match="singular"):
        inverse(ARR_SINGULAR)


@pytest.mark.parametrize(
    ("list_matrix", "int_expected"),
    [
        (ARR_SINGULAR, 1),
        (ARR_A, 3),
        ([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 2),
        ([[1, 2, 3], [2, 4, 6]], 1),
        ([[1, 0], [0, 1], [1, 1]], 2),
        ([[0, 0], [0, 0]], 0),
    ],
)
def test_matrix_rank_known_values(*, list_matrix: list, int_expected: int) -> None:
    """Rank of square, rectangular, deficient and zero matrices.

    Parameters
    ----------
    list_matrix : list
        The matrix.
    int_expected : int
        Its rank.
    """
    assert matrix_rank(list_matrix) == int_expected


def test_matrix_rank_explicit_tolerance_drops_small_pivot() -> None:
    """A pivot of 1e-3 counts as zero under tolerance 1e-2."""
    assert matrix_rank([[1, 0], [0, 1e-3]], float_tolerance=1e-2) == 1


@pytest.mark.parametrize(("float_order", "float_expected"), [(1.0, 7.0), (2.0, 5.0)])
def test_distance_minkowski_orders(*, float_order: float, float_expected: float) -> None:
    """Manhattan and Euclidean distance between (0,0) and (3,4).

    Parameters
    ----------
    float_order : float
        The order.
    float_expected : float
        The distance.
    """
    assert distance([0, 0], arr_right=[3, 4], float_order=float_order) == pytest.approx(
        float_expected
    )


def test_distance_rejects_order_below_one() -> None:
    """Orders below 1 are not metrics."""
    with pytest.raises(ValueError, match="order"):
        distance([0], arr_right=[1], float_order=0.5)


def test_euclidean_distance_three_four_five() -> None:
    """The 3-4-5 triangle."""
    assert euclidean_distance([0, 0], arr_right=[3, 4]) == pytest.approx(5.0)


def test_euclidean_distance_rejects_length_mismatch() -> None:
    """Unequal lengths raise."""
    with pytest.raises(ValueError, match="equal length"):
        euclidean_distance([0, 0], arr_right=[1])


@pytest.mark.parametrize(
    ("list_left", "list_right", "float_expected"),
    [
        ([1, 0], [0, 1], np.pi / 2),
        ([1, 0], [1, 0], 0.0),
        ([1, 0], [-1, 0], np.pi),
        ([1, 0], [1, 1], np.pi / 4),
    ],
)
def test_angle_between_known_angles(
    *, list_left: list, list_right: list, float_expected: float
) -> None:
    """Right, zero, straight and 45 degree angles.

    Parameters
    ----------
    list_left : list
        First vector.
    list_right : list
        Second vector.
    float_expected : float
        The angle in radians.
    """
    assert angle_between(list_left, arr_right=list_right) == pytest.approx(float_expected)


def test_angle_between_rejects_zero_vector() -> None:
    """The angle with a zero vector is undefined."""
    with pytest.raises(ValueError, match="zero vector"):
        angle_between([0, 0], arr_right=[1, 1])


@pytest.mark.parametrize(
    ("list_input", "tuple_expected"), [([1, 2, 3], (3,)), ([[1, 2, 3], [4, 5, 6]], (2, 3))]
)
def test_shape_returns_int_tuple(*, list_input: list, tuple_expected: tuple) -> None:
    """Vector and matrix shapes.

    Parameters
    ----------
    list_input : list
        The input.
    tuple_expected : tuple
        Its shape.
    """
    assert shape(list_input) == tuple_expected
