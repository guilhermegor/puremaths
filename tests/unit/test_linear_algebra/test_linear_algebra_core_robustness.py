"""Regression tests for overflow, underflow and rejected inputs in the core operations."""

import numpy as np
import pytest

from puremaths.linear_algebra.core import (
    _with_fallback,
    add,
    angle_between,
    determinant,
    distance,
    inverse,
    matrix_multiply,
    matrix_power,
    matrix_rank,
    scalar_multiply,
    solve,
    transpose,
)


LIST_HUGE = [[1e308, 1e308], [-1e308, 1e308]]


def test_angle_between_huge_parallel_vectors_is_zero() -> None:
    """Parallel vectors of magnitude 1e200 have angle 0, not a silent pi/2."""
    with np.errstate(all="raise"):
        assert angle_between([1e200, 0.0], arr_right=[1e200, 0.0]) == pytest.approx(0.0)


def test_angle_between_tiny_vectors_is_not_a_zero_vector() -> None:
    """Orthogonal vectors of magnitude 1e-200 have angle pi/2, not a zero-vector error."""
    assert angle_between([1e-200, 0.0], arr_right=[0.0, 1e-200]) == pytest.approx(np.pi / 2)


def test_distance_infinite_order_is_chebyshev() -> None:
    """The order-infinity distance between (0,0) and (3,4) is max|a-b| = 4."""
    assert distance([0.0, 0.0], arr_right=[3.0, 4.0], float_order=np.inf) == pytest.approx(4.0)


def test_distance_large_order_does_not_overflow() -> None:
    """Order 400 on a difference of 10 gives 10, not inf."""
    with np.errstate(all="raise"):
        assert distance([0.0], arr_right=[10.0], float_order=400.0) == pytest.approx(10.0)


def test_distance_rejects_nan_order() -> None:
    """A NaN order is rejected instead of returning NaN."""
    with pytest.raises(ValueError, match="order"):
        distance([0.0], arr_right=[1.0], float_order=float("nan"))


def test_distance_order_three_known_value() -> None:
    """Order 3 between (0,0) and (3,4): (27 + 64)^(1/3)."""
    assert distance([0.0, 0.0], arr_right=[3.0, 4.0], float_order=3.0) == pytest.approx(
        91.0 ** (1.0 / 3.0)
    )


def test_distance_of_identical_vectors_is_zero() -> None:
    """Zero scale must not divide by zero."""
    assert distance([1.0, 2.0], arr_right=[1.0, 2.0], float_order=3.0) == 0.0


@pytest.mark.parametrize("float_tolerance", [-1.0, float("nan")])
def test_matrix_rank_rejects_invalid_tolerance(float_tolerance: float) -> None:
    """A negative or NaN tolerance raises instead of dividing by a zero pivot.

    Parameters
    ----------
    float_tolerance : float
        The invalid tolerance.
    """
    with pytest.raises(ValueError, match="tolerance"):
        matrix_rank([[0.0, 0.0], [0.0, 0.0]], float_tolerance=float_tolerance)


def test_matrix_power_does_not_square_past_the_last_bit() -> None:
    """Fibonacci matrix to the 1024th power is finite and raises no overflow."""
    with np.errstate(all="raise"):
        assert matrix_power([[1.0, 1.0], [1.0, 0.0]], int_exponent=1024)[0, 1] > 1e200


def test_matrix_power_negative_exponent_rejects_singular() -> None:
    """A singular matrix has no negative power."""
    with pytest.raises(ValueError, match="singular"):
        matrix_power([[1.0, 2.0], [2.0, 4.0]], int_exponent=-1)


def test_solve_rejects_non_square() -> None:
    """A rectangular coefficient matrix raises."""
    with pytest.raises(ValueError, match="square"):
        solve([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], arr_constants=[1.0, 2.0])


def test_solve_rejects_empty_matrix() -> None:
    """A 0x0 system raises the documented error, not NumPy's zero-size one."""
    with pytest.raises(ValueError, match="non-empty"):
        solve(np.zeros((0, 0)), arr_constants=np.zeros(0))


def test_inverse_rejects_nan_entry() -> None:
    """A NaN entry is rejected instead of propagating silently."""
    with pytest.raises(ValueError, match="finite"):
        inverse([[1.0, float("nan")], [0.0, 1.0]])


def test_distance_rejects_infinite_entry() -> None:
    """An infinite vector entry is rejected."""
    with pytest.raises(ValueError, match="finite"):
        distance([0.0], arr_right=[float("inf")])


def test_solve_near_the_float_limit_is_correct() -> None:
    """Elimination would overflow to inf and give x = (1e-308, 0); the answer is (0, 1)."""
    np.testing.assert_allclose(
        solve(LIST_HUGE, arr_constants=[1e308, 1e308]), [0.0, 1.0], atol=1e-15
    )


def test_inverse_near_the_float_limit_is_correct() -> None:
    """The inverse of s*[[1,1],[-1,1]] is (1/2s)*[[1,-1],[1,1]]."""
    np.testing.assert_allclose(
        inverse(LIST_HUGE), [[5e-309, -5e-309], [5e-309, 5e-309]], rtol=1e-12
    )


def test_solve_unrepresentable_solution_raises() -> None:
    """1 / 5e-324 is beyond float64, so no silent inf."""
    with pytest.raises(OverflowError):
        solve([[5e-324]], arr_constants=[1.0])


@pytest.mark.parametrize(
    ("list_diagonal", "float_expected"),
    [
        ([1e200, 1e200, 1e-300], 1e100),
        ([1e200, 1e200, 1e-200, 1e-200], 1.0),
        ([1e-200, 1e-200, 1e200, 1e200], 1.0),
        ([1e200, 1e200], np.inf),
        ([-1e200, 1e200], -np.inf),
    ],
)
def test_determinant_survives_intermediate_range(
    *, list_diagonal: list, float_expected: float
) -> None:
    """Only the final determinant may leave the float range.

    Parameters
    ----------
    list_diagonal : list
        The diagonal entries.
    float_expected : float
        Their product.
    """
    assert determinant(np.diag(list_diagonal)) == pytest.approx(float_expected)


def test_matrix_rank_near_the_float_limit() -> None:
    """A rank-one matrix at 1e308 stays rank one."""
    assert matrix_rank([[1e308, 1e308], [-1e308, -1e308]]) == 1


@pytest.mark.parametrize("int_exponent", [2, 4])
def test_matrix_power_overflow_raises_at_any_step(int_exponent: int) -> None:
    """Overflow on the last or an earlier step raises the same error.

    Parameters
    ----------
    int_exponent : int
        The exponent.
    """
    with pytest.raises(OverflowError):
        matrix_power([[1e200]], int_exponent=int_exponent)


@pytest.mark.parametrize(
    ("list_right", "float_expected"),
    [([1.0, 1e-9], 1e-9), ([-1.0, 1e-9], np.pi - 1e-9)],
)
def test_angle_between_keeps_small_angles(*, list_right: list, float_expected: float) -> None:
    """Angles near 0 and pi survive; arccos would return exactly 0 and pi.

    Parameters
    ----------
    list_right : list
        The second vector.
    float_expected : float
        The angle in radians.
    """
    float_angle = angle_between([1.0, 0.0], arr_right=list_right)
    assert float_angle == pytest.approx(float_expected, rel=1e-15, abs=1e-18)


@pytest.mark.parametrize("fn_metric", [angle_between, distance])
def test_vector_metrics_reject_empty_input(fn_metric: object) -> None:
    """Empty vectors raise the documented error.

    Parameters
    ----------
    fn_metric : object
        The function under test.
    """
    with pytest.raises(ValueError, match="non-empty"):
        fn_metric([], arr_right=[])


def test_distance_beyond_the_float_range_is_inf() -> None:
    """A gap of 2e308 gives inf, not NaN."""
    assert distance([1e308], arr_right=[-1e308]) == np.inf


def test_add_rejects_nan() -> None:
    """NaN does not pass through add."""
    with pytest.raises(ValueError, match="finite"):
        add([float("nan")], arr_right=[1.0])


def test_scalar_multiply_rejects_nan_factor() -> None:
    """A NaN factor is rejected."""
    with pytest.raises(ValueError, match="finite"):
        scalar_multiply([1.0], float_scalar=float("nan"))


def test_solve_rejects_nan_constants_as_non_finite() -> None:
    """The message names the real problem, not a shape mismatch."""
    with pytest.raises(ValueError, match="finite"):
        solve([[1.0]], arr_constants=[float("nan")])


def test_transpose_rejects_nan_as_non_finite() -> None:
    """A well-shaped NaN matrix is reported as non-finite."""
    with pytest.raises(ValueError, match="must be finite"):
        transpose([[float("nan")]])


ARR_DENSE = np.sin(np.arange(1.0, 37.0) ** 2).reshape(6, 6)
ARR_CONSTANTS = np.cos(np.arange(6.0))


@pytest.mark.parametrize(
    ("fn_ours", "fn_oracle"),
    [
        (
            lambda: solve(ARR_DENSE, arr_constants=ARR_CONSTANTS),
            lambda: np.linalg.solve(ARR_DENSE, ARR_CONSTANTS),
        ),
        (lambda: determinant(ARR_DENSE), lambda: np.linalg.det(ARR_DENSE)),
        (lambda: matrix_rank(ARR_DENSE), lambda: np.linalg.matrix_rank(ARR_DENSE)),
    ],
)
def test_dense_system_matches_numpy_oracle(*, fn_ours: object, fn_oracle: object) -> None:
    """solve, determinant and rank agree with numpy.linalg on a dense 6x6 system.

    Parameters
    ----------
    fn_ours : object
        Call into the module.
    fn_oracle : object
        The same quantity from numpy.linalg.
    """
    np.testing.assert_allclose(fn_ours(), fn_oracle(), rtol=1e-10)


def test_determinant_keeps_tiny_entry_beside_huge_one() -> None:
    """1e308 * 1e-300 is 1e8, not 0 from scaling the small entry away."""
    assert determinant([[1e308, 0.0], [0.0, 1e-300]]) == pytest.approx(1e8)


def test_matrix_rank_keeps_tiny_pivot_beside_huge_one() -> None:
    """Both pivots exceed an explicit zero tolerance."""
    assert matrix_rank([[1e308, 0.0], [0.0, 1e-300]], float_tolerance=0.0) == 2


def test_solve_keeps_tiny_constant_beside_huge_one() -> None:
    """The identity system returns b unchanged across the whole float range."""
    np.testing.assert_allclose(
        solve(np.eye(2), arr_constants=[1e308, 1e-300]), [1e308, 1e-300], rtol=1e-15
    )


@pytest.mark.parametrize(
    "fn_call",
    [
        lambda: add([1e308], arr_right=[1e308]),
        lambda: scalar_multiply([1e308], float_scalar=10.0),
        lambda: matrix_multiply([[1e200, 1e200]], arr_right=[[1e200], [-1e200]]),
    ],
)
def test_elementary_operations_raise_on_overflow(*, fn_call: object) -> None:
    """No silent inf or NaN from finite input.

    Parameters
    ----------
    fn_call : object
        The overflowing call.
    """
    with pytest.raises(OverflowError):
        fn_call()


def test_solve_small_pivot_with_huge_constant_is_representable() -> None:
    """The answer (0, 1e14) is in range even though b / scaled pivot is not."""
    with np.errstate(all="raise"):
        arr_x = solve([[1e308, 0.0], [0.0, 1e294]], arr_constants=[0.0, 1e308])
    np.testing.assert_allclose(arr_x, [0.0, 1e14], rtol=1e-12)


@pytest.mark.parametrize(
    ("fn_call", "float_expected"),
    [
        (lambda: add(2.0, arr_right=3.0), 5.0),
        (lambda: scalar_multiply(2.0, float_scalar=3.0), 6.0),
    ],
)
def test_scalar_inputs_give_a_scalar_array(*, fn_call: object, float_expected: float) -> None:
    """Scalars do not fail inside a private helper.

    Parameters
    ----------
    fn_call : object
        The call with scalar inputs.
    float_expected : float
        Its value.
    """
    assert fn_call() == np.asarray(float_expected)


def test_data_is_not_scaled_unless_the_plain_computation_fails() -> None:
    """Scaling must not be the default: identity(2097) once had rank 0 because it was."""
    assert _with_fallback(lambda int_scale: int_scale, int_scale=2097) == 0


def test_solve_reports_pivot_growth_overflow() -> None:
    """Wilkinson growth 2**1099 overflows; NaN pivots must not pass as a solution."""
    arr_growth = np.eye(1100) - np.tril(np.ones((1100, 1100)), -1)
    arr_growth[:, -1] = 1.0
    with pytest.raises(OverflowError, match="elimination"):
        solve(arr_growth, arr_constants=np.ones(1100))


def test_determinant_raises_when_a_multiplier_underflows() -> None:
    """1e-300 / 1e300 is 0 in float64; returning 0 instead of -1 would be silent."""
    with pytest.raises(OverflowError, match="float64 range"):
        determinant([[1e300, 1e300], [1e-300, 0.0]])


@pytest.mark.parametrize("fn_call", [determinant, matrix_rank])
def test_lost_update_before_huge_pivots_raises(*, fn_call: object) -> None:
    """The determinant is about 0.05; a product lost onto a zero target once gave 0.0.

    Parameters
    ----------
    fn_call : object
        The function under test.
    """
    with pytest.raises(OverflowError, match="float64 range"):
        fn_call(
            [
                [0.5985592951212162, 0.0, -0.09946107543508043],
                [0.0, 0.0, -1.791074584542624e300],
                [-7.851895959805049e300, -4.674206593707221e-302, 1.2310441155517344e307],
            ]
        )


@pytest.mark.parametrize(
    ("list_right", "float_expected"),
    [
        ([1.0, 1e-170], 1e-170),
        ([1.0, 1e-200], 1e-200),
        ([-1.0, 1e-200], np.pi),
    ],
)
def test_angle_between_keeps_tiny_gaps_and_totals(
    *, list_right: list, float_expected: float
) -> None:
    """Squaring a gap of 1e-200 underflows, so the norms must be scaled.

    Parameters
    ----------
    list_right : list
        The second vector.
    float_expected : float
        The angle in radians.
    """
    float_angle = angle_between([1.0, 0.0], arr_right=list_right)
    assert float_angle == pytest.approx(float_expected, rel=1e-15, abs=0.0)


@pytest.mark.parametrize(
    ("fn_call", "float_expected"),
    [
        (lambda: matrix_multiply([[1e-200]], arr_right=[[1e-200]]), 0.0),
        (lambda: determinant(np.diag([1e-200, 1e-200])), 0.0),
        (lambda: scalar_multiply([1e-200], float_scalar=1e-200), 0.0),
        (lambda: distance([0.0, 0.0], arr_right=[1.0, 1e-200]), 1.0),
        (lambda: angle_between([1.0, 1e-200], arr_right=[0.0, 1.0]), np.pi / 2),
    ],
)
def test_underflow_is_silent_even_when_the_caller_raises_on_it(
    *, fn_call: object, float_expected: float
) -> None:
    """A caller's ``np.errstate(under="raise")`` does not leak a FloatingPointError.

    Parameters
    ----------
    fn_call : object
        Call that underflows internally.
    float_expected : float
        Its value, with underflow flushed to zero.
    """
    with np.errstate(under="raise"):
        assert np.all(fn_call() == pytest.approx(float_expected))


def test_matrix_power_of_one_does_not_alias_the_input() -> None:
    """The result is a new array, so writing to it leaves the input alone."""
    arr_input = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert not np.shares_memory(matrix_power(arr_input, int_exponent=1), arr_input)
