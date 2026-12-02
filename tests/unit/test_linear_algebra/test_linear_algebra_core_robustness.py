"""Regression tests for overflow, underflow and rejected inputs in the core operations."""

import numpy as np
import pytest

from puremaths.linear_algebra.core import (
    angle_between,
    distance,
    inverse,
    matrix_power,
    matrix_rank,
    solve,
)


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
