"""Ordinary, well-conditioned inputs must return a value: a needless error is a defect."""

import numpy as np
import pytest

from puremaths.linear_algebra.core import determinant, inverse, matrix_power, solve


LIST_TINY_OFF_DIAGONAL = [[1.0, 1e-200], [1e-200, 1.0]]
ARR_TRIDIAGONAL = 4.0 * np.eye(600) - np.eye(600, k=1) - np.eye(600, k=-1)


def _dominant_with_tiny_entries(int_seed: int, *, int_n: int) -> np.ndarray:
    """Return a diagonally dominant matrix with about 30% of entries in 1e-200 to 1e-20."""
    cls_rng = np.random.default_rng(int_seed)
    arr_shape = (int_n, int_n)
    arr_tiny = np.sign(cls_rng.uniform(-1.0, 1.0, arr_shape)) * 10.0 ** cls_rng.uniform(
        -200.0, -20.0, arr_shape
    )
    arr_out = np.where(
        cls_rng.random(arr_shape) < 0.3, arr_tiny, cls_rng.uniform(-1.0, 1.0, arr_shape)
    )
    return arr_out + int_n * np.eye(int_n)


@pytest.mark.parametrize(
    ("fn_ours", "arr_expected"),
    [
        (
            lambda: solve(LIST_TINY_OFF_DIAGONAL, arr_constants=[1.0, 1.0]),
            np.array([1.0, 1.0]),
        ),
        (lambda: determinant(LIST_TINY_OFF_DIAGONAL), np.array(1.0)),
        (
            lambda: matrix_power([[0.5, 0.5], [0.0, 1.0]], int_exponent=2048),
            np.array([[0.0, 1.0], [0.0, 1.0]]),
        ),
        (lambda: inverse(ARR_TRIDIAGONAL), np.linalg.inv(ARR_TRIDIAGONAL)),
    ],
)
def test_ordinary_input_returns_the_value(*, fn_ours: object, arr_expected: np.ndarray) -> None:
    """Harmless underflow does not raise.

    Parameters
    ----------
    fn_ours : object
        Call into the module.
    arr_expected : np.ndarray
        The value.
    """
    np.testing.assert_allclose(fn_ours(), arr_expected, rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize("int_n", [2, 5, 20, 60])
@pytest.mark.parametrize("int_seed", range(5))
@pytest.mark.parametrize(
    ("fn_ours", "fn_oracle"),
    [
        (
            lambda a: solve(a, arr_constants=a[:, 0] + 1.0),
            lambda a: np.linalg.solve(a, a[:, 0] + 1.0),
        ),
        (determinant, np.linalg.det),
        (inverse, np.linalg.inv),
    ],
)
def test_tiny_entries_match_numpy(
    *, fn_ours: object, fn_oracle: object, int_seed: int, int_n: int
) -> None:
    """Well-conditioned matrices with tiny entries agree with numpy.linalg.

    Parameters
    ----------
    fn_ours : object
        Call into the module.
    fn_oracle : object
        The same quantity from numpy.linalg.
    int_seed : int
        Seed of the matrix.
    int_n : int
        Its order.
    """
    arr_matrix = _dominant_with_tiny_entries(int_seed, int_n=int_n)
    np.testing.assert_allclose(fn_ours(arr_matrix), fn_oracle(arr_matrix), rtol=1e-10, atol=1e-15)


def test_huge_coefficient_is_rejected_not_answered_with_zero() -> None:
    """x1 is -1e-100; the system is far outside the singularity tolerance, so it raises."""
    with pytest.raises(ValueError, match="singular"):
        solve([[1.0, 1e300], [0.0, 1e200]], arr_constants=[0.0, 1e-200])


ARR_POINTS = np.arange(60.0)
ARR_RAW_KERNEL = np.exp(-2.0 * (ARR_POINTS[:, None] - ARR_POINTS[None, :]) ** 2)
FLOAT_SMALLEST_NORMAL = float(np.finfo(np.float64).smallest_normal)
ARR_KERNEL = np.where(ARR_RAW_KERNEL >= FLOAT_SMALLEST_NORMAL, ARR_RAW_KERNEL, 0.0)


@pytest.mark.parametrize(
    ("fn_ours", "fn_oracle"),
    [
        (
            lambda: solve(ARR_KERNEL, arr_constants=np.cos(ARR_POINTS)),
            lambda: np.linalg.solve(ARR_KERNEL, np.cos(ARR_POINTS)),
        ),
        (lambda: inverse(ARR_KERNEL), lambda: np.linalg.inv(ARR_KERNEL)),
    ],
)
def test_gaussian_kernel_returns_the_value(*, fn_ours: object, fn_oracle: object) -> None:
    """Far entries are tiny or exactly zero, which is ordinary input.

    Parameters
    ----------
    fn_ours : object
        Call into the module.
    fn_oracle : object
        The same quantity from numpy.linalg.
    """
    np.testing.assert_allclose(fn_ours(), fn_oracle(), rtol=1e-10, atol=1e-15)


def test_subnormal_kernel_entries_raise_instead_of_returning() -> None:
    """Known limit: a subnormal entry gives a subnormal multiplier, which is refused.

    The subnormal entries are set to an exact power of two: the last bit of ``np.exp`` differs
    between math libraries and would change which refusal is raised.
    """
    arr_kernel = np.where(
        (ARR_RAW_KERNEL > 0.0) & (ARR_RAW_KERNEL < FLOAT_SMALLEST_NORMAL),
        2.0**-1040,
        ARR_RAW_KERNEL,
    )
    with pytest.raises(OverflowError, match="multiplier"):
        solve(arr_kernel, arr_constants=np.cos(ARR_POINTS))
