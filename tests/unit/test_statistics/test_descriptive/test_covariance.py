"""Covariance and correlation against reference values."""

import numpy as np
import pytest

from puremaths.statistics.descriptive.covariance import (
    correlation,
    correlation_matrix,
    covariance,
    covariance_matrix,
)


LIST_X = [1, 2, 3, 4, 5]
LIST_Y = [2, 1, 4, 3, 7]
LIST_DATA = [[1, 2, 0], [2, 1, 1], [3, 4, 5], [4, 3, 2], [5, 7, 9]]


def test_covariance_matches_reference() -> None:
    """The sample covariance of the pair is 3."""
    assert covariance(LIST_X, array_y=LIST_Y) == pytest.approx(3.0, rel=1e-14)


def test_covariance_population_divides_by_n() -> None:
    """With ``ddof=0`` the pair's covariance is 3 * 4 / 5."""
    assert covariance(LIST_X, array_y=LIST_Y, int_ddof=0) == pytest.approx(2.4, rel=1e-14)


def test_correlation_matches_reference() -> None:
    """The pair's Pearson coefficient is 0.8241633836921342."""
    assert correlation(LIST_X, array_y=LIST_Y) == pytest.approx(0.8241633836921342, rel=1e-13)


def test_correlation_of_perfect_line_is_one() -> None:
    """An exact linear relation gives 1."""
    assert correlation(LIST_X, array_y=[3, 5, 7, 9, 11]) == pytest.approx(1.0, rel=1e-14)


def test_covariance_matrix_matches_reference() -> None:
    """The 3x3 sample covariance equals the reference."""
    np.testing.assert_allclose(
        covariance_matrix(LIST_DATA),
        [[2.5, 3.0, 4.75], [3.0, 5.3, 8.05], [4.75, 8.05, 13.3]],
        rtol=1e-13,
    )


def test_correlation_matrix_matches_reference() -> None:
    """The 3x3 correlation equals the reference, with a unit diagonal."""
    np.testing.assert_allclose(
        correlation_matrix(LIST_DATA),
        [
            [1.0, 0.8241633836921342, 0.823754471047914],
            [0.8241633836921342, 1.0, 0.9588090510758779],
            [0.823754471047914, 0.9588090510758779, 1.0],
        ],
        rtol=1e-13,
    )


def test_correlation_rejects_constant_series() -> None:
    """A constant series has no correlation."""
    with pytest.raises(ValueError, match="constant"):
        correlation(LIST_X, array_y=[1, 1, 1, 1, 1])


@pytest.mark.parametrize(
    "list_bad",
    [[1, 2, 3], [[1.0, 2.0]], [[1.0, 2.0], [float("nan"), 1.0]]],
    ids=["one-dimensional", "one-row", "nan"],
)
def test_covariance_matrix_rejects_malformed_data(*, list_bad: list) -> None:
    """Data that is not a finite 2-D array of two rows is refused.

    Parameters
    ----------
    list_bad : list
        The malformed input.
    """
    with pytest.raises(ValueError, match="finite 2-D"):
        covariance_matrix(list_bad)


def test_covariance_matrix_rejects_ddof_equal_to_n() -> None:
    """``n <= ddof`` leaves no degrees of freedom."""
    with pytest.raises(ValueError, match="int_ddof"):
        covariance_matrix([[1.0], [2.0]], int_ddof=2)


def test_covariance_rejects_unequal_lengths() -> None:
    """Series of different length cannot be paired."""
    with pytest.raises(ValueError, match="same length"):
        covariance([1, 2, 3], array_y=[1, 2])


def test_correlation_rejects_constant_series_with_inexact_mean() -> None:
    """A constant series is refused even when its computed mean is off by one ulp."""
    with pytest.raises(ValueError, match="constant"):
        correlation([1, 2, 3], array_y=[0.1] * 3)


def test_covariance_rejects_two_dimensional_series() -> None:
    """Two ``(n, 2)`` inputs are not series, so they are refused rather than mis-stacked."""
    with pytest.raises(ValueError, match="one-dimensional"):
        covariance([[1.0, 2.0], [3.0, 5.0]], array_y=[[2.0, 1.0], [4.0, 3.0]])


@pytest.mark.parametrize(
    "list_x",
    [[1e-200, 2e-200, 3e-200], [1e200, 2e200, 3e200]],
    ids=["underflowing-squares", "overflowing-squares"],
)
def test_correlation_is_scale_invariant_at_extreme_magnitudes(*, list_x: list[float]) -> None:
    """Rescaled ``[1, 2, 3]`` against ``[1, 2, 4]`` keeps ``r = 9 / sqrt(84)``.

    Parameters
    ----------
    list_x : list
        ``[1, 2, 3]`` scaled near the ends of the float range.
    """
    assert correlation(list_x, array_y=[1, 2, 4]) == pytest.approx(9 / 84**0.5, rel=1e-12)


@pytest.mark.filterwarnings("error")
def test_covariance_beside_an_overflowing_variance_emits_no_warning() -> None:
    """Only the returned entry is rescaled, so the variance above float64 is never formed."""
    assert covariance([-1.7e308, 1.7e308], array_y=[0.0, 1e-300]) == pytest.approx(1.7e8)


def test_covariance_beside_an_overflowing_variance_survives_strict_errstate() -> None:
    """The same pair returns its covariance when overflow is configured to raise."""
    with np.errstate(over="raise"):
        float_covariance = covariance([-1.7e308, 1.7e308], array_y=[0.0, 1e-300])
    assert float_covariance == pytest.approx(1.7e8)


def test_covariance_names_the_missing_second_observation() -> None:
    """One paired observation is refused with a message about the count, not the shape."""
    with pytest.raises(ValueError, match="at least two observations"):
        covariance([1.0], array_y=[2.0])
