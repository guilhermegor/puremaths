"""Means, median and mode against hand-computed reference values."""

from collections.abc import Callable

import pytest

from puremaths.statistics.descriptive.central_tendency import (
    arithmetic_mean,
    geometric_mean,
    harmonic_mean,
    median,
    mode,
)


@pytest.mark.parametrize(
    ("fn_mean", "float_expected"),
    [
        (arithmetic_mean, 3.75),
        (geometric_mean, 2.8284271247461903),
        (harmonic_mean, 2.1333333333333333),
    ],
    ids=["arithmetic", "geometric", "harmonic"],
)
def test_mean_of_powers_of_two_matches_reference(
    *, fn_mean: Callable[..., float], float_expected: float
) -> None:
    """Each mean of ``[1, 2, 4, 8]`` equals its closed-form value.

    Parameters
    ----------
    fn_mean : Callable
        The mean under test.
    float_expected : float
        The reference value.
    """
    assert fn_mean([1, 2, 4, 8]) == pytest.approx(float_expected, rel=1e-14)


@pytest.mark.parametrize("fn_mean", [geometric_mean, harmonic_mean], ids=["geometric", "harmonic"])
def test_positive_only_means_reject_zero(*, fn_mean: Callable[..., float]) -> None:
    """A zero observation is refused.

    Parameters
    ----------
    fn_mean : Callable
        The mean under test.
    """
    with pytest.raises(ValueError, match="strictly positive"):
        fn_mean([1.0, 0.0])


@pytest.mark.parametrize(
    "fn_stat", [arithmetic_mean, median, mode], ids=["mean", "median", "mode"]
)
def test_statistic_rejects_empty_input(*, fn_stat: Callable[..., float]) -> None:
    """An empty sample is refused.

    Parameters
    ----------
    fn_stat : Callable
        The statistic under test.
    """
    with pytest.raises(ValueError, match="non-empty"):
        fn_stat([])


def test_arithmetic_mean_is_exact_where_naive_summation_drifts() -> None:
    """Compensated summation keeps the mean of ten ``0.1`` at exactly ``0.1``."""
    assert arithmetic_mean([0.1] * 10) == 0.1


@pytest.mark.parametrize(
    ("list_sample", "float_expected"),
    [
        ([7.0], 7.0),
        ([3, 1, 2], 2.0),
        ([4, 1, 3, 2], 2.5),
        ([5, 5, 5, 1, 9], 5.0),
        ([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], 4.5),
    ],
    ids=["single", "odd", "even", "ties", "reversed"],
)
def test_median_matches_reference(*, list_sample: list[float], float_expected: float) -> None:
    """The median of small samples equals the hand-computed value.

    Parameters
    ----------
    list_sample : list
        The sample.
    float_expected : float
        The reference median.
    """
    assert median(list_sample) == float_expected


def test_median_does_not_modify_its_input() -> None:
    """Quickselect works on a copy."""
    list_sample = [3.0, 1.0, 2.0]
    median(list_sample)
    assert list_sample == [3.0, 1.0, 2.0]


def test_median_of_ten_thousand_descending_values() -> None:
    """A long reversed input still finds the middle."""
    assert median(range(10_000, 0, -1)) == 5000.5


@pytest.mark.parametrize(
    ("list_sample", "float_expected"),
    [([1, 2, 2, 3, 3, 3], 3.0), ([4, 1, 4, 1, 9], 1.0), ([5.5], 5.5)],
    ids=["unique", "tie-smallest-wins", "single"],
)
def test_mode_matches_reference(*, list_sample: list[float], float_expected: float) -> None:
    """The mode is the most frequent value, the smallest on a tie.

    Parameters
    ----------
    list_sample : list
        The sample.
    float_expected : float
        The reference mode.
    """
    assert mode(list_sample) == float_expected


def test_arithmetic_mean_survives_an_overflowing_sum() -> None:
    """Two values near the float maximum average to themselves instead of overflowing."""
    assert arithmetic_mean([1.7e308, 1.7e308]) == 1.7e308


def test_harmonic_mean_of_subnormal_values_is_not_zero() -> None:
    """``1 / 5e-324`` overflows, so the reciprocals are taken relative to the minimum."""
    assert harmonic_mean([5e-324, 5e-324]) == 5e-324
