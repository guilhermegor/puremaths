"""Descriptive statistics on large offsets and values near the ends of the float range."""

from collections.abc import Callable

import pytest

from puremaths.statistics.descriptive.central_tendency import arithmetic_mean, median
from puremaths.statistics.descriptive.covariance import (
    correlation,
    covariance,
    covariance_matrix,
)
from puremaths.statistics.descriptive.dispersion import (
    ewma_variance,
    standard_deviation,
    variance,
)
from puremaths.statistics.descriptive.moments import bowley_skewness, kurtosis, skewness
from puremaths.statistics.descriptive.quantiles import quantile


FLOAT_MAX = float.fromhex("0x1.fffffffffffffp+1023")


def test_arithmetic_mean_of_three_maximum_floats_is_that_float() -> None:
    """The overflow fallback must not overflow a second time."""
    assert arithmetic_mean([FLOAT_MAX] * 3) == FLOAT_MAX


def test_median_of_huge_middle_values_does_not_overflow() -> None:
    """The two middle values are averaged without summing past the float range."""
    assert median([1e308, 1e308]) == 1e308


@pytest.mark.parametrize(
    ("list_sample", "int_ddof", "float_expected"),
    [([1e16, 1e16 + 2], 1, 2.0), ([1e154, -1e154, 0.0, 0.0], 0, 5e307)],
    ids=["large-offset", "huge-spread"],
)
def test_variance_at_extreme_magnitudes(
    *, list_sample: list[float], int_ddof: int, float_expected: float
) -> None:
    """Neither a large offset nor a huge spread may corrupt a representable variance.

    Parameters
    ----------
    list_sample : list[float]
        The observations.
    int_ddof : int
        Delta degrees of freedom.
    float_expected : float
        The exact variance.
    """
    assert variance(list_sample, int_ddof=int_ddof) == pytest.approx(float_expected, rel=1e-12)


def test_standard_deviation_is_finite_when_the_variance_overflows() -> None:
    """The deviation fits in a float although the variance does not."""
    float_std = standard_deviation([1e200, -1e200])
    assert float_std == pytest.approx(1.4142135623730951e200, rel=1e-12)


def test_ewma_variance_weights_a_return_before_squaring_overflows() -> None:
    """A weight of 0.001 on the square of 1e155 is about 1e307."""
    array_ewma = ewma_variance([0.0, 1e155], float_decay=0.999)
    assert array_ewma[-1] == pytest.approx(1e307, rel=1e-12)


@pytest.mark.parametrize(
    ("fn_moment", "float_expected"),
    [(skewness, 0.0), (kurtosis, -2.0)],
    ids=["skewness", "kurtosis"],
)
def test_moment_of_two_adjacent_floats_is_symmetric(
    *, fn_moment: Callable[..., float], float_expected: float
) -> None:
    """Two observations are symmetric even when they differ by one ulp.

    Parameters
    ----------
    fn_moment : Callable[..., float]
        The moment estimator.
    float_expected : float
        The value for any two-point sample.
    """
    assert fn_moment([1.0, 1.0000000000000002]) == pytest.approx(float_expected, abs=1e-12)


def test_bowley_skewness_of_huge_symmetric_quartiles_is_zero() -> None:
    """Quartiles near the float limit must not turn into infinity minus infinity."""
    float_skew = bowley_skewness([1e308, 1e308, 1.2e308, 1.4e308, 1.4e308])
    assert float_skew == pytest.approx(0.0, abs=1e-12)


def test_quantile_on_the_fuzz_boundary_stays_inside_the_sample() -> None:
    """A position one fuzz below 2 floors to 2 and must not extrapolate below it."""
    assert quantile([0.0, 1.0, 1e16], float_q=0.5 - 2.0**-51) == 1.0


def test_covariance_keeps_a_small_spread_on_a_large_offset() -> None:
    """The sample variance of 0, 0 and 2 is 4/3 whatever the offset."""
    list_x = [1e16, 1e16, 1e16 + 2]
    assert covariance(list_x, array_y=list_x) == pytest.approx(4.0 / 3.0, rel=1e-12)


def test_correlation_keeps_a_small_spread_on_a_large_offset() -> None:
    """A shifted series stays perfectly correlated with its own spread."""
    float_corr = correlation([1e16, 1e16, 1e16 + 2], array_y=[0, 0, 1])
    assert float_corr == pytest.approx(1.0, rel=1e-12)


def test_covariance_matrix_divides_before_it_overflows() -> None:
    """Half of 2e308 fits in a float although the raw product does not."""
    array_cov = covariance_matrix([[-1e154], [1e154]], int_ddof=0)
    assert array_cov[0, 0] == pytest.approx(1e308, rel=1e-12)


def test_covariance_of_opposite_huge_values_with_tiny_ones_is_finite() -> None:
    """Centring must not overflow on a column spanning the whole float range."""
    float_cov = covariance([-1.7e308, 1.7e308], array_y=[0.0, 1e-300])
    assert float_cov == pytest.approx(1.7e8, rel=1e-12)


@pytest.mark.parametrize(
    ("int_type", "float_q", "float_expected"),
    [(1, 0.07, 7.0), (1, 0.14, 14.0), (1, 0.55, 55.0), (2, 0.07, 7.5)],
    ids=["q07", "q14", "q55", "q07-averaged"],
)
def test_quantile_step_types_absorb_the_rounding_of_the_position(
    *, int_type: int, float_q: float, float_expected: float
) -> None:
    """A position that is an integer up to rounding stays on that integer at ``n = 100``.

    Parameters
    ----------
    int_type : int
        The Hyndman-Fan definition.
    float_q : float
        A percentile whose product with 100 is one ulp above an integer.
    float_expected : float
        The quantile of the integers 1 to 100.
    """
    assert quantile(list(range(1, 101)), float_q=float_q, int_type=int_type) == float_expected


@pytest.mark.parametrize("float_base", [1e16, 1e16 + 2], ids=["base", "shifted"])
def test_bowley_skewness_keeps_its_value_on_a_large_offset(*, float_base: float) -> None:
    """Quartiles ``(b, b, b + 2)`` give exactly 1, whatever the offset ``b``.

    Parameters
    ----------
    float_base : float
        The offset.
    """
    list_sample = [float_base] * 3 + [float_base + 2] * 2
    assert bowley_skewness(list_sample) == 1.0
