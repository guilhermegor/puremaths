"""``DiscreteDistribution`` edge cases a review found: order, emptiness, degeneracy, infinity."""

import pytest

from puremaths.probability.interface.discrete_distribution import DiscreteDistribution


def test_cdf_below_support_is_a_float(toy_discrete: DiscreteDistribution) -> None:
    """An empty sum is ``0.0``, not the int ``0``."""
    assert isinstance(toy_discrete.cdf(0.5), float)


@pytest.mark.parametrize("x", [0.1, 0.2, 0.3, 0.4])
def test_ppf_inverts_cdf_on_an_unsorted_support(
    unsorted_discrete: DiscreteDistribution, *, x: float
) -> None:
    """``cdf`` and ``ppf`` accumulate in the same sorted order, so they round-trip exactly."""
    assert unsorted_discrete.ppf(unsorted_discrete.cdf(x)) == x


def test_ppf_inverts_cdf_where_listed_order_sums_differently(
    ulp_discrete: DiscreteDistribution,
) -> None:
    """Measured: summing in listed order made ``ppf(cdf(3.791))`` return the next point."""
    assert ulp_discrete.ppf(ulp_discrete.cdf(3.791)) == 3.791


def test_var_of_a_repeated_point_is_never_negative(
    near_degenerate_discrete: DiscreteDistribution,
) -> None:
    """The central second moment cannot dip below zero the way ``E[X**2] - mu**2`` does."""
    assert near_degenerate_discrete.var() >= 0.0


def test_std_of_a_repeated_point_does_not_raise(
    near_degenerate_discrete: DiscreteDistribution,
) -> None:
    """``sqrt`` of the variance is defined for a near-degenerate law."""
    assert near_degenerate_discrete.std() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("name", ["skewness", "kurtosis"])
def test_shape_statistics_of_a_degenerate_law_raise(
    degenerate_discrete: DiscreteDistribution, *, name: str
) -> None:
    """A zero variance has no standardised moment: a documented ``ValueError``."""
    with pytest.raises(ValueError, match="variance"):
        getattr(degenerate_discrete, name)()


@pytest.mark.parametrize("name", ["mean", "var", "entropy", "median"])
def test_summation_defaults_of_an_empty_support_raise(
    empty_discrete: DiscreteDistribution, *, name: str
) -> None:
    """An empty support is a clear ``ValueError``, never an ``IndexError``."""
    with pytest.raises(ValueError, match="empty"):
        getattr(empty_discrete, name)()


@pytest.mark.parametrize("name", ["mean", "var", "entropy", "skewness", "kurtosis"])
def test_summation_defaults_refuse_an_infinite_support(
    infinite_discrete: DiscreteDistribution, *, name: str
) -> None:
    """The error names the method to override."""
    with pytest.raises(ValueError, match=name):
        getattr(infinite_discrete, name)()


def test_median_refuses_an_infinite_support_naming_ppf(
    infinite_discrete: DiscreteDistribution,
) -> None:
    """``median`` is ``ppf(0.5)``, so ``ppf`` is the method to override."""
    with pytest.raises(ValueError, match="ppf"):
        infinite_discrete.median()


def test_cdf_refuses_an_infinite_support(infinite_discrete: DiscreteDistribution) -> None:
    """``cdf`` is a summation default too."""
    with pytest.raises(ValueError, match="cdf"):
        infinite_discrete.cdf(1.0)


def test_ppf_of_zero_is_the_first_support_point(toy_discrete: DiscreteDistribution) -> None:
    """Deliberate divergence from SciPy, whose discrete ``ppf(0)`` is ``lower - 1``."""
    assert toy_discrete.ppf(0.0) == 1.0


def test_isf_reports_the_callers_probability(toy_discrete: DiscreteDistribution) -> None:
    """``isf(-0.1)`` complains about ``-0.1``, not about ``1.1``."""
    with pytest.raises(ValueError, match=r"-0\.1"):
        toy_discrete.isf(-0.1)


def test_entropy_ignores_zero_mass_points(zero_mass_discrete: DiscreteDistribution) -> None:
    """``0 * log(0)`` is taken as 0."""
    assert zero_mass_discrete.entropy() == pytest.approx(0.0)
