"""``FiniteDiscreteDistribution``: the abstract points and the support derived from them."""

from puremaths.probability.interface.discrete_distribution import DiscreteDistribution
from puremaths.probability.interface.finite_discrete_distribution import (
    FiniteDiscreteDistribution,
)


def test_finite_discrete_distribution_abstract_surface_is_pmf_and_points() -> None:
    """Only ``pmf`` and ``points`` are left abstract: the rest is summation."""
    assert FiniteDiscreteDistribution.__abstractmethods__ == {"pmf", "points"}


def test_finite_discrete_distribution_extends_discrete_distribution() -> None:
    """A finite law is a discrete law."""
    assert issubclass(FiniteDiscreteDistribution, DiscreteDistribution)


def test_support_is_the_smallest_and_largest_point(
    unsorted_discrete: FiniteDiscreteDistribution,
) -> None:
    """The points are listed out of order."""
    assert unsorted_discrete.support() == (0.1, 0.4)
