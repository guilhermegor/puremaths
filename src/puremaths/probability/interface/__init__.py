"""Distribution interface: the base classes every distribution implements."""

from puremaths.probability.interface.continuous_distribution import ContinuousDistribution
from puremaths.probability.interface.discrete_distribution import DiscreteDistribution
from puremaths.probability.interface.distribution import Distribution
from puremaths.probability.interface.finite_discrete_distribution import (
    FiniteDiscreteDistribution,
)


__all__ = [
    "ContinuousDistribution",
    "DiscreteDistribution",
    "Distribution",
    "FiniteDiscreteDistribution",
]
