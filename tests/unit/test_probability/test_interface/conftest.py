"""Toy distributions that implement only the abstract surface, so every default is exercised."""

# ruff: noqa: PLR6301

import pytest

from puremaths.probability.interface.continuous_distribution import ContinuousDistribution
from puremaths.probability.interface.discrete_distribution import DiscreteDistribution


DICT_MASS = {1.0: 0.2, 2.0: 0.3, 3.0: 0.5}


class ToyDiscrete(DiscreteDistribution):
    """A three-point law with masses 0.2, 0.3 and 0.5, implementing ``pmf`` and ``support``."""

    def pmf(self, x: float) -> float:
        """Return the mass at ``x``, zero off the support."""
        return DICT_MASS.get(x, 0.0)

    def support(self) -> tuple[float, ...]:
        """Return the three support points."""
        return tuple(DICT_MASS)


class ToyUniform(ContinuousDistribution):
    """The uniform law on ``[0, 2]`` with closed forms for the abstract surface only."""

    def pdf(self, x: float) -> float:
        """Return the density, 1/2 inside ``[0, 2]``."""
        return 0.5 if 0.0 <= x <= 2.0 else 0.0

    def cdf(self, x: float) -> float:
        """Return ``x / 2`` clipped to ``[0, 1]``."""
        return min(max(x / 2.0, 0.0), 1.0)

    def ppf(self, q: float) -> float:
        """Return ``2 q``."""
        return 2.0 * q

    def mean(self) -> float:
        """Return the mean, 1."""
        return 1.0

    def var(self) -> float:
        """Return the variance, 1/3."""
        return 1.0 / 3.0

    def support(self) -> tuple[float, float]:
        """Return the bounds ``(0, 2)``."""
        return (0.0, 2.0)


@pytest.fixture
def toy_discrete() -> ToyDiscrete:
    """Return the three-point law."""
    return ToyDiscrete()


@pytest.fixture
def toy_uniform() -> ToyUniform:
    """Return the uniform law on ``[0, 2]``."""
    return ToyUniform()
