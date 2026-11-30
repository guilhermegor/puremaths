"""Give a pmf and a support; the moments, cdf and quantiles come from summation."""

# ruff: noqa: PLR6301

import math

from puremaths.probability.interface import DiscreteDistribution


class ThreePoint(DiscreteDistribution):
    """Masses 0.2, 0.3 and 0.5 at the points 1, 2 and 3."""

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``."""
        return {1.0: 0.2, 2.0: 0.3, 3.0: 0.5}.get(x, 0.0)

    def support(self) -> tuple[float, ...]:
        """Return the support points."""
        return (1.0, 2.0, 3.0)


dist = ThreePoint()

assert math.isclose(dist.mean(), 2.3)
assert math.isclose(dist.var(), 0.61)
assert math.isclose(dist.cdf(2.0), 0.5)
assert dist.ppf(0.51) == 3.0
assert dist.median() == 2.0
assert math.isclose(dist.entropy(), 1.0296530140645737)
assert math.isclose(dist.skewness(), -0.5793144075652319)
