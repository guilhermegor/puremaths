"""Give a pmf and the points; the moments, cdf and quantiles come from summation."""

# ruff: noqa: PLR6301

import math

from puremaths.probability.interface import FiniteDiscreteDistribution


class ThreePoint(FiniteDiscreteDistribution):
    """Masses 0.2, 0.3 and 0.5 at the points 1, 2 and 3."""

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``."""
        return {1.0: 0.2, 2.0: 0.3, 3.0: 0.5}.get(x, 0.0)

    def points(self) -> tuple[float, ...]:
        """Return the points."""
        return (1.0, 2.0, 3.0)


cls_three_point = ThreePoint()

assert cls_three_point.support() == (1.0, 3.0)
assert math.isclose(cls_three_point.mean(), 2.3)
assert math.isclose(cls_three_point.var(), 0.61)
assert math.isclose(cls_three_point.cdf(2.0), 0.5)
assert cls_three_point.ppf(0.51) == 3.0
assert cls_three_point.median() == 2.0
assert math.isclose(cls_three_point.entropy(), 1.0296530140645737)
assert math.isclose(cls_three_point.skewness(), -0.5793144075652319)
assert cls_three_point.ppf(0.0) == 1.0
