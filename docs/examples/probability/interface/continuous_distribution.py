"""Give a pdf, a cdf and a ppf; the log-density and the hazard rate follow."""

# ruff: noqa: PLR6301

import math

from puremaths.probability.interface import ContinuousDistribution


class Exponential(ContinuousDistribution):
    """The exponential law with rate 1."""

    def pdf(self, x: float) -> float:
        """Return the density."""
        return math.exp(-x) if x >= 0.0 else 0.0

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``."""
        return 1.0 - math.exp(-x) if x >= 0.0 else 0.0

    def ppf(self, q: float) -> float:
        """Return the quantile."""
        return -math.log(1.0 - q)

    def mean(self) -> float:
        """Return the mean."""
        return 1.0

    def var(self) -> float:
        """Return the variance."""
        return 1.0

    def support(self) -> tuple[float, float]:
        """Return the bounds."""
        return (0.0, math.inf)


dist = Exponential()

assert math.isclose(dist.hazard(2.0), 1.0)
assert math.isclose(dist.logpdf(2.0), -2.0)
assert math.isclose(dist.median(), math.log(2.0))
assert math.isclose(dist.cumhazard(3.0), 3.0)
