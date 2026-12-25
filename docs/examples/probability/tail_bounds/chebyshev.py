"""At most a quarter of any finite-variance law lies two standard deviations or more away."""

# ruff: noqa: PLR6301

import math

from puremaths.probability.interface import ContinuousDistribution
from puremaths.probability.tail_bounds import chebyshev_bound


class Exponential(ContinuousDistribution):
    """The exponential law with rate 1."""

    def pdf(self, x: float) -> float:
        """Return the density."""
        return 0.0 if x < 0.0 else math.exp(-x)

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``."""
        return 0.0 if x < 0.0 else -math.expm1(-x)

    def _ppf(self, q: float) -> float:
        """Return the quantile."""
        return math.inf if q == 1.0 else -math.log1p(-q)

    def mean(self) -> float:
        """Return the mean."""
        return 1.0

    def var(self) -> float:
        """Return the variance."""
        return 1.0

    def support(self) -> tuple[float, float]:
        """Return the bounds."""
        return (0.0, math.inf)


cls_law = Exponential()

assert chebyshev_bound(cls_law, float_k=2.0) == 0.25
assert cls_law.sf(3.0) <= 0.25
assert chebyshev_bound(cls_law, float_k=0.5) == 1.0
