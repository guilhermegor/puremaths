"""A unimodal symmetric law has a much smaller two-sided tail than Chebyshev allows."""

# ruff: noqa: PLR6301

import math

from puremaths.probability.interface import ContinuousDistribution
from puremaths.probability.tail_bounds import camp_meidell_bound, chebyshev_bound


class Laplace(ContinuousDistribution):
    """The Laplace law centred at 0 with scale 1."""

    def pdf(self, x: float) -> float:
        """Return the density."""
        return 0.5 * math.exp(-abs(x))

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``."""
        return 0.5 * math.exp(x) if x < 0.0 else 1.0 - 0.5 * math.exp(-x)

    def _ppf(self, q: float) -> float:
        """Return the quantile."""
        float_tail = 2.0 * min(q, 1.0 - q)
        float_distance = math.inf if float_tail == 0.0 else -math.log(float_tail)
        return math.copysign(float_distance, q - 0.5)

    def mean(self) -> float:
        """Return the mean."""
        return 0.0

    def var(self) -> float:
        """Return the variance."""
        return 2.0

    def support(self) -> tuple[float, float]:
        """Return the bounds."""
        return (-math.inf, math.inf)


cls_law = Laplace()
float_exact = 2.0 * cls_law.cdf(-3.0 * cls_law.std())

assert float_exact <= camp_meidell_bound(cls_law, float_k=3.0)
assert camp_meidell_bound(cls_law, float_k=3.0) < chebyshev_bound(cls_law, float_k=3.0)
assert math.isclose(camp_meidell_bound(cls_law, float_k=3.0), 4.0 / 81.0)
