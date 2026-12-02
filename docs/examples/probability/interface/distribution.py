"""Implement the abstract surface once and read the generic defaults off a uniform law."""

# ruff: noqa: PLR6301

import math

from puremaths.probability.interface import ContinuousDistribution


class Uniform(ContinuousDistribution):
    """The uniform law on [0, 2]: only the abstract surface is written."""

    def pdf(self, x: float) -> float:
        """Return the density."""
        return 0.5 if 0.0 <= x <= 2.0 else 0.0

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``."""
        return min(max(x / 2.0, 0.0), 1.0)

    def _ppf(self, q: float) -> float:
        """Return the quantile; the public ``ppf`` has already checked ``q``."""
        return 2.0 * q

    def mean(self) -> float:
        """Return the mean."""
        return 1.0

    def var(self) -> float:
        """Return the variance."""
        return 1.0 / 3.0

    def support(self) -> tuple[float, float]:
        """Return the bounds."""
        return (0.0, 2.0)


cls_uniform = Uniform()

assert cls_uniform.sf(0.5) == 0.75
assert cls_uniform.isf(0.25) == 1.5
assert cls_uniform.median() == 1.0
assert cls_uniform.interval(0.5) == (0.5, 1.5)
assert math.isclose(cls_uniform.std(), math.sqrt(1.0 / 3.0))
assert math.isclose(cls_uniform.logcdf(1.0), math.log(0.5))
assert math.isclose(cls_uniform.cumhazard(1.0), math.log(2.0))
