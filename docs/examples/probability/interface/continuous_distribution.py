"""Give a pdf, a cdf and a quantile; override sf with its closed form to keep the tail exact."""

# ruff: noqa: PLR6301

import math

from puremaths.probability.interface import ContinuousDistribution


class Exponential(ContinuousDistribution):
    """The exponential law with rate 1."""

    def pdf(self, x: float) -> float:
        """Return the density."""
        return 0.0 if x < 0.0 else math.exp(-x)

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``; ``expm1`` keeps precision near zero, NaN stays NaN."""
        return 0.0 if x < 0.0 else -math.expm1(-x)

    def sf(self, x: float) -> float:
        """Return ``exp(-x)``: ``1 - cdf`` would round to zero beyond x = 37."""
        return 1.0 if x < 0.0 else math.exp(-x)

    def isf(self, q: float) -> float:
        """Return ``-log(q)``: ``ppf(1 - q)`` would give ``inf`` for a tiny ``q``."""
        if not 0.0 <= q <= 1.0:
            raise ValueError(f"q must be in [0, 1], got {q}")
        return math.inf if q == 0.0 else -math.log(q)

    def hazard(self, x: float) -> float:
        """Return the constant rate: ``pdf / sf`` is ``0 / 0`` once both underflow."""
        return math.nan if math.isnan(x) else float(x >= 0.0)

    def _ppf(self, q: float) -> float:
        """Return the quantile; the public ``ppf`` has already checked ``q``."""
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


cls_exponential = Exponential()

assert math.isclose(cls_exponential.hazard(2.0), 1.0)
assert math.isclose(cls_exponential.hazard(40.0), 1.0)
assert cls_exponential.hazard(800.0) == 1.0
assert math.isclose(cls_exponential.logpdf(2.0), -2.0)
assert math.isclose(cls_exponential.median(), math.log(2.0))
assert math.isclose(cls_exponential.cumhazard(3.0), 3.0)
assert cls_exponential.ppf(1.0) == math.inf
assert math.isclose(cls_exponential.isf(cls_exponential.sf(40.0)), 40.0)
assert math.isnan(cls_exponential.sf(math.nan))
assert math.isnan(cls_exponential.pdf(math.nan))
