"""A law on infinitely many points writes its closed forms: trials to the first success."""

# ruff: noqa: PLR6301

import math

from puremaths.probability.interface import DiscreteDistribution


class Geometric(DiscreteDistribution):
    """The geometric law on 1, 2, 3, ...: trials up to the first success."""

    def __init__(self, float_p: float = 0.5) -> None:
        """Store the success probability, a fair coin by default."""
        if not 0.0 < float_p < 1.0:
            raise ValueError(f"float_p must be in (0, 1), got {float_p}")
        self._float_p = float_p

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``."""
        if math.isnan(x):
            return math.nan
        return self._float_p * (1.0 - self._float_p) ** (x - 1.0) if x % 1.0 == 0.0 < x else 0.0

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``."""
        if math.isnan(x):
            return math.nan
        if not 1.0 <= x < math.inf:
            return float(x >= 1.0)
        return -math.expm1(math.floor(x) * math.log1p(-self._float_p))

    def sf(self, x: float) -> float:
        """Return ``P(X > x)``; ``1 - cdf`` would round to zero far out."""
        if math.isnan(x):
            return math.nan
        if not 1.0 <= x < math.inf:
            return float(x < 1.0)
        return (1.0 - self._float_p) ** math.floor(x)

    def _ppf(self, q: float) -> float:
        """Return the quantile; the public ``ppf`` has already checked ``q``."""
        if q == 1.0:
            return math.inf
        n = max(1.0, float(math.ceil(math.log1p(-q) / math.log1p(-self._float_p))))
        return n + (self.cdf(n) < q) - (n > 1.0 and self.cdf(n - 1.0) >= q)

    def isf(self, q: float) -> float:
        """Return the smallest point whose ``sf`` is at most ``q``."""
        if not 0.0 <= q <= 1.0:
            raise ValueError(f"q must be in [0, 1], got {q}")
        if q == 0.0:
            return math.inf
        n = max(1.0, float(math.ceil(math.log(q) / math.log1p(-self._float_p))))
        return n + (self.sf(n) > q) - (n > 1.0 and self.sf(n - 1.0) <= q)

    def mean(self) -> float:
        """Return the mean."""
        return 1.0 / self._float_p

    def var(self) -> float:
        """Return the variance."""
        return (1.0 - self._float_p) / self._float_p**2

    def support(self) -> tuple[float, float]:
        """Return the bounds."""
        return (1.0, math.inf)


cls_geometric = Geometric()

assert cls_geometric.support() == (1.0, math.inf)
assert math.isclose(cls_geometric.cdf(2.0), 0.75)
assert cls_geometric.cdf(math.inf) == 1.0
assert cls_geometric.pmf(math.inf) == 0.0
assert cls_geometric.median() == 1.0
assert cls_geometric.interval(0.5) == (1.0, 2.0)
assert math.isclose(cls_geometric.logpmf(2.0), math.log(0.25))
assert math.isnan(cls_geometric.pmf(math.nan))

for cls_law in (cls_geometric, Geometric(0.3)):
    assert all(cls_law.ppf(cls_law.cdf(x)) == x for x in range(1, 51))
    assert all(cls_law.isf(cls_law.sf(x)) == x for x in range(1, 51))
