"""A law on infinitely many points writes its closed forms: trials to the first success."""

# ruff: noqa: PLR6301

import math

from puremaths.probability.interface import DiscreteDistribution


class Geometric(DiscreteDistribution):
    """The geometric law of a fair coin, on 1, 2, 3, ..."""

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``."""
        return 0.5**x if x >= 1.0 and x % 1.0 == 0.0 else 0.0

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``."""
        if math.isnan(x):
            return math.nan
        return 1.0 - 0.5 ** math.floor(x) if 1.0 <= x < math.inf else float(x >= 1.0)

    def _ppf(self, q: float) -> float:
        """Return the quantile; the public ``ppf`` has already checked ``q``."""
        n = math.inf if q == 1.0 else max(1.0, float(math.ceil(math.log1p(-q) / math.log(0.5))))
        return n + (self.cdf(n) < q) - (n > 1.0 and self.cdf(n - 1.0) >= q)

    def mean(self) -> float:
        """Return the mean."""
        return 2.0

    def var(self) -> float:
        """Return the variance."""
        return 2.0

    def support(self) -> tuple[float, float]:
        """Return the bounds."""
        return (1.0, math.inf)


cls_geometric = Geometric()

assert cls_geometric.support() == (1.0, math.inf)
assert cls_geometric.cdf(2.0) == 0.75
assert cls_geometric.cdf(math.inf) == 1.0
assert cls_geometric.pmf(math.inf) == 0.0
assert cls_geometric.median() == 1.0
assert all(cls_geometric.ppf(cls_geometric.cdf(x)) == x for x in range(1, 51))
assert math.isnan(cls_geometric.cdf(math.nan))
assert cls_geometric.interval(0.5) == (1.0, 2.0)
assert math.isclose(cls_geometric.logpmf(2.0), math.log(0.25))
