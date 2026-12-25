"""Test-only laws: SciPy frozen distributions behind the package interface."""

from collections.abc import Callable

import pytest
from scipy import stats
from scipy.stats.distributions import rv_frozen

from puremaths.probability.interface import ContinuousDistribution


class ScipyLaw(ContinuousDistribution):
    """A SciPy frozen continuous law seen through the package interface."""

    def __init__(self, cls_frozen: rv_frozen) -> None:
        self.cls_frozen = cls_frozen

    def pdf(self, x: float) -> float:
        """Return the density."""
        return float(self.cls_frozen.pdf(x))

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``."""
        return float(self.cls_frozen.cdf(x))

    def mean(self) -> float:
        """Return the mean."""
        return float(self.cls_frozen.mean())

    def var(self) -> float:
        """Return the variance."""
        return float(self.cls_frozen.var())

    def _ppf(self, q: float) -> float:
        """Return the quantile."""
        return float(self.cls_frozen.ppf(q))

    def support(self) -> tuple[float, float]:
        """Return the bounds."""
        float_low, float_high = self.cls_frozen.support()
        return float(float_low), float(float_high)

    def sf(self, x: float) -> float:
        """Return ``P(X > x)`` directly, so a far tail is not ``1 - cdf``."""
        return float(self.cls_frozen.sf(x))


@pytest.fixture
def fn_law() -> Callable[[str], ScipyLaw]:
    """Return a factory of named laws; the t laws keep SciPy's unit scale."""
    dict_frozen = {
        "normal": stats.norm(loc=3.0, scale=2.5),
        "uniform": stats.uniform(loc=-2.0, scale=7.0),
        "exponential": stats.expon(scale=0.5),
        "cauchy": stats.t(1.0),
        "student_infinite_variance": stats.t(1.5),
    }
    return lambda str_name: ScipyLaw(dict_frozen[str_name])


def _two_sided_tail(cls_law: ContinuousDistribution, *, float_k: float) -> float:
    """Return the exact ``P(|X - mean| >= k std)`` of a continuous law."""
    float_distance = float_k * cls_law.std()
    float_below = cls_law.cdf(cls_law.mean() - float_distance)
    return cls_law.sf(cls_law.mean() + float_distance) + float_below


@pytest.fixture
def fn_tail() -> Callable[..., float]:
    """Return the exact two-sided tail function."""
    return _two_sided_tail
