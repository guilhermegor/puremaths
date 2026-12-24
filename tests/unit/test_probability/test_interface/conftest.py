"""Toy distributions that implement only the abstract surface, so every default is exercised."""

# ruff: noqa: PLR6301

import math

import pytest

from puremaths.probability.interface.continuous_distribution import ContinuousDistribution
from puremaths.probability.interface.discrete_distribution import DiscreteDistribution
from puremaths.probability.interface.finite_discrete_distribution import (
    FiniteDiscreteDistribution,
)


DICT_MASS = {1.0: 0.2, 2.0: 0.3, 3.0: 0.5}


class ToyDiscrete(FiniteDiscreteDistribution):
    """A three-point law with masses 0.2, 0.3 and 0.5, implementing ``pmf`` and ``points``."""

    def pmf(self, x: float) -> float:
        """Return the mass at ``x``, zero off the support."""
        return DICT_MASS.get(x, 0.0)

    def points(self) -> tuple[float, ...]:
        """Return the three points."""
        return tuple(DICT_MASS)


class PointMass(FiniteDiscreteDistribution):
    """A discrete law built from a ``{point: mass}`` dict, in the dict's own order."""

    def __init__(self, dict_mass: dict[float, float]) -> None:
        """Store the masses.

        Parameters
        ----------
        dict_mass : dict[float, float]
            Mass at each support point.
        """
        self._dict_mass = dict_mass

    def pmf(self, x: float) -> float:
        """Return the mass at ``x``, zero off the support."""
        return self._dict_mass.get(x, 0.0)

    def points(self) -> tuple[float, ...]:
        """Return the points in insertion order."""
        return tuple(self._dict_mass)


class RepeatedPoint(PointMass):
    """A law that lists its first point twice."""

    def points(self) -> tuple[float, ...]:
        """Return the points with the first one repeated."""
        tuple_point = super().points()
        return (*tuple_point, tuple_point[0])


class ToyGeometric(DiscreteDistribution):
    """Trials up to the first success of a fair coin: infinitely many points, closed forms."""

    def pmf(self, x: float) -> float:
        """Return ``0.5**x`` at the positive integers."""
        return 0.5**x if x >= 1.0 and x % 1.0 == 0.0 else 0.0

    def cdf(self, x: float) -> float:
        """Return ``1 - 0.5**floor(x)``."""
        return 1.0 - 0.5 ** math.floor(x) if 1.0 <= x < math.inf else float(x >= 1.0)

    def _ppf(self, q: float) -> float:
        """Return ``ceil(log(1 - q) / log(0.5))``, at least 1."""
        n = math.inf if q == 1.0 else max(1.0, float(math.ceil(math.log1p(-q) / math.log(0.5))))
        return n + (self.cdf(n) < q) - (n > 1.0 and self.cdf(n - 1.0) >= q)

    def mean(self) -> float:
        """Return the mean, 2."""
        return 2.0

    def var(self) -> float:
        """Return the variance, 2."""
        return 2.0

    def support(self) -> tuple[float, float]:
        """Return the bounds ``(1, inf)``."""
        return (1.0, math.inf)


class ToyUniform(ContinuousDistribution):
    """The uniform law on ``[0, 2]`` with closed forms for the abstract surface only."""

    def pdf(self, x: float) -> float:
        """Return the density, 1/2 inside ``[0, 2]``."""
        return 0.5 if 0.0 <= x <= 2.0 else 0.0

    def cdf(self, x: float) -> float:
        """Return ``x / 2`` clipped to ``[0, 1]``."""
        return min(max(x / 2.0, 0.0), 1.0)

    def _ppf(self, q: float) -> float:
        """Return ``2 q``."""
        return 2.0 * q

    def mean(self) -> float:
        """Return the mean, 1."""
        return 1.0

    def var(self) -> float:
        """Return the variance, 1/3."""
        return 1.0 / 3.0

    def support(self) -> tuple[float, float]:
        """Return the bounds ``(0, 2)``."""
        return (0.0, 2.0)


@pytest.fixture
def toy_discrete() -> ToyDiscrete:
    """Return the three-point law."""
    return ToyDiscrete()


@pytest.fixture
def toy_geometric() -> ToyGeometric:
    """Return the infinite law."""
    return ToyGeometric()


@pytest.fixture
def class_geometric_without_var() -> type[DiscreteDistribution]:
    """Return an infinite law that leaves ``var`` unwritten."""
    tuple_name = ("pmf", "cdf", "_ppf", "mean", "support")
    return type(
        "NoVar",
        (DiscreteDistribution,),
        {str_name: vars(ToyGeometric)[str_name] for str_name in tuple_name},
    )


@pytest.fixture
def toy_uniform() -> ToyUniform:
    """Return the uniform law on ``[0, 2]``."""
    return ToyUniform()


@pytest.fixture
def unsorted_discrete() -> PointMass:
    """Return a four-point law whose support is listed out of order."""
    return PointMass({0.3: 0.3, 0.1: 0.1, 0.4: 0.4, 0.2: 0.2})


@pytest.fixture
def degenerate_discrete() -> PointMass:
    """Return a one-point law, whose variance is zero."""
    return PointMass({3.0: 1.0})


@pytest.fixture
def empty_discrete() -> PointMass:
    """Return a law with no points at all."""
    return PointMass({})


@pytest.fixture
def infinite_discrete() -> PointMass:
    """Return a law whose points list an infinity."""
    return PointMass({0.0: 0.5, float("inf"): 0.5})


@pytest.fixture
def near_degenerate_discrete() -> PointMass:
    """Return three adjacent floats, whose ``E[X**2] - mu**2`` is slightly negative."""
    float_point = 184.7433736937
    return PointMass(
        {
            math.nextafter(float_point, 0.0): 1 / 3,
            float_point: 1 / 3,
            math.nextafter(float_point, math.inf): 1 / 3,
        }
    )


@pytest.fixture
def twenty_point_discrete() -> PointMass:
    """Return twenty masses of 0.05, whose naive running sum ends above 1."""
    return PointMass({float(i): 0.05 for i in range(20)})


@pytest.fixture
def far_zero_mass_discrete() -> PointMass:
    """Return a certain point and a zero-mass point too large to square."""
    return PointMass({1.0: 1.0, 1e200: 0.0})


@pytest.fixture
def tiny_spread_discrete() -> PointMass:
    """Return two equal masses so close that the variance squared underflows."""
    return PointMass({-1e-100: 0.5, 1e-100: 0.5})


@pytest.fixture
def rare_event_discrete() -> PointMass:
    """Return a two-point law with one mass of 1e-200."""
    return PointMass({0.0: 1.0, 1.0: 1e-200})


@pytest.fixture
def two_point_discrete() -> PointMass:
    """Return masses 0.3 and 0.7, where ``1 - 0.7`` rounds above 0.3."""
    return PointMass({1.0: 0.3, 2.0: 0.7})


@pytest.fixture
def short_sum_discrete() -> PointMass:
    """Return 49 masses of 1/49, whose exact float sum rounds below 1, and a zero mass."""
    return PointMass({**{float(i): 1 / 49 for i in range(49)}, 49.0: 0.0})


@pytest.fixture
def nan_mass_discrete() -> PointMass:
    """Return a law with a NaN mass."""
    return PointMass({1.0: 1.0, 2.0: float("nan")})


@pytest.fixture
def negative_mass_discrete() -> PointMass:
    """Return a law with a negative mass."""
    return PointMass({1.0: 1.5, 2.0: -0.5})


@pytest.fixture
def infinite_mass_discrete() -> PointMass:
    """Return a law with an infinite mass."""
    return PointMass({1.0: 0.5, 2.0: float("inf")})


@pytest.fixture
def excess_mass_discrete() -> PointMass:
    """Return a law whose masses total 1.5."""
    return PointMass({1.0: 0.75, 2.0: 0.75})


@pytest.fixture
def repeated_point_discrete() -> RepeatedPoint:
    """Return a law that lists a point twice."""
    return RepeatedPoint({1.0: 0.25, 2.0: 0.5})


@pytest.fixture
def zero_mass_discrete() -> PointMass:
    """Return a law with one certain point and one zero-mass point."""
    return PointMass({1.0: 1.0, 2.0: 0.0})


@pytest.fixture
def ulp_discrete() -> PointMass:
    """Return an unsorted law where summing in listed order misses the sorted running sum."""
    return PointMass(
        {
            4.34: 0.05280579682322924,
            2.616: 0.2243656521409731,
            3.706: 0.1059725062394166,
            3.357: 0.18849414199968584,
            0.32: 0.1073448025916549,
            3.791: 0.14401213665935114,
            2.955: 0.033940970709553944,
            1.506: 0.14306399283613513,
        }
    )
