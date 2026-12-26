"""What the base classes refuse or keep for every law: NaN, infinities, tails, moments."""

import math

import pytest

from puremaths.probability.continuous import NormalDistribution
from puremaths.probability.discrete import Bernoulli, Binomial, Geometric, Poisson
from puremaths.probability.interface import Distribution, FiniteDiscreteDistribution
from tests.unit.test_probability.test_interface.conftest import PointMass, ToyGeometric


LIST_LAWS = [
    NormalDistribution(float_mean=0.0, float_std=1.0),
    Bernoulli(0.5),
    Binomial(10, float_p=0.5),
    Geometric(0.5),
    Poisson(3.0),
    PointMass({1.0: 0.5, 2.0: 0.5}),
    ToyGeometric(),
]
LIST_METHODS = ["cdf", "sf", "logcdf", "logsf", "cumhazard"]
DICT_OWN = {True: ["pmf", "logpmf"], False: ["pdf", "logpdf", "hazard"]}
LIST_CALLS = [
    (cls_law, str_method)
    for cls_law in LIST_LAWS
    for str_method in LIST_METHODS + DICT_OWN[hasattr(cls_law, "pmf")]
]


@pytest.mark.parametrize(("cls_law", "str_method"), LIST_CALLS)
def test_every_point_method_refuses_nan(cls_law: Distribution, *, str_method: str) -> None:
    """NaN raises from the abstract methods, the overrides and the defaults alike.

    Parameters
    ----------
    cls_law : Distribution
        A law.
    str_method : str
        A method of one point.
    """
    with pytest.raises(ValueError, match="NaN"):
        getattr(cls_law, str_method)(math.nan)


@pytest.mark.parametrize("cls_law", LIST_LAWS)
def test_every_law_still_accepts_the_infinities(cls_law: Distribution) -> None:
    """``cdf`` takes its limits there.

    Parameters
    ----------
    cls_law : Distribution
        A law.
    """
    assert (cls_law.cdf(-math.inf), cls_law.cdf(math.inf)) == (0.0, 1.0)


@pytest.fixture
def cls_thin_tail() -> FiniteDiscreteDistribution:
    """Return a law with an upper mass of 1e-20."""
    return PointMass({1.0: 1.0, 2.0: 1e-20})


def test_finite_sf_keeps_a_tail_below_the_rounding_of_one(
    cls_thin_tail: FiniteDiscreteDistribution,
) -> None:
    """``1 - cdf`` would give 0."""
    assert cls_thin_tail.sf(1.0) == 1e-20


@pytest.mark.parametrize(("float_q", "float_expected"), [(1e-19, 1.0), (1e-21, 2.0), (0.0, 2.0)])
def test_finite_isf_follows_the_thin_tail(
    cls_thin_tail: FiniteDiscreteDistribution, *, float_q: float, float_expected: float
) -> None:
    """``isf`` reads the same sums as ``sf``.

    Parameters
    ----------
    cls_thin_tail : FiniteDiscreteDistribution
        The law.
    float_q : float
        An upper probability.
    float_expected : float
        The smallest point with ``sf <= q``.
    """
    assert cls_thin_tail.isf(float_q) == float_expected


@pytest.mark.parametrize(("float_x", "float_expected"), [(0.0, 1.0), (1.0, 0.25), (9.0, 0.0)])
def test_finite_sf_of_a_law_short_of_one(float_x: float, *, float_expected: float) -> None:
    """Below the support it is 1; above a point it is the mass that is there.

    Parameters
    ----------
    float_x : float
        The point.
    float_expected : float
        The survival there.
    """
    assert PointMass({1.0: 0.5, 2.0: 0.25}).sf(float_x) == float_expected


def test_negative_moment_order_raises(cls_thin_tail: FiniteDiscreteDistribution) -> None:
    """``x**-1`` is not a raw moment of this contract."""
    with pytest.raises(ValueError, match="non-negative"):
        cls_thin_tail.moment(-1)
