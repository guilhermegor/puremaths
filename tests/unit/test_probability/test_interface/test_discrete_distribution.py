"""The discrete bases: summation defaults on a toy law (masses 0.2, 0.3, 0.5 at 1, 2, 3)."""

import math

import pytest

from puremaths.probability.interface.discrete_distribution import DiscreteDistribution
from puremaths.probability.interface.finite_discrete_distribution import (
    FiniteDiscreteDistribution,
)


def test_discrete_distribution_leaves_every_summary_abstract() -> None:
    """Nothing here sums over points, so a subclass writes the whole surface."""
    assert DiscreteDistribution.__abstractmethods__ == {
        "pmf",
        "mean",
        "var",
        "cdf",
        "_ppf",
        "_isf",
        "support",
    }


def test_infinite_law_with_closed_forms_instantiates(
    toy_geometric: DiscreteDistribution,
) -> None:
    """The inherited ``interval`` runs on the closed-form quantile."""
    assert toy_geometric.interval(0.5) == (1.0, 2.0)


def test_infinite_law_support_is_its_two_bounds(toy_geometric: DiscreteDistribution) -> None:
    """An unbounded end is ``inf``, as in SciPy."""
    assert toy_geometric.support() == (1.0, math.inf)


def test_infinite_law_missing_a_closed_form_fails_to_instantiate(
    class_geometric_without_var: type[DiscreteDistribution],
) -> None:
    """The error comes at construction, not at the first call."""
    with pytest.raises(TypeError, match="var"):
        class_geometric_without_var()


def test_pmf_sums_to_one(toy_discrete: FiniteDiscreteDistribution) -> None:
    """The masses over the support add to 1."""
    assert sum(toy_discrete.pmf(x) for x in toy_discrete.points()) == pytest.approx(1.0)


def test_logpmf_is_log_of_pmf(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``logpmf(1) = log(0.2)``."""
    assert toy_discrete.logpmf(1.0) == pytest.approx(math.log(0.2))


def test_logpmf_off_support_is_negative_infinity(toy_discrete: FiniteDiscreteDistribution) -> None:
    """Zero mass gives ``-inf``."""
    assert toy_discrete.logpmf(7.0) == -math.inf


def test_mean_is_sum_of_x_p(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``0.2 + 0.6 + 1.5 = 2.3``."""
    assert toy_discrete.mean() == pytest.approx(2.3)


def test_var_is_second_moment_minus_squared_mean(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``5.9 - 2.3**2 = 0.61``."""
    assert toy_discrete.var() == pytest.approx(0.61)


def test_std_is_square_root_of_var(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``sqrt(0.61) = 0.7810249675906654``."""
    assert toy_discrete.std() == pytest.approx(0.7810249675906654)


@pytest.mark.parametrize(("k", "expected"), [(0, 1.0), (1, 2.3), (2, 5.9), (3, 16.1)])
def test_moment_is_raw_moment(
    toy_discrete: FiniteDiscreteDistribution, *, k: int, expected: float
) -> None:
    """``E[X**k]`` for k = 0..3, e.g. ``0.2 + 2.4 + 13.5 = 16.1`` at k = 3."""
    assert toy_discrete.moment(k) == pytest.approx(expected)


def test_skewness_is_standardised_third_central_moment(
    toy_discrete: FiniteDiscreteDistribution,
) -> None:
    """The toy law is skewed to the left."""
    assert toy_discrete.skewness() == pytest.approx(-0.5793144075652319)


def test_kurtosis_is_excess(toy_discrete: FiniteDiscreteDistribution) -> None:
    """The toy law is platykurtic."""
    assert toy_discrete.kurtosis() == pytest.approx(-1.135716205321158)


def test_entropy_is_minus_sum_p_log_p(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``-(0.2 ln 0.2 + 0.3 ln 0.3 + 0.5 ln 0.5) = 1.0296530140645737`` nats."""
    assert toy_discrete.entropy() == pytest.approx(1.0296530140645737)


@pytest.mark.parametrize(
    ("x", "expected"), [(0.5, 0.0), (1.0, 0.2), (2.0, 0.5), (2.5, 0.5), (3.0, 1.0), (9.0, 1.0)]
)
def test_cdf_is_cumulative_sum(
    toy_discrete: FiniteDiscreteDistribution, *, x: float, expected: float
) -> None:
    """The cdf is a right-continuous step function."""
    assert toy_discrete.cdf(x) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("q", "expected"), [(0.0, 1.0), (0.2, 1.0), (0.21, 2.0), (0.5, 2.0), (0.51, 3.0), (1.0, 3.0)]
)
def test_ppf_is_smallest_point_with_cdf_at_least_q(
    toy_discrete: FiniteDiscreteDistribution, *, q: float, expected: float
) -> None:
    """The quantile is the first support point whose cumulative mass reaches ``q``."""
    assert toy_discrete.ppf(q) == expected


@pytest.mark.parametrize("q", [-0.1, 1.1])
def test_ppf_out_of_range_raises(toy_discrete: FiniteDiscreteDistribution, *, q: float) -> None:
    """A probability outside [0, 1] is rejected."""
    with pytest.raises(ValueError, match="q"):
        toy_discrete.ppf(q)


@pytest.mark.parametrize("x", [1.0, 2.0, 3.0])
def test_ppf_inverts_cdf_on_the_support(
    toy_discrete: FiniteDiscreteDistribution, *, x: float
) -> None:
    """``ppf(cdf(x)) == x`` at every support point."""
    assert toy_discrete.ppf(toy_discrete.cdf(x)) == x


def test_sf_plus_cdf_is_one(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``sf(2) + cdf(2) = 1``."""
    assert toy_discrete.sf(2.0) + toy_discrete.cdf(2.0) == pytest.approx(1.0)


def test_isf_is_ppf_of_complement(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``isf(0.3) = ppf(0.7) = 3``."""
    assert toy_discrete.isf(0.3) == 3.0


def test_median_is_ppf_half(toy_discrete: FiniteDiscreteDistribution) -> None:
    """The median of the toy law is 2."""
    assert toy_discrete.median() == 2.0


def test_interval_returns_central_quantiles(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``(ppf(0.25), ppf(0.75)) = (2, 3)``."""
    assert toy_discrete.interval(0.5) == (2.0, 3.0)


def test_logcdf_is_log_of_cdf(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``logcdf(2) = log(0.5)``."""
    assert toy_discrete.logcdf(2.0) == pytest.approx(math.log(0.5))


def test_cumhazard_is_minus_log_sf(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``cumhazard(2) = log 2``."""
    assert toy_discrete.cumhazard(2.0) == pytest.approx(math.log(2.0))


@pytest.mark.parametrize("x", [29.0, 31.0, 50.0])
def test_infinite_law_ppf_inverts_cdf_far_out(
    toy_geometric: DiscreteDistribution, *, x: float
) -> None:
    """The log quotient lands a hair off an integer here."""
    assert toy_geometric.ppf(toy_geometric.cdf(x)) == x


def test_loaded_law_first_mass_is_point_three(loaded_geometric: DiscreteDistribution) -> None:
    """The step where ``1 - (1 - 0.3)`` rounds up."""
    assert loaded_geometric.cdf(1.0) == 0.3


@pytest.mark.parametrize("str_fixture", ["toy_geometric", "loaded_geometric"])
def test_infinite_law_isf_inverts_sf(request: pytest.FixtureRequest, *, str_fixture: str) -> None:
    """``isf(sf(x))`` is ``x`` for the first fifty points."""
    law = request.getfixturevalue(str_fixture)
    assert [law.isf(law.sf(float(x))) for x in range(1, 51)] == list(range(1, 51))
