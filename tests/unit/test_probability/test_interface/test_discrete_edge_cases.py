"""``DiscreteDistribution`` edge cases a review found: order, emptiness, degeneracy, infinity."""

import math

import pytest

from puremaths.probability.interface.finite_discrete_distribution import (
    FiniteDiscreteDistribution,
)


def test_cdf_below_support_is_a_float(toy_discrete: FiniteDiscreteDistribution) -> None:
    """An empty sum is ``0.0``, not the int ``0``."""
    assert isinstance(toy_discrete.cdf(0.5), float)


@pytest.mark.parametrize("x", [0.1, 0.2, 0.3, 0.4])
def test_ppf_inverts_cdf_on_an_unsorted_support(
    unsorted_discrete: FiniteDiscreteDistribution, *, x: float
) -> None:
    """``cdf`` and ``ppf`` accumulate in the same sorted order, so they round-trip exactly."""
    assert unsorted_discrete.ppf(unsorted_discrete.cdf(x)) == x


def test_ppf_inverts_cdf_where_listed_order_sums_differently(
    ulp_discrete: FiniteDiscreteDistribution,
) -> None:
    """Measured: summing in listed order made ``ppf(cdf(3.791))`` return the next point."""
    assert ulp_discrete.ppf(ulp_discrete.cdf(3.791)) == 3.791


def test_var_of_a_repeated_point_is_never_negative(
    near_degenerate_discrete: FiniteDiscreteDistribution,
) -> None:
    """The central second moment cannot dip below zero the way ``E[X**2] - mu**2`` does."""
    assert near_degenerate_discrete.var() >= 0.0


def test_std_of_a_repeated_point_does_not_raise(
    near_degenerate_discrete: FiniteDiscreteDistribution,
) -> None:
    """``sqrt`` of the variance is defined for a near-degenerate law."""
    assert near_degenerate_discrete.std() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("name", ["skewness", "kurtosis"])
def test_shape_statistics_of_a_degenerate_law_raise(
    degenerate_discrete: FiniteDiscreteDistribution, *, name: str
) -> None:
    """A zero variance has no standardised moment: a documented ``ValueError``."""
    with pytest.raises(ValueError, match="variance"):
        getattr(degenerate_discrete, name)()


@pytest.mark.parametrize("name", ["mean", "var", "entropy", "median"])
def test_summation_defaults_of_an_empty_support_raise(
    empty_discrete: FiniteDiscreteDistribution, *, name: str
) -> None:
    """An empty support is a clear ``ValueError``, never an ``IndexError``."""
    with pytest.raises(ValueError, match="empty"):
        getattr(empty_discrete, name)()


@pytest.mark.parametrize("name", ["mean", "var", "entropy", "skewness", "kurtosis"])
def test_summation_defaults_refuse_an_infinite_support(
    infinite_discrete: FiniteDiscreteDistribution, *, name: str
) -> None:
    """The error names the method to override."""
    with pytest.raises(ValueError, match=name):
        getattr(infinite_discrete, name)()


def test_median_refuses_an_infinite_support_naming_ppf(
    infinite_discrete: FiniteDiscreteDistribution,
) -> None:
    """``median`` is ``ppf(0.5)``, so ``_ppf`` is the method to override."""
    with pytest.raises(ValueError, match="override _ppf"):
        infinite_discrete.median()


def test_cdf_refuses_an_infinite_support(infinite_discrete: FiniteDiscreteDistribution) -> None:
    """``cdf`` is a summation default too."""
    with pytest.raises(ValueError, match="cdf"):
        infinite_discrete.cdf(1.0)


def test_ppf_of_zero_is_the_first_support_point(toy_discrete: FiniteDiscreteDistribution) -> None:
    """Deliberate divergence from SciPy, whose discrete ``ppf(0)`` is ``lower - 1``."""
    assert toy_discrete.ppf(0.0) == 1.0


def test_isf_reports_the_callers_probability(toy_discrete: FiniteDiscreteDistribution) -> None:
    """``isf(-0.1)`` complains about ``-0.1``, not about ``1.1``."""
    with pytest.raises(ValueError, match=r"-0\.1"):
        toy_discrete.isf(-0.1)


def test_entropy_ignores_zero_mass_points(zero_mass_discrete: FiniteDiscreteDistribution) -> None:
    """``0 * log(0)`` is taken as 0."""
    assert zero_mass_discrete.entropy() == pytest.approx(0.0)


def test_cdf_never_exceeds_one(twenty_point_discrete: FiniteDiscreteDistribution) -> None:
    """Twenty masses of 0.05 accumulate to exactly 1, so ``sf`` is never negative."""
    assert twenty_point_discrete.cdf(19.0) == 1.0


def test_logsf_at_the_last_point_is_negative_infinity(
    twenty_point_discrete: FiniteDiscreteDistribution,
) -> None:
    """A cdf of exactly 1 leaves no survival mass."""
    assert twenty_point_discrete.logsf(19.0) == -math.inf


def test_ppf_inverts_the_cdf_at_the_last_point(
    twenty_point_discrete: FiniteDiscreteDistribution,
) -> None:
    """The public ``ppf`` accepts what ``cdf`` returns."""
    assert twenty_point_discrete.ppf(twenty_point_discrete.cdf(19.0)) == 19.0


@pytest.mark.parametrize(("name", "expected"), [("mean", 1.0), ("var", 0.0)])
def test_zero_mass_points_are_never_raised_to_a_power(
    far_zero_mass_discrete: FiniteDiscreteDistribution, *, name: str, expected: float
) -> None:
    """``1e200**2`` overflows, and its mass is zero."""
    assert getattr(far_zero_mass_discrete, name)() == expected


def test_kurtosis_of_a_tiny_spread(tiny_spread_discrete: FiniteDiscreteDistribution) -> None:
    """Two equal masses have excess kurtosis -2 at any scale."""
    assert tiny_spread_discrete.kurtosis() == pytest.approx(-2.0)


def test_kurtosis_of_a_rare_event(rare_event_discrete: FiniteDiscreteDistribution) -> None:
    """A mass ``p = 1e-200`` has kurtosis ``1 / p``, though ``z**4`` alone overflows."""
    assert rare_event_discrete.kurtosis() == pytest.approx(1e200)


def test_raw_moment_skips_a_zero_mass_point(
    far_zero_mass_discrete: FiniteDiscreteDistribution,
) -> None:
    """``E[X**2]`` is that of the certain point alone."""
    assert far_zero_mass_discrete.moment(2) == 1.0


def test_cdf_of_nan_raises(toy_discrete: FiniteDiscreteDistribution) -> None:
    """NaN is invalid input, as the numerical contract says."""
    with pytest.raises(ValueError, match="NaN"):
        toy_discrete.cdf(math.nan)


def test_entropy_of_a_nan_mass_raises(nan_mass_discrete: FiniteDiscreteDistribution) -> None:
    """A NaN mass is not silently dropped from the sum."""
    with pytest.raises(ValueError, match="finite and non-negative"):
        nan_mass_discrete.entropy()


def test_entropy_of_a_negative_mass_raises(
    negative_mass_discrete: FiniteDiscreteDistribution,
) -> None:
    """A negative probability is a bug upstream, as in ``logpmf``."""
    with pytest.raises(ValueError, match="finite and non-negative"):
        negative_mass_discrete.entropy()


def test_isf_inverts_sf_at_a_step(two_point_discrete: FiniteDiscreteDistribution) -> None:
    """``sf(1)`` is 0.7, so ``isf(0.7)`` is 1 and not the next point."""
    assert two_point_discrete.isf(two_point_discrete.sf(1.0)) == 1.0


def test_cdf_at_the_last_point_reaches_one(
    short_sum_discrete: FiniteDiscreteDistribution,
) -> None:
    """A normalised law leaves no survival mass at its last point."""
    assert short_sum_discrete.cdf(48.0) == 1.0


def test_ppf_of_one_skips_a_trailing_zero_mass(
    short_sum_discrete: FiniteDiscreteDistribution,
) -> None:
    """The quantile of 1 is the last point that carries mass."""
    assert short_sum_discrete.ppf(1.0) == 48.0


@pytest.mark.parametrize(
    ("name", "tuple_argument"),
    [
        ("support", ()),
        ("cdf", (1.0,)),
        ("ppf", (0.5,)),
        ("isf", (0.5,)),
        ("mean", ()),
        ("var", ()),
        ("moment", (2,)),
        ("skewness", ()),
        ("kurtosis", ()),
        ("entropy", ()),
    ],
)
def test_every_summary_refuses_a_negative_mass(
    negative_mass_discrete: FiniteDiscreteDistribution,
    *,
    name: str,
    tuple_argument: tuple,
) -> None:
    """One shared check, so no summary returns a number for an invalid law."""
    with pytest.raises(ValueError, match="finite and non-negative"):
        getattr(negative_mass_discrete, name)(*tuple_argument)


@pytest.mark.parametrize(
    ("str_fixture", "str_message"),
    [
        ("infinite_mass_discrete", "finite and non-negative"),
        ("excess_mass_discrete", "above 1"),
        ("repeated_point_discrete", "listed once"),
    ],
)
def test_an_invalid_law_raises(
    request: pytest.FixtureRequest, *, str_fixture: str, str_message: str
) -> None:
    """Infinite masses, a total above 1 and repeated points are refused."""
    with pytest.raises(ValueError, match=str_message):
        request.getfixturevalue(str_fixture).mean()


@pytest.mark.parametrize(
    ("name", "argument", "expected"), [("cdf", 2.0, 1.0), ("ppf", 1.0, 2.0), ("isf", 0.0, 2.0)]
)
def test_a_total_just_above_one_is_capped(
    slightly_excess_discrete: FiniteDiscreteDistribution,
    *,
    name: str,
    argument: float,
    expected: float,
) -> None:
    """A large-``n`` pmf can overshoot by rounding, which is not an invalid law."""
    assert getattr(slightly_excess_discrete, name)(argument) == expected


def test_a_total_too_far_above_one_raises(
    too_excess_discrete: FiniteDiscreteDistribution,
) -> None:
    """Beyond ``1e-6`` the masses are not probabilities."""
    with pytest.raises(ValueError, match="above 1"):
        too_excess_discrete.cdf(1.0)


@pytest.mark.parametrize(("name", "argument", "expected"), [("ppf", 1.0, 1.0), ("isf", 0.0, 2.0)])
def test_quantiles_around_a_capped_cdf(
    early_full_discrete: FiniteDiscreteDistribution,
    *,
    name: str,
    argument: float,
    expected: float,
) -> None:
    """``ppf`` stops where the capped cdf is 1; ``isf`` still sees the mass above it."""
    assert getattr(early_full_discrete, name)(argument) == expected
