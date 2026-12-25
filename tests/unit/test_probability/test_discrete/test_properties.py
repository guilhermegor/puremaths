"""Closed forms against summation, large parameters and the book's flaw example."""

from collections.abc import Callable
import math

import pytest

from puremaths.probability.discrete import Bernoulli, Binomial, Geometric, Poisson
from puremaths.probability.interface import DiscreteDistribution, FiniteDiscreteDistribution


@pytest.mark.parametrize("str_method", ["mean", "var", "skewness", "kurtosis"])
@pytest.mark.parametrize("float_p", [0.001, 0.3, 0.5, 0.97])
def test_binomial_closed_form_equals_summation(*, str_method: str, float_p: float) -> None:
    """The overrides agree with the sums over the points that they replace.

    Parameters
    ----------
    str_method : str
        The summary compared.
    float_p : float
        Success probability.
    """
    cls_law = Binomial(40, float_p=float_p)
    float_summed = getattr(FiniteDiscreteDistribution, str_method)(cls_law)
    assert getattr(cls_law, str_method)() == pytest.approx(float_summed, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("str_method", ["mean", "var"])
def test_binomial_is_n_bernoulli_trials(*, str_method: str) -> None:
    """A binomial is a sum of ``n`` Bernoulli trials, so both summaries add up.

    Parameters
    ----------
    str_method : str
        The summary compared.
    """
    float_want = 25 * getattr(Bernoulli(0.3), str_method)()
    assert getattr(Binomial(25, float_p=0.3), str_method)() == pytest.approx(float_want)


@pytest.mark.parametrize(
    "cls_law", [Bernoulli(0.3), Binomial(200, float_p=0.3), Geometric(0.3), Poisson(20.0)]
)
def test_mass_and_tail_sum_to_one(*, cls_law: DiscreteDistribution) -> None:
    """The masses up to 60 plus the tail beyond it are the whole law.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The law under test.
    """
    float_total = math.fsum(cls_law.pmf(k) for k in range(61)) + cls_law.sf(60)
    assert float_total == pytest.approx(1.0, rel=1e-13)


@pytest.mark.parametrize(
    ("fn_got", "float_want"),
    [
        (lambda: Binomial(10**9, float_p=0.5).pmf(500_000_000), 2.5231325213893769e-5),
        (lambda: Binomial(10**9, float_p=0.3).pmf(300_100_000), 1.2591302253046362e-15),
        (lambda: Binomial(10**9, float_p=1e-7).pmf(130), 0.00057525246234319546),
        (lambda: Poisson(1e7).pmf(10**7), 0.00012615662504970279),
        (lambda: Poisson(9.9e7).pmf(99_050_000), 1.319439731817123e-10),
    ],
)
def test_large_parameter_mass(*, fn_got: Callable[[], float], float_want: float) -> None:
    """``pmf`` against 50-digit values computed once with ``mpmath``.

    Parameters
    ----------
    fn_got : Callable[[], float]
        The mass under test.
    float_want : float
        The reference value.
    """
    assert fn_got() == pytest.approx(float_want, rel=2e-11, abs=0.0)


@pytest.mark.parametrize(
    ("fn_got", "float_want", "float_relative"),
    [
        (lambda: Binomial(10**7, float_p=0.3).cdf(2_988_000), 5.9774525222532302e-17, 5e-8),
        (lambda: Binomial(10**7, float_p=0.3).sf(3_004_000), 0.0028873892955112199, 5e-8),
        (lambda: Binomial(10**9, float_p=0.5).cdf(499_874_000), 8.0041207252369009e-16, 1e-5),
        (lambda: Binomial(10**9, float_p=0.5).sf(500_047_000), 0.0014765766766634316, 1e-5),
        (lambda: Poisson(1e7).cdf(9_975_000), 1.2996105758380771e-15, 5e-8),
        (lambda: Poisson(1e7).sf(10_009_500), 0.0013327186759573832, 5e-8),
        (lambda: Poisson(9.9e7).cdf(98_920_000), 4.4438371262238184e-16, 1e-6),
        (lambda: Poisson(9.9e7).sf(99_030_000), 0.0012847768895488336, 1e-6),
    ],
)
def test_large_parameter_tail(
    *, fn_got: Callable[[], float], float_want: float, float_relative: float
) -> None:
    """``cdf`` and ``sf`` against 40-digit sums, at the tolerance the law's page states.

    Parameters
    ----------
    fn_got : Callable[[], float]
        The tail under test.
    float_want : float
        The reference value, computed once with ``mpmath``.
    float_relative : float
        The documented relative error.
    """
    assert fn_got() == pytest.approx(float_want, rel=float_relative, abs=0.0)


@pytest.mark.parametrize("float_p", [1e-17, 1.1e-16])
def test_binomial_tiny_probability_keeps_it_in_the_cdf(*, float_p: float) -> None:
    """``1 - p`` rounds ``p`` away, yet ``P(X = 0) = exp(n log(1 - p))`` stays below 1.

    Parameters
    ----------
    float_p : float
        A success probability that ``1 - p`` cannot hold.
    """
    float_want = math.exp(10**9 * math.log1p(-float_p))
    assert Binomial(10**9, float_p=float_p).cdf(0) == pytest.approx(float_want, rel=1e-13)


def test_binomial_tiny_probability_quantile_passes_the_first_point() -> None:
    """``cdf(0)`` is ``1 - 1e-8``, so a level of ``1 - 5e-9`` needs one success."""
    assert Binomial(10**9, float_p=1e-17).ppf(1.0 - 5e-9) == 1.0


@pytest.mark.parametrize("float_trials", [5.7, 5.0])
def test_binomial_refuses_a_fractional_trial_count(*, float_trials: float) -> None:
    """A ``float`` count is a type error, never truncated.

    Parameters
    ----------
    float_trials : float
        The wrong-typed count.
    """
    with pytest.raises(TypeError, match="int_trials"):
        Binomial(float_trials, float_p=0.5)


@pytest.mark.parametrize(
    ("cls_law", "float_q"),
    [
        (Binomial(10**9, float_p=0.5), 0.5),
        (Binomial(10**9, float_p=1e-6), 1e-12),
        (Poisson(9.9e7), 1.0 - 1e-12),
    ],
)
def test_large_parameter_quantile(*, cls_law: DiscreteDistribution, float_q: float) -> None:
    """At the edge of the domain ``ppf`` still returns the first point reaching ``q``.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        A law at the largest accepted size.
    float_q : float
        The level.
    """
    float_point = cls_law.ppf(float_q)
    assert cls_law.cdf(float_point - 1.0) < float_q <= cls_law.cdf(float_point)


@pytest.mark.parametrize(("str_method", "float_want"), [("pmf", 0.0), ("cdf", 1.0), ("sf", 0.0)])
def test_poisson_far_beyond_the_shapes_of_the_incomplete_gamma(
    *, str_method: str, float_want: float
) -> None:
    """A point above the ``1e8`` shape limit returns its limit instead of raising.

    Parameters
    ----------
    str_method : str
        The method called.
    float_want : float
        The limit.
    """
    assert getattr(Poisson(3.0), str_method)(1e300) == float_want


def test_binomial_log_mass_survives_underflow() -> None:
    """``logpmf`` stays finite where ``pmf`` is too small for ``float64``."""
    assert Binomial(10_000, float_p=0.5).logpmf(0) == pytest.approx(10_000 * math.log(0.5))


def test_binomial_second_raw_moment_sums_over_the_points() -> None:
    """``E[X**2] = var + mean**2`` for three fair trials."""
    assert Binomial(3, float_p=0.5).moment(2) == pytest.approx(3.0)


def test_poisson_from_rate_gives_the_books_mean() -> None:
    """One flaw per 400 m observed over 1000 m: a mean of 2.5."""
    assert Poisson.from_rate(1.0 / 400.0, float_interval=1000.0).mean() == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("str_method", "float_want"), [("mean", 2.5), ("var", 2.5), ("std", math.sqrt(2.5))]
)
def test_poisson_flaw_example_summaries(*, str_method: str, float_want: float) -> None:
    """``E(X)`` and ``sigma^2(X)`` both equal the mean.

    Parameters
    ----------
    str_method : str
        The summary.
    float_want : float
        Its value.
    """
    assert getattr(Poisson(2.5), str_method)() == float_want


def test_poisson_flaw_example_no_flaw() -> None:
    """``P(X = 0) = exp(-2.5)``."""
    assert Poisson(2.5).pmf(0) == pytest.approx(math.exp(-2.5), rel=1e-15)
