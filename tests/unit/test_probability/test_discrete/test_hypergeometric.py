"""The hypergeometric law against exact fractions, SciPy and the binomial."""

from fractions import Fraction
from itertools import accumulate
import math

import pytest
from scipy import stats

from puremaths.probability.discrete import Binomial, Hypergeometric
from puremaths.probability.interface import FiniteDiscreteDistribution


LIST_SMALL = [(10, 4, 3), (50, 20, 45), (300, 150, 299), (5000, 7, 4000), (2000, 900, 700)]
INT_MINIMUM = 300


def _exact(int_population: int, *, int_successes: int, int_draws: int) -> dict[str, list]:
    """Return ``pmf``, ``cdf`` and ``sf`` over the support as exact fractions."""
    int_low = max(0, int_draws - (int_population - int_successes))
    int_total = math.comb(int_population, int_draws)
    list_mass = [
        Fraction(
            math.comb(int_successes, k) * math.comb(int_population - int_successes, int_draws - k),
            int_total,
        )
        for k in range(int_low, min(int_draws, int_successes) + 1)
    ]
    list_below = list(accumulate(list_mass))
    return {"pmf": list_mass, "cdf": list_below, "sf": [1 - value for value in list_below]}


def test_the_exact_comparison_is_not_empty() -> None:
    """The small populations give enough values."""
    int_values = sum(
        len(_exact(big, int_successes=succ, int_draws=draws)["pmf"])
        for big, succ, draws in LIST_SMALL
    )
    assert int_values >= INT_MINIMUM


def _pairs(str_method: str, *, tuple_law: tuple[int, int, int]) -> list[tuple[float, float]]:
    """Return ``(ours, exact)`` for every value of one law above ``1e-250``."""
    int_population, int_successes, int_draws = tuple_law
    cls_law = Hypergeometric(int_population, int_successes=int_successes, int_draws=int_draws)
    int_low = int(cls_law.support()[0])
    list_exact = _exact(int_population, int_successes=int_successes, int_draws=int_draws)
    return [
        (getattr(cls_law, str_method)(int_low + i), float(value))
        for i, value in enumerate(list_exact[str_method])
        if value > 1e-250
    ]


@pytest.mark.parametrize("str_method", ["pmf", "cdf", "sf"])
def test_small_populations_match_exact_fractions(str_method: str) -> None:
    """Every value above ``1e-250`` to a relative ``1e-11``."""
    list_pair = [
        pair for tuple_law in LIST_SMALL for pair in _pairs(str_method, tuple_law=tuple_law)
    ]
    list_got, list_want = map(list, zip(*list_pair, strict=True))
    assert list_got == pytest.approx(list_want, rel=1e-11, abs=0.0)


@pytest.mark.parametrize("str_method", ["pmf", "cdf", "sf"])
def test_matches_scipy_with_permuted_names(str_method: str) -> None:
    """``hypergeom(M=N, n=K, N=n)``."""
    cls_law = Hypergeometric(20000, int_successes=600, int_draws=900)
    cls_oracle = stats.hypergeom(20000, 600, 900)
    assert [getattr(cls_law, str_method)(k) for k in range(0, 80, 3)] == pytest.approx(
        [getattr(cls_oracle, str_method)(k) for k in range(0, 80, 3)], rel=1e-9, abs=0.0
    )


@pytest.mark.parametrize(
    ("int_k", "float_expected"),
    [(39999, 0.0025752403915386504), (40000, 0.0025752833186506946)],
)
def test_a_large_population_does_not_cancel(*, int_k: int, float_expected: float) -> None:
    """``N = 10**9``; the values come from 40-digit ``loggamma``, where SciPy is off by 2e-7."""
    cls_law = Hypergeometric(10**9, int_successes=4 * 10**8, int_draws=10**5)
    assert cls_law.pmf(int_k) == pytest.approx(float_expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("str_method", ["mean", "var"])
def test_the_closed_forms_match_the_summation_defaults(str_method: str) -> None:
    """The inherited sums are the oracle."""
    cls_law = Hypergeometric(60, int_successes=25, int_draws=13)
    float_sum = getattr(FiniteDiscreteDistribution, str_method)(cls_law)
    assert getattr(cls_law, str_method)() == pytest.approx(float_sum, rel=1e-12)


def test_approaches_the_binomial_as_the_population_grows() -> None:
    """Share 0.3 and 10 draws, ``N`` up a hundredfold each time."""
    cls_binomial = Binomial(10, float_p=0.3)
    list_gap = [
        max(
            abs(
                Hypergeometric(n, int_successes=3 * n // 10, int_draws=10).pmf(k)
                - cls_binomial.pmf(k)
            )
            for k in range(11)
        )
        for n in (100, 10_000, 1_000_000)
    ]
    list_within = [gap < limit for gap, limit in zip(list_gap, (0.02, 2e-4, 2e-6), strict=True)]
    assert list_within == [True, True, True]


@pytest.mark.parametrize("str_method", ["cdf", "sf"])
def test_the_quantile_is_the_inverse_at_every_point(str_method: str) -> None:
    """Points whose step changes the value."""
    cls_law = Hypergeometric(80, int_successes=30, int_draws=25)
    fn_inverse = {"cdf": cls_law.ppf, "sf": cls_law.isf}[str_method]
    list_point = [float(k) for k in range(1, 20)]
    assert [fn_inverse(getattr(cls_law, str_method)(x)) for x in list_point] == list_point


@pytest.mark.parametrize("str_method", ["ppf", "isf"])
def test_quantiles_match_scipy(str_method: str) -> None:
    """Including a large population."""
    cls_law = Hypergeometric(10**6, int_successes=3 * 10**5, int_draws=10**4)
    cls_oracle = stats.hypergeom(10**6, 3 * 10**5, 10**4)
    list_q = [1e-9, 0.1, 0.5, 0.9, 0.999999]
    assert [getattr(cls_law, str_method)(q) for q in list_q] == [
        getattr(cls_oracle, str_method)(q) for q in list_q
    ]


@pytest.mark.parametrize(
    ("int_successes", "int_draws", "float_point"),
    [(0, 5, 0.0), (10, 5, 5.0), (4, 0, 0.0), (4, 10, 4.0)],
)
def test_a_certain_outcome_is_a_point_mass(
    *, int_successes: int, int_draws: int, float_point: float
) -> None:
    """No successes, all successes, no draws, every element drawn."""
    cls_law = Hypergeometric(10, int_successes=int_successes, int_draws=int_draws)
    assert (cls_law.support(), cls_law.pmf(float_point), cls_law.var()) == (
        (float_point, float_point),
        1.0,
        0.0,
    )


@pytest.mark.parametrize(
    ("int_population", "int_successes", "int_draws"),
    [(0, 0, 0), (10, 11, 2), (10, 2, 11), (10, -1, 2), (10**9 + 1, 1, 1)],
)
def test_bad_parameters_raise(*, int_population: int, int_successes: int, int_draws: int) -> None:
    """Counts that no population could give."""
    with pytest.raises(ValueError, match="int_"):
        Hypergeometric(int_population, int_successes=int_successes, int_draws=int_draws)


@pytest.mark.parametrize("str_method", ["pmf", "cdf", "sf"])
def test_a_nan_point_raises(str_method: str) -> None:
    """NaN is not a point."""
    with pytest.raises(ValueError, match="NaN"):
        getattr(Hypergeometric(10, int_successes=4, int_draws=3), str_method)(math.nan)


def test_too_many_points_to_sum_are_refused() -> None:
    """The support has ``5 * 10**8`` integers."""
    cls_law = Hypergeometric(10**9, int_successes=5 * 10**8, int_draws=5 * 10**8)
    with pytest.raises(ValueError, match="points"):
        cls_law.entropy()


def test_a_rare_success_keeps_its_survival_digits() -> None:
    """One success in ``10**9`` and 10 draws: ``sf(0)`` is exactly ``1e-8``."""
    cls_law = Hypergeometric(10**9, int_successes=1, int_draws=10)
    assert cls_law.sf(0) == pytest.approx(1e-8, rel=1e-12, abs=0.0)


LIST_SHAPE = [(2, 1, 1), (3, 1, 1), (4, 1, 3), (10, 4, 3), (60, 25, 13), (500, 7, 400)]


def _exact_summary(str_method: str, *, tuple_law: tuple[int, int, int]) -> float:
    """Return one summary of the law from its exact fractions."""
    int_population, int_successes, int_draws = tuple_law
    list_mass = _exact(int_population, int_successes=int_successes, int_draws=int_draws)["pmf"]
    int_low = max(0, int_draws - (int_population - int_successes))
    list_pair = [(int_low + i, mass) for i, mass in enumerate(list_mass)]
    fraction_mean = sum(k * mass for k, mass in list_pair)
    list_central = [
        sum((k - fraction_mean) ** j * mass for k, mass in list_pair) for j in (2, 3, 4)
    ]
    return {
        "skewness": lambda: float(list_central[1]) / float(list_central[0]) ** 1.5,
        "kurtosis": lambda: float(list_central[2] / list_central[0] ** 2 - 3),
        "entropy": lambda: -math.fsum(float(mass) * math.log(mass) for _, mass in list_pair),
        "moment": lambda: float(sum(k**3 * mass for k, mass in list_pair)),
    }[str_method]()


@pytest.mark.parametrize("str_method", ["skewness", "kurtosis", "entropy", "moment"])
def test_the_summaries_match_exact_fractions(str_method: str) -> None:
    """Including populations too small for the closed forms."""
    list_argument = {"moment": [3]}.get(str_method, [])
    list_got = [
        getattr(Hypergeometric(big, int_successes=succ, int_draws=draws), str_method)(
            *list_argument
        )
        for big, succ, draws in LIST_SHAPE
    ]
    list_want = [_exact_summary(str_method, tuple_law=tuple_law) for tuple_law in LIST_SHAPE]
    assert list_got == pytest.approx(list_want, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("str_method", ["skewness", "kurtosis"])
def test_the_shape_of_a_point_mass_is_refused(str_method: str) -> None:
    """Every element drawn."""
    with pytest.raises(ValueError, match="variance"):
        getattr(Hypergeometric(10, int_successes=4, int_draws=10), str_method)()


@pytest.mark.parametrize(
    ("str_method", "float_expected"),
    [("entropy", 6.0), ("skewness", 0.0), ("kurtosis", 0.0)],
)
def test_the_summaries_of_a_large_law_are_fast_and_nearly_normal(
    *, str_method: str, float_expected: float
) -> None:
    """``10**5`` points: skewness 0 by symmetry, tail weight close to a normal law's."""
    cls_law = Hypergeometric(10**6, int_successes=5 * 10**5, int_draws=10**5)
    float_got = getattr(cls_law, str_method)()
    float_want = {
        "entropy": 0.5 * math.log(2.0 * math.pi * math.e * cls_law.var()),
        "skewness": float_expected,
        "kurtosis": float_expected,
    }[str_method]
    assert float_got == pytest.approx(float_want, abs=1e-4)
