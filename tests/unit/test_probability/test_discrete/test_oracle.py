"""The four laws against ``scipy.stats``: a grid, the far tails and a seeded random sweep."""

from collections.abc import Callable

import numpy as np
import pytest
from scipy import stats

from puremaths.probability.discrete import Bernoulli, Binomial, Geometric, Poisson
from puremaths.probability.interface import DiscreteDistribution


TUPLE_LAWS = (
    (Bernoulli(0.3), stats.bernoulli(0.3)),
    (Binomial(10, float_p=0.3), stats.binom(10, 0.3)),
    (Binomial(1000, float_p=0.999), stats.binom(1000, 0.999)),
    (Geometric(0.3), stats.geom(0.3)),
    (Poisson(2.5), stats.poisson(2.5)),
    (Poisson(1234.5), stats.poisson(1234.5)),
)
TUPLE_POINTS = (-1.0, 0.0, 0.5, 1.0, 2.0, 2.999, 3.0, 9.0, 10.0, 998.0, 1000.0, 1200.0)
TUPLE_LEVELS = (1e-9, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-9)
INT_REQUIRED = 1000


@pytest.mark.parametrize(("cls_law", "cls_oracle"), TUPLE_LAWS)
@pytest.mark.parametrize("str_method", ["pmf", "cdf", "sf"])
def test_grid_matches_scipy(
    *, cls_law: DiscreteDistribution, cls_oracle: object, str_method: str
) -> None:
    """``pmf``, ``cdf`` and ``sf`` agree on and between the points.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The law under test.
    cls_oracle : object
        The frozen SciPy law.
    str_method : str
        The method compared.
    """
    list_got = [getattr(cls_law, str_method)(x) for x in TUPLE_POINTS]
    arr_want = getattr(cls_oracle, str_method)(TUPLE_POINTS)
    assert list_got == pytest.approx(arr_want, rel=1e-11, abs=1e-300)


@pytest.mark.parametrize(("cls_law", "cls_oracle"), TUPLE_LAWS)
@pytest.mark.parametrize("str_method", ["ppf", "isf"])
def test_quantiles_match_scipy(
    *, cls_law: DiscreteDistribution, cls_oracle: object, str_method: str
) -> None:
    """``ppf`` and ``isf`` pick the same point inside ``(0, 1)``.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The law under test.
    cls_oracle : object
        The frozen SciPy law.
    str_method : str
        The method compared.
    """
    list_got = [getattr(cls_law, str_method)(q) for q in TUPLE_LEVELS]
    assert list_got == list(getattr(cls_oracle, str_method)(TUPLE_LEVELS))


@pytest.mark.parametrize(("cls_law", "cls_oracle"), TUPLE_LAWS)
def test_mean_and_variance_match_scipy(
    *, cls_law: DiscreteDistribution, cls_oracle: object
) -> None:
    """The closed forms of the mean and the variance.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The law under test.
    cls_oracle : object
        The frozen SciPy law.
    """
    assert (cls_law.mean(), cls_law.var()) == pytest.approx(cls_oracle.stats("mv"), rel=1e-12)


@pytest.mark.parametrize(
    ("fn_got", "float_want"),
    [
        (lambda: Binomial(100, float_p=0.5).sf(95), stats.binom.sf(95, 100, 0.5)),
        (lambda: Binomial(100, float_p=0.5).cdf(3), stats.binom.cdf(3, 100, 0.5)),
        (lambda: Binomial(1000, float_p=0.5).sf(800), stats.binom.sf(800, 1000, 0.5)),
        (lambda: Binomial(1000, float_p=0.5).cdf(100), stats.binom.cdf(100, 1000, 0.5)),
        (lambda: Binomial(50, float_p=1e-20).sf(0), stats.binom.sf(0, 50, 1e-20)),
        (lambda: Binomial(50, float_p=1e-20).sf(2), stats.binom.sf(2, 50, 1e-20)),
        (lambda: Poisson(2.5).sf(60), stats.poisson.sf(60, 2.5)),
        (lambda: Poisson(500.0).cdf(100), stats.poisson.cdf(100, 500.0)),
        (lambda: Poisson(1e-30).sf(0), stats.poisson.sf(0, 1e-30)),
        (lambda: Geometric(0.01).sf(5000), stats.geom.sf(5000, 0.01)),
        (lambda: Geometric(1e-18).cdf(3), stats.geom.cdf(3, 1e-18)),
        (lambda: Bernoulli(1e-20).sf(0), stats.bernoulli.sf(0, 1e-20)),
    ],
)
def test_far_tail_keeps_relative_precision(
    *, fn_got: Callable[[], float], float_want: float
) -> None:
    """A tail far below ``1e-16`` is not lost to ``1 - cdf``.

    Parameters
    ----------
    fn_got : Callable[[], float]
        The tail under test.
    float_want : float
        SciPy's value, which is not zero.
    """
    assert fn_got() == pytest.approx(float_want, rel=1e-10, abs=0.0)


def _family_cases(
    cls_oracle: object,
    *,
    tuple_drawn: tuple,
    list_law: list[DiscreteDistribution],
    arr_offset: np.ndarray,
    arr_q: np.ndarray,
) -> list[tuple]:
    """Return one family's cases, calling SciPy once per method on the whole arrays."""
    arr_mu, arr_var = cls_oracle.stats(*tuple_drawn, moments="mv")
    arr_x = np.round(arr_mu + arr_offset * np.sqrt(arr_var))
    list_want = [
        getattr(cls_oracle, str_method)(arr_x, *tuple_drawn) for str_method in ("pmf", "cdf", "sf")
    ]
    list_want.append(cls_oracle.ppf(arr_q, *tuple_drawn))
    return list(
        zip(list_law, arr_x.tolist(), arr_q.tolist(), zip(*list_want, strict=True), strict=True)
    )


def _random_cases(int_cases: int) -> list[tuple]:
    """Draw laws, points near the mean and levels, with SciPy's values for all of them."""
    cls_rng = np.random.default_rng(seed=15)
    arr_p = cls_rng.uniform(0.001, 0.999, int_cases)
    arr_n = cls_rng.integers(1, 3000, int_cases)
    arr_mean = 10.0 ** cls_rng.uniform(-3.0, 4.0, int_cases)
    arr_offset = cls_rng.uniform(-8.0, 8.0, int_cases)
    arr_q = cls_rng.uniform(1e-6, 1.0 - 1e-6, int_cases)
    tuple_family = (
        (stats.bernoulli, (arr_p,), Bernoulli),
        (stats.binom, (arr_n, arr_p), lambda int_n, float_p: Binomial(int_n, float_p=float_p)),
        (stats.geom, (arr_p,), Geometric),
        (stats.poisson, (arr_mean,), Poisson),
    )
    return [
        case
        for int_family, (cls_oracle, tuple_parameter, fn_law) in enumerate(tuple_family)
        for case in _family_cases(
            cls_oracle,
            tuple_drawn=tuple(arr[int_family::4] for arr in tuple_parameter),
            list_law=list(map(fn_law, *(arr[int_family::4] for arr in tuple_parameter))),
            arr_offset=arr_offset[int_family::4],
            arr_q=arr_q[int_family::4],
        )
    ]


@pytest.fixture
def list_case() -> list[tuple]:
    """Return 600 seeded random cases."""
    return _random_cases(600)


def test_random_values_match_scipy(list_case: list[tuple]) -> None:
    """``pmf``, ``cdf`` and ``sf`` on random parameters, at least 1000 values compared.

    Parameters
    ----------
    list_case : list[tuple]
        The random cases.
    """
    list_compared = [
        (getattr(cls_law, str_method)(float_x), float(want))
        for cls_law, float_x, _, tuple_want in list_case
        for str_method, want in zip(("pmf", "cdf", "sf"), tuple_want[:3], strict=True)
        if want > 1e-200
    ]
    list_wrong = [
        (got, want) for got, want in list_compared if got != pytest.approx(want, rel=1e-9, abs=0.0)
    ]
    assert (len(list_compared) >= INT_REQUIRED, list_wrong) == (True, [])


def test_random_quantiles_match_scipy(list_case: list[tuple]) -> None:
    """``ppf`` picks SciPy's point on every fourth random law and level, all four families.

    Parameters
    ----------
    list_case : list[tuple]
        The random cases.
    """
    list_picked = list_case[::4]
    list_got = [cls_law.ppf(float_q) for cls_law, _, float_q, _ in list_picked]
    assert list_got == [tuple_want[3] for *_, tuple_want in list_picked]
