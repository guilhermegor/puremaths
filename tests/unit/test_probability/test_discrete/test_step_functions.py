"""Quantiles against the laws' own steps, non-integer points and degenerate parameters."""

from collections.abc import Callable
import math

import numpy as np
import pytest

from puremaths.probability.discrete import Bernoulli, Binomial, Geometric, Poisson
from puremaths.probability.interface import DiscreteDistribution


LIST_STEPPING = [
    (Bernoulli(0.3), 0),
    (Binomial(20, float_p=0.3), 0),
    (Geometric(0.3), 1),
    (Poisson(2.5), 0),
    (Poisson(1000.0), 980),
]


def _steps(cls_law: DiscreteDistribution, *, int_first: int) -> list[float]:
    """Return up to 40 points from ``int_first`` whose ``cdf`` is still clear of 1."""
    return [
        float(k)
        for k in range(int_first, int_first + 40)
        if cls_law.cdf(k) < 1.0 - 1e-9 and cls_law.pmf(k) > 1e-9
    ]


@pytest.mark.parametrize(("cls_law", "int_first"), LIST_STEPPING)
def test_ppf_at_and_around_each_jump(*, cls_law: DiscreteDistribution, int_first: int) -> None:
    """``ppf`` returns ``k`` at ``cdf(k)`` and one float below, ``k + 1`` one float above.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The law under test.
    int_first : int
        The first point checked.
    """
    list_got = [
        (
            cls_law.ppf(math.nextafter(cls_law.cdf(k), 0.0)),
            cls_law.ppf(cls_law.cdf(k)),
            cls_law.ppf(math.nextafter(cls_law.cdf(k), 1.0)),
        )
        for k in _steps(cls_law, int_first=int_first)
    ]
    assert list_got == [(k, k, k + 1.0) for k in _steps(cls_law, int_first=int_first)]


@pytest.mark.parametrize(("cls_law", "int_first"), LIST_STEPPING)
def test_isf_at_and_around_each_jump(*, cls_law: DiscreteDistribution, int_first: int) -> None:
    """``isf`` returns ``k`` at ``sf(k)`` and one float above, ``k + 1`` one float below.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The law under test.
    int_first : int
        The first point checked.
    """
    list_got = [
        (
            cls_law.isf(math.nextafter(cls_law.sf(k), 1.0)),
            cls_law.isf(cls_law.sf(k)),
            cls_law.isf(math.nextafter(cls_law.sf(k), 0.0)),
        )
        for k in _steps(cls_law, int_first=int_first)
    ]
    assert list_got == [(k, k, k + 1.0) for k in _steps(cls_law, int_first=int_first)]


@pytest.mark.parametrize(("cls_law", "int_first"), LIST_STEPPING)
def test_non_integer_points_have_no_mass_and_keep_the_step(
    *, cls_law: DiscreteDistribution, int_first: int
) -> None:
    """Between two points ``pmf`` is 0 and ``cdf`` holds the value of the lower one.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The law under test.
    int_first : int
        The first point of the law.
    """
    float_x = int_first + 0.999
    assert (cls_law.pmf(float_x), cls_law.cdf(float_x)) == (0.0, cls_law.cdf(int_first))


@pytest.mark.parametrize(("cls_law", "int_first"), LIST_STEPPING)
def test_infinite_points(*, cls_law: DiscreteDistribution, int_first: int) -> None:
    """``-inf`` and ``inf`` carry no mass and close the ``cdf`` at 0 and 1.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The law under test.
    int_first : int
        Unused here.
    """
    list_got = [(cls_law.pmf(x), cls_law.cdf(x), cls_law.sf(x)) for x in (-math.inf, math.inf)]
    assert list_got == [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0)]


@pytest.mark.parametrize(
    ("cls_law", "float_low", "float_high"),
    [
        (Bernoulli(0.3), 0.0, 1.0),
        (Bernoulli(0.0), 0.0, 0.0),
        (Bernoulli(1.0), 0.0, 1.0),
        (Bernoulli(1e-20), 0.0, 1.0),
        (Binomial(10, float_p=0.3), 0.0, 10.0),
        (Binomial(10, float_p=0.0), 0.0, 0.0),
        (Binomial(10, float_p=1.0), 0.0, 10.0),
        (Binomial(0, float_p=0.5), 0.0, 0.0),
        (Geometric(0.3), 1.0, math.inf),
        (Geometric(1.0), 1.0, 1.0),
        (Poisson(2.5), 0.0, math.inf),
        (Poisson(0.0), 0.0, 0.0),
    ],
)
def test_quantile_levels_zero_and_one(
    *, cls_law: DiscreteDistribution, float_low: float, float_high: float
) -> None:
    """Level 0 is the first point of the support, level 1 the last point with mass.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The law under test.
    float_low : float
        ``ppf(0)`` and ``isf(1)``.
    float_high : float
        ``ppf(1)`` and ``isf(0)``.
    """
    tuple_got = (cls_law.ppf(0.0), cls_law.isf(1.0), cls_law.ppf(1.0), cls_law.isf(0.0))
    assert tuple_got == (float_low, float_low, float_high, float_high)


@pytest.mark.parametrize(
    ("cls_law", "float_point"),
    [
        (Binomial(10, float_p=0.0), 0.0),
        (Binomial(10, float_p=1.0), 10.0),
        (Binomial(0, float_p=0.5), 0.0),
        (Geometric(1.0), 1.0),
        (Poisson(0.0), 0.0),
    ],
)
def test_degenerate_law_puts_all_the_mass_on_one_point(
    *, cls_law: DiscreteDistribution, float_point: float
) -> None:
    """``p = 0``, ``p = 1``, ``n = 0`` and ``mean = 0`` leave a point mass.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The degenerate law.
    float_point : float
        Where the mass is.
    """
    tuple_got = (
        cls_law.pmf(float_point),
        cls_law.cdf(float_point),
        cls_law.sf(float_point),
        cls_law.cdf(float_point - 1.0),
        cls_law.ppf(0.5),
        cls_law.var(),
    )
    assert tuple_got == (1.0, 1.0, 0.0, 0.0, float_point, 0.0)


@pytest.mark.parametrize(
    ("cls_law", "float_want"),
    [
        (Geometric(5e-324), math.inf),
        (Geometric(1e-300), pytest.approx(math.log(2.0) * 1e300)),
    ],
)
def test_median_of_a_huge_quantile(*, cls_law: Geometric, float_want: float) -> None:
    """A quantile far above ``2**53`` is found, and one beyond ``float64`` is ``inf``.

    Parameters
    ----------
    cls_law : Geometric
        A law with a tiny ``p``.
    float_want : float
        The median.
    """
    assert cls_law.median() == float_want


@pytest.mark.parametrize(
    "fn_call",
    [
        lambda: Bernoulli(math.nan),
        lambda: Bernoulli(-0.1),
        lambda: Bernoulli(1.1),
        lambda: Binomial(-1, float_p=0.5),
        lambda: Binomial(10**9 + 1, float_p=0.5),
        lambda: Binomial(10, float_p=math.nan),
        lambda: Binomial(10, float_p=-0.5),
        lambda: Geometric(0.0),
        lambda: Geometric(1.5),
        lambda: Geometric(math.nan),
        lambda: Poisson(-1.0),
        lambda: Poisson(math.nan),
        lambda: Poisson(math.inf),
        lambda: Poisson(1e8),
        lambda: Poisson.from_rate(-1.0, float_interval=-2.0),
        lambda: Poisson.from_rate(math.nan, float_interval=1.0),
        lambda: Binomial(10**6 + 1, float_p=0.5).entropy(),
        lambda: Binomial(10, float_p=0.0).skewness(),
        lambda: Binomial(0, float_p=0.5).kurtosis(),
    ],
)
def test_invalid_input_raises_value_error(*, fn_call: Callable[[], object]) -> None:
    """Parameters outside the domain are refused.

    Parameters
    ----------
    fn_call : Callable[[], object]
        The call that must fail.
    """
    with pytest.raises(ValueError, match="must|needs|zero"):
        fn_call()


@pytest.mark.parametrize("cls_law", [law for law, _ in LIST_STEPPING])
@pytest.mark.parametrize("str_method", ["pmf", "cdf", "sf", "ppf", "isf", "logpmf"])
def test_nan_argument_raises_value_error(
    *, cls_law: DiscreteDistribution, str_method: str
) -> None:
    """NaN is refused by every method that takes a number.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        The law under test.
    str_method : str
        The method called with NaN.
    """
    with pytest.raises(ValueError, match="NaN|must be in"):
        getattr(cls_law, str_method)(math.nan)


def test_numpy_scalars_are_accepted() -> None:
    """NumPy integers and floats work as parameters and points."""
    cls_law = Binomial(np.int64(5), float_p=np.float32(0.5))
    assert cls_law.pmf(np.int8(2)) == pytest.approx(10.0 / 32.0)
