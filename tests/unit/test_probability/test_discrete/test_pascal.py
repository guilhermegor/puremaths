"""The Pascal law against SciPy's failures count and exact fractions."""

from fractions import Fraction
import math

import pytest
from scipy import stats

from puremaths.probability.discrete import Geometric, Pascal


LIST_LAWS = [(1, 0.3), (5, 0.5), (3, 0.02), (40, 0.9), (200, 0.4)]
INT_MINIMUM = 200


def _compare(str_method: str) -> list[tuple[float, float]]:
    """Return ``(ours, SciPy's)`` over a grid of every law, shifted by ``r``."""
    return [
        (
            getattr(Pascal(int_r, float_p=float_p), str_method)(int_r + int_failures),
            float(getattr(stats.nbinom(int_r, float_p), str_method)(int_failures)),
        )
        for int_r, float_p in LIST_LAWS
        for int_failures in range(0, 600, 7)
    ]


@pytest.mark.parametrize("str_method", ["pmf", "cdf", "sf"])
def test_the_scipy_comparison_is_not_empty(str_method: str) -> None:
    """Enough values are above the floor."""
    assert sum(want > 1e-250 for _, want in _compare(str_method)) >= INT_MINIMUM


@pytest.mark.parametrize("str_method", ["pmf", "logpmf", "cdf", "sf"])
def test_matches_scipy_shifted_by_the_successes(str_method: str) -> None:
    """Every value above ``1e-250`` to a relative ``1e-10``."""
    list_pair = [
        pair for pair in _compare(str_method) if str_method == "logpmf" or pair[1] > 1e-250
    ]
    list_got, list_want = map(list, zip(*list_pair, strict=True))
    assert list_got == pytest.approx(list_want, rel=1e-10, abs=0.0)


@pytest.mark.parametrize("str_method", ["pmf", "sf"])
def test_small_cases_match_exact_fractions(str_method: str) -> None:
    """``r = 3``, ``p = 1/4``."""
    list_mass = [
        math.comb(k - 1, 2) * Fraction(1, 4) ** 3 * Fraction(3, 4) ** (k - 3) for k in range(3, 40)
    ]
    dict_want = {"pmf": list_mass, "sf": [1 - sum(list_mass[: i + 1]) for i in range(37)]}
    cls_law = Pascal(3, float_p=0.25)
    assert [getattr(cls_law, str_method)(k) for k in range(3, 40)] == pytest.approx(
        [float(value) for value in dict_want[str_method]], rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize("str_method", ["ppf", "isf"])
def test_quantiles_match_scipy_shifted(str_method: str) -> None:
    """Scipy's quantile of failures plus ``r``."""
    list_q = [0.001, 0.1, 0.33, 0.47, 0.77, 0.99, 0.999999]
    list_got = [getattr(Pascal(r, float_p=p), str_method)(q) for r, p in LIST_LAWS for q in list_q]
    assert list_got == [
        float(getattr(stats.nbinom(r, p), str_method)(q)) + r for r, p in LIST_LAWS for q in list_q
    ]


@pytest.mark.parametrize("str_method", ["mean", "var"])
def test_the_moments_are_r_geometric_ones(str_method: str) -> None:
    """A Pascal variable is the sum of ``r`` geometric ones."""
    float_want = 7 * getattr(Geometric(float_p=0.35), str_method)()
    assert getattr(Pascal(7, float_p=0.35), str_method)() == pytest.approx(float_want)


def test_one_success_is_the_geometric_law() -> None:
    """``r = 1``."""
    cls_law, cls_geometric = Pascal(1, float_p=0.2), Geometric(float_p=0.2)
    assert [cls_law.pmf(k) for k in range(12)] == pytest.approx(
        [cls_geometric.pmf(k) for k in range(12)], rel=1e-13, abs=0.0
    )


def test_certain_success_puts_everything_on_r() -> None:
    """``p = 1``."""
    cls_law = Pascal(4, float_p=1.0)
    assert (cls_law.support(), cls_law.pmf(4), cls_law.pmf(5), cls_law.ppf(1.0)) == (
        (4.0, 4.0),
        1.0,
        0.0,
        4.0,
    )


@pytest.mark.parametrize(
    ("str_method", "float_x", "float_expected"),
    [
        ("cdf", 3.0, 0.0),
        ("sf", 3.0, 1.0),
        ("pmf", 4.5, 0.0),
        ("cdf", math.inf, 1.0),
        ("sf", math.inf, 0.0),
        ("pmf", math.inf, 0.0),
        ("cdf", -math.inf, 0.0),
        ("sf", 1e300, 0.0),
    ],
)
def test_values_off_the_support(*, str_method: str, float_x: float, float_expected: float) -> None:
    """Below ``r``, between integers and at the infinities."""
    assert getattr(Pascal(4, float_p=0.5), str_method)(float_x) == float_expected


def test_the_longest_wait_allowed_has_quantiles() -> None:
    """Mean ``10**7``: the far tail of the smallest level is still found."""
    cls_law = Pascal(1, float_p=1e-7)
    assert cls_law.isf(1e-300) == pytest.approx(-math.log(1e-300) / -math.log1p(-1e-7), rel=1e-6)


@pytest.mark.parametrize(
    ("int_r", "float_p"),
    [(0, 0.5), (-1, 0.5), (1, 0.0), (1, 1.5), (1, math.nan), (1, 1e-8), (10**8, 1.0)],
)
def test_bad_parameters_raise(*, int_r: int, float_p: float) -> None:
    """No success to wait for, none possible, or too long a wait."""
    with pytest.raises(ValueError, match="int_successes"):
        Pascal(int_r, float_p=float_p)


@pytest.mark.parametrize("str_method", ["pmf", "cdf", "sf"])
def test_a_nan_point_raises(str_method: str) -> None:
    """NaN is not a point."""
    with pytest.raises(ValueError, match="NaN"):
        getattr(Pascal(2, float_p=0.5), str_method)(math.nan)
