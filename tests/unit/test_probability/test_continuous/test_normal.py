"""The normal law against ``math.erfc``, SciPy, its identities and the book's values."""

import math

import numpy as np
import pytest
from scipy import stats

from puremaths.probability.continuous import NormalDistribution, linear_combination
from puremaths.special.erf import erf


CLS_STANDARD = NormalDistribution(float_mean=0.0, float_std=1.0)
CLS_GENERAL = NormalDistribution(float_mean=12.5, float_std=7.5)
LIST_Z = [int_k / 100 for int_k in range(-3700, 3701)]
LIST_ROUND_TRIP = [int_k / 1000 for int_k in range(-8000, 5001)]
LIST_SIGMAS = [0.25, 1.0, 40.0]


def _oracle_cdf(float_z: float) -> float:
    """Return ``Phi(z)`` from the standard library's ``erfc``.

    Parameters
    ----------
    float_z : float
        A standard score.

    Returns
    -------
    float
        The probability below it.
    """
    return 0.5 * math.erfc(-float_z / math.sqrt(2.0))


def test_cdf_matches_math_erfc() -> None:
    """``cdf`` is within 1e-12 relative on [-37, 37]."""
    assert all(abs(CLS_STANDARD.cdf(z) / _oracle_cdf(z) - 1.0) < 1e-12 for z in LIST_Z)


def test_sf_matches_math_erfc() -> None:
    """``sf`` is within 1e-12 relative on [-37, 37]."""
    assert all(abs(CLS_STANDARD.sf(z) / _oracle_cdf(-z) - 1.0) < 1e-12 for z in LIST_Z)


def test_ppf_undoes_cdf() -> None:
    """``ppf(cdf(z)) == z`` within 1e-9 on [-8, 5]."""
    assert all(abs(CLS_STANDARD.ppf(CLS_STANDARD.cdf(z)) - z) < 1e-9 for z in LIST_ROUND_TRIP)


def test_isf_undoes_sf() -> None:
    """``isf(sf(z)) == z`` within 1e-9 on [-5, 8], where ``1 - q`` would lose the tail."""
    assert all(abs(CLS_STANDARD.isf(CLS_STANDARD.sf(-z)) + z) < 1e-9 for z in LIST_ROUND_TRIP)


@pytest.mark.parametrize(
    "float_q",
    [5e-324, 1e-310, 1e-300, 1e-20, 1e-3, 0.02425, 0.1, 0.4999, 0.5, 0.9, 0.999999, 1 - 2**-53],
)
def test_ppf_matches_scipy(float_q: float) -> None:
    """Acklam's value plus one Halley step is at full precision, subnormals included.

    Parameters
    ----------
    float_q : float
        A probability.
    """
    assert CLS_STANDARD.ppf(float_q) == pytest.approx(stats.norm.ppf(float_q), rel=1e-13, abs=0.0)


@pytest.mark.parametrize(
    ("float_q", "float_expected"), [(0.0, -math.inf), (0.5, 12.5), (1.0, math.inf)]
)
def test_ppf_ends_and_middle(float_q: float, *, float_expected: float) -> None:
    """The ends are the infinities and the median is the mean.

    Parameters
    ----------
    float_q : float
        A probability.
    float_expected : float
        Its quantile.
    """
    assert CLS_GENERAL.ppf(float_q) == float_expected


@pytest.mark.parametrize("str_method", ["ppf", "isf"])
@pytest.mark.parametrize("float_q", [-0.1, 1.1, math.nan])
def test_probability_outside_the_unit_interval_raises(str_method: str, *, float_q: float) -> None:
    """A level that is not a probability raises.

    Parameters
    ----------
    str_method : str
        ``ppf`` or ``isf``.
    float_q : float
        The bad level.
    """
    with pytest.raises(ValueError, match="must be in"):
        getattr(CLS_STANDARD, str_method)(float_q)


@pytest.mark.parametrize(
    ("float_mean", "float_std"),
    [
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, math.nan),
        (0.0, math.inf),
        (math.nan, 1.0),
        (-math.inf, 1.0),
    ],
)
def test_bad_parameters_raise(float_mean: float, *, float_std: float) -> None:
    """A non-positive or non-finite parameter raises.

    Parameters
    ----------
    float_mean : float
        The mean.
    float_std : float
        The standard deviation.
    """
    with pytest.raises(ValueError, match="finite"):
        NormalDistribution(float_mean=float_mean, float_std=float_std)


@pytest.mark.parametrize("str_method", ["pdf", "logpdf", "cdf", "sf", "logcdf", "logsf", "hazard"])
def test_nan_point_raises(str_method: str) -> None:
    """NaN is invalid input to every method that takes a point.

    Parameters
    ----------
    str_method : str
        The method.
    """
    with pytest.raises(ValueError, match="NaN"):
        getattr(CLS_STANDARD, str_method)(math.nan)


@pytest.mark.parametrize(
    ("float_x", "tuple_expected"),
    [(math.inf, (0.0, 1.0, 0.0, -math.inf)), (-math.inf, (0.0, 0.0, 1.0, 0.0))],
)
def test_infinite_points(float_x: float, *, tuple_expected: tuple[float, ...]) -> None:
    """``pdf``, ``cdf``, ``sf`` and ``logsf`` take their limits at the infinities.

    Parameters
    ----------
    float_x : float
        An infinity.
    tuple_expected : tuple[float, ...]
        The limits.
    """
    assert (
        CLS_GENERAL.pdf(float_x),
        CLS_GENERAL.cdf(float_x),
        CLS_GENERAL.sf(float_x),
        CLS_GENERAL.logsf(float_x),
    ) == tuple_expected


def test_pdf_peak() -> None:
    """``pdf(0) == 1 / sqrt(2 pi)`` for the standard law."""
    assert CLS_STANDARD.pdf(0.0) == pytest.approx(1.0 / math.sqrt(2.0 * math.pi), rel=1e-15)


@pytest.mark.parametrize("str_method", ["logpdf", "logcdf", "logsf"])
@pytest.mark.parametrize("float_x", [-750.0, -100.0, -20.0, 0.0, 30.0, 100.0, 750.0])
def test_logarithms_match_scipy(str_method: str, *, float_x: float) -> None:
    """The log forms keep their digits where the plain value underflows or rounds to 1.

    Parameters
    ----------
    str_method : str
        The log method.
    float_x : float
        The point.
    """
    float_expected = getattr(stats.norm, str_method)(float_x, 12.5, 7.5)
    assert getattr(CLS_GENERAL, str_method)(float_x) == pytest.approx(
        float_expected, rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize("float_z", [40.0, 1e3, 1e8])
def test_hazard_far_in_the_tail(float_z: float) -> None:
    """``hazard`` follows ``z + 1/z - 2/z^3`` where ``sf`` underflows, instead of ``inf``.

    Parameters
    ----------
    float_z : float
        A standard score beyond the range of ``sf``.
    """
    float_expected = float_z + 1.0 / float_z - 2.0 / float_z**3
    assert CLS_STANDARD.hazard(float_z) == pytest.approx(float_expected, rel=1e-7)


@pytest.mark.parametrize("float_z", [-2.0, 0.0, 2.5])
def test_hazard_near_the_centre(float_z: float) -> None:
    """Below ``z = 3`` it is ``pdf / sf``.

    Parameters
    ----------
    float_z : float
        A standard score.
    """
    float_expected = stats.norm.pdf(float_z) / stats.norm.sf(float_z)
    assert CLS_STANDARD.hazard(float_z) == pytest.approx(float_expected, rel=1e-13)


@pytest.mark.parametrize("float_z", [-4.0, -1.0, 0.3, 2.0, 5.0])
def test_cdf_and_erf_identity(float_z: float) -> None:
    """``Phi(z) = (1 + erf(z / sqrt 2)) / 2``, not ``erf(z)``.

    Parameters
    ----------
    float_z : float
        A standard score.
    """
    float_expected = 0.5 * (1.0 + erf(float_z / math.sqrt(2.0)))
    assert CLS_STANDARD.cdf(float_z) == pytest.approx(float_expected, abs=1e-15)


@pytest.mark.parametrize("float_a", [0.5, 1.96, 3.0])
def test_central_probability_is_erf(float_a: float) -> None:
    """``P(-a <= Z <= a) = erf(a / sqrt 2)``.

    Parameters
    ----------
    float_a : float
        Half the width.
    """
    float_area = CLS_STANDARD.cdf(float_a) - CLS_STANDARD.cdf(-float_a)
    assert float_area == pytest.approx(erf(float_a / math.sqrt(2.0)), rel=1e-14)


@pytest.mark.parametrize("float_std", LIST_SIGMAS)
@pytest.mark.parametrize("float_z", [-3.0, 0.7, 4.0])
def test_shift_and_scale_invariance(float_z: float, *, float_std: float) -> None:
    """``F(mu + z sigma)`` does not depend on ``mu`` or ``sigma``.

    Parameters
    ----------
    float_z : float
        A standard score.
    float_std : float
        The standard deviation.
    """
    cls_law = NormalDistribution(float_mean=-5.0, float_std=float_std)
    assert cls_law.cdf(-5.0 + float_z * float_std) == pytest.approx(
        CLS_STANDARD.cdf(float_z), rel=1e-13
    )


def test_random_laws_match_scipy() -> None:
    """300 generated laws and points agree with SciPy in ``pdf``, ``cdf``, ``sf``, ``ppf``."""
    cls_generator = np.random.default_rng(seed=42)
    arr_mean = cls_generator.uniform(-1e3, 1e3, 300)
    arr_std = 10.0 ** cls_generator.uniform(-3, 3, 300)
    arr_x = arr_mean + arr_std * cls_generator.uniform(-6, 6, 300)
    arr_q = cls_generator.uniform(0, 1, 300)
    list_laws = [
        NormalDistribution(float_mean=float(m), float_std=float(s))
        for m, s in zip(arr_mean, arr_std, strict=True)
    ]
    list_values = [
        (law.pdf(x), law.cdf(x), law.sf(x), law.ppf(q))
        for law, x, q in zip(list_laws, arr_x, arr_q, strict=True)
    ]
    arr_expected = np.column_stack(
        [
            stats.norm.pdf(arr_x, arr_mean, arr_std),
            stats.norm.cdf(arr_x, arr_mean, arr_std),
            stats.norm.sf(arr_x, arr_mean, arr_std),
            stats.norm.ppf(arr_q, arr_mean, arr_std),
        ]
    )
    np.testing.assert_allclose(list_values, arr_expected, rtol=1e-11)


@pytest.mark.parametrize(
    ("float_low", "float_high", "float_expected"),
    [(0.0, 1.31, 0.4049), (-1.0, 1.0, 0.6826), (-3.0, 3.0, 0.9974)],
)
def test_book_table_values(float_low: float, *, float_high: float, float_expected: float) -> None:
    """Costa Neto & Cymbalista's table, to its four places.

    Parameters
    ----------
    float_low : float
        Lower standard score.
    float_high : float
        Upper standard score.
    float_expected : float
        The book's probability.
    """
    float_area = CLS_STANDARD.cdf(float_high) - CLS_STANDARD.cdf(float_low)
    assert float_area == pytest.approx(float_expected, abs=5e-4)


@pytest.mark.parametrize(("float_z", "int_percent"), [(1.96, 95), (2.58, 99)])
def test_finance_two_sided_levels(float_z: float, *, int_percent: int) -> None:
    """The lectures' two-sided confidence levels.

    Parameters
    ----------
    float_z : float
        Number of standard deviations.
    int_percent : int
        The level, to the whole percent the lectures quote.
    """
    float_area = CLS_STANDARD.cdf(float_z) - CLS_STANDARD.cdf(-float_z)
    assert round(100.0 * float_area) == int_percent


@pytest.mark.parametrize(("float_z", "int_percent"), [(1.28, 90), (1.65, 95), (2.33, 99)])
def test_finance_one_sided_levels(float_z: float, *, int_percent: int) -> None:
    """The lectures' one-tailed levels, the quantiles of value at risk.

    Parameters
    ----------
    float_z : float
        Number of standard deviations.
    int_percent : int
        The level, to the whole percent the lectures quote.
    """
    assert round(100.0 * CLS_STANDARD.cdf(float_z)) == int_percent


def test_finance_probability_of_a_loss() -> None:
    """A return N(12.5, 7.5^2) is negative with the table's probability 4.75%."""
    assert CLS_GENERAL.cdf(0.0) == pytest.approx(0.0475, abs=5e-4)


def test_interval_is_central() -> None:
    """The inherited ``interval`` is ``mean -+ 1.959964 std`` at 95%."""
    assert CLS_GENERAL.interval(0.95) == pytest.approx(
        (12.5 - 1.959963984540054 * 7.5, 12.5 + 1.959963984540054 * 7.5), rel=1e-14
    )


def test_moments_and_support() -> None:
    """``mean``, ``var``, ``std``, ``median`` and ``support``."""
    assert (
        CLS_GENERAL.mean(),
        CLS_GENERAL.var(),
        CLS_GENERAL.std(),
        CLS_GENERAL.median(),
        CLS_GENERAL.support(),
    ) == (12.5, 56.25, 7.5, 12.5, (-math.inf, math.inf))


def test_linear_combination_adds_the_variances_when_means_subtract() -> None:
    """``2X - 3Y + 1``: the means subtract, the variances add."""
    cls_w = linear_combination(
        NormalDistribution(float_mean=10.0, float_std=3.0),
        float_a=2.0,
        cls_y=NormalDistribution(float_mean=4.0, float_std=4.0),
        float_b=-3.0,
        float_c=1.0,
    )
    assert (cls_w.mean(), cls_w.var()) == pytest.approx((9.0, 180.0))


def test_linear_combination_of_nothing_raises() -> None:
    """Both coefficients zero leave a constant, which is not a normal law."""
    with pytest.raises(ValueError, match="float_std"):
        linear_combination(CLS_GENERAL, float_a=0.0, cls_y=CLS_STANDARD, float_b=0.0)


def test_standardization_survives_an_overflowing_difference() -> None:
    """``x - mean`` exceeds ``float64`` while ``z = 2`` does not."""
    cls_law = NormalDistribution(float_mean=-1e308, float_std=1e308)
    assert cls_law.sf(1e308) == CLS_STANDARD.sf(2.0)


def test_pdf_scales_before_the_standard_density_underflows() -> None:
    """``phi(40)`` is below ``float64``, ``phi(40) / 1e-200`` is not."""
    cls_law = NormalDistribution(float_mean=0.0, float_std=1e-200)
    assert cls_law.pdf(4e-199) == pytest.approx(1.46327e-148, rel=1e-5, abs=0.0)


@pytest.mark.parametrize(("str_method", "float_q"), [("ppf", 0.99), ("isf", 0.01)])
def test_quantile_survives_an_overflowing_product(str_method: str, *, float_q: float) -> None:
    """``std * z`` exceeds ``float64``, and the mean brings it back.

    Parameters
    ----------
    str_method : str
        ``ppf`` or ``isf``.
    float_q : float
        The level.
    """
    cls_law = NormalDistribution(float_mean=-1e308, float_std=1e308)
    assert getattr(cls_law, str_method)(float_q) == pytest.approx(1.32635e308, rel=1e-5)


def test_linear_combination_cancels_large_weighted_means() -> None:
    """``2 * 1e308 - 2 * 1e308`` is zero, not ``inf - inf``."""
    cls_law = NormalDistribution(float_mean=1e308, float_std=1.0)
    cls_w = linear_combination(cls_law, float_a=2.0, cls_y=cls_law, float_b=-2.0)
    assert (cls_w.mean(), cls_w.std()) == (0.0, math.sqrt(8.0))


@pytest.mark.parametrize(
    ("float_a", "float_c"), [(2.0, 0.0), (math.inf, 0.0), (math.nan, 0.0), (1.0, math.inf)]
)
def test_linear_combination_without_a_finite_mean_raises(
    float_a: float, *, float_c: float
) -> None:
    """A non-finite argument or result is a ``ValueError``, never an ``OverflowError``.

    Parameters
    ----------
    float_a : float
        Coefficient of both laws.
    float_c : float
        The constant.
    """
    cls_law = NormalDistribution(float_mean=1e308, float_std=1.0)
    with pytest.raises(ValueError, match="finite|integer ratio"):
        linear_combination(
            cls_law, float_a=float_a, cls_y=cls_law, float_b=float_a, float_c=float_c
        )


def test_variance_that_underflows_raises() -> None:
    """``1e-200 ** 2`` is below ``float64``; a silent 0 would be wrong."""
    cls_law = NormalDistribution(float_mean=0.0, float_std=1e-200)
    with pytest.raises(ArithmeticError, match="underflows"):
        cls_law.var()
