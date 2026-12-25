"""The chi-squared law against scipy.stats and reference values."""

import math

import numpy as np
import pytest
from scipy import stats

from puremaths.probability.continuous import ChiSquared


@pytest.mark.parametrize("float_degrees", [0.3, 1.0, 2.0, 7.5, 100.0, 1e4])
@pytest.mark.parametrize("str_method", ["pdf", "cdf", "sf"])
@pytest.mark.parametrize("float_x", [-1.0, 1e-9, 0.7, 4.0, 90.0, 400.0, 9800.0])
def test_point_methods_match_scipy(
    *, float_degrees: float, str_method: str, float_x: float
) -> None:
    """Values and both tails agree with SciPy to a relative tolerance."""
    cls_law = ChiSquared(float_degrees_of_freedom=float_degrees)
    float_expected = getattr(stats.chi2(float_degrees), str_method)(float_x)
    assert getattr(cls_law, str_method)(float_x) == pytest.approx(
        float_expected, rel=1e-9, abs=0.0
    )


@pytest.mark.parametrize("float_degrees", [0.5, 30.0, 1e4])
@pytest.mark.parametrize("str_method", ["ppf", "isf"])
@pytest.mark.parametrize("float_q", [1e-20, 0.2, 0.8, 1.0 - 1e-9])
def test_quantiles_match_scipy(*, float_degrees: float, str_method: str, float_q: float) -> None:
    """Quantiles agree with SciPy, both tails included."""
    cls_law = ChiSquared(float_degrees_of_freedom=float_degrees)
    float_expected = getattr(stats.chi2(float_degrees), str_method)(float_q)
    assert getattr(cls_law, str_method)(float_q) == pytest.approx(
        float_expected, rel=1e-9, abs=0.0
    )


def _sweep_errors(cls_random: np.random.Generator) -> tuple[float, float]:
    """Return the relative errors of one random ``cdf`` against SciPy and of one round trip."""
    float_degrees = 10 ** cls_random.uniform(-0.5, 4)
    float_q = cls_random.uniform(1e-6, 1.0 - 1e-6)
    float_x = max(
        1e-6, float_degrees + cls_random.uniform(-4.0, 8.0) * math.sqrt(2 * float_degrees)
    )
    cls_law = ChiSquared(float_degrees_of_freedom=float_degrees)
    return (
        abs(cls_law.cdf(float_x) / stats.chi2.cdf(float_x, float_degrees) - 1.0),
        abs(cls_law.cdf(cls_law.ppf(float_q)) / float_q - 1.0),
    )


def test_random_arguments_agree_with_scipy_and_invert() -> None:
    """Seeded sweep: cdf matches SciPy and ``cdf(ppf(p)) == p``."""
    cls_random = np.random.default_rng(26)
    list_error = [max(_sweep_errors(cls_random)) for _ in range(25)]
    assert (len(list_error), max(list_error) < 1e-9) == (25, True)


@pytest.mark.parametrize(
    ("float_x", "float_expected"),
    [(99999000.0, 2.8139324438008882e-5), (100040000.0, 5.1701907354591472e-7)],
)
def test_pdf_at_large_degrees_of_freedom_matches_the_reference(
    *, float_x: float, float_expected: float
) -> None:
    """The values were computed with mpmath at 60 digits."""
    cls_law = ChiSquared(float_degrees_of_freedom=1e8)
    assert cls_law.pdf(float_x) == pytest.approx(float_expected, rel=1e-11, abs=0.0)


@pytest.mark.parametrize(
    ("float_degrees", "float_density"), [(0.5, math.inf), (2.0, 0.5), (3.0, 0.0)]
)
def test_density_at_zero(*, float_degrees: float, float_density: float) -> None:
    """The density at 0 is infinite, one half or zero with ``v`` below, at or above 2."""
    cls_law = ChiSquared(float_degrees_of_freedom=float_degrees)
    assert (cls_law.pdf(0.0), cls_law.cdf(0.0), cls_law.sf(0.0)) == (float_density, 0.0, 1.0)


def test_point_at_infinity() -> None:
    """No density and all the mass lie below infinity."""
    cls_law = ChiSquared(float_degrees_of_freedom=3.0)
    tuple_values = (cls_law.pdf(math.inf), cls_law.logpdf(math.inf), cls_law.cdf(math.inf))
    assert tuple_values == (0.0, -math.inf, 1.0)


def test_end_quantiles_and_moments() -> None:
    """The ends of the support, the mean ``v`` and the variance ``2v``."""
    cls_law = ChiSquared(float_degrees_of_freedom=3.0)
    tuple_values = (cls_law.ppf(0.0), cls_law.ppf(1.0), cls_law.mean(), cls_law.var())
    assert tuple_values == (0.0, math.inf, 3.0, 6.0)


def test_underflowing_quantile_raises() -> None:
    """With ``v = 1e-3`` the median is below the smallest float."""
    with pytest.raises(ArithmeticError, match="representable"):
        ChiSquared(float_degrees_of_freedom=1e-3).median()


@pytest.mark.parametrize("float_degrees", [0.0, -1.0, 1e-4, 2e8, math.inf, math.nan])
def test_degrees_outside_the_domain_raise(*, float_degrees: float) -> None:
    """The domain is ``[1e-3, 1e8]``."""
    with pytest.raises(ValueError, match="float_degrees_of_freedom"):
        ChiSquared(float_degrees_of_freedom=float_degrees)


@pytest.mark.parametrize("str_method", ["pdf", "logpdf", "cdf", "sf", "ppf", "isf"])
def test_nan_raises(*, str_method: str) -> None:
    """NaN input is invalid."""
    with pytest.raises(ValueError, match="must"):
        getattr(ChiSquared(float_degrees_of_freedom=3.0), str_method)(math.nan)


@pytest.mark.parametrize(
    ("float_degrees", "float_log_density"),
    [(0.5, math.inf), (2.0, math.log(0.5)), (3.0, -math.inf)],
)
def test_log_density_at_zero(*, float_degrees: float, float_log_density: float) -> None:
    """The logarithm of the three densities at 0."""
    assert ChiSquared(float_degrees_of_freedom=float_degrees).logpdf(0.0) == float_log_density


def test_log_density_far_beyond_the_mode_is_finite() -> None:
    """There ``(x - v) / v`` overflows, though the log density is about ``-x / 2``."""
    cls_law = ChiSquared(float_degrees_of_freedom=1e-3)
    assert cls_law.logpdf(1e308) == pytest.approx(-5e307, rel=1e-12, abs=0.0)


def test_density_above_the_float_range_raises() -> None:
    """Next to 0 the density with ``v`` below 2 exceeds the largest float."""
    with pytest.raises(OverflowError):
        ChiSquared(float_degrees_of_freedom=1e-3).pdf(1e-320)


@pytest.mark.parametrize(
    ("str_method", "float_argument", "float_expected", "float_tolerance"),
    [
        ("cdf", 99980000.0, 0.078642683798351603, 5e-7),
        ("sf", 100040000.0, 0.0023412791324203857, 5e-7),
        ("ppf", 1e-6, 99932790.824860092, 1e-10),
    ],
)
def test_large_degrees_of_freedom_match_the_reference(
    *, str_method: str, float_argument: float, float_expected: float, float_tolerance: float
) -> None:
    """At ``v = 1e8``; the values were computed with mpmath at 40 digits."""
    cls_law = ChiSquared(float_degrees_of_freedom=1e8)
    float_got = getattr(cls_law, str_method)(float_argument)
    assert float_got == pytest.approx(float_expected, rel=float_tolerance, abs=0.0)


def test_upper_tail_with_small_degrees_of_freedom() -> None:
    """The value was computed with mpmath at 50 digits."""
    cls_law = ChiSquared(float_degrees_of_freedom=1e-3)
    assert cls_law.sf(3.0) == pytest.approx(5.0043134171532828e-5, rel=1e-9, abs=0.0)
