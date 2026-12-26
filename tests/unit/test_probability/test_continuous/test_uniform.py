"""The uniform law against scipy.stats and the book's values."""

import math

import pytest
from scipy import stats

from puremaths.probability.continuous import Uniform


@pytest.mark.parametrize("str_method", ["pdf", "cdf", "sf"])
@pytest.mark.parametrize("float_x", [-math.inf, -3.0, -2.0, 0.25, 5.0, 6.0, math.inf])
def test_point_methods_match_scipy(*, str_method: str, float_x: float) -> None:
    """``U(-2, 5)`` equals SciPy's ``loc=-2, scale=7``, ends included."""
    cls_law = Uniform(float_low=-2.0, float_high=5.0)
    float_expected = getattr(stats.uniform(loc=-2.0, scale=7.0), str_method)(float_x)
    assert getattr(cls_law, str_method)(float_x) == pytest.approx(
        float_expected, rel=1e-15, abs=0.0
    )


@pytest.mark.parametrize("str_method", ["ppf", "isf"])
@pytest.mark.parametrize("float_q", [0.0, 1e-12, 0.3, 0.5, 0.9, 1.0])
def test_quantiles_match_scipy(*, str_method: str, float_q: float) -> None:
    """Quantiles agree with SciPy and hit both ends exactly."""
    cls_law = Uniform(float_low=-2.0, float_high=5.0)
    float_expected = getattr(stats.uniform(loc=-2.0, scale=7.0), str_method)(float_q)
    assert getattr(cls_law, str_method)(float_q) == pytest.approx(float_expected, abs=1e-15)


def test_standard_uniform_moments_are_the_book_values() -> None:
    """``U(0, 1)`` has mean 1/2 and variance 1/12."""
    cls_law = Uniform(float_low=0.0, float_high=1.0)
    tuple_values = (cls_law.mean(), cls_law.var(), *cls_law.support())
    assert tuple_values == (0.5, 1.0 / 12.0, 0.0, 1.0)


@pytest.mark.parametrize(
    ("float_low", "float_high"),
    [(1.0, 1.0), (2.0, 1.0), (math.nan, 1.0), (0.0, math.inf), (-1e308, 1e308)],
)
def test_invalid_ends_raise(*, float_low: float, float_high: float) -> None:
    """The ends must be ordered, finite and have a finite width."""
    with pytest.raises(ValueError, match="float_low"):
        Uniform(float_low=float_low, float_high=float_high)


@pytest.mark.parametrize("str_method", ["pdf", "logpdf", "cdf", "sf", "ppf", "isf"])
def test_nan_raises(*, str_method: str) -> None:
    """NaN input is invalid."""
    with pytest.raises(ValueError, match="must"):
        getattr(Uniform(float_low=0.0, float_high=1.0), str_method)(math.nan)


def test_unrepresentable_density_raises() -> None:
    """A density above the float range is an error, not ``inf``."""
    with pytest.raises(OverflowError, match="density"):
        Uniform(float_low=0.0, float_high=1e-310).pdf(0.0)


def test_logpdf_of_a_tiny_width_is_finite() -> None:
    """The logarithm of a density that overflows is representable."""
    cls_law = Uniform(float_low=0.0, float_high=1e-310)
    assert (cls_law.logpdf(0.0), cls_law.logpdf(1.0)) == (-math.log(1e-310), -math.inf)


def test_unrepresentable_variance_raises() -> None:
    """A variance above the float range is an error, not ``inf``."""
    with pytest.raises(OverflowError):
        Uniform(float_low=0.0, float_high=1e200).var()
