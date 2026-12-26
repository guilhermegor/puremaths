"""The F law against scipy.stats and reference values."""

import math

import numpy as np
import pytest
from scipy import stats

from puremaths.probability.continuous import FDistribution


def _law(float_numerator: float, *, float_denominator: float) -> FDistribution:
    """Return the F law with the given degrees of freedom."""
    return FDistribution(
        float_degrees_of_freedom_numerator=float_numerator,
        float_degrees_of_freedom_denominator=float_denominator,
    )


_LIST_DEGREES = [(0.5, 3.0), (1.0, 1.0), (2.0, 10.0), (7.0, 0.5), (50.0, 80.0), (1e4, 5.0)]


@pytest.mark.parametrize(("float_numerator", "float_denominator"), _LIST_DEGREES)
@pytest.mark.parametrize("str_method", ["pdf", "cdf", "sf"])
@pytest.mark.parametrize("float_x", [-1.0, 1e-9, 0.3, 1.0, 1.2, 8.0, 1e6])
def test_point_methods_match_scipy(
    *, float_numerator: float, float_denominator: float, str_method: str, float_x: float
) -> None:
    """Values and both tails agree with SciPy to a relative tolerance."""
    cls_law = _law(float_numerator, float_denominator=float_denominator)
    float_expected = getattr(stats.f(float_numerator, float_denominator), str_method)(float_x)
    assert getattr(cls_law, str_method)(float_x) == pytest.approx(
        float_expected, rel=1e-9, abs=0.0
    )


@pytest.mark.parametrize(("float_numerator", "float_denominator"), _LIST_DEGREES)
@pytest.mark.parametrize("str_method", ["ppf", "isf"])
@pytest.mark.parametrize("float_q", [1e-12, 0.2, 0.8, 1.0 - 1e-9])
def test_quantiles_invert_against_scipy(
    *, float_numerator: float, float_denominator: float, str_method: str, float_q: float
) -> None:
    """SciPy's cdf or sf, whichever side is smaller, returns the probability asked for."""
    cls_law = _law(float_numerator, float_denominator=float_denominator)
    float_x = getattr(cls_law, str_method)(float_q)
    str_side = "cdf" if (str_method == "ppf") == (float_q <= 0.5) else "sf"
    float_back = getattr(stats.f(float_numerator, float_denominator), str_side)(float_x)
    assert float_back == pytest.approx(min(float_q, 1.0 - float_q), rel=1e-8, abs=0.0)


def _sweep_errors(cls_random: np.random.Generator) -> tuple[float, float]:
    """Return the relative errors of one random ``cdf`` against SciPy and of one round trip."""
    float_numerator = 10 ** cls_random.uniform(-0.3, 3)
    float_denominator = 10 ** cls_random.uniform(-0.3, 3)
    float_q = cls_random.uniform(1e-6, 1.0 - 1e-6)
    float_x = 10 ** cls_random.uniform(-2, 2)
    cls_law = _law(float_numerator, float_denominator=float_denominator)
    float_expected = stats.f.cdf(float_x, float_numerator, float_denominator)
    return (
        abs(cls_law.cdf(float_x) - float_expected) / max(float_expected, 1e-300),
        abs(cls_law.cdf(cls_law.ppf(float_q)) / float_q - 1.0),
    )


def test_random_arguments_agree_with_scipy_and_invert() -> None:
    """Seeded sweep: cdf matches SciPy and ``cdf(ppf(p)) == p``."""
    cls_random = np.random.default_rng(26)
    list_error = [max(_sweep_errors(cls_random)) for _ in range(25)]
    assert (len(list_error), max(list_error) < 1e-8) == (25, True)


def test_pdf_at_large_degrees_of_freedom_matches_the_reference() -> None:
    """The value was computed with mpmath at 60 digits."""
    cls_law = _law(1e8, float_denominator=1e8)
    assert cls_law.pdf(1.0005) == pytest.approx(87.734621845996605, rel=1e-11, abs=0.0)


def test_cdf_next_to_zero_does_not_round_to_one() -> None:
    """With a small ``v1`` the mass sits at tiny ``x``, where ``1 - y`` rounds to 1.

    The value was computed with mpmath at 60 digits; SciPy's ``sf`` returns 1 near here.
    """
    cls_law = _law(0.0035, float_denominator=86.0)
    assert cls_law.cdf(1e-42) == pytest.approx(0.83580325929199696, rel=1e-12, abs=0.0)


def test_far_tails_beyond_the_odds_range() -> None:
    """``F(2, 2)`` has ``sf = 1 / (1 + x)``, checked where ``1 - y`` is below 1e-30."""
    cls_law = _law(2.0, float_denominator=2.0)
    assert (cls_law.sf(1e200), cls_law.cdf(1e-200)) == pytest.approx(
        (1e-200, 1e-200), rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize(
    ("float_numerator", "float_density"), [(0.5, math.inf), (2.0, 1.0), (3.0, 0.0)]
)
def test_density_at_zero(*, float_numerator: float, float_density: float) -> None:
    """The density at 0 is infinite, one or zero with ``v1`` below, at or above 2."""
    cls_law = _law(float_numerator, float_denominator=5.0)
    assert (cls_law.pdf(0.0), cls_law.cdf(0.0), cls_law.sf(0.0)) == (float_density, 0.0, 1.0)


def test_point_at_infinity() -> None:
    """No density and all the mass lie below infinity."""
    cls_law = _law(3.0, float_denominator=5.0)
    tuple_values = (cls_law.pdf(math.inf), cls_law.logpdf(math.inf), cls_law.cdf(math.inf))
    assert tuple_values == (0.0, -math.inf, 1.0)


def test_end_quantiles() -> None:
    """``q = 0`` and ``q = 1`` give the ends of the support."""
    cls_law = _law(3.0, float_denominator=5.0)
    tuple_ends = (cls_law.ppf(0.0), cls_law.ppf(1.0), cls_law.isf(1.0), cls_law.isf(0.0))
    assert tuple_ends == 2 * cls_law.support()


@pytest.mark.parametrize(
    ("float_denominator", "float_mean", "float_var"),
    [(3.0, 3.0, math.inf), (4.0, 2.0, math.inf), (10.0, 1.25, 1.3541666666666667)],
)
def test_moments(*, float_denominator: float, float_mean: float, float_var: float) -> None:
    """The variance is infinite up to four degrees of freedom in the denominator."""
    cls_law = _law(5.0, float_denominator=float_denominator)
    assert (cls_law.mean(), cls_law.var()) == pytest.approx((float_mean, float_var))


def test_infinite_mean() -> None:
    """Up to two degrees of freedom the mean diverges."""
    assert _law(5.0, float_denominator=2.0).mean() == math.inf


def test_variance_with_an_infinite_mean_raises() -> None:
    """There is no variance about an infinite mean."""
    with pytest.raises(ValueError, match="undefined"):
        _law(5.0, float_denominator=2.0).var()


@pytest.mark.parametrize(
    ("float_numerator", "float_denominator", "str_name"),
    [(0.0, 1.0, "numerator"), (1.0, 2e8, "denominator"), (math.nan, 1.0, "numerator")],
)
def test_degrees_outside_the_domain_raise(
    *, float_numerator: float, float_denominator: float, str_name: str
) -> None:
    """The domain is ``[1e-3, 1e8]`` for both."""
    with pytest.raises(ValueError, match=str_name):
        _law(float_numerator, float_denominator=float_denominator)


@pytest.mark.parametrize("str_method", ["pdf", "logpdf", "cdf", "sf", "ppf", "isf"])
def test_nan_raises(*, str_method: str) -> None:
    """NaN input is invalid."""
    with pytest.raises(ValueError, match="must"):
        getattr(_law(3.0, float_denominator=5.0), str_method)(math.nan)


@pytest.mark.parametrize(
    ("float_numerator", "float_log_density"),
    [(0.5, math.inf), (2.0, 0.0), (3.0, -math.inf)],
)
def test_log_density_at_zero(*, float_numerator: float, float_log_density: float) -> None:
    """The logarithm of the three densities at 0."""
    assert _law(float_numerator, float_denominator=5.0).logpdf(0.0) == float_log_density


def test_density_above_the_float_range_raises() -> None:
    """Next to 0 the density with ``v1`` below 2 exceeds the largest float."""
    with pytest.raises(OverflowError):
        _law(1e-3, float_denominator=5.0).pdf(1e-320)


@pytest.mark.parametrize(
    ("float_denominator", "str_method", "float_argument", "float_expected"),
    [
        (1e8, "cdf", 0.9995, 0.0061987153830262481),
        (1e8, "sf", 1.001, 2.9038936209617248e-7),
        (10.0, "ppf", 0.95, 2.5378784344871829),
    ],
)
def test_large_degrees_of_freedom_match_the_reference(
    *, float_denominator: float, str_method: str, float_argument: float, float_expected: float
) -> None:
    """With ``v1 = 1e8``; the values were computed with mpmath at 40 digits."""
    cls_law = _law(1e8, float_denominator=float_denominator)
    float_got = getattr(cls_law, str_method)(float_argument)
    assert float_got == pytest.approx(float_expected, rel=2e-7, abs=0.0)


@pytest.mark.parametrize(
    ("float_numerator", "float_denominator", "float_x", "float_expected"),
    [
        (1e-3, 1e8, 1900.0, 0.00011942754393346859),
        (1e-3, 1e8, 1.0, 0.0035061379064789544),
        (1e-2, 1e8, 200.0, 0.0011025250826280752),
        (1e-3, 1e6, 1900.0, 0.00011942791723783522),
    ],
)
def test_small_upper_tail_beside_a_large_shape(
    *, float_numerator: float, float_denominator: float, float_x: float, float_expected: float
) -> None:
    """The lower side is near 1, so its error is amplified; mpmath values at 50 digits."""
    cls_law = _law(float_numerator, float_denominator=float_denominator)
    assert cls_law.sf(float_x) == pytest.approx(float_expected, rel=1e-9, abs=0.0)
