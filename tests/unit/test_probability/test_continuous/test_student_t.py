"""Student's t against scipy.stats, the normal limit and reference values."""

import math

import numpy as np
import pytest
from scipy import stats

from puremaths.probability.continuous import StudentT


@pytest.mark.parametrize("float_degrees", [0.3, 1.0, 2.0, 7.5, 100.0, 1e4])
@pytest.mark.parametrize("str_method", ["pdf", "cdf", "sf"])
@pytest.mark.parametrize("float_x", [-30.0, -1.3, -1e-9, 0.0, 0.7, 4.0, 1e3])
def test_point_methods_match_scipy(
    *, float_degrees: float, str_method: str, float_x: float
) -> None:
    """Values and both tails agree with SciPy to a relative tolerance."""
    cls_law = StudentT(float_degrees_of_freedom=float_degrees)
    float_expected = getattr(stats.t(float_degrees), str_method)(float_x)
    assert getattr(cls_law, str_method)(float_x) == pytest.approx(
        float_expected, rel=1e-9, abs=0.0
    )


@pytest.mark.parametrize("float_degrees", [0.5, 3.0, 1e5])
@pytest.mark.parametrize("str_method", ["ppf", "isf"])
@pytest.mark.parametrize("float_q", [1e-20, 0.4999999, 0.8, 1.0 - 1e-9])
def test_quantiles_match_scipy(*, float_degrees: float, str_method: str, float_q: float) -> None:
    """Quantiles agree with SciPy in the tails and next to the median."""
    cls_law = StudentT(float_degrees_of_freedom=float_degrees)
    float_expected = getattr(stats.t(float_degrees), str_method)(float_q)
    assert getattr(cls_law, str_method)(float_q) == pytest.approx(
        float_expected, rel=1e-8, abs=0.0
    )


def _sweep_errors(cls_random: np.random.Generator) -> tuple[float, float]:
    """Return the relative errors of one random ``cdf`` against SciPy and of one round trip."""
    float_degrees = 10 ** cls_random.uniform(-0.5, 5)
    float_q = cls_random.uniform(1e-6, 1.0 - 1e-6)
    float_x = cls_random.uniform(-20.0, 20.0)
    cls_law = StudentT(float_degrees_of_freedom=float_degrees)
    return (
        abs(cls_law.cdf(float_x) / stats.t.cdf(float_x, float_degrees) - 1.0),
        abs(cls_law.cdf(cls_law.ppf(float_q)) / float_q - 1.0),
    )


def test_random_arguments_agree_with_scipy_and_invert() -> None:
    """Seeded sweep: cdf matches SciPy and ``cdf(ppf(p)) == p``."""
    cls_random = np.random.default_rng(26)
    list_error = [max(_sweep_errors(cls_random)) for _ in range(25)]
    assert (len(list_error), max(list_error) < 1e-8) == (25, True)


@pytest.mark.parametrize("float_x", [-5.0, -1.0, 0.0, 2.0, 6.0])
def test_large_degrees_of_freedom_approach_the_normal(*, float_x: float) -> None:
    """At ``v = 1e8`` the law is the standard normal to about ``x^4 / v``."""
    cls_law = StudentT(float_degrees_of_freedom=1e8)
    assert (cls_law.pdf(float_x), cls_law.sf(float_x)) == pytest.approx(
        (stats.norm.pdf(float_x), stats.norm.sf(float_x)), rel=1e-5, abs=0.0
    )


def test_pdf_at_large_degrees_of_freedom_matches_the_reference() -> None:
    """The value was computed with mpmath at 60 digits."""
    cls_law = StudentT(float_degrees_of_freedom=1e8)
    assert cls_law.pdf(3.0) == pytest.approx(0.0044318490988745194, rel=1e-13, abs=0.0)


def test_far_tail_beyond_the_square_overflow() -> None:
    """At ``|x| = 1e200`` the Cauchy tail is ``1 / (pi x)``, though ``x^2`` overflows."""
    cls_law = StudentT(float_degrees_of_freedom=1.0)
    float_tail = cls_law.sf(1e200)
    assert (float_tail, cls_law.logpdf(1e200), cls_law.isf(float_tail)) == pytest.approx(
        (1.0 / (math.pi * 1e200), -math.log(math.pi) - 400 * math.log(10), 1e200),
        rel=1e-12,
        abs=0.0,
    )


@pytest.mark.parametrize(
    ("float_x", "tuple_expected"),
    [(-math.inf, (0.0, 1.0, 0.0)), (math.inf, (1.0, 0.0, 0.0))],
)
def test_infinite_points(*, float_x: float, tuple_expected: tuple[float, ...]) -> None:
    """Infinity is accepted."""
    cls_law = StudentT(float_degrees_of_freedom=3.0)
    assert (cls_law.cdf(float_x), cls_law.sf(float_x), cls_law.pdf(float_x)) == tuple_expected


def test_end_quantiles_are_infinite() -> None:
    """``q = 0`` and ``q = 1`` give the ends of the support."""
    cls_law = StudentT(float_degrees_of_freedom=3.0)
    tuple_ends = (cls_law.ppf(0.0), cls_law.ppf(1.0), cls_law.isf(1.0), cls_law.isf(0.0))
    assert tuple_ends == 2 * cls_law.support()


def test_unrepresentable_quantile_raises() -> None:
    """With ``v = 1e-3`` the 1e-12 quantile is far beyond the float range."""
    with pytest.raises(ArithmeticError, match="representable"):
        StudentT(float_degrees_of_freedom=1e-3).ppf(1e-12)


@pytest.mark.parametrize("float_degrees", [0.5, 1.0])
@pytest.mark.parametrize("str_method", ["mean", "var", "std"])
def test_undefined_moments_raise(*, float_degrees: float, str_method: str) -> None:
    """Up to one degree of freedom there is no mean."""
    with pytest.raises(ValueError, match="undefined"):
        getattr(StudentT(float_degrees_of_freedom=float_degrees), str_method)()


@pytest.mark.parametrize(
    ("float_degrees", "float_var"), [(1.5, math.inf), (2.0, math.inf), (6.0, 1.5)]
)
def test_moments(*, float_degrees: float, float_var: float) -> None:
    """The variance is infinite up to two degrees of freedom."""
    cls_law = StudentT(float_degrees_of_freedom=float_degrees)
    assert (cls_law.mean(), cls_law.var()) == (0.0, float_var)


@pytest.mark.parametrize("float_degrees", [0.0, -1.0, 1e-4, 2e8, math.inf, math.nan])
def test_degrees_outside_the_domain_raise(*, float_degrees: float) -> None:
    """The domain is ``[1e-3, 1e8]``."""
    with pytest.raises(ValueError, match="float_degrees_of_freedom"):
        StudentT(float_degrees_of_freedom=float_degrees)


@pytest.mark.parametrize("str_method", ["pdf", "logpdf", "cdf", "sf", "ppf", "isf"])
def test_nan_raises(*, str_method: str) -> None:
    """NaN input is invalid."""
    with pytest.raises(ValueError, match="must"):
        getattr(StudentT(float_degrees_of_freedom=3.0), str_method)(math.nan)


def test_log_density_far_out_with_small_degrees_of_freedom_is_finite() -> None:
    """There ``x / sqrt(v)`` overflows, though the log density is about ``-713``."""
    cls_law = StudentT(float_degrees_of_freedom=1e-3)
    float_slope = cls_law.logpdf(1e308) - cls_law.logpdf(1e300)
    assert float_slope == pytest.approx(-1.001 * 8 * math.log(10), rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    ("str_method", "float_argument", "float_expected"),
    [
        ("cdf", -3.0, 0.0013498983640187472),
        ("sf", 5.0, 2.866520550633643e-7),
        ("ppf", 0.975, 1.9599640082627668),
    ],
)
def test_large_degrees_of_freedom_match_the_reference(
    *, str_method: str, float_argument: float, float_expected: float
) -> None:
    """At ``v = 1e8``; the values were computed with mpmath at 40 digits."""
    cls_law = StudentT(float_degrees_of_freedom=1e8)
    float_got = getattr(cls_law, str_method)(float_argument)
    assert float_got == pytest.approx(float_expected, rel=5e-7, abs=0.0)


@pytest.mark.parametrize(
    ("float_degrees", "float_x", "float_expected"),
    [(1e8, 1.7, 0.044565464313409415), (1e-3, 1e3, 0.49450325292732594)],
)
def test_upper_tail_at_extreme_degrees_of_freedom(
    *, float_degrees: float, float_x: float, float_expected: float
) -> None:
    """Values computed with mpmath at 50 digits."""
    cls_law = StudentT(float_degrees_of_freedom=float_degrees)
    assert cls_law.sf(float_x) == pytest.approx(float_expected, rel=1e-9, abs=0.0)
