"""``ContinuousDistribution``: the abstract density and the generic log-density and hazard."""

import math

import pytest

from puremaths.probability.interface.continuous_distribution import ContinuousDistribution


def test_continuous_distribution_abstract_surface_adds_pdf() -> None:
    """On top of the base surface only ``pdf`` is abstract."""
    assert ContinuousDistribution.__abstractmethods__ == {
        "mean",
        "var",
        "cdf",
        "_ppf",
        "support",
        "pdf",
    }


def test_logpdf_is_log_of_pdf(toy_uniform: ContinuousDistribution) -> None:
    """``logpdf(1) = log(0.5)``."""
    assert toy_uniform.logpdf(1.0) == pytest.approx(math.log(0.5))


def test_logpdf_outside_support_is_negative_infinity(
    toy_uniform: ContinuousDistribution,
) -> None:
    """A zero density gives ``-inf``."""
    assert toy_uniform.logpdf(5.0) == -math.inf


@pytest.mark.parametrize(("x", "expected"), [(0.0, 0.5), (1.0, 1.0), (1.5, 2.0)])
def test_hazard_is_pdf_over_sf(
    toy_uniform: ContinuousDistribution, *, x: float, expected: float
) -> None:
    """For the uniform on [0, 2] the hazard is ``0.5 / (1 - x/2)``."""
    assert toy_uniform.hazard(x) == pytest.approx(expected)


def test_support_is_the_pair_of_bounds(toy_uniform: ContinuousDistribution) -> None:
    """The toy returns its bounds."""
    assert toy_uniform.support() == (0.0, 2.0)


@pytest.mark.parametrize("x", [2.0, 5.0])
def test_hazard_where_the_survival_function_is_zero_is_infinite(
    toy_uniform: ContinuousDistribution, *, x: float
) -> None:
    """At and beyond the upper bound the failure rate is ``inf``, as in SciPy."""
    assert toy_uniform.hazard(x) == math.inf


@pytest.mark.parametrize("q", [-1.0, 1.5])
def test_ppf_validates_the_probability_in_the_base_class(
    toy_uniform: ContinuousDistribution, *, q: float
) -> None:
    """A subclass writes ``_ppf`` only; the public ``ppf`` rejects q outside [0, 1]."""
    with pytest.raises(ValueError, match="q"):
        toy_uniform.ppf(q)


def test_isf_reports_the_callers_probability(toy_uniform: ContinuousDistribution) -> None:
    """``isf(1.5)`` complains about ``1.5``."""
    with pytest.raises(ValueError, match=r"1\.5"):
        toy_uniform.isf(1.5)
