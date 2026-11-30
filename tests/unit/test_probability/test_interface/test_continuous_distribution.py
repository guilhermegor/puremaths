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
        "ppf",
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
