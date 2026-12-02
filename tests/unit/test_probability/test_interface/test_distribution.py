"""The generic defaults of ``Distribution``, exercised through a toy uniform law."""

import math

import pytest

from puremaths.probability.interface.continuous_distribution import ContinuousDistribution
from puremaths.probability.interface.discrete_distribution import DiscreteDistribution
from puremaths.probability.interface.distribution import Distribution


def test_distribution_instantiated_directly_raises_type_error() -> None:
    """The abstract base cannot be instantiated."""
    with pytest.raises(TypeError):
        Distribution()  # type: ignore[abstract]


def test_distribution_abstract_surface_is_the_issue_surface() -> None:
    """The abstract methods are mean, var, cdf, support and ``_ppf`` behind the public ``ppf``."""
    assert Distribution.__abstractmethods__ == {"mean", "var", "cdf", "_ppf", "support"}


def test_discrete_interface_extends_distribution() -> None:
    """``DiscreteDistribution`` is a ``Distribution``."""
    assert issubclass(DiscreteDistribution, Distribution)


def test_continuous_interface_extends_distribution() -> None:
    """``ContinuousDistribution`` is a ``Distribution``."""
    assert issubclass(ContinuousDistribution, Distribution)


def test_std_is_square_root_of_var(toy_uniform: Distribution) -> None:
    """The default standard deviation is ``sqrt(1/3)`` for the uniform on [0, 2]."""
    assert toy_uniform.std() == pytest.approx(0.5773502691896257)


@pytest.mark.parametrize(("x", "expected"), [(0.0, 1.0), (1.0, 0.5), (2.0, 0.0), (3.0, 0.0)])
def test_sf_is_one_minus_cdf(toy_uniform: Distribution, *, x: float, expected: float) -> None:
    """The survival function is ``1 - x/2`` clipped to [0, 1]."""
    assert toy_uniform.sf(x) == pytest.approx(expected)


def test_isf_is_ppf_of_complement(toy_uniform: Distribution) -> None:
    """``isf(0.25) = ppf(0.75) = 1.5``."""
    assert toy_uniform.isf(0.25) == pytest.approx(1.5)


def test_median_is_ppf_half(toy_uniform: Distribution) -> None:
    """The median of the uniform on [0, 2] is 1."""
    assert toy_uniform.median() == pytest.approx(1.0)


def test_interval_returns_central_quantiles(toy_uniform: Distribution) -> None:
    """The central 50% interval of the uniform on [0, 2] is (0.5, 1.5)."""
    assert toy_uniform.interval(0.5) == pytest.approx((0.5, 1.5))


@pytest.mark.parametrize("confidence", [0.1, 0.5, 0.95])
def test_interval_holds_the_requested_probability(
    toy_uniform: Distribution, *, confidence: float
) -> None:
    """``cdf(hi) - cdf(lo)`` equals the confidence."""
    tuple_bounds = toy_uniform.interval(confidence)
    assert toy_uniform.cdf(tuple_bounds[1]) - toy_uniform.cdf(tuple_bounds[0]) == pytest.approx(
        confidence
    )


@pytest.mark.parametrize("confidence", [0.0, 1.0, -0.2, 1.5])
def test_interval_confidence_out_of_range_raises(
    toy_uniform: Distribution, *, confidence: float
) -> None:
    """A confidence outside (0, 1) is rejected."""
    with pytest.raises(ValueError, match="confidence"):
        toy_uniform.interval(confidence)


def test_logcdf_is_log_of_cdf(toy_uniform: Distribution) -> None:
    """``logcdf(1) = log(0.5)``."""
    assert toy_uniform.logcdf(1.0) == pytest.approx(math.log(0.5))


def test_logcdf_below_support_is_negative_infinity(toy_uniform: Distribution) -> None:
    """A zero cdf gives ``-inf``, not an error."""
    assert toy_uniform.logcdf(-1.0) == -math.inf


def test_logsf_is_log_of_sf(toy_uniform: Distribution) -> None:
    """``logsf(1) = log(0.5)``."""
    assert toy_uniform.logsf(1.0) == pytest.approx(math.log(0.5))


def test_cumhazard_is_minus_log_sf(toy_uniform: Distribution) -> None:
    """``cumhazard(1) = log 2``."""
    assert toy_uniform.cumhazard(1.0) == pytest.approx(math.log(2.0))
