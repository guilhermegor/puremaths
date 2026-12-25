"""The equally spaced discrete uniform against SciPy, its own sums and exact values."""

import math

import numpy as np
import pytest
from scipy import stats

from puremaths.probability.discrete import DiscreteUniform
from puremaths.probability.interface import FiniteDiscreteDistribution


@pytest.fixture
def die() -> DiscreteUniform:
    """Return a fair die."""
    return DiscreteUniform(6, float_start=1.0)


@pytest.mark.parametrize("str_method", ["pmf", "cdf", "sf"])
def test_the_unit_step_law_matches_randint(str_method: str) -> None:
    """SciPy's ``randint(-3, 9)``, at points, between them and outside."""
    arr_x = np.arange(-6.0, 12.0, 0.5)
    cls_law = DiscreteUniform(12, float_start=-3.0)
    arr_want = getattr(stats.randint(-3, 9), "pmf" if str_method == "pmf" else str_method)(arr_x)
    list_got = [getattr(cls_law, str_method)(x) for x in arr_x.tolist()]
    assert list_got == pytest.approx(arr_want.tolist(), rel=1e-14, abs=1e-15)


@pytest.mark.parametrize("str_method", ["ppf", "isf"])
def test_the_quantiles_match_randint(str_method: str) -> None:
    """Levels away from the steps, where rounding cannot decide."""
    arr_q = np.arange(0.01, 1.0, 0.0177)
    cls_law = DiscreteUniform(12, float_start=-3.0)
    list_got = [getattr(cls_law, str_method)(q) for q in arr_q.tolist()]
    assert list_got == getattr(stats.randint(-3, 9), str_method)(arr_q).tolist()


@pytest.mark.parametrize("str_method", ["mean", "var", "skewness", "kurtosis", "entropy"])
def test_the_closed_forms_match_the_summation_defaults(str_method: str) -> None:
    """The inherited sums are the oracle."""
    cls_law = DiscreteUniform(7, float_start=2.5, float_step=0.25)
    float_sum = getattr(FiniteDiscreteDistribution, str_method)(cls_law)
    assert getattr(cls_law, str_method)() == pytest.approx(float_sum, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("str_method", ["cdf", "sf"])
def test_the_quantile_is_the_inverse_at_every_point(str_method: str) -> None:
    """A step of 0.1, which no float holds exactly."""
    cls_law = DiscreteUniform(100, float_start=0.3, float_step=0.1)
    fn_inverse = {"cdf": cls_law.ppf, "sf": cls_law.isf}[str_method]
    list_point = list(cls_law.points())
    assert [fn_inverse(getattr(cls_law, str_method)(x)) for x in list_point] == list_point


@pytest.mark.parametrize(
    ("str_method", "float_q", "float_expected"),
    [("ppf", 0.0, 1.0), ("ppf", 1.0, 6.0), ("isf", 0.0, 6.0), ("isf", 1.0, 1.0)],
)
def test_the_end_levels(
    die: DiscreteUniform, *, str_method: str, float_q: float, float_expected: float
) -> None:
    """The ends of the support."""
    assert getattr(die, str_method)(float_q) == float_expected


def test_a_huge_law_costs_no_sum() -> None:
    """The last point of ``2**49`` keeps a survival of exactly ``2**-49``."""
    cls_law = DiscreteUniform(2**49)
    assert cls_law.sf(2.0**49 - 2.0) == 2.0**-49


@pytest.mark.parametrize(
    ("int_count", "float_start", "float_step"),
    [
        (0, 0.0, 1.0),
        (3, 0.0, 0.0),
        (3, 0.0, -1.0),
        (3, math.nan, 1.0),
        (3, 0.0, math.inf),
        (3, 1e16, 1.0),
        (2**54, 0.0, 1.0),
    ],
)
def test_bad_parameters_raise(*, int_count: int, float_start: float, float_step: float) -> None:
    """No points, no spacing, or points that float64 cannot tell apart."""
    with pytest.raises(ValueError, match="int_count|float_step"):
        DiscreteUniform(int_count, float_start=float_start, float_step=float_step)


@pytest.mark.parametrize("str_method", ["pmf", "cdf", "sf"])
def test_a_nan_point_raises(die: DiscreteUniform, *, str_method: str) -> None:
    """NaN is not a point."""
    with pytest.raises(ValueError, match="NaN"):
        getattr(die, str_method)(math.nan)


@pytest.mark.parametrize("str_method", ["skewness", "kurtosis"])
def test_a_single_point_has_no_shape(str_method: str) -> None:
    """Zero variance."""
    with pytest.raises(ValueError, match="variance"):
        getattr(DiscreteUniform(1), str_method)()
