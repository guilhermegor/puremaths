"""The private checks shared by the distribution base classes."""

import math

import pytest

from puremaths._internal.utils.probability_checks import check_probability, log_or_neg_inf


def test_log_or_neg_inf_of_zero_is_negative_infinity() -> None:
    """Only an exact zero is ``-inf``."""
    assert log_or_neg_inf(0.0) == -math.inf


def test_log_or_neg_inf_of_a_positive_is_its_log() -> None:
    """``log(e) = 1``."""
    assert log_or_neg_inf(math.e) == pytest.approx(1.0)


def test_log_or_neg_inf_of_nan_is_nan() -> None:
    """A NaN density is not "zero probability"."""
    assert math.isnan(log_or_neg_inf(math.nan))


def test_log_or_neg_inf_of_a_negative_raises() -> None:
    """A negative density is a bug upstream, so it is not hidden as ``-inf``."""
    with pytest.raises(ValueError, match="non-negative"):
        log_or_neg_inf(-0.1)


@pytest.mark.parametrize("float_value", [-0.1, 1.1])
def test_check_probability_closed_interval_rejects_outside(float_value: float) -> None:
    """``[0, 1]`` rejects values beyond either end."""
    with pytest.raises(ValueError, match="q"):
        check_probability(float_value, str_name="q")


@pytest.mark.parametrize("float_value", [0.0, 1.0])
def test_check_probability_open_interval_rejects_the_ends(float_value: float) -> None:
    """``(0, 1)`` rejects both ends."""
    with pytest.raises(ValueError, match="confidence"):
        check_probability(float_value, str_name="confidence", bool_open_bounds=True)
