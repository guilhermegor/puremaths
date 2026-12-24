"""Variance, standard deviation and EWMA variance against reference values."""

import numpy as np
import pytest

from puremaths.statistics.descriptive.dispersion import (
    ewma_variance,
    standard_deviation,
    variance,
)


LIST_SAMPLE = [2, 8, 0, 4, 1, 9, 9, 0]


@pytest.mark.parametrize(
    ("int_ddof", "float_expected"),
    [(1, 15.839285714285714), (0, 13.859375)],
    ids=["sample", "population"],
)
def test_variance_matches_reference(*, int_ddof: int, float_expected: float) -> None:
    """Sample and population variance equal the textbook values.

    Parameters
    ----------
    int_ddof : int
        Delta degrees of freedom.
    float_expected : float
        The reference variance.
    """
    assert variance(LIST_SAMPLE, int_ddof=int_ddof) == pytest.approx(float_expected, rel=1e-14)


def test_standard_deviation_is_root_of_sample_variance() -> None:
    """The default standard deviation is the sample one."""
    assert standard_deviation(LIST_SAMPLE) == pytest.approx(3.9798600118956085, rel=1e-14)


def test_welford_matches_two_pass_on_ill_conditioned_data() -> None:
    """A 1e9 offset leaves the variance of ``[4, 7, 13, 16]`` at 30."""
    assert variance([1e9 + 4, 1e9 + 7, 1e9 + 13, 1e9 + 16]) == pytest.approx(30.0, rel=1e-12)


def test_variance_of_constant_series_is_zero() -> None:
    """No spread gives zero."""
    assert variance([3.0, 3.0, 3.0]) == 0.0


@pytest.mark.parametrize(
    ("list_sample", "int_ddof"),
    [([1.0], 1), ([1.0, 2.0], -1), ([1.0, 2.0], 2)],
    ids=["one-observation", "negative-ddof", "ddof-too-large"],
)
def test_variance_rejects_bad_degrees_of_freedom(
    *, list_sample: list[float], int_ddof: int
) -> None:
    """Too few observations or a bad ``ddof`` is refused.

    Parameters
    ----------
    list_sample : list
        The sample.
    int_ddof : int
        Delta degrees of freedom.
    """
    with pytest.raises(ValueError, match="int_ddof"):
        variance(list_sample, int_ddof=int_ddof)


def test_ewma_variance_matches_recursion() -> None:
    """The RiskMetrics series equals the hand-run recursion with decay 0.94."""
    np.testing.assert_allclose(
        ewma_variance([0.01, -0.02, 0.015, 0.03]),
        [0.0001, 0.000118, 0.00012442, 0.0001709548],
        rtol=1e-12,
    )


@pytest.mark.parametrize("float_decay", [0.0, 1.0, 1.5], ids=["zero", "one", "above"])
def test_ewma_variance_rejects_decay_outside_open_unit_interval(*, float_decay: float) -> None:
    """The decay must lie strictly in ``(0, 1)``.

    Parameters
    ----------
    float_decay : float
        The decay factor.
    """
    with pytest.raises(ValueError, match="float_decay"):
        ewma_variance([0.01, 0.02], float_decay=float_decay)
