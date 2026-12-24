"""The normal approximation of the book's ch. 5, with and without the continuity correction."""

import math

import pytest
from scipy import stats

from puremaths.probability.discrete import Binomial, Poisson
from puremaths.probability.interface import DiscreteDistribution


TUPLE_LAWS = (
    Binomial(10, float_p=0.5),
    Binomial(50, float_p=0.1),
    Binomial(200, float_p=0.3),
    Binomial(1000, float_p=0.95),
    Poisson(5.0),
    Poisson(15.0),
    Poisson(400.0),
)


def _largest_errors(cls_law: DiscreteDistribution, *, int_width: int, float_shift: float) -> tuple:
    """Return the worst ``cdf`` error and the total error of the interval masses.

    The intervals are ``P(k < X <= k + width)``, summed rather than maximised: on a skewed
    law the skewness error can cancel the missing half unit at single points, as on
    ``B(1000, 0.95)``. Every edge of the normal interval is moved up by ``float_shift``,
    0.5 being the correction.
    """
    cls_normal = stats.norm(cls_law.mean(), cls_law.std())
    int_low = max(0, int(cls_law.mean() - 3.0 * cls_law.std()))
    range_point = range(int_low, int(cls_law.mean() + 3.0 * cls_law.std()))
    float_cdf = max(abs(cls_law.cdf(k) - cls_normal.cdf(k + float_shift)) for k in range_point)
    float_interval = sum(
        abs(
            (cls_law.cdf(k + int_width) - cls_law.cdf(k))
            - (cls_normal.cdf(k + int_width + float_shift) - cls_normal.cdf(k + float_shift))
        )
        for k in range_point
    )
    return float_cdf, float_interval


@pytest.mark.parametrize("cls_law", TUPLE_LAWS)
@pytest.mark.parametrize("int_width", [1, 3])
@pytest.mark.parametrize("float_wrong_shift", [0.0, -0.5])
def test_continuity_correction_is_closer_than_the_alternatives(
    *, cls_law: DiscreteDistribution, int_width: int, float_wrong_shift: float
) -> None:
    """Moving both edges up by half a unit beats no correction and the backwards one.

    A width of 1 is the point mass ``P(X = k + 1)``.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        A law above the book's threshold of 5.
    int_width : int
        Length of the interval.
    float_wrong_shift : float
        No correction (0) or the half unit taken the wrong way.
    """
    tuple_right = _largest_errors(cls_law, int_width=int_width, float_shift=0.5)
    tuple_wrong = _largest_errors(cls_law, int_width=int_width, float_shift=float_wrong_shift)
    assert all(a < b for a, b in zip(tuple_right, tuple_wrong, strict=True))


@pytest.mark.parametrize("cls_law", TUPLE_LAWS)
def test_corrected_approximation_is_within_one_over_the_deviation(
    *, cls_law: DiscreteDistribution
) -> None:
    """The error is of order ``1 / sqrt(var)``; the bound here is loose on purpose.

    Parameters
    ----------
    cls_law : DiscreteDistribution
        A law above the book's threshold of 5.
    """
    float_worst = max(_largest_errors(cls_law, int_width=1, float_shift=0.5))
    assert float_worst < 0.3 / math.sqrt(cls_law.var())
