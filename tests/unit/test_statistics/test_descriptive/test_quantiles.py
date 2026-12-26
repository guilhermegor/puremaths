"""Hyndman-Fan quantile types against reference values for ``[3, 1, 4, 1, 5, 9, 2, 6]``."""

import math

import pytest

from puremaths.statistics.descriptive.quantiles import ecdf, quantile


LIST_SAMPLE = [3, 1, 4, 1, 5, 9, 2, 6]


@pytest.mark.parametrize(
    ("int_type", "float_q", "float_expected"),
    [
        (1, 0.1, 1.0), (1, 0.25, 1.0), (1, 0.5, 3.0), (1, 0.9, 9.0),
        (2, 0.1, 1.0), (2, 0.25, 1.5), (2, 0.5, 3.5), (2, 0.9, 9.0),
        (3, 0.1, 1.0), (3, 0.25, 1.0), (3, 0.5, 3.0), (3, 0.9, 6.0),
        (4, 0.1, 1.0), (4, 0.25, 1.0), (4, 0.5, 3.0), (4, 0.9, 6.6),
        (5, 0.1, 1.0), (5, 0.25, 1.5), (5, 0.5, 3.5), (5, 0.9, 8.1),
        (6, 0.1, 1.0), (6, 0.25, 1.25), (6, 0.5, 3.5), (6, 0.9, 9.0),
        (7, 0.1, 1.0), (7, 0.25, 1.75), (7, 0.5, 3.5), (7, 0.9, 6.9),
        (8, 0.1, 1.0), (8, 0.25, 1.4166666666666665), (8, 0.5, 3.5), (8, 0.9, 8.5),
        (9, 0.1, 1.0), (9, 0.25, 1.4375), (9, 0.5, 3.5), (9, 0.9, 8.4),
    ],
)  # fmt: skip
def test_quantile_matches_reference(
    *, int_type: int, float_q: float, float_expected: float
) -> None:
    """Every definition reproduces the reference quantile.

    Parameters
    ----------
    int_type : int
        The Hyndman-Fan definition.
    float_q : float
        The probability.
    float_expected : float
        The reference value.
    """
    assert quantile(LIST_SAMPLE, float_q=float_q, int_type=int_type) == pytest.approx(
        float_expected, rel=1e-12
    )


def test_quantile_default_is_type_seven() -> None:
    """Without ``int_type`` the linear-interpolation definition applies."""
    assert quantile(LIST_SAMPLE, float_q=0.25) == pytest.approx(1.75, rel=1e-12)


@pytest.mark.parametrize(("float_q", "float_expected"), [(0.0, 1.0), (1.0, 9.0)])
def test_quantile_extremes_are_minimum_and_maximum(
    *, float_q: float, float_expected: float
) -> None:
    """Probabilities 0 and 1 give the sample extremes.

    Parameters
    ----------
    float_q : float
        The probability.
    float_expected : float
        The extreme.
    """
    assert quantile(LIST_SAMPLE, float_q=float_q) == float_expected


def test_quantile_of_single_value_is_that_value() -> None:
    """One observation is every quantile."""
    assert quantile([4.0], float_q=0.3, int_type=6) == 4.0


@pytest.mark.parametrize(
    ("float_q", "int_type"),
    [(-0.1, 7), (1.1, 7), (0.5, 0), (0.5, 10)],
    ids=["below", "above", "type-zero", "type-ten"],
)
def test_quantile_rejects_bad_arguments(*, float_q: float, int_type: int) -> None:
    """A probability outside ``[0, 1]`` or an unknown type is refused.

    Parameters
    ----------
    float_q : float
        The probability.
    int_type : int
        The definition.
    """
    with pytest.raises(ValueError, match="must"):
        quantile(LIST_SAMPLE, float_q=float_q, int_type=int_type)


@pytest.mark.parametrize(
    ("float_x", "float_expected"),
    [(0.0, 0.0), (1.0, 0.25), (4.5, 0.625), (9.0, 1.0), (math.inf, 1.0)],
)
def test_ecdf_counts_the_share_at_or_below(float_x: float, *, float_expected: float) -> None:
    """Ties count, and the value at an observation includes it.

    Parameters
    ----------
    float_x : float
        The point.
    float_expected : float
        The share of the sample at or below it.
    """
    assert ecdf(LIST_SAMPLE, float_x=float_x) == float_expected


@pytest.mark.parametrize(
    ("list_sample", "float_x"), [([1.0], math.nan), ([], 0.0), ([math.nan], 0.0)]
)
def test_ecdf_rejects_bad_input(list_sample: list[float], *, float_x: float) -> None:
    """A NaN point, an empty sample or a NaN observation raises.

    Parameters
    ----------
    list_sample : list[float]
        The sample.
    float_x : float
        The point.
    """
    with pytest.raises(ValueError, match="NaN|non-empty"):
        ecdf(list_sample, float_x=float_x)
