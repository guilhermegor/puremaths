"""Skewness, kurtosis and Bowley skewness against scipy.stats and hand-computed values."""

from collections.abc import Callable

import pytest
from scipy import stats

from puremaths.statistics.descriptive.moments import bowley_skewness, kurtosis, skewness


LIST_SAMPLE = [2, 8, 0, 4, 1, 9, 9, 0]
LIST_SKEWED = [1, 2, 2, 3, 4, 10, 20]


@pytest.mark.parametrize(
    ("str_estimator", "bool_bias"), [("g", True), ("G", False)], ids=["g1", "G1"]
)
def test_skewness_matches_scipy(*, str_estimator: str, bool_bias: bool) -> None:
    """``g1`` and ``G1`` equal ``scipy.stats.skew`` with and without bias.

    Parameters
    ----------
    str_estimator : str
        The estimator under test.
    bool_bias : bool
        The matching ``scipy`` flag.
    """
    assert skewness(LIST_SKEWED, str_estimator=str_estimator) == pytest.approx(
        stats.skew(LIST_SKEWED, bias=bool_bias), rel=1e-12
    )


@pytest.mark.parametrize(
    ("str_estimator", "bool_bias"), [("g", True), ("G", False)], ids=["g2", "G2"]
)
def test_kurtosis_matches_scipy(*, str_estimator: str, bool_bias: bool) -> None:
    """``g2`` and ``G2`` equal ``scipy.stats.kurtosis`` with and without bias.

    Parameters
    ----------
    str_estimator : str
        The estimator under test.
    bool_bias : bool
        The matching ``scipy`` flag.
    """
    assert kurtosis(LIST_SKEWED, str_estimator=str_estimator) == pytest.approx(
        stats.kurtosis(LIST_SKEWED, fisher=True, bias=bool_bias), rel=1e-12
    )


def test_pearson_kurtosis_matches_scipy() -> None:
    """``bool_fisher=False`` equals ``scipy.stats.kurtosis(fisher=False)``."""
    assert kurtosis(LIST_SAMPLE, bool_fisher=False) == pytest.approx(
        stats.kurtosis(LIST_SAMPLE, fisher=False), rel=1e-12
    )


def test_skewness_b1_is_g1_scaled_by_closed_form() -> None:
    """``b1 = g1 * ((n - 1) / n)**1.5`` with ``n = 8``."""
    assert skewness(LIST_SAMPLE, str_estimator="b") == pytest.approx(
        0.2650554122698573 * (7 / 8) ** 1.5, rel=1e-12
    )


def test_kurtosis_b2_is_closed_form_of_the_moment_ratio() -> None:
    """``b2 = (g2 + 3) * ((n - 1) / n)**2 - 3`` with ``n = 8``."""
    assert kurtosis(LIST_SAMPLE, str_estimator="b") == pytest.approx(
        (-1.6660010752838508 + 3.0) * (7 / 8) ** 2 - 3.0, rel=1e-12
    )


def test_skewness_of_symmetric_sample_is_zero() -> None:
    """A symmetric sample has no skew."""
    assert skewness([1, 2, 3, 4, 5]) == 0.0


@pytest.mark.parametrize(
    ("list_sample", "int_type", "float_expected"),
    [(LIST_SKEWED, 7, 0.6), ([1, 2, 3, 4, 5], 7, 0.0), ([1, 2, 3, 4, 5], 6, 0.0)],
    ids=["right-skewed", "symmetric", "symmetric-type-6"],
)
def test_bowley_skewness_matches_hand_computation(
    *, list_sample: list[float], int_type: int, float_expected: float
) -> None:
    """For ``[1, 2, 2, 3, 4, 10, 20]``, ``Q = (2, 3, 7)`` so ``(7 + 2 - 6) / 5 = 0.6``.

    Parameters
    ----------
    list_sample : list
        The sample.
    int_type : int
        The quantile definition.
    float_expected : float
        The hand-computed coefficient.
    """
    assert bowley_skewness(list_sample, int_type=int_type) == pytest.approx(
        float_expected, abs=1e-12
    )


def test_bowley_skewness_rejects_coinciding_quartiles() -> None:
    """Equal Q1 and Q3 leave the denominator at zero."""
    with pytest.raises(ValueError, match="quartiles coincide"):
        bowley_skewness([1.0, 1.0, 1.0, 1.0, 9.0])


@pytest.mark.parametrize("fn_moment", [skewness, kurtosis], ids=["skewness", "kurtosis"])
@pytest.mark.parametrize("str_estimator", ["g", "G", "b"])
def test_moment_rejects_constant_sample(
    *, fn_moment: Callable[..., float], str_estimator: str
) -> None:
    """A constant sample has no defined shape, whatever the estimator.

    Parameters
    ----------
    fn_moment : Callable
        The statistic under test.
    str_estimator : str
        The estimator.
    """
    with pytest.raises(ValueError, match="not all equal"):
        fn_moment([2.0, 2.0, 2.0, 2.0], str_estimator=str_estimator)


@pytest.mark.parametrize(
    ("fn_moment", "list_sample"),
    [(skewness, [1.0, 2.0]), (kurtosis, [1.0, 2.0, 4.0])],
    ids=["skewness", "kurtosis"],
)
def test_unbiased_moment_rejects_too_small_sample(
    *, fn_moment: Callable[..., float], list_sample: list[float]
) -> None:
    """``G1`` needs three observations and ``G2`` four.

    Parameters
    ----------
    fn_moment : Callable
        The statistic under test.
    list_sample : list
        A sample that is too short.
    """
    with pytest.raises(ValueError, match="at least"):
        fn_moment(list_sample, str_estimator="G")


@pytest.mark.parametrize("fn_moment", [skewness, kurtosis], ids=["skewness", "kurtosis"])
def test_moment_rejects_unknown_estimator(*, fn_moment: Callable[..., float]) -> None:
    """Only ``g``, ``G`` and ``b`` are accepted.

    Parameters
    ----------
    fn_moment : Callable
        The statistic under test.
    """
    with pytest.raises(ValueError, match="str_estimator"):
        fn_moment([1.0, 2.0, 4.0, 8.0], str_estimator="x")


@pytest.mark.parametrize("fn_moment", [skewness, kurtosis], ids=["skewness", "kurtosis"])
def test_moment_rejects_constant_sample_with_inexact_mean(
    *, fn_moment: Callable[..., float]
) -> None:
    """A constant sample is refused even when ``fsum(x) / n`` is not exactly the value.

    Parameters
    ----------
    fn_moment : Callable
        The statistic under test.
    """
    with pytest.raises(ValueError, match="all equal"):
        fn_moment([0.1, 0.1, 0.1])


@pytest.mark.parametrize(
    ("fn_moment", "fn_oracle"),
    [(skewness, stats.skew), (kurtosis, stats.kurtosis)],
    ids=["skewness", "kurtosis"],
)
@pytest.mark.parametrize(
    "list_sample",
    [[1e-200, 2e-200, 4e-200, 8e-200], [1e200, 2e200, 4e200, 8e200]],
    ids=["underflowing-squares", "overflowing-powers"],
)
def test_moment_is_scale_invariant_at_extreme_magnitudes(
    *,
    fn_moment: Callable[..., float],
    fn_oracle: Callable[..., float],
    list_sample: list[float],
) -> None:
    """Rescaled ``[1, 2, 4, 8]`` gives its shape, not a division by an underflowed ``m2``.

    Parameters
    ----------
    fn_moment : Callable
        The statistic under test.
    fn_oracle : Callable
        The scipy.stats estimator with the same definition.
    list_sample : list
        ``[1, 2, 4, 8]`` scaled near the ends of the float range.
    """
    assert fn_moment(list_sample) == pytest.approx(fn_oracle([1, 2, 4, 8]), rel=1e-12)


def test_bowley_skewness_rejects_quartiles_inside_one_run_of_ties() -> None:
    """Type 8 puts both quartiles in the run of ``123.456``, with weights that do not add to 1.

    Interpolating there used to leave ``Q1`` one ulp below ``Q3``, so the ratio was garbage.
    """
    with pytest.raises(ValueError, match="quartiles coincide"):
        bowley_skewness([-1.0, *[123.456] * 8, 1e9], int_type=8)
