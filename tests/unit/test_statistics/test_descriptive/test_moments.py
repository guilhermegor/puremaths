"""Skewness and kurtosis against reference values for ``[2, 8, 0, 4, 1, 9, 9, 0]``."""

from collections.abc import Callable

import pytest

from puremaths.statistics.descriptive.moments import kurtosis, skewness


LIST_SAMPLE = [2, 8, 0, 4, 1, 9, 9, 0]


@pytest.mark.parametrize(
    ("bool_bias", "float_expected"),
    [(True, 0.2650554122698573), (False, 0.33058218040797466)],
    ids=["biased", "unbiased"],
)
def test_skewness_matches_reference(*, bool_bias: bool, float_expected: float) -> None:
    """Both skewness forms equal the reference values.

    Parameters
    ----------
    bool_bias : bool
        Whether the biased form is used.
    float_expected : float
        The reference value.
    """
    assert skewness(LIST_SAMPLE, bool_bias=bool_bias) == pytest.approx(float_expected, rel=1e-12)


@pytest.mark.parametrize(
    ("bool_fisher", "bool_bias", "float_expected"),
    [
        (True, True, -1.6660010752838508),
        (False, True, 1.3339989247161492),
        (True, False, -2.098602258096087),
        (False, False, 0.901397741903913),
    ],
    ids=["fisher-biased", "pearson-biased", "fisher-unbiased", "pearson-unbiased"],
)
def test_kurtosis_matches_reference(
    *, bool_fisher: bool, bool_bias: bool, float_expected: float
) -> None:
    """All four kurtosis forms equal the reference values.

    Parameters
    ----------
    bool_fisher : bool
        Whether excess kurtosis is returned.
    bool_bias : bool
        Whether the biased form is used.
    float_expected : float
        The reference value.
    """
    assert kurtosis(LIST_SAMPLE, bool_fisher=bool_fisher, bool_bias=bool_bias) == pytest.approx(
        float_expected, rel=1e-12
    )


def test_skewness_of_symmetric_sample_is_zero() -> None:
    """A symmetric sample has no skew."""
    assert skewness([1, 2, 3, 4, 5]) == 0.0


@pytest.mark.parametrize("fn_moment", [skewness, kurtosis], ids=["skewness", "kurtosis"])
def test_moment_rejects_constant_sample(*, fn_moment: Callable[..., float]) -> None:
    """A constant sample has no defined shape.

    Parameters
    ----------
    fn_moment : Callable
        The statistic under test.
    """
    with pytest.raises(ValueError, match="not all equal"):
        fn_moment([2.0, 2.0, 2.0])


@pytest.mark.parametrize(
    ("fn_moment", "list_sample"),
    [(skewness, [1.0, 2.0]), (kurtosis, [1.0, 2.0, 4.0])],
    ids=["skewness", "kurtosis"],
)
def test_unbiased_moment_rejects_too_small_sample(
    *, fn_moment: Callable[..., float], list_sample: list[float]
) -> None:
    """The unbiased forms need three and four observations.

    Parameters
    ----------
    fn_moment : Callable
        The statistic under test.
    list_sample : list
        A sample that is too short.
    """
    with pytest.raises(ValueError, match="at least"):
        fn_moment(list_sample, bool_bias=False)
