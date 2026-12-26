"""``erf`` and ``erfc`` against the standard library, and why the Maclaurin series is not used."""

from functools import reduce
from itertools import accumulate
import math
import operator

import pytest

from puremaths.special.erf import erf, erfc


LIST_POINTS = [int_k / 100 for int_k in range(-600, 601)]


def _maclaurin_erf(float_x: float, *, int_terms: int) -> float:
    """Sum the alternating series of ``erf`` with the recurrence ``t *= -x*x/n``.

    Parameters
    ----------
    float_x : float
        The point.
    int_terms : int
        How many terms to add.

    Returns
    -------
    float
        The partial sum, as naive code computes it.
    """
    iter_powers = accumulate(
        range(1, int_terms),
        lambda float_term, int_n: float_term * -float_x * float_x / int_n,
        initial=float_x,
    )
    iter_terms = (float_term / (2 * int_n + 1) for int_n, float_term in enumerate(iter_powers))
    return 2.0 / math.sqrt(math.pi) * reduce(operator.add, iter_terms)


def _relative_error(float_value: float, *, float_expected: float) -> float:
    """Return the error relative to the expected value, absolute where that is zero.

    Parameters
    ----------
    float_value : float
        The computed value.
    float_expected : float
        The oracle's value.

    Returns
    -------
    float
        The error.
    """
    return abs(float_value - float_expected) / (abs(float_expected) or 1.0)


def test_maclaurin_series_works_near_zero() -> None:
    """The control: at ``x = 1`` the alternating series meets 1e-9."""
    assert _maclaurin_erf(1.0, int_terms=200) == pytest.approx(math.erf(1.0), abs=1e-9)


def test_maclaurin_series_fails_at_five_by_cancellation() -> None:
    """At ``x = 5`` terms near 1e9 cancel and the sum misses even 1e-9."""
    assert abs(_maclaurin_erf(5.0, int_terms=200) - math.erf(5.0)) > 1e-9


def test_erf_matches_math_erf() -> None:
    """``erf`` is within 1e-12 relative of ``math.erf`` on [-6, 6]."""
    assert max(_relative_error(erf(x), float_expected=math.erf(x)) for x in LIST_POINTS) < 1e-12


def test_erfc_matches_math_erfc() -> None:
    """``erfc`` is within 1e-12 relative of ``math.erfc`` up to ``x = 26``, about 1e-295."""
    list_points = [int_k / 100 for int_k in range(-600, 2601)]
    assert max(_relative_error(erfc(x), float_expected=math.erfc(x)) for x in list_points) < 1e-12


def test_erf_is_odd() -> None:
    """``erf(-x) == -erf(x)`` exactly."""
    assert [erf(-x) for x in LIST_POINTS] == [-erf(x) for x in LIST_POINTS]


@pytest.mark.parametrize("float_x", [5e-324, 1e-300, 1e-12])
def test_erf_keeps_relative_precision_near_zero(float_x: float) -> None:
    """A tiny argument is not lost against 1.

    Parameters
    ----------
    float_x : float
        A point next to zero.
    """
    assert erf(float_x) == pytest.approx(math.erf(float_x), rel=1e-14, abs=0.0)


@pytest.mark.parametrize(
    ("float_x", "tuple_expected"),
    [(math.inf, (1.0, 0.0)), (-math.inf, (-1.0, 2.0)), (0.0, (0.0, 1.0))],
)
def test_erf_and_erfc_at_the_ends(float_x: float, *, tuple_expected: tuple[float, float]) -> None:
    """The infinities and zero give their limits.

    Parameters
    ----------
    float_x : float
        The point.
    tuple_expected : tuple[float, float]
        ``(erf, erfc)`` there.
    """
    assert (erf(float_x), erfc(float_x)) == tuple_expected


@pytest.mark.parametrize("fn_function", [erf, erfc])
def test_nan_raises(fn_function: object) -> None:
    """NaN is invalid input.

    Parameters
    ----------
    fn_function : object
        ``erf`` or ``erfc``.
    """
    with pytest.raises(ValueError, match="NaN"):
        fn_function(math.nan)
