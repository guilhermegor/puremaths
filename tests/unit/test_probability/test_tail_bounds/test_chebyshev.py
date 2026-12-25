"""Chebyshev's bound against exact SciPy tails."""

from collections.abc import Callable
import math

import pytest

from puremaths.probability.interface import ContinuousDistribution
from puremaths.probability.tail_bounds import chebyshev_bound


@pytest.mark.parametrize("str_law", ["normal", "uniform", "exponential"])
@pytest.mark.parametrize("float_k", [0.1, 0.9, 1.0, 1.2, 1.7, 2.0, 3.0, 8.0])
def test_bound_is_above_the_exact_tail(
    *,
    fn_law: Callable[[str], ContinuousDistribution],
    fn_tail: Callable[..., float],
    str_law: str,
    float_k: float,
) -> None:
    """The bound holds for three unlike laws."""
    cls_law = fn_law(str_law)
    assert chebyshev_bound(cls_law, float_k=float_k) >= fn_tail(cls_law, float_k=float_k) - 1e-12


@pytest.mark.parametrize(
    ("float_k", "float_expected"),
    [(5e-324, 1.0), (0.5, 1.0), (1.0, 1.0), (2.0, 0.25), (10, 0.01), (1e300, 0.0)],
)
def test_bound_values(
    *, fn_law: Callable[[str], ContinuousDistribution], float_k: float, float_expected: float
) -> None:
    """``1 / k^2`` capped at 1, without overflow at the ends."""
    assert chebyshev_bound(fn_law("normal"), float_k=float_k) == pytest.approx(float_expected)


@pytest.mark.parametrize("float_k", [0.0, -1.0, math.inf, math.nan])
def test_invalid_k_raises(
    *, fn_law: Callable[[str], ContinuousDistribution], float_k: float
) -> None:
    """``k`` must be positive and finite."""
    with pytest.raises(ValueError, match="float_k"):
        chebyshev_bound(fn_law("normal"), float_k=float_k)


def test_complex_k_raises(fn_law: Callable[[str], ContinuousDistribution]) -> None:
    """A complex ``k`` is a wrong type."""
    with pytest.raises(TypeError, match="float_k"):
        chebyshev_bound(fn_law("normal"), float_k=2 + 1j)


@pytest.mark.parametrize("str_law", ["cauchy", "student_infinite_variance"])
def test_law_without_a_finite_variance_raises(
    *, fn_law: Callable[[str], ContinuousDistribution], str_law: str
) -> None:
    """Student's t with 1 or 1.5 degrees of freedom has no finite variance."""
    with pytest.raises(ValueError, match="variance"):
        chebyshev_bound(fn_law(str_law), float_k=2.0)


def test_zero_variance_raises(
    *, fn_law: Callable[[str], ContinuousDistribution], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no spread ``P(|X - mean| >= 0)`` is 1, which ``1 / k^2`` would understate."""
    cls_law = fn_law("normal")
    monkeypatch.setattr(cls_law, "var", lambda: 0.0)
    with pytest.raises(ValueError, match="variance"):
        chebyshev_bound(cls_law, float_k=2.0)
