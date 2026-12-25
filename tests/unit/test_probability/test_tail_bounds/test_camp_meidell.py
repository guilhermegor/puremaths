"""The Camp-Meidell bound against exact SciPy tails of unimodal symmetric laws."""

# ruff: noqa: PLR6301

from collections.abc import Callable
import math

import pytest

from puremaths.probability.interface import ContinuousDistribution, FiniteDiscreteDistribution
from puremaths.probability.tail_bounds import camp_meidell_bound, chebyshev_bound


_LIST_K = [0.1, 0.9, 1.0, 2.0 / math.sqrt(3.0), 1.7, 2.0, 3.0, 8.0]


class ThreePoints(FiniteDiscreteDistribution):
    """The uniform law on -1, 0 and 1: symmetric, but not unimodal as the bound requires."""

    def points(self) -> tuple[float, ...]:
        """Return the mass points."""
        return (-1.0, 0.0, 1.0)

    def pmf(self, k: float) -> float:
        """Return the mass at ``k``."""
        return 1.0 / 3.0 if k in self.points() else 0.0

    def support(self) -> tuple[float, float]:
        """Return the bounds."""
        return (-1.0, 1.0)


@pytest.mark.parametrize("str_law", ["normal", "uniform"])
@pytest.mark.parametrize("float_k", _LIST_K)
def test_bound_is_above_the_exact_tail(
    *,
    fn_law: Callable[[str], ContinuousDistribution],
    fn_tail: Callable[..., float],
    str_law: str,
    float_k: float,
) -> None:
    """The uniform attains the bound below ``2 / sqrt(3)``, hence the rounding allowance.

    The exponential is left out: it is not symmetric, so the theorem does not apply.
    """
    cls_law = fn_law(str_law)
    assert (
        camp_meidell_bound(cls_law, float_k=float_k) >= fn_tail(cls_law, float_k=float_k) - 1e-12
    )


@pytest.mark.parametrize("float_k", _LIST_K)
def test_bound_is_tighter_than_chebyshev(
    *, fn_law: Callable[[str], ContinuousDistribution], float_k: float
) -> None:
    """The extra assumptions buy a smaller bound for every ``k``."""
    cls_law = fn_law("normal")
    float_bound = camp_meidell_bound(cls_law, float_k=float_k)
    assert float_bound < chebyshev_bound(cls_law, float_k=float_k)


@pytest.mark.parametrize(
    ("float_k", "float_expected"),
    [
        (5e-324, 1.0),
        (math.sqrt(3.0) / 2.0, 0.5),
        (2.0 / math.sqrt(3.0), 1.0 / 3.0),
        (2.0, 1.0 / 9.0),
        (1e300, 0.0),
    ],
)
def test_bound_values(
    *, fn_law: Callable[[str], ContinuousDistribution], float_k: float, float_expected: float
) -> None:
    """The two branches, which meet at ``k = 2 / sqrt(3)``."""
    assert camp_meidell_bound(fn_law("normal"), float_k=float_k) == pytest.approx(float_expected)


def test_discrete_law_raises() -> None:
    """``P(|X| >= 1) = 2/3`` there, far above ``4 / (9 k^2) = 0.3``."""
    with pytest.raises(ValueError, match="discrete"):
        camp_meidell_bound(ThreePoints(), float_k=math.sqrt(1.5))


@pytest.mark.parametrize("float_k", [0.0, -1.0, math.inf, math.nan])
def test_invalid_k_raises(
    *, fn_law: Callable[[str], ContinuousDistribution], float_k: float
) -> None:
    """``k`` must be positive and finite."""
    with pytest.raises(ValueError, match="float_k"):
        camp_meidell_bound(fn_law("normal"), float_k=float_k)


def test_complex_k_raises(fn_law: Callable[[str], ContinuousDistribution]) -> None:
    """A complex ``k`` is a wrong type."""
    with pytest.raises(TypeError, match="float_k"):
        camp_meidell_bound(fn_law("normal"), float_k=2 + 1j)


def test_law_without_a_finite_variance_raises(
    fn_law: Callable[[str], ContinuousDistribution],
) -> None:
    """A Cauchy law is unimodal and symmetric but has no variance."""
    with pytest.raises(ValueError, match="variance"):
        camp_meidell_bound(fn_law("cauchy"), float_k=2.0)


def test_zero_variance_raises(
    *, fn_law: Callable[[str], ContinuousDistribution], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no spread ``P(|X - mean| >= 0)`` is 1, above the bound."""
    cls_law = fn_law("normal")
    monkeypatch.setattr(cls_law, "var", lambda: 0.0)
    with pytest.raises(ValueError, match="variance"):
        camp_meidell_bound(cls_law, float_k=2.0)
