"""Seeded uniforms, and draws from any distribution through its quantile function."""

# ruff: noqa: PLR6301

from puremaths.probability.interface import FiniteDiscreteDistribution
from puremaths.probability.random_generation import Generator


class Die(FiniteDiscreteDistribution):
    """A fair six-sided die."""

    def pmf(self, x: float) -> float:
        """Return the mass at ``x``."""
        return 1 / 6 if x in {1, 2, 3, 4, 5, 6} else 0.0

    def points(self) -> tuple[float, ...]:
        """Return the faces."""
        return (1, 2, 3, 4, 5, 6)


arr_uniform = Generator(2026).uniform(5)
assert ((arr_uniform > 0.0) & (arr_uniform < 1.0)).all()
assert (arr_uniform == Generator(2026).uniform(5)).all()

arr_roll = Die().rvs(1000, cls_generator=Generator(7))
assert set(arr_roll.tolist()) == {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}
