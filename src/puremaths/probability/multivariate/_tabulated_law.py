"""A finite discrete law given by its points and their masses."""

import math

from puremaths.probability.interface import FiniteDiscreteDistribution


class _TabulatedLaw(FiniteDiscreteDistribution):
    """The law a marginal or a conditional of a joint table follows."""

    def __init__(self, list_point: list[float], *, list_mass: list[float]) -> None:
        """Store the mass of each point.

        Parameters
        ----------
        list_point : list[float]
            The points, each listed once.
        list_mass : list[float]
            The mass at each point, in the same order.
        """
        self._dict_mass = dict(zip(list_point, list_mass, strict=True))

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``: zero off the points, NaN for NaN.

        Parameters
        ----------
        x : float
            The point at which to evaluate.

        Returns
        -------
        float
            The mass at ``x``.
        """
        return math.nan if math.isnan(x) else self._dict_mass.get(x, 0.0)

    def points(self) -> tuple[float, ...]:
        """Return the points, in the order they were given."""
        return tuple(self._dict_mass)
