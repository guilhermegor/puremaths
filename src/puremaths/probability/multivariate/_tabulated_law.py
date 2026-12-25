"""A finite discrete law given by its points and their masses."""

import math

from puremaths.probability.interface import FiniteDiscreteDistribution


class _TabulatedLaw(FiniteDiscreteDistribution):
    """The law a marginal or a conditional of a joint table follows.

    The masses come from a table the joint law already validated, so they are not validated
    again. They total 1 only within that table's tolerance and are kept as they are: ``pmf``,
    ``cdf`` and the quantiles read them, while the moments divide their sums by the total.
    """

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
        self._float_total = math.fsum(list_mass)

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

    def moment(self, k: int) -> float:
        """Return ``E[X**k]``, the sum of ``x**k * p(x)`` over the total mass.

        Parameters
        ----------
        k : int
            The order of the moment.

        Returns
        -------
        float
            The raw moment.
        """
        return super().moment(k) / self._float_total

    def mean(self) -> float:
        """Return the expected value, exact for a law on one point.

        The first moment is corrected by the sum of the deviations from it, halved so that no
        difference overflows.

        Returns
        -------
        float
            The mean.
        """
        float_first = self.moment(1)
        float_rest = math.fsum(
            (0.5 * x - 0.5 * float_first) * p for x, p in self._dict_mass.items()
        )
        return float_first + 2.0 * (float_rest / self._float_total)

    def _central_moment(self, k: int) -> float:
        """Return ``E[(X - mean)**k]`` over the total mass."""
        return super()._central_moment(k) / self._float_total

    def _standardised_moment(self, k: int) -> float:
        """Return the standardised moment over the total mass."""
        return super()._standardised_moment(k) / self._float_total

    def _sorted_points(self, *, str_method: str) -> list[float]:  # noqa: ARG002
        """Return the sorted points; the joint law validated them and their masses."""
        return sorted(self._dict_mass)
