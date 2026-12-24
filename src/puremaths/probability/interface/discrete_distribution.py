"""The abstract discrete distribution: a mass function on countably many points."""

from abc import abstractmethod

from puremaths._internal.utils.probability_checks import log_or_neg_inf
from puremaths.probability.interface.distribution import Distribution


__all__ = ["DiscreteDistribution"]


class DiscreteDistribution(Distribution):
    """A distribution defined by a probability mass function.

    A subclass implements ``pmf`` on top of the abstract surface of ``Distribution``. Nothing
    here sums over points, so a law with infinitely many (Poisson, geometric) writes its closed
    forms and a missing one fails at instantiation. A law with finitely many points subclasses
    ``FiniteDiscreteDistribution`` instead.
    """

    @abstractmethod
    def pmf(self, x: float) -> float:
        """Return the probability mass function ``P(X = x)``.

        Parameters
        ----------
        x : float
            The point at which to evaluate.
        """

    @abstractmethod
    def isf(self, q: float) -> float:
        """Return the smallest point whose ``sf`` is at most ``q``.

        Abstract because the inherited ``ppf(1 - q)`` skips a point of a step function when
        ``1 - q`` rounds up past a step. Write it against the same ``sf`` the law returns.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``q`` is outside ``[0, 1]``.
        """

    def logpmf(self, x: float) -> float:
        """Return ``log(pmf(x))``, ``-inf`` where the mass is zero."""
        return log_or_neg_inf(self.pmf(x))
