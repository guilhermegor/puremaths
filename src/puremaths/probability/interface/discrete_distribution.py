"""The abstract discrete distribution: a mass function on a finite support."""

from abc import abstractmethod
import math

from puremaths._internal.utils.probability_checks import check_probability, log_or_neg_inf
from puremaths.probability.interface.distribution import Distribution


__all__ = ["DiscreteDistribution"]


class DiscreteDistribution(Distribution):
    """A distribution defined by a probability mass function.

    A subclass implements ``pmf`` and ``support``. Over a finite support every summary below
    is computed by summation, which is also the oracle a closed form is tested against. A law
    with infinite support (Poisson, geometric) overrides them with its closed form.
    """

    @abstractmethod
    def pmf(self, x: float) -> float:
        """Return the probability mass function ``P(X = x)``.

        Parameters
        ----------
        x : float
            The point at which to evaluate.
        """

    def logpmf(self, x: float) -> float:
        """Return ``log(pmf(x))``, ``-inf`` where the mass is zero."""
        return log_or_neg_inf(self.pmf(x))

    def moment(self, k: int) -> float:
        """Return the raw moment ``E[X**k] = sum(x**k * p(x))``.

        The book gives the mean (eq. 2.7) and ``E(X**2)`` (eq. 2.18), the cases
        ``k = 1, 2``, and does not treat higher moments [1]_.

        Parameters
        ----------
        k : int
            The order of the moment.

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. lang:pt-ok
           Chap. 2, Sec. 2.1.5, p. 43, and Sec. 2.1.6, p. 45.
        """
        return sum(x**k * self.pmf(x) for x in self.support())

    def mean(self) -> float:
        """Return ``sum(x * p(x))``."""
        return self.moment(1)

    def var(self) -> float:
        """Return ``sum(x**2 * p(x)) - mean**2``."""
        return self.moment(2) - self.mean() ** 2

    def skewness(self) -> float:
        """Return the standardised third central moment ``E[(X - mu)**3] / sigma**3``."""
        return self._central_moment(3) / self.std() ** 3

    def kurtosis(self) -> float:
        """Return the excess kurtosis ``E[(X - mu)**4] / sigma**4 - 3`` (zero for a normal)."""
        return self._central_moment(4) / self.var() ** 2 - 3.0

    def entropy(self) -> float:
        """Return the Shannon entropy ``-sum(p * log(p))`` in nats.

        References
        ----------
        .. [1] SHANNON, C. E. A mathematical theory of communication. *The Bell
           System Technical Journal*, v. 27, n. 3, p. 379-423, 1948.
        """
        return -sum(p * math.log(p) for p in map(self.pmf, self.support()) if p > 0.0)

    def cdf(self, x: float) -> float:
        """Return the cumulative sum of the mass at every support point ``<= x``.

        ``F(a) = sum(P(x_i) for x_i <= a)``, eq. 2.5 of [1]_.

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. lang:pt-ok
           Chap. 2, Sec. 2.1.4, p. 41.
        """
        return sum(self.pmf(s) for s in self.support() if s <= x)

    def ppf(self, q: float) -> float:
        """Return the smallest support point whose ``cdf`` is at least ``q``.

        The running sum can end a hair under 1, so ``q = 1`` falls through to the last point.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``q`` is outside ``[0, 1]``.
        """
        check_probability(q, name="q")
        list_point = sorted(self.support())
        return next(
            (x for x, c in zip(list_point, self._cumulative(list_point), strict=True) if c >= q),
            list_point[-1],
        )

    def _central_moment(self, k: int) -> float:
        """Return ``E[(X - mean)**k]`` by summation."""
        float_mean = self.mean()
        return sum((x - float_mean) ** k * self.pmf(x) for x in self.support())

    def _cumulative(self, list_point: list[float]) -> list[float]:
        """Return the running sum of the mass over the sorted ``list_point``."""
        list_total: list[float] = []
        float_total = 0.0
        for x in list_point:
            float_total += self.pmf(x)
            list_total.append(float_total)
        return list_total
