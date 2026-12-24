"""The abstract discrete distribution: a mass function on a finite support."""

from abc import abstractmethod
from bisect import bisect_right
from fractions import Fraction
from itertools import accumulate
import math

from puremaths._internal.utils.probability_checks import (
    check_finite_support,
    check_nonempty_support,
    log_or_neg_inf,
)
from puremaths.probability.interface.distribution import Distribution


__all__ = ["DiscreteDistribution"]


class DiscreteDistribution(Distribution):
    """A distribution defined by a probability mass function.

    A subclass implements ``pmf`` and ``support``. Over a finite support every summary below
    is computed by summation, which is also the oracle a closed form is tested against. A law
    with infinite support (Poisson, geometric) overrides them with its closed form: a summation
    default refuses a support with a non-finite point, or an empty one, with a ``ValueError``
    naming the method to override.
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

        Raises
        ------
        ValueError
            If the support is empty or not finite.

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. lang:pt-ok
           Chap. 2, Sec. 2.1.5, p. 43, and Sec. 2.1.6, p. 45.
        """
        list_point = self._finite_points(str_method="moment")
        return math.fsum(x**k * p for x in list_point if (p := self.pmf(x)) != 0.0)

    def mean(self) -> float:
        """Return ``sum(x * p(x))``."""
        self._finite_points(str_method="mean")
        return self.moment(1)

    def var(self) -> float:
        """Return ``sum((x - mean)**2 * p(x))``, the central form, which is never negative.

        ``E[X**2] - mean**2`` can land a hair below zero for a near-degenerate law, which
        would make ``std`` raise.
        """
        self._finite_points(str_method="var")
        return self._central_moment(2)

    def skewness(self) -> float:
        """Return the standardised third central moment ``E[(X - mu)**3] / sigma**3``.

        Raises
        ------
        ValueError
            If the variance is zero, or the support is empty or not finite.
        """
        self._finite_points(str_method="skewness")
        return self._standardised_moment(3)

    def kurtosis(self) -> float:
        """Return the excess kurtosis ``E[(X - mu)**4] / sigma**4 - 3`` (zero for a normal).

        Raises
        ------
        ValueError
            If the variance is zero, or the support is empty or not finite.
        """
        self._finite_points(str_method="kurtosis")
        return self._standardised_moment(4) - 3.0

    def entropy(self) -> float:
        """Return the Shannon entropy ``-sum(p * log(p))`` in nats, as defined in [1]_.

        Points of zero mass add nothing (``0 * log(0)`` is taken as 0).

        Raises
        ------
        ValueError
            If the support is empty or not finite.

        References
        ----------
        .. [1] SHANNON, C. E. A mathematical theory of communication. *The Bell
           System Technical Journal*, v. 27, n. 3, p. 379-423, 1948.
        """
        list_point = self._finite_points(str_method="entropy")
        return -math.fsum(p * math.log(p) for p in map(self.pmf, list_point) if p != 0.0)

    def cdf(self, x: float) -> float:
        """Return the cumulative sum of the mass at every support point ``<= x``.

        ``F(a) = sum(P(x_i) for x_i <= a)``, eq. 2.5 of [1]_. It reads the same sorted
        running sum as ``ppf``, so ``ppf(cdf(x))`` returns ``x`` on the support.

        Raises
        ------
        ValueError
            If the support is empty or not finite.

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. lang:pt-ok
           Chap. 2, Sec. 2.1.4, p. 41.
        """
        list_point = self._finite_points(str_method="cdf")
        if math.isnan(x):
            return math.nan
        int_below = bisect_right(list_point, x)
        return 0.0 if int_below == 0 else self._cumulative(list_point)[int_below - 1]

    def _ppf(self, q: float) -> float:
        """Return the smallest support point whose ``cdf`` is at least ``q``.

        ``ppf(0)`` is the first support point. SciPy returns ``lower - 1`` for its integer
        laws, a sentinel with no meaning on a general support, so the two differ at ``q = 0``.
        The running sum can end a hair under 1, so ``q = 1`` falls through to the last point.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``, validated by the public ``ppf``.

        Raises
        ------
        ValueError
            If the support is empty or not finite.
        """
        list_point = self._finite_points(str_method="_ppf")
        return next(
            (x for x, c in zip(list_point, self._cumulative(list_point), strict=True) if c >= q),
            list_point[-1],
        )

    def _finite_points(self, *, str_method: str) -> list[float]:
        """Return the sorted support, refusing an empty or non-finite one.

        Parameters
        ----------
        str_method : str
            The summation default asking, named in the error message.
        """
        tuple_support = self.support()
        check_nonempty_support(tuple_support, str_method=str_method)
        check_finite_support(tuple_support, str_method=str_method)
        return sorted(tuple_support)

    def _central_moment(self, k: int) -> float:
        """Return ``E[(X - mean)**k]`` by summation."""
        float_mean = self.mean()
        return math.fsum(
            (x - float_mean) ** k * p for x in self.support() if (p := self.pmf(x)) != 0.0
        )

    def _standardised_moment(self, k: int) -> float:
        """Return ``E[(X - mean)**k] / sigma**k``, refusing a zero variance."""
        float_var = self.var()
        if float_var == 0.0:
            raise ValueError("the variance is zero, so the standardised moment is undefined")
        float_mean, float_std = self.mean(), math.sqrt(float_var)
        return math.fsum(
            (z := (x - float_mean) / float_std) ** (k - 2) * (z * z * p)
            for x in self.support()
            if (p := self.pmf(x)) != 0.0
        )

    def _cumulative(self, list_point: list[float]) -> list[float]:
        """Return the running sum of the mass over the sorted ``list_point``.

        ``cdf`` and ``ppf`` both read this list, so they can never disagree by an ulp. Each
        prefix is summed exactly and capped at 1, so ``sf`` is never negative.
        """
        iter_exact = accumulate(map(Fraction, map(self.pmf, list_point)))
        return [min(float(c), 1.0) for c in iter_exact]
