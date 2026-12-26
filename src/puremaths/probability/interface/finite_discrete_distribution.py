"""The abstract finite discrete distribution: summaries by summation over its points."""

from abc import abstractmethod
from bisect import bisect_right
from fractions import Fraction
from itertools import accumulate
import math

from puremaths._internal.utils.probability_checks import (
    check_finite_support,
    check_masses,
    check_nonempty_support,
    check_total_mass,
    check_unique_points,
)
from puremaths.probability.interface.discrete_distribution import DiscreteDistribution


__all__ = ["FiniteDiscreteDistribution"]


class FiniteDiscreteDistribution(DiscreteDistribution):
    """A discrete distribution with finitely many points.

    A subclass implements ``pmf`` and ``points``. Every summary below is computed by summation
    over the points, which is also the oracle a closed form is tested against. Every summary
    refuses an invalid law with a ``ValueError``: no points, a point that is not finite or is
    listed twice, a mass that is negative or not finite, or masses totalling over ``1 + 1e-6``.
    """

    @abstractmethod
    def points(self) -> tuple[float, ...]:
        """Return the points that carry the mass, in any order, each listed once."""

    def support(self) -> tuple[float, float]:
        """Return the bounds ``(lower, upper)``, the smallest and largest point.

        Raises
        ------
        ValueError
            If the law is invalid (see the class docstring).
        """
        list_point = self._sorted_points(str_method="support")
        return list_point[0], list_point[-1]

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
            If ``k`` is negative, or the law is invalid (see the class docstring).

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4.
           Chap. 2, Sec. 2.1.5, p. 43, and Sec. 2.1.6, p. 45.
        """
        if k < 0:
            raise ValueError(f"the order of a moment must be non-negative, got {k}")
        list_point = self._sorted_points(str_method="moment")
        return math.fsum(x**k * p for x in list_point if (p := self.pmf(x)) != 0.0)

    def mean(self) -> float:
        """Return ``sum(x * p(x))``.

        Raises
        ------
        ValueError
            If the law is invalid (see the class docstring).
        """
        self._sorted_points(str_method="mean")
        return self.moment(1)

    def var(self) -> float:
        """Return ``sum((x - mean)**2 * p(x))``, the central form, which is never negative.

        ``E[X**2] - mean**2`` can land a hair below zero for a near-degenerate law, which
        would make ``std`` raise.

        Raises
        ------
        ValueError
            If the law is invalid (see the class docstring).
        """
        self._sorted_points(str_method="var")
        return self._central_moment(2)

    def skewness(self) -> float:
        """Return the standardised third central moment ``E[(X - mu)**3] / sigma**3``.

        Raises
        ------
        ValueError
            If the variance is zero, or the law is invalid (see the class docstring).
        """
        self._sorted_points(str_method="skewness")
        return self._standardised_moment(3)

    def kurtosis(self) -> float:
        """Return the excess kurtosis ``E[(X - mu)**4] / sigma**4 - 3`` (zero for a normal).

        Raises
        ------
        ValueError
            If the variance is zero, or the law is invalid (see the class docstring).
        """
        self._sorted_points(str_method="kurtosis")
        return self._standardised_moment(4) - 3.0

    def entropy(self) -> float:
        """Return the Shannon entropy ``-sum(p * log(p))`` in nats, as defined in [1]_.

        Points of zero mass add nothing (``0 * log(0)`` is taken as 0).

        Raises
        ------
        ValueError
            If the law is invalid (see the class docstring).

        References
        ----------
        .. [1] SHANNON, C. E. A mathematical theory of communication. *The Bell
           System Technical Journal*, v. 27, n. 3, p. 379-423, 1948.
        """
        list_point = self._sorted_points(str_method="entropy")
        return -math.fsum(p * math.log(p) for p in map(self.pmf, list_point) if p != 0.0)

    def cdf(self, x: float) -> float:
        """Return the cumulative sum of the mass at every point ``<= x``.

        ``F(a) = sum(P(x_i) for x_i <= a)``, eq. 2.5 of [1]_. It reads the same sorted
        running sum as ``ppf``, so ``ppf(cdf(x))`` returns ``x`` if its mass changes the cdf.

        Raises
        ------
        ValueError
            If the law is invalid (see the class docstring).

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4.
           Chap. 2, Sec. 2.1.4, p. 41.
        """
        list_point = self._sorted_points(str_method="cdf")
        int_below = bisect_right(list_point, x)
        return 0.0 if int_below == 0 else self._cumulative(list_point)[int_below - 1]

    def sf(self, x: float) -> float:
        """Return the sum of the mass at every point ``> x``.

        The upper masses are summed on their own, so a tail below ``1e-16`` survives, which
        ``1 - cdf(x)`` would lose. Below the first point it is 1.

        Raises
        ------
        ValueError
            If the law is invalid (see the class docstring).
        """
        list_point = self._sorted_points(str_method="sf")
        int_below = bisect_right(list_point, x)
        return 1.0 if int_below == 0 else self._survival(list_point)[int_below - 1]

    def _isf(self, q: float) -> float:
        """Return the smallest point whose ``sf`` is at most ``q``.

        ``ppf(1 - q)`` would skip a whole point when ``1 - q`` rounds up past a step, so this
        compares the values ``sf`` returns. A subclass that overrides ``sf`` overrides this
        with it.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``, validated by the public ``isf``.

        Raises
        ------
        ValueError
            If the law is invalid (see the class docstring).
        """
        list_point = self._sorted_points(str_method="isf")
        return next(
            (x for x, s in zip(list_point, self._survival(list_point), strict=True) if s <= q),
            list_point[-1],
        )

    def _ppf(self, q: float) -> float:
        """Return the smallest point whose ``cdf`` is at least ``q``.

        ``ppf(0)`` is the first point. SciPy returns ``lower - 1`` for its integer
        laws, a sentinel with no meaning on any set of points, so the two differ at ``q = 0``.
        Masses that do not reach 1 let ``q`` fall through to the last point.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``, validated by the public ``ppf``.

        Raises
        ------
        ValueError
            If the law is invalid (see the class docstring).
        """
        list_point = self._sorted_points(str_method="_ppf")
        return next(
            (x for x, c in zip(list_point, self._cumulative(list_point), strict=True) if c >= q),
            list_point[-1],
        )

    def _sorted_points(self, *, str_method: str) -> list[float]:
        """Return the sorted points, the one gate where the law is validated.

        Parameters
        ----------
        str_method : str
            The summation default asking, named in the error message.
        """
        tuple_point = self.points()
        check_nonempty_support(tuple_point, str_method=str_method)
        check_finite_support(tuple_point, str_method=str_method)
        list_point = sorted(tuple_point)
        check_unique_points(list_point, str_method=str_method)
        list_mass = list(map(self.pmf, list_point))
        check_masses(list_mass, str_method=str_method)
        check_total_mass(list_mass, str_method=str_method)
        return list_point

    def _central_moment(self, k: int) -> float:
        """Return ``E[(X - mean)**k]`` by summation."""
        float_mean = self.mean()
        return math.fsum(
            (x - float_mean) ** k * p for x in self.points() if (p := self.pmf(x)) != 0.0
        )

    def _standardised_moment(self, k: int) -> float:
        """Return ``E[(X - mean)**k] / sigma**k``, refusing a zero variance."""
        float_var = self.var()
        if float_var == 0.0:
            raise ValueError("the variance is zero, so the standardised moment is undefined")
        float_mean, float_std = self.mean(), math.sqrt(float_var)
        return math.fsum(
            (z := (x - float_mean) / float_std) ** (k - 2) * (z * z * p)
            for x in self.points()
            if (p := self.pmf(x)) != 0.0
        )

    def _survival(self, list_point: list[float]) -> list[float]:
        """Return, per sorted point, the mass strictly above it."""
        return [*self._cumulative(list_point[::-1])[::-1][1:], 0.0]

    def _cumulative(self, list_point: list[float]) -> list[float]:
        """Return the running sum of the mass over the sorted ``list_point``.

        ``cdf`` and ``ppf`` both read this list, so they can never disagree by an ulp. Each
        prefix is summed exactly and capped at 1, so ``sf`` is never negative. When the total
        is 1 up to rounding, every prefix that already holds all of it is exactly 1.
        """
        list_exact = list(accumulate(map(Fraction, map(self.pmf, list_point))))
        bool_unit = math.isclose(float(list_exact[-1]), 1.0, rel_tol=1e-12)
        return [
            1.0 if bool_unit and c == list_exact[-1] else min(float(c), 1.0) for c in list_exact
        ]
