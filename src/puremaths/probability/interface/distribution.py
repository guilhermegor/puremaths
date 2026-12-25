"""The abstract distribution: the surface every concrete distribution implements."""

from abc import abstractmethod
import math

import numpy as np
from numpy.typing import NDArray

from puremaths._internal.utils.probability_checks import check_probability, log_or_neg_inf
from puremaths._internal.utils.typing import ABCTypeCheckerMeta
from puremaths.probability.random_generation.generator import Generator


__all__ = ["Distribution"]


class Distribution(metaclass=ABCTypeCheckerMeta):
    """A univariate probability distribution, with SciPy-style method names.

    A subclass implements ``mean``, ``var``, ``cdf``, ``_ppf`` and ``support``. Every other
    method is a default written once here in terms of those, and a subclass overrides it
    whenever a closed form is cheaper or numerically more stable. Consumers (pricing,
    hypothesis tests, Monte Carlo) annotate against ``Distribution``, never a concrete class.
    """

    @abstractmethod
    def mean(self) -> float:
        """Return the expected value."""

    @abstractmethod
    def var(self) -> float:
        """Return the variance."""

    @abstractmethod
    def cdf(self, x: float) -> float:
        """Return the cumulative distribution function ``P(X <= x)``.

        Defined as ``F(a) = P(X <= a)`` in [1]_.

        Parameters
        ----------
        x : float
            The point at which to evaluate.

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4.
           Chap. 2, Sec. 2.1.4, p. 41 (eq. 2.4).
        """

    @abstractmethod
    def _ppf(self, q: float) -> float:
        """Return the quantile function for a ``q`` the public ``ppf`` already validated.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``.
        """

    @abstractmethod
    def support(self) -> tuple[float, float]:
        """Return the bounds ``(lower, upper)``, ``-inf`` or ``inf`` where unbounded."""

    def ppf(self, q: float) -> float:
        """Return the quantile function, the inverse of ``cdf``.

        Template Method: this validates ``q`` once for every distribution, then calls the
        subclass's ``_ppf``.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``q`` is outside ``[0, 1]``.
        """
        check_probability(q, str_name="q")
        return self._ppf(q)

    def rvs(self, int_size: int, *, cls_generator: Generator) -> NDArray[np.float64]:
        """Return ``int_size`` random draws by inverse transform, ``ppf(U)`` [1]_.

        ``U`` is uniform strictly inside ``(0, 1)``, so an unbounded law never returns an
        infinite draw from an endpoint. Every distribution gets this from its ``ppf``; one with
        a faster exact sampler overrides it.

        Parameters
        ----------
        int_size : int
            How many draws.
        cls_generator : Generator
            The source of uniforms; its state advances.

        Raises
        ------
        ValueError
            If ``int_size`` is negative.

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4.
           Chap. 5, Sec. 5.1, p. 116 (Fig. 5.2).
        """
        arr_q = cls_generator.uniform(int_size)
        return np.array([self.ppf(float_q) for float_q in arr_q.tolist()], dtype=np.float64)

    def std(self) -> float:
        """Return the standard deviation, ``sqrt(var)``."""
        return math.sqrt(self.var())

    def sf(self, x: float) -> float:
        """Return the survival function ``1 - cdf(x)``.

        This is the reliability function :math:`R(t_0) = P(T > t_0) = 1 - F(t_0)` of [1]_.

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4.
           Appendix II (Confiabilidade), Sec. 1, p. 160.
        """
        return 1.0 - self.cdf(x)

    def isf(self, q: float) -> float:
        """Return the inverse survival function ``ppf(1 - q)``.

        ``1 - q`` rounds to 1 for ``q`` below about 1e-16, so a subclass that overrides
        ``sf`` to keep its tail exact overrides ``isf`` with it.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``, validated as the caller gave it.

        Raises
        ------
        ValueError
            If ``q`` is outside ``[0, 1]``.
        """
        check_probability(q, str_name="q")
        return self.ppf(1.0 - q)

    def median(self) -> float:
        """Return the median ``ppf(0.5)``."""
        return self.ppf(0.5)

    def interval(self, confidence: float) -> tuple[float, float]:
        """Return the central interval holding probability ``confidence``.

        Parameters
        ----------
        confidence : float
            The probability mass of the interval, in ``(0, 1)``.

        Returns
        -------
        tuple[float, float]
            ``(ppf((1 - c) / 2), ppf((1 + c) / 2))``.

        Raises
        ------
        ValueError
            If ``confidence`` is not in ``(0, 1)``.
        """
        check_probability(confidence, str_name="confidence", bool_open_bounds=True)
        return self.ppf((1.0 - confidence) / 2.0), self.ppf((1.0 + confidence) / 2.0)

    def logcdf(self, x: float) -> float:
        """Return ``log(cdf(x))``, ``-inf`` where the cdf is zero."""
        return log_or_neg_inf(self.cdf(x))

    def logsf(self, x: float) -> float:
        """Return ``log(sf(x))``, ``-inf`` where the survival function is zero."""
        return log_or_neg_inf(self.sf(x))

    def cumhazard(self, x: float) -> float:
        """Return the cumulative hazard ``-log(sf(x))``."""
        return -self.logsf(x)
