"""The abstract continuous distribution: a density on an interval."""

from abc import abstractmethod
import math

from puremaths._internal.utils.probability_checks import log_or_neg_inf
from puremaths.probability.interface.distribution import Distribution


__all__ = ["ContinuousDistribution"]


class ContinuousDistribution(Distribution):
    """A distribution defined by a probability density function.

    A subclass implements ``pdf`` on top of the abstract surface of ``Distribution``;
    ``support`` returns the ``(lower, upper)`` bounds, which a numerical ``ppf`` also needs
    to bracket its root.
    """

    @abstractmethod
    def pdf(self, x: float) -> float:
        """Return the probability density function at ``x``.

        Parameters
        ----------
        x : float
            The point at which to evaluate.
        """

    def logpdf(self, x: float) -> float:
        """Return ``log(pdf(x))``, ``-inf`` where the density is zero.

        A subclass overrides it whenever a numerically stable closed form exists.
        """
        return log_or_neg_inf(self.pdf(x))

    def hazard(self, x: float) -> float:
        """Return the hazard rate ``pdf(x) / sf(x)``, the failure rate of reliability.

        The book calls it the failure rate, :math:`Z(t_0) = f(t_0) / R(t_0)` [1]_. Where the
        survival function is zero (at and beyond the upper bound) the result is ``inf``
        instead of a ``ZeroDivisionError``. That is also what a tail too small to represent gives:
        overriding ``sf`` with its closed form only moves that point further out, so a subclass
        with a closed-form hazard rate overrides ``hazard`` itself.

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4.
           Appendix II (Confiabilidade), Sec. 2, p. 160.
        """
        float_sf = self.sf(x)
        return math.inf if float_sf == 0.0 else self.pdf(x) / float_sf
