"""The abstract distribution: the surface every concrete distribution implements."""

from abc import abstractmethod
from collections.abc import Callable
import functools
import math
import numbers

from puremaths._internal.utils.probability_checks import check_probability, log_or_neg_inf
from puremaths._internal.utils.typing import ABCTypeCheckerMeta, type_checker


__all__ = ["Distribution"]

_TUPLE_POINT_METHODS = (
    "pdf",
    "pmf",
    "cdf",
    "sf",
    "logpdf",
    "logpmf",
    "logcdf",
    "logsf",
    "hazard",
    "cumhazard",
)


@type_checker
def _require_point(obj_x: object) -> None:
    """Raise ``ValueError`` for a NaN; any other type is left to the method's own check."""
    if isinstance(obj_x, numbers.Real) and obj_x != obj_x:  # noqa: PLR0124 - NaN only
        raise ValueError("x must not be NaN")


@type_checker
def _refuse_nan(fn_method: Callable[[object, float], float]) -> Callable[[object, float], float]:
    """Wrap a method of one point so that a NaN point raises ``ValueError``."""

    @functools.wraps(fn_method)
    def checked(self: object, x: float) -> float:  # noqa: PLR0917 - (self, x) as wrapped
        """Refuse NaN, then evaluate."""
        _require_point(x)
        return fn_method(self, x)

    return checked


class Distribution(metaclass=ABCTypeCheckerMeta):
    """A univariate probability distribution, with SciPy-style method names.

    A subclass implements ``mean``, ``var``, ``cdf``, ``_ppf`` and ``support``. Every other
    method is a default written once here in terms of those, and a subclass overrides it
    whenever a closed form is cheaper or numerically more stable. Consumers (pricing,
    hypothesis tests, Monte Carlo) annotate against ``Distribution``, never a concrete class.

    A NaN point raises ``ValueError`` from every method that takes one, in every subclass, so
    no law checks it itself; the infinities are accepted.
    """

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Put the NaN check in front of each point method the subclass defines.

        Parameters
        ----------
        **kwargs : object
            Passed on to ``super``.
        """
        super().__init_subclass__(**kwargs)
        for str_name in vars(cls).keys() & set(_TUPLE_POINT_METHODS):
            setattr(cls, str_name, _refuse_nan(vars(cls)[str_name]))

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

        Template Method, as ``ppf``: this validates ``q`` once and calls ``_isf``.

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
        return self._isf(q)

    def _isf(self, q: float) -> float:
        """Return the inverse survival for a ``q`` the public ``isf`` already validated.

        ``1 - q`` rounds to 1 for ``q`` below about 1e-16, so a subclass that overrides
        ``sf`` to keep its tail exact overrides this with it.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``.
        """
        return self._ppf(1.0 - q)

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
