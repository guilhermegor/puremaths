"""The Poisson law: events in an interval at a constant rate."""

import math
from typing import Self

from puremaths._internal.utils.probability_checks import check_non_negative
from puremaths._internal.utils.typing import type_checker
from puremaths.probability.discrete._quantile import _check_not_nan, _inverse_survival, _quantile
from puremaths.probability.discrete._saddle_point import _deviance, _stirling_error
from puremaths.probability.interface import DiscreteDistribution
from puremaths.special.gamma_beta import (
    regularized_lower_incomplete_gamma,
    regularized_upper_incomplete_gamma,
)


__all__ = ["Poisson"]


_MAX_MEAN = 9.9e7


@type_checker
def _log_mass(int_k: int, *, float_mean: float) -> float:
    """Return ``log P(X = k)`` for ``k >= 0``."""
    if int_k and float_mean:
        float_log_ratio = -_stirling_error(int_k) - _deviance(float(int_k), float_mean=float_mean)
        return float_log_ratio - 0.5 * math.log(2.0 * math.pi * int_k)
    return -math.inf if int_k else -float_mean


class Poisson(DiscreteDistribution):
    r"""The number of events in an interval, as in [1]_; SciPy's ``poisson(mu)``.

    The one parameter is the mean :math:`\mu = \lambda t`, the rate times the interval.
    ``pmf`` uses Loader's saddle-point expansion [2]_, and ``cdf`` and ``sf`` are the
    regularised incomplete gamma functions [3]_.

    Notes
    -----
    .. math::

        P(X = k) = \frac{e^{-\mu} \mu^k}{k!}, \quad E(X) = \sigma^2(X) = \mu

    .. math::

        P(X \le k) = Q(k + 1, \mu), \qquad P(X > k) = P(k + 1, \mu)

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 4.
    .. [2] LOADER, C. Fast and accurate computation of binomial probabilities. 2002.
       Sec. 2, eq. (7). https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf
    .. [3] NIST. *Digital Library of Mathematical Functions*. Sec. 8.4, eq. 8.4.10.
       https://dlmf.nist.gov/8.4
    """

    _TUPLE_SUPPORT = (0.0, math.inf)

    def __init__(self, float_mean: float) -> None:
        """Store the mean.

        Parameters
        ----------
        float_mean : float
            The mean number of events, the book's ``lambda t`` and SciPy's ``mu``, from 0 to
            ``9.9e7``. Zero puts all the mass on 0.

        Raises
        ------
        ValueError
            If ``float_mean`` is outside ``[0, 9.9e7]`` or NaN.
        """
        if not 0.0 <= float_mean <= _MAX_MEAN:
            raise ValueError(f"float_mean must be in [0, {_MAX_MEAN:g}], got {float_mean}")
        self._float_mean = float(float_mean)

    @classmethod
    def from_rate(cls, float_rate: float, *, float_interval: float) -> Self:
        """Return the law of the events in an interval, from their rate per unit [1]_.

        Parameters
        ----------
        float_rate : float
            Events per unit of length or time, the book's ``lambda``, non-negative.
        float_interval : float
            The length or time observed, the book's ``t``, non-negative and in the same unit.

        Returns
        -------
        Self
            The law with mean ``float_rate * float_interval``.

        Raises
        ------
        ValueError
            If an argument is negative or NaN, or their product is outside ``[0, 9.9e7]``.

        References
        ----------
        .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
           teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
           São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 4.
        """
        check_non_negative(float_rate, str_name="float_rate")
        check_non_negative(float_interval, str_name="float_interval")
        return cls(float_rate * float_interval)

    def support(self) -> tuple[float, float]:
        """Return ``(0, inf)``."""
        return self._TUPLE_SUPPORT

    def mean(self) -> float:
        """Return the mean."""
        return self._float_mean

    def var(self) -> float:
        """Return the variance, equal to the mean."""
        return self._float_mean

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``, zero unless ``x`` is a non-negative integer.

        Parameters
        ----------
        x : float
            The point at which to evaluate.

        Raises
        ------
        ValueError
            If ``x`` is NaN.
        """
        return math.exp(self.logpmf(x))

    def logpmf(self, x: float) -> float:
        """Return ``log P(X = x)``, finite where ``pmf`` underflows.

        Parameters
        ----------
        x : float
            The point at which to evaluate.

        Raises
        ------
        ValueError
            If ``x`` is NaN.
        """
        _check_not_nan(x)
        if not (x >= 0.0 and float(x).is_integer()):
            return -math.inf
        return _log_mass(int(x), float_mean=self._float_mean)

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``.

        Parameters
        ----------
        x : float
            The point at which to evaluate.

        Raises
        ------
        ValueError
            If ``x`` is NaN.
        """
        _check_not_nan(x)
        if not 0.0 <= x < math.inf:
            return float(x >= 0.0)
        int_k = math.floor(x)
        return (
            1.0
            if self._is_beyond_mass(int_k)
            else regularized_upper_incomplete_gamma(int_k + 1.0, float_x=self._float_mean)
        )

    def sf(self, x: float) -> float:
        """Return ``P(X > x)``, with relative precision in the upper tail.

        Parameters
        ----------
        x : float
            The point at which to evaluate.

        Raises
        ------
        ValueError
            If ``x`` is NaN.
        """
        _check_not_nan(x)
        if not 0.0 <= x < math.inf:
            return float(x < 0.0)
        int_k = math.floor(x)
        return (
            0.0
            if self._is_beyond_mass(int_k)
            else regularized_lower_incomplete_gamma(int_k + 1.0, float_x=self._float_mean)
        )

    def isf(self, q: float) -> float:
        """Return the smallest point whose ``sf`` is at most ``q``.

        ``isf(0)`` is ``inf``, or 0 when the mean is 0.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``q`` is outside ``[0, 1]``.
        """
        return _inverse_survival(
            self.sf,
            float_q=q,
            int_lower=0,
            float_upper=self._last_point(),
            float_guess=self._float_mean,
        )

    def _ppf(self, q: float) -> float:
        """Return the smallest point whose ``cdf`` is at least ``q``."""
        return _quantile(
            self.cdf,
            float_q=q,
            int_lower=0,
            float_upper=self._last_point(),
            float_guess=self._float_mean,
        )

    def _is_beyond_mass(self, int_k: int) -> bool:
        """Return whether the tail above ``int_k`` underflowed, whatever its incomplete gamma."""
        return int_k > self._float_mean and self.pmf(int_k + 1.0) == 0.0

    def _last_point(self) -> float:
        """Return the last point with mass: 0 for a zero mean, else there is none."""
        return math.inf if self._float_mean > 0.0 else 0.0
