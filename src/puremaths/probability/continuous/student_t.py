"""Student's t law."""

import math

from puremaths._internal.utils.probability_checks import check_probability
from puremaths.probability.continuous._common import (
    _beta_pair,
    _check_degrees,
    _check_point,
    _log_beta_stable,
)
from puremaths.probability.continuous._quantile import _smallest_positive
from puremaths.probability.interface import ContinuousDistribution


__all__ = ["StudentT"]

_MEDIAN = 0.5
_CENTRAL_TAIL = 0.25
_MEAN_LIMIT = 1.0
_VARIANCE_LIMIT = 2.0


class StudentT(ContinuousDistribution):
    r"""Student's t law with :math:`\nu` degrees of freedom.

    ``float_degrees_of_freedom`` is :math:`\nu`, SciPy's ``df`` in ``scipy.stats.t``.

    Parameters
    ----------
    float_degrees_of_freedom : float
        In ``[1e-3, 1e8]``.

    Raises
    ------
    ValueError
        If the degrees of freedom are outside the domain. Every method also raises it for a
        NaN point or a ``q`` outside ``[0, 1]``.
    ArithmeticError
        From the quantiles, when the result is outside the ``float64`` range.

    Notes
    -----
    The density and the incomplete beta form of the distribution function are those of [1]_. Their
    rearrangement here, to avoid cancellation and overflow, follows no particular source.

    References
    ----------
    .. [1] WIKIPEDIA. *Student's t-distribution*.
       https://en.wikipedia.org/wiki/Student%27s_t-distribution
    """

    _TUPLE_SUPPORT = (-math.inf, math.inf)

    def __init__(self, *, float_degrees_of_freedom: float) -> None:
        self._float_degrees = _check_degrees(
            float_degrees_of_freedom, str_name="float_degrees_of_freedom"
        )

    def logpdf(self, x: float) -> float:
        """Return the log density, stable for large degrees of freedom and far tails."""
        _check_point(x)
        float_scaled = abs(x) / math.sqrt(self._float_degrees)
        if float_scaled <= 1.0:
            float_log_base = math.log1p(float_scaled * float_scaled)
        else:
            float_log_base = 2.0 * (
                math.log(abs(x)) - 0.5 * math.log(self._float_degrees)
            ) + math.log1p(1.0 / float_scaled / float_scaled)
        return (
            -(self._float_degrees + 1.0) / 2.0 * float_log_base
            - 0.5 * math.log(self._float_degrees)
            - _log_beta_stable(self._float_degrees / 2.0, float_b=0.5)
        )

    def pdf(self, x: float) -> float:
        """Return the density."""
        return math.exp(self.logpdf(x))

    def _masses(self, float_distance: float) -> tuple[float, float]:
        """Return ``(P(|T| > d), P(|T| <= d))`` for a distance ``d > 0``."""
        float_scaled = math.sqrt(self._float_degrees) / float_distance
        return _beta_pair(
            self._float_degrees / 2.0,
            float_b=0.5,
            float_odds=float_scaled * float_scaled,
            float_log_odds=math.log(self._float_degrees) - 2.0 * math.log(float_distance),
        )

    def sf(self, x: float) -> float:
        """Return ``P(T > x)``, computed directly in the upper tail."""
        _check_point(x)
        if x == 0.0 or math.isinf(x):
            return 0.5 if x == 0.0 else float(x < 0.0)
        float_outside, float_inside = self._masses(abs(x))
        return 0.5 * float_outside if x > 0.0 else 0.5 + 0.5 * float_inside

    def cdf(self, x: float) -> float:
        """Return ``P(T <= x)``, by symmetry ``sf(-x)``."""
        return self.sf(-x)

    def isf(self, q: float) -> float:
        """Return the point with probability ``q`` above it, by symmetry ``-ppf(q)``."""
        check_probability(q, str_name="q")
        return 0.0 - self._ppf(q)

    def _distance(self, float_tail: float) -> float:
        """Return the distance from 0 that leaves ``float_tail`` beyond it on one side.

        Near the median it solves on the central mass, ``1 - 2p`` being exact there, and in
        the tails on the outer mass.
        """
        if float_tail == 0.0:
            return math.inf
        tuple_reached = (
            lambda float_d: self._masses(float_d)[0] <= 2.0 * float_tail,
            lambda float_d: self._masses(float_d)[1] >= 1.0 - 2.0 * float_tail,
        )
        return _smallest_positive(tuple_reached[float_tail > _CENTRAL_TAIL])

    def _ppf(self, q: float) -> float:
        """Return the quantile by bisection on the distance from 0."""
        float_tail = min(q, 1.0 - q)
        if float_tail == _MEDIAN:
            return 0.0
        float_distance = self._distance(float_tail)
        return float_distance if q > _MEDIAN else -float_distance

    def mean(self) -> float:
        """Return 0.

        Raises
        ------
        ValueError
            If the degrees of freedom are at most 1, where the mean is undefined.
        """
        if self._float_degrees <= _MEAN_LIMIT:
            raise ValueError("the mean is undefined for degrees of freedom of at most 1")
        return 0.0

    def var(self) -> float:
        """Return ``v / (v - 2)``, ``inf`` for degrees of freedom in ``(1, 2]``.

        Raises
        ------
        ValueError
            If the degrees of freedom are at most 1, where the variance is undefined.
        """
        if self._float_degrees <= _MEAN_LIMIT:
            raise ValueError("the variance is undefined for degrees of freedom of at most 1")
        return (
            math.inf
            if self._float_degrees <= _VARIANCE_LIMIT
            else self._float_degrees / (self._float_degrees - 2.0)
        )

    def support(self) -> tuple[float, float]:
        """Return the whole real line."""
        return self._TUPLE_SUPPORT
