"""The chi-squared law."""

import math

from puremaths._internal.utils.probability_checks import check_probability, log_or_neg_inf
from puremaths.probability.continuous._common import _check_degrees, _check_point
from puremaths.probability.continuous._quantile import _positive_quantile
from puremaths.probability.interface import ContinuousDistribution
from puremaths.special.gamma_beta import (
    _stirling_tail,
    regularized_lower_incomplete_gamma,
    regularized_upper_incomplete_gamma,
)


__all__ = ["ChiSquared"]

_NEAR_MODE = 0.5
_FINITE_AT_ZERO = 2.0


class ChiSquared(ContinuousDistribution):
    r"""The chi-squared law with :math:`\nu` degrees of freedom.

    ``float_degrees_of_freedom`` is :math:`\nu`, SciPy's ``df`` in ``scipy.stats.chi2``.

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
    ``ppf`` and ``isf`` are slow for large degrees of freedom: each call bisects, taking
    about a second with ``v`` near 1e8.

    The density and the incomplete gamma form of the distribution function are those of [1]_. Their
    rearrangement here, to avoid cancellation and overflow, follows no particular source.

    References
    ----------
    .. [1] WIKIPEDIA. *Chi-squared distribution*.
       https://en.wikipedia.org/wiki/Chi-squared_distribution
    """

    _TUPLE_SUPPORT = (0.0, math.inf)

    def __init__(self, *, float_degrees_of_freedom: float) -> None:
        self._float_degrees = _check_degrees(
            float_degrees_of_freedom, str_name="float_degrees_of_freedom"
        )

    def logpdf(self, x: float) -> float:
        """Return the log density, stable for large degrees of freedom."""
        _check_point(x)
        if x <= 0.0 or x == math.inf:
            return log_or_neg_inf(self.pdf(x))
        float_shape = self._float_degrees / 2.0
        float_excess = (x - self._float_degrees) / self._float_degrees
        float_power = (
            float_shape * (math.log1p(float_excess) - float_excess)
            if abs(float_excess) < _NEAR_MODE
            else float_shape * (math.log(x) - math.log(self._float_degrees))
            - (x / 2.0 - float_shape)
        )
        return (
            float_power
            + 0.5 * math.log(float_shape / (2.0 * math.pi))
            - _stirling_tail(float_shape)
            - math.log(x)
        )

    def pdf(self, x: float) -> float:
        """Return the density; at 0 it is ``inf``, 0.5 or 0 as ``v`` is below, at or above 2.

        Raises
        ------
        OverflowError
            If the density exceeds the ``float64`` range, next to 0 with ``v`` below 2.
        """
        _check_point(x)
        if x <= 0.0 or x == math.inf:
            int_side = (self._float_degrees >= _FINITE_AT_ZERO) + (
                self._float_degrees > _FINITE_AT_ZERO
            )
            return (math.inf, 0.5, 0.0)[int_side] if x == 0.0 else 0.0
        return math.exp(self.logpdf(x))

    def cdf(self, x: float) -> float:
        """Return ``P(v/2, x/2)``."""
        _check_point(x)
        if x <= 0.0 or x == math.inf:
            return float(x > 0.0)
        return regularized_lower_incomplete_gamma(self._float_degrees / 2.0, float_x=x / 2.0)

    def sf(self, x: float) -> float:
        """Return ``Q(v/2, x/2)``, computed directly in the upper tail."""
        _check_point(x)
        if x <= 0.0 or x == math.inf:
            return float(x <= 0.0)
        return regularized_upper_incomplete_gamma(self._float_degrees / 2.0, float_x=x / 2.0)

    def isf(self, q: float) -> float:
        """Return the point with probability ``q`` above it, solved on ``sf`` for a small ``q``.

        Slow: each call bisects, taking about a second with ``v`` near 1e8.
        """
        check_probability(q, str_name="q")
        return _positive_quantile(
            self.cdf, fn_sf=self.sf, float_mass_below=1.0 - q, float_mass_above=q
        )

    def _ppf(self, q: float) -> float:
        """Return the quantile by bisection."""
        return _positive_quantile(
            self.cdf, fn_sf=self.sf, float_mass_below=q, float_mass_above=1.0 - q
        )

    def mean(self) -> float:
        """Return ``v``."""
        return self._float_degrees

    def var(self) -> float:
        """Return ``2 v``."""
        return 2.0 * self._float_degrees

    def support(self) -> tuple[float, float]:
        """Return ``(0, inf)``."""
        return self._TUPLE_SUPPORT
