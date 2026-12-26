"""The F (Fisher-Snedecor) law."""

import math

from puremaths._internal.utils.probability_checks import check_probability, log_or_neg_inf
from puremaths.probability.continuous._common import (
    _beta_pair,
    _check_degrees,
    _check_point,
    _log_beta_tail,
    _log_one_plus_exp,
)
from puremaths.probability.continuous._quantile import _positive_quantile
from puremaths.probability.interface import ContinuousDistribution


__all__ = ["FDistribution"]

_NEAR_MODE = 0.5
_FINITE_AT_ZERO = 2.0
_MEAN_LIMIT = 2.0
_VARIANCE_LIMIT = 4.0


class FDistribution(ContinuousDistribution):
    r"""The F law with :math:`\nu_1` and :math:`\nu_2` degrees of freedom.

    ``float_degrees_of_freedom_numerator`` is :math:`\nu_1`, SciPy's ``dfn``, and
    ``float_degrees_of_freedom_denominator`` is :math:`\nu_2`, SciPy's ``dfd``, in
    ``scipy.stats.f``.

    Parameters
    ----------
    float_degrees_of_freedom_numerator : float
        In ``[1e-3, 1e8]``.
    float_degrees_of_freedom_denominator : float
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
    about ten seconds with both degrees near 1e8.

    The density and the incomplete beta form of the distribution function are those of [1]_. Their
    rearrangement here, to avoid cancellation and overflow, follows no particular source.

    References
    ----------
    .. [1] WIKIPEDIA. *F-distribution*.
       https://en.wikipedia.org/wiki/F-distribution
    """

    _TUPLE_SUPPORT = (0.0, math.inf)

    def __init__(
        self,
        *,
        float_degrees_of_freedom_numerator: float,
        float_degrees_of_freedom_denominator: float,
    ) -> None:
        self._float_numerator = _check_degrees(
            float_degrees_of_freedom_numerator, str_name="float_degrees_of_freedom_numerator"
        )
        self._float_denominator = _check_degrees(
            float_degrees_of_freedom_denominator, str_name="float_degrees_of_freedom_denominator"
        )

    def _odds(self, float_x: float) -> tuple[float, float]:
        """Return ``v1 x / v2`` and its logarithm, for a finite ``x > 0``."""
        float_log = (
            math.log(self._float_numerator) + math.log(float_x) - math.log(self._float_denominator)
        )
        return float_x * (self._float_numerator / self._float_denominator), float_log

    def _log_power(self, float_x: float) -> float:
        """Return ``a ln(y/p) + b ln((1-y)/(1-p))`` with ``p = a / (a + b)``.

        Near ``y = p`` the linear terms of the two logarithms cancel exactly, so they are
        left out.
        """
        float_a, float_b = self._float_numerator / 2.0, self._float_denominator / 2.0
        float_odds, float_log_odds = self._odds(float_x)
        float_excess = (float_x - 1.0) / (1.0 + float_odds)
        float_rest_excess = -float_excess * (float_a / float_b)
        if math.isfinite(float_odds) and max(abs(float_excess), abs(float_rest_excess)) < (
            _NEAR_MODE
        ):
            return float_a * (math.log1p(float_excess) - float_excess) + float_b * (
                math.log1p(float_rest_excess) - float_rest_excess
            )
        float_log_y = -_log_one_plus_exp(-float_log_odds)
        float_log_rest = -_log_one_plus_exp(float_log_odds)
        return float_a * (float_log_y + math.log1p(float_b / float_a)) + float_b * (
            float_log_rest + math.log1p(float_a / float_b)
        )

    def logpdf(self, x: float) -> float:
        """Return the log density, stable for large degrees of freedom."""
        _check_point(x)
        if x <= 0.0 or x == math.inf:
            return log_or_neg_inf(self.pdf(x))
        float_log_beta = _log_beta_tail(
            self._float_numerator / 2.0, float_b=self._float_denominator / 2.0
        )
        return self._log_power(x) - float_log_beta - math.log(x)

    def pdf(self, x: float) -> float:
        """Return the density; at 0 it is ``inf``, 1 or 0 as ``v1`` is below, at or above 2.

        Raises
        ------
        OverflowError
            If the density exceeds the ``float64`` range, next to 0 with ``v1`` below 2.
        """
        _check_point(x)
        if x <= 0.0 or x == math.inf:
            int_side = (self._float_numerator >= _FINITE_AT_ZERO) + (
                self._float_numerator > _FINITE_AT_ZERO
            )
            return (math.inf, 1.0, 0.0)[int_side] if x == 0.0 else 0.0
        return math.exp(self.logpdf(x))

    def _masses(self, float_x: float) -> tuple[float, float]:
        """Return ``(cdf, sf)`` for a finite ``x > 0``."""
        float_odds, float_log_odds = self._odds(float_x)
        return _beta_pair(
            self._float_numerator / 2.0,
            float_b=self._float_denominator / 2.0,
            float_odds=float_odds,
            float_log_odds=float_log_odds,
        )

    def cdf(self, x: float) -> float:
        """Return ``I_y(v1/2, v2/2)`` with ``y = v1 x / (v1 x + v2)``."""
        _check_point(x)
        if x <= 0.0 or x == math.inf:
            return float(x > 0.0)
        return self._masses(x)[0]

    def sf(self, x: float) -> float:
        """Return ``I_(1-y)(v2/2, v1/2)``.

        A small upper tail is computed directly; near the centre of the law the value can be
        the complement of the lower side.
        """
        _check_point(x)
        if x <= 0.0 or x == math.inf:
            return float(x <= 0.0)
        return self._masses(x)[1]

    def isf(self, q: float) -> float:
        """Return the point with probability ``q`` above it, solved on ``sf`` for a small ``q``.

        Slow: each call bisects, taking about ten seconds with both degrees near 1e8.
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
        """Return ``v2 / (v2 - 2)``, ``inf`` for ``v2`` of at most 2."""
        if self._float_denominator <= _MEAN_LIMIT:
            return math.inf
        return self._float_denominator / (self._float_denominator - 2.0)

    def var(self) -> float:
        """Return the variance, ``inf`` for ``v2`` in ``(2, 4]``.

        Raises
        ------
        ValueError
            If ``v2`` is at most 2: with an infinite mean the variance is undefined.
        """
        float_numerator, float_denominator = self._float_numerator, self._float_denominator
        if float_denominator <= _MEAN_LIMIT:
            raise ValueError("the variance is undefined for a denominator of at most 2")
        float_mean = self.mean()
        return (
            math.inf
            if float_denominator <= _VARIANCE_LIMIT
            else 2.0
            * float_mean**2
            * (float_numerator + float_denominator - 2.0)
            / (float_numerator * (float_denominator - 4.0))
        )

    def support(self) -> tuple[float, float]:
        """Return ``(0, inf)``."""
        return self._TUPLE_SUPPORT
