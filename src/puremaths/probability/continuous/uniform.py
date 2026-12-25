"""The continuous uniform law on ``[low, high]``."""

import math

from puremaths._internal.utils.probability_checks import check_probability
from puremaths.probability.continuous._common import _check_point
from puremaths.probability.interface import ContinuousDistribution


__all__ = ["Uniform"]

_MEDIAN = 0.5


class Uniform(ContinuousDistribution):
    r"""The uniform law :math:`U(a, b)` [1]_.

    ``float_low`` is the book's ``a`` and ``float_high`` its ``b``. SciPy takes a width:
    ``scipy.stats.uniform(loc=a, scale=b - a)``.

    Parameters
    ----------
    float_low : float
        Lower end, finite.
    float_high : float
        Upper end, finite and above ``float_low``, with a finite width.

    Raises
    ------
    ValueError
        If the ends or the width are not finite, or ``float_low >= float_high``. Every
        method also raises it for a NaN point or a ``q`` outside ``[0, 1]``.

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4.
       Chap. 5, Sec. 1, p. 115, eqs. (5.1) and (5.2).
    """

    def __init__(self, *, float_low: float, float_high: float) -> None:
        float_width = float(float_high) - float(float_low)
        if not (float_width > 0.0 and math.isfinite(float_width)):
            raise ValueError(
                f"need finite float_low < float_high with a finite width, "
                f"got {float_low} and {float_high}"
            )
        self._float_low = float(float_low)
        self._float_high = float(float_high)
        self._float_width = float_width

    def pdf(self, x: float) -> float:
        """Return ``1 / (b - a)`` on ``[a, b]``, 0 outside.

        Raises
        ------
        OverflowError
            If ``1 / (b - a)`` exceeds the ``float64`` range; ``logpdf`` still holds it.
        """
        _check_point(x)
        float_density = (
            1.0 / self._float_width if self._float_low <= x <= self._float_high else 0.0
        )
        if math.isinf(float_density):
            raise OverflowError("the density overflows float64")
        return float_density

    def logpdf(self, x: float) -> float:
        """Return ``-log(b - a)`` on ``[a, b]``, ``-inf`` outside."""
        _check_point(x)
        bool_inside = self._float_low <= x <= self._float_high
        return -math.log(self._float_width) if bool_inside else -math.inf

    def cdf(self, x: float) -> float:
        """Return ``(x - a) / (b - a)``, clipped to ``[0, 1]``."""
        _check_point(x)
        return min(max((x - self._float_low) / self._float_width, 0.0), 1.0)

    def sf(self, x: float) -> float:
        """Return ``(b - x) / (b - a)``, clipped to ``[0, 1]``."""
        _check_point(x)
        return min(max((self._float_high - x) / self._float_width, 0.0), 1.0)

    def isf(self, q: float) -> float:
        """Return ``b - q (b - a)``, measured from the nearer end."""
        check_probability(q, str_name="q")
        if q <= _MEDIAN:
            return self._float_high - q * self._float_width
        return self._float_low + (1.0 - q) * self._float_width

    def _ppf(self, q: float) -> float:
        """Return ``a + q (b - a)``, measured from the nearer end."""
        if q <= _MEDIAN:
            return self._float_low + q * self._float_width
        return self._float_high - (1.0 - q) * self._float_width

    def mean(self) -> float:
        """Return ``(a + b) / 2``."""
        return self._float_low / 2.0 + self._float_high / 2.0

    def var(self) -> float:
        """Return ``(b - a)^2 / 12``; it rounds to 0 for a width below about 5.4e-162.

        Raises
        ------
        OverflowError
            If it exceeds the ``float64`` range.
        """
        float_var = self._float_width / 12.0 * self._float_width
        if math.isinf(float_var):
            raise OverflowError("the variance overflows float64")
        return float_var

    def support(self) -> tuple[float, float]:
        """Return ``(a, b)``."""
        return (self._float_low, self._float_high)
