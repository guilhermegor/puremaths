"""The geometric law: trials up to the first success."""

import math

from puremaths.probability.discrete._quantile import _check_not_nan, _inverse_survival, _quantile
from puremaths.probability.interface import DiscreteDistribution


__all__ = ["Geometric"]


class Geometric(DiscreteDistribution):
    r"""The trial, counted from 1, of the first success [1]_; SciPy's ``geom(p)``.

    It counts **trials** (:math:`k \ge 1`), as SciPy does, not the failures before the
    success, which many texts count from 0.

    Notes
    -----
    .. math::

        P(X = k) = (1 - p)^{k - 1} p, \quad P(X > k) = (1 - p)^k, \quad E(X) = \frac{1}{p},
        \quad \sigma^2(X) = \frac{1 - p}{p^2}

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 4.
    """

    _TUPLE_SUPPORT = (1.0, math.inf)

    def __init__(self, float_p: float) -> None:
        """Store the success probability.

        Parameters
        ----------
        float_p : float
            Probability of success of one trial, the book's and SciPy's ``p``, in ``(0, 1]``.
            At 0 no trial ever succeeds, so there is no law.

        Raises
        ------
        ValueError
            If ``float_p`` is outside ``(0, 1]`` or NaN.
        """
        if not 0.0 < float_p <= 1.0:
            raise ValueError(f"float_p must be in (0, 1], got {float_p}")
        self._float_p = float(float_p)
        self._float_log_q = math.log1p(-self._float_p) if self._float_p < 1.0 else -math.inf

    def support(self) -> tuple[float, float]:
        """Return ``(1, inf)``."""
        return self._TUPLE_SUPPORT

    def mean(self) -> float:
        """Return ``1 / p``."""
        return 1.0 / self._float_p

    def var(self) -> float:
        """Return ``(1 - p) / p**2``."""
        return (1.0 - self._float_p) / self._float_p / self._float_p

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``, zero unless ``x`` is a positive integer.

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
        """Return ``log P(X = x)``, finite even where ``pmf`` underflows.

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
        if not (x >= 1.0 and float(x).is_integer()):
            return -math.inf
        float_failures = (x - 1.0) * self._float_log_q if x > 1.0 else 0.0
        return math.log(self._float_p) + float_failures

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``, with relative precision for a small ``p``.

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
        if not 1.0 <= x < math.inf:
            return float(x >= 1.0)
        return -math.expm1(math.floor(x) * self._float_log_q)

    def sf(self, x: float) -> float:
        """Return ``P(X > x)``, which ``1 - cdf`` would round to zero far out.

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
        if not 1.0 <= x < math.inf:
            return float(x < 1.0)
        return math.exp(math.floor(x) * self._float_log_q)

    def isf(self, q: float) -> float:
        """Return the smallest point whose ``sf`` is at most ``q``.

        ``isf(0)`` is ``inf``, or 1 when ``p = 1``.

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
            int_lower=1,
            float_upper=self._last_point(),
            float_guess=self.mean(),
        )

    def _ppf(self, q: float) -> float:
        """Return the smallest point whose ``cdf`` is at least ``q``; ``ppf(0)`` is 1."""
        return _quantile(
            self.cdf,
            float_q=q,
            int_lower=1,
            float_upper=self._last_point(),
            float_guess=self.mean(),
        )

    def _last_point(self) -> float:
        """Return the last point with mass: 1 when ``p = 1``, else there is none."""
        return 1.0 if self._float_p == 1.0 else math.inf
