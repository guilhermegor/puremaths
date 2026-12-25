"""The binomial law: successes in ``n`` independent trials."""

import math

from puremaths._internal.utils.probability_checks import check_probability
from puremaths._internal.utils.typing import type_checker
from puremaths.probability.discrete._quantile import _check_not_nan, _inverse_survival, _quantile
from puremaths.probability.discrete._saddle_point import _deviance, _stirling_error
from puremaths.probability.interface import FiniteDiscreteDistribution
from puremaths.special.gamma_beta import regularized_incomplete_beta


__all__ = ["Binomial"]


_MAX_TRIALS = 10**9
_MAX_SUMMED_TRIALS = 10**6
_SMALL_P = 1e-8


@type_checker
def _log_mass(int_k: int, *, int_trials: int, float_p: float) -> float:
    """Return ``log P(X = k)`` for ``0 <= k <= n``; the ends need no factorials."""
    int_failures = int_trials - int_k
    if 0 < int_k < int_trials and 0.0 < float_p < 1.0:
        float_log_ratio = (
            _stirling_error(int_trials)
            - _stirling_error(int_k)
            - _stirling_error(int_failures)
            - _deviance(float(int_k), float_mean=int_trials * float_p)
            - _deviance(float(int_failures), float_mean=int_trials * (1.0 - float_p))
        )
        float_spread = int_trials / (2.0 * math.pi * int_k * int_failures)
        return float_log_ratio + 0.5 * math.log(float_spread)
    float_log_p = math.log(float_p) if float_p > 0.0 else -math.inf
    float_log_q = math.log1p(-float_p) if float_p < 1.0 else -math.inf
    float_successes = int_k * float_log_p if int_k else 0.0
    return float_successes + (int_failures * float_log_q if int_failures else 0.0)


class Binomial(FiniteDiscreteDistribution):
    r"""The number of successes in ``n`` trials, as in [1]_; SciPy's ``binom(n, p)``.

    ``pmf`` uses Loader's saddle-point expansion [2]_, so it stays accurate for large ``n``.
    ``cdf`` and ``sf`` are regularised incomplete beta functions [3]_, each tail computed on
    its own side and never as ``1 -`` the other; only below ``p = 1e-8``, where ``1 - p``
    would drop digits of ``p``, is ``cdf`` taken as ``1 - sf``. ``mean``, ``var``, ``skewness`` and
    ``kurtosis`` are closed forms. ``moment`` and ``entropy`` sum over all ``n + 1`` points,
    so they and ``points`` are refused above ``n = 10**6``.

    Notes
    -----
    .. math::

        P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}, \quad E(X) = np,
        \quad \sigma^2(X) = np(1 - p)

    .. math::

        P(X \le k) = I_{1 - p}(n - k, k + 1), \qquad P(X > k) = I_p(k + 1, n - k)

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 4.
    .. [2] LOADER, C. Fast and accurate computation of binomial probabilities. 2002.
       Sec. 2. https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf
    .. [3] NIST. *Digital Library of Mathematical Functions*. Sec. 8.17, eq. 8.17.5.
       https://dlmf.nist.gov/8.17
    """

    def __init__(self, int_trials: int, *, float_p: float) -> None:
        """Store the number of trials and the success probability.

        Parameters
        ----------
        int_trials : int
            Number of trials, the book's and SciPy's ``n``, from 0 to ``10**9``. Zero trials
            put all the mass on 0.
        float_p : float
            Probability of success of one trial, ``p``, in ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``int_trials`` is outside ``[0, 10**9]``, or ``float_p`` is outside
            ``[0, 1]`` or NaN.
        """
        check_probability(float_p, str_name="float_p")
        if not 0 <= int_trials <= _MAX_TRIALS:
            raise ValueError(f"int_trials must be in [0, {_MAX_TRIALS}], got {int_trials}")
        self._int_trials = int(int_trials)
        self._float_p = float(float_p)

    def points(self) -> tuple[float, ...]:
        """Return ``0, 1, ..., n``.

        Raises
        ------
        ValueError
            If ``n`` is above ``10**6``, too many points to sum one by one.
        """
        if self._int_trials > _MAX_SUMMED_TRIALS:
            raise ValueError(
                f"summing over the points needs int_trials <= {_MAX_SUMMED_TRIALS}, "
                f"got {self._int_trials}"
            )
        return tuple(map(float, range(self._int_trials + 1)))

    def support(self) -> tuple[float, float]:
        """Return ``(0, n)``."""
        return (0.0, float(self._int_trials))

    def mean(self) -> float:
        """Return ``n p``."""
        return self._int_trials * self._float_p

    def var(self) -> float:
        """Return ``n p (1 - p)``."""
        return self._int_trials * self._float_p * (1.0 - self._float_p)

    def skewness(self) -> float:
        """Return ``(1 - 2p) / sqrt(n p (1 - p))``.

        Raises
        ------
        ValueError
            If the variance is zero.
        """
        return (1.0 - 2.0 * self._float_p) / math.sqrt(self._nonzero_var())

    def kurtosis(self) -> float:
        """Return the excess kurtosis ``(1 - 6 p (1 - p)) / (n p (1 - p))``.

        Raises
        ------
        ValueError
            If the variance is zero.
        """
        float_var = self._nonzero_var()
        return (1.0 - 6.0 * self._float_p * (1.0 - self._float_p)) / float_var

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``, zero unless ``x`` is an integer in ``[0, n]``.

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
        if not (0.0 <= x <= self._int_trials and float(x).is_integer()):
            return -math.inf
        return _log_mass(int(x), int_trials=self._int_trials, float_p=self._float_p)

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
        if not 0.0 <= x < self._int_trials:
            return float(x >= 0.0)
        int_k = math.floor(x)
        return (
            1.0 - self.sf(x)
            if self._float_p < _SMALL_P
            else regularized_incomplete_beta(
                float(self._int_trials - int_k),
                float_b=int_k + 1.0,
                float_x=1.0 - self._float_p,
            )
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
        if not 0.0 <= x < self._int_trials:
            return float(x < 0.0)
        int_k = math.floor(x)
        return regularized_incomplete_beta(
            int_k + 1.0, float_b=float(self._int_trials - int_k), float_x=self._float_p
        )

    def isf(self, q: float) -> float:
        """Return the smallest point whose ``sf`` is at most ``q``.

        ``isf(0)`` is the last point with mass, ``n`` when ``p > 0``.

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
            float_guess=self.mean(),
        )

    def _ppf(self, q: float) -> float:
        """Return the smallest point whose ``cdf`` is at least ``q``."""
        return _quantile(
            self.cdf,
            float_q=q,
            int_lower=0,
            float_upper=self._last_point(),
            float_guess=self.mean(),
        )

    def _last_point(self) -> float:
        """Return the last point with mass: ``n``, or 0 when ``p`` is zero."""
        return float(self._int_trials) if self._float_p > 0.0 else 0.0

    def _nonzero_var(self) -> float:
        """Return the variance, refusing zero."""
        float_var = self.var()
        if float_var == 0.0:
            raise ValueError("the variance is zero, so the standardised moment is undefined")
        return float_var
