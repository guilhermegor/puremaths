"""The Pascal (negative binomial) law: trials up to the r-th success."""

import math

from puremaths._internal.utils.typing import type_checker
from puremaths.probability.discrete._quantile import _check_not_nan, _inverse_survival, _quantile
from puremaths.probability.discrete.binomial import _log_mass
from puremaths.probability.interface import DiscreteDistribution
from puremaths.special.gamma_beta import regularized_incomplete_beta


__all__ = ["Pascal"]


_MAX_MEAN = 10**7
_MAX_FAILURE_SHAPE = 10**10


@type_checker
def _check_parameters(*, int_successes: int, float_p: float) -> None:
    """Refuse no successes to wait for, or a success that cannot happen."""
    if not (int_successes >= 1 and 0.0 < float_p <= 1.0):
        raise ValueError(
            f"int_successes must be at least 1 and float_p in (0, 1], "
            f"got {int_successes} and {float_p}"
        )


@type_checker
def _check_mean(*, int_successes: int, float_p: float) -> None:
    """Refuse a wait too long for the tails to be computed."""
    if int_successes > _MAX_MEAN * float_p:
        raise ValueError(f"the mean int_successes / float_p must be at most {_MAX_MEAN}")


class Pascal(DiscreteDistribution):
    r"""The trial on which the ``r``-th success happens, the book's convention [1]_.

    SciPy's ``nbinom(r, p)`` counts the *failures* ``X - r``, so
    ``Pascal(r, float_p=p).pmf(k) == nbinom.pmf(k - r, r, p)``. ``r = 1`` is the geometric law.
    The mass is ``r / k`` times a binomial one, computed by Loader's expansion, and each tail is
    its own regularised incomplete beta function.

    Notes
    -----
    .. math::

        P(X = k) = \binom{k-1}{r-1} p^r q^{k-r}, \quad E(X) = \frac{r}{p},
        \quad \sigma^2(X) = \frac{r q}{p^2}

    .. math::

        P(X \le k) = I_p(r, k - r + 1), \qquad P(X > k) = I_q(k - r + 1, r)

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 4.
    """

    def __init__(self, int_successes: int, *, float_p: float) -> None:
        """Store the number of successes awaited and the success probability.

        Parameters
        ----------
        int_successes : int
            ``r``, at least 1, with ``r / p`` at most ``10**7``.
        float_p : float
            Probability of success of one trial, ``p``, in ``(0, 1]``.

        Raises
        ------
        ValueError
            If ``int_successes`` is below 1, ``float_p`` is outside ``(0, 1]`` or NaN, or
            the mean ``r / p`` is above ``10**7``, past which the tails cannot be computed.
        """
        _check_parameters(int_successes=int_successes, float_p=float_p)
        _check_mean(int_successes=int_successes, float_p=float_p)
        self._int_successes = int(int_successes)
        self._float_p = float(float_p)

    def support(self) -> tuple[float, float]:
        """Return ``(r, inf)``, or ``(r, r)`` when ``p`` is 1."""
        float_upper = math.inf if self._float_p < 1.0 else float(self._int_successes)
        return (float(self._int_successes), float_upper)

    def mean(self) -> float:
        """Return ``r / p``."""
        return self._int_successes / self._float_p

    def var(self) -> float:
        """Return ``r (1 - p) / p**2``."""
        return self._int_successes * (1.0 - self._float_p) / self._float_p / self._float_p

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``, zero unless ``x`` is an integer from ``r`` on.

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
        if not (self._int_successes <= x < math.inf and float(x).is_integer()):
            return -math.inf
        int_trial = int(x)
        float_log = _log_mass(self._int_successes, int_trials=int_trial, float_p=self._float_p)
        return math.log(self._int_successes / int_trial) + float_log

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
        if not self._int_successes <= x < self._int_successes + _MAX_FAILURE_SHAPE:
            return float(x > self._int_successes)
        return regularized_incomplete_beta(
            float(self._int_successes),
            float_b=float(math.floor(x) - self._int_successes + 1),
            float_x=self._float_p,
        )

    def sf(self, x: float) -> float:
        """Return ``P(X > x)``, with relative precision in the upper tail.

        Past ``r + 10**10`` the true value is below the smallest ``float64``, since the mean is
        at most ``10**7``, and 0 is returned.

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
        if not self._int_successes <= x < self._int_successes + _MAX_FAILURE_SHAPE:
            return float(x < self._int_successes)
        return regularized_incomplete_beta(
            float(math.floor(x) - self._int_successes + 1),
            float_b=float(self._int_successes),
            float_x=1.0 - self._float_p,
        )

    def isf(self, q: float) -> float:
        """Return the smallest point whose ``sf`` is at most ``q``.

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
            int_lower=self._int_successes,
            float_upper=self.support()[1],
            float_guess=self.mean(),
        )

    def _ppf(self, q: float) -> float:
        """Return the smallest point whose ``cdf`` is at least ``q``."""
        return _quantile(
            self.cdf,
            float_q=q,
            int_lower=self._int_successes,
            float_upper=self.support()[1],
            float_guess=self.mean(),
        )
