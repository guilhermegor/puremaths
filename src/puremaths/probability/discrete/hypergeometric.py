"""The hypergeometric law: successes among draws without replacement."""

import math

import numpy as np
from numpy.typing import NDArray

from puremaths._internal.utils.typing import type_checker
from puremaths.probability.discrete._quantile import _check_not_nan, _inverse_survival, _quantile
from puremaths.probability.discrete.binomial import _log_mass
from puremaths.probability.interface import FiniteDiscreteDistribution


__all__ = ["Hypergeometric"]


_MAX_POPULATION = 10**9
_MAX_SUMMED_POINTS = 10**6
_SMALL_POPULATION = 3


@type_checker
def _check_population(int_population: int) -> None:
    """Refuse an empty population, or one too large."""
    if not 1 <= int_population <= _MAX_POPULATION:
        raise ValueError(f"int_population must be in [1, {_MAX_POPULATION}], got {int_population}")


@type_checker
def _check_counts(*, int_population: int, int_successes: int, int_draws: int) -> None:
    """Refuse successes or draws that the population cannot hold."""
    if not (0 <= int_successes <= int_population and 0 <= int_draws <= int_population):
        raise ValueError(
            f"int_successes and int_draws must be in [0, {int_population}], "
            f"got {int_successes} and {int_draws}"
        )


@type_checker
def _log_hypergeometric(
    int_k: int, *, int_population: int, int_successes: int, int_draws: int
) -> float:
    """Return ``log P(X = k)`` for ``k`` in the support, without any factorial.

    Drawing more than half is the same law read on the elements left, which keeps the share
    drawn, the ``p`` below, at most one half so that ``1 - p`` keeps its digits.
    """
    int_left = int_population - int_draws
    bool_swap = int_draws > int_left
    return _log_ratio(
        int_successes - int_k if bool_swap else int_k,
        int_population=int_population,
        int_successes=int_successes,
        int_draws=int_left if bool_swap else int_draws,
    )


@type_checker
def _log_ratio(int_k: int, *, int_population: int, int_successes: int, int_draws: int) -> float:
    """Return the log of two binomial masses over a third, which holds for any ``p``."""
    if int_draws == 0:
        return 0.0
    float_p = int_draws / int_population
    float_with = _log_mass(int_k, int_trials=int_successes, float_p=float_p)
    float_without = _log_mass(
        int_draws - int_k, int_trials=int_population - int_successes, float_p=float_p
    )
    return (
        float_with
        + float_without
        - _log_mass(int_draws, int_trials=int_population, float_p=float_p)
    )


@type_checker
def _upper_tail(int_k: int, *, int_population: int, int_successes: int, int_draws: int) -> float:
    """Return ``P(X >= k)`` for ``k`` at or beyond the mean, by summing the terms from ``k``.

    The terms fall off from there, so twelve standard deviations and 60 more reach past the
    last one that could change the sum. Each follows from the one before by its ratio.
    """
    int_last = min(int_draws, int_successes)
    if int_k > int_last:
        return 0.0
    float_share = int_successes / int_population
    float_var = int_draws * float_share * (1.0 - float_share)
    int_end = min(int_last, int_k + int(12.0 * math.sqrt(float_var)) + 60)
    arr_j = np.arange(int_k, int_end, dtype=np.float64)
    float_rest = float(int_population - int_successes - int_draws)
    arr_ratio = ((int_successes - arr_j) / (arr_j + 1.0)) * (
        (int_draws - arr_j) / (float_rest + arr_j + 1.0)
    )
    arr_relative = np.exp(np.cumsum(np.log(arr_ratio)))
    float_first = _log_hypergeometric(
        int_k, int_population=int_population, int_successes=int_successes, int_draws=int_draws
    )
    return math.exp(float_first) * (1.0 + float(np.sum(arr_relative)))


@type_checker
def _support_masses(
    *, int_population: int, int_successes: int, int_draws: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the points of the support and the log of their masses, in one pass.

    Only the mode is computed by the mass function. Every other point follows from its
    neighbour by the ratio of the two masses, summed in logs outwards from the mode.
    """
    int_low = max(0, int_draws - (int_population - int_successes))
    int_high = min(int_draws, int_successes)
    int_mode = (int_draws + 1) * (int_successes + 1) // (int_population + 2)
    int_mode = min(max(int_mode, int_low), int_high)
    arr_point = np.arange(int_low, int_high + 1, dtype=np.float64)
    arr_j = arr_point[:-1]
    float_rest = float(int_population - int_successes - int_draws)
    arr_step = np.log(
        ((int_successes - arr_j) / (arr_j + 1.0))
        * ((int_draws - arr_j) / (float_rest + arr_j + 1.0))
    )
    int_index = int_mode - int_low
    arr_above = np.cumsum(arr_step[int_index:])
    arr_below = -np.cumsum(arr_step[:int_index][::-1])[::-1]
    float_mode = _log_hypergeometric(
        int_mode,
        int_population=int_population,
        int_successes=int_successes,
        int_draws=int_draws,
    )
    return arr_point, float_mode + np.concatenate([arr_below, [0.0], arr_above])


class Hypergeometric(FiniteDiscreteDistribution):
    r"""The successes among ``n`` draws without replacement, as in [1]_.

    The population holds ``N`` elements, ``K`` of them successes. SciPy names these
    ``hypergeom(M=N, n=K, N=n)``. ``pmf`` is a ratio of binomial masses in Loader's
    saddle-point form [2]_, so no factorial or ``ln Γ`` difference cancels. ``cdf`` is summed
    term by term below the mean and ``sf`` above ``mean - 1``; elsewhere each is ``1 -`` the
    other sum, so both keep relative precision where they are small. ``mean``, ``var``,
    ``skewness`` and ``kurtosis`` are closed forms [3]_; ``moment`` and ``entropy`` sum over the
    points, whose masses follow from one another, and are refused above ``10**6`` points.

    Notes
    -----
    .. math::

        P(X = k) = \frac{\binom{K}{k} \binom{N-K}{n-k}}{\binom{N}{n}},
        \quad E(X) = n \frac{K}{N}, \quad
        \sigma^2(X) = n \frac{K}{N} \left(1 - \frac{K}{N}\right) \frac{N-n}{N-1}

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 4.
    .. [2] LOADER, C. Fast and accurate computation of binomial probabilities. 2002.
       Sec. 2. https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf
    .. [3] WIKIPEDIA. Hypergeometric distribution, table of properties.
       en.wikipedia.org/wiki/Hypergeometric_distribution
    """

    def __init__(self, int_population: int, *, int_successes: int, int_draws: int) -> None:
        """Store the population, its successes and the number of draws.

        Parameters
        ----------
        int_population : int
            ``N``, from 1 to ``10**9``.
        int_successes : int
            ``K``, the successes in the population, in ``[0, N]``.
        int_draws : int
            ``n``, in ``[0, N]``.

        Raises
        ------
        ValueError
            If a count is outside its range.
        """
        _check_population(int_population)
        _check_counts(
            int_population=int_population, int_successes=int_successes, int_draws=int_draws
        )
        self._int_population = int(int_population)
        self._int_successes = int(int_successes)
        self._int_draws = int(int_draws)

    def points(self) -> tuple[float, ...]:
        """Return the integers of the support.

        Raises
        ------
        ValueError
            If there are more than ``10**6`` of them, too many to sum one by one.
        """
        self._check_point_count()
        int_low, int_high = map(int, self.support())
        return tuple(map(float, range(int_low, int_high + 1)))

    def support(self) -> tuple[float, float]:
        """Return ``(max(0, n - (N - K)), min(n, K))``."""
        int_low = max(0, self._int_draws - (self._int_population - self._int_successes))
        return (float(int_low), float(min(self._int_draws, self._int_successes)))

    def mean(self) -> float:
        """Return ``n K / N``."""
        return self._int_draws * self._int_successes / self._int_population

    def var(self) -> float:
        """Return ``n (K/N) (1 - K/N) (N - n) / (N - 1)``, 0 for a population of one."""
        int_others = self._int_population - self._int_successes
        int_left = self._int_population - self._int_draws
        int_product = self._int_draws * self._int_successes * int_others * int_left
        return int_product / (self._int_population**2 * max(self._int_population - 1, 1))

    def skewness(self) -> float:
        """Return the standardised third central moment, in closed form.

        Raises
        ------
        ValueError
            If the variance is zero.
        """
        int_population, int_successes, int_draws = self._parameters()
        if int_population <= _SMALL_POPULATION:
            return super().skewness()
        int_spread = self._nonzero_spread()
        int_lean = (int_population - 2 * int_successes) * (int_population - 2 * int_draws)
        float_scale = math.sqrt((int_population - 1) / int_spread)
        return int_lean * float_scale / (int_population - 2)

    def kurtosis(self) -> float:
        """Return the excess kurtosis, in closed form.

        Raises
        ------
        ValueError
            If the variance is zero.
        """
        int_population, int_successes, int_draws = self._parameters()
        if int_population <= _SMALL_POPULATION:
            return super().kurtosis()
        int_spread = self._nonzero_spread()
        int_pairs = int_successes * (int_population - int_successes)
        int_split = int_draws * (int_population - int_draws)
        int_bracket = int_population * (int_population + 1) - 6 * (int_pairs + int_split)
        int_top = (int_population - 1) * int_population**2 * int_bracket
        int_top += 6 * int_spread * (5 * int_population - 6)
        return int_top / (int_spread * (int_population - 2) * (int_population - 3))

    def moment(self, k: int) -> float:
        """Return the raw moment ``E[X**k]``.

        Parameters
        ----------
        k : int
            The order of the moment.

        Raises
        ------
        ValueError
            If there are more than ``10**6`` points.
        """
        arr_point, arr_log = self._masses()
        return math.fsum(
            x**k * p
            for x, p in zip(arr_point.tolist(), np.exp(arr_log).tolist(), strict=True)
            if p != 0.0
        )

    def entropy(self) -> float:
        """Return the Shannon entropy ``-sum(p * log(p))`` in nats.

        Raises
        ------
        ValueError
            If there are more than ``10**6`` points.
        """
        arr_log = self._masses()[1]
        return -math.fsum((np.exp(arr_log) * arr_log).tolist())

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``, zero off the support.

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
        float_low, float_high = self.support()
        if not (float_low <= x <= float_high and float(x).is_integer()):
            return -math.inf
        return (
            0.0
            if float_low == float_high
            else _log_hypergeometric(
                int(x),
                int_population=self._int_population,
                int_successes=self._int_successes,
                int_draws=self._int_draws,
            )
        )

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
        float_low, float_high = self.support()
        if not float_low <= x < float_high:
            return float(x >= float_high)
        int_k = math.floor(x)
        return self._lower(int_k) if int_k < self.mean() else 1.0 - self._upper(int_k + 1)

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
        float_low, float_high = self.support()
        if not float_low <= x < float_high:
            return float(x < float_low)
        int_k = math.floor(x)
        bool_direct = int_k + 1 > self.mean()
        return self._upper(int_k + 1) if bool_direct else 1.0 - self._lower(int_k)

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
        float_low, float_high = self.support()
        return _inverse_survival(
            self.sf,
            float_q=q,
            int_lower=int(float_low),
            float_upper=float_high,
            float_guess=self.mean(),
        )

    def _ppf(self, q: float) -> float:
        """Return the smallest point whose ``cdf`` is at least ``q``."""
        float_low, float_high = self.support()
        return _quantile(
            self.cdf,
            float_q=q,
            int_lower=int(float_low),
            float_upper=float_high,
            float_guess=self.mean(),
        )

    def _parameters(self) -> tuple[int, int, int]:
        """Return ``(N, K, n)``."""
        return self._int_population, self._int_successes, self._int_draws

    def _nonzero_spread(self) -> int:
        """Return ``n K (N - K) (N - n)``, exact, refusing zero: the law is then one point."""
        int_population, int_successes, int_draws = self._parameters()
        int_spread = int_draws * int_successes * (int_population - int_successes)
        int_spread *= int_population - int_draws
        if int_spread == 0:
            raise ValueError("the variance is zero, so the standardised moment is undefined")
        return int_spread

    def _masses(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the points and log masses, refusing a support too long to sum."""
        self._check_point_count()
        return _support_masses(
            int_population=self._int_population,
            int_successes=self._int_successes,
            int_draws=self._int_draws,
        )

    def _check_point_count(self) -> None:
        """Refuse more than ``10**6`` points."""
        int_low, int_high = map(int, self.support())
        if int_high - int_low >= _MAX_SUMMED_POINTS:
            raise ValueError(
                f"summing over the points needs at most {_MAX_SUMMED_POINTS} of them, "
                f"got {int_high - int_low + 1}"
            )

    def _upper(self, int_k: int) -> float:
        """Return ``P(X >= k)`` for ``k`` beyond the mean."""
        return _upper_tail(
            int_k,
            int_population=self._int_population,
            int_successes=self._int_successes,
            int_draws=self._int_draws,
        )

    def _lower(self, int_k: int) -> float:
        """Return ``P(X <= k)`` for ``k`` below the mean, as the failures' upper tail."""
        return _upper_tail(
            self._int_draws - int_k,
            int_population=self._int_population,
            int_successes=self._int_population - self._int_successes,
            int_draws=self._int_draws,
        )
