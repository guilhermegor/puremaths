"""The Bernoulli law: one trial that succeeds (1) or fails (0)."""

from puremaths._internal.utils.probability_checks import check_probability
from puremaths.probability.discrete._quantile import _check_not_nan
from puremaths.probability.interface import FiniteDiscreteDistribution


__all__ = ["Bernoulli"]


class Bernoulli(FiniteDiscreteDistribution):
    r"""The law of one trial on :math:`\{0, 1\}`, as in [1]_; SciPy's ``bernoulli(p)``.

    ``mean``, ``var``, ``skewness``, ``kurtosis``, ``moment`` and ``entropy`` are the sums
    over the two points that the base class takes. ``support`` is ``(0, 1)`` even when one
    of the points has no mass, as in SciPy.

    Notes
    -----
    .. math::

        P(X = k) = p^k (1 - p)^{1 - k}, \quad E(X) = p, \quad \sigma^2(X) = p (1 - p)

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 4.
    """

    _TUPLE_POINTS = (0.0, 1.0)

    def __init__(self, float_p: float) -> None:
        """Store the success probability.

        Parameters
        ----------
        float_p : float
            Probability of success, the book's and SciPy's ``p``, in ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``float_p`` is outside ``[0, 1]`` or NaN.
        """
        check_probability(float_p, str_name="float_p")
        self._float_p = float(float_p)

    def points(self) -> tuple[float, ...]:
        """Return ``(0.0, 1.0)``."""
        return self._TUPLE_POINTS

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``, zero away from 0 and 1.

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
        if x == 1.0:
            return self._float_p
        return 1.0 - self._float_p if x == 0.0 else 0.0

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
        if x < 0.0:
            return 0.0
        return 1.0 - self._float_p if x < 1.0 else 1.0

    def sf(self, x: float) -> float:
        """Return ``P(X > x)``, exactly ``p`` on ``[0, 1)`` however small.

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
        if x < 0.0:
            return 1.0
        return self._float_p if x < 1.0 else 0.0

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
        check_probability(q, str_name="q")
        return float(self._float_p > q)

    def _ppf(self, q: float) -> float:
        """Return the smallest point whose ``cdf`` is at least ``q``; ``ppf(1)`` is 1 if p > 0."""
        return float(q > 1.0 - self._float_p or (q == 1.0 and self._float_p > 0.0))
