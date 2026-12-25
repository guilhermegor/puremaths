"""The equally spaced discrete uniform law."""

import math

from puremaths._internal.utils.typing import type_checker
from puremaths.probability.discrete._quantile import _check_not_nan, _inverse_survival, _quantile
from puremaths.probability.interface import FiniteDiscreteDistribution


__all__ = ["DiscreteUniform"]


_MAX_COUNT = 2**53
_MAX_SUMMED_COUNT = 10**6
_MAX_MAGNITUDE = 1e150
_MIN_ULPS_APART = 8


@type_checker
def _check_count(int_count: int) -> None:
    """Refuse no points, or more than ``float64`` can index."""
    if not 1 <= int_count <= _MAX_COUNT:
        raise ValueError(f"int_count must be in [1, {_MAX_COUNT}], got {int_count}")


@type_checker
def _check_spacing(*, float_start: float, float_step: float, int_count: int) -> None:
    """Refuse parameters whose points would not be distinct finite floats."""
    float_last = float_start + (int_count - 1) * float_step
    float_largest = max(abs(float_start), abs(float_last))
    if not (float_step > 0.0 and float_largest <= _MAX_MAGNITUDE):
        raise ValueError(
            f"float_step must be positive and every point within {_MAX_MAGNITUDE} in magnitude"
        )
    _check_resolution(float_step, float_largest=float_largest)


@type_checker
def _check_resolution(float_step: float, *, float_largest: float) -> None:
    """Refuse a spacing that ``float64`` cannot resolve at the largest point."""
    if float_step < _MIN_ULPS_APART * math.ulp(float_largest):
        raise ValueError(f"float_step {float_step} is too small to separate points this large")


class DiscreteUniform(FiniteDiscreteDistribution):
    r"""Equal mass on ``x1, x1 + h, ..., x1 + (n - 1) h``, as in [1]_.

    SciPy's ``randint(low, high)`` is the case ``h = 1``, ``x1 = low``, ``n = high - low``.
    The points are the floats ``float_start + i * float_step``, so ``pmf`` matches them
    exactly. ``cdf``, ``sf``, the quantiles and the summaries other than ``moment`` cost
    ``O(1)``; ``points`` and ``moment`` are refused above ``n = 10**6``.

    Notes
    -----
    .. math::

        E(X) = \frac{x_1 + x_n}{2}, \qquad \sigma^2(X) = \frac{h^2 (n^2 - 1)}{12}

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 4.
    """

    def __init__(
        self, int_count: int, *, float_start: float = 0.0, float_step: float = 1.0
    ) -> None:
        """Store the number of points, the first one and the spacing.

        Parameters
        ----------
        int_count : int
            Number of points, the book's ``n``, from 1 to ``2**53``; the spacing rule below
            allows about ``2**49`` with the default start and step.
        float_start : float, optional
            First point, ``x1``. The default is 0.
        float_step : float, optional
            Spacing, ``h``, positive. The default is 1.

        Raises
        ------
        ValueError
            If ``int_count`` is out of range, ``float_step`` is not positive, a point exceeds
            ``1e150`` in magnitude or is NaN, or the spacing is under 8 ulps of the largest point.
        """
        _check_count(int_count)
        _check_spacing(float_start=float_start, float_step=float_step, int_count=int_count)
        self._int_count = int(int_count)
        self._float_start = float(float_start)
        self._float_step = float(float_step)

    def points(self) -> tuple[float, ...]:
        """Return the ``n`` points.

        Raises
        ------
        ValueError
            If ``n`` is above ``10**6``, too many points to sum one by one.
        """
        if self._int_count > _MAX_SUMMED_COUNT:
            raise ValueError(
                f"summing over the points needs int_count <= {_MAX_SUMMED_COUNT}, "
                f"got {self._int_count}"
            )
        return tuple(map(self._point, range(self._int_count)))

    def support(self) -> tuple[float, float]:
        """Return the first and last points."""
        return (self._float_start, self._point(self._int_count - 1))

    def mean(self) -> float:
        """Return ``(x1 + xn) / 2``."""
        return 0.5 * self._float_start + 0.5 * self._point(self._int_count - 1)

    def var(self) -> float:
        """Return ``h**2 (n**2 - 1) / 12``."""
        return self._float_step**2 * ((self._int_count**2 - 1) / 12.0)

    def skewness(self) -> float:
        """Return 0, the law being symmetric.

        Raises
        ------
        ValueError
            If there is a single point.
        """
        self._check_spread()
        return 0.0

    def kurtosis(self) -> float:
        """Return the excess kurtosis ``-6 (n**2 + 1) / (5 (n**2 - 1))``.

        Raises
        ------
        ValueError
            If there is a single point.
        """
        self._check_spread()
        int_square = self._int_count**2
        return -6.0 * (int_square + 1) / (5.0 * (int_square - 1))

    def entropy(self) -> float:
        """Return ``ln n``."""
        return math.log(self._int_count)

    def pmf(self, x: float) -> float:
        """Return ``1 / n`` at a point and 0 elsewhere.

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
        int_below = self._count_up_to(x)
        bool_point = int_below > 0 and self._point(int_below - 1) == x
        return 1.0 / self._int_count if bool_point else 0.0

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
        return self._count_up_to(x) / self._int_count

    def sf(self, x: float) -> float:
        """Return ``P(X > x)``, counted from the upper end and not as ``1 - cdf``.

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
        return (self._int_count - self._count_up_to(x)) / self._int_count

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
        int_count = self._int_count
        float_index = _inverse_survival(
            lambda k: (int_count - min(int(k) + 1, int_count)) / int_count,
            float_q=q,
            int_lower=0,
            float_upper=float(int_count - 1),
            float_guess=(1.0 - q) * int_count,
        )
        return self._point(int(float_index))

    def _ppf(self, q: float) -> float:
        """Return the smallest point whose ``cdf`` is at least ``q``."""
        int_count = self._int_count
        float_index = _quantile(
            lambda k: min(int(k) + 1, int_count) / int_count,
            float_q=q,
            int_lower=0,
            float_upper=float(int_count - 1),
            float_guess=q * int_count,
        )
        return self._point(int(float_index))

    def _point(self, int_index: int) -> float:
        """Return the point of index ``int_index``, the first being 0."""
        return self._float_start + int_index * self._float_step

    def _count_up_to(self, float_x: float) -> int:
        """Return how many points are ``<= float_x``."""
        float_ratio = (float_x - self._float_start) / self._float_step
        int_count = int(min(max(float_ratio, -1.0), float(self._int_count))) + 1
        int_count = min(max(int_count, 0), self._int_count)
        return self._step_down(self._step_up(int_count, float_x=float_x), float_x=float_x)

    def _step_up(self, int_count: int, *, float_x: float) -> int:
        """Raise the count while the next point is still ``<= float_x``."""
        while int_count < self._int_count and self._point(int_count) <= float_x:
            int_count += 1
        return int_count

    def _step_down(self, int_count: int, *, float_x: float) -> int:
        """Lower the count while its last point is above ``float_x``."""
        while int_count > 0 and self._point(int_count - 1) > float_x:
            int_count -= 1
        return int_count

    def _check_spread(self) -> None:
        """Refuse a single point, whose standardised moments are undefined."""
        if self._int_count == 1:
            raise ValueError("the variance is zero, so the standardised moment is undefined")
