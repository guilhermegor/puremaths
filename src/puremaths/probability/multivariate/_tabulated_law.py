"""A finite discrete law given by its points and their masses."""

import math

import numpy as np
from numpy.typing import NDArray

from puremaths._internal.utils.typing import type_checker
from puremaths.probability.interface import FiniteDiscreteDistribution


@type_checker
def _check_finite_result(arr_value: NDArray[np.float64]) -> None:
    """Raise ``OverflowError`` when the points are too far apart for ``float64``."""
    if not np.isfinite(arr_value).all():
        raise OverflowError("the points are too far apart for their products to fit in float64")


@type_checker
def _deviations(
    arr_point: NDArray[np.float64], *, arr_mass: NDArray[np.float64]
) -> tuple[NDArray[np.float64], int]:
    """Return each point minus the mean in units of ``2**exponent``, and the exponent.

    The points are shifted by the heaviest one, which keeps the digits of points that share a
    large offset and makes the deviations exactly zero when all the mass sits on one point. The
    shifts are then divided by the power of two above the largest of them, so that the centre of
    a subnormal spread does not round away. Points without mass may give non-finite values.
    """
    bool_massed = arr_mass > 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        arr_shift = arr_point - arr_point[np.argmax(arr_mass)]
    _check_finite_result(arr_shift[bool_massed])
    int_exponent = math.frexp(float(np.max(np.abs(arr_shift[bool_massed]))))[1]
    with np.errstate(over="ignore", invalid="ignore"):
        arr_scaled = np.ldexp(arr_shift, -int_exponent)
        arr_weighted = arr_scaled[bool_massed] * arr_mass[bool_massed]
        float_centre = math.fsum(arr_weighted.tolist()) / math.fsum(arr_mass.tolist())
        return arr_scaled - float_centre, int_exponent


class _TabulatedLaw(FiniteDiscreteDistribution):
    """The law a marginal or a conditional of a joint table follows.

    The masses come from a table the joint law already validated, so they are not validated
    again. They total 1 only within that table's tolerance and are kept as they are: ``pmf``,
    ``cdf`` and the quantiles read them, while the moments divide their sums by the total.
    """

    def __init__(self, list_point: list[float], *, list_mass: list[float]) -> None:
        """Store the mass of each point.

        Parameters
        ----------
        list_point : list[float]
            The points, each listed once.
        list_mass : list[float]
            The mass at each point, in the same order.
        """
        self._dict_mass = dict(zip(list_point, list_mass, strict=True))
        self._float_total = math.fsum(list_mass)

    def pmf(self, x: float) -> float:
        """Return ``P(X = x)``: zero off the points, NaN for NaN.

        Parameters
        ----------
        x : float
            The point at which to evaluate.

        Returns
        -------
        float
            The mass at ``x``.
        """
        return math.nan if math.isnan(x) else self._dict_mass.get(x, 0.0)

    def points(self) -> tuple[float, ...]:
        """Return the points, in the order they were given."""
        return tuple(self._dict_mass)

    def moment(self, k: int) -> float:
        """Return ``E[X**k]``, the sum of ``x**k * p(x)`` over the total mass.

        Parameters
        ----------
        k : int
            The order of the moment.

        Returns
        -------
        float
            The raw moment.
        """
        return super().moment(k) / self._float_total

    def mean(self) -> float:
        """Return the expected value, exact for a law on one point.

        The first moment is corrected by the sum of the deviations from it, halved so that no
        difference overflows.

        Returns
        -------
        float
            The mean.
        """
        float_first = self.moment(1)
        float_rest = math.fsum(
            (0.5 * x - 0.5 * float_first) * p for x, p in self._dict_mass.items()
        )
        return float_first + 2.0 * (float_rest / self._float_total)

    def _central_moment(self, k: int) -> float:
        """Return ``E[(X - mean)**k]``, centred as the covariance is.

        The mean is not subtracted as one rounded ``float``: at points ``1e16`` and
        ``1e16 + 2`` it would double the variance.
        """
        list_pair, int_exponent = self._massed_deviations()
        float_sum = math.fsum(float_d**k * float_p for float_d, float_p in list_pair)
        return math.ldexp(float_sum / self._float_total, k * int_exponent)

    def _standardised_moment(self, k: int) -> float:
        """Return ``E[(X - mean)**k] / sigma**k``, in which the unit of the deviations cancels."""
        list_pair, _ = self._massed_deviations()
        float_square = math.fsum(float_d**2 * float_p for float_d, float_p in list_pair)
        float_std = math.sqrt(float_square / self._float_total)
        if float_std == 0.0:
            raise ValueError("the variance is zero, so the standardised moment is undefined")
        return (
            math.fsum(
                (z := float_d / float_std) ** (k - 2) * (z * z * float_p)
                for float_d, float_p in list_pair
            )
            / self._float_total
        )

    def _massed_deviations(self) -> tuple[list[tuple[float, float]], int]:
        """Return ``(deviation, mass)`` for every point with mass, and the deviations' exponent."""
        arr_point = np.array(list(self._dict_mass), dtype=np.float64)
        arr_mass = np.array(list(self._dict_mass.values()), dtype=np.float64)
        arr_deviation, int_exponent = _deviations(arr_point, arr_mass=arr_mass)
        bool_massed = arr_mass > 0.0
        list_pair = list(
            zip(arr_deviation[bool_massed].tolist(), arr_mass[bool_massed].tolist(), strict=True)
        )
        return list_pair, int_exponent

    def _sorted_points(self, *, str_method: str) -> list[float]:  # noqa: ARG002
        """Return the sorted points; the joint law validated them and their masses."""
        return sorted(self._dict_mass)
