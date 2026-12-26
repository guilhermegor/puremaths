"""A finite discrete law given by its points and their masses."""

import math

import numpy as np
from numpy.typing import NDArray

from puremaths._internal.utils.typing import type_checker
from puremaths.probability.interface import FiniteDiscreteDistribution


_FLOAT_HALVE_ABOVE = 2.0**1000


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


@type_checker
def _sum_of_powers(
    arr_value: NDArray[np.float64], *, arr_mass: NDArray[np.float64], int_order: int
) -> tuple[float, int]:
    """Return ``(value, exponent)`` with ``sum(v**k * p) = value * 2**exponent``.

    Only points with mass count. Mantissas and exponents are kept apart, so a term is not lost
    to under- or overflow before the sum is brought back into range.
    """
    bool_massed = arr_mass > 0.0
    arr_mantissa, arr_exponent = np.frexp(arr_value[bool_massed])
    arr_mass_mantissa, arr_mass_exponent = np.frexp(arr_mass[bool_massed])
    arr_product = arr_mantissa**int_order * arr_mass_mantissa
    arr_power = int_order * arr_exponent + arr_mass_exponent
    int_largest = int(np.max(arr_power[arr_product != 0.0])) if np.any(arr_product) else 0
    return math.fsum(np.ldexp(arr_product, arr_power - int_largest).tolist()), int_largest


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

        Raises
        ------
        OverflowError
            If the moment does not fit in ``float64``.
        """
        float_moment = super().moment(k) / self._float_total
        _check_finite_result(np.array(float_moment))
        return float_moment

    def mean(self) -> float:
        """Return the expected value, exact for a law on one point.

        The first average is corrected by the average of the deviations from it. Points above
        ``2**1000`` are halved first, so that no product or difference overflows.

        Returns
        -------
        float
            The mean.
        """
        arr_point, arr_mass = self._point_arrays()
        arr_point, arr_mass = arr_point[arr_mass > 0.0], arr_mass[arr_mass > 0.0]
        int_halving = int(np.max(np.abs(arr_point)) > _FLOAT_HALVE_ABOVE)
        arr_value = np.ldexp(arr_point, -int_halving)
        float_first = self._average(arr_value, arr_mass=arr_mass)
        float_rest = self._average(arr_value - float_first, arr_mass=arr_mass)
        return math.ldexp(float_first + float_rest, int_halving)

    def std(self) -> float:
        """Return the standard deviation, without forming the variance.

        It is representable for spreads whose square is not, such as points ``0`` and ``1e200``.

        Returns
        -------
        float
            The standard deviation.

        Raises
        ------
        OverflowError
            If the difference between two points with mass does not fit in ``float64``, even
            where the standard deviation would.
        """
        return math.ldexp(*self._spread())

    def _central_moment(self, k: int) -> float:
        """Return ``E[(X - mean)**k]``, centred as the covariance is."""
        return math.ldexp(*self._power_sum(k))

    def _standardised_moment(self, k: int) -> float:
        """Return ``E[(X - mean)**k] / sigma**k``, divided before the exponents are applied."""
        float_root, int_half = self._spread()
        if float_root == 0.0:
            raise ValueError("the variance is zero, so the standardised moment is undefined")
        float_sum, int_exponent = self._power_sum(k)
        return math.ldexp(float_sum / float_root**k, int_exponent - k * int_half)

    def _spread(self) -> tuple[float, int]:
        """Return ``(root, exponent)`` with ``sigma = root * 2**exponent``."""
        float_sum, int_exponent = self._power_sum(2)
        int_parity = int_exponent % 2
        return math.sqrt(math.ldexp(float_sum, int_parity)), (int_exponent - int_parity) // 2

    def _power_sum(self, k: int) -> tuple[float, int]:
        """Return ``(value, exponent)`` with ``E[(X - mean)**k] = value * 2**exponent``.

        The mean is not subtracted as one rounded ``float``: at points ``1e16`` and
        ``1e16 + 2`` it would double the variance.
        """
        arr_point, arr_mass = self._point_arrays()
        arr_deviation, int_unit = _deviations(arr_point, arr_mass=arr_mass)
        float_sum, int_exponent = _sum_of_powers(arr_deviation, arr_mass=arr_mass, int_order=k)
        return float_sum / self._float_total, int_exponent + k * int_unit

    def _average(self, arr_value: NDArray[np.float64], *, arr_mass: NDArray[np.float64]) -> float:
        """Return ``sum(v * p)`` over the total mass."""
        float_sum, int_exponent = _sum_of_powers(arr_value, arr_mass=arr_mass, int_order=1)
        return math.ldexp(float_sum / self._float_total, int_exponent)

    def _point_arrays(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the points and their masses as arrays."""
        return (
            np.array(list(self._dict_mass), dtype=np.float64),
            np.array(list(self._dict_mass.values()), dtype=np.float64),
        )

    def _sorted_points(self, *, str_method: str) -> list[float]:  # noqa: ARG002
        """Return the sorted points; the joint law validated them and their masses."""
        return sorted(self._dict_mass)
