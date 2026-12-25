"""The joint law of two discrete variables, given by a table of probabilities."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.probability_checks import FLOAT_MAX_EXCESS_MASS
from puremaths._internal.utils.typing import TypeChecker, type_checker
from puremaths.probability.interface import FiniteDiscreteDistribution
from puremaths.probability.multivariate._tabulated_law import _TabulatedLaw


__all__ = ["JointDiscreteDistribution"]


_FLOAT_SUMMABLE_BELOW = 2.0


@type_checker
def _check_points(arr_point: NDArray[np.float64], *, str_name: str) -> None:
    """Raise ``ValueError`` unless the points are a vector of distinct finite numbers."""
    bool_vector = arr_point.ndim == 1 and arr_point.size > 0 and np.isfinite(arr_point).all()
    if not (bool_vector and np.unique(arr_point).size == arr_point.size):
        raise ValueError(f"{str_name} must be a non-empty vector of distinct finite numbers")


@type_checker
def _check_shape(arr_pmf: NDArray[np.float64], *, tuple_shape: tuple[int, int]) -> None:
    """Raise ``ValueError`` unless the table has one row per x point and one column per y point."""
    if arr_pmf.shape != tuple_shape:
        raise ValueError(f"array_pmf must have shape {tuple_shape}, got {arr_pmf.shape}")


@type_checker
def _check_cells(arr_pmf: NDArray[np.float64]) -> None:
    """Raise ``ValueError`` when a cell cannot be a probability."""
    if not (np.isfinite(arr_pmf).all() and (arr_pmf >= 0.0).all()):
        raise ValueError("array_pmf must hold finite and non-negative probabilities")


@type_checker
def _check_total(arr_pmf: NDArray[np.float64]) -> None:
    """Raise ``ValueError`` when the table does not total 1; it is never renormalised."""
    float_largest = float(np.max(arr_pmf))
    float_total = (
        math.fsum(arr_pmf.ravel().tolist())
        if float_largest < _FLOAT_SUMMABLE_BELOW
        else float_largest
    )
    if not abs(float_total - 1.0) <= FLOAT_MAX_EXCESS_MASS:
        raise ValueError(f"array_pmf must total 1 within {FLOAT_MAX_EXCESS_MASS}: {float_total}")


@type_checker
def _check_finite_result(arr_value: NDArray[np.float64]) -> None:
    """Raise ``OverflowError`` when the points are too far apart for ``float64``."""
    if not np.isfinite(arr_value).all():
        raise OverflowError("the points are too far apart for their products to fit in float64")


@type_checker
def _position(arr_point: NDArray[np.float64], *, float_value: float, str_name: str) -> int:
    """Return the index of ``float_value`` among the points, refusing any other value."""
    arr_index = np.flatnonzero(arr_point == float_value)
    if arr_index.size == 0:
        raise ValueError(f"{str_name} must be one of the points, got {float_value}")
    return int(arr_index[0])


@type_checker
def _conditional(list_point: list[float], *, list_mass: list[float]) -> _TabulatedLaw:
    """Return the law of the masses divided by their total, refusing a zero total."""
    float_total = math.fsum(list_mass)
    if float_total == 0.0:
        raise ValueError("cannot condition on a value of probability zero")
    return _TabulatedLaw(list_point, list_mass=[float_p / float_total for float_p in list_mass])


@type_checker
def _deviations(
    arr_point: NDArray[np.float64], *, arr_mass: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return each point minus the mean, measured from the heaviest point.

    Shifting first keeps the digits of points that share a large offset, and makes the
    deviations exactly zero when all the mass sits on one point.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        arr_shift = arr_point - arr_point[np.argmax(arr_mass)]
        arr_weighted = arr_shift[arr_mass > 0.0] * arr_mass[arr_mass > 0.0]
    _check_finite_result(arr_weighted)
    float_centre = math.fsum(arr_weighted.tolist()) / math.fsum(arr_mass.tolist())
    with np.errstate(over="ignore", invalid="ignore"):
        return arr_shift - float_centre


@type_checker
def _unit_scale(arr_deviation: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the deviations over the largest one, refusing a zero variance."""
    float_scale = float(np.max(np.abs(arr_deviation)))
    if float_scale == 0.0:
        raise ValueError("the variance is zero, so the correlation is undefined")
    return arr_deviation / float_scale


@type_checker
def _unit_norm(arr_vector: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the vector over its Euclidean norm, scaled first so no square underflows."""
    arr_scaled = _unit_scale(arr_vector)
    return arr_scaled / math.sqrt(math.fsum((arr_scaled**2).tolist()))


@type_checker
def _cell_products(
    arr_mass: NDArray[np.float64],
    *,
    arr_x: NDArray[np.float64],
    arr_y: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return ``mass * x * y``, with no under- or overflow before the three are multiplied.

    Mantissas are multiplied and exponents added, so a tiny mass times a tiny deviation is
    not lost before a large one brings the term back into range.
    """
    arr_mantissa, arr_exponent = np.frexp(np.stack([arr_mass, arr_x, arr_y]))
    with np.errstate(over="ignore", invalid="ignore"):
        return np.ldexp(np.prod(arr_mantissa, axis=0), np.sum(arr_exponent, axis=0))


class JointDiscreteDistribution(metaclass=TypeChecker):
    """The joint law of two discrete variables ``X`` and ``Y`` on finitely many points.

    ``array_pmf[i][j]`` is ``P(X = array_x_points[i], Y = array_y_points[j])``, the book's
    double-entry table [1]_. The inputs are copied, and nothing is ever renormalised.

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 3.
    """

    def __init__(
        self, array_pmf: ArrayLike, *, array_x_points: ArrayLike, array_y_points: ArrayLike
    ) -> None:
        """Validate and store the table and the points of each variable.

        Parameters
        ----------
        array_pmf : ArrayLike
            The probabilities, one row per point of ``X`` and one column per point of ``Y``.
        array_x_points : ArrayLike
            The points of ``X``, distinct and finite, in the order of the rows.
        array_y_points : ArrayLike
            The points of ``Y``, distinct and finite, in the order of the columns.

        Raises
        ------
        TypeError
            If an input is a ``dict`` or ``set``, or holds complex values.
        ValueError
            If the points are not a non-empty vector of distinct finite numbers, the table's
            shape does not match them, a cell is negative or not finite, or the cells do not
            total 1 within ``1e-6``.
        """
        self._arr_x = np.array(as_float_array(array_x_points))
        self._arr_y = np.array(as_float_array(array_y_points))
        self._arr_pmf = np.array(as_float_array(array_pmf))
        _check_points(self._arr_x, str_name="array_x_points")
        _check_points(self._arr_y, str_name="array_y_points")
        _check_shape(self._arr_pmf, tuple_shape=(self._arr_x.size, self._arr_y.size))
        _check_cells(self._arr_pmf)
        _check_total(self._arr_pmf)
        self._list_mass_x = [math.fsum(list_row) for list_row in self._arr_pmf.tolist()]
        self._list_mass_y = [math.fsum(list_column) for list_column in self._arr_pmf.T.tolist()]

    def marginal_x(self) -> FiniteDiscreteDistribution:
        """Return the law of ``X``: the row totals of the table.

        The masses are kept as they are; the moments divide by their total.

        Returns
        -------
        FiniteDiscreteDistribution
            The law with the points of ``X``.
        """
        return _TabulatedLaw(self._arr_x.tolist(), list_mass=self._list_mass_x)

    def marginal_y(self) -> FiniteDiscreteDistribution:
        """Return the law of ``Y``: the column totals of the table.

        The masses are kept as they are; the moments divide by their total.

        Returns
        -------
        FiniteDiscreteDistribution
            The law with the points of ``Y``.
        """
        return _TabulatedLaw(self._arr_y.tolist(), list_mass=self._list_mass_y)

    def conditional_x(self, float_y: float) -> FiniteDiscreteDistribution:
        """Return the law of ``X`` given ``Y = float_y``.

        Parameters
        ----------
        float_y : float
            A point of ``Y``, matched exactly.

        Returns
        -------
        FiniteDiscreteDistribution
            The column of ``float_y`` divided by its total.

        Raises
        ------
        ValueError
            If ``float_y`` is not a point of ``Y``, or has probability zero.
        """
        int_column = _position(self._arr_y, float_value=float_y, str_name="float_y")
        return _conditional(self._arr_x.tolist(), list_mass=self._arr_pmf[:, int_column].tolist())

    def conditional_y(self, float_x: float) -> FiniteDiscreteDistribution:
        """Return the law of ``Y`` given ``X = float_x``.

        Parameters
        ----------
        float_x : float
            A point of ``X``, matched exactly.

        Returns
        -------
        FiniteDiscreteDistribution
            The row of ``float_x`` divided by its total.

        Raises
        ------
        ValueError
            If ``float_x`` is not a point of ``X``, or has probability zero.
        """
        int_row = _position(self._arr_x, float_value=float_x, str_name="float_x")
        return _conditional(self._arr_y.tolist(), list_mass=self._arr_pmf[int_row].tolist())

    def is_independent(self, *, float_tolerance: float = 1e-9) -> bool:
        """Return whether ``p(x, y) = p(x) p(y)`` in every cell.

        Parameters
        ----------
        float_tolerance : float, optional
            Largest accepted difference relative to the larger of the two sides. It is relative
            so that a cell of probability ``1e-30`` is judged like one of ``0.3``. A table
            typed with rounded probabilities needs a larger value. The default is ``1e-9``.

        Returns
        -------
        bool
            ``True`` when every cell passes the comparison. Below a tolerance of 1, a zero cell
            whose row and column both carry mass never passes, however small their product.

        Raises
        ------
        ValueError
            If ``float_tolerance`` is negative or NaN.
        """
        if not float_tolerance >= 0.0:
            raise ValueError(f"float_tolerance must be non-negative, got {float_tolerance}")
        float_total = math.fsum(self._list_mass_x)
        return all(
            (float_cell > 0.0 or float_column == 0.0 or float_tolerance >= 1.0)
            and math.isclose(
                float_cell / float_row, float_column / float_total, rel_tol=float_tolerance
            )
            for list_cell, float_row in zip(self._arr_pmf.tolist(), self._list_mass_x, strict=True)
            if float_row > 0.0
            for float_cell, float_column in zip(list_cell, self._list_mass_y, strict=True)
        )

    def covariance(self) -> float:
        """Return ``sum((x - mean_x) (y - mean_y) p(x, y))`` over the total of the table.

        Dividing by the total matches the marginal variances, so the covariance of a variable
        with itself is its variance.

        Returns
        -------
        float
            The covariance, in the units of ``X`` times those of ``Y``.

        Raises
        ------
        OverflowError
            If the points are too far apart for the products to fit in ``float64``.
        """
        arr_mass, arr_x, arr_y = self._massed_deviations()
        arr_term = _cell_products(arr_mass, arr_x=arr_x, arr_y=arr_y)
        _check_finite_result(arr_term)
        return math.fsum(arr_term.tolist()) / math.fsum(arr_mass.tolist())

    def correlation(self) -> float:
        """Return the covariance over the product of the standard deviations, in ``[-1, 1]``.

        Returns
        -------
        float
            The Pearson correlation of the pair.

        Raises
        ------
        ValueError
            If ``X`` or ``Y`` puts all its mass on one point.
        OverflowError
            If the points are too far apart for their differences to fit in ``float64``.
        """
        arr_mass, arr_x, arr_y = self._massed_deviations()
        _check_finite_result(np.concatenate([arr_x, arr_y]))
        arr_root = np.sqrt(arr_mass)
        arr_x = _unit_norm(arr_root * _unit_scale(arr_x))
        arr_y = _unit_norm(arr_root * _unit_scale(arr_y))
        return max(-1.0, min(1.0, math.fsum((arr_x * arr_y).tolist())))

    def _massed_deviations(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return the mass and both deviations of every cell that carries probability."""
        arr_row, arr_column = np.nonzero(self._arr_pmf)
        arr_x = _deviations(self._arr_x, arr_mass=np.array(self._list_mass_x))
        arr_y = _deviations(self._arr_y, arr_mass=np.array(self._list_mass_y))
        return self._arr_pmf[arr_row, arr_column], arr_x[arr_row], arr_y[arr_column]
