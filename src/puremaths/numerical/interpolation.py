"""Interpolation of tabulated data: linear, nearest, Lagrange, Newton and cubic spline.

Every function takes the abscissae and the ordinates (never a "curve") and returns the
interpolant evaluated at the requested points. Binary64 floats are used on purpose: the results
are approximations, so ``Decimal`` would only add digits to an approximate value.
"""

from typing import Literal

import numpy as np

from puremaths._internal.utils.arrays import as_float_array


Extrapolation = Literal["raise", "clamp", "extrapolate"]
Boundary = Literal["natural", "clamped"]


def _validate_knots(
    arr_x: np.ndarray | list[float],
    arr_y: np.ndarray | list[float],
    bool_sorted: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the knots as float arrays, failing on malformed input.

    Parameters
    ----------
    arr_x : np.ndarray | list[float]
        Abscissae.
    arr_y : np.ndarray | list[float]
        Ordinates, one per abscissa.
    bool_sorted : bool
        When True the abscissae must be strictly increasing; otherwise they only need to be
        distinct.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The abscissae and the ordinates as 1-D float arrays.

    Raises
    ------
    ValueError
        If the arrays are not 1-D of the same length with at least two knots, or if the
        abscissae are not strictly increasing (or not distinct).
    """
    arr_x = as_float_array(arr_x)
    arr_y = as_float_array(arr_y)
    if arr_x.ndim != 1 or arr_x.shape != arr_y.shape:
        raise ValueError("arr_x and arr_y must be 1-D arrays of the same length")
    if arr_x.size < 2:
        raise ValueError("at least two knots are required")
    if bool_sorted and np.any(np.diff(arr_x) <= 0.0):
        raise ValueError("arr_x must be strictly increasing")
    if not bool_sorted and np.unique(arr_x).size != arr_x.size:
        raise ValueError("arr_x must hold distinct values")
    return arr_x, arr_y


def _apply_extrapolation(
    arr_x: np.ndarray, arr_x_new: np.ndarray, str_extrapolation: str
) -> np.ndarray:
    """Apply the extrapolation policy to the query points.

    Parameters
    ----------
    arr_x : np.ndarray
        Sorted knot abscissae.
    arr_x_new : np.ndarray
        Query points.
    str_extrapolation : str
        ``"raise"``, ``"clamp"`` (hold the end value) or ``"extrapolate"`` (leave untouched).

    Returns
    -------
    np.ndarray
        The query points, clipped to the knot range when the policy is ``"clamp"``.

    Raises
    ------
    ValueError
        If the policy is unknown, or is ``"raise"`` and a point lies outside the knot range.
    """
    if str_extrapolation not in ("raise", "clamp", "extrapolate"):
        raise ValueError(f"unknown extrapolation policy: {str_extrapolation!r}")
    bool_outside = bool(np.any((arr_x_new < arr_x[0]) | (arr_x_new > arr_x[-1])))
    if str_extrapolation == "raise" and bool_outside:
        raise ValueError("query point outside the knot range; choose an extrapolation policy")
    if str_extrapolation == "clamp":
        return np.clip(arr_x_new, arr_x[0], arr_x[-1])
    return arr_x_new


def _segment_index(arr_x: np.ndarray, arr_x_new: np.ndarray) -> np.ndarray:
    """Return, for each query point, the index of the knot interval that contains it."""
    return np.clip(np.searchsorted(arr_x, arr_x_new, side="right") - 1, 0, arr_x.size - 2)


def linear_interpolation(
    arr_x: np.ndarray | list[float],
    arr_y: np.ndarray | list[float],
    arr_x_new: np.ndarray | list[float] | float,
    str_extrapolation: Extrapolation = "raise",
) -> np.ndarray:
    """Interpolate piecewise linearly between consecutive knots.

    Cost is O(m log n) for m query points over n knots.

    Parameters
    ----------
    arr_x : np.ndarray | list[float]
        Strictly increasing abscissae.
    arr_y : np.ndarray | list[float]
        Ordinates, one per abscissa.
    arr_x_new : np.ndarray | list[float] | float
        Query points.
    str_extrapolation : Extrapolation
        ``"raise"`` (default) fails outside the knot range, ``"clamp"`` holds the end ordinate
        and ``"extrapolate"`` extends the first or last segment.

    Returns
    -------
    np.ndarray
        Interpolated values, shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed knots, an unknown policy, or an out-of-range point under ``"raise"``.
    """
    arr_x, arr_y = _validate_knots(arr_x, arr_y)
    arr_q = _apply_extrapolation(arr_x, as_float_array(arr_x_new), str_extrapolation)
    arr_i = _segment_index(arr_x, arr_q)
    arr_t = (arr_q - arr_x[arr_i]) / (arr_x[arr_i + 1] - arr_x[arr_i])
    return arr_y[arr_i] + arr_t * (arr_y[arr_i + 1] - arr_y[arr_i])


def nearest_interpolation(
    arr_x: np.ndarray | list[float],
    arr_y: np.ndarray | list[float],
    arr_x_new: np.ndarray | list[float] | float,
    str_extrapolation: Extrapolation = "raise",
) -> np.ndarray:
    """Return the ordinate of the nearest knot; a tie goes to the lower knot.

    Parameters
    ----------
    arr_x : np.ndarray | list[float]
        Strictly increasing abscissae.
    arr_y : np.ndarray | list[float]
        Ordinates, one per abscissa.
    arr_x_new : np.ndarray | list[float] | float
        Query points.
    str_extrapolation : Extrapolation
        ``"raise"`` (default) fails outside the knot range; ``"clamp"`` and ``"extrapolate"``
        both return the end ordinate, which is the nearest knot.

    Returns
    -------
    np.ndarray
        Ordinates of the nearest knots, shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed knots, an unknown policy, or an out-of-range point under ``"raise"``.
    """
    arr_x, arr_y = _validate_knots(arr_x, arr_y)
    arr_q = _apply_extrapolation(arr_x, as_float_array(arr_x_new), str_extrapolation)
    arr_i = _segment_index(arr_x, arr_q)
    arr_upper = (arr_q - arr_x[arr_i]) > (arr_x[arr_i + 1] - arr_q)
    return arr_y[arr_i + arr_upper.astype(int)]


def lagrange_interpolation(
    arr_x: np.ndarray | list[float],
    arr_y: np.ndarray | list[float],
    arr_x_new: np.ndarray | list[float] | float,
) -> np.ndarray:
    """Evaluate the unique polynomial of degree n-1 through n knots, in Lagrange form.

    Cost is O(m n^2) for m query points. Runge phenomenon: on equispaced knots the error of
    a high-degree interpolant can grow without bound near the ends of the interval (the
    classic case is ``1 / (1 + 25 x^2)`` on [-1, 1]). Keep the degree low, use Chebyshev
    knots, or prefer ``cubic_spline``. The query points are not restricted to the knot range,
    but extrapolating a polynomial is unreliable.

    Parameters
    ----------
    arr_x : np.ndarray | list[float]
        Distinct abscissae, in any order.
    arr_y : np.ndarray | list[float]
        Ordinates, one per abscissa.
    arr_x_new : np.ndarray | list[float] | float
        Query points.

    Returns
    -------
    np.ndarray
        Polynomial values, shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed knots.
    """
    arr_x, arr_y = _validate_knots(arr_x, arr_y, bool_sorted=False)
    arr_q = as_float_array(arr_x_new)
    arr_diff = arr_q.reshape(-1, 1) - arr_x.reshape(1, -1)
    arr_total = np.zeros(arr_q.size)
    for int_j in range(arr_x.size):
        arr_basis = np.prod(np.delete(arr_diff, int_j, axis=1), axis=1)
        arr_total += arr_y[int_j] * arr_basis / np.prod(arr_x[int_j] - np.delete(arr_x, int_j))
    return arr_total.reshape(arr_q.shape)


def newton_divided_differences(
    arr_x: np.ndarray | list[float], arr_y: np.ndarray | list[float]
) -> np.ndarray:
    """Return the Newton coefficients ``f[x0], f[x0,x1], ..., f[x0,...,xn-1]``.

    Cost is O(n^2). The coefficients depend on the order of the knots, not on the query.

    Parameters
    ----------
    arr_x : np.ndarray | list[float]
        Distinct abscissae.
    arr_y : np.ndarray | list[float]
        Ordinates, one per abscissa.

    Returns
    -------
    np.ndarray
        The divided-difference coefficients, one per knot.

    Raises
    ------
    ValueError
        On malformed knots.
    """
    arr_x, arr_y = _validate_knots(arr_x, arr_y, bool_sorted=False)
    arr_coef = arr_y.copy()
    for int_j in range(1, arr_x.size):
        arr_coef[int_j:] = (arr_coef[int_j:] - arr_coef[int_j - 1 : -1]) / (
            arr_x[int_j:] - arr_x[:-int_j]
        )
    return arr_coef


def newton_interpolation(
    arr_x: np.ndarray | list[float],
    arr_y: np.ndarray | list[float],
    arr_x_new: np.ndarray | list[float] | float,
) -> np.ndarray:
    """Evaluate the Newton form of the interpolating polynomial by nested multiplication.

    Same polynomial as ``lagrange_interpolation`` (and the same Runge-phenomenon caveat), but
    the O(n^2) coefficient pass is done once and each query then costs O(n).

    Parameters
    ----------
    arr_x : np.ndarray | list[float]
        Distinct abscissae.
    arr_y : np.ndarray | list[float]
        Ordinates, one per abscissa.
    arr_x_new : np.ndarray | list[float] | float
        Query points.

    Returns
    -------
    np.ndarray
        Polynomial values, shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed knots.
    """
    arr_coef = newton_divided_differences(arr_x, arr_y)
    arr_x = as_float_array(arr_x)
    arr_q = as_float_array(arr_x_new)
    arr_value = np.full(arr_q.shape, arr_coef[-1])
    for int_k in range(arr_x.size - 2, -1, -1):
        arr_value = arr_value * (arr_q - arr_x[int_k]) + arr_coef[int_k]
    return arr_value


def _solve_tridiagonal(
    arr_lower: np.ndarray, arr_diag: np.ndarray, arr_upper: np.ndarray, arr_rhs: np.ndarray
) -> np.ndarray:
    """Solve a tridiagonal system with the Thomas algorithm in O(n).

    No pivoting is done: the spline systems are strictly diagonally dominant, so it is stable.

    Parameters
    ----------
    arr_lower : np.ndarray
        Sub-diagonal, length n-1.
    arr_diag : np.ndarray
        Diagonal, length n.
    arr_upper : np.ndarray
        Super-diagonal, length n-1.
    arr_rhs : np.ndarray
        Right-hand side, length n.

    Returns
    -------
    np.ndarray
        The solution, length n.
    """
    int_n = arr_diag.size
    arr_c = np.zeros(int_n - 1)
    arr_d = np.zeros(int_n)
    arr_c[0] = arr_upper[0] / arr_diag[0]
    arr_d[0] = arr_rhs[0] / arr_diag[0]
    for int_i in range(1, int_n):
        float_den = arr_diag[int_i] - arr_lower[int_i - 1] * arr_c[int_i - 1]
        if int_i < int_n - 1:
            arr_c[int_i] = arr_upper[int_i] / float_den
        arr_d[int_i] = (arr_rhs[int_i] - arr_lower[int_i - 1] * arr_d[int_i - 1]) / float_den
    arr_sol = arr_d.copy()
    for int_i in range(int_n - 2, -1, -1):
        arr_sol[int_i] = arr_d[int_i] - arr_c[int_i] * arr_sol[int_i + 1]
    return arr_sol


def _spline_second_derivatives(
    arr_x: np.ndarray,
    arr_y: np.ndarray,
    str_boundary: str,
    float_slope_start: float,
    float_slope_end: float,
) -> np.ndarray:
    """Return the spline's second derivatives at the knots (the "moments")."""
    arr_h = np.diff(arr_x)
    arr_slope = np.diff(arr_y) / arr_h
    arr_diag = np.ones(arr_x.size)
    arr_upper = np.zeros(arr_x.size - 1)
    arr_lower = np.zeros(arr_x.size - 1)
    arr_rhs = np.zeros(arr_x.size)
    arr_diag[1:-1] = 2.0 * (arr_h[:-1] + arr_h[1:])
    arr_upper[1:] = arr_h[1:]
    arr_lower[:-1] = arr_h[:-1]
    arr_rhs[1:-1] = 6.0 * (arr_slope[1:] - arr_slope[:-1])
    if str_boundary == "clamped":
        arr_diag[0], arr_upper[0] = 2.0 * arr_h[0], arr_h[0]
        arr_rhs[0] = 6.0 * (arr_slope[0] - float_slope_start)
        arr_diag[-1], arr_lower[-1] = 2.0 * arr_h[-1], arr_h[-1]
        arr_rhs[-1] = 6.0 * (float_slope_end - arr_slope[-1])
    return _solve_tridiagonal(arr_lower, arr_diag, arr_upper, arr_rhs)


def cubic_spline(
    arr_x: np.ndarray | list[float],
    arr_y: np.ndarray | list[float],
    arr_x_new: np.ndarray | list[float] | float,
    str_boundary: Boundary = "natural",
    float_slope_start: float = 0.0,
    float_slope_end: float = 0.0,
    int_derivative: int = 0,
    str_extrapolation: Extrapolation = "raise",
) -> np.ndarray:
    """Evaluate the cubic spline through the knots, or one of its derivatives.

    The spline is C2 at the knots. The second derivatives at the knots solve a tridiagonal
    system, handled by the Thomas algorithm: O(n) to build, O(m log n) to evaluate m points.

    Parameters
    ----------
    arr_x : np.ndarray | list[float]
        Strictly increasing abscissae.
    arr_y : np.ndarray | list[float]
        Ordinates, one per abscissa.
    arr_x_new : np.ndarray | list[float] | float
        Query points.
    str_boundary : Boundary
        ``"natural"`` (default) sets the second derivative to zero at both ends; ``"clamped"``
        prescribes the first derivative there.
    float_slope_start : float
        First derivative at ``arr_x[0]``; used only when ``str_boundary`` is ``"clamped"``.
    float_slope_end : float
        First derivative at ``arr_x[-1]``; used only when ``str_boundary`` is ``"clamped"``.
    int_derivative : int
        Order of the derivative to evaluate: 0 (value), 1 or 2.
    str_extrapolation : Extrapolation
        ``"raise"`` (default) fails outside the knot range, ``"clamp"`` evaluates at the
        nearest end knot and ``"extrapolate"`` continues the first or last cubic piece.

    Returns
    -------
    np.ndarray
        Spline values (or derivatives), shaped like ``arr_x_new``.

    Raises
    ------
    ValueError
        On malformed knots, an unknown boundary, policy or derivative order, or an
        out-of-range point under ``"raise"``.
    """
    arr_x, arr_y = _validate_knots(arr_x, arr_y)
    if str_boundary not in ("natural", "clamped"):
        raise ValueError(f"unknown boundary condition: {str_boundary!r}")
    if int_derivative not in (0, 1, 2):
        raise ValueError("int_derivative must be 0, 1 or 2")
    arr_q = _apply_extrapolation(arr_x, as_float_array(arr_x_new), str_extrapolation)
    arr_m = _spline_second_derivatives(
        arr_x, arr_y, str_boundary, float_slope_start, float_slope_end
    )
    arr_i = _segment_index(arr_x, arr_q)
    arr_h = arr_x[arr_i + 1] - arr_x[arr_i]
    arr_a = (arr_x[arr_i + 1] - arr_q) / arr_h
    arr_b = (arr_q - arr_x[arr_i]) / arr_h
    arr_m0, arr_m1 = arr_m[arr_i], arr_m[arr_i + 1]
    if int_derivative == 2:
        return arr_a * arr_m0 + arr_b * arr_m1
    if int_derivative == 1:
        arr_slope = (arr_y[arr_i + 1] - arr_y[arr_i]) / arr_h
        return (
            arr_slope
            - (3.0 * arr_a**2 - 1.0) / 6.0 * arr_h * arr_m0
            + (3.0 * arr_b**2 - 1.0) / 6.0 * arr_h * arr_m1
        )
    return (
        arr_a * arr_y[arr_i]
        + arr_b * arr_y[arr_i + 1]
        + ((arr_a**3 - arr_a) * arr_m0 + (arr_b**3 - arr_b) * arr_m1) * arr_h**2 / 6.0
    )
