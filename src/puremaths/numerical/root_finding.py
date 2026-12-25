"""Root finding: bisection, Newton-Raphson, secant, Brent and multivariate Newton.

Every scalar solver returns a ``RootResult`` carrying the root, the iteration count and a
convergence flag. Bracketing solvers raise ``ValueError`` when the interval has no sign
change. ``newton_system`` replaces ``scipy.optimize.fsolve`` for square systems.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import math
import sys
from typing import NamedTuple, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import TypeChecker, type_checker


State = TypeVar("State")

FLOAT_DEFAULT_TOL = 1e-12
INT_DEFAULT_MAX_ITER = 200
FLOAT_DIFFERENCE_STEP = 6e-6
FLOAT_DIFFERENCE_NOISE = math.sqrt(sys.float_info.epsilon)
FLOAT_QUARTER = 0.25
INT_ULP_FACTOR = 4
INT_NOISE_FACTOR = 64
FLOAT_LANDING_RATIO = 0.01


@dataclass(frozen=True)
class RootResult(metaclass=TypeChecker):
    """Outcome of a scalar root search.

    Attributes
    ----------
    root : float
        The best estimate of the root.
    iterations : int
        Number of iterations performed.
    converged : bool
        ``True`` when the stopping tolerance was met within ``max_iter``.
    """

    root: float
    iterations: int
    converged: bool


@dataclass(frozen=True, eq=False)
class VectorRootResult(metaclass=TypeChecker):
    """Outcome of a multivariate root search.

    Attributes
    ----------
    root : NDArray[np.float64]
        The best estimate of the root vector.
    iterations : int
        Number of iterations performed.
    converged : bool
        ``True`` when the stopping tolerance was met within ``max_iter``.
    """

    root: NDArray[np.float64]
    iterations: int
    converged: bool


@type_checker
def _check_options(*, tol: float, max_iter: int) -> None:
    """Reject a tolerance that is not positive and finite, or an empty iteration budget."""
    if not 0 < tol < math.inf or max_iter < 1:
        raise ValueError(
            f"tol must be positive and finite and max_iter at least 1, got {tol}, {max_iter}"
        )


@type_checker
def _slack(tol: float, *, x: float) -> float:
    """Return ``tol`` widened by a few ulps of ``x``, so a large root can still converge."""
    if not math.isfinite(x):
        return tol
    return tol + INT_ULP_FACTOR * sys.float_info.epsilon * abs(x)


@type_checker
def _midpoint(low: float, *, high: float) -> float:
    """Return the midpoint without forming ``low + high``, which can overflow."""
    return 0.5 * low + 0.5 * high


@type_checker
def _require_number(value: float, *, x: float) -> float:
    """Return ``value``, the function at ``x``, raising when it is NaN and so has no sign."""
    if math.isnan(value):
        raise ValueError(f"func({x}) is NaN; a bracketing solver needs its sign")
    return value


@type_checker
def _reject_nan(func: Callable[[float], float]) -> Callable[[float], float]:
    """Wrap ``func`` so a NaN value raises instead of being read as a negative sign."""
    return lambda x: _require_number(func(x), x=x)


@type_checker
def _ordered_bounds(low: float, *, high: float) -> tuple[float, float]:
    """Return the two ends in increasing order, raising when either is not finite."""
    float_low, float_high = sorted((float(low), float(high)))
    if not (math.isfinite(float_low) and math.isfinite(float_high)):
        raise ValueError(f"bracket ends must be finite, got {low}, {high}")
    return float_low, float_high


@type_checker
def _check_bracket(*, f_low: float, f_high: float) -> None:
    """Raise when the end values share a strict sign, so no root is guaranteed inside."""
    if f_low != 0 and f_high != 0 and (f_low > 0) == (f_high > 0):
        raise ValueError(f"no sign change on the bracket: f(low)={f_low}, f(high)={f_high}")


@type_checker
def _drive(
    step: Callable[[State], State],
    *,
    converged: Callable[[State], bool],
    state: State,
    max_iter: int,
) -> tuple[State, int, bool]:
    """Apply ``step`` until ``converged`` holds or ``max_iter`` steps were taken."""
    int_count = 0
    while int_count < max_iter and not converged(state):
        state = step(state)
        int_count += 1
    return state, int_count, bool(converged(state))


class _Bracket(NamedTuple):
    low: float
    high: float
    f_low: float
    f_high: float


@type_checker
def _bisect_step(func: Callable[[float], float], *, bracket: _Bracket) -> _Bracket:
    """Halve the bracket, keeping the half that holds the sign change."""
    float_mid = _midpoint(bracket.low, high=bracket.high)
    float_f_mid = func(float_mid)
    if (bracket.f_low > 0) == (float_f_mid > 0):
        return _Bracket(float_mid, bracket.high, float_f_mid, bracket.f_high)
    return _Bracket(bracket.low, float_mid, bracket.f_low, float_f_mid)


@type_checker
def _bisect_done(bracket: _Bracket, *, tol: float) -> bool:
    """Stop at a half-width within ``tol`` or an exact root at an end."""
    float_half = 0.5 * bracket.high - 0.5 * bracket.low
    float_mid = _midpoint(bracket.low, high=bracket.high)
    return float_half <= _slack(tol, x=float_mid) or 0.0 in {bracket.f_low, bracket.f_high}


@type_checker
def _bisect_root(bracket: _Bracket) -> float:
    """Return an exact end root when there is one, otherwise the midpoint."""
    float_mid = _midpoint(bracket.low, high=bracket.high)
    return (
        bracket.low if bracket.f_low == 0 else bracket.high if bracket.f_high == 0 else float_mid
    )


@type_checker
def bisection(
    func: Callable[[float], float],
    *,
    low: float,
    high: float,
    tol: float = FLOAT_DEFAULT_TOL,
    max_iter: int = INT_DEFAULT_MAX_ITER,
) -> RootResult:
    """Find a root of ``func`` on ``[low, high]`` by interval halving.

    The iterate never leaves the bracket. Linear convergence: one bit of the root per
    iteration, so about ``log2((high - low) / tol)`` evaluations; O(1) memory.

    Parameters
    ----------
    func : Callable[[float], float]
        Continuous function.
    low : float
        One end of the bracket.
    high : float
        The other end; the order of the two ends does not matter.
    tol : float
        Stop when the bracket half-width is at most
        ``tol + 4 * sys.float_info.epsilon * abs(x)``, ``x`` being the midpoint.
    max_iter : int
        Iteration budget.

    Returns
    -------
    RootResult
        Root, iteration count and convergence flag.

    Raises
    ------
    ValueError
        If ``func(low)`` and ``func(high)`` share a strict sign, ``func`` returns NaN, an
        end is not finite, ``tol`` is not positive and finite, or ``max_iter`` is below 1.
    Exception
        Whatever the caller's function raises propagates unchanged.

    Notes
    -----
    The interval-halving scheme is described in [1]_.

    References
    ----------
    .. [1] PRESS, W. H.; TEUKOLSKY, S. A.; VETTERLING, W. T.; FLANNERY, B. P.
       *Numerical Recipes: The Art of Scientific Computing*. 3rd ed. Cambridge:
       Cambridge University Press, 2007. ISBN 978-0-521-88068-8. Chap. 9.
    """
    _check_options(tol=tol, max_iter=max_iter)
    float_low, float_high = _ordered_bounds(low, high=high)
    func = _reject_nan(func)
    float_f_low, float_f_high = func(float_low), func(float_high)
    _check_bracket(f_low=float_f_low, f_high=float_f_high)
    bracket, int_iter, bool_ok = _drive(
        lambda b: _bisect_step(func, bracket=b),
        converged=lambda b: _bisect_done(b, tol=tol),
        state=_Bracket(float_low, float_high, float_f_low, float_f_high),
        max_iter=max_iter,
    )
    return RootResult(_bisect_root(bracket), int_iter, bool_ok)


@type_checker
def _step_limit(tol: float, *, x: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Return the largest step that counts as small beside ``x``, never above ``tol`` plus ulps."""
    arr_size = np.abs(x)
    arr_limit = (
        tol * np.minimum(1.0, arr_size) + INT_ULP_FACTOR * sys.float_info.epsilon * arr_size
    )
    return np.asarray(arr_limit)


@type_checker
def _lands_on_zero(
    x: NDArray[np.float64] | float, *, step: NDArray[np.float64] | float, tol: float
) -> NDArray[np.bool_]:
    """Say where a step of at most ``tol`` left an iterate far smaller than the step itself.

    That is how an iteration arrives at a root at zero; on the way to a small non-zero root
    the iterate stays as large as the step or larger.
    """
    return np.asarray((np.asarray(step) <= tol) & (np.abs(x) <= FLOAT_LANDING_RATIO * step))


@type_checker
def _open_done(x: float, *, fx: float, step: float, tol: float, ceiling: float) -> bool:
    """Stop on an exact zero, a step small beside ``x``, or an arrival at a root at zero.

    The arrival also needs ``|fx|`` at most ``ceiling``, ``tol`` times the starting residual.
    """
    bool_finite = math.isfinite(x) and math.isfinite(fx)
    bool_small = step <= _step_limit(tol, x=x) or (
        abs(fx) <= ceiling and _lands_on_zero(x, step=step, tol=tol)
    )
    return bool(bool_finite and (bool_small or fx == 0))


class _Point(NamedTuple):
    x: float
    fx: float
    step: float


@type_checker
def _sample_wide(
    rise_over: Callable[[float], ArrayLike], *, width: float, causes: list[Exception]
) -> NDArray[np.float64]:
    """Return the slope over ``width``, or NaN with the error added to ``causes``."""
    try:
        return np.asarray(rise_over(width), dtype=np.float64) / (2 * width)
    except (ValueError, ArithmeticError) as cls_error:
        causes.append(cls_error)
        return np.full((), np.nan)


@type_checker
def _central_quotient(
    rise_over: Callable[[float], ArrayLike],
    *,
    x: float,
    causes: list[Exception],
    scale: NDArray[np.float64] | float = 0.0,
) -> NDArray[np.float64]:
    """Divide the rise of a function across ``x`` by the run, with a step relative to ``x``.

    An entry whose rise is zero, or at most ``sqrt(eps) * scale``, is sampled again over
    ``6e-6 * max(1, |x|)``. That wider slope replaces a non-zero narrow one only when the two
    agree within the rounding noise of the narrow one, so a function that bends inside the
    wide step keeps its narrow slope.
    """
    float_h = FLOAT_DIFFERENCE_STEP * abs(x)
    arr_rise = np.asarray(rise_over(float_h), dtype=np.float64)
    arr_clear = np.abs(arr_rise) > FLOAT_DIFFERENCE_NOISE * scale
    if np.all(arr_clear):
        return arr_rise / (2 * float_h)
    float_wide = FLOAT_DIFFERENCE_STEP * max(1.0, abs(x))
    float_run = 2 * (float_h or float_wide)
    arr_narrow = arr_rise / float_run
    arr_wide = _sample_wide(rise_over, width=float_wide, causes=causes)
    arr_noise = INT_NOISE_FACTOR * sys.float_info.epsilon * scale / float_run
    arr_agrees = (arr_rise == 0) | (np.abs(arr_wide - arr_narrow) <= arr_noise)
    return np.where(~arr_clear & np.isfinite(arr_wide) & arr_agrees, arr_wide, arr_narrow)


@type_checker
def _explain_zero_slope(slope: float, *, x: float, causes: list[Exception]) -> float:
    """Return ``slope``, raising from the suppressed error when that error made it zero."""
    if slope == 0 and causes:
        raise ValueError(
            f"derivative or secant slope is {slope} at x={x}; the widened sample failed"
        ) from causes[-1]
    return slope


@type_checker
def _central_slope(func: Callable[[float], float]) -> Callable[[float], float]:
    """Return a central finite-difference derivative of ``func``."""

    def slope(x: float) -> float:
        list_causes: list[Exception] = []
        float_slope = float(
            _central_quotient(lambda h: func(x + h) - func(x - h), x=float(x), causes=list_causes)
        )
        return _explain_zero_slope(float_slope, x=x, causes=list_causes)

    return slope


@type_checker
def _require_slope(slope: float, *, x: float) -> None:
    """Raise on a zero or non-finite slope, none of which gives a usable step."""
    if slope == 0 or not math.isfinite(slope):
        raise ValueError(f"derivative or secant slope is {slope} at x={x}; cannot step")


@type_checker
def _newton_step(
    func: Callable[[float], float], *, slope: Callable[[float], float], point: _Point
) -> _Point:
    """Move to the zero of the tangent line at ``point``."""
    float_d = slope(point.x)
    _require_slope(float_d, x=point.x)
    float_x = point.x - point.fx / float_d
    return _Point(float_x, func(float_x), abs(float_x - point.x))


@type_checker
def newton_raphson(
    func: Callable[[float], float],
    *,
    x0: float,
    deriv: Callable[[float], float] | None = None,
    tol: float = FLOAT_DEFAULT_TOL,
    max_iter: int = INT_DEFAULT_MAX_ITER,
) -> RootResult:
    """Find a root of ``func`` from ``x0`` by Newton-Raphson.

    Quadratic convergence near a simple root, one function (and one derivative) evaluation
    per iteration; may diverge from a poor start. Without ``deriv`` the finite difference adds
    two evaluations of ``func`` per iteration, four when the step is widened. ``converged``
    says that the last step was small (or ``func`` exactly zero), not that ``func`` is near
    zero at the root.

    Parameters
    ----------
    func : Callable[[float], float]
        Differentiable function.
    x0 : float
        Starting point.
    deriv : Callable[[float], float] | None
        Analytic derivative; a central difference with step ``6e-6 * |x|`` is used when
        omitted, widened to ``6e-6 * max(1, |x|)`` when both samples are equal.
    tol : float
        Stop when ``func`` is exactly zero, when the step is at most
        ``tol * min(1, abs(x)) + 4 * sys.float_info.epsilon * abs(x)``, or, arriving at a
        root at zero, when it is at most ``tol``, ``abs(x)`` is at most a hundredth of it and
        ``abs(func(x))`` is at most ``tol`` times its starting value.
    max_iter : int
        Iteration budget.

    Returns
    -------
    RootResult
        Root, iteration count and convergence flag, which is ``False`` when ``func`` is not
        finite at the root.

    Raises
    ------
    ValueError
        If the derivative is zero, NaN or infinite at an iterate, ``tol`` is not positive and
        finite, or ``max_iter`` is below 1.
    Exception
        Whatever the caller's function raises propagates unchanged, except a ``ValueError``
        or ``ArithmeticError`` from the widened finite-difference sample (no ``deriv``),
        which leaves that derivative at zero; the ``ValueError`` then raised is chained to it.

    Notes
    -----
    The tangent-line iteration is described in [1]_.

    References
    ----------
    .. [1] PRESS, W. H.; TEUKOLSKY, S. A.; VETTERLING, W. T.; FLANNERY, B. P.
       *Numerical Recipes: The Art of Scientific Computing*. 3rd ed. Cambridge:
       Cambridge University Press, 2007. ISBN 978-0-521-88068-8. Chap. 9.
    """
    _check_options(tol=tol, max_iter=max_iter)
    slope = deriv if deriv is not None else _central_slope(func)
    start = _Point(float(x0), func(float(x0)), math.inf)
    float_ceiling = tol * abs(float(start.fx))
    point, int_iter, bool_ok = _drive(
        lambda p: _newton_step(func, slope=slope, point=p),
        converged=lambda p: _open_done(p.x, fx=p.fx, step=p.step, tol=tol, ceiling=float_ceiling),
        state=start,
        max_iter=max_iter,
    )
    return RootResult(float(point.x), int_iter, bool_ok)


class _Chord(NamedTuple):
    x_prev: float
    f_prev: float
    x: float
    fx: float
    step: float


@type_checker
def _secant_step(func: Callable[[float], float], *, chord: _Chord) -> _Chord:
    """Move to the zero of the line through the last two iterates."""
    float_run = chord.fx - chord.f_prev
    _require_slope(float_run, x=chord.x)
    float_x = chord.x - chord.fx / float_run * (chord.x - chord.x_prev)
    return _Chord(chord.x, chord.fx, float_x, func(float_x), abs(float_x - chord.x))


@type_checker
def _secant_start(func: Callable[[float], float], *, x0: float, x1: float) -> _Chord:
    """Build the first chord, putting ``x0`` last when it is already an exact root."""
    float_f0, float_f1 = func(x0), func(x1)
    if float_f0 == 0:
        return _Chord(x1, float_f1, x0, float_f0, math.inf)
    return _Chord(x0, float_f0, x1, float_f1, math.inf)


@type_checker
def _secant_done(chord: _Chord, *, tol: float, ceiling: float) -> bool:
    """Stop when converged, or when a chord after the first step is flat and cannot step."""
    bool_flat = math.isfinite(chord.step) and chord.fx == chord.f_prev
    return bool_flat or _open_done(chord.x, fx=chord.fx, step=chord.step, tol=tol, ceiling=ceiling)


@type_checker
def secant(
    func: Callable[[float], float],
    *,
    x0: float,
    x1: float,
    tol: float = FLOAT_DEFAULT_TOL,
    max_iter: int = INT_DEFAULT_MAX_ITER,
) -> RootResult:
    """Find a root of ``func`` from two starting points by the secant method.

    Superlinear convergence (order about 1.618) with one evaluation per iteration and no
    derivative; neither start has to bracket the root.

    Parameters
    ----------
    func : Callable[[float], float]
        Function to solve.
    x0 : float
        First starting point.
    x1 : float
        Second starting point, distinct from ``x0``.
    tol : float
        Stop when ``func`` is exactly zero, when the step is at most
        ``tol * min(1, abs(x)) + 4 * sys.float_info.epsilon * abs(x)``, or, arriving at a
        root at zero, when it is at most ``tol``, ``abs(x)`` is at most a hundredth of it and
        ``abs(func(x))`` is at most ``tol`` times its starting value.
    max_iter : int
        Iteration budget.

    Returns
    -------
    RootResult
        Root, iteration count and convergence flag. The flag is ``False`` when ``func`` is not
        finite at the root, and when a chord after the first step is flat.

    Raises
    ------
    ValueError
        If the starts are not distinct, their chord is flat, a chord is NaN or infinitely
        steep, ``tol`` is not positive and finite, or ``max_iter`` is below 1.
    Exception
        Whatever the caller's function raises propagates unchanged.

    Notes
    -----
    The chord iteration is described in [1]_.

    References
    ----------
    .. [1] PRESS, W. H.; TEUKOLSKY, S. A.; VETTERLING, W. T.; FLANNERY, B. P.
       *Numerical Recipes: The Art of Scientific Computing*. 3rd ed. Cambridge:
       Cambridge University Press, 2007. ISBN 978-0-521-88068-8. Chap. 9.
    """
    _check_options(tol=tol, max_iter=max_iter)
    if x0 == x1:
        raise ValueError("the two starting points must be distinct")
    start = _secant_start(func, x0=float(x0), x1=float(x1))
    float_ceiling = tol * max(abs(float(start.f_prev)), abs(float(start.fx)))
    chord, int_iter, _ = _drive(
        lambda c: _secant_step(func, chord=c),
        converged=lambda c: _secant_done(c, tol=tol, ceiling=float_ceiling),
        state=start,
        max_iter=max_iter,
    )
    bool_ok = _open_done(chord.x, fx=chord.fx, step=chord.step, tol=tol, ceiling=float_ceiling)
    return RootResult(float(chord.x), int_iter, bool_ok)


class _Brent(NamedTuple):
    a: float
    b: float
    c: float
    d: float
    fa: float
    fb: float
    fc: float
    last_bisected: bool


@type_checker
def _brent_order(state: _Brent) -> _Brent:
    """Swap the ends so that ``b`` is the better estimate."""
    if abs(state.fa) < abs(state.fb):
        return state._replace(a=state.b, b=state.a, fa=state.fb, fb=state.fa)
    return state


@type_checker
def _brent_candidate(state: _Brent) -> float:
    """Inverse quadratic interpolation, or the secant point when two values coincide."""
    float_scale = abs(state.fa)
    float_fa, float_fb, float_fc = (f / float_scale for f in (state.fa, state.fb, state.fc))
    if float_fc not in {float_fa, float_fb}:
        return (
            state.a * float_fb * float_fc / ((float_fa - float_fb) * (float_fa - float_fc))
            + state.b * float_fa * float_fc / ((float_fb - float_fa) * (float_fb - float_fc))
            + state.c * float_fa * float_fb / ((float_fc - float_fa) * (float_fc - float_fb))
        )
    return state.b - float_fb * (state.b - state.a) / (float_fb - float_fa)


@type_checker
def _brent_must_bisect(state: _Brent, *, candidate: float, tol: float) -> bool:
    """Reject an interpolated point that is outside the safe zone or shrinks too slowly."""
    float_edge = (1 - FLOAT_QUARTER) * state.a + FLOAT_QUARTER * state.b
    float_gap = abs(state.b - state.c) if state.last_bisected else abs(state.c - state.d)
    return (
        not min(float_edge, state.b) < candidate < max(float_edge, state.b)
        or abs(candidate - state.b) >= 0.5 * float_gap
        or float_gap < tol
    )


@type_checker
def _brent_point(state: _Brent, *, tol: float) -> tuple[float, bool]:
    """Choose the next point to evaluate, and say whether it came from bisection.

    A point closer to ``b`` than half the threshold is pushed that far toward ``a``, so the
    far end of the bracket moves once ``b`` has reached the root (Brent's minimum step).
    The pushed point still has to pass the bisection test, so tiny steps cannot repeat.
    """
    float_cand = _brent_candidate(state)
    float_delta = 0.5 * _slack(tol, x=state.b)
    if abs(float_cand - state.b) < float_delta:
        float_cand = state.b + math.copysign(float_delta, state.a - state.b)
    bool_bisect = bool(_brent_must_bisect(state, candidate=float_cand, tol=tol))
    return (_midpoint(state.a, high=state.b) if bool_bisect else float_cand), bool_bisect


@type_checker
def _brent_step(func: Callable[[float], float], *, state: _Brent, tol: float) -> _Brent:
    """One Brent iteration: interpolate or bisect, then keep the sign-changing side."""
    float_s, bool_bisect = _brent_point(state, tol=tol)
    float_fs = func(float_s)
    if (state.fa > 0) != (float_fs > 0) and float_fs != 0:
        moved = state._replace(b=float_s, fb=float_fs)
    else:
        moved = state._replace(a=float_s, fa=float_fs)
    return _brent_order(
        moved._replace(c=state.b, fc=state.fb, d=state.c, last_bisected=bool_bisect)
    )


@type_checker
def brent(
    func: Callable[[float], float],
    *,
    low: float,
    high: float,
    tol: float = FLOAT_DEFAULT_TOL,
    max_iter: int = INT_DEFAULT_MAX_ITER,
) -> RootResult:
    """Find a root of ``func`` on ``[low, high]`` by Brent's method (the robust default).

    Combines inverse quadratic interpolation and secant steps with a bisection fallback, so
    it keeps the bracket guarantee of bisection and is usually superlinear. Worst case about
    the square of bisection's iteration count; O(1) memory.

    Parameters
    ----------
    func : Callable[[float], float]
        Continuous function.
    low : float
        One end of the bracket.
    high : float
        The other end; the order of the two ends does not matter.
    tol : float
        Stop when the bracket width is at most ``tol + 4 * sys.float_info.epsilon * abs(x)``
        or ``func`` is exactly zero.
    max_iter : int
        Iteration budget.

    Returns
    -------
    RootResult
        Root, iteration count and convergence flag.

    Raises
    ------
    ValueError
        If ``func(low)`` and ``func(high)`` share a strict sign, ``func`` returns NaN, an
        end is not finite, ``tol`` is not positive and finite, or ``max_iter`` is below 1.
    Exception
        Whatever the caller's function raises propagates unchanged.

    Notes
    -----
    A textbook variant of Brent's zero finder [1]_, with its minimum step.

    References
    ----------
    .. [1] BRENT, R. P. *Algorithms for Minimization without Derivatives*.
       Englewood Cliffs: Prentice-Hall, 1973. ISBN 0-13-022335-2. Chap. 4.
    """
    _check_options(tol=tol, max_iter=max_iter)
    float_low, float_high = _ordered_bounds(low, high=high)
    func = _reject_nan(func)
    float_f_low, float_f_high = func(float_low), func(float_high)
    _check_bracket(f_low=float_f_low, f_high=float_f_high)
    start = _brent_order(
        _Brent(float_low, float_high, float_low, float_low, float_f_low, float_f_high, 0.0, True)
    )
    start = start._replace(c=start.a, d=start.a, fc=start.fa)
    state, int_iter, bool_ok = _drive(
        lambda s: _brent_step(func, state=s, tol=tol),
        converged=lambda s: abs(s.b - s.a) <= _slack(tol, x=s.b) or s.fb == 0,
        state=start,
        max_iter=max_iter,
    )
    return RootResult(float(state.b), int_iter, bool_ok)


class _Vector(NamedTuple):
    x: NDArray[np.float64]
    fx: NDArray[np.float64]
    step: NDArray[np.float64]
    noise: NDArray[np.float64]
    stalled: bool = False


@type_checker
def _swap_pivot_row(
    augmented: NDArray[np.float64], *, bound: NDArray[np.float64], col: int
) -> None:
    """Swap into place the largest entry of column ``col`` that stands above its error bound."""
    arr_entries = np.abs(augmented[col:, col])
    arr_usable = np.where(arr_entries > bound[col:, col], arr_entries, 0.0)
    int_pivot = col + int(np.argmax(arr_usable))
    if arr_usable[int_pivot - col] == 0:
        raise ValueError("singular Jacobian: no usable pivot")
    augmented[[col, int_pivot]] = augmented[[int_pivot, col]]
    bound[[col, int_pivot]] = bound[[int_pivot, col]]


@type_checker
def _eliminate_below(
    augmented: NDArray[np.float64], *, bound: NDArray[np.float64], col: int
) -> None:
    """Zero the entries under the pivot of column ``col``, carrying their error bounds."""
    _swap_pivot_row(augmented, bound=bound, col=col)
    float_pivot = augmented[col, col]
    arr_factor = augmented[col + 1 :, col] / float_pivot
    arr_factor_error = (bound[col + 1 :, col] + np.abs(arr_factor) * bound[col, col]) / abs(
        float_pivot
    )
    bound[col + 1 :] += np.abs(arr_factor)[:, np.newaxis] * bound[col]
    bound[col + 1 :] += arr_factor_error[:, np.newaxis] * np.abs(augmented[col, :-1])
    augmented[col + 1 :] -= arr_factor[:, np.newaxis] * augmented[col]


@type_checker
def _back_substitute(augmented: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve the upper-triangular system held in the augmented matrix."""
    int_n = augmented.shape[0]
    arr_x = np.zeros(int_n)
    for int_row in range(int_n - 1, -1, -1):
        arr_x[int_row] = (
            augmented[int_row, -1]
            - np.sum(augmented[int_row, int_row + 1 : int_n] * arr_x[int_row + 1 :])
        ) / augmented[int_row, int_row]
    return arr_x


@type_checker
def _largest_or_one(matrix: NDArray[np.float64], *, axis: int) -> NDArray[np.float64]:
    """Return the largest magnitude along ``axis``, or 1 where everything is zero."""
    arr_largest = np.max(np.abs(matrix), axis=axis)
    return np.where(arr_largest > 0, arr_largest, 1.0)


@type_checker
def _require_finite(matrix: NDArray[np.float64]) -> None:
    """Raise ``ValueError`` when the Jacobian holds a NaN or an infinity."""
    if not np.isfinite(matrix).all():
        raise ValueError("the Jacobian is not finite; cannot step")


@type_checker
def _rounding_level(matrix: NDArray[np.float64], *, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the size each residual has from rounding alone, ``64 eps |J| |x|``."""
    arr_terms = np.sum(np.abs(matrix) * np.abs(x), axis=1)
    return INT_NOISE_FACTOR * sys.float_info.epsilon * arr_terms


@type_checker
def _solve_linear(
    matrix: NDArray[np.float64], *, rhs: NDArray[np.float64], noise: float
) -> NDArray[np.float64]:
    """Solve ``matrix @ x = rhs`` by Gaussian elimination with partial pivoting, O(n^3).

    Rows and then columns are scaled to a largest entry of 1. Each entry carries a
    first-order bound on its error, which starts at ``n * noise`` times its size and grows
    through the elimination; a pivot inside its bound counts as zero and raises ``ValueError``.

    Switch to ``puremaths.linear_algebra`` once #17 lands.
    """
    arr_rows = _largest_or_one(matrix, axis=1)
    arr_scaled = matrix / arr_rows[:, np.newaxis]
    arr_columns = _largest_or_one(arr_scaled, axis=0)
    augmented = np.column_stack((arr_scaled / arr_columns, rhs / arr_rows))
    arr_bound = augmented.shape[0] * noise * np.abs(augmented[:, :-1])
    for int_col in range(augmented.shape[0]):
        _eliminate_below(augmented, bound=arr_bound, col=int_col)
    return _back_substitute(augmented) / arr_columns


@type_checker
def _require_unknowns(size: int) -> None:
    """Raise ``ValueError`` when there is no unknown to solve for."""
    if size == 0:
        raise ValueError("x0 must hold at least one unknown")


@type_checker
def _require_shape(array: NDArray[np.float64], *, shape: tuple[int, ...], name: str) -> None:
    """Raise ``ValueError`` when ``array`` does not have the expected shape."""
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")


@type_checker
def _checked_jacobian(
    jac: Callable[[NDArray[np.float64]], ArrayLike], *, x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Evaluate an analytic Jacobian and check it is ``n x n``."""
    arr_jac = as_float_array(jac(x.copy()))
    _require_shape(arr_jac, shape=(x.size, x.size), name="jac(x)")
    return arr_jac


@type_checker
def _rise_along(
    step: float,
    *,
    func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    x: NDArray[np.float64],
    direction: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return ``func(x + step * direction) - func(x - step * direction)``."""
    return func(x + step * direction) - func(x - step * direction)


@type_checker
def _central_jacobian(
    func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    x: NDArray[np.float64],
    fx: NDArray[np.float64],
    causes: list[Exception],
) -> NDArray[np.float64]:
    """Central finite-difference Jacobian, one column per variable.

    A rise that is small beside ``|F(x)|`` carries few digits and is checked again.
    """
    arr_scale = np.abs(fx)
    list_cols = []
    for int_j in range(x.size):
        arr_unit = np.zeros(x.size)
        arr_unit[int_j] = 1.0
        rise_over = partial(_rise_along, func=func, x=x, direction=arr_unit)
        list_cols.append(
            _central_quotient(rise_over, x=float(x[int_j]), causes=causes, scale=arr_scale)
        )
    return np.column_stack(list_cols)


@type_checker
def _make_jacobian(
    func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    jac: Callable[[NDArray[np.float64]], ArrayLike] | None,
    causes: list[Exception],
) -> Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]:
    """Wrap the analytic Jacobian, or build a finite-difference one when none is given."""
    if jac is None:
        return lambda x, fx: _central_jacobian(func, x=x, fx=fx, causes=causes)
    return lambda x, _: _checked_jacobian(jac, x=x)


@type_checker
def _give_up(error: ValueError, *, first: bool, causes: list[Exception]) -> None:
    """Raise ``error`` when it stops the first step, chained to a failed difference sample."""
    if first:
        raise error from (causes[-1] if causes else None)


@type_checker
def _solve_step(
    matrix: NDArray[np.float64],
    *,
    rhs: NDArray[np.float64],
    noise: float,
    first: bool,
    causes: list[Exception],
) -> NDArray[np.float64] | None:
    """Solve for the Newton step, or return ``None`` on a later singular Jacobian."""
    _require_finite(matrix)
    try:
        return _solve_linear(matrix, rhs=rhs, noise=noise)
    except ValueError as cls_error:
        _give_up(cls_error, first=first, causes=causes)
    return None


@type_checker
def _vector_step(
    func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    jacobian: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    state: _Vector,
    noise: float,
    causes: list[Exception],
) -> _Vector:
    """Solve ``J dx = -F`` and move by ``dx``, or mark the state stalled."""
    causes.clear()
    arr_jacobian = jacobian(state.x, state.fx)
    arr_dx = _solve_step(
        arr_jacobian,
        rhs=-state.fx,
        noise=noise,
        first=bool(np.isinf(state.step).all()),
        causes=causes,
    )
    if arr_dx is None:
        return state._replace(stalled=True)
    arr_x = state.x + arr_dx
    arr_noise = _rounding_level(arr_jacobian, x=arr_x)
    return _Vector(arr_x, func(arr_x), np.abs(arr_dx), arr_noise)


@type_checker
def _vector_done(state: _Vector, *, tol: float, ceiling: float) -> bool:
    """Stop when ``F`` is zero, or every step component is small.

    A component is small by the rule of ``_open_done``, or when its step is at most ``tol`` and
    every residual is down to rounding: an unknown that is zero beside non-zero ones only
    jitters there.
    """
    arr_jitter = (state.step <= tol) & np.all(np.abs(state.fx) <= state.noise)
    bool_collapsed = np.max(np.abs(state.fx)) <= ceiling
    arr_small = (state.step <= _step_limit(tol, x=state.x)) | (
        bool_collapsed & _lands_on_zero(state.x, step=state.step, tol=tol)
    )
    bool_done = (arr_small | arr_jitter).all() or not np.any(state.fx)
    return bool(np.isfinite(state.x).all() and np.isfinite(state.fx).all() and bool_done)


@type_checker
def newton_system(
    func: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    x0: ArrayLike,
    jac: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    tol: float = FLOAT_DEFAULT_TOL,
    max_iter: int = INT_DEFAULT_MAX_ITER,
) -> VectorRootResult:
    """Solve the square system ``func(x) = 0`` by multivariate Newton.

    Each iteration solves ``J(x) dx = -F(x)`` with Gaussian elimination and partial
    pivoting (O(n^3)) and sets ``x += dx``. Quadratic convergence near a regular root.
    Equations and unknowns are both scaled before pivoting. A pivot counts as zero when it
    lies inside its error bound, built from a relative error of ``n`` times the machine epsilon
    in each entry with ``jac``, and of ``n * 1.5e-8`` without it. A singular Jacobian at the
    first step raises; later, the last iterate is returned with ``converged=False``.

    Parameters
    ----------
    func : Callable[[NDArray[np.float64]], ArrayLike]
        Maps a vector of length ``n`` to a vector of length ``n``.
    x0 : ArrayLike
        Starting vector.
    jac : Callable[[NDArray[np.float64]], ArrayLike] | None
        Analytic ``n x n`` Jacobian; a central finite difference is used when omitted.
    tol : float
        Stop when ``func`` is exactly zero, or every step component is at most
        ``tol * min(1, abs(x_i)) + 4 * sys.float_info.epsilon * abs(x_i)``. A component also
        passes on a step of at most ``tol`` that leaves ``abs(x_i)`` a hundredth of it, once the
        largest residual is ``tol`` times its starting value, or on such a step once every
        residual is at most ``64 eps`` times ``abs(jac) @ abs(x)``, its rounding level.
    max_iter : int
        Iteration budget.

    Returns
    -------
    VectorRootResult
        Root vector, iteration count and convergence flag. The flag is ``False`` when ``func``
        is not finite at the root, and when a later Jacobian is singular.

    Raises
    ------
    ValueError
        If the first Jacobian is singular, any Jacobian is not finite, ``x0`` is empty, ``x0``,
        ``func(x)`` or
        ``jac(x)`` has the wrong shape, ``tol`` is not positive and finite, or ``max_iter``
        is below 1.
    Exception
        Whatever the caller's function raises propagates unchanged, except a ``ValueError``
        or ``ArithmeticError`` from the widened finite-difference sample (no ``jac``),
        which keeps the narrow slope of that entry. A singular Jacobian raised in the same
        step carries the last such error as ``__cause__``, which may not be its reason.

    Notes
    -----
    Each step solves the linear system by Gaussian elimination with partial pivoting [1]_.

    References
    ----------
    .. [1] GOLUB, G. H.; VAN LOAN, C. F. *Matrix Computations*. 4th ed.
       Baltimore: Johns Hopkins University Press, 2013. ISBN 978-1-4214-0794-4.
       Chap. 3.
    """
    _check_options(tol=tol, max_iter=max_iter)

    def vector_func(x: NDArray[np.float64]) -> NDArray[np.float64]:
        arr_f = as_float_array(func(x.copy())).copy()
        _require_shape(arr_f, shape=x.shape, name="func(x)")
        return arr_f

    list_causes: list[Exception] = []
    jacobian = _make_jacobian(vector_func, jac=jac, causes=list_causes)
    float_noise = FLOAT_DIFFERENCE_NOISE if jac is None else sys.float_info.epsilon
    arr_x0 = as_float_array(x0).copy()
    _require_shape(arr_x0, shape=(arr_x0.size,), name="x0")
    _require_unknowns(arr_x0.size)
    start = _Vector(
        arr_x0, vector_func(arr_x0), np.full(arr_x0.shape, math.inf), np.zeros(arr_x0.shape)
    )
    float_ceiling = tol * float(np.max(np.abs(start.fx)))
    state, int_iter, _ = _drive(
        lambda s: _vector_step(
            vector_func, jacobian=jacobian, state=s, noise=float_noise, causes=list_causes
        ),
        converged=lambda s: s.stalled or _vector_done(s, tol=tol, ceiling=float_ceiling),
        state=start,
        max_iter=max_iter,
    )
    bool_ok = _vector_done(state, tol=tol, ceiling=float_ceiling)
    return VectorRootResult(state.x, int_iter - state.stalled, bool_ok)
