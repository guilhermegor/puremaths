"""Gradient descent with a backtracking (Armijo) line search for unconstrained minimisation."""

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import TypeChecker, type_checker
from puremaths.numerical.differentiation import central_difference, optimal_step


FLOAT_DEFAULT_TOLERANCE = 1e-6
INT_DEFAULT_MAX_ITERATIONS = 10_000
FLOAT_ARMIJO = 0.1
FLOAT_SHRINK = 0.5
INT_MAX_BACKTRACKS = 100


@dataclass(frozen=True, eq=False)
class MinimumResult(metaclass=TypeChecker):
    """Outcome of a minimisation.

    Attributes
    ----------
    minimum : NDArray[np.float64]
        The last iterate.
    value : float
        The function at ``minimum``.
    iterations : int
        Number of steps taken.
    converged : bool
        ``True`` when the gradient met the tolerance. It marks a stationary point, which
        is a local minimum for a convex function but can be a saddle point otherwise.
    """

    minimum: NDArray[np.float64]
    value: float
    iterations: int
    converged: bool


class _State(NamedTuple):
    x: NDArray[np.float64]
    value: float
    gradient: NDArray[np.float64]
    step: float
    stalled: bool


class _Problem(NamedTuple):
    value: Callable[[NDArray[np.float64]], float]
    gradient: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    is_stationary: Callable[[_State], bool]


@type_checker
def _evaluate(
    fn_function: Callable[[NDArray[np.float64]], ArrayLike], *, x: NDArray[np.float64]
) -> float:
    """Return ``fn_function`` at a copy of ``x`` as a float, refusing arrays and complex."""
    arr_value = as_float_array(fn_function(x.copy()))
    if arr_value.shape != ():
        raise ValueError(f"fn_function must return a scalar, got shape {arr_value.shape}")
    return float(arr_value)


@type_checker
def _analytic_gradient(
    fn_gradient: Callable[[NDArray[np.float64]], ArrayLike], *, x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return ``fn_gradient`` at a copy of ``x``, checked for shape and finiteness."""
    arr_gradient = as_float_array(fn_gradient(x.copy())).copy()
    if arr_gradient.shape != x.shape or not np.isfinite(arr_gradient).all():
        raise ValueError(f"fn_gradient must return {x.size} finite values, got {arr_gradient}")
    return arr_gradient


@type_checker
def _along(
    fn_function: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    x: NDArray[np.float64],
    index: int,
) -> Callable[[float], float]:
    """Return ``fn_function`` as a function of the coordinate ``index`` alone."""
    arr_unit = np.eye(x.size)[index]
    return lambda t: _evaluate(fn_function, x=np.where(arr_unit == 1, t, x))


@type_checker
def _difference_gradient(
    fn_function: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    x: NDArray[np.float64],
    shrink: float,
) -> NDArray[np.float64]:
    """Central-difference gradient, with the default step multiplied by ``shrink``."""
    return np.array(
        [
            central_difference(
                _along(fn_function, x=x, index=i),
                x=float(x[i]),
                h=shrink * optimal_step(float(x[i])),
            )
            for i in range(x.size)
        ]
    )


@type_checker
def _is_small(gradient: NDArray[np.float64], *, tolerance: float) -> bool:
    """Whether every component of ``gradient`` meets ``tolerance``."""
    return bool(np.max(np.abs(gradient)) <= tolerance)


@type_checker
def _difference_problem(
    fn_function: Callable[[NDArray[np.float64]], ArrayLike], *, tolerance: float
) -> _Problem:
    """Use finite differences, confirming convergence at half their step."""
    return _Problem(
        lambda x: _evaluate(fn_function, x=x),
        lambda x: _difference_gradient(fn_function, x=x, shrink=1.0),
        lambda s: (
            _is_small(s.gradient, tolerance=tolerance)
            and _is_small(
                _difference_gradient(fn_function, x=s.x, shrink=0.5), tolerance=tolerance
            )
        ),
    )


@type_checker
def _analytic_problem(
    fn_function: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    fn_gradient: Callable[[NDArray[np.float64]], ArrayLike],
    tolerance: float,
) -> _Problem:
    """Use the gradient the caller gives."""
    return _Problem(
        lambda x: _evaluate(fn_function, x=x),
        lambda x: _analytic_gradient(fn_gradient, x=x),
        lambda s: _is_small(s.gradient, tolerance=tolerance),
    )


@type_checker
def _accepts(problem: _Problem, *, state: _State, step: float) -> tuple[float, float] | None:
    """Return ``(step, value)`` when ``step`` satisfies the Armijo condition, else ``None``."""
    arr_x = state.x - step * state.gradient
    if not np.isfinite(arr_x).all() or np.array_equal(arr_x, state.x):
        return None
    float_value = problem.value(arr_x)
    float_bound = state.value - FLOAT_ARMIJO * step * float(state.gradient @ state.gradient)
    bool_ok = math.isfinite(float_value) and float_value <= float_bound
    return (step, float_value) if bool_ok else None


@type_checker
def _descend(problem: _Problem, *, state: _State) -> _State:
    """Backtrack from twice the last step and move; mark the state stalled if none works."""
    iter_trials = (
        _accepts(problem, state=state, step=2 * state.step * FLOAT_SHRINK**k)
        for k in range(INT_MAX_BACKTRACKS)
    )
    tuple_found = next((found for found in iter_trials if found is not None), None)
    if tuple_found is None:
        return state._replace(stalled=True)
    float_step, float_value = tuple_found
    arr_x = state.x - float_step * state.gradient
    return _State(arr_x, float_value, problem.gradient(arr_x), float_step, False)


@type_checker
def _check_options(*, tolerance: float, max_iterations: int) -> None:
    """Reject a tolerance that is not positive and finite, or an empty iteration budget."""
    if not 0 < tolerance < math.inf or max_iterations < 1:
        raise ValueError(
            "float_tolerance must be positive and finite and int_max_iterations at least 1, "
            f"got {tolerance}, {max_iterations}"
        )


@type_checker
def _read_start(array_x0: ArrayLike) -> NDArray[np.float64]:
    """Return the start as a non-empty finite vector."""
    arr_x0 = as_float_array(array_x0).copy()
    if arr_x0.ndim != 1 or arr_x0.size == 0 or not np.isfinite(arr_x0).all():
        raise ValueError(f"array_x0 must be a non-empty finite vector, got {arr_x0}")
    return arr_x0


@type_checker
def _start(problem: _Problem, *, x: NDArray[np.float64]) -> _State:
    """Return the first state, requiring a finite value at the start."""
    float_value = problem.value(x)
    if not math.isfinite(float_value):
        raise ValueError(f"fn_function must be finite at array_x0, got {float_value}")
    return _State(x, float_value, problem.gradient(x), 0.5, False)


@type_checker
def gradient_descent(
    fn_function: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    array_x0: ArrayLike,
    fn_gradient: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    float_tolerance: float = FLOAT_DEFAULT_TOLERANCE,
    int_max_iterations: int = INT_DEFAULT_MAX_ITERATIONS,
) -> MinimumResult:
    r"""Minimise ``fn_function`` by gradient descent with a backtracking line search.

    Each step moves :math:`x \leftarrow x - t \nabla f(x)` ([1]_, Sec. 9.3, Algorithm 9.3),
    where :math:`t` is halved until
    :math:`f(x - t \nabla f) \le f(x) - 0.1\, t \lVert \nabla f \rVert_2^2`
    ([1]_, Sec. 9.2, Algorithm 9.2). The first trial is twice the previous accepted step
    (1 in the first iteration), not always 1 as in [1]_.

    Parameters
    ----------
    fn_function : Callable[[NDArray[np.float64]], ArrayLike]
        Maps a vector of length ``n`` to a scalar. A NaN or infinite value at a trial point
        rejects that step.
    array_x0 : ArrayLike
        Starting vector of length ``n``.
    fn_gradient : Callable[[NDArray[np.float64]], ArrayLike] | None
        Gradient of ``fn_function``. When omitted it is a central difference with step
        :func:`~puremaths.numerical.differentiation.optimal_step`, and convergence also
        requires the gradient at half that step to meet the tolerance. Features narrower
        than the step need ``fn_gradient``.
    float_tolerance : float
        Converged when every component of the gradient is at most this in magnitude.
    int_max_iterations : int
        Iteration budget.

    Returns
    -------
    MinimumResult
        Last iterate, its value, the iteration count and the convergence flag, which is
        ``False`` when the budget ran out or no step decreased the function enough.

    Raises
    ------
    ValueError
        If ``array_x0`` is not a non-empty finite vector, ``fn_function`` is not a finite
        scalar at the start (or at a finite-difference point), ``fn_gradient`` has the wrong
        shape or is not finite, or an option is invalid.
    TypeError
        If a callable returns complex values.
    ArithmeticError
        If a finite-difference quotient overflows or underflows.

    References
    ----------
    .. [1] BOYD, S.; VANDENBERGHE, L. *Convex Optimization*. 7th printing with corrections.
       Cambridge: Cambridge University Press, 2009. ISBN 978-0-521-83378-3.
       Available at: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf
    """
    _check_options(tolerance=float_tolerance, max_iterations=int_max_iterations)
    problem = (
        _difference_problem(fn_function, tolerance=float_tolerance)
        if fn_gradient is None
        else _analytic_problem(fn_function, fn_gradient=fn_gradient, tolerance=float_tolerance)
    )
    state = _start(problem, x=_read_start(array_x0))
    int_count = 0
    bool_converged = problem.is_stationary(state)
    while not bool_converged and not state.stalled and int_count < int_max_iterations:
        state = _descend(problem, state=state)
        int_count += not state.stalled
        bool_converged = problem.is_stationary(state)
    return MinimumResult(state.x, state.value, int_count, bool_converged)
