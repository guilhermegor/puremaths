r"""Convex quadratic programming with equality and bound constraints, by an active-set method.

Minimise :math:`\tfrac12 x^T Q x + c^T x` subject to :math:`A x = b` and
:math:`l \le x \le u`, with :math:`Q` positive semi-definite.
"""

from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import TypeChecker, type_checker
from puremaths.linear_algebra.core import solve


FLOAT_DEFAULT_TOLERANCE = 1e-9
FLOAT_SYMMETRY_TOLERANCE = 1e-12
FLOAT_INDEFINITE_TOLERANCE = 1e-10
FLOAT_CURVATURE_TOLERANCE = 1e-12
FLOAT_PIVOT_TOLERANCE = 1e-10
FLOAT_STEP_TOLERANCE = 1e-12
FLOAT_INNER_MARGIN = 0.1


@dataclass(frozen=True, eq=False)
class QuadraticProgramResult(metaclass=TypeChecker):
    """Outcome of a quadratic program.

    Attributes
    ----------
    minimum : NDArray[np.float64]
        The minimiser, checked against the optimality conditions. All NaN when not converged.
    value : float
        The objective at ``minimum``; NaN when not converged.
    iterations : int
        Active-set iterations, those that find a feasible point included.
    converged : bool
        ``True`` when the optimality conditions hold within the tolerance.
    equality_multipliers : NDArray[np.float64]
        ``y``, one per row of ``A``, with ``Q x + c + A^T y + z = 0``. Not unique when the
        constraints are redundant.
    bound_multipliers : NDArray[np.float64]
        ``z``, one per variable: at most 0 at a lower bound, at least 0 at an upper bound,
        0 strictly between them.
    """

    minimum: NDArray[np.float64]
    value: float
    iterations: int
    converged: bool
    equality_multipliers: NDArray[np.float64]
    bound_multipliers: NDArray[np.float64]


class _Program(NamedTuple):
    quadratic: NDArray[np.float64]
    linear: NDArray[np.float64]
    matrix: NDArray[np.float64]
    constants: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    tolerance: float


class _State(NamedTuple):
    x: NDArray[np.float64]
    fixed: NDArray[np.bool_]
    y: NDArray[np.float64]
    z: NDArray[np.float64]
    done: bool


class _Factor(NamedTuple):
    order: NDArray[np.intp]
    lower: NDArray[np.float64]
    rank: int
    remainder: float


@type_checker
def _peak(array: NDArray[np.float64]) -> float:
    """Largest magnitude in ``array``, 0 when it is empty."""
    return float(np.max(np.abs(array), initial=0.0))


@type_checker
def _eliminate_curvature(
    work: NDArray[np.float64],
    *,
    order: NDArray[np.intp],
    lower: NDArray[np.float64],
    rank: int,
    threshold: float,
) -> bool:
    """Do one diagonally pivoted Cholesky step in place; ``False`` when no pivot is left."""
    int_pivot = rank + int(np.argmax(np.diag(work)[rank:]))
    if not work[int_pivot, int_pivot] > threshold:
        return False
    list_swap, list_back = [rank, int_pivot], [int_pivot, rank]
    work[list_swap] = work[list_back]
    work[:, list_swap] = work[:, list_back]
    lower[list_swap] = lower[list_back]
    order[list_swap] = order[list_back]
    lower[rank:, rank] = work[rank:, rank] / math.sqrt(work[rank, rank])
    work[rank:, rank:] -= np.outer(lower[rank:, rank], lower[rank:, rank])
    return True


@type_checker
def _factorise(matrix: NDArray[np.float64], *, threshold: float) -> _Factor:
    """Pivoted Cholesky of a positive semi-definite matrix, stopping at its numerical rank."""
    int_n = matrix.shape[0]
    work, lower, order = matrix.copy(), np.zeros((int_n, int_n)), np.arange(int_n)
    int_rank = 0
    while int_rank < int_n and _eliminate_curvature(
        work, order=order, lower=lower, rank=int_rank, threshold=threshold
    ):
        int_rank += 1
    return _Factor(order, lower[:, :int_rank], int_rank, _peak(work[int_rank:, int_rank:]))


@type_checker
def _triangular(matrix: NDArray[np.float64], *, rhs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve with ``linear_algebra``, which does not take an empty system."""
    return solve(matrix, arr_constants=rhs) if rhs.size else rhs


@type_checker
def _descent(
    hessian: NDArray[np.float64],
    *,
    gradient: NDArray[np.float64],
    curvature: float,
    threshold: float,
) -> tuple[NDArray[np.float64], bool]:
    """Return a step for ``y^T H y / 2 + r^T y`` and whether it is a ray of zero curvature.

    A gradient component in the null space of ``H`` means the objective falls linearly along
    it: the step is then its projection there, with no natural length.
    """
    factor = _factorise(hessian, threshold=curvature)
    int_rank = factor.rank
    arr_top, arr_rest = factor.lower[:int_rank], factor.lower[int_rank:]
    arr_null = np.vstack(
        (-_triangular(arr_top.T, rhs=arr_rest.T), np.eye(gradient.size - int_rank))
    )
    arr_gradient = gradient[factor.order]
    arr_slope = arr_null.T @ arr_gradient
    bool_ray = _peak(arr_slope) > threshold
    arr_step = np.zeros(gradient.size)
    arr_step[factor.order] = (
        -arr_null @ arr_slope
        if bool_ray
        else np.concatenate(
            (
                _triangular(arr_top.T, rhs=_triangular(arr_top, rhs=-arr_gradient[:int_rank])),
                np.zeros(gradient.size - int_rank),
            )
        )
    )
    return arr_step, bool_ray


@type_checker
def _pivot(work: NDArray[np.float64], *, pivots: list[int], columns: int) -> bool:
    """Do one fully pivoted Gauss-Jordan step in place; ``False`` when no pivot is left."""
    int_row = len(pivots)
    arr_block = np.abs(work[int_row:, :columns])
    arr_block[:, pivots] = 0.0
    int_i, int_j = divmod(int(np.argmax(arr_block)), columns)
    if not arr_block[int_i, int_j] > FLOAT_PIVOT_TOLERANCE:
        return False
    work[[int_row, int_row + int_i]] = work[[int_row + int_i, int_row]]
    work[int_row] /= work[int_row, int_j]
    arr_factor = work[:, int_j].copy()
    arr_factor[int_row] = 0.0
    work -= np.outer(arr_factor, work[int_row])
    pivots.append(int_j)
    return True


@type_checker
def _eliminate_equalities(
    matrix: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]:
    """Return a null-space basis of ``matrix``, its row transform and its pivot columns.

    ``transform @ matrix[:, pivots]`` is the identity, so redundant rows get no multiplier.
    """
    int_rows, int_columns = matrix.shape
    work = np.hstack((matrix, np.eye(int_rows)))
    list_pivots: list[int] = []
    while len(list_pivots) < min(int_rows, int_columns) and _pivot(
        work, pivots=list_pivots, columns=int_columns
    ):
        pass
    arr_pivots = np.array(list_pivots, dtype=np.intp)
    arr_others = np.setdiff1d(np.arange(int_columns), arr_pivots)
    arr_basis = np.zeros((int_columns, arr_others.size))
    arr_basis[arr_others, np.arange(arr_others.size)] = 1.0
    arr_basis[arr_pivots] = -work[: arr_pivots.size, arr_others]
    return arr_basis, work[: arr_pivots.size, int_columns:], arr_pivots


@type_checker
def _gradient_scale(program: _Program, *, x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Size of the terms that cancel in the stationarity condition."""
    return _peak(
        np.abs(program.quadratic) @ np.abs(x)
        + np.abs(program.linear)
        + np.abs(program.matrix).T @ np.abs(y)
    )


@type_checker
def _release(program: _Program, *, state: _State) -> _State:
    """At a minimiser on the working set, free the first bound with a wrong-signed multiplier."""
    float_limit = (
        FLOAT_INNER_MARGIN * program.tolerance * _gradient_scale(program, x=state.x, y=state.y)
    )
    arr_wrong = (
        state.fixed
        & (program.lower < program.upper)
        & (
            ((state.z > float_limit) & (state.x == program.lower))
            | ((state.z < -float_limit) & (state.x == program.upper))
        )
    )
    arr_first = np.arange(state.x.size) == int(np.argmax(arr_wrong))
    return state._replace(fixed=state.fixed & ~(arr_first & arr_wrong), done=not arr_wrong.any())


@type_checker
def _ratios(
    program: _Program, *, x: NDArray[np.float64], step: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return how far each variable can go along ``step`` before it meets a bound."""
    arr_room = np.where(step > 0, program.upper - x, program.lower - x)
    return np.divide(arr_room, step, out=np.full(x.size, np.inf), where=step != 0)


@type_checker
def _move(
    program: _Program, *, state: _State, step: NDArray[np.float64], longest: float
) -> _State:
    """Follow ``step`` to ``longest`` or to the first bound, which then joins the working set."""
    arr_step = np.where(np.abs(step) > FLOAT_STEP_TOLERANCE * _peak(step), step, 0.0)
    arr_ratios = _ratios(program, x=state.x, step=arr_step)
    int_block = int(np.argmin(arr_ratios))
    float_length = min(longest, float(arr_ratios[int_block]))
    if not math.isfinite(float_length):
        raise ValueError("the objective is unbounded below on the feasible set")
    arr_blocked = (np.arange(state.x.size) == int_block) & (arr_ratios[int_block] <= longest)
    arr_bound = np.where(arr_step > 0, program.upper, program.lower)
    arr_x = np.clip(state.x + float_length * arr_step, program.lower, program.upper)
    return state._replace(
        x=np.where(arr_blocked, arr_bound, arr_x), fixed=state.fixed | arr_blocked
    )


@type_checker
def _iterate(program: _Program, *, state: _State) -> _State:
    """Do one active-set iteration: step on the free variables, or update the working set."""
    arr_free = ~state.fixed
    arr_basis, arr_transform, arr_pivots = _eliminate_equalities(program.matrix[:, arr_free])
    arr_gradient = program.quadratic @ state.x + program.linear
    arr_free_gradient = arr_gradient[arr_free]
    arr_y = -arr_transform.T @ arr_free_gradient[arr_pivots]
    arr_reduced = arr_basis.T @ arr_free_gradient
    float_limit = (
        FLOAT_INNER_MARGIN * program.tolerance * _gradient_scale(program, x=state.x, y=arr_y)
    )
    if _peak(arr_reduced) <= float_limit:
        arr_z = np.where(state.fixed, -(arr_gradient + program.matrix.T @ arr_y), 0.0)
        return _release(program, state=state._replace(y=arr_y, z=arr_z))
    arr_block = program.quadratic[np.ix_(arr_free, arr_free)]
    arr_direction, bool_ray = _descent(
        arr_basis.T @ arr_block @ arr_basis,
        gradient=arr_reduced,
        curvature=FLOAT_CURVATURE_TOLERANCE * _peak(arr_block) * max(1.0, _peak(arr_basis)) ** 2,
        threshold=float_limit,
    )
    arr_step = np.zeros(state.x.size)
    arr_step[arr_free] = arr_basis @ arr_direction
    return _move(program, state=state, step=arr_step, longest=math.inf if bool_ray else 1.0)


@type_checker
def _run(program: _Program, *, x: NDArray[np.float64], max_iterations: int) -> tuple[_State, int]:
    """Iterate from the feasible point ``x`` until optimal or out of iterations."""
    state = _State(
        x,
        (x == program.lower) | (x == program.upper),
        np.zeros(program.constants.size),
        np.zeros(x.size),
        False,
    )
    int_count = 0
    while not state.done and int_count < max_iterations:
        state = _iterate(program, state=state)
        int_count += 1
    return state, int_count


@type_checker
def _is_feasible(program: _Program, *, x: NDArray[np.float64]) -> bool:
    """Whether ``x`` is inside the bounds and meets the equalities within the tolerance."""
    float_scale = _peak(np.abs(program.matrix) @ np.abs(x) + np.abs(program.constants))
    return bool(
        _peak(program.matrix @ x - program.constants) <= program.tolerance * float_scale
        and (x >= program.lower).all()
        and (x <= program.upper).all()
    )


@type_checker
def _satisfies_conditions(program: _Program, *, state: _State) -> bool:
    """Check the Karush-Kuhn-Tucker conditions of the final point."""
    arr_residual = (
        program.quadratic @ state.x + program.linear + program.matrix.T @ state.y + state.z
    )
    float_limit = program.tolerance * _gradient_scale(program, x=state.x, y=state.y)
    return bool(
        _is_feasible(program, x=state.x)
        and _peak(arr_residual) <= float_limit
        and ((state.z >= -float_limit) | (state.x == program.lower)).all()
        and ((state.z <= float_limit) | (state.x == program.upper)).all()
    )


@type_checker
def _find_feasible(program: _Program, *, max_iterations: int) -> tuple[_State, int]:
    """Minimise the sum of the equality violations over the bounds (a phase-one program)."""
    int_rows, int_n = program.matrix.shape
    arr_x = np.clip(np.zeros(int_n), program.lower, program.upper)
    arr_gap = program.constants - program.matrix @ arr_x
    int_total = int_n + 2 * int_rows
    phase_one = _Program(
        np.zeros((int_total, int_total)),
        np.concatenate((np.zeros(int_n), np.ones(2 * int_rows))),
        np.hstack((program.matrix, np.eye(int_rows), -np.eye(int_rows))),
        program.constants,
        np.concatenate((program.lower, np.zeros(2 * int_rows))),
        np.concatenate((program.upper, np.full(2 * int_rows, np.inf))),
        program.tolerance,
    )
    arr_start = np.concatenate((arr_x, np.maximum(arr_gap, 0.0), np.maximum(-arr_gap, 0.0)))
    state, int_count = _run(phase_one, x=arr_start, max_iterations=max_iterations)
    return state._replace(x=state.x[:int_n]), int_count


@type_checker
def _require_finite(array: NDArray[np.float64], *, shape: tuple[int, ...], name: str) -> None:
    """Raise unless ``array`` has ``shape`` and only finite values."""
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}, got shape {array.shape}")


@type_checker
def _read_quadratic(array_matrix: ArrayLike) -> NDArray[np.float64]:
    """Return ``Q``, symmetrised, after refusing anything but a square symmetric matrix."""
    arr_q = as_float_array(array_matrix)
    int_n = len(np.atleast_1d(arr_q))
    _require_finite(arr_q, shape=(int_n, int_n), name="array_matrix")
    if int_n == 0 or _peak(arr_q - arr_q.T) > FLOAT_SYMMETRY_TOLERANCE * _peak(arr_q):
        raise ValueError("array_matrix must be a non-empty symmetric matrix")
    return 0.5 * arr_q + 0.5 * arr_q.T


@type_checker
def _require_semidefinite(matrix: NDArray[np.float64]) -> None:
    """Refuse an indefinite ``Q``: a stationary point of it need not be a minimum."""
    float_peak = _peak(matrix)
    factor = _factorise(matrix, threshold=FLOAT_CURVATURE_TOLERANCE * float_peak)
    if factor.remainder > FLOAT_INDEFINITE_TOLERANCE * float_peak:
        raise ValueError(
            "array_matrix is not positive semi-definite, so the program is not convex"
        )


@type_checker
def _read_equalities(
    array_coefficients: ArrayLike | None,
    *,
    array_constants: ArrayLike | None,
    size: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``A`` and ``b``, both empty when neither is given."""
    if (array_coefficients is None) != (array_constants is None):
        raise ValueError("array_coefficients and array_constants must be given together")
    arr_a = as_float_array(
        np.zeros((0, size)) if array_coefficients is None else array_coefficients
    )
    arr_b = as_float_array(np.zeros(0) if array_constants is None else array_constants)
    _require_finite(arr_a, shape=(arr_b.size, size), name="array_coefficients")
    _require_finite(arr_b, shape=(arr_b.size,), name="array_constants")
    return arr_a, arr_b


@type_checker
def _require_ordered(lower: NDArray[np.float64], *, upper: NDArray[np.float64]) -> None:
    """Raise when some variable has no admissible value, or a bound is NaN."""
    if not ((lower <= upper) & (lower < np.inf) & (upper > -np.inf)).all():
        raise ValueError("infeasible or invalid bounds: need lower <= upper, neither NaN")


@type_checker
def _read_bounds(
    array_lower: ArrayLike | None, *, array_upper: ArrayLike | None, size: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the bounds, infinite where not given."""
    arr_lower = as_float_array(np.full(size, -np.inf) if array_lower is None else array_lower)
    arr_upper = as_float_array(np.full(size, np.inf) if array_upper is None else array_upper)
    if arr_lower.shape != (size,) or arr_upper.shape != (size,):
        raise ValueError(f"array_lower and array_upper must have shape ({size},)")
    _require_ordered(arr_lower, upper=arr_upper)
    return arr_lower, arr_upper


@type_checker
def _check_options(*, tolerance: float, max_iterations: int) -> None:
    """Reject a tolerance that is not positive and finite, or an empty iteration budget."""
    if not 0 < tolerance < math.inf or max_iterations < 1:
        raise ValueError(
            "float_tolerance must be positive and finite and int_max_iterations at least 1, "
            f"got {tolerance}, {max_iterations}"
        )


@type_checker
def _optimise_from(
    program: _Program, *, x: NDArray[np.float64], max_iterations: int
) -> tuple[_State, int, bool]:
    """Find the optimum from a phase-one point and check the optimality conditions."""
    if not _is_feasible(program, x=x):
        raise ValueError("infeasible: no point satisfies the equalities within the bounds")
    state, int_count = _run(program, x=x, max_iterations=max_iterations)
    return state, int_count, state.done and _satisfies_conditions(program, state=state)


@type_checker
def _optimise(program: _Program, *, max_iterations: int) -> tuple[_State, int, bool]:
    """Find a feasible point, then the optimum."""
    start, int_first = _find_feasible(program, max_iterations=max_iterations)
    if not start.done:
        return start, int_first, False
    state, int_second, bool_converged = _optimise_from(
        program, x=start.x, max_iterations=max_iterations
    )
    return state, int_first + int_second, bool_converged


@type_checker
def _unsolved(*, size: int, rows: int, iterations: int) -> QuadraticProgramResult:
    """Return a result that carries no point, so an unchecked one is never read."""
    return QuadraticProgramResult(
        np.full(size, np.nan),
        math.nan,
        iterations,
        False,
        np.full(rows, np.nan),
        np.full(size, np.nan),
    )


@type_checker
def active_set(
    array_matrix: ArrayLike,
    *,
    array_linear: ArrayLike,
    array_coefficients: ArrayLike | None = None,
    array_constants: ArrayLike | None = None,
    array_lower: ArrayLike | None = None,
    array_upper: ArrayLike | None = None,
    float_tolerance: float = FLOAT_DEFAULT_TOLERANCE,
    int_max_iterations: int | None = None,
) -> QuadraticProgramResult:
    r"""Solve a convex quadratic program by a primal active-set method.

    Minimise :math:`\tfrac12 x^T Q x + c^T x` subject to :math:`A x = b` and
    :math:`l \le x \le u`. The returned point is checked against the
    Karush-Kuhn-Tucker conditions, which are sufficient for a convex program
    ([1]_, Sec. 5.5.3).

    Parameters
    ----------
    array_matrix : ArrayLike
        ``Q``, symmetric positive semi-definite, ``n x n``.
    array_linear : ArrayLike
        ``c``, length ``n``.
    array_coefficients : ArrayLike | None
        ``A``, ``m x n``; rows may be redundant.
    array_constants : ArrayLike | None
        ``b``, length ``m``.
    array_lower : ArrayLike | None
        ``l``, length ``n``; ``-inf`` entries and ``None`` mean no bound.
    array_upper : ArrayLike | None
        ``u``, length ``n``; ``inf`` entries and ``None`` mean no bound.
    float_tolerance : float
        Relative tolerance of the optimality conditions.
    int_max_iterations : int | None
        Budget of each phase; ``100 + 50 * (n + m)`` when ``None``.

    Returns
    -------
    QuadraticProgramResult
        With ``converged=True``: a minimiser, its value and the multipliers. With
        ``converged=False``: NaN instead of them.

    Raises
    ------
    ValueError
        If the program is infeasible or unbounded below, ``Q`` is not symmetric positive
        semi-definite, an input has the wrong shape or is not finite (bounds may be
        infinite), or an option is invalid.
    TypeError
        If an input is complex or unordered.
    OverflowError
        If the linear algebra overflows.

    Notes
    -----
    The objective is divided by its largest coefficient and each equality by its own, but
    variables are not rescaled. A variable is fixed at a bound or free. On the free ones the
    equalities are removed with a null-space basis ([1]_, Sec. 10.1.2), built by Gauss-Jordan
    elimination, and the reduced problem is solved by a pivoted Cholesky factorisation; along a
    direction of zero curvature the method moves until a bound, or reports unboundedness. A
    first feasible point comes from the same iteration applied to the sum of the equality
    violations. The smallest index is taken when releasing or adding a bound; this is the
    idea of Bland's rule and is not proved to prevent cycling here, so the iteration budget is
    the guard. No source is cited for the active-set iteration: it is derived in this module.

    References
    ----------
    .. [1] BOYD, S.; VANDENBERGHE, L. *Convex Optimization*. 7th printing with corrections.
       Cambridge: Cambridge University Press, 2009. ISBN 978-0-521-83378-3.
       Available at: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf
    """
    arr_q = _read_quadratic(array_matrix)
    int_n = arr_q.shape[0]
    arr_c = as_float_array(array_linear)
    _require_finite(arr_c, shape=(int_n,), name="array_linear")
    arr_a, arr_b = _read_equalities(
        array_coefficients, array_constants=array_constants, size=int_n
    )
    arr_lower, arr_upper = _read_bounds(array_lower, array_upper=array_upper, size=int_n)
    int_limit = (
        100 + 50 * (int_n + arr_b.size) if int_max_iterations is None else int_max_iterations
    )
    _check_options(tolerance=float_tolerance, max_iterations=int_limit)
    float_scale = max(_peak(arr_q), _peak(arr_c)) or 1.0
    arr_rows = np.max(np.abs(arr_a), axis=1)
    arr_rows = np.where(arr_rows > 0, arr_rows, 1.0)
    program = _Program(
        arr_q / float_scale,
        arr_c / float_scale,
        arr_a / arr_rows[:, np.newaxis],
        arr_b / arr_rows,
        arr_lower,
        arr_upper,
        float_tolerance,
    )
    _require_semidefinite(program.quadratic)
    state, int_count, bool_converged = _optimise(program, max_iterations=int_limit)
    if not bool_converged:
        return _unsolved(size=int_n, rows=arr_b.size, iterations=int_count)
    return QuadraticProgramResult(
        state.x,
        float(0.5 * state.x @ arr_q @ state.x + arr_c @ state.x),
        int_count,
        True,
        state.y * float_scale / arr_rows,
        state.z * float_scale,
    )
