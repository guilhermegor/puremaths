r"""Nonlinear least squares: Gauss-Newton and Levenberg-Marquardt curve fitting.

Both solvers fit ``model(xdata, parameters)`` to ``ydata`` and replace
``scipy.optimize.curve_fit``. Each linear subproblem is solved by a Householder QR
factorisation of the column-scaled Jacobian, so the normal equations are never formed.
"""

from collections.abc import Callable
from dataclasses import dataclass
import math
import sys
from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.arrays import as_float_array
from puremaths._internal.utils.typing import TypeChecker, type_checker


ModelFunction = Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike]

FLOAT_DEFAULT_TOL = 1e-10
INT_DEFAULT_MAX_ITER = 200
FLOAT_DEFAULT_DAMPING = 1e-3
FLOAT_DAMPING_FACTOR = 10.0
FLOAT_MIN_DAMPING = 1e-12
FLOAT_MAX_DAMPING = 1e16
FLOAT_DIFFERENCE_STEP = 6e-6
FLOAT_DIFFERENCE_AGREEMENT = 1e-4
INT_NOISE_ULPS = 100
FLOAT_DIFFERENCE_RANK_TOL = 1e-8
INT_ROUNDING_ULPS = 64
INT_COST_ULPS = 4
FLOAT_NOISE_SHARE = 0.1


@dataclass(frozen=True, eq=False)
class LeastSquaresResult(metaclass=TypeChecker):
    """Outcome of a nonlinear least-squares fit.

    Attributes
    ----------
    parameters : NDArray[np.float64]
        The last iterate, ``n`` values.
    residuals : NDArray[np.float64]
        ``ydata - model(xdata, parameters)``, length ``m``.
    iterations : int
        Number of iterations performed, rejected Levenberg-Marquardt steps included.
    converged : bool
        ``True`` when the stopping test passed within ``max_iter``.
    covariance : NDArray[np.float64]
        ``n x n`` estimate with ``m - n`` degrees of freedom; all ``inf`` when ``m == n``.
    """

    parameters: NDArray[np.float64]
    residuals: NDArray[np.float64]
    iterations: int
    converged: bool
    covariance: NDArray[np.float64]


class _Problem(NamedTuple):
    residuals: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    jacobian: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    rank_tol: float
    data_norm: float
    tol: float
    is_reliable: Callable[[NDArray[np.float64], NDArray[np.float64]], bool]


class _State(NamedTuple):
    parameters: NDArray[np.float64]
    residuals: NDArray[np.float64]
    jacobian: NDArray[np.float64]
    damping: float


class _Advance(Protocol):
    def __call__(self, problem: _Problem, *, state: _State) -> _State: ...


class _Method(NamedTuple):
    advance: _Advance
    damping: float


@type_checker
def _require_finite(array: NDArray[np.float64], *, name: str) -> NDArray[np.float64]:
    """Return ``array``, raising when it holds a NaN or an infinity."""
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite, it holds NaN or infinity")
    return array


@type_checker
def _require_shape(array: NDArray[np.float64], *, shape: tuple[int, ...], name: str) -> None:
    """Raise ``ValueError`` when ``array`` does not have the expected shape."""
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")


@type_checker
def _norm(array: NDArray[np.float64]) -> float:
    """Euclidean norm, scaled so that squaring neither overflows nor underflows."""
    float_scale = float(np.max(np.abs(array), initial=0.0))
    if float_scale == 0 or not math.isfinite(float_scale):
        return float_scale
    return float_scale * math.sqrt(float(np.sum((array / float_scale) ** 2)))


@type_checker
def _scale_columns(
    matrix: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``matrix`` with unit-norm columns and the norms (1 for a zero column)."""
    arr_norms = np.array([_norm(matrix[:, j]) for j in range(matrix.shape[1])])
    arr_scale = np.where(arr_norms > 0, arr_norms, 1.0)
    return matrix / arr_scale, arr_scale


@type_checker
def _reflect(augmented: NDArray[np.float64], *, col: int) -> None:
    """Apply in place the Householder reflection that zeroes column ``col`` below the diagonal."""
    arr_v = augmented[col:, col].copy()
    float_norm = _norm(arr_v)
    if float_norm == 0:
        return
    arr_v[0] += math.copysign(float_norm, arr_v[0])
    arr_v /= _norm(arr_v)
    arr_block = augmented[col:, col:]
    arr_block -= np.outer(2 * arr_v, arr_v @ arr_block)


@type_checker
def _back_substitute(
    upper: NDArray[np.float64], *, rhs: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Solve ``upper @ x = rhs`` for an upper-triangular matrix and a matrix ``rhs``."""
    arr_x = np.zeros_like(rhs)
    for int_row in range(upper.shape[0] - 1, -1, -1):
        arr_known = upper[int_row, int_row + 1 :] @ arr_x[int_row + 1 :]
        arr_x[int_row] = (rhs[int_row] - arr_known) / upper[int_row, int_row]
    return arr_x


@type_checker
def _triangularise(
    matrix: NDArray[np.float64], *, rhs: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``R`` and the first ``n`` rows of ``Q^T rhs`` from ``matrix = Q R``."""
    int_n = matrix.shape[1]
    augmented = np.column_stack((matrix, rhs))
    for int_col in range(int_n):
        _reflect(augmented, col=int_col)
    return np.triu(augmented[:int_n, :int_n]), augmented[:int_n, int_n:]


@type_checker
def _is_full_rank(upper: NDArray[np.float64], *, rank_tol: float) -> bool:
    """Whether no column of a unit-column matrix lies (nearly) in the span of the earlier ones."""
    return bool(np.min(np.abs(np.diag(upper))) > rank_tol)


@type_checker
def _gauss_newton_step(problem: _Problem, *, state: _State) -> NDArray[np.float64] | None:
    """Return the undamped step at ``state``, or ``None`` when the Jacobian is rank deficient."""
    arr_scaled, arr_scale = _scale_columns(state.jacobian)
    arr_r, arr_qtr = _triangularise(arr_scaled, rhs=state.residuals)
    if not _is_full_rank(arr_r, rank_tol=problem.rank_tol):
        return None
    return _back_substitute(arr_r, rhs=arr_qtr)[:, 0] / arr_scale


@type_checker
def _rounding_scale(
    problem: _Problem,
    *,
    parameters: NDArray[np.float64],
    jacobian: NDArray[np.float64],
) -> float:
    """Size of what the residuals are computed from: the data and the model's linear terms.

    ``|J| |p|`` sees terms that cancel between parameters, not ones that cancel inside the model.
    """
    return problem.data_norm + _norm(np.abs(jacobian) @ np.abs(parameters))


@type_checker
def _assess(problem: _Problem, *, state: _State) -> tuple[bool, bool]:
    """Return whether to stop, and whether the stop is a convergence.

    It converges on a zero residual, or on a negligible step with a Jacobian that holds up. It
    gives up when the Jacobian does not hold up and no step can gain a measurable amount.
    """
    return (True, True) if not np.any(state.residuals) else _assess_step(problem, state=state)


@type_checker
def _assess_step(problem: _Problem, *, state: _State) -> tuple[bool, bool]:
    """Judge a non-zero residual by the undamped step; see ``_assess``."""
    arr_step = _gauss_newton_step(problem, state=state)
    if arr_step is None or not np.isfinite(arr_step).all():
        return False, False
    return _assess_finite_step(problem, state=state, step=arr_step)


@type_checker
def _assess_finite_step(
    problem: _Problem, *, state: _State, step: NDArray[np.float64]
) -> tuple[bool, bool]:
    """Stop on a negligible step that holds up, or give up where nothing can be gained."""
    float_scale = _rounding_scale(problem, parameters=state.parameters, jacobian=state.jacobian)
    bool_small = _is_negligible(problem, state=state, step=step, scale=float_scale)
    if not (bool_small or _is_gainless(state, step=step, scale=float_scale)):
        return False, False
    bool_reliable = problem.is_reliable(state.parameters, state.jacobian)
    return bool_small or not bool_reliable, bool_small and bool_reliable


@type_checker
def _is_negligible(
    problem: _Problem, *, state: _State, step: NDArray[np.float64], scale: float
) -> bool:
    """Test each component of the undamped step against its own tolerance.

    The undamped step is tested, so a heavily damped (tiny) step never counts as convergence.
    A component is negligible relative to its own parameter, or when it moves the model by
    less than the rounding of the data and of the model's terms.
    """
    float_floor = INT_ROUNDING_ULPS * sys.float_info.epsilon * scale
    arr_norms = _scale_columns(state.jacobian)[1]
    arr_slack = np.maximum(problem.tol * np.abs(state.parameters), float_floor / arr_norms)
    return bool((np.abs(step) <= arr_slack).all())


@type_checker
def _is_gainless(state: _State, *, step: NDArray[np.float64], scale: float) -> bool:
    """Whether the linearised model says the step lowers the residual norm only by rounding."""
    float_gain = _norm(state.jacobian @ step) ** 2
    float_slack = INT_COST_ULPS * sys.float_info.epsilon * scale
    return float_gain <= 2 * _norm(state.residuals) * float_slack


@type_checker
def _advance_gauss_newton(problem: _Problem, *, state: _State) -> _State:
    """Take the full Gauss-Newton step."""
    arr_step = _gauss_newton_step(problem, state=state)
    if arr_step is None:
        raise ValueError(f"Jacobian is rank deficient at parameters {state.parameters}")
    arr_p = _require_finite(state.parameters + arr_step, name="Gauss-Newton iterate")
    arr_r = _require_finite(problem.residuals(arr_p), name="residuals at a Gauss-Newton iterate")
    arr_j = _require_finite(problem.jacobian(arr_p), name="Jacobian")
    return _State(arr_p, arr_r, arr_j, state.damping)


@type_checker
def _damped_step(state: _State) -> NDArray[np.float64]:
    """Solve the damped subproblem at ``state``; the damping rows give it full column rank."""
    arr_scaled, arr_scale = _scale_columns(state.jacobian)
    int_n = arr_scale.size
    arr_matrix = np.vstack((arr_scaled, math.sqrt(state.damping) * np.eye(int_n)))
    arr_rhs = np.concatenate((state.residuals, np.zeros(int_n)))
    arr_r, arr_qtr = _triangularise(arr_matrix, rhs=arr_rhs)
    return _back_substitute(arr_r, rhs=arr_qtr)[:, 0] / arr_scale


@type_checker
def _advance_levenberg_marquardt(problem: _Problem, *, state: _State) -> _State:
    """Try one damped step: keep it and relax the damping, or reject it and damp harder."""
    arr_p = state.parameters + _damped_step(state)
    arr_res = (
        problem.residuals(arr_p)
        if np.isfinite(arr_p).all()
        else np.full_like(state.residuals, np.nan)
    )
    float_slack = 1 + state.residuals.size * sys.float_info.epsilon
    float_scale = _rounding_scale(problem, parameters=state.parameters, jacobian=state.jacobian)
    float_extra = INT_COST_ULPS * sys.float_info.epsilon * float_scale
    bool_no_worse = _norm(arr_res) <= _norm(state.residuals) * float_slack + float_extra
    arr_j = problem.jacobian(arr_p) if bool_no_worse else None
    return (
        state._replace(damping=min(state.damping * FLOAT_DAMPING_FACTOR, FLOAT_MAX_DAMPING))
        if arr_j is None or not np.isfinite(arr_j).all()
        else _State(
            arr_p, arr_res, arr_j, max(state.damping / FLOAT_DAMPING_FACTOR, FLOAT_MIN_DAMPING)
        )
    )


@type_checker
def _scale_inverse(
    upper: NDArray[np.float64], *, scale: NDArray[np.float64], sigma: float
) -> NDArray[np.float64]:
    """Return ``sigma**2 (J^T J)^-1`` from ``R`` of the column-scaled ``J``."""
    arr_root = sigma * _back_substitute(upper, rhs=np.eye(scale.size)) / scale[:, np.newaxis]
    return arr_root @ arr_root.T


@type_checker
def _estimate_covariance(
    problem: _Problem, *, state: _State, converged: bool
) -> NDArray[np.float64]:
    """Return ``s**2 (J^T J)^-1`` with ``s**2 = ||r||**2 / (m - n)``.

    A rank-deficient Jacobian raises at a converged point; where the budget ran out it
    gives ``inf``.
    """
    arr_scaled, arr_scale = _scale_columns(state.jacobian)
    int_m, int_n = arr_scaled.shape
    arr_r = _triangularise(arr_scaled, rhs=state.residuals)[0]
    bool_full_rank = _is_full_rank(arr_r, rank_tol=problem.rank_tol)
    if converged and not bool_full_rank:
        raise ValueError(
            f"Jacobian is rank deficient at parameters {state.parameters}; "
            "the data do not determine them, so there is no covariance"
        )
    return (
        np.full((int_n, int_n), np.inf)
        if int_m == int_n or not bool_full_rank
        else _scale_inverse(
            arr_r, scale=arr_scale, sigma=_norm(state.residuals) / math.sqrt(int_m - int_n)
        )
    )


@type_checker
def _central_jacobian(
    func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    p: NDArray[np.float64],
    step: float,
) -> NDArray[np.float64]:
    """Central finite-difference Jacobian of ``func``, one column per parameter."""
    list_cols = []
    for int_j in range(p.size):
        arr_high, arr_low = p.copy(), p.copy()
        float_h = step * max(1.0, abs(float(p[int_j])))
        arr_high[int_j] += float_h
        arr_low[int_j] -= float_h
        list_cols.append((func(arr_high) - func(arr_low)) / (arr_high[int_j] - arr_low[int_j]))
    return np.column_stack(list_cols)


@type_checker
def _matches_half_step(
    jacobian: NDArray[np.float64],
    *,
    p: NDArray[np.float64],
    func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    noise: float,
) -> bool:
    """Whether halving the difference step leaves every Jacobian column (nearly) unchanged.

    ``noise`` is the rounding error of the model values, which each column carries divided by
    its step. A step too large for the parameter fails this test, and so does a column
    that is mostly rounding noise, as with data of a very large offset.
    """
    arr_half = _central_jacobian(func, p=p, step=FLOAT_DIFFERENCE_STEP / 2)
    arr_floor = noise / (FLOAT_DIFFERENCE_STEP * np.maximum(1.0, np.abs(p)))
    return all(
        _norm(jacobian[:, j] - arr_half[:, j])
        <= FLOAT_DIFFERENCE_AGREEMENT * _norm(arr_half[:, j]) + arr_floor[j]
        and arr_floor[j] <= FLOAT_NOISE_SHARE * _norm(arr_half[:, j])
        for j in range(p.size)
    )


@type_checker
def _check_options(*, tol: float, max_iter: int) -> None:
    """Reject a tolerance that is not positive and finite, or an empty iteration budget."""
    if not (tol > 0 and math.isfinite(tol)) or max_iter < 1:
        raise ValueError(
            f"tol must be positive and finite and max_iter at least 1, got {tol}, {max_iter}"
        )


@type_checker
def _check_data(*, ydata: NDArray[np.float64], p0: NDArray[np.float64]) -> None:
    """Require two vectors with at least as many observations as parameters."""
    _require_shape(ydata, shape=(ydata.size,), name="ydata")
    _require_shape(p0, shape=(p0.size,), name="p0")
    if p0.size == 0 or ydata.size < p0.size:
        raise ValueError(
            "need at least one parameter and as many observations as parameters, got "
            f"{ydata.size} observations and {p0.size} parameters"
        )


@type_checker
def _predict(
    p: NDArray[np.float64], *, model: ModelFunction, x: NDArray[np.float64], size: int
) -> NDArray[np.float64]:
    """Evaluate the model on a copy of ``p`` and check that it returns ``size`` values."""
    arr_f = as_float_array(model(x.copy(), p.copy())).copy()
    _require_shape(arr_f, shape=(size,), name="model(xdata, parameters)")
    return arr_f


@type_checker
def _evaluate_jacobian(
    p: NDArray[np.float64], *, jac: ModelFunction, x: NDArray[np.float64], size: int
) -> NDArray[np.float64]:
    """Evaluate an analytic Jacobian and check that it is ``size x len(p)``."""
    arr_j = as_float_array(jac(x.copy(), p.copy())).copy()
    _require_shape(arr_j, shape=(size, p.size), name="jac(xdata, parameters)")
    return arr_j


@type_checker
def _build_problem(
    model: ModelFunction,
    *,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    jac: ModelFunction | None,
    tol: float,
) -> _Problem:
    """Bind the data to the residual and Jacobian functions and set the thresholds."""

    def predict(p: NDArray[np.float64]) -> NDArray[np.float64]:
        return _predict(p, model=model, x=x, size=y.size)

    differentiate = (
        (lambda p: _central_jacobian(predict, p=p, step=FLOAT_DIFFERENCE_STEP))
        if jac is None
        else (lambda p: _evaluate_jacobian(p, jac=jac, x=x, size=y.size))
    )
    float_eps = sys.float_info.epsilon
    data_norm = _norm(y)

    return _Problem(
        residuals=lambda p: y - predict(p),
        jacobian=differentiate,
        rank_tol=FLOAT_DIFFERENCE_RANK_TOL
        if jac is None
        else max(y.size, INT_ROUNDING_ULPS) * float_eps,
        data_norm=data_norm,
        tol=tol,
        is_reliable=lambda p, j: (
            jac is not None
            or _matches_half_step(
                j,
                p=p,
                func=predict,
                noise=INT_NOISE_ULPS * float_eps * (data_norm + _norm(np.abs(j) @ np.abs(p))),
            )
        ),
    )


@type_checker
def _iterate(
    problem: _Problem, *, state: _State, advance: _Advance, max_iter: int
) -> tuple[_State, int, bool]:
    """Apply ``advance`` until ``_assess`` says to stop or ``max_iter`` iterations were done."""
    int_count = 0
    bool_stop, bool_converged = _assess(problem, state=state)
    while not bool_stop and int_count < max_iter:
        state = advance(problem, state=state)
        int_count += 1
        bool_stop, bool_converged = _assess(problem, state=state)
    return state, int_count, bool_converged


@type_checker
def _fit(
    model: ModelFunction,
    *,
    xdata: ArrayLike,
    ydata: ArrayLike,
    p0: ArrayLike,
    jac: ModelFunction | None,
    tol: float,
    max_iter: int,
    method: _Method,
) -> LeastSquaresResult:
    """Validate the inputs, iterate to convergence and estimate the covariance."""
    _check_options(tol=tol, max_iter=max_iter)
    arr_x = _require_finite(as_float_array(xdata), name="xdata")
    arr_y = _require_finite(as_float_array(ydata).copy(), name="ydata")
    arr_p0 = _require_finite(as_float_array(p0).copy(), name="p0")
    _check_data(ydata=arr_y, p0=arr_p0)
    problem = _build_problem(model, x=arr_x, y=arr_y, jac=jac, tol=tol)
    arr_r0 = _require_finite(problem.residuals(arr_p0), name="residuals at p0")
    arr_j0 = _require_finite(problem.jacobian(arr_p0), name="Jacobian")
    start = _State(arr_p0, arr_r0, arr_j0, method.damping)
    state, int_count, bool_converged = _iterate(
        problem, state=start, advance=method.advance, max_iter=max_iter
    )
    return LeastSquaresResult(
        parameters=state.parameters,
        residuals=state.residuals,
        iterations=int_count,
        converged=bool_converged,
        covariance=_estimate_covariance(problem, state=state, converged=bool_converged),
    )


@type_checker
def gauss_newton(
    model: ModelFunction,
    *,
    xdata: ArrayLike,
    ydata: ArrayLike,
    p0: ArrayLike,
    jac: ModelFunction | None = None,
    tol: float = FLOAT_DEFAULT_TOL,
    max_iter: int = INT_DEFAULT_MAX_ITER,
) -> LeastSquaresResult:
    r"""Fit ``model`` to ``ydata`` by the Gauss-Newton method.

    Each iteration solves the linearised problem
    :math:`\min_d \lVert J d - r \rVert` and sets :math:`p \leftarrow p + d`
    ([1]_, Sec. 3.1, eq. (3.9) and (3.11) with :math:`\alpha = 1`), with
    :math:`r = y - f(x, p)` and :math:`J = \partial f / \partial p`. There is no step
    control: it is fast near a small-residual solution and may diverge from a poor start,
    where :func:`levenberg_marquardt` is the choice. O(m n^2) per iteration, plus ``2n``
    model evaluations for the finite-difference Jacobian.

    Parameters
    ----------
    model : ModelFunction
        ``model(xdata, parameters)`` returns the ``m`` predictions; both arguments arrive as
        float arrays.
    xdata : ArrayLike
        Independent variable, any shape the model accepts.
    ydata : ArrayLike
        Vector of ``m`` observations.
    p0 : ArrayLike
        Vector of ``n <= m`` starting parameters.
    jac : ModelFunction | None
        ``jac(xdata, parameters)`` returns the ``m x n`` derivatives of the model. When
        omitted, central differences with step ``6e-6 * max(1, |p_j|)`` are used. That step
        does not shrink with the parameter: parameters far below 1 need ``jac``. Without it,
        ``converged`` stays ``False`` when halving the step changes a Jacobian column.
    tol : float
        Converged when each component of the step is at most ``tol * abs(p_j)`` (or moves
        the model by no more than the rounding of ``ydata``), or the residual is zero.
    max_iter : int
        Iteration budget.

    Returns
    -------
    LeastSquaresResult
        Parameters, residuals, iterations, convergence flag and covariance. The covariance
        is :math:`s^2 (J^T J)^{-1}` with :math:`s^2 = \lVert r \rVert^2 / (m - n)`
        ([2]_, Sec. 4.2, eq. (21) and (25)), and all ``inf`` when ``m == n``.

    Raises
    ------
    TypeError
        If ``xdata``, ``ydata``, ``p0`` or the output of ``model`` or ``jac`` holds complex
        values, or an input is a ``dict`` or a ``set``.
    ValueError
        If an input, a residual or the Jacobian is not finite or has the wrong shape, if
        ``m < n``, if the Jacobian is rank deficient where a step is needed or at a converged
        point, or the options are invalid.

    Notes
    -----
    [1]_ writes the step as the solution of the normal equations; here the same
    minimisation is solved by a Householder QR of the column-scaled ``J``, built from the
    reflection :math:`I - 2 v v^T`. No source is cited for the QR, the column scaling, the
    rank test, the finite-difference step or the stopping rule: they are derived in this
    module. The stopping rule is not that of [1]_ (eq. (3.15)).

    References
    ----------
    .. [1] MADSEN, K.; NIELSEN, H. B.; TINGLEFF, O. *Methods for Non-Linear Least
       Squares Problems*. 2nd ed. Lyngby: Technical University of Denmark, 2004.
       Available at: http://www2.imm.dtu.dk/pubdb/edoc/imm3215.pdf
    .. [2] GAVIN, H. P. *The Levenberg-Marquardt algorithm for nonlinear least squares
       curve-fitting problems*. Durham: Duke University, 2026. Available at:
       https://people.duke.edu/~hpgavin/lm.pdf
    """
    return _fit(
        model,
        xdata=xdata,
        ydata=ydata,
        p0=p0,
        jac=jac,
        tol=tol,
        max_iter=max_iter,
        method=_Method(_advance_gauss_newton, 0.0),
    )


@type_checker
def levenberg_marquardt(
    model: ModelFunction,
    *,
    xdata: ArrayLike,
    ydata: ArrayLike,
    p0: ArrayLike,
    jac: ModelFunction | None = None,
    tol: float = FLOAT_DEFAULT_TOL,
    max_iter: int = INT_DEFAULT_MAX_ITER,
    damping: float = FLOAT_DEFAULT_DAMPING,
) -> LeastSquaresResult:
    r"""Fit ``model`` to ``ydata`` by the Levenberg-Marquardt method (the robust default).

    Each iteration solves :math:`(J^T J + \lambda D^2) d = J^T r`, where :math:`D` holds the
    column norms of ``J`` (1 for a zero column), Marquardt's scaling ([2]_, Sec. 4,
    eq. (13)). A step that does not increase :math:`\lVert r \rVert` is kept and
    :math:`\lambda` divided by 10; otherwise, a non-finite residual included, it is rejected
    and :math:`\lambda` multiplied by 10. Small :math:`\lambda` gives Gauss-Newton, large
    :math:`\lambda` a short scaled gradient step. O((m + n) n^2) per iteration.

    Parameters
    ----------
    model : ModelFunction
        ``model(xdata, parameters)`` returns the ``m`` predictions; both arguments arrive as
        float arrays.
    xdata : ArrayLike
        Independent variable, any shape the model accepts.
    ydata : ArrayLike
        Vector of ``m`` observations.
    p0 : ArrayLike
        Vector of ``n <= m`` starting parameters.
    jac : ModelFunction | None
        ``jac(xdata, parameters)`` returns the ``m x n`` derivatives of the model. When
        omitted, central differences with step ``6e-6 * max(1, |p_j|)`` are used. That step
        does not shrink with the parameter: parameters far below 1 need ``jac``. Without it,
        ``converged`` stays ``False`` when halving the step changes a Jacobian column.
    tol : float
        Converged when each component of the *undamped* step is at most ``tol * abs(p_j)``
        (or moves the model by no more than the rounding of ``ydata``), or the residual is
        zero.
    max_iter : int
        Iteration budget, rejected steps included.
    damping : float
        Initial :math:`\lambda`, positive.

    Returns
    -------
    LeastSquaresResult
        Parameters, residuals, iterations, convergence flag and covariance, as in
        :func:`gauss_newton`.

    Raises
    ------
    TypeError
        If ``xdata``, ``ydata``, ``p0`` or the output of ``model`` or ``jac`` holds complex
        values, or an input is a ``dict`` or a ``set``.
    ValueError
        If an input, or the residual or Jacobian at ``p0``, is not finite or has the wrong
        shape, if ``m < n``, if the Jacobian at a converged point is rank deficient,
        or the options are invalid.

    Notes
    -----
    The damping update differs from both sources. [2]_ (Sec. 4.1.1, method 1) accepts a step
    on the gain ratio and keeps :math:`\lambda` in ``[1e-7, 1e7]``; [1]_ (Sec. 3.2,
    Algorithm 3.16) damps with :math:`\mu I` and updates :math:`\mu` from the gain ratio.
    Here a step is accepted when the residual norm does not grow beyond rounding, the factor
    is 10 and :math:`\lambda` stays in ``[1e-12, 1e16]``. The damped step is solved as the
    least-squares system of ``J`` stacked over :math:`\sqrt{\lambda} D`, the orthogonal
    transformation form of [1]_ (Sec. 3.2). The stopping rule is that of neither source; it,
    the rank test and the finite-difference step are derived in this module.

    References
    ----------
    .. [1] MADSEN, K.; NIELSEN, H. B.; TINGLEFF, O. *Methods for Non-Linear Least
       Squares Problems*. 2nd ed. Lyngby: Technical University of Denmark, 2004.
       Available at: http://www2.imm.dtu.dk/pubdb/edoc/imm3215.pdf
    .. [2] GAVIN, H. P. *The Levenberg-Marquardt algorithm for nonlinear least squares
       curve-fitting problems*. Durham: Duke University, 2026. Available at:
       https://people.duke.edu/~hpgavin/lm.pdf
    """
    if not (damping > 0 and math.isfinite(damping)):
        raise ValueError(f"damping must be positive and finite, got {damping}")
    return _fit(
        model,
        xdata=xdata,
        ydata=ydata,
        p0=p0,
        jac=jac,
        tol=tol,
        max_iter=max_iter,
        method=_Method(_advance_levenberg_marquardt, float(damping)),
    )
