"""Gauss-Newton and Levenberg-Marquardt against known parameters and scipy's curve_fit."""

from collections.abc import Callable
import contextlib

import numpy as np
import pytest
from scipy.optimize import curve_fit

from puremaths.numerical.least_squares import (
    gauss_newton,
    levenberg_marquardt,
)


ARR_X = np.linspace(0.0, 4.0, 25)
ARR_TRUE = np.array([2.5, 1.3, 0.5])
ARR_START = np.array([2.0, 1.0, 0.0])
ARR_CLEAN = 2.5 * np.exp(-1.3 * ARR_X) + 0.5
ARR_NOISY = ARR_CLEAN + 0.05 * np.sin(17.0 * ARR_X)

SOLVERS = pytest.mark.parametrize("solver", [gauss_newton, levenberg_marquardt])


MODELS = {
    "decay": lambda x, p: p[0] * np.exp(-p[1] * x) + p[2],
    "decay_jacobian": lambda x, p: np.column_stack(
        (np.exp(-p[1] * x), -p[0] * x * np.exp(-p[1] * x), np.ones_like(x))
    ),
    "line": lambda x, p: p[0] + p[1] * x,
    "line_jacobian": lambda x, p: np.column_stack((np.ones_like(x), x)),
    "product": lambda x, p: p[0] * p[1] * x,
    "root": lambda x, p: np.sqrt(p[0]) * x,
}


def _scipy_fit() -> tuple[np.ndarray, np.ndarray]:
    """Oracle: parameters and covariance of the noisy decay from ``scipy``."""
    return curve_fit(
        lambda x, a, b, c: a * np.exp(-b * x) + c,
        ARR_X,
        ARR_NOISY,
        p0=ARR_START,
        ftol=1e-15,
        xtol=1e-15,
    )


@SOLVERS
def test_solver_noise_free_decay_recovers_parameters(solver: Callable) -> None:
    """Solver noise free decay recovers parameters."""
    result = solver(MODELS["decay"], xdata=ARR_X, ydata=ARR_CLEAN, p0=ARR_START)
    np.testing.assert_allclose(result.parameters, ARR_TRUE, rtol=1e-9)


@SOLVERS
def test_solver_noise_free_decay_reports_convergence(solver: Callable) -> None:
    """Solver noise free decay reports convergence."""
    result = solver(MODELS["decay"], xdata=ARR_X, ydata=ARR_CLEAN, p0=ARR_START)
    assert result.converged is True


@SOLVERS
def test_solver_noisy_decay_reports_convergence(solver: Callable) -> None:
    """Solver noisy decay reports convergence."""
    result = solver(MODELS["decay"], xdata=ARR_X, ydata=ARR_NOISY, p0=ARR_START)
    assert result.converged is True


@SOLVERS
def test_solver_noisy_decay_matches_scipy_parameters(solver: Callable) -> None:
    """Solver noisy decay matches scipy parameters."""
    result = solver(MODELS["decay"], xdata=ARR_X, ydata=ARR_NOISY, p0=ARR_START)
    np.testing.assert_allclose(result.parameters, _scipy_fit()[0], rtol=1e-7)


@SOLVERS
def test_solver_noisy_decay_matches_scipy_covariance(solver: Callable) -> None:
    """Solver noisy decay matches scipy covariance."""
    result = solver(MODELS["decay"], xdata=ARR_X, ydata=ARR_NOISY, p0=ARR_START)
    np.testing.assert_allclose(result.covariance, _scipy_fit()[1], rtol=1e-5)


@SOLVERS
def test_solver_analytic_jacobian_matches_scipy_parameters(solver: Callable) -> None:
    """Solver analytic jacobian matches scipy parameters."""
    result = solver(
        MODELS["decay"], xdata=ARR_X, ydata=ARR_NOISY, p0=ARR_START, jac=MODELS["decay_jacobian"]
    )
    np.testing.assert_allclose(result.parameters, _scipy_fit()[0], rtol=1e-7)


@SOLVERS
def test_solver_returns_residuals_as_data_minus_model(solver: Callable) -> None:
    """Solver returns residuals as data minus model."""
    result = solver(MODELS["decay"], xdata=ARR_X, ydata=ARR_NOISY, p0=ARR_START)
    np.testing.assert_array_equal(
        result.residuals, ARR_NOISY - MODELS["decay"](ARR_X, result.parameters)
    )


def test_levenberg_marquardt_recovers_from_a_start_where_a_column_is_zero() -> None:
    """Levenberg marquardt recovers from a start where a column is zero."""
    result = levenberg_marquardt(MODELS["decay"], xdata=ARR_X, ydata=ARR_CLEAN, p0=[0.0, 1.0, 0.0])
    np.testing.assert_allclose(result.parameters, ARR_TRUE, rtol=1e-9)


@SOLVERS
def test_solver_converges_to_a_zero_parameter(solver: Callable) -> None:
    """Solver converges to a zero parameter."""
    result = solver(MODELS["line"], xdata=[1, 2, 3, 4], ydata=(3.0, 6.0, 9.0, 12.0), p0=(1.0, 1.0))
    assert result.converged is True


@SOLVERS
def test_solver_tiny_scale_data_recovers_slope(solver: Callable) -> None:
    """Solver tiny scale data recovers slope."""
    result = solver(
        MODELS["line"],
        xdata=[1.0, 2.0, 3.0],
        ydata=[3e-200, 5e-200, 7e-200],
        p0=[0.0, 0.0],
        jac=MODELS["line_jacobian"],
    )
    np.testing.assert_allclose(result.parameters, [1e-200, 2e-200], rtol=1e-9)


@SOLVERS
def test_solver_square_system_returns_infinite_covariance(solver: Callable) -> None:
    """Solver square system returns infinite covariance."""
    result = solver(MODELS["line"], xdata=[0.0, 1.0], ydata=[1.0, 3.0], p0=[0.0, 0.0])
    assert np.isinf(result.covariance).all()


@SOLVERS
def test_solver_start_at_solution_takes_no_iteration(solver: Callable) -> None:
    """Solver start at solution takes no iteration."""
    result = solver(MODELS["decay"], xdata=ARR_X, ydata=ARR_CLEAN, p0=ARR_TRUE)
    assert result.iterations == 0


@SOLVERS
def test_solver_exhausted_budget_reports_not_converged(solver: Callable) -> None:
    """Solver exhausted budget reports not converged."""
    result = solver(MODELS["decay"], xdata=ARR_X, ydata=ARR_NOISY, p0=ARR_START, max_iter=1)
    assert result.converged is False


def test_levenberg_marquardt_huge_damping_does_not_report_convergence() -> None:
    """Levenberg marquardt huge damping does not report convergence."""
    result = levenberg_marquardt(
        MODELS["decay"], xdata=ARR_X, ydata=ARR_NOISY, p0=ARR_START, damping=1e16, max_iter=1
    )
    assert result.converged is False


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_levenberg_marquardt_rejects_a_step_into_a_non_finite_region() -> None:
    """Levenberg marquardt rejects a step into a non finite region."""
    result = levenberg_marquardt(MODELS["root"], xdata=[1.0, 2.0], ydata=[0.1, 0.2], p0=[4.0])
    np.testing.assert_allclose(result.parameters, [0.01], rtol=1e-8)


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_gauss_newton_step_into_a_non_finite_region_raises() -> None:
    """Gauss newton step into a non finite region raises."""
    with pytest.raises(ValueError, match="residuals at a Gauss-Newton iterate"):
        gauss_newton(MODELS["root"], xdata=[1.0, 2.0], ydata=[0.1, 0.2], p0=[4.0])


@SOLVERS
def test_solver_unidentifiable_parameters_raise(solver: Callable) -> None:
    """Solver unidentifiable parameters raise."""
    with pytest.raises(ValueError, match="rank deficient"):
        solver(MODELS["product"], xdata=[1.0, 2.0, 3.0], ydata=[2.0, 4.0, 6.0], p0=[1.0, 2.0])


@SOLVERS
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"xdata": [0.0, np.nan, 2.0]}, "xdata must be finite"),
        ({"ydata": [1.0, np.inf, 2.0]}, "ydata must be finite"),
        ({"p0": [np.nan, 1.0]}, "p0 must be finite"),
        ({"ydata": [[1.0, 2.0, 3.0]]}, "ydata must have shape"),
        ({"p0": [[1.0, 1.0]]}, "p0 must have shape"),
        ({"p0": []}, "at least one parameter"),
        ({"ydata": [1.0]}, "as many observations"),
        ({"tol": 0.0}, "tol must be positive"),
        ({"tol": np.inf}, "tol must be positive"),
        ({"max_iter": 0}, "max_iter at least 1"),
    ],
)
def test_solver_invalid_input_raises(*, solver: Callable, changes: dict, message: str) -> None:
    """Solver invalid input raises."""
    dict_args = {"xdata": [0.0, 1.0, 2.0], "ydata": [1.0, 2.0, 2.5], "p0": [1.0, 1.0]}
    with pytest.raises(ValueError, match=message):
        solver(MODELS["line"], **(dict_args | changes))


@SOLVERS
@pytest.mark.parametrize(
    ("model", "jac", "message"),
    [
        (lambda x, p: x[:2], None, "model.*must have shape"),
        (lambda x, p: x * np.nan, None, "residuals at p0"),
        (MODELS["line"], lambda x, p: np.ones((3, 1)), "jac.*must have shape"),
        (MODELS["line"], lambda x, p: np.full((3, 2), np.inf), "Jacobian must be finite"),
    ],
)
def test_solver_invalid_callable_output_raises(
    *, solver: Callable, model: Callable, jac: Callable | None, message: str
) -> None:
    """Solver invalid callable output raises."""
    with pytest.raises(ValueError, match=message):
        solver(model, xdata=[0.0, 1.0, 2.0], ydata=[1.0, 2.0, 2.5], p0=[1.0, 1.0], jac=jac)


@SOLVERS
@pytest.mark.parametrize(
    ("model", "jac"),
    [
        (lambda x, p: MODELS["line"](x, p) + 1j, None),
        (lambda x, p: MODELS["line"](x, p).astype(np.complex128), None),
        (MODELS["line"], lambda x, p: MODELS["line_jacobian"](x, p) + 0j),
    ],
    ids=["model", "model-zero-imaginary", "jacobian"],
)
def test_solver_complex_callable_output_raises(
    *, solver: Callable, model: Callable, jac: Callable | None
) -> None:
    """A model or Jacobian returning complex values is refused."""
    with pytest.raises(TypeError, match="complex values are not accepted"):
        solver(model, xdata=[0.0, 1.0, 2.0], ydata=[1.0, 2.0, 2.5], p0=[1.0, 1.0], jac=jac)


@pytest.mark.parametrize("damping", [0.0, -1.0, np.inf, np.nan])
def test_levenberg_marquardt_invalid_damping_raises(damping: float) -> None:
    """Levenberg marquardt invalid damping raises."""
    with pytest.raises(ValueError, match="damping"):
        levenberg_marquardt(MODELS["line"], xdata=[0, 1], ydata=[0, 1], p0=[0, 0], damping=damping)


def test_fit_leaves_the_starting_vector_untouched() -> None:
    """Fit leaves the starting vector untouched."""
    arr_p0 = ARR_START.copy()
    gauss_newton(MODELS["decay"], xdata=ARR_X, ydata=ARR_NOISY, p0=arr_p0)
    np.testing.assert_array_equal(arr_p0, ARR_START)


def test_result_rejects_reassignment() -> None:
    """Result rejects reassignment."""
    result = gauss_newton(MODELS["line"], xdata=[0.0, 1.0], ydata=[1.0, 3.0], p0=[0.0, 0.0])
    with pytest.raises(AttributeError):
        result.converged = False  # type: ignore[misc]


def _double_in_place(x: np.ndarray) -> np.ndarray:
    """Double ``x`` in place and return it."""
    x *= 2
    return x


@SOLVERS
def test_solver_callback_mutating_xdata_does_not_change_the_fit(solver: Callable) -> None:
    """Solver callback mutating xdata does not change the fit."""
    result = solver(
        lambda x, p: p[0] + p[1] * _double_in_place(x) / 2,
        xdata=ARR_X.copy(),
        ydata=1 + 2 * ARR_X,
        p0=[0.0, 0.0],
    )
    np.testing.assert_allclose(result.parameters, [1.0, 2.0], rtol=1e-8)


@SOLVERS
def test_solver_callback_mutating_xdata_leaves_the_caller_array(solver: Callable) -> None:
    """Solver callback mutating xdata leaves the caller array."""
    arr_x = ARR_X.copy()
    solver(
        lambda x, p: p[0] + p[1] * _double_in_place(x),
        xdata=arr_x,
        ydata=ARR_CLEAN,
        p0=[0.0, 0.0],
    )
    np.testing.assert_array_equal(arr_x, ARR_X)


@SOLVERS
def test_solver_callbacks_reusing_a_buffer_match_scipy(solver: Callable) -> None:
    """Solver callbacks reusing a buffer match scipy."""
    arr_out = np.empty_like(ARR_X)
    arr_jac = np.empty((ARR_X.size, 3))
    result = solver(
        lambda x, p: np.add(p[0] * np.exp(-p[1] * x), p[2], out=arr_out),
        xdata=ARR_X,
        ydata=ARR_NOISY,
        p0=ARR_START,
        jac=lambda x, p: np.add(MODELS["decay_jacobian"](x, p), 0.0, out=arr_jac),
    )
    np.testing.assert_allclose(result.parameters, _scipy_fit()[0], rtol=1e-7)


@SOLVERS
@pytest.mark.parametrize("start", [2e-7, 1.2e-7, 5e-8])
def test_solver_step_too_large_does_not_report_convergence(
    *, solver: Callable, start: float
) -> None:
    """Solver step too large does not report convergence."""
    arr_x = np.linspace(0, 3e7, 30)
    arr_y = np.exp(-1e-7 * arr_x) + 0.01 * np.sin(np.arange(30))
    bool_converged = False
    with contextlib.suppress(ValueError):
        bool_converged = solver(
            lambda x, p: np.exp(-p[0] * x), xdata=arr_x, ydata=arr_y, p0=[start]
        ).converged
    assert bool_converged is False


def test_levenberg_marquardt_exhausted_budget_at_rank_deficient_iterate_returns() -> None:
    """Levenberg marquardt exhausted budget at rank deficient iterate returns."""
    result = levenberg_marquardt(
        MODELS["product"], xdata=[1.0, 2.0, 3.0], ydata=[2.0, 4.1, 5.9], p0=[1.0, 1.0]
    )
    assert (result.converged, bool(np.isinf(result.covariance).all())) == (False, True)


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_levenberg_marquardt_rejects_a_step_with_a_non_finite_jacobian() -> None:
    """Levenberg marquardt rejects a step with a non finite jacobian."""
    arr_x = np.array([1.0, 2.0, 3.0])
    result = levenberg_marquardt(MODELS["root"], xdata=arr_x, ydata=1e-3 * arr_x, p0=[4.0])
    assert (result.converged, bool(0 < result.parameters[0] < 1e-2)) == (False, True)


def _accepts_dependent_columns(solver: Callable, *, seed: int) -> bool:
    """Whether a fit with exactly dependent analytic columns gets a finite covariance."""
    rng = np.random.default_rng(seed)
    arr_a, arr_b = rng.standard_normal((2, 3))
    columns = np.column_stack((arr_a, arr_b, 3 * arr_a - 2 * arr_b))
    with contextlib.suppress(ValueError):
        result = solver(
            lambda x, p: columns @ p,
            xdata=arr_a,
            ydata=rng.standard_normal(3),
            p0=[0.0, 0.0, 0.0],
            jac=lambda x, p: columns,
            max_iter=1,
        )
        return bool(np.isfinite(result.covariance).all())
    return False


@SOLVERS
def test_solver_dependent_analytic_columns_at_small_size_raise(solver: Callable) -> None:
    """Solver dependent analytic columns at small size raise."""
    assert not any(_accepts_dependent_columns(solver, seed=seed) for seed in range(300))


@pytest.mark.parametrize("offset", [0.0, 1e3])
def test_levenberg_marquardt_noisy_data_with_an_offset_converges(offset: float) -> None:
    """Levenberg marquardt noisy data with an offset converges."""
    arr_x = np.linspace(0, 1, 30)
    list_converged = [
        levenberg_marquardt(
            MODELS["line"],
            xdata=arr_x,
            ydata=offset + 2 * arr_x + np.random.default_rng(seed).standard_normal(30),
            p0=[offset, 2.4],
        ).converged
        for seed in range(20)
    ]
    assert all(list_converged)


def _is_wrong_convergence(solver: Callable, *, seed: int) -> bool:
    """Whether a line with a 1e12 offset is reported converged far from its slope."""
    arr_x = np.linspace(0, 1, 30)
    arr_noise = np.random.default_rng(seed).standard_normal(30)
    with contextlib.suppress(ValueError):
        result = solver(
            MODELS["line"], xdata=arr_x, ydata=1e12 + 2 * arr_x + arr_noise, p0=[1e12, 2.4]
        )
        return bool(result.converged and abs(result.parameters[1] - 2) > 2)
    return False


@SOLVERS
def test_solver_huge_offset_does_not_report_a_wrong_convergence(solver: Callable) -> None:
    """Solver huge offset does not report a wrong convergence."""
    assert not any(_is_wrong_convergence(solver, seed=seed) for seed in range(20))


@SOLVERS
def test_solver_model_that_holds_the_data_converges_on_zero_ydata(solver: Callable) -> None:
    """Solver model that holds the data converges on zero ydata."""
    arr_x = np.linspace(0, 1, 20)
    list_converged = [
        solver(
            lambda x, p, s=slope: p[0] + p[1] * x - s * x,
            xdata=arr_x,
            ydata=np.zeros(20),
            p0=np.random.default_rng(seed).uniform(-1, 1, 2),
        ).converged
        for seed, slope in enumerate(np.linspace(1, 3, 50))
    ]
    assert all(list_converged)


def test_levenberg_marquardt_hopeless_offset_stops_early() -> None:
    """Levenberg marquardt hopeless offset stops early."""
    arr_x = np.linspace(0, 1, 20)
    arr_y = 1e8 + 2 * arr_x + np.random.default_rng(1).standard_normal(20)
    result = levenberg_marquardt(MODELS["line"], xdata=arr_x, ydata=arr_y, p0=[1e8, 2.4])
    assert (result.converged, result.iterations < 20) == (False, True)


def test_results_compare_by_identity() -> None:
    """Results compare by identity."""
    result = gauss_newton(MODELS["line"], xdata=[0.0, 1.0], ydata=[1.0, 3.0], p0=[0.0, 0.0])
    other = gauss_newton(MODELS["line"], xdata=[0.0, 1.0], ydata=[1.0, 3.0], p0=[0.0, 0.0])
    assert result != other
