"""Gradient descent against closed forms and ``scipy.optimize.minimize``."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest
from scipy.optimize import minimize

from puremaths.numerical.gradient_descent import gradient_descent


INT_SEEDS = 12
INT_MIN_CONVERGED = 10
ARR_TARGET = np.array([1.0, -2.0])


def _bowl(x: np.ndarray) -> float:
    """Squared distance to ``ARR_TARGET``."""
    return float(np.sum((x - ARR_TARGET) ** 2))


def _convex(x: np.ndarray, *, root: np.ndarray, linear: np.ndarray) -> float:
    """Strictly convex function: a quadratic, exponentials and a linear term."""
    return float(np.sum((root @ x) ** 2) + np.sum(np.exp(x)) + linear @ x)


def _gap(seed: int) -> float | None:
    """Return the distance to ``scipy``'s minimiser of a random convex function, if converged."""
    rng = np.random.default_rng(seed)
    func = partial(
        _convex,
        root=rng.standard_normal((3, 3)) + 2 * np.eye(3),
        linear=rng.standard_normal(3),
    )
    result = gradient_descent(func, array_x0=rng.standard_normal(3))
    oracle = minimize(func, np.zeros(3), method="BFGS", options={"gtol": 1e-9})
    return float(np.abs(result.minimum - oracle.x).max()) if result.converged else None


def test_gradient_descent_random_convex_functions_match_scipy() -> None:
    """Gradient descent random convex functions match scipy."""
    list_gaps = [_gap(seed) for seed in range(INT_SEEDS)]
    list_converged = [gap for gap in list_gaps if gap is not None]
    assert (len(list_converged) >= INT_MIN_CONVERGED, max(list_converged) < 1e-5) == (True, True)


@pytest.mark.parametrize("gradient", [None, lambda x: 2 * (x - ARR_TARGET)])
def test_gradient_descent_bowl_reaches_the_target(gradient: Callable | None) -> None:
    """Gradient descent bowl reaches the target."""
    result = gradient_descent(_bowl, array_x0=[5.0, 5.0], fn_gradient=gradient)
    np.testing.assert_allclose(result.minimum, ARR_TARGET, atol=1e-6)


def test_gradient_descent_start_at_minimum_takes_no_step() -> None:
    """Gradient descent start at minimum takes no step."""
    result = gradient_descent(_bowl, array_x0=ARR_TARGET)
    assert (result.converged, result.iterations, result.value) == (True, 0, 0.0)


def test_gradient_descent_exhausted_budget_reports_not_converged() -> None:
    """Gradient descent exhausted budget reports not converged."""
    result = gradient_descent(
        lambda x: float(100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2),
        array_x0=[-1.2, 1.0],
        int_max_iterations=3,
    )
    assert (result.converged, result.iterations) == (False, 3)


def test_gradient_descent_unbounded_function_reports_not_converged() -> None:
    """Gradient descent unbounded function reports not converged."""
    result = gradient_descent(lambda x: float(x[0]), array_x0=[0.0], int_max_iterations=50)
    assert result.converged is False


def test_gradient_descent_wrong_gradient_stalls_without_converging() -> None:
    """Gradient descent wrong gradient stalls without converging."""
    result = gradient_descent(_bowl, array_x0=[5.0, 5.0], fn_gradient=lambda x: ARR_TARGET - x)
    assert (result.converged, result.iterations) == (False, 0)


def test_gradient_descent_rejects_a_trial_outside_the_domain() -> None:
    """Gradient descent rejects a trial outside the domain."""
    result = gradient_descent(
        lambda x: float(x[0] - np.log(x[0])) if x[0] > 0 else np.nan,
        array_x0=[3.0],
        fn_gradient=lambda x: 1 - 1 / x,
    )
    np.testing.assert_allclose(result.minimum, [1.0], atol=1e-5)


def test_gradient_descent_well_narrower_than_the_step_is_not_converged() -> None:
    """Gradient descent well narrower than the step is not converged."""
    result = gradient_descent(
        lambda x: float(-np.exp(-(((x[0] - 1.0) / 4e-6) ** 2))),
        array_x0=[1.000002],
        int_max_iterations=1,
    )
    assert result.converged is False


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"array_x0": []}, "array_x0"),
        ({"array_x0": [np.inf, 0.0]}, "array_x0"),
        ({"array_x0": [[1.0, 2.0]]}, "array_x0"),
        ({"float_tolerance": 0.0}, "float_tolerance"),
        ({"int_max_iterations": 0}, "int_max_iterations"),
        ({"fn_function": lambda x: x}, "scalar"),
        ({"fn_function": lambda x: np.nan}, "finite at array_x0"),
        ({"fn_gradient": lambda x: x[:1]}, "fn_gradient"),
    ],
)
def test_gradient_descent_invalid_input_raises(*, changes: dict, message: str) -> None:
    """Gradient descent invalid input raises."""
    dict_arguments = {"fn_function": _bowl, "array_x0": [0.0, 0.0]} | changes
    with pytest.raises(ValueError, match=message):
        gradient_descent(dict_arguments.pop("fn_function"), **dict_arguments)


@pytest.mark.parametrize(
    "changes",
    [{"fn_function": lambda x: np.complex128(1j)}, {"fn_gradient": lambda x: x + 1j}],
)
def test_gradient_descent_complex_callback_raises(*, changes: dict) -> None:
    """Gradient descent complex callback raises."""
    dict_arguments = {"fn_function": _bowl, "array_x0": [0.0, 0.0]} | changes
    with pytest.raises(TypeError, match="complex values"):
        gradient_descent(dict_arguments.pop("fn_function"), **dict_arguments)
