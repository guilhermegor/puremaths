"""Active-set quadratic programs against closed forms and ``scipy.optimize.minimize``."""

import contextlib

import numpy as np
import pytest
from scipy.optimize import linprog, minimize

from puremaths.numerical.quadratic_programming import QuadraticProgramResult, active_set


INT_SEEDS = 120
INT_MIN_COMPARED = 80
ARR_COVARIANCE = np.array([[0.04, 0.006], [0.006, 0.09]])


def _random_program(seed: int) -> dict:
    """Return a feasible program; every third ``Q`` is singular and every fourth ``A`` repeats."""
    rng = np.random.default_rng(seed)
    int_n = int(rng.integers(2, 7))
    int_m = int(rng.integers(0, int_n))
    arr_root = rng.standard_normal((int_n - (seed % 3 == 0), int_n))
    arr_a = rng.standard_normal((int_m, int_n))
    arr_a = np.vstack((arr_a, arr_a[: int(seed % 4 == 0)]))
    arr_inside = rng.uniform(-0.5, 0.5, int_n)
    return {
        "array_matrix": arr_root.T @ arr_root,
        "array_linear": rng.standard_normal(int_n),
        "array_coefficients": arr_a,
        "array_constants": arr_a @ arr_inside,
        "array_lower": np.full(int_n, -1.0),
        "array_upper": np.full(int_n, 1.0),
    }


def _oracle_value(program: dict) -> float | None:
    """Return the objective ``scipy`` reaches, or ``None`` when it does not report success."""
    arr_q, arr_c = program["array_matrix"], program["array_linear"]
    arr_a, arr_b = program["array_coefficients"], program["array_constants"]
    result = minimize(
        lambda x: 0.5 * x @ arr_q @ x + arr_c @ x,
        np.zeros(arr_c.size),
        jac=lambda x: arr_q @ x + arr_c,
        method="SLSQP",
        bounds=list(zip(program["array_lower"], program["array_upper"], strict=True)),
        constraints={"type": "eq", "fun": lambda x: arr_a @ x - arr_b, "jac": lambda x: arr_a},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    bool_feasible = np.max(np.abs(arr_a @ result.x - arr_b), initial=0.0) < 1e-7
    return float(result.fun) if result.success and bool_feasible else None


def _violation(program: dict, *, result: QuadraticProgramResult) -> float:
    """Return the worst violation of the optimality conditions by ``result``."""
    arr_x, arr_z = result.minimum, result.bound_multipliers
    arr_a = program["array_coefficients"]
    arr_stationary = (
        program["array_matrix"] @ arr_x
        + program["array_linear"]
        + arr_a.T @ result.equality_multipliers
        + arr_z
    )
    return float(
        max(
            np.abs(arr_stationary).max(),
            np.abs(arr_a @ arr_x - program["array_constants"]).max(initial=0.0),
            (program["array_lower"] - arr_x).max(),
            (arr_x - program["array_upper"]).max(),
            np.abs(np.minimum(arr_z, 0) * (arr_x - program["array_lower"])).max(),
            np.abs(np.maximum(arr_z, 0) * (program["array_upper"] - arr_x)).max(),
        )
    )


def _gap(seed: int) -> float | None:
    """Return the worst of the KKT violation and the excess over ``scipy``, if comparable."""
    program = _random_program(seed)
    result = active_set(**program)
    float_oracle = _oracle_value(program)
    return (
        None
        if float_oracle is None or not result.converged
        else max(_violation(program, result=result), result.value - float_oracle)
    )


def test_active_set_random_programs_meet_the_conditions_and_scipy() -> None:
    """Active set random programs meet the conditions and scipy."""
    list_gaps = [_gap(seed) for seed in range(INT_SEEDS)]
    list_compared = [gap for gap in list_gaps if gap is not None]
    assert (len(list_compared) >= INT_MIN_COMPARED, max(list_compared) < 1e-6) == (True, True)


def test_active_set_two_asset_minimum_variance_matches_closed_form() -> None:
    """Active set two asset minimum variance matches closed form."""
    result = active_set(
        ARR_COVARIANCE,
        array_linear=[0.0, 0.0],
        array_coefficients=[[1.0, 1.0]],
        array_constants=[1.0],
        array_lower=[0.0, 0.0],
    )
    float_first = (0.09 - 0.006) / (0.04 + 0.09 - 2 * 0.006)
    np.testing.assert_allclose(result.minimum, [float_first, 1 - float_first], rtol=1e-12)


def test_active_set_linear_program_matches_scipy_on_a_degenerate_vertex() -> None:
    """Active set linear program matches scipy on a degenerate vertex."""
    arr_c = np.array([-0.75, 150.0, -0.02, 6.0, 0.0, 0.0, 0.0])
    arr_a = np.array(
        [
            [0.25, -60.0, -0.04, 9.0, 1.0, 0.0, 0.0],
            [0.5, -90.0, -0.02, 3.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ]
    )
    arr_b = np.array([0.0, 0.0, 1.0])
    result = active_set(
        np.zeros((7, 7)),
        array_linear=arr_c,
        array_coefficients=arr_a,
        array_constants=arr_b,
        array_lower=np.zeros(7),
    )
    float_oracle = linprog(arr_c, A_eq=arr_a, b_eq=arr_b).fun
    assert result.value == pytest.approx(float_oracle, rel=1e-9)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_active_set_objective_scale_does_not_move_the_minimum(scale: float) -> None:
    """Active set objective scale does not move the minimum."""
    result = active_set(
        scale * np.eye(2), array_linear=[-scale, -3 * scale], array_upper=[2.0, 2.0]
    )
    np.testing.assert_allclose(result.minimum, [1.0, 2.0], rtol=1e-12)


def test_active_set_singular_quadratic_with_a_flat_valley_returns_a_minimiser() -> None:
    """Active set singular quadratic with a flat valley returns a minimiser."""
    result = active_set([[1.0, -1.0], [-1.0, 1.0]], array_linear=[0.0, 0.0])
    assert result.value == 0.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"array_coefficients": [[1.0, 1.0]], "array_constants": [3.0], "array_upper": [1, 1]},
            "infeasible",
        ),
        (
            {"array_coefficients": [[1.0, 1.0], [2.0, 2.0]], "array_constants": [1.0, 3.0]},
            "infeasible",
        ),
        ({"array_coefficients": [[0.0, 0.0]], "array_constants": [1.0]}, "infeasible"),
        ({"array_lower": [2.0, 0.0], "array_upper": [1.0, 1.0]}, "infeasible"),
        ({"array_matrix": [[0.0, 0.0], [0.0, 0.0]]}, "unbounded"),
        ({"array_matrix": [[1.0, -1.0], [-1.0, 1.0]]}, "unbounded"),
        ({"array_matrix": [[1.0, 0.0], [0.0, -1.0]]}, "semi-definite"),
        ({"array_matrix": [[0.0, 1.0], [1.0, 0.0]]}, "semi-definite"),
        ({"array_matrix": [[1.0, 1.0], [0.0, 1.0]]}, "symmetric"),
        ({"array_matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]}, "array_matrix must be finite"),
        ({"array_linear": [1.0]}, "array_linear"),
        ({"array_linear": [np.nan, 1.0]}, "array_linear"),
        ({"array_constants": [1.0]}, "together"),
        ({"array_lower": [0.0]}, "shape"),
        ({"array_lower": [np.nan, 0.0]}, "invalid bounds"),
        ({"float_tolerance": 0.0}, "float_tolerance"),
        ({"int_max_iterations": 0}, "int_max_iterations"),
    ],
)
def test_active_set_invalid_program_raises(*, changes: dict, message: str) -> None:
    """Active set invalid program raises."""
    dict_program = {"array_matrix": [[1.0, 0.0], [0.0, 1.0]], "array_linear": [-1.0, -2.0]}
    with pytest.raises(ValueError, match=message):
        active_set(**(dict_program | changes))


def test_active_set_exhausted_budget_returns_no_point() -> None:
    """Active set exhausted budget returns no point."""
    result = active_set(
        np.eye(3), array_linear=[-5.0, -5.0, -5.0], array_upper=[1, 2, 3], int_max_iterations=1
    )
    assert (result.converged, bool(np.isnan(result.minimum).all())) == (False, True)


def test_active_set_never_returns_an_unchecked_point_at_any_budget() -> None:
    """Active set never returns an unchecked point at any budget."""
    program = _random_program(7)
    list_results = [
        active_set(**program, int_max_iterations=int_budget) for int_budget in range(1, 25)
    ]
    list_worst = [_violation(program, result=r) for r in list_results if r.converged]
    assert max(list_worst) < 1e-8


def test_active_set_leaves_the_inputs_untouched() -> None:
    """Active set leaves the inputs untouched."""
    arr_c = np.array([-1.0, -2.0])
    with contextlib.suppress(ValueError):
        active_set(np.eye(2), array_linear=arr_c, array_upper=arr_c + 5)
    np.testing.assert_array_equal(arr_c, [-1.0, -2.0])


@pytest.mark.parametrize(
    ("quadratic", "linear", "expected"),
    [
        ([1e12, 1.0], [0.0, -1.0], [0.0, 1.0]),
        ([1e6, 1e-6], [0.0, -1e-6], [0.0, 1.0]),
        ([1.0, 1.0], [1e12, -1.0], [-1e12, 1.0]),
    ],
)
def test_active_set_mixed_scales_find_the_minimiser(
    *, quadratic: list, linear: list, expected: list
) -> None:
    """Active set mixed scales find the minimiser."""
    result = active_set(np.diag(quadratic), array_linear=linear)
    np.testing.assert_allclose(result.minimum, expected, rtol=1e-12)


def _mixed_scale_gap(seed: int) -> float | None:
    """Solve one program in natural units and compare with the same program rescaled.

    The reference is the answer in natural units, where every variable has scale 1.
    """
    program = _random_program(3 * seed + 1)
    rng = np.random.default_rng(seed)
    arr_s = 10.0 ** rng.integers(-6, 7, program["array_linear"].size)
    reference = active_set(**program)
    result = active_set(
        program["array_matrix"] * np.outer(arr_s, arr_s),
        array_linear=program["array_linear"] * arr_s,
        array_coefficients=program["array_coefficients"] * arr_s,
        array_constants=program["array_constants"],
        array_lower=program["array_lower"] / arr_s,
        array_upper=program["array_upper"] / arr_s,
    )
    return (
        float(np.abs(result.minimum * arr_s - reference.minimum).max())
        if result.converged and reference.converged
        else None
    )


def test_active_set_mixed_scale_programs_match_their_natural_units() -> None:
    """Active set mixed scale programs match their natural units."""
    list_gaps = [_mixed_scale_gap(seed) for seed in range(INT_SEEDS)]
    list_compared = [gap for gap in list_gaps if gap is not None]
    assert (len(list_compared) >= 110, max(list_compared) < 1e-6) == (True, True)
