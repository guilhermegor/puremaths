"""Scalar and vector root finders against textbook values, bracket guards and flags."""

from collections.abc import Callable
from contextlib import suppress
from functools import partial
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from puremaths.numerical.root_finding import (
    RootResult,
    bisection,
    brent,
    newton_raphson,
    newton_system,
    secant,
)


FLOAT_YIELD = 0.0852736277085477
FLOAT_CUBIC_ROOT = 2.0945514815423265


def _bond_gap(rate: float) -> float:
    """Price of the GFP 4-year 7% bond at ``rate`` minus its market price of 950."""
    return (
        70 / (1 + rate)
        + 70 / (1 + rate) ** 2
        + 70 / (1 + rate) ** 3
        + 1070 / (1 + rate) ** 4
        - 950
    )


def _bond_slope(rate: float) -> float:
    """Analytic derivative of ``_bond_gap``."""
    return (
        -70 / (1 + rate) ** 2
        - 140 / (1 + rate) ** 3
        - 210 / (1 + rate) ** 4
        - 4280 / (1 + rate) ** 5
    )


def _square_gap(x: float) -> float:
    """``x**2 - 2``, whose positive root is the square root of two."""
    return x * x - 2


def _cubic(x: float) -> float:
    """Wallis' cubic ``x**3 - 2x - 5``."""
    return x**3 - 2 * x - 5


def _solve_bisection(func: Callable, *, low: float, high: float, tol: float = 1e-12) -> RootResult:
    return bisection(func, low=low, high=high, tol=tol)


def _solve_brent(func: Callable, *, low: float, high: float, tol: float = 1e-12) -> RootResult:
    return brent(func, low=low, high=high, tol=tol)


def _solve_newton(func: Callable, *, low: float, high: float, tol: float = 1e-12) -> RootResult:
    return newton_raphson(func, x0=0.5 * (low + high), tol=tol)


def _solve_secant(func: Callable, *, low: float, high: float, tol: float = 1e-12) -> RootResult:
    return secant(func, x0=low, x1=high, tol=tol)


def _solve_system(func: Callable, *, low: float, high: float, tol: float) -> object:
    return newton_system(lambda v: [func(v[0])], x0=[low], tol=tol)


LIST_SOLVERS = [_solve_bisection, _solve_brent, _solve_newton, _solve_secant]


@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_find_bond_yield(solver: Callable) -> None:
    """Every solver recovers the 4-year bond yield, 8.527362770854770 percent."""
    assert solver(_bond_gap, low=0.01, high=0.5).root == pytest.approx(FLOAT_YIELD, abs=1e-9)


@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_find_wallis_cubic_root(solver: Callable) -> None:
    """Every solver recovers the real root 2.0945514815423265 of x**3 - 2x - 5."""
    assert solver(_cubic, low=2.0, high=3.0).root == pytest.approx(FLOAT_CUBIC_ROOT, abs=1e-9)


@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_report_convergence(solver: Callable) -> None:
    """A well-posed problem sets the convergence flag."""
    assert solver(_square_gap, low=1.0, high=2.0).converged is True


@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_residual_is_small(solver: Callable) -> None:
    """The residual at the returned root is within tolerance."""
    assert abs(_square_gap(solver(_square_gap, low=1.0, high=2.0).root)) < 1e-9


@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_count_iterations(solver: Callable) -> None:
    """At least one iteration is needed when no endpoint is a root."""
    assert solver(_square_gap, low=1.0, high=2.0).iterations >= 1


@pytest.mark.parametrize("solver", [bisection, brent])
def test_bracketing_solvers_raise_without_sign_change(solver: Callable) -> None:
    """x**2 + 1 has no sign change on [0, 1], so a bracketing solver refuses it."""
    with pytest.raises(ValueError, match="sign change"):
        solver(lambda x: x * x + 1, low=0.0, high=1.0)


@pytest.mark.parametrize("solver", [bisection, brent])
def test_bracketing_solvers_accept_reversed_bracket(solver: Callable) -> None:
    """Swapping the endpoints gives the same root."""
    assert solver(_square_gap, low=2.0, high=1.0).root == pytest.approx(2**0.5, abs=1e-9)


@pytest.mark.parametrize("solver", [bisection, brent])
def test_bracketing_solvers_return_endpoint_root(solver: Callable) -> None:
    """An endpoint that is exactly a root is returned as is."""
    assert solver(lambda x: x * x - 4, low=2.0, high=3.0).root == 2.0


def test_bisection_root_stays_inside_bracket() -> None:
    """The midpoint iterates never leave the bracket, even with a loose tolerance."""
    float_root = bisection(_cubic, low=2.0, high=3.0, tol=1e-2).root
    assert 2.0 <= float_root <= 3.0


def test_bisection_halves_the_bracket() -> None:
    """Nine halvings of a unit bracket leave a half-width of exactly 1/1024."""
    assert bisection(_square_gap, low=1.0, high=2.0, tol=1.0 / 1024).iterations == 9


def test_bisection_flags_exhausted_iterations() -> None:
    """Three halvings cannot reach 1e-12, so the flag is False."""
    assert bisection(_square_gap, low=1.0, high=2.0, max_iter=3).converged is False


def test_newton_finite_difference_matches_analytic_derivative() -> None:
    """The central difference reproduces the analytic-derivative yield."""
    float_analytic = newton_raphson(_bond_gap, x0=0.05, deriv=_bond_slope).root
    assert newton_raphson(_bond_gap, x0=0.05).root == pytest.approx(float_analytic, abs=1e-9)


def test_newton_quadratic_convergence_iteration_count() -> None:
    """Newton on x**2 - 2 from 1.5 hits 1e-12 within five steps."""
    assert newton_raphson(_square_gap, x0=1.5, deriv=lambda x: 2 * x).iterations <= 5


def test_newton_zero_derivative_raises() -> None:
    """A flat start (x**2 at 0 has slope 0 while f = -2 is not a root) cannot step."""
    with pytest.raises(ValueError, match="derivative"):
        newton_raphson(_square_gap, x0=0.0, deriv=lambda x: 2 * x)


def test_secant_equal_starts_raise() -> None:
    """Two identical starting points give no secant slope."""
    with pytest.raises(ValueError, match="distinct"):
        secant(_square_gap, x0=1.0, x1=1.0)


def test_secant_flat_chord_raises() -> None:
    """Equal function values at the two points give a zero-slope chord."""
    with pytest.raises(ValueError, match="slope"):
        secant(lambda x: x * x - 4, x0=-1.0, x1=1.0)


@pytest.mark.parametrize("float_tol", [0.0, -1e-9])
def test_non_positive_tolerance_raises(float_tol: float) -> None:
    """A tolerance must be positive."""
    with pytest.raises(ValueError, match="tol"):
        bisection(_square_gap, low=1.0, high=2.0, tol=float_tol)


def test_non_positive_max_iter_raises() -> None:
    """At least one iteration must be allowed."""
    with pytest.raises(ValueError, match="max_iter"):
        brent(_square_gap, low=1.0, high=2.0, max_iter=0)


def _circle_and_line(v: np.ndarray) -> np.ndarray:
    return np.array([v[0] ** 2 + v[1] ** 2 - 4, v[0] - v[1]])


def _circle_and_line_jacobian(v: np.ndarray) -> np.ndarray:
    return np.array([[2 * v[0], 2 * v[1]], [1.0, -1.0]])


def _swapped_linear(v: np.ndarray) -> np.ndarray:
    return np.array([v[1] - 1.0, v[0] - 2.0])


def _flat_system(v: np.ndarray) -> np.ndarray:
    return np.array([v[0] + v[1] - 1.0, 2 * v[0] + 2 * v[1] - 2.0])


def test_newton_system_circle_and_line_root() -> None:
    """x^2 + y^2 = 4 and x = y meet at (sqrt 2, sqrt 2)."""
    result = newton_system(_circle_and_line, x0=[1.0, 1.0], jac=_circle_and_line_jacobian)
    np.testing.assert_allclose(result.root, [2**0.5, 2**0.5], atol=1e-9)


def test_newton_system_finite_difference_jacobian_matches() -> None:
    """Without ``jac`` the finite-difference Jacobian reaches the same root."""
    result = newton_system(_circle_and_line, x0=[1.0, 1.0])
    np.testing.assert_allclose(result.root, [2**0.5, 2**0.5], atol=1e-7)


def test_newton_system_reports_convergence() -> None:
    """A regular system sets the flag."""
    assert newton_system(_circle_and_line, x0=[1.0, 1.0]).converged is True


def test_newton_system_flags_exhausted_iterations() -> None:
    """A single iteration cannot reach the tolerance."""
    assert newton_system(_circle_and_line, x0=[1.0, 1.0], max_iter=1).converged is False


def test_newton_system_pivots_past_zero_leading_entry() -> None:
    """The Jacobian [[0, 1], [1, 0]] needs a row swap; the root is (2, 1)."""
    np.testing.assert_allclose(newton_system(_swapped_linear, x0=[0.0, 0.0]).root, [2.0, 1.0])


def test_newton_system_singular_jacobian_raises() -> None:
    """Parallel rows make the Jacobian singular."""
    with pytest.raises(ValueError, match="singular"):
        newton_system(_flat_system, x0=[0.0, 0.0])


def _large_root_gap(x: float) -> float:
    """``x**2 - 2e12``, whose positive root is about 1414213.56."""
    return x * x - 2e12


def _near_singular_pair(v: np.ndarray) -> np.ndarray:
    return np.array([0.7 * v[0] + 0.1 * v[1] - 1.0, 2.1 * v[0] + 0.3 * v[1] - 2.0])


def _near_singular_jacobian(v: np.ndarray) -> np.ndarray:
    return np.array([[0.7, 0.1], [2.1, 0.3]])


def _wrong_length_map(v: np.ndarray) -> np.ndarray:
    return np.array([v[0], v[1], 1.0])


def _wrong_shape_jacobian(v: np.ndarray) -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0]])


def _exp_gap(x: float) -> float:
    return np.exp(x) - 2


@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_converge_on_large_root(solver: Callable) -> None:
    """A root near 1.4e6 converges: the tolerance has a relative term past one ulp."""
    assert solver(_large_root_gap, low=1e6, high=2e6).converged is True


@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_accept_numpy_valued_function(solver: Callable) -> None:
    """A function returning ``np.float64`` works, giving ln 2."""
    assert solver(_exp_gap, low=0.0, high=1.0).root == pytest.approx(0.6931471805599453, abs=1e-9)


@pytest.mark.parametrize("solver", [bisection, brent])
def test_bracketing_solvers_accept_integer_bounds(solver: Callable) -> None:
    """Integer bounds are widened to float."""
    assert solver(_square_gap, low=0, high=2).root == pytest.approx(2**0.5, abs=1e-9)


def test_newton_system_near_singular_jacobian_raises() -> None:
    """Rows in the ratio 3 (not a power of two) leave a rounding residue, still singular."""
    with pytest.raises(ValueError, match="singular"):
        newton_system(_near_singular_pair, x0=[0.0, 0.0], jac=_near_singular_jacobian)


def test_newton_system_wrong_function_length_raises() -> None:
    """A map from 2 unknowns to 3 values is not square."""
    with pytest.raises(ValueError, match="shape"):
        newton_system(_wrong_length_map, x0=[0.0, 0.0])


def test_newton_system_wrong_jacobian_shape_raises() -> None:
    """A 1 x 3 Jacobian for 2 unknowns is rejected up front."""
    with pytest.raises(ValueError, match="shape"):
        newton_system(_swapped_linear, x0=[0.0, 0.0], jac=_wrong_shape_jacobian)


def test_newton_system_scalar_start_raises() -> None:
    """A scalar start is not a vector."""
    with pytest.raises(ValueError, match="shape"):
        newton_system(_swapped_linear, x0=1.0)


def test_nan_tolerance_raises() -> None:
    """NaN is not a positive tolerance."""
    with pytest.raises(ValueError, match="tol"):
        bisection(_square_gap, low=1.0, high=2.0, tol=float("nan"))


@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_match_polynomial_root_oracle(solver: Callable) -> None:
    """With ``x = 1 + r`` the bond is a quartic; numpy's eigenvalue solver is independent."""
    arr_roots = np.roots([950.0, -70.0, -70.0, -70.0, -1070.0])
    (float_oracle,) = [z.real - 1 for z in arr_roots if z.imag == 0 and z.real > 0]
    assert solver(_bond_gap, low=0.01, high=0.5).root == pytest.approx(float_oracle, abs=1e-9)


def _nan_below_zero(x: float) -> float:
    return float("nan") if x < 0 else 1.0


@pytest.mark.parametrize("solver", [bisection, brent])
def test_bracketing_solvers_reject_nan_value(solver: Callable) -> None:
    """NaN has no sign, so it must not pass for a sign change."""
    with pytest.raises(ValueError, match="NaN"):
        solver(_nan_below_zero, low=-1.0, high=1.0)


@pytest.mark.parametrize("solver", [bisection, brent])
def test_bracketing_solvers_survive_huge_endpoints(solver: Callable) -> None:
    """The endpoint sum of [1e308, 1.7e308] overflows; the root 1.5e308 is finite."""
    result = solver(lambda x: x / 1e308 - 1.5, low=1e308, high=1.7e308)
    assert (result.converged, result.root) == (True, pytest.approx(1.5e308, rel=1e-12))


def test_bisection_converges_on_large_negative_root() -> None:
    """The relative tolerance follows the iterate, not the upper end (0 here)."""
    assert bisection(lambda x: x + 1.5e16, low=-3e16, high=0.0).converged is True


@pytest.mark.parametrize("float_factor", [1e-200, 1e200])
def test_brent_is_invariant_to_function_scale(float_factor: float) -> None:
    """Residual products under- or overflow, but the root does not change."""
    result = brent(lambda x: float_factor * (x * x - 2), low=1.0, high=2.0)
    assert (result.converged, result.root) == (True, pytest.approx(2**0.5, abs=1e-9))


def test_secant_close_starts_do_not_count_as_a_step() -> None:
    """Starts 1e-13 apart are not convergence; the root of x - 1 is 1."""
    assert secant(lambda x: x - 1, x0=0.0, x1=1e-13).root == pytest.approx(1.0)


def test_secant_zero_at_first_start_stops_at_once() -> None:
    """An exact zero at ``x0`` needs no iteration."""
    assert secant(lambda x: x - 1, x0=1.0, x1=3.0) == RootResult(1.0, 0, True)


def test_newton_infinite_iterate_is_not_converged() -> None:
    """An infinite step to an infinite point must not satisfy the relative tolerance."""
    result = newton_raphson(lambda x: float("inf"), x0=1.0, deriv=lambda x: 1.0, max_iter=1)
    assert result.converged is False


def test_newton_system_tolerance_is_per_component() -> None:
    """A component at 1e16 must not loosen the tolerance of one near sqrt(2)."""
    result = newton_system(
        lambda v: [v[0] - 1e16, v[1] ** 2 - 2],
        x0=[1e16, 1.0],
        jac=lambda v: [[1.0, 0.0], [0.0, 2 * v[1]]],
    )
    assert result.root[1] == pytest.approx(2**0.5, abs=1e-9)


def test_newton_system_badly_scaled_equation_is_not_singular() -> None:
    """``diag(1e-17, 1)`` is regular; only the units of the first equation differ."""
    result = newton_system(
        lambda v: [1e-17 * (v[0] - 1), v[1] - 1],
        x0=[0.0, 0.0],
        jac=lambda v: [[1e-17, 0.0], [0.0, 1.0]],
    )
    np.testing.assert_allclose(result.root, [1.0, 1.0])


def test_secant_infinite_value_is_not_a_root() -> None:
    """``f(1000)`` overflows to inf; the zero step it would give is not convergence."""
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="slope"):
        secant(_exp_gap, x0=1000.0, x1=0.0)


def test_newton_infinite_derivative_is_not_a_root() -> None:
    """An infinite derivative gives a zero step at a point that is no root."""
    with pytest.raises(ValueError, match="slope"):
        newton_raphson(lambda x: x - 1, x0=3.0, deriv=lambda x: float("inf"))


@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_return_builtin_flag_for_numpy_function(solver: Callable) -> None:
    """``converged`` is a ``bool`` even when the function returns ``np.float64``."""
    assert solver(_exp_gap, low=0.0, high=1.0).converged is True


INT_SEEDS = 200


def _one_root_cubic(x: float, *, scale: float, root: float, shift: float, gap: float) -> float:
    """``scale * (x - root) * ((x - shift)**2 + gap)``, whose only real root is ``root``."""
    return scale * (x - root) * ((x - shift) ** 2 + gap)


def _random_problem(seed: int) -> tuple[Callable[[float], float], float, float]:
    """Build a one-real-root cubic of random scale and a random bracket around the root."""
    cls_rng = np.random.default_rng(seed)
    float_root, float_shift = (float(v) for v in cls_rng.uniform(-50.0, 50.0, size=2))
    float_gap = float(cls_rng.uniform(0.1, 100.0))
    float_scale = float(10 ** cls_rng.uniform(-6.0, 6.0) * cls_rng.choice([-1.0, 1.0]))
    float_left, float_right = (float(v) for v in cls_rng.uniform(0.01, 30.0, size=2))

    func = partial(
        _one_root_cubic, scale=float_scale, root=float_root, shift=float_shift, gap=float_gap
    )
    return func, float_root - float_left, float_root + float_right


def _attempt(solver: Callable, *, seed: int) -> RootResult | None:
    """Run the solver on the seeded problem, giving ``None`` when it refuses it."""
    func, float_low, float_high = _random_problem(seed)
    with suppress(ValueError):
        return solver(func, low=float_low, high=float_high)
    return None


def _oracle(seed: int) -> float:
    """``scipy.optimize.brentq`` on the seeded problem."""
    func, float_low, float_high = _random_problem(seed)
    return brentq(func, float_low, float_high, xtol=1e-14, maxiter=500)


def _is_wrong(solver: Callable, *, seed: int) -> bool:
    """Report whether the solver claims convergence away from the oracle root."""
    cls_result = _attempt(solver, seed=seed)
    return bool(
        cls_result
        and cls_result.converged
        and cls_result.root != pytest.approx(_oracle(seed), rel=1e-8, abs=1e-8)
    )


@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_never_disagree_with_brentq(solver: Callable) -> None:
    """On random problems a solver raises, reports not converged, or agrees with SciPy."""
    assert [seed for seed in range(INT_SEEDS) if _is_wrong(solver, seed=seed)] == []


@pytest.mark.parametrize(
    ("solver", "int_floor"),
    [(_solve_bisection, 200), (_solve_brent, 200), (_solve_newton, 150), (_solve_secant, 150)],
)
def test_scalar_solvers_converge_on_random_problems(*, solver: Callable, int_floor: int) -> None:
    """The agreement property is not vacuous: most random problems do converge."""
    list_results = [_attempt(solver, seed=seed) for seed in range(INT_SEEDS)]
    assert sum(bool(r and r.converged) for r in list_results) >= int_floor


def _residual_into(v: np.ndarray, *, buffer: np.ndarray) -> np.ndarray:
    """Write ``v - (1, 2)`` into ``buffer`` and return that same array."""
    buffer[:] = v - np.array([1.0, 2.0])
    return buffer


def test_newton_system_accepts_function_reusing_its_output_buffer() -> None:
    """The finite difference must not subtract the buffer from itself."""
    func = partial(_residual_into, buffer=np.zeros(2))
    np.testing.assert_allclose(newton_system(func, x0=[0.0, 0.0]).root, [1.0, 2.0])


def test_newton_system_root_does_not_alias_the_start() -> None:
    """A start that is already the root is returned as a copy."""
    arr_x0 = np.array([1.0, 2.0])
    cls_result = newton_system(lambda v: v - np.array([1.0, 2.0]), x0=arr_x0)
    assert not np.shares_memory(cls_result.root, arr_x0)


def _doubled_in_place(v: np.ndarray) -> np.ndarray:
    """``2v - 4``, computed by overwriting the argument."""
    v *= 2.0
    return v - 4.0


def test_newton_system_survives_function_changing_its_argument() -> None:
    """The solver's iterate is not the callback's to change; the root is 2."""
    result = newton_system(_doubled_in_place, x0=[0.0], jac=lambda v: [[2.0]])
    np.testing.assert_allclose(result.root, [2.0])


def _jacobian_zeroing_its_argument(v: np.ndarray) -> list[list[float]]:
    """Return the Jacobian of ``v - 2`` after overwriting the argument."""
    v[:] = 0.0
    return [[1.0]]


def test_newton_system_survives_jacobian_changing_its_argument() -> None:
    """A Jacobian that overwrites its argument does not move the iterate."""
    result = newton_system(lambda v: v - 2.0, x0=[5.0], jac=_jacobian_zeroing_its_argument)
    np.testing.assert_allclose(result.root, [2.0])


def _tiny_cube_gap(x: float) -> float:
    """``x**3 - 1e-24``, whose root is 1e-8."""
    return x**3 - 1e-24


def test_newton_finite_difference_finds_root_near_zero() -> None:
    """A step wider than the root gave a slope a thousand times too steep."""
    result = newton_raphson(_tiny_cube_gap, x0=1e-6, max_iter=100000)
    assert (result.root, result.converged) == (pytest.approx(1e-8, rel=1e-3), True)


def test_newton_system_finite_difference_finds_root_near_zero() -> None:
    """The Jacobian takes the same relative step."""
    result = newton_system(lambda v: v**3 - 1e-24, x0=[1e-6])
    assert (result.root[0], result.converged) == (pytest.approx(1e-8, rel=1e-3), True)


def test_newton_finite_difference_stays_inside_the_domain() -> None:
    """``log`` near zero is never sampled at a negative number."""
    result = newton_raphson(lambda x: math.log(x) + 14, x0=1e-6)
    assert result.root == pytest.approx(math.exp(-14), rel=1e-9)


def test_newton_finite_difference_widens_a_cancelled_step() -> None:
    """``exp(x) - 2`` is flat to rounding within ``6e-6 * 1e-12`` of 1e-12."""
    result = newton_raphson(_exp_gap, x0=1e-12)
    assert result.root == pytest.approx(0.6931471805599453, abs=1e-9)


def _brent_iterations(seed: int) -> int:
    """Count Brent's iterations on the seeded problem."""
    func, float_low, float_high = _random_problem(seed)
    return brent(func, low=float_low, high=float_high).iterations


def test_brent_does_not_stall_into_bisection() -> None:
    """Without the minimum step the slowest seeded problem took over 40 iterations."""
    assert max(_brent_iterations(seed) for seed in range(INT_SEEDS)) <= 20


@pytest.mark.parametrize("float_high", [1.0, 10.0])
def test_brent_does_not_creep_on_a_flat_then_steep_function(float_high: float) -> None:
    """``x**20 - 1e-15`` is flat at 0, where repeated minimum steps used up the budget."""
    result = brent(lambda x: x**20 - 1e-15, low=0.0, high=float_high)
    assert (result.root, result.converged) == (pytest.approx(1e-15**0.05, rel=1e-9), True)


def test_newton_system_finite_difference_keeps_a_structural_zero_in_domain() -> None:
    """The second equation ignores ``v[0]``, which must not be resampled outside ``log``."""
    result = newton_system(lambda v: [math.log(v[0]) + 14, v[1] - 1], x0=[1e-6, 0.0])
    np.testing.assert_allclose(result.root, [math.exp(-14), 1.0], rtol=1e-9)


def _bell(x: float) -> float:
    """``1 / (1 + x**2)``, which has no root but evaluates to zero at infinity."""
    return 1 / (1 + x * x)


def test_newton_infinite_iterate_with_zero_value_is_not_converged() -> None:
    """A near-flat start steps to infinity, where the function underflows to zero."""
    result = newton_raphson(
        _bell, x0=1e-320, deriv=lambda x: -2 * x / (1 + x * x) ** 2, max_iter=1
    )
    assert result.converged is False


def test_newton_system_infinite_iterate_with_zero_value_is_not_converged() -> None:
    """The same holds for the vector solver."""
    with np.errstate(over="ignore"):
        result = newton_system(
            lambda v: [_bell(v[0])], x0=[1e-320], jac=lambda v: [[-2 * v[0]]], max_iter=1
        )
    assert result.converged is False


@pytest.mark.parametrize("solver", [bisection, brent])
def test_bracketing_solvers_reject_infinite_end(solver: Callable) -> None:
    """``exp(-inf)`` is zero, but minus infinity is not a root."""
    with pytest.raises(ValueError, match="finite"):
        solver(math.exp, low=float("-inf"), high=0.0)


@pytest.mark.parametrize(
    ("func", "deriv", "x0"),
    [
        (lambda x: np.log(x) + 40, lambda x: 1 / x, 1e-14),
        (lambda x: np.sqrt(x) + 1, lambda x: 0.5 / np.sqrt(x), 1e-26),
    ],
    ids=["log", "sqrt_without_root"],
)
def test_newton_is_not_converged_outside_the_domain(
    *, func: Callable, deriv: Callable, x0: float
) -> None:
    """A step below ``tol`` that leaves the domain lands where ``func`` is NaN."""
    with np.errstate(invalid="ignore"):
        result = newton_raphson(func, x0=x0, deriv=deriv, max_iter=1)
    assert result.converged is False


def test_newton_system_is_not_converged_outside_the_domain() -> None:
    """The vector solver requires a finite value too."""
    with np.errstate(invalid="ignore"):
        result = newton_system(
            lambda v: np.log(v) + 40, x0=[1e-14], jac=lambda v: [[1 / v[0]]], max_iter=1
        )
    assert result.converged is False


def test_secant_is_not_converged_where_the_value_is_nan() -> None:
    """A tiny secant step past the domain edge at 1 is not convergence."""
    result = secant(
        lambda x: 1e13 * (x - 1) + 1 if x >= 1 else float("nan"), x0=2.0, x1=1.0, max_iter=1
    )
    assert result.converged is False


@pytest.mark.parametrize("solver", LIST_SOLVERS + [_solve_system])
def test_infinite_tolerance_raises(solver: Callable) -> None:
    """An infinite tolerance would accept the starting point."""
    with pytest.raises(ValueError, match="tol"):
        solver(_square_gap, low=1.0, high=2.0, tol=math.inf)


def test_vector_result_compares_and_hashes_by_identity() -> None:
    """Array fields have no single truth value, so results compare as objects."""
    cls_first = newton_system(lambda v: v - 1.0, x0=[0.0, 0.0])
    cls_second = newton_system(lambda v: v - 2.0, x0=[0.0, 0.0])
    assert (cls_first == cls_second, len({cls_first, cls_second})) == (False, 2)


def test_newton_system_rejects_unknowns_of_very_different_scale() -> None:
    """Without ``jac``, a difference step in ``v1`` is lost beside ``v0 = 1`` in both rows."""
    with pytest.raises(ValueError, match="singular"):
        newton_system(
            lambda v: [v[0] + 1e-16 * v[1] - 2, v[0] - 1e-16 * v[1]],
            x0=[1.0, 0.0],
        )


def test_newton_system_solves_unknowns_of_very_different_scale() -> None:
    """Regular, with root (1, 1e16); columns are scaled, so it is not called singular."""
    result = newton_system(
        lambda v: [v[0] + 1e-16 * v[1] - 2, v[0] - 1e-16 * v[1]],
        x0=[0.0, 0.0],
        jac=lambda v: [[1.0, 1e-16], [1.0, -1e-16]],
    )
    np.testing.assert_allclose(result.root, [1.0, 1e16], rtol=1e-12)


def test_newton_system_empty_start_raises() -> None:
    """There is nothing to solve for, so nothing converged."""
    with pytest.raises(ValueError, match="at least one unknown"):
        newton_system(lambda v: v, x0=[])


LIST_COMPLEX = [complex, np.complex128]


@pytest.mark.parametrize("cls_complex", LIST_COMPLEX)
def test_newton_system_refuses_complex_function_values(cls_complex: type) -> None:
    """A zero imaginary part is complex too; it must not be dropped."""
    with pytest.raises(TypeError, match="complex"):
        newton_system(lambda v: [cls_complex(v[0] - 1.0)], x0=[0.0])


@pytest.mark.parametrize("cls_complex", LIST_COMPLEX)
def test_newton_system_refuses_complex_jacobian_values(cls_complex: type) -> None:
    """The analytic Jacobian goes through the same conversion."""
    with pytest.raises(TypeError, match="complex"):
        newton_system(lambda v: v - 1.0, x0=[0.0], jac=lambda v: [[cls_complex(1.0)]])


@pytest.mark.parametrize("cls_complex", LIST_COMPLEX)
@pytest.mark.parametrize("solver", LIST_SOLVERS)
def test_scalar_solvers_refuse_complex_values(*, solver: Callable, cls_complex: type) -> None:
    """A complex value has no sign and no root to report."""
    with pytest.raises(TypeError):
        solver(lambda x: cls_complex(x * x - 2), low=1.0, high=2.0)


def _dependent_rows(v: np.ndarray) -> np.ndarray:
    return np.array([0.7 * v[0] + 0.1 * v[1] - 1.0, 2.1 * v[0] + 0.3 * v[1] - 2.0])


def _is_refused(start: np.ndarray) -> bool:
    """Require the finite-difference solve from ``start`` to be called singular."""
    with pytest.raises(ValueError, match="singular"):
        newton_system(_dependent_rows, x0=start, max_iter=1)
    return True


def test_newton_system_refuses_dependent_rows_without_jacobian() -> None:
    """Rows in the ratio 3 leave difference noise in the pivot, from any start."""
    arr_starts = np.random.default_rng(91).uniform(-100.0, 100.0, size=(300, 2))
    assert all(_is_refused(start) for start in arr_starts)


@pytest.mark.parametrize("list_start", [[100.0, 0.01], [100.0, 1e-6], [1e-4, 80.0], [50.0, 0.0]])
def test_newton_system_refuses_dependent_rows_near_zero(list_start: list[float]) -> None:
    """One small coordinate beside a large residual makes the narrow difference mostly noise."""
    assert _is_refused(np.array(list_start))


@pytest.mark.parametrize("float_slope", [float("nan"), float("inf")])
def test_newton_raises_on_non_finite_derivative(float_slope: float) -> None:
    """No step comes out of it, so the budget is not spent."""
    with pytest.raises(ValueError, match="slope"):
        newton_raphson(_square_gap, x0=1.0, deriv=lambda x: float_slope)


@pytest.mark.parametrize("float_entry", [float("nan"), float("inf")])
def test_newton_system_raises_on_non_finite_jacobian(float_entry: float) -> None:
    """The vector solver stops at once too."""
    with pytest.raises(ValueError, match="not finite"):
        newton_system(lambda v: v - 1.0, x0=[0.0], jac=lambda v: [[float_entry]])


def test_secant_raises_on_nan_chord() -> None:
    """A NaN value gives a NaN slope."""
    with pytest.raises(ValueError, match="slope"):
        secant(lambda x: float("nan"), x0=1.0, x1=2.0)


def _sqrt_gap(x: float) -> float:
    """``sqrt(x) - 0.5``, which cannot be sampled left of zero."""
    return math.sqrt(x) - 0.5


def _cause_of(solver: Callable) -> BaseException | None:
    """Run a solver that must refuse, and return what its error is chained to."""
    with pytest.raises(ValueError, match="slope|singular") as cls_info:
        solver()
    return cls_info.value.__cause__


@pytest.mark.parametrize(
    "solver",
    [
        lambda: newton_raphson(_sqrt_gap, x0=0.0),
        lambda: newton_system(lambda v: [_sqrt_gap(v[0])], x0=[0.0]),
    ],
    ids=["scalar", "system"],
)
def test_failed_difference_sample_is_chained(*, solver: Callable) -> None:
    """The zero slope comes from a domain error, which stays visible."""
    assert isinstance(_cause_of(solver), ValueError)


def _noisy_gap(x: float) -> float:
    """``x - 0.3``, rounded to the spacing of floats near 1e8."""
    return ((x + 1e8) - 1e8) - 0.3


def test_secant_flat_chord_after_a_step_is_not_converged() -> None:
    """Rounding makes two values equal near the root; the estimate is returned."""
    result = secant(_noisy_gap, x0=0.0, x1=1.0)
    assert (result.converged, result.root) == (False, pytest.approx(0.3, abs=1e-7))


def test_secant_does_not_overflow_forming_the_step() -> None:
    """``fx * (x - x_prev)`` is past the float range, the step is not."""
    result = secant(lambda x: 1e295 * (x - 2e10), x0=0.0, x1=1e10)
    assert (result.converged, result.root) == (True, pytest.approx(2e10))


def test_newton_system_refuses_dependent_rows_hidden_by_elimination() -> None:
    """Without a root; the residue of the third pivot is many times the machine epsilon."""
    cls_rng = np.random.default_rng(10617)
    int_n = int(cls_rng.integers(2, 4))
    arr_matrix = cls_rng.uniform(-3, 3, (int_n, int_n))
    arr_root = cls_rng.uniform(-5, 5, int_n)
    arr_start = cls_rng.uniform(-10, 10, int_n)
    arr_matrix[1] = arr_matrix[0] * float(cls_rng.choice([3.0, 7.0, 1 / 3, -1.1]))
    arr_constants = arr_matrix @ arr_root + np.eye(int_n)[1]
    with pytest.raises(ValueError, match="singular"):
        newton_system(
            lambda v: arr_matrix @ v - arr_constants, x0=arr_start, jac=lambda v: arr_matrix
        )


@pytest.mark.parametrize(
    "func",
    [
        lambda v: [v[1] - v[0] ** 2, v[1] - 2 * v[0] + 1],
        lambda v: [v[0] ** 2 + v[1] ** 2 - 2, v[0] + v[1] - 2],
    ],
    ids=["parabola", "circle"],
)
def test_newton_system_returns_estimate_near_tangential_root(*, func: Callable) -> None:
    """The Jacobian goes singular on the way to a double root; the estimate is kept."""
    result = newton_system(func, x0=[3.0, -1.0])
    assert (result.root.tolist(), result.converged) == (pytest.approx([1.0, 1.0], abs=1e-6), False)


def test_newton_system_does_not_refuse_a_start_next_to_zero() -> None:
    """The narrow difference of ``v - 1`` at 1e-12 is noise, so the wide step is used."""
    result = newton_system(lambda v: v - 1.0, x0=[1e-12, 1e-12])
    np.testing.assert_allclose(result.root, [1.0, 1.0], rtol=1e-12)


def test_newton_system_stalls_on_a_later_singular_jacobian() -> None:
    """``x**2 + 1`` from 1 steps to 0, where the Jacobian vanishes."""
    result = newton_system(lambda v: v * v + 1, x0=[1.0], jac=lambda v: [[2 * v[0]]])
    assert (result.root.tolist(), result.iterations, result.converged) == ([0.0], 1, False)


FLOAT_SMALL_ROOT = 1e-9 * 1e4 ** (1 / 3)


def _small_cubic(x: float) -> float:
    """``(x / 1e-9)**3 - 1e4``, whose unknown lives far below 1."""
    return (x / 1e-9) ** 3 - 1e4


@pytest.mark.parametrize(
    "solver",
    [
        lambda: newton_system(lambda v: [_small_cubic(v[0])], x0=[1e-9]).root[0],
        lambda: newton_system(
            lambda v: [_small_cubic(v[0])], x0=[1e-9], jac=lambda v: [[3e27 * v[0] ** 2]]
        ).root[0],
        lambda: newton_raphson(_small_cubic, x0=1e-9).root,
        lambda: newton_raphson(_small_cubic, x0=1e-9, deriv=lambda x: 3e27 * x * x).root,
        lambda: secant(_small_cubic, x0=1e-8, x1=5e-8).root,
        lambda: newton_system(lambda v: [_small_cubic(v[0]), v[1] - 1.0], x0=[1e-9, 0.5]).root[0],
    ],
    ids=["system", "system_jac", "newton", "newton_deriv", "secant", "two_scales"],
)
def test_open_solvers_find_a_root_of_small_scale(*, solver: Callable) -> None:
    """A step below ``tol`` is not convergence when the unknown is of that size."""
    assert solver() == pytest.approx(FLOAT_SMALL_ROOT, rel=1e-9)


def test_newton_system_converges_to_a_root_at_zero() -> None:
    """Relative steps cannot pass at zero; the collapsed residual does."""
    result = newton_system(lambda v: np.expm1(v) + v, x0=[1.0])
    assert (result.converged, float(result.root[0])) == (True, pytest.approx(0.0, abs=1e-12))


@pytest.mark.parametrize(
    "solver",
    [
        lambda: newton_raphson(_tiny_cubic, x0=1.0),
        lambda: newton_system(lambda v: [_tiny_cubic(v[0])], x0=[1.0]),
        lambda: secant(_tiny_cubic, x0=1.0, x1=1.3),
    ],
    ids=["newton", "system", "secant"],
)
def test_open_solvers_from_far_do_not_stop_short_of_a_tiny_root(*, solver: Callable) -> None:
    """The residual has fallen by 27 orders long before the root near 1e-12 is reached."""
    result = solver()
    assert not result.converged or result.root == pytest.approx(1e-12, rel=1e-6)


def _tiny_cubic(x: float) -> float:
    """``(x / 1e-13)**3 - 1000``, whose root is 1e-12."""
    return (x / 1e-13) ** 3 - 1000.0


def test_newton_system_converges_with_a_zero_among_the_unknowns() -> None:
    """The zero unknown only jitters at rounding level, which no relative step accepts."""
    arr_matrix = np.array([[2.0, 1.0, 0.3], [0.7, 3.0, 1.1], [0.2, 0.9, 1.7]])
    arr_root = np.array([1.3, 0.0, -2.1])
    result = newton_system(
        lambda v: arr_matrix @ (v - arr_root), x0=[0.4, 0.9, 0.2], jac=lambda v: arr_matrix
    )
    assert (result.converged, result.root.tolist()) == (
        True,
        pytest.approx(arr_root.tolist(), abs=1e-12),
    )
