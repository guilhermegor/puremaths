"""Seeded random fits checked against ``scipy.optimize.least_squares``.

Every call must raise, report no convergence, or return a point that ``scipy``, started there,
moves by at most ``RTOL``. Starting both from the same guess would not do: the sine family has
many local minima, and two correct solvers may end in different ones. The check is for a local
minimum, not the global one.
"""

from collections.abc import Callable
import contextlib

import numpy as np
import pytest
from scipy.optimize import least_squares

from puremaths.numerical.least_squares import gauss_newton, levenberg_marquardt


INT_SEEDS = 40
RTOL = 1e-5
INT_MIN_CONVERGED = 200

FAMILIES = {
    "decay": (
        lambda x, p: p[0] * np.exp(-p[1] * x) + p[2],
        (2.5, 1.3, 0.5),
        np.linspace(0.0, 4.0, 30),
    ),
    "logistic": (
        lambda x, p: p[0] / (1 + np.exp(-p[1] * (x - p[2]))),
        (3.0, 1.5, 2.0),
        np.linspace(-1.0, 5.0, 30),
    ),
    "sine": (
        lambda x, p: p[0] * np.sin(p[1] * x + p[2]),
        (1.5, 2.0, 0.4),
        np.linspace(0.0, 6.0, 40),
    ),
    "small_rate": (
        lambda x, p: np.exp(-p[0] * x),
        (1e-7,),
        np.linspace(0.0, 3e7, 30),
    ),
}


def _agrees_with_oracle(parameters: np.ndarray, *, name: str, arr_y: np.ndarray) -> bool:
    """Whether ``scipy``, started at ``parameters``, stays within ``RTOL`` of them.

    It works on parameters divided by the truth, so its own difference step fits.
    """
    model, truth, x = FAMILIES[name]
    arr_truth = np.array(truth)
    oracle = least_squares(
        lambda q: arr_y - model(x, q * arr_truth),
        parameters / arr_truth,
        jac="3-point",
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-14,
    )
    return bool(np.allclose(parameters / arr_truth, oracle.x, rtol=RTOL, atol=RTOL))


def _sample(name: str, *, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the noisy observations and the starting guess of one case."""
    model, truth, x = FAMILIES[name]
    arr_truth = np.array(truth)
    rng = np.random.default_rng(seed)
    arr_y = model(x, arr_truth) + 0.05 * rng.standard_normal(x.size)
    return arr_y, arr_truth * (1 + 0.3 * rng.uniform(-1, 1, arr_truth.size))


def _fit_converged(
    solver: Callable, *, name: str, arr_y: np.ndarray, p0: np.ndarray
) -> np.ndarray | None:
    """Return the fitted parameters, or ``None`` if the fit raised or did not converge."""
    model, _, x = FAMILIES[name]
    with contextlib.suppress(ValueError):
        result = solver(model, xdata=x, ydata=arr_y, p0=p0)
        return result.parameters if result.converged else None
    return None


def _solve(solver: Callable, *, name: str, seed: int) -> bool | None:
    """Return ``None`` if there is no converged fit, else whether it agrees."""
    arr_y, arr_p0 = _sample(name, seed=seed)
    parameters = _fit_converged(solver, name=name, arr_y=arr_y, p0=arr_p0)
    return None if parameters is None else _agrees_with_oracle(parameters, name=name, arr_y=arr_y)


def test_converged_fits_agree_with_scipy_in_enough_cases() -> None:
    """No converged fit disagrees with scipy, and enough fits converge to be compared."""
    dict_outcomes = {
        f"{solver.__name__}-{name}-{seed}": _solve(solver, name=name, seed=seed)
        for solver in (gauss_newton, levenberg_marquardt)
        for name in FAMILIES
        for seed in range(INT_SEEDS)
    }
    list_disagreeing = [case for case, agrees in dict_outcomes.items() if agrees is False]
    int_compared = sum(agrees is not None for agrees in dict_outcomes.values())
    assert (list_disagreeing, int_compared >= INT_MIN_CONVERGED) == ([], True)


@pytest.mark.parametrize("name", list(FAMILIES))
def test_oracle_rejects_a_point_that_is_not_a_minimum(name: str) -> None:
    """Oracle rejects a point that is not a minimum."""
    arr_y, arr_p0 = _sample(name, seed=0)
    assert _agrees_with_oracle(arr_p0, name=name, arr_y=arr_y) is False
