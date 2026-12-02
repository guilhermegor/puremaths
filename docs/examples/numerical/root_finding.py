"""Yield of a 7% four-year bond priced at 950 (four solvers), and a 2-D system."""

from puremaths.numerical.root_finding import (
    bisection,
    brent,
    newton_raphson,
    newton_system,
    secant,
)


price_gap = lambda rate: (  # noqa: E731
    70 / (1 + rate) + 70 / (1 + rate) ** 2 + 70 / (1 + rate) ** 3 + 1070 / (1 + rate) ** 4 - 950
)

result_brent = brent(price_gap, low=0.01, high=0.5)
result_bisection = bisection(price_gap, low=0.01, high=0.5)
result_newton = newton_raphson(price_gap, x0=0.05)
result_secant = secant(price_gap, x0=0.05, x1=0.10)

assert abs(result_brent.root - 0.0852736277085477) < 1e-9
assert result_brent.converged
assert result_brent.iterations < result_bisection.iterations
assert abs(result_newton.root - result_brent.root) < 1e-9
assert abs(result_secant.root - result_brent.root) < 1e-9

result_system = newton_system(
    lambda v: [v[0] ** 2 + v[1] ** 2 - 4, v[0] - v[1]],
    x0=[1.0, 1.0],
)
assert abs(result_system.root[0] - 2**0.5) < 1e-9

print(f"yield: {result_brent.root:.6%} in {result_brent.iterations} iterations")
