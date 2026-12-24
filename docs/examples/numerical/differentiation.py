"""Modified duration and convexity of a 7% four-year bond at 8%, checked in closed form."""

from puremaths.numerical.differentiation import (
    central_difference,
    richardson_extrapolation,
    second_derivative,
)


price = lambda rate: (  # noqa: E731
    70 / (1 + rate) + 70 / (1 + rate) ** 2 + 70 / (1 + rate) ** 3 + 1070 / (1 + rate) ** 4
)

duration = -central_difference(price, x=0.08) / price(0.08)
convexity = second_derivative(price, x=0.08) / price(0.08)

flows = [(1, 70), (2, 70), (3, 70), (4, 1070)]
slope = sum(t * cf / 1.08 ** (t + 1) for t, cf in flows)
curvature = sum(t * (t + 1) * cf / 1.08 ** (t + 2) for t, cf in flows)

assert abs(duration - slope / price(0.08)) < 1e-8
assert abs(convexity - curvature / price(0.08)) < 1e-5
assert abs(-richardson_extrapolation(price, x=0.08) - slope) < 1e-6

print(f"modified duration {duration:.4f}, convexity {convexity:.4f}")
