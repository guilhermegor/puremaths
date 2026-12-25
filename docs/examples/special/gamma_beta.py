"""Gamma, beta and their regularized incomplete forms, checked against closed forms."""

import math

from puremaths.special.gamma_beta import (
    beta,
    gamma,
    log_gamma,
    regularized_incomplete_beta,
    regularized_lower_incomplete_gamma,
    regularized_upper_incomplete_gamma,
)


assert abs(gamma(5.0) - 24.0) < 1e-12
assert abs(gamma(0.5) - math.sqrt(math.pi)) < 1e-12
assert math.isclose(log_gamma(100.0), math.lgamma(100.0), rel_tol=1e-12)
assert abs(beta(2.0, float_b=3.0) - 1.0 / 12.0) < 1e-12

float_p = regularized_lower_incomplete_gamma(1.0, float_x=2.0)
assert abs(float_p - (1.0 - math.exp(-2.0))) < 1e-12
assert abs(float_p + regularized_upper_incomplete_gamma(1.0, float_x=2.0) - 1.0) < 1e-12

float_i = regularized_incomplete_beta(2.0, float_b=3.0, float_x=0.2)
assert abs(float_i - 0.1808) < 1e-12
