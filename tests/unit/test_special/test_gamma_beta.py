"""Reference values, properties and domain errors of the gamma and beta functions."""

from collections.abc import Callable
import itertools
import math

import numpy as np
import pytest

from puremaths.special.gamma_beta import (
    _log_beta_scale,
    beta,
    gamma,
    log_beta,
    log_gamma,
    regularized_incomplete_beta,
    regularized_lower_incomplete_gamma,
    regularized_upper_incomplete_gamma,
)


FLOAT_REL = 1e-12
FLOAT_ABS = 1e-13


@pytest.mark.parametrize(
    ("float_x", "float_expected"),
    [
        (1.0, 1.0),
        (5.0, 24.0),
        (10.0, 362880.0),
        (0.5, 1.7724538509055159),
        (1.5, 0.886226925452758),
        (-1.5, 2.3632718012073544),
        (-0.5, -3.544907701811032),
        (100.0, 9.332621544394415e155),
    ],
)
def test_gamma_reference_values_match_within_tolerance(
    float_x: float, *, float_expected: float
) -> None:
    """Γ matches textbook values (factorials, √π multiples) to 1e-12 relative."""
    assert gamma(float_x) == pytest.approx(float_expected, rel=FLOAT_REL)


@pytest.mark.parametrize("float_x", [0.3, 2.7, 9.1, 33.3])
def test_gamma_recurrence_holds(float_x: float) -> None:
    """Γ(x + 1) = x Γ(x)."""
    assert gamma(float_x + 1.0) == pytest.approx(float_x * gamma(float_x), rel=FLOAT_REL)


@pytest.mark.parametrize("float_x", [0.01, 0.5, 3.3, 50.0, 170.0, 1e5])
def test_log_gamma_matches_math_lgamma(float_x: float) -> None:
    """Natural log: ln Γ agrees with the stdlib oracle."""
    assert log_gamma(float_x) == pytest.approx(math.lgamma(float_x), rel=FLOAT_REL, abs=FLOAT_ABS)


def test_log_gamma_negative_argument_returns_log_of_absolute_value() -> None:
    """ln|Γ(-1.5)| = ln(4√π / 3)."""
    assert log_gamma(-1.5) == pytest.approx(math.log(2.3632718012073544), rel=FLOAT_REL)


@pytest.mark.parametrize("float_x", [0.0, -1.0, -7.0])
def test_gamma_pole_raises_value_error(float_x: float) -> None:
    """Non-positive integers are poles."""
    with pytest.raises(ValueError, match="pole"):
        gamma(float_x)


def test_log_gamma_non_finite_raises_value_error() -> None:
    """Infinity is refused."""
    with pytest.raises(ValueError, match="finite"):
        log_gamma(math.inf)


def test_gamma_overflow_raises_overflow_error() -> None:
    """Γ(172) exceeds float64."""
    with pytest.raises(OverflowError):
        gamma(172.0)


def test_beta_reference_value_matches() -> None:
    """B(2, 3) = 1!2!/4! = 1/12."""
    assert beta(2.0, float_b=3.0) == pytest.approx(1.0 / 12.0, rel=FLOAT_REL)


def test_beta_is_symmetric() -> None:
    """B(a, b) = B(b, a)."""
    assert beta(0.7, float_b=4.2) == pytest.approx(beta(4.2, float_b=0.7), rel=FLOAT_REL)


def test_log_beta_matches_log_of_beta() -> None:
    """Natural log: ln B(2, 3) = -ln 12."""
    assert log_beta(2.0, float_b=3.0) == pytest.approx(-math.log(12.0), rel=FLOAT_REL)


@pytest.mark.parametrize(("float_a", "float_b"), [(0.0, 1.0), (1.0, -2.0)])
def test_beta_non_positive_argument_raises_value_error(float_a: float, *, float_b: float) -> None:
    """Both arguments must be positive."""
    with pytest.raises(ValueError, match="positive"):
        beta(float_a, float_b=float_b)


@pytest.mark.parametrize(
    ("float_a", "float_x", "float_expected"),
    [
        (1.0, 2.0, 0.8646647167633873),
        (0.5, 2.0, 0.9544997361036416),
        (2.0, 3.0, 0.8008517265285442),
        (5.0, 5.0, 0.5595067149347875),
        (3.0, 0.5, 0.014387677966970686),
    ],
)
def test_lower_incomplete_gamma_reference_values_match(
    float_a: float, *, float_x: float, float_expected: float
) -> None:
    """P(a, x) matches closed forms (1 - e^-x, erf √x) and tabulated values."""
    assert regularized_lower_incomplete_gamma(float_a, float_x=float_x) == pytest.approx(
        float_expected, abs=1e-12
    )


@pytest.mark.parametrize(
    ("float_a", "float_x", "float_p", "float_q"),
    [
        (0.5, 0.3, 0.56142197391900014, 0.43857802608099986),
        (2.0, 7.0, 0.99270494427556387, 0.0072950557244361297),
        (10.0, 9.0, 0.41259175566805859, 0.58740824433194141),
        (4.0, 4.0, 0.56652987963329107, 0.43347012036670893),
    ],
)
def test_incomplete_gamma_lower_plus_upper_is_one(
    float_a: float, *, float_x: float, float_p: float, float_q: float
) -> None:
    """P and Q each match an independent value, so they add to 1 for the right reason.

    Expected values: mpmath 1.4.1 ``gammainc(..., regularized=True)`` at 50 digits.
    """
    assert (
        regularized_lower_incomplete_gamma(float_a, float_x=float_x),
        regularized_upper_incomplete_gamma(float_a, float_x=float_x),
    ) == pytest.approx((float_p, float_q), abs=FLOAT_ABS)


def test_upper_incomplete_gamma_keeps_tail_precision() -> None:
    """Q(1, 30) = e^-30, which 1 - P would cancel away."""
    assert regularized_upper_incomplete_gamma(1.0, float_x=30.0) == pytest.approx(
        math.exp(-30.0), rel=1e-10, abs=0.0
    )


def test_incomplete_gamma_at_zero_is_zero() -> None:
    """P(a, 0) = 0."""
    assert regularized_lower_incomplete_gamma(2.0, float_x=0.0) == 0.0


def test_upper_incomplete_gamma_at_zero_is_one() -> None:
    """Q(a, 0) = 1."""
    assert regularized_upper_incomplete_gamma(2.0, float_x=0.0) == 1.0


@pytest.mark.parametrize(("float_a", "float_x"), [(0.0, 1.0), (-1.0, 1.0), (1.0, -0.1)])
def test_incomplete_gamma_domain_error_raises_value_error(
    float_a: float, *, float_x: float
) -> None:
    """Shape a must be positive and x non-negative."""
    with pytest.raises(ValueError, match="a > 0"):
        regularized_lower_incomplete_gamma(float_a, float_x=float_x)


@pytest.mark.parametrize(
    ("float_a", "float_b", "float_x", "float_expected"),
    [
        (1.0, 1.0, 0.37, 0.37),
        (2.0, 3.0, 0.2, 0.1808),
        (2.0, 3.0, 0.9, 0.9963),
        (5.0, 2.0, 0.7, 0.420175),
        (0.5, 0.5, 0.5, 0.5),
        (3.0, 1.0, 0.5, 0.125),
    ],
)
def test_incomplete_beta_reference_values_match(
    float_a: float, *, float_b: float, float_x: float, float_expected: float
) -> None:
    """I_x(a, b) matches binomial-sum closed forms for integer parameters."""
    assert regularized_incomplete_beta(float_a, float_b=float_b, float_x=float_x) == pytest.approx(
        float_expected, abs=1e-12
    )


@pytest.mark.parametrize(
    ("float_a", "float_b", "float_x", "float_expected"),
    [
        (2.0, 3.0, 0.3, 0.3483),
        (0.7, 5.5, 0.8, 0.99993140063730115),
        (30.0, 40.0, 0.4, 0.31814380259056299),
    ],
)
def test_incomplete_beta_symmetry_holds(
    float_a: float, *, float_b: float, float_x: float, float_expected: float
) -> None:
    """I_x(a, b) and 1 - I_(1-x)(b, a) both match an independent value.

    Expected values: mpmath 1.4.1 ``betainc(..., regularized=True)`` at 50 digits.
    """
    assert (
        regularized_incomplete_beta(float_a, float_b=float_b, float_x=float_x),
        1.0 - regularized_incomplete_beta(float_b, float_b=float_a, float_x=1.0 - float_x),
    ) == pytest.approx((float_expected, float_expected), abs=FLOAT_ABS)


@pytest.mark.parametrize(
    ("float_a", "float_b", "float_x", "float_expected"),
    [
        (0.3, 0.7, 1e-10, 0.00085839369134008271),
        (2.5, 1.5, 1e-8, 2.0371832643006058e-20),
    ],
)
def test_incomplete_beta_tiny_x_keeps_relative_precision(
    float_a: float, *, float_b: float, float_x: float, float_expected: float
) -> None:
    """Non-integer shapes at tiny x match mpmath 1.4.1 ``betainc`` (regularized, 50 digits)."""
    assert regularized_incomplete_beta(float_a, float_b=float_b, float_x=float_x) == pytest.approx(
        float_expected, rel=FLOAT_REL, abs=0.0
    )


@pytest.mark.parametrize(("float_x", "float_expected"), [(0.0, 0.0), (1.0, 1.0)])
def test_incomplete_beta_endpoints_return_x(float_x: float, *, float_expected: float) -> None:
    """I_0 = 0 and I_1 = 1."""
    assert regularized_incomplete_beta(2.0, float_b=3.0, float_x=float_x) == float_expected


@pytest.mark.parametrize(
    ("float_a", "float_b", "float_x"), [(0.0, 1.0, 0.5), (1.0, -1.0, 0.5), (1.0, 1.0, 1.5)]
)
def test_incomplete_beta_domain_error_raises_value_error(
    float_a: float, *, float_b: float, float_x: float
) -> None:
    """Shapes a, b must be positive and x in [0, 1]."""
    with pytest.raises(ValueError, match="0 <= x <= 1"):
        regularized_incomplete_beta(float_a, float_b=float_b, float_x=float_x)


@pytest.mark.parametrize("float_x", [math.nan, math.inf, -math.inf])
def test_gamma_non_finite_raises_value_error(float_x: float) -> None:
    """Γ rejects NaN and infinities with the documented ValueError."""
    with pytest.raises(ValueError, match="finite"):
        gamma(float_x)


@pytest.mark.parametrize("float_x", [math.nan, math.inf])
def test_incomplete_gamma_non_finite_x_raises_value_error(float_x: float) -> None:
    """P rejects a NaN or infinite upper limit instead of returning a wrong value."""
    with pytest.raises(ValueError, match="finite"):
        regularized_lower_incomplete_gamma(2.0, float_x=float_x)


@pytest.mark.parametrize("float_a", [math.nan, math.inf])
def test_upper_incomplete_gamma_non_finite_a_raises_value_error(float_a: float) -> None:
    """Q rejects a NaN or infinite shape."""
    with pytest.raises(ValueError, match="finite"):
        regularized_upper_incomplete_gamma(float_a, float_x=1.0)


@pytest.mark.parametrize("float_a", [math.nan, math.inf])
def test_incomplete_beta_non_finite_shape_raises_value_error(float_a: float) -> None:
    """I_x rejects a NaN or infinite shape."""
    with pytest.raises(ValueError, match="finite"):
        regularized_incomplete_beta(float_a, float_b=1.0, float_x=0.5)


def test_gamma_near_negative_integer_keeps_relative_precision() -> None:
    """Γ(-3 + δ) ≈ -1 / (6δ), the pole residue (-1)^3 / 3!, with δ the exact float offset."""
    float_x = -3.0 + 1e-10
    float_delta = float_x + 3.0
    assert gamma(float_x) == pytest.approx(-1.0 / (6.0 * float_delta), rel=1e-9)


def test_incomplete_gamma_large_shape_matches_normal_limit() -> None:
    """P(a, a) tends to 1/2 with an O(1/√a) correction of 1/(3√(2πa))."""
    float_a = 1e4
    float_p = regularized_lower_incomplete_gamma(float_a, float_x=float_a)
    assert float_p == pytest.approx(
        0.5 + 1.0 / (3.0 * math.sqrt(2.0 * math.pi * float_a)), abs=1e-5
    )


def test_upper_incomplete_gamma_tail_with_larger_shape() -> None:
    """Q(2, 40) = e^-40 (1 + 40) in closed form."""
    assert regularized_upper_incomplete_gamma(2.0, float_x=40.0) == pytest.approx(
        41.0 * math.exp(-40.0), rel=1e-10, abs=0.0
    )


def test_gamma_integer_argument_is_accepted() -> None:
    """Γ(5) with an int argument is 24, so the type policy accepts int for float."""
    assert gamma(5) == pytest.approx(24.0, rel=FLOAT_REL)


def test_beta_integer_arguments_are_accepted() -> None:
    """B(2, 3) with int arguments is 1/12."""
    assert beta(2, float_b=3) == pytest.approx(1.0 / 12.0, rel=FLOAT_REL)


def test_incomplete_gamma_integer_arguments_are_accepted() -> None:
    """P(2, 3) with int arguments equals the float result."""
    assert regularized_lower_incomplete_gamma(2, float_x=3) == pytest.approx(
        0.8008517265285442, abs=1e-12
    )


def test_upper_incomplete_gamma_integer_arguments_are_accepted() -> None:
    """Q(3, 2) with int arguments equals e^-2 (1 + 2 + 2)."""
    assert regularized_upper_incomplete_gamma(3, float_x=2) == pytest.approx(
        5.0 * math.exp(-2.0), abs=1e-12
    )


def test_incomplete_beta_integer_arguments_are_accepted() -> None:
    """I_1(2, 3) with int arguments is 1."""
    assert regularized_incomplete_beta(2, float_b=3, float_x=1) == 1.0


@pytest.mark.parametrize("float_x", [1e-310, 5e-324])
def test_gamma_near_zero_overflow_raises_module_error(float_x: float) -> None:
    """Γ(x) for a tiny positive x exceeds float64 and raises the module's own message."""
    with pytest.raises(OverflowError, match="overflows float64"):
        gamma(float_x)


def test_gamma_large_argument_overflow_message_names_the_argument() -> None:
    """The overflow message quotes the offending argument."""
    with pytest.raises(OverflowError, match="gamma\\(172"):
        gamma(172.0)


def test_incomplete_beta_non_finite_shape_message_names_the_shape() -> None:
    """The finiteness error names ``a``, not ``x``."""
    with pytest.raises(ValueError, match="a must be finite"):
        regularized_incomplete_beta(math.nan, float_b=1.0, float_x=0.5)


def test_incomplete_gamma_shape_one_million_converges() -> None:
    """P(1e6, 1e6) converges within the cap and sits just above one half.

    Expected value: 1 - Q by mpmath 1.4.1 quadrature of the integrand at 50 digits. The
    tolerance covers the rounding of the prefactor, whose terms are near 1.4e7 (ulp 1.9e-9).
    """
    assert regularized_lower_incomplete_gamma(1e6, float_x=1e6) == pytest.approx(
        0.50013298076087259, abs=5e-9
    )


@pytest.mark.parametrize("float_x", [1e-310, -1e-310])
def test_log_gamma_tiny_argument_is_finite(float_x: float) -> None:
    """ln|Γ(x)| tends to -ln|x| at zero, far inside float64 even when 1/x is not."""
    assert log_gamma(float_x) == pytest.approx(-math.log(abs(float_x)), rel=FLOAT_REL)


@pytest.mark.parametrize(
    ("float_b", "float_expected"),
    [(1.0, -math.log(1e-310)), (1e-310, math.log(2.0) - math.log(1e-310))],
)
def test_log_beta_tiny_shape_is_finite(float_b: float, *, float_expected: float) -> None:
    """B(a, 1) = 1/a and B(a, a) tends to 2/a, so neither log is infinite or NaN."""
    assert log_beta(1e-310, float_b=float_b) == pytest.approx(float_expected, rel=FLOAT_REL)


@pytest.mark.parametrize("float_a", [1e306, 1e308])
def test_log_beta_unrepresentable_log_gamma_is_refused(float_a: float) -> None:
    """An unrepresentable ln Γ is an error, never inf - inf = NaN."""
    with pytest.raises(RuntimeError, match="cannot resolve"):
        log_beta(float_a, float_b=float_a)


@pytest.mark.parametrize(("float_a", "float_b"), [(1e-308, 1e-308), (1e-310, 1.0)])
def test_beta_overflow_raises_module_error(float_a: float, *, float_b: float) -> None:
    """B beyond float64 raises the module's own message."""
    with pytest.raises(OverflowError, match="beta\\(.*overflows float64"):
        beta(float_a, float_b=float_b)


def test_lower_incomplete_gamma_subnormal_shape_is_one() -> None:
    """P(a, x) tends to 1 as a tends to 0, even where 1/a overflows."""
    assert regularized_lower_incomplete_gamma(1e-310, float_x=0.5) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("int_x", [0, 1])
def test_incomplete_beta_endpoints_return_a_float(int_x: int) -> None:
    """An int endpoint still returns the annotated float."""
    assert type(regularized_incomplete_beta(2.0, float_b=3.0, float_x=int_x)) is float


def test_incomplete_beta_huge_shapes_raise_runtime_error() -> None:
    """I_0.5(1e10, 1e10) needs more than 10 000 continued-fraction steps and says so."""
    with pytest.raises(RuntimeError, match="did not converge"):
        regularized_incomplete_beta(1e10, float_b=1e10, float_x=0.5)


@pytest.mark.parametrize(
    ("fn_call", "float_expected"),
    [
        (lambda f: log_gamma(f(0.3)), math.lgamma(0.3)),
        (lambda f: gamma(f(-1.5)), 2.3632718012073544),
        (lambda f: log_beta(f(2.0), float_b=f(3.0)), -math.log(12.0)),
        (lambda f: beta(f(2.0), float_b=f(3.0)), 1.0 / 12.0),
        (lambda f: regularized_lower_incomplete_gamma(f(2.0), float_x=f(3.0)), 0.8008517265285442),
        (lambda f: regularized_upper_incomplete_gamma(f(1.0), float_x=f(2.0)), math.exp(-2.0)),
        (lambda f: regularized_incomplete_beta(f(2.0), float_b=f(3.0), float_x=f(0.2)), 0.1808),
    ],
)
def test_numpy_scalar_arguments_are_accepted(
    fn_call: Callable[[type], float], *, float_expected: float
) -> None:
    """A float64 scalar, as taken from a float64 ndarray, acts like a Python float."""
    assert fn_call(np.float64) == pytest.approx(float_expected, rel=FLOAT_REL)


def test_incomplete_beta_unresolvable_complement_raises_runtime_error() -> None:
    """A shape of 1e21, where 1 - x would round to 1, is refused by the shape limit."""
    with pytest.raises(RuntimeError, match="cannot resolve"):
        regularized_incomplete_beta(1.0, float_b=1e21, float_x=1e-20)


def test_incomplete_gamma_shape_beyond_unit_spacing_raises_runtime_error() -> None:
    """A shape of 1e16, where a + 1 would round to a, is refused by the shape limit."""
    with pytest.raises(RuntimeError, match="cannot resolve"):
        regularized_lower_incomplete_gamma(1e16, float_x=1e16)


def test_lower_incomplete_gamma_smallest_subnormal_shape_stays_in_range() -> None:
    """P(a, x) never exceeds 1."""
    assert regularized_lower_incomplete_gamma(5e-324, float_x=0.5) == pytest.approx(1.0, abs=1e-12)


def test_log_gamma_smallest_subnormal_keeps_precision() -> None:
    """At the smallest subnormal, ln Γ(x) = -ln x."""
    assert log_gamma(5e-324) == pytest.approx(-math.log(5e-324), rel=FLOAT_REL)


def test_incomplete_beta_shape_above_limit_is_refused_not_wrong() -> None:
    """I_x(1, 1e15) at x = 1e-15 came out as 2.7; the true value is 1 - 1/e."""
    with pytest.raises(RuntimeError, match="cannot resolve"):
        regularized_incomplete_beta(1.0, float_b=1e15, float_x=1e-15)


@pytest.mark.parametrize(
    ("float_a", "float_x"),
    list(itertools.product((5e-324, 1e-20, 0.5, 10.0, 1e4, 1e8), (5e-324, 1e-8, 1.0, 1e3, 1e308))),
)
def test_incomplete_gamma_extreme_grid_stays_in_range(float_a: float, *, float_x: float) -> None:
    """P and Q are probabilities at every corner of the supported domain."""
    float_p = regularized_lower_incomplete_gamma(float_a, float_x=float_x)
    float_q = regularized_upper_incomplete_gamma(float_a, float_x=float_x)
    assert (min(float_p, float_q) >= 0.0, max(float_p, float_q) <= 1.0) == (True, True)


@pytest.mark.parametrize(
    ("float_a", "float_b", "float_x"),
    list(
        itertools.product(
            (5e-324, 1e-20, 0.5, 10.0, 1e4),
            (5e-324, 1e-20, 0.5, 10.0, 1e4),
            (5e-324, 1e-10, 0.05, 0.5, 0.95, 1.0 - 1e-10),
        )
    ),
)
def test_incomplete_beta_extreme_grid_stays_in_range(
    float_a: float, *, float_b: float, float_x: float
) -> None:
    """I_x is a probability at every corner of the supported domain."""
    assert 0.0 <= regularized_incomplete_beta(float_a, float_b=float_b, float_x=float_x) <= 1.0


@pytest.mark.parametrize(
    ("float_a", "float_x", "float_q", "float_tolerance"),
    [
        (1e4, 10100.0, 0.15865124955282038, 1e-11),
        (1e4, 10500.0, 4.2758724550596473e-7, 1e-11),
        (1e6, 1001000.0, 0.15865521363165971, 1e-9),
        (1e6, 1005000.0, 2.9874901401146349e-7, 1e-9),
        (1e8, 100010000.0, 0.15865525352820119, 1e-7),
        (1e8, 100050000.0, 2.8784296868527811e-7, 1e-7),
    ],
)
def test_upper_incomplete_gamma_large_shape_matches_within_documented_error(
    float_a: float, *, float_x: float, float_q: float, float_tolerance: float
) -> None:
    """Q(a, a + k√a) against mpmath 1.4.1 quadrature of the gamma density at 60 digits."""
    assert regularized_upper_incomplete_gamma(float_a, float_x=float_x) == pytest.approx(
        float_q, abs=float_tolerance
    )


@pytest.mark.parametrize(
    "fn_call", [regularized_lower_incomplete_gamma, regularized_upper_incomplete_gamma]
)
def test_incomplete_gamma_shape_above_limit_is_refused_not_wrong(
    fn_call: Callable[..., float],
) -> None:
    """Q(1e15, 1e15 + 3.2e7) came out as 545.8; the true value is 0.156."""
    with pytest.raises(RuntimeError, match="cannot resolve"):
        fn_call(1e15, float_x=1e15 + 3.2e7)


def test_incomplete_beta_smallest_subnormal_shape_is_one() -> None:
    """I_x(a, b) tends to 1 as a tends to 0; it came out as 2.0."""
    assert regularized_incomplete_beta(5e-324, float_b=10.0, float_x=0.05) == pytest.approx(
        1.0, abs=1e-12
    )


@pytest.mark.parametrize("fn_call", [beta, log_beta])
def test_beta_shape_above_limit_is_refused_not_wrong(fn_call: Callable[..., float]) -> None:
    """B(1, 1e15) came out 4.5 times too small; ln Γ(b) - ln Γ(a + b) cancels."""
    with pytest.raises(RuntimeError, match="cannot resolve"):
        fn_call(1.0, float_b=1e15)


@pytest.mark.parametrize("float_b", [1.0, 1e3, 1e10])
def test_beta_up_to_the_limit_matches_within_documented_error(float_b: float) -> None:
    """B(1, b) = 1 / b."""
    assert beta(1.0, float_b=float_b) == pytest.approx(1.0 / float_b, rel=6e-5, abs=0.0)


@pytest.mark.parametrize(
    ("float_b", "float_x", "float_expected", "float_tolerance"),
    [
        (1e3, 0.0005, 0.39354517715993844, 1e-12),
        (1e3, 0.001, 0.63230457522903596, 1e-12),
        (1e3, 0.003, 0.95043691717684444, 1e-12),
        (1e6, 5e-07, 0.39346941610371956, 1e-9),
        (1e6, 1e-06, 0.63212074276835489, 1e-9),
        (1e6, 3e-06, 0.95021315567388771, 1e-9),
        (1e10, 5e-11, 0.39346934029494822, 3e-5),
        (1e10, 1e-10, 0.63212055884695166, 3e-5),
        (1e10, 3e-10, 0.95021293165454024, 3e-5),
    ],
)
def test_incomplete_beta_large_shape_matches_within_documented_error(
    float_b: float, *, float_x: float, float_expected: float, float_tolerance: float
) -> None:
    """I_x(1, b) = 1 - (1 - x)^b, evaluated with mpmath 1.4.1 at 50 digits."""
    assert regularized_incomplete_beta(1.0, float_b=float_b, float_x=float_x) == pytest.approx(
        float_expected, abs=float_tolerance
    )


@pytest.mark.parametrize("float_x", [9e307, 1.2e308, 1.5e308])
@pytest.mark.parametrize("float_a", [0.5, 2.0, 1e8])
def test_incomplete_gamma_huge_x_returns_the_limit(float_x: float, *, float_a: float) -> None:
    """The prefactor underflows, so Q = 0 and P = 1; the fraction used to never converge."""
    assert (
        regularized_lower_incomplete_gamma(float_a, float_x=float_x),
        regularized_upper_incomplete_gamma(float_a, float_x=float_x),
    ) == (1.0, 0.0)


@pytest.mark.parametrize(
    ("float_a", "float_b", "float_expected"),
    [
        (9357405884.374092, 5258654998.406719, -9548599557.895993777),
        (9259472315.785147, 6549866035.660054, -10724844432.569719548),
        (6456262571.811294, 2309399656.7386956, -5054673069.3457742774),
        (6352320897.187378, 3579809773.399143, -6492272086.5170185923),
    ],
)
def test_log_beta_random_large_shapes_stay_within_documented_error(
    float_a: float, *, float_b: float, float_expected: float
) -> None:
    """Shapes drawn from [1e9, 1e10] with seed 56; values by mpmath 1.4.1 at 40 digits."""
    assert log_beta(float_a, float_b=float_b) == pytest.approx(float_expected, abs=3e-4, rel=0.0)


def test_beta_below_float64_range_returns_zero() -> None:
    """B(1000, 1000) is about 1e-603; log_beta keeps it."""
    assert beta(1000.0, float_b=1000.0) == 0.0


@pytest.mark.parametrize(
    ("float_a", "float_k", "float_p"),
    [
        (10000.0, -40, 0.0),
        (10000.0, -10, 2.073299202433928e-25),
        (10000.0, -5, 1.862454651795155e-07),
        (10000.0, -1, 0.15865119219356466),
        (10000.0, -0.1, 0.4614824257093641),
        (10000.0, 0.1, 0.54113746289251),
        (10000.0, 1, 0.8413487504471796),
        (10000.0, 5, 0.9999995724127545),
        (10000.0, 10, 1.0),
        (10000.0, 40, 1.0),
        (1000000.0, -40, 0.0),
        (1000000.0, -10, 5.446644693010809e-24),
        (1000000.0, -5, 2.749580359270071e-07),
        (1000000.0, -1, 0.15865521357430365),
        (1000000.0, -0.1, 0.4603031602514001),
        (1000000.0, 0.1, 0.5399588284317236),
        (1000000.0, 1, 0.8413447863683403),
        (1000000.0, 5, 0.999999701250986),
        (1000000.0, 10, 1.0),
        (1000000.0, 40, 1.0),
        (10000000.0, -40, 0.0),
        (10000000.0, -10, 6.856023602431435e-24),
        (10000000.0, -5, 2.829105758297979e-07),
        (10000000.0, -1, 0.15865524989767946),
        (10000000.0, -0.1, 0.46021358708943877),
        (10000000.0, 0.1, 0.5398692610060379),
        (10000000.0, 1, 0.8413447501005068),
        (10000000.0, 5, 0.9999997095670428),
        (10000000.0, 10, 1.0),
        (10000000.0, 40, 1.0),
        (100000000.0, -40, 0.0),
        (100000000.0, -10, 7.369931066896994e-24),
        (100000000.0, -5, 2.854642139958626e-07),
        (100000000.0, -1, 0.15865525352814383),
        (100000000.0, -0.1, 0.4601852621889073),
        (100000000.0, 0.1, 0.539840936679228),
        (100000000.0, 1, 0.8413447464717988),
        (100000000.0, 5, 0.9999997121570313),
        (100000000.0, 10, 1.0),
        (100000000.0, 40, 1.0),
    ],
)
def test_incomplete_gamma_both_sides_of_large_shape_converge_within_error(
    float_a: float, *, float_k: float, float_p: float
) -> None:
    """P and Q at x = a + k√a; P by mpmath 1.4.1 quadrature of the density at 50 digits."""
    float_x = float_a + float_k * math.sqrt(float_a)
    float_tolerance = {1e4: 5e-11, 1e6: 1e-8, 1e7: 1e-6, 1e8: 1e-6}[float_a]
    assert (
        regularized_lower_incomplete_gamma(float_a, float_x=float_x),
        regularized_upper_incomplete_gamma(float_a, float_x=float_x),
    ) == pytest.approx((float_p, 1.0 - float_p), abs=float_tolerance)


@pytest.mark.parametrize("float_x", [1.0, 1e8 - 1e6, 1e8, 1e9])
def test_incomplete_gamma_shape_above_gamma_limit_is_refused(float_x: float) -> None:
    """Above 1e8 the whole line is refused, not only the part that would not converge."""
    with pytest.raises(RuntimeError, match="cannot resolve shapes above 1e\\+08"):
        regularized_lower_incomplete_gamma(1.01e8, float_x=float_x)


@pytest.mark.parametrize(
    ("float_a", "float_b", "float_x", "float_expected"),
    [
        (10000.0, 10000.0, 0.4964645544791005, 0.1586613031239534),
        (10000.0, 10000.0, 0.5017677227604498, 0.6914564103168834),
        (10000.0, 10000.0, 0.507070891041799, 0.9772512180706426),
        (1000000.0, 2000000.0, 0.3330611678517183, 0.15865528754090324),
        (1000000.0, 2000000.0, 0.3334694160741408, 0.691498353152783),
        (1000000.0, 2000000.0, 0.3338776642965633, 0.9772278398134261),
    ],
)
def test_incomplete_beta_two_large_shapes_near_mean_match(
    float_a: float, *, float_b: float, float_x: float, float_expected: float
) -> None:
    """I_x near the mean by mpmath 1.4.1 quadrature of the density at 50 digits."""
    assert regularized_incomplete_beta(float_a, float_b=float_b, float_x=float_x) == pytest.approx(
        float_expected, abs=1e-8
    )


@pytest.mark.parametrize(
    ("float_a", "float_b", "float_expected"),
    [
        (2.5, 99.0, -10.305639073488869),
        (99.0, 2.5, -6.6268099552284341),
        (99.0, 99.0, -133.6788070814222),
        (101.0, 101.0, -136.44142047249631),
        (2.5, 1e6, -33.337804667562361),
        (1e6, 2.5, -20.438584841472242),
        (1e-3, 5e7, -0.01830392715168579),
        (5e7, 1e-3, 24.616984915222871),
        (5e7, 5e7, -69314707.926715623),
    ],
)
def test_incomplete_beta_scale_matches_the_reference(
    float_a: float, *, float_b: float, float_expected: float
) -> None:
    """``ln (a B(a, b))`` on each side of the Stirling switch; mpmath values at 50 digits."""
    float_got = _log_beta_scale(float_a, float_b=float_b)
    assert float_got == pytest.approx(float_expected, rel=1e-13, abs=1e-13)
