"""Gamma and beta functions and their regularized incomplete forms, in ``float64``.

All results are approximations (Lanczos, power series, continued fractions), so they are
``float`` values, not exact decimals: about 1e-12 or better for moderate arguments, and
less precise as the arguments grow.

Branching on the argument region is done by indexing a tuple of functions with a boolean
sum, which keeps every function at a single decision point.
"""

from collections.abc import Callable
import math
import sys
from typing import Protocol

from puremaths._internal.utils.typing import type_checker


class _GammaRegion(Protocol):
    """A function of ``(a, x)`` with ``x`` keyword-only."""

    def __call__(self, float_a: float, *, float_x: float) -> float:
        """Evaluate at shape ``a`` and point ``x``."""


class _GammaPair(Protocol):
    """A function of two shapes, the smaller one first."""

    def __call__(self, float_small: float, *, float_big: float) -> float:
        """Evaluate at the two shapes."""


class _BetaRegion(Protocol):
    """A function of ``(a, b, x)`` with ``b`` and ``x`` keyword-only."""

    def __call__(self, float_a: float, *, float_b: float, float_x: float) -> float:
        """Evaluate at shapes ``a``, ``b`` and point ``x``."""


_LANCZOS_G = 7.0
_LANCZOS_COEFFICIENTS: tuple[float, ...] = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)
_MAX_ITERATIONS = 10_000
_MAX_SHAPE = 1e10
_MAX_GAMMA_SHAPE = 1e8
_GAMMA_ITERATIONS_PER_ROOT_SHAPE = 10.0
_EPSILON = sys.float_info.epsilon
_TINY = 1e-300
_LOG_FLOAT_MAX = math.log(sys.float_info.max)
_REFLECTION_THRESHOLD = 0.5
_LINEAR_SINE_THRESHOLD = 1e-9
_SERIES_SHAPE = 10.0
_STABLE_BETA_SHAPE = 100.0
_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)


@type_checker
def _lanczos_sum(float_z: float) -> float:
    """Evaluate the Lanczos partial-fraction series at ``z = x - 1``."""
    return _LANCZOS_COEFFICIENTS[0] + sum(
        float_coefficient / (float_z + int_k)
        for int_k, float_coefficient in enumerate(_LANCZOS_COEFFICIENTS[1:], start=1)
    )


@type_checker
def _log_gamma_positive(float_x: float) -> float:
    """Return ``ln Γ(x)`` for ``x >= 0.5`` by the Lanczos approximation."""
    float_z = float_x - 1.0
    float_t = float_z + _LANCZOS_G + 0.5
    return (
        0.5 * math.log(2.0 * math.pi)
        + (float_z + 0.5) * math.log(float_t)
        - float_t
        + math.log(_lanczos_sum(float_z))
    )


@type_checker
def _log_gamma_reflected(float_x: float) -> float:
    """Return ``ln |Γ(x)|`` for ``x < 0.5`` through ``Γ(x)Γ(1-x) = π / sin(πx)``."""
    float_offset = abs(float_x - round(float_x))
    tuple_sine_over_pi = (float_offset, math.sin(math.pi * float_offset) / math.pi)
    float_sine_over_pi = tuple_sine_over_pi[float_offset > _LINEAR_SINE_THRESHOLD]
    return -math.log(float_sine_over_pi) - _log_gamma_positive(1.0 - float_x)


_LOG_GAMMA_BY_REGION: tuple[Callable[[float], float], ...] = (
    _log_gamma_positive,
    _log_gamma_reflected,
)


@type_checker
def _check_finite(float_value: float, *, str_name: str) -> None:
    """Raise ``ValueError`` when the argument called ``str_name`` is infinite or NaN."""
    if not math.isfinite(float_value):
        raise ValueError(f"{str_name} must be finite, got {float_value}")


@type_checker
def _check_not_pole(float_x: float) -> None:
    """Raise ``ValueError`` when ``x`` is a non-positive integer, where Γ has a pole."""
    if float_x <= 0.0 and float_x == math.floor(float_x):
        raise ValueError(f"gamma has a pole at non-positive integer x={float_x}")


@type_checker
def _check_no_overflow(float_log: float, *, str_call: str) -> None:
    """Raise ``OverflowError`` when ``exp(float_log)`` cannot be held by ``float64``."""
    if float_log > _LOG_FLOAT_MAX:
        raise OverflowError(f"{str_call} overflows float64")


@type_checker
def _check_log_finite(float_log: float, *, float_x: float) -> None:
    """Raise ``OverflowError`` when ``ln |Γ(x)|`` itself is beyond ``float64``."""
    if math.isinf(float_log):
        raise OverflowError(f"log_gamma({float_x}) overflows float64")


@type_checker
def log_gamma(float_x: float) -> float:
    """Return ``ln |Γ(x)|`` by the Lanczos approximation [1]_ (g = 7, 9 terms).

    Parameters
    ----------
    float_x : float
        Argument; may be negative but not a non-positive integer.

    Returns
    -------
    float
        ln |Γ(x)|, error about 1e-14 relative to max(1, |ln Γ|).

    Raises
    ------
    ValueError
        If ``float_x`` is zero or a negative integer (a pole of Γ), or is not finite.
    OverflowError
        If ln |Γ(x)| exceeds the ``float64`` range: x above about 2.5e305.

    References
    ----------
    .. [1] LANCZOS, C. A precise approximation of the gamma function. *Journal of the
       Society for Industrial and Applied Mathematics, Series B: Numerical Analysis*,
       v. 1, p. 86-96, 1964.
    .. [2] PRESS, W. H.; TEUKOLSKY, S. A.; VETTERLING, W. T.; FLANNERY, B. P. *Numerical
       Recipes: the art of scientific computing*. 3rd ed. Cambridge: Cambridge University
       Press, 2007. ISBN 978-0-521-88068-8. Chap. 6.
    .. [3] ABRAMOWITZ, M.; STEGUN, I. A. (ed.). *Handbook of Mathematical Functions with
       Formulas, Graphs, and Mathematical Tables*. New York: Dover, 1972.
       ISBN 978-0-486-61272-0. Chap. 6.
    """
    float_x = float(float_x)
    _check_finite(float_x, str_name="x")
    _check_not_pole(float_x)
    float_log = _LOG_GAMMA_BY_REGION[float_x < _REFLECTION_THRESHOLD](float_x)
    _check_log_finite(float_log, float_x=float_x)
    return float_log


@type_checker
def gamma(float_x: float) -> float:
    """Return Γ(x) by the Lanczos approximation [1]_, reflected for x < 0.5 [3]_.

    Parameters
    ----------
    float_x : float
        Argument; may be negative but not a non-positive integer.

    Returns
    -------
    float
        Γ(x), relative error below 1e-12 (grows with x, as exp amplifies the log error).
        Values too small for ``float64`` (large negative x) return ``±0.0`` without an error,
        and subnormal results (near x = -171.5) hold fewer digits than the bound above.

    Raises
    ------
    ValueError
        If ``float_x`` is zero or a negative integer, or is not finite.
    OverflowError
        If Γ(x) exceeds the ``float64`` range: x above about 171.6, or x within about 5.6e-309
        of zero.

    References
    ----------
    .. [1] LANCZOS, C. A precise approximation of the gamma function. *Journal of the
       Society for Industrial and Applied Mathematics, Series B: Numerical Analysis*,
       v. 1, p. 86-96, 1964.
    .. [2] PRESS, W. H.; TEUKOLSKY, S. A.; VETTERLING, W. T.; FLANNERY, B. P. *Numerical
       Recipes: the art of scientific computing*. 3rd ed. Cambridge: Cambridge University
       Press, 2007. ISBN 978-0-521-88068-8. Chap. 6.
    .. [3] ABRAMOWITZ, M.; STEGUN, I. A. (ed.). *Handbook of Mathematical Functions with
       Formulas, Graphs, and Mathematical Tables*. New York: Dover, 1972.
       ISBN 978-0-486-61272-0. Chap. 6.
    """
    float_x = float(float_x)
    float_log = log_gamma(float_x)
    _check_no_overflow(float_log, str_call=f"gamma({float_x})")
    int_negative_odd = (float_x < 0.0) * (math.floor(float_x) % 2)
    return (1.0 - 2.0 * int_negative_odd) * math.exp(float_log)


@type_checker
def _check_positive(float_a: float, *, float_b: float) -> None:
    """Raise ``ValueError`` unless both ``a`` and ``b`` are finite and positive."""
    _check_finite(float_a, str_name="a")
    _check_finite(float_b, str_name="b")
    if float_a <= 0.0 or float_b <= 0.0:
        raise ValueError(f"a and b must be positive, got a={float_a}, b={float_b}")


@type_checker
def log_beta(float_a: float, *, float_b: float) -> float:
    """Return ``ln B(a, b) = ln Γ(a) + ln Γ(b) - ln Γ(a + b)`` for ``a, b > 0``.

    Parameters
    ----------
    float_a : float
        First shape, positive.
    float_b : float
        Second shape, positive.

    Returns
    -------
    float
        ln B(a, b). Absolute error grows with the shapes, since it subtracts large
        ``ln Γ`` values: observed at most 1e-11 for shapes up to 1e3 and 3e-4 up to 1e10
        (random sampling, not a proof).

    Raises
    ------
    ValueError
        If ``a`` or ``b`` is not positive, or is NaN or infinite.
    RuntimeError
        If ``a`` or ``b`` is above 1e10, where the subtraction loses the result (with
        ``a = 1`` the error would be 0.06 at ``b = 1e13`` and 1.5 at ``b = 1e15``).

    References
    ----------
    .. [1] PRESS, W. H.; TEUKOLSKY, S. A.; VETTERLING, W. T.; FLANNERY, B. P. *Numerical
       Recipes: the art of scientific computing*. 3rd ed. Cambridge: Cambridge University
       Press, 2007. ISBN 978-0-521-88068-8. Chap. 6.
    .. [2] ABRAMOWITZ, M.; STEGUN, I. A. (ed.). *Handbook of Mathematical Functions with
       Formulas, Graphs, and Mathematical Tables*. New York: Dover, 1972.
       ISBN 978-0-486-61272-0. Chap. 6.
    """
    float_a, float_b = float(float_a), float(float_b)
    _check_positive(float_a, float_b=float_b)
    _check_resolvable(float_a, float_b=float_b)
    return log_gamma(float_a) + log_gamma(float_b) - log_gamma(float_a + float_b)


@type_checker
def beta(float_a: float, *, float_b: float) -> float:
    """Return the beta function ``B(a, b) = Γ(a)Γ(b) / Γ(a + b)`` for ``a, b > 0``.

    Parameters
    ----------
    float_a : float
        First shape, positive.
    float_b : float
        Second shape, positive.

    Returns
    -------
    float
        B(a, b), through ``exp`` of :func:`log_beta`, so its relative error is the absolute
        error of that logarithm. A value below the ``float64`` range returns ``0.0`` without
        an error, as ``B(1000, 1000)`` does; use :func:`log_beta` there.

    Raises
    ------
    ValueError
        If ``a`` or ``b`` is not positive, or is NaN or infinite.
    RuntimeError
        If ``a`` or ``b`` is above 1e10, as in :func:`log_beta`.
    OverflowError
        If B(a, b) exceeds the ``float64`` range, as for ``a = b = 1e-308``.

    References
    ----------
    .. [1] PRESS, W. H.; TEUKOLSKY, S. A.; VETTERLING, W. T.; FLANNERY, B. P. *Numerical
       Recipes: the art of scientific computing*. 3rd ed. Cambridge: Cambridge University
       Press, 2007. ISBN 978-0-521-88068-8. Chap. 6.
    """
    float_log = log_beta(float_a, float_b=float_b)
    _check_no_overflow(float_log, str_call=f"beta({float_a}, {float_b})")
    return math.exp(float_log)


@type_checker
def _check_gamma_arguments(float_a: float, *, float_x: float) -> None:
    """Raise ``ValueError`` unless ``a > 0`` and ``x >= 0``."""
    _check_finite(float_a, str_name="a")
    _check_finite(float_x, str_name="x")
    if float_a <= 0.0 or float_x < 0.0:
        raise ValueError(f"need a > 0 and x >= 0, got a={float_a}, x={float_x}")


@type_checker
def _check_gamma_resolvable(float_a: float, *, float_x: float) -> None:
    """Raise ``RuntimeError`` for a shape whose prefactor cancels too far in ``float64``."""
    if float_x > 0.0 and float_a > _MAX_GAMMA_SHAPE:
        raise RuntimeError(
            f"incomplete gamma cannot resolve shapes above {_MAX_GAMMA_SHAPE:g}, got a={float_a}"
        )


@type_checker
def _check_converged(*, bool_converged: bool, str_name: str) -> None:
    """Raise ``RuntimeError`` when an iteration stopped on its budget without converging."""
    if not bool_converged:
        raise RuntimeError(f"{str_name} did not converge within its iteration limit")


@type_checker
def _floor_tiny(float_value: float) -> float:
    """Replace a value too close to zero by ``_TINY``, as the Lentz method requires."""
    return max(abs(float_value), _TINY) * math.copysign(1.0, float_value)


@type_checker
def _gamma_prefactor(float_a: float, *, float_x: float) -> float:
    """Return ``x^a e^-x / Γ(a)``, evaluated in log space to avoid overflow."""
    return math.exp(-float_x + float_a * math.log(float_x) - log_gamma(float_a))


@type_checker
def _gamma_budget(float_a: float, *, float_scale: float) -> int:
    """Return the iteration cap, growing with √a; 0 when the scale has underflowed."""
    int_extra = int(_GAMMA_ITERATIONS_PER_ROOT_SHAPE * math.sqrt(float_a))
    return (_MAX_ITERATIONS + int_extra) * (float_scale > 0.0)


@type_checker
def _gamma_series(float_a: float, *, float_x: float) -> float:
    """Return ``P(a, x)`` by its power series, converging fast for ``x < a + 1``."""
    float_term = 1.0
    float_total = float_term
    int_n = 0
    float_log_scale = -float_x + float_a * math.log(float_x) - log_gamma(float_a + 1.0)
    float_scale = math.exp(float_log_scale)
    int_budget = _gamma_budget(float_a, float_scale=float_scale)
    while abs(float_term) >= abs(float_total) * _EPSILON and int_n < int_budget:
        int_n += 1
        float_term *= float_x / (float_a + int_n)
        float_total += float_term
    _check_converged(
        bool_converged=float_scale == 0.0 or abs(float_term) < abs(float_total) * _EPSILON,
        str_name="incomplete gamma series",
    )
    return min(float_total * float_scale, 1.0)


@type_checker
def _gamma_continued_fraction(float_a: float, *, float_x: float) -> float:
    """Return ``Q(a, x)`` by its continued fraction (modified Lentz), for ``x >= a + 1``."""
    float_b = float_x + 1.0 - float_a
    float_c = 1.0 / _TINY
    float_d = 1.0 / float_b
    float_h = float_d
    float_delta = 0.0
    int_i = 0
    float_prefactor = _gamma_prefactor(float_a, float_x=float_x)
    int_budget = _gamma_budget(float_a, float_scale=float_prefactor)
    while abs(float_delta - 1.0) >= _EPSILON and int_i < int_budget:
        int_i += 1
        float_an = -int_i * (int_i - float_a)
        float_b += 2.0
        float_d = 1.0 / _floor_tiny(float_an * float_d + float_b)
        float_c = _floor_tiny(float_b + float_an / float_c)
        float_delta = float_d * float_c
        float_h *= float_delta
    _check_converged(
        bool_converged=float_prefactor == 0.0 or abs(float_delta - 1.0) < _EPSILON,
        str_name="incomplete gamma continued fraction",
    )
    return float_h * float_prefactor


@type_checker
def _lower_at_zero(float_a: float, *, float_x: float) -> float:  # noqa: ARG001
    """Return ``P(a, 0) = 0``."""
    return 0.0


@type_checker
def _upper_at_zero(float_a: float, *, float_x: float) -> float:  # noqa: ARG001
    """Return ``Q(a, 0) = 1``."""
    return 1.0


@type_checker
def _lower_from_series(float_a: float, *, float_x: float) -> float:
    """Return ``P(a, x)`` from the series."""
    return _gamma_series(float_a, float_x=float_x)


@type_checker
def _lower_from_fraction(float_a: float, *, float_x: float) -> float:
    """Return ``P(a, x)`` as ``1 - Q`` from the continued fraction."""
    return 1.0 - _gamma_continued_fraction(float_a, float_x=float_x)


@type_checker
def _upper_from_series(float_a: float, *, float_x: float) -> float:
    """Return ``Q(a, x)`` as ``1 - P`` from the series."""
    return 1.0 - _gamma_series(float_a, float_x=float_x)


_LOWER_BY_REGION: tuple[_GammaRegion, ...] = (
    _lower_at_zero,
    _lower_from_series,
    _lower_from_fraction,
)
_UPPER_BY_REGION: tuple[_GammaRegion, ...] = (
    _upper_at_zero,
    _upper_from_series,
    _gamma_continued_fraction,
)


@type_checker
def _gamma_region(float_a: float, *, float_x: float) -> int:
    """Return 0 for ``x = 0``, 1 for ``0 < x < a + 1`` and 2 for ``x >= a + 1``."""
    return (float_x > 0.0) + (float_x - float_a >= 1.0)


@type_checker
def regularized_lower_incomplete_gamma(float_a: float, *, float_x: float) -> float:
    """Return ``P(a, x) = γ(a, x) / Γ(a)``, the regularized lower incomplete gamma.

    Uses the power series for ``x < a + 1`` and the continued fraction (modified Lentz) for
    the complement otherwise, as in [1]_.

    Parameters
    ----------
    float_a : float
        Shape, positive.
    float_x : float
        Upper limit of integration, non-negative.

    Returns
    -------
    float
        P(a, x) in [0, 1]. Observed absolute error (random sampling, not a proof) is at most
        1e-12 for ``a <= 1e3``, 5e-11 up to 1e4, 1e-8 up to 1e6 and 1e-6 up to 1e8.

    Raises
    ------
    ValueError
        If ``a <= 0``, ``x < 0``, or either is NaN or infinite.
    RuntimeError
        If ``x > 0`` and ``a`` is above 1e8. Up to that shape every ``x`` converges, a call
        taking up to about 0.1 s near ``x = a``.

    References
    ----------
    .. [1] PRESS, W. H.; TEUKOLSKY, S. A.; VETTERLING, W. T.; FLANNERY, B. P. *Numerical
       Recipes: the art of scientific computing*. 3rd ed. Cambridge: Cambridge University
       Press, 2007. ISBN 978-0-521-88068-8. Chap. 6.
    """
    float_a, float_x = float(float_a), float(float_x)
    _check_gamma_arguments(float_a, float_x=float_x)
    _check_gamma_resolvable(float_a, float_x=float_x)
    return _LOWER_BY_REGION[_gamma_region(float_a, float_x=float_x)](float_a, float_x=float_x)


@type_checker
def regularized_upper_incomplete_gamma(float_a: float, *, float_x: float) -> float:
    """Return ``Q(a, x) = 1 - P(a, x)``, the regularized upper incomplete gamma.

    Computed directly from the continued fraction for ``x >= a + 1``, so the upper tail
    keeps its relative precision instead of cancelling against 1.

    Parameters
    ----------
    float_a : float
        Shape, positive.
    float_x : float
        Lower limit of integration, non-negative.

    Returns
    -------
    float
        Q(a, x) in [0, 1], with the same absolute error as P.

    Raises
    ------
    ValueError
        If ``a <= 0``, ``x < 0``, or either is NaN or infinite.
    RuntimeError
        If ``x > 0`` and ``a`` is above 1e8. Up to that shape every ``x`` converges, a call
        taking up to about 0.1 s near ``x = a``.

    References
    ----------
    .. [1] PRESS, W. H.; TEUKOLSKY, S. A.; VETTERLING, W. T.; FLANNERY, B. P. *Numerical
       Recipes: the art of scientific computing*. 3rd ed. Cambridge: Cambridge University
       Press, 2007. ISBN 978-0-521-88068-8. Chap. 6.
    """
    float_a, float_x = float(float_a), float(float_x)
    _check_gamma_arguments(float_a, float_x=float_x)
    _check_gamma_resolvable(float_a, float_x=float_x)
    return _UPPER_BY_REGION[_gamma_region(float_a, float_x=float_x)](float_a, float_x=float_x)


@type_checker
def _lentz_step(float_term: float, *, float_c: float, float_d: float) -> tuple[float, float]:
    """Advance the Lentz recurrence by one partial numerator, returning the new ``(c, d)``."""
    float_new_d = 1.0 / _floor_tiny(1.0 + float_term * float_d)
    float_new_c = _floor_tiny(1.0 + float_term / float_c)
    return float_new_c, float_new_d


@type_checker
def _beta_even_term(float_a: float, *, float_b: float, float_x: float, int_m: int) -> float:
    """Return the ``d_(2m)`` numerator of the incomplete-beta continued fraction."""
    float_m2 = 2.0 * int_m
    return (
        int_m * (float_b - int_m) * float_x / ((float_a - 1.0 + float_m2) * (float_a + float_m2))
    )


@type_checker
def _beta_odd_term(float_a: float, *, float_b: float, float_x: float, int_m: int) -> float:
    """Return the ``d_(2m+1)`` numerator of the incomplete-beta continued fraction."""
    float_m2 = 2.0 * int_m
    float_numerator = -(float_a + int_m) * (float_a + float_b + int_m) * float_x
    return float_numerator / ((float_a + float_m2) * (float_a + 1.0 + float_m2))


@type_checker
def _beta_continued_fraction(float_a: float, *, float_b: float, float_x: float) -> float:
    """Return the continued fraction of ``I_x(a, b)`` by modified Lentz."""
    float_c = 1.0
    float_d = 1.0 / _floor_tiny(1.0 - (float_a + float_b) * float_x / (float_a + 1.0))
    float_h = float_d
    float_delta = 0.0
    int_m = 0
    while abs(float_delta - 1.0) >= _EPSILON and int_m < _MAX_ITERATIONS:
        int_m += 1
        float_c, float_d = _lentz_step(
            _beta_even_term(float_a, float_b=float_b, float_x=float_x, int_m=int_m),
            float_c=float_c,
            float_d=float_d,
        )
        float_h *= float_d * float_c
        float_c, float_d = _lentz_step(
            _beta_odd_term(float_a, float_b=float_b, float_x=float_x, int_m=int_m),
            float_c=float_c,
            float_d=float_d,
        )
        float_delta = float_d * float_c
        float_h *= float_delta
    _check_converged(
        bool_converged=abs(float_delta - 1.0) < _EPSILON,
        str_name="incomplete beta continued fraction",
    )
    return float_h


@type_checker
def _check_beta_arguments(float_a: float, *, float_b: float, float_x: float) -> None:
    """Raise ``ValueError`` unless ``a, b > 0`` and ``0 <= x <= 1``."""
    _check_finite(float_a, str_name="a")
    _check_finite(float_b, str_name="b")
    if float_a <= 0.0 or float_b <= 0.0 or not 0.0 <= float_x <= 1.0:
        raise ValueError(
            f"need a, b > 0 and 0 <= x <= 1, got a={float_a}, b={float_b}, x={float_x}"
        )


@type_checker
def _stirling_tail(float_a: float) -> float:
    """Return ``ln Γ(a) - ((a - 1/2) ln a - a + ln(2π)/2)``, what Stirling's formula omits.

    From ``a = 10`` on it is Stirling's series, so large shapes never subtract two large
    ``ln Γ`` values [1]_; below, both terms are small and are subtracted directly.

    References
    ----------
    .. [1] NIST. *Digital Library of Mathematical Functions*. Sec. 5.11, eq. 5.11.1.
       https://dlmf.nist.gov/5.11
    """
    if float_a < _SERIES_SHAPE:
        float_leading = (float_a - 0.5) * math.log(float_a) - float_a + _HALF_LOG_TWO_PI
        return log_gamma(float_a) - float_leading
    float_inverse = 1.0 / (float_a * float_a)
    float_series = 1 / 1260 - float_inverse / 1680
    float_series = 1 / 360 - float_inverse * float_series
    return (1 / 12 - float_inverse * float_series) / float_a


@type_checker
def _scale_small_shapes(float_small: float, *, float_big: float) -> float:
    """Return ``ln Γ(small) + ln Γ(big) - ln Γ(small + big)`` directly."""
    return log_gamma(float_small) + log_gamma(float_big) - log_gamma(float_small + float_big)


@type_checker
def _scale_one_large_shape(float_small: float, *, float_big: float) -> float:
    """Return ``ln B``, taking ``ln Γ(big + small) - ln Γ(big)`` from Stirling's formula."""
    float_difference = (
        float_small * math.log(float_big)
        + (float_big + float_small - 0.5) * math.log1p(float_small / float_big)
        - float_small
        + _stirling_tail(float_big + float_small)
        - _stirling_tail(float_big)
    )
    return log_gamma(float_small) - float_difference


@type_checker
def _scale_large_shapes(float_small: float, *, float_big: float) -> float:
    """Return ``ln B`` with all three ``ln Γ`` values expanded by Stirling's formula."""
    return (
        _HALF_LOG_TWO_PI
        - 0.5 * math.log(float_small / (1.0 + float_small / float_big))
        + _stirling_tail(float_small)
        + _stirling_tail(float_big)
        - _stirling_tail(float_small + float_big)
        - float_small * math.log1p(float_big / float_small)
        - float_big * math.log1p(float_small / float_big)
    )


_LOG_BETA_BY_REGION: tuple[_GammaPair, ...] = (
    _scale_small_shapes,
    _scale_one_large_shape,
    _scale_large_shapes,
)


@type_checker
def _log_beta_scale(float_a: float, *, float_b: float) -> float:
    """Return ``ln (a B(a, b))``, without subtracting a large ``ln Γ`` from another.

    The plain difference loses ``eps`` times ``ln Γ`` of the large shape, about 1e-7 at 5e7.
    The expansions still add terms of the size of the smaller shape, so two large shapes keep
    an absolute error of about ``eps`` times that size.
    """
    float_small, float_big = sorted((float_a, float_b))
    int_large = (float_small >= _STABLE_BETA_SHAPE) + (float_big >= _STABLE_BETA_SHAPE)
    return math.log(float_a) + _LOG_BETA_BY_REGION[int_large](float_small, float_big=float_big)


@type_checker
def _beta_term(float_a: float, *, float_b: float, float_x: float) -> float:
    """Return ``x^a (1-x)^b / (a B(a, b))``, evaluated in log space.

    ``a B(a, b)`` is taken as ``Γ(a+1) Γ(b) / Γ(a+b)``, which needs no ``1/a``.
    """
    float_log_power = float_a * math.log(float_x) + float_b * math.log1p(-float_x)
    return math.exp(float_log_power - _log_beta_scale(float_a, float_b=float_b))


@type_checker
def _beta_direct(float_a: float, *, float_b: float, float_x: float) -> float:
    """Return ``I_x(a, b)`` from the continued fraction, valid for small ``x``."""
    float_fraction = _beta_continued_fraction(float_a, float_b=float_b, float_x=float_x)
    float_term = _beta_term(float_a, float_b=float_b, float_x=float_x)
    return min(float_term * float_fraction, 1.0)


@type_checker
def _beta_swapped(float_a: float, *, float_b: float, float_x: float) -> float:
    """Return ``I_x(a, b)`` as ``1 - I_(1-x)(b, a)``, valid for large ``x``."""
    return 1.0 - _beta_direct(float_b, float_b=float_a, float_x=1.0 - float_x)


@type_checker
def _beta_endpoint(float_a: float, *, float_b: float, float_x: float) -> float:  # noqa: ARG001
    """Return ``I_0 = 0`` or ``I_1 = 1``, which is ``x`` itself."""
    return float_x


_BETA_SIDE: tuple[_BetaRegion, ...] = (_beta_direct, _beta_swapped)


@type_checker
def _check_resolvable(float_a: float, *, float_b: float) -> None:
    """Raise ``RuntimeError`` for shapes whose ``ln B`` cancels too far in ``float64``."""
    if max(float_a, float_b) > _MAX_SHAPE:
        raise RuntimeError(
            f"beta functions cannot resolve shapes above {_MAX_SHAPE:g}, "
            f"got a={float_a}, b={float_b}"
        )


@type_checker
def _beta_interior(float_a: float, *, float_b: float, float_x: float) -> float:
    """Return ``I_x(a, b)`` for ``0 < x < 1``, swapping when the fraction would converge slowly."""
    _check_resolvable(float_a, float_b=float_b)
    float_split = (float_a + 1.0) / (float_a + float_b + 2.0)
    return _BETA_SIDE[float_x >= float_split](float_a, float_b=float_b, float_x=float_x)


_BETA_BY_REGION: tuple[_BetaRegion, ...] = (
    _beta_endpoint,
    _beta_endpoint,
    _beta_interior,
)


@type_checker
def regularized_incomplete_beta(float_a: float, *, float_b: float, float_x: float) -> float:
    """Return ``I_x(a, b) = B(x; a, b) / B(a, b)``, the regularized incomplete beta.

    For moderate shapes the continued fraction converges fast for
    ``x < (a + 1) / (a + b + 2)``; otherwise the
    symmetry ``I_x(a, b) = 1 - I_(1-x)(b, a)`` swaps the arguments, as in [1]_.

    Parameters
    ----------
    float_a : float
        Shape parameter, positive.
    float_b : float
        Shape parameter, positive.
    float_x : float
        Evaluation point in [0, 1].

    Returns
    -------
    float
        I_x(a, b) in [0, 1], absolute error about 1e-14 for moderate shapes; it grows with
        ``a`` and ``b`` (observed up to 3e-5 near 1e10, bound 1e-4). Shapes above 1e10 are
        refused. The error is absolute: on the swapped side ``1 - I_(1-x)(b, a)`` cancels,
        so a tiny ``b`` can lose all relative precision, as ``I_0.95(0.5, 1e-20)``, about
        4.4e-20, returns ``0.0``.

    Raises
    ------
    ValueError
        If ``a <= 0``, ``b <= 0``, ``x`` is outside [0, 1], or ``a`` or ``b`` is NaN or infinite.
    RuntimeError
        If ``a`` or ``b`` is above 1e10 and ``0 < x < 1``, or the continued fraction does
        not converge within 10 000 terms, as for ``a = b = 1e10`` at ``x = 0.5``.

    References
    ----------
    .. [1] PRESS, W. H.; TEUKOLSKY, S. A.; VETTERLING, W. T.; FLANNERY, B. P. *Numerical
       Recipes: the art of scientific computing*. 3rd ed. Cambridge: Cambridge University
       Press, 2007. ISBN 978-0-521-88068-8. Chap. 6.
    """
    float_a, float_b, float_x = float(float_a), float(float_b), float(float_x)
    _check_beta_arguments(float_a, float_b=float_b, float_x=float_x)
    int_region = (float_x > 0.0) + (float_x < 1.0)
    return _BETA_BY_REGION[int_region](float_a, float_b=float_b, float_x=float_x)
