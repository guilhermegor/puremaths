"""Gamma and beta functions and their regularized incomplete forms, in ``float64``.

All results are approximations (Lanczos, power series, continued fractions), so they are
``float`` values accurate to roughly 1e-14 relative error, not exact decimals.
"""

import math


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
_EPSILON = 1e-16
_TINY = 1e-300
_MAX_GAMMA_ARGUMENT = 171.6
_REFLECTION_THRESHOLD = 0.5


def _lanczos_sum(float_z: float) -> float:
    """Evaluate the Lanczos partial-fraction series at ``z = x - 1``."""
    float_series = _LANCZOS_COEFFICIENTS[0]
    for int_k in range(1, len(_LANCZOS_COEFFICIENTS)):
        float_series += _LANCZOS_COEFFICIENTS[int_k] / (float_z + int_k)
    return float_series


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


def _check_not_pole(float_x: float) -> None:
    """Raise ``ValueError`` when ``x`` is a non-positive integer, where Γ has a pole."""
    if float_x <= 0.0 and float_x == math.floor(float_x):
        raise ValueError(f"gamma has a pole at non-positive integer x={float_x}")


def log_gamma(float_x: float) -> float:
    """Return ``ln |Γ(x)|`` by the Lanczos approximation (g = 7, 9 terms).

    Parameters
    ----------
    float_x : float
        Argument; may be negative but not a non-positive integer.

    Returns
    -------
    float
        The natural log of the absolute value of Γ(x), relative error about 1e-14.

    Raises
    ------
    ValueError
        If ``float_x`` is zero or a negative integer (a pole of Γ), or is not finite.
    """
    if not math.isfinite(float_x):
        raise ValueError(f"x must be finite, got {float_x}")
    _check_not_pole(float_x)
    if float_x < _REFLECTION_THRESHOLD:
        float_sine = abs(math.sin(math.pi * float_x))
        return math.log(math.pi / float_sine) - _log_gamma_positive(1.0 - float_x)
    return _log_gamma_positive(float_x)


def gamma(float_x: float) -> float:
    """Return Γ(x) by the Lanczos approximation, with the reflection formula for x < 0.5.

    Parameters
    ----------
    float_x : float
        Argument; may be negative but not a non-positive integer.

    Returns
    -------
    float
        Γ(x), relative error about 1e-14.

    Raises
    ------
    ValueError
        If ``float_x`` is zero or a negative integer, or is not finite.
    OverflowError
        If Γ(x) exceeds the ``float64`` range (x above about 171.6).
    """
    if float_x > _MAX_GAMMA_ARGUMENT:
        raise OverflowError(f"gamma({float_x}) overflows float64")
    float_log = log_gamma(float_x)
    if float_x > 0.0:
        return math.exp(float_log)
    float_sign = 1.0 if math.floor(float_x) % 2 == 0 else -1.0
    return float_sign * math.exp(float_log)


def log_beta(float_a: float, *, float_b: float) -> float:
    """Return ``ln B(a, b) = ln Γ(a) + ln Γ(b) - ln Γ(a + b)`` for ``a, b > 0``.

    Raises
    ------
    ValueError
        If ``a`` or ``b`` is not positive.
    """
    if float_a <= 0.0 or float_b <= 0.0:
        raise ValueError(f"a and b must be positive, got a={float_a}, b={float_b}")
    return log_gamma(float_a) + log_gamma(float_b) - log_gamma(float_a + float_b)


def beta(float_a: float, *, float_b: float) -> float:
    """Return the beta function ``B(a, b) = Γ(a)Γ(b) / Γ(a + b)`` for ``a, b > 0``.

    Raises
    ------
    ValueError
        If ``a`` or ``b`` is not positive.
    """
    return math.exp(log_beta(float_a, float_b=float_b))


def _check_gamma_arguments(float_a: float, *, float_x: float) -> None:
    """Raise ``ValueError`` unless ``a > 0`` and ``x >= 0``."""
    if float_a <= 0.0 or float_x < 0.0:
        raise ValueError(f"need a > 0 and x >= 0, got a={float_a}, x={float_x}")


def _gamma_series(float_a: float, *, float_x: float) -> float:
    """Return ``P(a, x)`` by its power series, converging fast for ``x < a + 1``."""
    float_term = 1.0 / float_a
    float_total = float_term
    for int_n in range(1, _MAX_ITERATIONS):
        float_term *= float_x / (float_a + int_n)
        float_total += float_term
        if abs(float_term) < abs(float_total) * _EPSILON:
            break
    else:
        raise RuntimeError("incomplete gamma series did not converge")
    return float_total * math.exp(-float_x + float_a * math.log(float_x) - log_gamma(float_a))


def _gamma_continued_fraction(float_a: float, *, float_x: float) -> float:
    """Return ``Q(a, x)`` by its continued fraction (modified Lentz), for ``x >= a + 1``."""
    float_b = float_x + 1.0 - float_a
    float_c = 1.0 / _TINY
    float_d = 1.0 / float_b
    float_h = float_d
    for int_i in range(1, _MAX_ITERATIONS):
        float_an = -int_i * (int_i - float_a)
        float_b += 2.0
        float_d = float_an * float_d + float_b
        float_d = _TINY if abs(float_d) < _TINY else float_d
        float_c = float_b + float_an / float_c
        float_c = _TINY if abs(float_c) < _TINY else float_c
        float_d = 1.0 / float_d
        float_delta = float_d * float_c
        float_h *= float_delta
        if abs(float_delta - 1.0) < _EPSILON:
            break
    else:
        raise RuntimeError("incomplete gamma continued fraction did not converge")
    return float_h * math.exp(-float_x + float_a * math.log(float_x) - log_gamma(float_a))


def regularized_lower_incomplete_gamma(float_a: float, *, float_x: float) -> float:
    """Return ``P(a, x) = γ(a, x) / Γ(a)``, the regularized lower incomplete gamma.

    Uses the power series for ``x < a + 1`` and the continued fraction (modified Lentz) for
    the complement otherwise.

    Parameters
    ----------
    float_a : float
        Shape, positive.
    float_x : float
        Upper limit of integration, non-negative.

    Returns
    -------
    float
        P(a, x) in [0, 1], absolute error about 1e-14.

    Raises
    ------
    ValueError
        If ``a <= 0`` or ``x < 0``.
    RuntimeError
        If the iteration does not converge within 10 000 terms (huge ``a``).
    """
    _check_gamma_arguments(float_a, float_x=float_x)
    if float_x == 0.0:
        return 0.0
    if float_x < float_a + 1.0:
        return _gamma_series(float_a, float_x=float_x)
    return 1.0 - _gamma_continued_fraction(float_a, float_x=float_x)


def regularized_upper_incomplete_gamma(float_a: float, *, float_x: float) -> float:
    """Return ``Q(a, x) = 1 - P(a, x)``, the regularized upper incomplete gamma.

    Computed directly from the continued fraction for ``x >= a + 1``, so the upper tail
    keeps its relative precision instead of cancelling against 1.

    Raises
    ------
    ValueError
        If ``a <= 0`` or ``x < 0``.
    RuntimeError
        If the iteration does not converge within 10 000 terms.
    """
    _check_gamma_arguments(float_a, float_x=float_x)
    if float_x == 0.0:
        return 1.0
    if float_x < float_a + 1.0:
        return 1.0 - _gamma_series(float_a, float_x=float_x)
    return _gamma_continued_fraction(float_a, float_x=float_x)


def _beta_continued_fraction(float_a: float, *, float_b: float, float_x: float) -> float:
    """Return the continued fraction of ``I_x(a, b)`` by modified Lentz."""
    float_qab = float_a + float_b
    float_qap = float_a + 1.0
    float_qam = float_a - 1.0
    float_c = 1.0
    float_d = 1.0 - float_qab * float_x / float_qap
    float_d = 1.0 / (_TINY if abs(float_d) < _TINY else float_d)
    float_h = float_d
    for int_m in range(1, _MAX_ITERATIONS):
        float_m2 = 2.0 * int_m
        float_aa = (
            int_m * (float_b - int_m) * float_x / ((float_qam + float_m2) * (float_a + float_m2))
        )
        float_d = 1.0 + float_aa * float_d
        float_d = 1.0 / (_TINY if abs(float_d) < _TINY else float_d)
        float_c = 1.0 + float_aa / float_c
        float_c = _TINY if abs(float_c) < _TINY else float_c
        float_h *= float_d * float_c
        float_aa = -(float_a + int_m) * (float_qab + int_m) * float_x
        float_aa /= (float_a + float_m2) * (float_qap + float_m2)
        float_d = 1.0 + float_aa * float_d
        float_d = 1.0 / (_TINY if abs(float_d) < _TINY else float_d)
        float_c = 1.0 + float_aa / float_c
        float_c = _TINY if abs(float_c) < _TINY else float_c
        float_delta = float_d * float_c
        float_h *= float_delta
        if abs(float_delta - 1.0) < _EPSILON:
            return float_h
    raise RuntimeError("incomplete beta continued fraction did not converge")


def regularized_incomplete_beta(float_a: float, *, float_b: float, float_x: float) -> float:
    """Return ``I_x(a, b) = B(x; a, b) / B(a, b)``, the regularized incomplete beta.

    The continued fraction converges fast for ``x < (a + 1) / (a + b + 2)``; otherwise the
    symmetry ``I_x(a, b) = 1 - I_(1-x)(b, a)`` swaps the arguments.

    Parameters
    ----------
    float_a, float_b : float
        Shape parameters, positive.
    float_x : float
        Evaluation point in [0, 1].

    Returns
    -------
    float
        I_x(a, b) in [0, 1], absolute error about 1e-14.

    Raises
    ------
    ValueError
        If ``a <= 0``, ``b <= 0`` or ``x`` is outside [0, 1].
    RuntimeError
        If the continued fraction does not converge within 10 000 terms.
    """
    if float_a <= 0.0 or float_b <= 0.0 or not 0.0 <= float_x <= 1.0:
        raise ValueError(
            f"need a, b > 0 and 0 <= x <= 1, got a={float_a}, b={float_b}, x={float_x}"
        )
    if float_x in {0.0, 1.0}:
        return float_x
    float_front = math.exp(
        -log_beta(float_a, float_b=float_b)
        + float_a * math.log(float_x)
        + float_b * math.log1p(-float_x)
    )
    if float_x < (float_a + 1.0) / (float_a + float_b + 2.0):
        return (
            float_front
            * _beta_continued_fraction(float_a, float_b=float_b, float_x=float_x)
            / float_a
        )
    return (
        1.0
        - float_front
        * _beta_continued_fraction(float_b, float_b=float_a, float_x=1.0 - float_x)
        / float_b
    )
