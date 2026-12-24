"""Argument checks and stable beta-function pieces shared by the continuous laws."""

import math

from puremaths._internal.utils.typing import type_checker
from puremaths.special.gamma_beta import log_gamma, regularized_incomplete_beta


_FLOAT_MIN_DEGREES = 1e-3
_FLOAT_MAX_DEGREES = 1e8
_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)
_SERIES_SHAPE = 10.0
_LOG_NEGLIGIBLE = math.log(1e-30)


@type_checker
def _check_point(float_x: float) -> None:
    """Raise ``ValueError`` when the evaluation point is NaN."""
    if math.isnan(float_x):
        raise ValueError("x must not be NaN")


@type_checker
def _check_degrees(float_degrees: float, *, str_name: str) -> float:
    """Return the degrees of freedom as ``float``, or raise outside the supported domain."""
    if not _FLOAT_MIN_DEGREES <= float_degrees <= _FLOAT_MAX_DEGREES:
        raise ValueError(
            f"{str_name} must be in [{_FLOAT_MIN_DEGREES:g}, {_FLOAT_MAX_DEGREES:g}], "
            f"got {float_degrees}"
        )
    return float(float_degrees)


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
def _log_beta_tail(float_a: float, *, float_b: float) -> float:
    """Return ``ln B(a, b) - a ln(a/(a+b)) - b ln(b/(a+b))``."""
    return (
        _HALF_LOG_TWO_PI
        - 0.5 * math.log(float_a * float_b / (float_a + float_b))
        + _stirling_tail(float_a)
        + _stirling_tail(float_b)
        - _stirling_tail(float_a + float_b)
    )


@type_checker
def _log_beta_stable(float_a: float, *, float_b: float) -> float:
    """Return ``ln B(a, b)`` without cancelling large ``ln Γ`` values."""
    return (
        _log_beta_tail(float_a, float_b=float_b)
        - float_a * math.log1p(float_b / float_a)
        - float_b * math.log1p(float_a / float_b)
    )


@type_checker
def _log_one_plus_exp(float_t: float) -> float:
    """Return ``ln(1 + e^t)`` without overflow."""
    return max(float_t, 0.0) + math.log1p(math.exp(-abs(float_t)))


@type_checker
def _leading_term(float_a: float, *, float_b: float, float_log_y: float) -> float:
    """Return ``y^a / (a B(a, b))``, the first term of ``I_y(a, b)`` next to ``y = 0``."""
    float_log = float_a * float_log_y - math.log(float_a)
    return math.exp(float_log - _log_beta_stable(float_a, float_b=float_b))


@type_checker
def _pair_by_fraction(
    float_a: float, *, float_b: float, float_odds: float, float_log_odds: float
) -> tuple[float, float]:
    """Evaluate the side the continued fraction computes directly and complement it."""
    float_y = float_odds / (1.0 + float_odds)
    if float_y < (float_a + 1.0) / (float_a + float_b + 2.0):
        float_lower = regularized_incomplete_beta(float_a, float_b=float_b, float_x=float_y)
        return float_lower, 1.0 - float_lower
    float_rest = 1.0 / (1.0 + float_odds)
    float_upper = regularized_incomplete_beta(float_b, float_b=float_a, float_x=float_rest)
    return 1.0 - float_upper, float_upper


@type_checker
def _pair_next_to_zero(
    float_a: float, *, float_b: float, float_odds: float, float_log_odds: float
) -> tuple[float, float]:
    """Take the lower side from its first term, for ``y`` below 1e-30."""
    float_log_y = -_log_one_plus_exp(-float_log_odds)
    float_lower = _leading_term(float_a, float_b=float_b, float_log_y=float_log_y)
    return float_lower, 1.0 - float_lower


@type_checker
def _pair_next_to_one(
    float_a: float, *, float_b: float, float_odds: float, float_log_odds: float
) -> tuple[float, float]:
    """Take the upper side from its first term, for ``1 - y`` below 1e-30."""
    float_log_rest = -_log_one_plus_exp(float_log_odds)
    float_upper = _leading_term(float_b, float_b=float_a, float_log_y=float_log_rest)
    return 1.0 - float_upper, float_upper


_PAIR_BY_REGION = (_pair_by_fraction, _pair_next_to_zero, _pair_next_to_one)


@type_checker
def _beta_pair(
    float_a: float, *, float_b: float, float_odds: float, float_log_odds: float
) -> tuple[float, float]:
    """Return ``(I_y(a, b), I_(1-y)(b, a))`` for ``y`` given by its odds ``y / (1 - y)``.

    Each side is computed where it is small or converges directly, so ``y`` next to 0 or 1
    is never rounded through ``1 - y``. Next to the ends the first term of the series is
    used, in logarithms, because the odds themselves may overflow or underflow.
    """
    bool_next_to_zero = -_log_one_plus_exp(-float_log_odds) < _LOG_NEGLIGIBLE
    bool_next_to_one = -_log_one_plus_exp(float_log_odds) < _LOG_NEGLIGIBLE
    return _PAIR_BY_REGION[bool_next_to_zero + 2 * bool_next_to_one](
        float_a, float_b=float_b, float_odds=float_odds, float_log_odds=float_log_odds
    )
