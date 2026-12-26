r"""The error function and its complement, in ``float64``.

Both are read off the standard normal tail :math:`Q(z) = 1 - \Phi(z)`, which the normal
distribution shares: :math:`\operatorname{erfc}(x) = 2\,Q(x\sqrt2)`. Two expansions cover the
line, a series of positive terms near zero and a continued fraction in the tail, so no small
value is ever the difference of two numbers close to 1.
"""

import math

from puremaths._internal.utils.typing import type_checker


__all__ = ["erf", "erfc"]

_SERIES_LIMIT = 3.0
_FRACTION_LEVELS = 60
_LINEAR_LIMIT = 1e-8
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
_SQRT_TWO = math.sqrt(2.0)
_LOG_SQRT_TWO_PI = 0.5 * math.log(2.0 * math.pi)


@type_checker
def _check_not_nan(float_x: float) -> None:
    """Raise ``ValueError`` when the point is NaN."""
    if math.isnan(float_x):
        raise ValueError("x must not be NaN")


@type_checker
def _log_density(float_z: float) -> float:
    """Return ``ln phi(z)``, the logarithm of the standard normal density."""
    return -0.5 * float_z * float_z - _LOG_SQRT_TWO_PI


@type_checker
def _density(float_z: float) -> float:
    """Return ``phi(z)``, the standard normal density."""
    return math.exp(_log_density(float_z))


@type_checker
def _central_area(float_z: float) -> float:
    r"""Return :math:`\Phi(z) - 1/2` for ``|z| <= 3`` by the series of [1]_.

    .. math::

        \Phi(z) - \tfrac12 = \varphi(z) \sum_{n \ge 0}
        \frac{z^{2n+1}}{1 \cdot 3 \cdots (2n+1)}

    Every term has the sign of ``z``, so the sum cancels nothing.

    References
    ----------
    .. [1] NIST. *Digital Library of Mathematical Functions*. Sec. 7.6, eq. 7.6.2, with
       ``z`` replaced by ``z / sqrt(2)``. https://dlmf.nist.gov/7.6
    """
    float_square = float_z * float_z
    float_term = float_total = float_z
    int_divisor = 1
    while float_total + float_term * float_square / (int_divisor + 2) != float_total:
        int_divisor += 2
        float_term *= float_square / int_divisor
        float_total += float_term
    return _density(float_z) * float_total


@type_checker
def _mills_denominator(float_z: float) -> float:
    r"""Return ``d`` with :math:`Q(z) = \varphi(z) / d`, for ``z > 3``.

    ``d`` is Laplace's continued fraction :math:`z + 1/(z + 2/(z + 3/(z + \cdots)))` [1]_,
    cut after 60 levels and evaluated from the inside out. It is also the hazard rate
    :math:`\varphi(z) / Q(z)`.

    References
    ----------
    .. [1] NIST. *Digital Library of Mathematical Functions*. Sec. 7.9, eq. 7.9.1, an
       equivalent form of this fraction with ``x = z / sqrt(2)``.
       https://dlmf.nist.gov/7.9
    """
    float_denominator = float_z
    for int_level in range(_FRACTION_LEVELS, 0, -1):
        float_denominator = float_z + int_level / float_denominator
    return float_denominator


@type_checker
def _upper_tail(float_z: float) -> float:
    """Return ``Q(z) = P(Z > z)`` for a standard normal ``Z``; ``z`` is not NaN."""
    if abs(float_z) <= _SERIES_LIMIT:
        return 0.5 - _central_area(float_z)
    float_tail = _density(float_z) / _mills_denominator(abs(float_z))
    return float_tail if float_z > 0.0 else 1.0 - float_tail


@type_checker
def _log_upper_tail(float_z: float) -> float:
    """Return ``ln Q(z)``, accurate where ``Q(z)`` underflows and where it rounds to 1."""
    if float_z <= 0.0:
        return math.log1p(-_upper_tail(-float_z))
    return (
        math.log(_upper_tail(float_z))
        if float_z <= _SERIES_LIMIT
        else _log_density(float_z) - math.log(_mills_denominator(float_z))
    )


@type_checker
def erf(float_x: float) -> float:
    r"""Return the error function :math:`\frac{2}{\sqrt\pi}\int_0^x e^{-t^2}\,dt` [1]_.

    Below ``|x| = 1e-8`` it is ``2x / sqrt(pi)``: the next term, ``x^2 / 3`` of it, is under
    half an ulp, and nothing underflows on the way.

    Parameters
    ----------
    float_x : float
        Any real number, the infinities included.

    Returns
    -------
    float
        ``erf(x)``, in ``[-1, 1]``.

    Raises
    ------
    ValueError
        If ``float_x`` is NaN.

    References
    ----------
    .. [1] NIST. *Digital Library of Mathematical Functions*. Sec. 7.6, eq. 7.6.2.
       https://dlmf.nist.gov/7.6
    """
    _check_not_nan(float_x)
    float_z = float_x * _SQRT_TWO
    if abs(float_z) <= _SERIES_LIMIT:
        return (
            _TWO_OVER_SQRT_PI * float_x
            if abs(float_x) < _LINEAR_LIMIT
            else 2.0 * _central_area(float_z)
        )
    return math.copysign(1.0 - 2.0 * _upper_tail(abs(float_z)), float_z)


@type_checker
def erfc(float_x: float) -> float:
    r"""Return the complementary error function ``1 - erf(x)``, as ``2 Q(x sqrt 2)`` [1]_.

    For large ``x`` it comes from the continued fraction, never from ``1 - erf(x)``.

    Parameters
    ----------
    float_x : float
        Any real number, the infinities included.

    Returns
    -------
    float
        ``erfc(x)``, in ``[0, 2]``.

    Raises
    ------
    ValueError
        If ``float_x`` is NaN.

    References
    ----------
    .. [1] NIST. *Digital Library of Mathematical Functions*. Sec. 7.9, eq. 7.9.1.
       https://dlmf.nist.gov/7.9
    """
    _check_not_nan(float_x)
    return 2.0 * _upper_tail(float_x * _SQRT_TWO)
