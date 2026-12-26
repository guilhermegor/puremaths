r"""The normal (Gaussian) law :math:`N(\mu, \sigma^2)`."""

from fractions import Fraction
import math
import sys

from puremaths._internal.utils.probability_checks import check_probability
from puremaths._internal.utils.typing import type_checker
from puremaths.probability.interface import ContinuousDistribution
from puremaths.special.erf import (
    _SERIES_LIMIT,
    _central_area,
    _check_not_nan,
    _density,
    _log_density,
    _log_upper_tail,
    _mills_denominator,
    _upper_tail,
)


__all__ = ["linear_combination", "NormalDistribution"]

_ACKLAM_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
    1.0,
)
_ACKLAM_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
    1.0,
)
_ACKLAM_LOW = 0.02425
_MEDIAN = 0.5


@type_checker
def _polynomial(tuple_coefficients: tuple[float, ...], *, float_x: float) -> float:
    """Evaluate a polynomial by Horner's rule, coefficients from the highest power."""
    float_total = 0.0
    for float_coefficient in tuple_coefficients:
        float_total = float_total * float_x + float_coefficient
    return float_total


@type_checker
def _acklam(float_q: float) -> float:
    """Approximate the standard quantile for ``0 < q <= 0.5``, relative error 1.15e-9."""
    if float_q < _ACKLAM_LOW:
        float_t = math.sqrt(-2.0 * math.log(float_q))
        return _polynomial(_ACKLAM_C, float_x=float_t) / _polynomial(_ACKLAM_D, float_x=float_t)
    float_t = float_q - 0.5
    float_square = float_t * float_t
    return (
        float_t
        * _polynomial(_ACKLAM_A, float_x=float_square)
        / _polynomial(_ACKLAM_B, float_x=float_square)
    )


@type_checker
def _newton_step(float_z: float, *, float_q: float) -> float:
    """Return ``(cdf(z) - q) / pdf(z)`` for ``q <= 0.5``, without cancellation.

    In the central region ``cdf(z) - q`` is ``(cdf(z) - 1/2) - (q - 1/2)``, both exact to
    rounding. In the tail it is formed from logarithms, so it survives a subnormal ``q``.
    """
    if float_q >= _ACKLAM_LOW:
        return (_central_area(float_z) - (float_q - _MEDIAN)) / _density(float_z)
    float_log_q = math.log(float_q)
    float_excess = math.expm1(_log_upper_tail(-float_z) - float_log_q)
    return float_excess * math.exp(float_log_q - _log_density(float_z))


@type_checker
def _lower_quantile(float_q: float) -> float:
    r"""Return :math:`\Phi^{-1}(q)`: Acklam's approximation and one Halley step [1]_.

    Here ``0 <= q <= 0.5``, the half where the cdf keeps its relative precision.

    References
    ----------
    .. [1] ACKLAM, P. J. An algorithm for computing the inverse normal cumulative
       distribution function. Sections "Pseudo-code algorithm for rational approximation"
       and "Refining the result to full machine precision".
       https://web.archive.org/web/20151030215612/http://home.online.no/~pjacklam/notes/invnorm/
    """
    if float_q == 0.0:
        return -math.inf
    float_z = _acklam(float_q)
    float_step = _newton_step(float_z, float_q=float_q)
    return float_z - float_step / (1.0 + float_z * float_step / 2.0)


@type_checker
def _standard_quantile(float_q: float) -> float:
    r"""Return :math:`\Phi^{-1}(q)`; the upper half mirrors the lower, ``1 - q`` being exact."""
    if float_q > _MEDIAN:
        return -_lower_quantile(1.0 - float_q)
    return _lower_quantile(float_q)


@type_checker
def _affine(float_mean: float, *, float_std: float, float_z: float) -> float:
    """Return ``mean + std * z``, halved on the way when only the middle overflows."""
    float_value = float_mean + float_std * float_z
    return (
        float_value
        if math.isfinite(float_value)
        else 2.0 * (float_mean / 2.0 + float_std * (float_z / 2.0))
    )


class NormalDistribution(ContinuousDistribution):
    r"""The normal law :math:`N(\mu, \sigma^2)` [1]_; SciPy's ``norm(loc, scale)``.

    ``float_mean`` is the book's :math:`\mu` (SciPy's ``loc``) and ``float_std`` its
    :math:`\sigma` (SciPy's ``scale``), a standard deviation and not a variance. Every method
    works on :math:`z = (x - \mu) / \sigma` [1]_. ``cdf`` and ``sf`` are each computed on
    their own side, never as ``1 -`` the other.

    Parameters
    ----------
    float_mean : float
        The mean, finite.
    float_std : float
        The standard deviation, finite and positive.

    Raises
    ------
    ValueError
        If a parameter is not finite or ``float_std <= 0``. Every method also raises it for
        a NaN point or a ``q`` outside ``[0, 1]``.

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4.
       Chap. 5, Secs. 3-4, pp. 118-121, eqs. (5.7) and (5.8).
    """

    def __init__(self, *, float_mean: float, float_std: float) -> None:
        if not (math.isfinite(float_mean) and math.isfinite(float_std) and float_std > 0.0):
            raise ValueError(
                f"need a finite float_mean and a finite float_std > 0, "
                f"got {float_mean} and {float_std}"
            )
        self._float_mean = float(float_mean)
        self._float_std = float(float_std)

    def _standardize(self, float_x: float) -> float:
        """Return ``(x - mean) / std``, raising for a NaN point."""
        _check_not_nan(float_x)
        float_difference = float(float_x) - self._float_mean
        return (
            (float(float_x) / 2.0 - self._float_mean / 2.0) / self._float_std * 2.0
            if math.isinf(float_difference)
            else float_difference / self._float_std
        )

    def pdf(self, x: float) -> float:
        """Return the density ``phi(z) / std``, R's ``dnorm``."""
        float_density = _density(self._standardize(x))
        return (
            float_density / self._float_std
            if float_density >= sys.float_info.min
            else math.exp(self.logpdf(x))
        )

    def logpdf(self, x: float) -> float:
        """Return ``-z^2 / 2 - ln(std) - ln(2 pi) / 2``, finite where ``pdf`` underflows."""
        return _log_density(self._standardize(x)) - math.log(self._float_std)

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x) = Phi(z)``, R's ``pnorm``."""
        return _upper_tail(-self._standardize(x))

    def sf(self, x: float) -> float:
        """Return ``P(X > x) = 1 - Phi(z)``, accurate far in the upper tail."""
        return _upper_tail(self._standardize(x))

    def logcdf(self, x: float) -> float:
        """Return ``ln P(X <= x)``, finite where ``cdf`` underflows."""
        return _log_upper_tail(-self._standardize(x))

    def logsf(self, x: float) -> float:
        """Return ``ln P(X > x)``, finite where ``sf`` underflows."""
        return _log_upper_tail(self._standardize(x))

    def hazard(self, x: float) -> float:
        """Return ``pdf / sf``, taken from the continued fraction for ``z > 3``."""
        float_z = self._standardize(x)
        if float_z > _SERIES_LIMIT:
            return _mills_denominator(float_z) / self._float_std
        return super().hazard(x)

    def isf(self, q: float) -> float:
        """Return the ``x`` with ``sf(x) = q``, ``mean + z_q std``, without forming ``1 - q``.

        Parameters
        ----------
        q : float
            A probability in ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``q`` is outside ``[0, 1]``.
        """
        check_probability(q, str_name="q")
        float_z = -_standard_quantile(float(q))
        return _affine(self._float_mean, float_std=self._float_std, float_z=float_z)

    def _ppf(self, q: float) -> float:
        """Return ``mean + std * Phi^-1(q)``, R's ``qnorm``."""
        float_z = _standard_quantile(float(q))
        return _affine(self._float_mean, float_std=self._float_std, float_z=float_z)

    def mean(self) -> float:
        """Return the mean."""
        return self._float_mean

    def var(self) -> float:
        """Return ``std^2``.

        Raises
        ------
        OverflowError
            If it exceeds the ``float64`` range.
        ArithmeticError
            If it underflows to zero; ``std`` still holds the spread.
        """
        float_var = self._float_std**2
        if float_var == 0.0:
            raise ArithmeticError("the variance underflows float64")
        return float_var

    def std(self) -> float:
        """Return the standard deviation, as given."""
        return self._float_std

    def support(self) -> tuple[float, float]:  # noqa: PLR6301 - an interface override
        """Return ``(-inf, inf)``."""
        return (-math.inf, math.inf)


@type_checker
def _weighted_mean(
    float_a: float, *, float_mean_x: float, float_b: float, float_mean_y: float, float_c: float
) -> float:
    """Return ``a mean_x + b mean_y + c`` summed exactly, so large terms can cancel."""
    try:
        return float(
            Fraction(float_a) * Fraction(float_mean_x)
            + Fraction(float_b) * Fraction(float_mean_y)
            + Fraction(float_c)
        )
    except OverflowError as cls_error:
        raise ValueError("the mean of W is not finite") from cls_error


@type_checker
def linear_combination(
    cls_x: NormalDistribution,
    *,
    float_a: float,
    cls_y: NormalDistribution,
    float_b: float,
    float_c: float = 0.0,
) -> NormalDistribution:
    r"""Return the law of :math:`W = aX + bY + c` for **independent** normals [1]_.

    .. math::

        \mu_W = a\mu_X + b\mu_Y + c, \qquad \sigma_W^2 = a^2\sigma_X^2 + b^2\sigma_Y^2

    The variances add even when ``b`` is negative and the means subtract. Independence is a
    premise the function cannot check: correlated variables need their covariance term.

    Parameters
    ----------
    cls_x : NormalDistribution
        The law of ``X``.
    float_a : float
        The coefficient of ``X``.
    cls_y : NormalDistribution
        The law of ``Y``.
    float_b : float
        The coefficient of ``Y``.
    float_c : float, optional
        The constant term, 0 by default.

    Returns
    -------
    NormalDistribution
        The law of ``W``.

    Raises
    ------
    ValueError
        If ``a`` and ``b`` are both zero (``W`` is then a constant), or a resulting parameter
        is not finite.

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4.
       Chap. 5, Sec. 4, p. 121.
    """
    float_mean = _weighted_mean(
        float_a,
        float_mean_x=cls_x.mean(),
        float_b=float_b,
        float_mean_y=cls_y.mean(),
        float_c=float_c,
    )
    return NormalDistribution(
        float_mean=float_mean,
        float_std=math.hypot(float_a * cls_x.std(), float_b * cls_y.std()),
    )
