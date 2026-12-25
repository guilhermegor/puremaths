"""Chebyshev's bound on the two-sided tail of any law with a finite variance."""

import math

from puremaths._internal.utils.typing import type_checker
from puremaths.probability.interface import Distribution


__all__ = ["chebyshev_bound"]


@type_checker
def _check_distance(float_k: float) -> None:
    """Raise ``ValueError`` unless ``k`` is positive and finite."""
    if not 0.0 < float_k < math.inf:
        raise ValueError(f"float_k must be positive and finite, got {float_k}")


@type_checker
def _check_variance(cls_distribution: Distribution) -> None:
    """Raise ``ValueError`` unless the variance of the law is positive and finite."""
    float_variance = cls_distribution.var()
    if not 0.0 < float_variance < math.inf:
        raise ValueError(
            f"the bound needs a positive and finite variance, the law has {float_variance}"
        )


@type_checker
def _check_premises(cls_distribution: Distribution, *, float_k: float) -> None:
    """Check ``k`` and the variance, the premises both bounds share."""
    _check_distance(float_k)
    _check_variance(cls_distribution)


@type_checker
def chebyshev_bound(cls_distribution: Distribution, *, float_k: float) -> float:
    r"""Return an upper bound on :math:`P(|X - \mu| \ge k\sigma)`, by Chebyshev [1]_.

    Parameters
    ----------
    cls_distribution : Distribution
        The law of :math:`X`.
    float_k : float
        Distance from the mean in standard deviations, positive and finite.

    Returns
    -------
    float
        The bound, in ``[0, 1]``; 1 for ``k <= 1``, where it says nothing.

    Raises
    ------
    ValueError
        If ``float_k`` is not positive and finite, or the variance is zero, infinite or
        undefined.

    Notes
    -----
    .. math::

        P(|X - \mu| \ge k\sigma) \le \min\left(1, \frac{1}{k^2}\right)

    The number depends on ``k`` alone. The law is an argument because the inequality is only
    true for a law with a positive and finite variance, which the function checks.

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 2, Sec. 8.
    """
    _check_premises(cls_distribution, float_k=float_k)
    return 1.0 if float_k <= 1.0 else (1.0 / float_k) ** 2
