"""The Camp-Meidell bound, for unimodal and symmetric laws."""

import math

from puremaths._internal.utils.typing import type_checker
from puremaths.probability.interface import DiscreteDistribution, Distribution
from puremaths.probability.tail_bounds._premises import _check_premises


__all__ = ["camp_meidell_bound"]

_SQRT_THREE = math.sqrt(3.0)
_BRANCH_K = 2.0 / _SQRT_THREE


@type_checker
def _check_not_discrete(cls_distribution: Distribution) -> None:
    """Raise ``ValueError`` for a discrete law, which is not unimodal in the required sense."""
    if isinstance(cls_distribution, DiscreteDistribution):
        raise ValueError("the Camp-Meidell bound is not guaranteed for discrete laws")


@type_checker
def camp_meidell_bound(cls_distribution: Distribution, *, float_k: float) -> float:
    r"""Return an upper bound on :math:`P(|X - \mu| \ge k\sigma)` for a unimodal symmetric law.

    **The function cannot verify that the law is unimodal or symmetric**: that is the
    caller's promise, and for another law, such as a mixture with a point mass, the result
    may be below the true probability.

    Parameters
    ----------
    cls_distribution : Distribution
        A unimodal and symmetric law.
    float_k : float
        Distance from the mean in standard deviations, positive and finite.

    Returns
    -------
    float
        The bound, in ``[0, 1]``.

    Raises
    ------
    ValueError
        If the law is a ``DiscreteDistribution``, ``float_k`` is not positive and finite, or
        the variance is zero, infinite or undefined.

    Notes
    -----
    The mode of a unimodal symmetric law is its mean, so Gauss's inequality [2]_ about
    the mode applies about the mean; the case :math:`k \ge 2/\sqrt{3}` is the bound
    usually named after Camp and Meidell [1]_:

    .. math::

        P(|X - \mu| \ge k\sigma) \le
        \begin{cases}
        \dfrac{4}{9 k^2} = \dfrac{1}{2.25 k^2} & k \ge 2/\sqrt{3} \\
        1 - k/\sqrt{3} & k < 2/\sqrt{3}
        \end{cases}

    Unimodal means a density that rises to the mode and falls after it. A discrete law does
    not qualify, even with a single most probable value, and is refused.

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 2, Sec. 8.
    .. [2] WIKIPEDIA. *Gauss's inequality*.
       https://en.wikipedia.org/wiki/Gauss%27s_inequality
    """
    _check_not_discrete(cls_distribution)
    _check_premises(cls_distribution, float_k=float_k)
    return 1.0 - float_k / _SQRT_THREE if float_k < _BRANCH_K else (2.0 / (3.0 * float_k)) ** 2
