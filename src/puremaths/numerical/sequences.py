r"""Integer sequences: Fibonacci numbers by fast doubling."""

from functools import reduce

from puremaths._internal.utils.typing import type_checker


@type_checker
def _double(tuple_pair: tuple[int, int], *, str_bit: str) -> tuple[int, int]:
    """Turn ``(F(k), F(k+1))`` into the pair at ``2k``, or at ``2k+1`` when ``str_bit`` is 1."""
    int_low, int_high = tuple_pair
    int_even = int_low * (2 * int_high - int_low)
    int_odd = int_low * int_low + int_high * int_high
    return (int_odd, int_even + int_odd) if str_bit == "1" else (int_even, int_odd)


@type_checker
def fibonacci(n: int) -> int:
    r"""Return the exact Fibonacci number :math:`F_n`, with :math:`F_0 = 0` and :math:`F_1 = 1`.

    It reads the bits of ``n`` from the most significant one and applies [1]_

    .. math::

        F_{2k} = F_k (2 F_{k+1} - F_k), \qquad F_{2k+1} = F_k^2 + F_{k+1}^2

    Parameters
    ----------
    n : int
        Index, at least 0. A NumPy integer is accepted; ``bool`` and ``float`` are rejected.

    Returns
    -------
    int
        The Fibonacci number, with every digit exact.

    Raises
    ------
    ValueError
        If ``n`` is negative.
    TypeError
        If ``n`` is not an ``int``.

    Notes
    -----
    :math:`F_n` has about :math:`0.694 n` bits, so memory is :math:`O(n)` bits. There are
    :math:`O(\log n)` steps with operands that double in length, so the time is that of the
    last few multiplications, :math:`O(M(n))`; CPython multiplies large integers by
    Karatsuba, :math:`M(n) = O(n^{1.585})`. Adding term by term takes :math:`O(n^2)` bit
    operations. Binet's closed form is not used: in double precision it is first wrong at
    ``n = 71`` and overflows at ``n = 1475``.

    References
    ----------
    .. [1] FIBONACCI sequence. In: *Wikipedia*. Sec. "Matrix form". Available at:
       https://en.wikipedia.org/wiki/Fibonacci_sequence. Accessed: 24 Dec. 2026.
    """
    if n < 0:
        raise ValueError(f"n must be at least 0, got {n}")
    return reduce(
        lambda tuple_pair, str_bit: _double(tuple_pair, str_bit=str_bit), f"{n:b}", (0, 1)
    )[0]
