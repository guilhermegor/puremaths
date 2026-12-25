"""A seedable pseudo-random generator, PCG64 (XSL-RR 128/64), with explicit state."""

from itertools import accumulate

import numpy as np
from numpy.typing import NDArray

from puremaths._internal.utils.probability_checks import check_non_negative
from puremaths._internal.utils.typing import TypeChecker


__all__ = ["Generator"]


_INT_MULTIPLIER = 0x2360ED051FC65DA44385DF649FCCF645
_INT_MASK_128 = (1 << 128) - 1
_INT_MASK_64 = (1 << 64) - 1


class Generator(metaclass=TypeChecker):
    """PCG64: a 128-bit linear congruential state with a permuted 64-bit output [1]_ [2]_.

    The state belongs to the instance: there is no global seed, and two instances built with the
    same seed and stream produce the same sequence. Seeding follows ``pcg64_srandom_r``, so the
    seed is **not** hashed first, and the sequence differs from NumPy's ``PCG64(seed)``. Not for
    secrets: the state can be recovered from the output.

    References
    ----------
    .. [1] O'NEILL, M. E. pcg-c: ``include/pcg_variants.h``. Source code of the reference
       implementation, github.com/imneme/pcg-c.
    .. [2] O'NEILL, M. E. pcg-c: ``test-high/expected/check-pcg64.out``. Published output for
       seed 42 and stream 54, github.com/imneme/pcg-c.
    """

    def __init__(self, int_seed: int, *, int_stream: int = 0) -> None:
        """Seed the generator.

        Parameters
        ----------
        int_seed : int
            The starting state, in ``[0, 2**128)``.
        int_stream : int, optional
            Which of the ``2**127`` sequences to follow, in ``[0, 2**127)``. The default is 0.

        Raises
        ------
        ValueError
            If either value is outside its range.
        """
        if not (0 <= int_seed <= _INT_MASK_128 and 0 <= int_stream <= _INT_MASK_128 >> 1):
            raise ValueError(
                f"int_seed must be in [0, 2**128) and int_stream in [0, 2**127), "
                f"got {int_seed} and {int_stream}"
            )
        self._int_increment = (int_stream << 1) | 1
        self._int_state = 0
        self._draw_integers(1)
        self._int_state = (self._int_state + int_seed) & _INT_MASK_128
        self._draw_integers(1)

    def next_integer(self) -> int:
        """Advance the state and return the next 64-bit output, in ``[0, 2**64)``."""
        return self._draw_integers(1)[0]

    def uniform(self, int_size: int) -> NDArray[np.float64]:
        """Return ``int_size`` uniform draws strictly inside ``(0, 1)``.

        Each draw is ``(k + 1/2) * 2**-52`` with ``k`` the top 52 bits of one output, so the
        smallest value is ``2**-53``, the largest ``1 - 2**-53``, and neither 0 nor 1 occurs.

        Parameters
        ----------
        int_size : int
            How many draws.

        Raises
        ------
        ValueError
            If ``int_size`` is negative.
        """
        check_non_negative(int_size, str_name="int_size")
        return np.array(
            [((int_word >> 12) + 0.5) * 2.0**-52 for int_word in self._draw_integers(int_size)],
            dtype=np.float64,
        )

    def _draw_integers(self, int_count: int) -> list[int]:
        """Advance the state ``int_count`` times and return the outputs.

        One call for a whole batch: the runtime type check of a method costs more than a draw.

        Parameters
        ----------
        int_count : int
            How many outputs.
        """
        int_increment = self._int_increment
        list_state = list(
            accumulate(
                range(int_count),
                lambda int_state, _: (int_state * _INT_MULTIPLIER + int_increment) & _INT_MASK_128,
                initial=self._int_state,
            )
        )
        self._int_state = list_state[-1]
        list_folded = [
            ((int_state >> 64) ^ (int_state & _INT_MASK_64), int_state >> 122)
            for int_state in list_state[1:]
        ]
        return [
            ((int_word >> int_turn) | (int_word << (-int_turn & 63))) & _INT_MASK_64
            for int_word, int_turn in list_folded
        ]
