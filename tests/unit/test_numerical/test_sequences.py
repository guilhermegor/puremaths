"""Fast doubling against the iterative definition and exact identities."""

from functools import reduce

import numpy as np
import pytest

from puremaths.numerical.sequences import fibonacci


LIST_INDEX_PAIRS = [
    (int(m), int(n)) for m, n in np.random.default_rng(31).integers(1, 3001, size=(25, 2))
]


def _iterative(n: int) -> int:
    return reduce(lambda pair, _: (pair[1], pair[0] + pair[1]), range(n), (0, 1))[0]


@pytest.mark.parametrize("n", [*range(70), 71, 1000, 1475, 20000])
def test_fibonacci_matches_iterative_definition(*, n: int) -> None:
    """Every index, including ones far beyond float precision, is exact.

    Parameters
    ----------
    n : int
        Index.
    """
    assert fibonacci(n) == _iterative(n)


@pytest.mark.parametrize(("m", "n"), LIST_INDEX_PAIRS)
def test_fibonacci_random_indices_satisfy_addition_identity(*, m: int, n: int) -> None:
    """F(m+n) = F(m) F(n+1) + F(m-1) F(n), on 25 seeded pairs.

    Parameters
    ----------
    m : int
        First index, at least 1.
    n : int
        Second index.
    """
    assert fibonacci(m + n) == fibonacci(m) * fibonacci(n + 1) + fibonacci(m - 1) * fibonacci(n)


def test_fibonacci_negative_index_raises() -> None:
    """Negative indices are not defined here."""
    with pytest.raises(ValueError, match="at least 0"):
        fibonacci(-1)


@pytest.mark.parametrize("n", [True, 5.0, "5", None])
def test_fibonacci_non_int_index_raises(*, n: object) -> None:
    """Only a real int is accepted.

    Parameters
    ----------
    n : object
        Rejected index.
    """
    with pytest.raises(TypeError):
        fibonacci(n)


def test_fibonacci_numpy_integer_returns_python_int() -> None:
    """A NumPy index gives the exact result as a Python ``int``, past the int64 range."""
    int_result = fibonacci(np.int64(100))

    assert (type(int_result), int_result) == (int, 354224848179261915075)
