"""Property: on seeded cases across the float range, a result is right or the call raises.

It is not a guarantee: ``solve`` can return zero for a representable unknown that these cases
do not reach (issue #78).

The oracle is exact ``Fraction`` arithmetic, for orders up to 3. "Right" means within the
partial-pivoting backward-error bound, a small multiple of ``|L||U|``.

The ``full`` pool spans the float range, where most systems raise. The ``moderate`` pool is
there so that values are returned and checked at every order.
"""

import contextlib
from fractions import Fraction
from itertools import combinations, permutations
import math

import numpy as np
import pytest

from puremaths.linear_algebra.core import determinant, matrix_rank, solve


DICT_EXPONENTS = {
    "full": (-1070, -1000, -540, -60, 0, 0, 0, 60, 540, 1000, 1023),
    "moderate": (-30, 0, 0, 30),
}
LIST_POOL_SEEDS = [("full", 0), ("full", 1), ("full", 2), ("full", 3)] + [
    ("moderate", 0),
    ("moderate", 1),
]
FRACTION_TOLERANCE = Fraction(1, 10**9)
FRACTION_TINY = Fraction(1, 2**1074)


def _random_array(
    cls_rng: np.random.Generator, *, tuple_shape: tuple, tuple_exponents: tuple
) -> np.ndarray:
    """Return entries with mixed magnitudes, about a third of them zero."""
    arr_values = np.ldexp(
        cls_rng.uniform(-1.0, 1.0, tuple_shape), cls_rng.choice(tuple_exponents, tuple_shape)
    )
    return np.where(cls_rng.random(tuple_shape) < 0.35, 0.0, arr_values)


def _cases(int_seed: int, *, str_pool: str) -> list:
    """Return seeded (matrix, constants) pairs of orders 1 to 3."""
    cls_rng = np.random.default_rng(int_seed)
    tuple_exponents = DICT_EXPONENTS[str_pool]
    return [
        (
            _random_array(cls_rng, tuple_shape=(int_n, int_n), tuple_exponents=tuple_exponents),
            _random_array(cls_rng, tuple_shape=(int_n,), tuple_exponents=tuple_exponents),
        )
        for int_n in cls_rng.integers(1, 4, 700).tolist()
    ]


def _terms(list_rows: list) -> list:
    """Return the signed permutation products of a square Fraction matrix."""
    return [
        (-1) ** sum(a > b for a, b in combinations(tuple_perm, 2))
        * math.prod(list_rows[int_i][int_j] for int_i, int_j in enumerate(tuple_perm))
        for tuple_perm in permutations(range(len(list_rows)))
    ]


def _minor(list_rows: list, *, int_row: int, int_col: int) -> Fraction:
    """Return the determinant left after deleting one row and one column."""
    return sum(
        _terms(
            [
                list_row[:int_col] + list_row[int_col + 1 :]
                for int_i, list_row in enumerate(list_rows)
                if int_i != int_row
            ]
        )
    )


def _exact(arr_input: np.ndarray) -> list:
    """Return a 2-D array as exact Fractions."""
    return [[Fraction(float(x)) for x in arr_row] for arr_row in arr_input]


def _lu_magnitudes(list_rows: list) -> list:
    """Return ``|L||U|`` of exact partial pivoting, in the original row order."""
    int_p = max(range(len(list_rows)), key=lambda i: abs(list_rows[i][0]), default=0)
    list_pivot = list_rows[int_p] if list_rows else []
    list_factors = [row[0] / (list_pivot[0] or 1) for i, row in enumerate(list_rows) if i != int_p]
    list_rest = [row for i, row in enumerate(list_rows) if i != int_p]
    list_schur = [
        [x - m * y for x, y in zip(row[1:], list_pivot[1:], strict=True)]
        for m, row in zip(list_factors, list_rest, strict=True)
    ]
    list_below = [
        [abs(m * list_pivot[0])]
        + [abs(m * y) + z for y, z in zip(list_pivot[1:], row, strict=True)]
        for m, row in zip(
            list_factors, _lu_magnitudes(list_schur) if list_schur else [], strict=True
        )
    ]
    return list_below[:int_p] + [[abs(x) for x in list_pivot]] + list_below[int_p:]


def _answer(fn_call: object) -> object:
    """Return the result of the call, or None when it raises the documented errors."""
    with contextlib.suppress(ValueError, OverflowError):
        return fn_call()
    return None


def _solve_is_right(arr_matrix: np.ndarray, *, list_solution: list) -> bool:
    """Compare each unknown with Cramer's rule, within the elimination's error bound."""
    list_a, list_b = _exact(arr_matrix[:, :-1]), _exact(arr_matrix[:, -1:])
    int_n = len(list_a)
    fraction_det = sum(_terms(list_a))
    list_inverse = [
        [
            (-1) ** (i + j) * _minor(list_a, int_row=j, int_col=i) / (fraction_det or 1)
            for j in range(int_n)
        ]
        for i in range(int_n)
    ]
    list_x = [sum(list_inverse[i][j] * list_b[j][0] for j in range(int_n)) for i in range(int_n)]
    list_weight = [
        sum(w * abs(x) for w, x in zip(list_row, list_x, strict=True))
        for list_row in _lu_magnitudes(list_a)
    ]
    return fraction_det != 0 and all(
        abs(Fraction(list_solution[i]) - list_x[i])
        <= FRACTION_TOLERANCE * sum(abs(list_inverse[i][j]) * list_weight[j] for j in range(int_n))
        + FRACTION_TINY
        for i in range(int_n)
    )


def _solve_agrees(arr_matrix: np.ndarray, *, arr_constants: np.ndarray) -> bool:
    """Return whether solve raises or is right."""
    arr_x = _answer(lambda: solve(arr_matrix, arr_constants=arr_constants))
    return arr_x is None or _solve_is_right(
        np.column_stack([arr_matrix, arr_constants]), list_solution=arr_x.tolist()
    )


def _determinant_bound(list_rows: list) -> Fraction:
    """Return how far the elimination's backward error can move the determinant."""
    list_perturbed = [
        [abs(a) + FRACTION_TOLERANCE * w for a, w in zip(list_a, list_w, strict=True)]
        for list_a, list_w in zip(list_rows, _lu_magnitudes(list_rows), strict=True)
    ]
    return (
        sum(abs(x) for x in _terms(list_perturbed))
        - sum(abs(x) for x in _terms(list_rows))
        + FRACTION_TINY
    )


def _determinant_agrees(arr_matrix: np.ndarray) -> bool:
    """Return whether determinant raises or is right."""
    float_det = _answer(lambda: determinant(arr_matrix))
    list_rows = _exact(arr_matrix)
    fraction_det = sum(_terms(list_rows))
    return float_det is None or (
        abs(fraction_det) >= Fraction(np.finfo(np.float64).max) * (1 - FRACTION_TOLERANCE)
        and (float_det > 0) == (fraction_det > 0)
        if math.isinf(float_det)
        else abs(Fraction(float_det) - fraction_det) <= _determinant_bound(list_rows)
    )


def _exact_rank(arr_matrix: np.ndarray) -> int:
    """Return the order of the largest non-zero minor."""
    list_rows, range_n = _exact(arr_matrix), range(len(arr_matrix))
    return max(
        (
            int_k
            for int_k in range(1, len(arr_matrix) + 1)
            for tuple_i in combinations(range_n, int_k)
            for tuple_j in combinations(range_n, int_k)
            if sum(_terms([[list_rows[i][j] for j in tuple_j] for i in tuple_i]))
        ),
        default=0,
    )


def _rank_is_not_lost(arr_matrix: np.ndarray) -> bool:
    """Check that a zero tolerance finds at least the exact rank.

    Not a general guarantee: rounding can absorb a tiny entry and lose a true pivot. It holds
    on the seeded cases used here, and a range loss would break it.
    """
    int_rank = _answer(lambda: matrix_rank(arr_matrix, float_tolerance=0.0))
    return int_rank is None or int_rank >= _exact_rank(arr_matrix)


@pytest.mark.parametrize(("str_pool", "int_seed"), LIST_POOL_SEEDS)
def test_solve_raises_or_is_right(*, str_pool: str, int_seed: int) -> None:
    """No silently wrong unknown on the seeded cases.

    Parameters
    ----------
    str_pool : str
        Key of the exponent pool.
    int_seed : int
        Seed of the random systems.
    """
    assert [
        (a, b)
        for a, b in _cases(int_seed, str_pool=str_pool)
        if not _solve_agrees(a, arr_constants=b)
    ] == []


@pytest.mark.parametrize(("str_pool", "int_seed"), LIST_POOL_SEEDS)
def test_determinant_raises_or_is_right(*, str_pool: str, int_seed: int) -> None:
    """No silently wrong determinant on the seeded cases.

    Parameters
    ----------
    str_pool : str
        Key of the exponent pool.
    int_seed : int
        Seed of the random matrices.
    """
    assert [a for a, _ in _cases(int_seed, str_pool=str_pool) if not _determinant_agrees(a)] == []


@pytest.mark.parametrize(("str_pool", "int_seed"), LIST_POOL_SEEDS)
def test_matrix_rank_raises_or_loses_nothing(*, str_pool: str, int_seed: int) -> None:
    """No pivot vanishes on the seeded cases, in either exponent pool.

    Parameters
    ----------
    str_pool : str
        Key of the exponent pool.
    int_seed : int
        Seed of the random matrices.
    """
    assert [a for a, _ in _cases(int_seed, str_pool=str_pool) if not _rank_is_not_lost(a)] == []


@pytest.mark.parametrize(
    ("list_matrix", "list_constants", "list_expected"),
    [
        ([[1.0, 0.0], [0.0, 1.0]], [1e-300, 1e308], [1e-300, 1e308]),
        ([[1.0, 0.0], [0.0, 1.0]], [1e308, 1e-300], [1e308, 1e-300]),
        ([[1e14, 0.0], [0.0, 1.0]], [1e-20, 1e308], [1e-34, 1e308]),
    ],
)
def test_solve_keeps_independent_unknowns(
    *, list_matrix: list, list_constants: list, list_expected: list
) -> None:
    """A huge constant never zeroes a tiny unknown, in either order.

    Parameters
    ----------
    list_matrix : list
        The coefficients.
    list_constants : list
        The right-hand side.
    list_expected : list
        The exact solution.
    """
    np.testing.assert_allclose(
        solve(list_matrix, arr_constants=list_constants), list_expected, rtol=1e-15, atol=0
    )


@pytest.mark.parametrize(
    ("list_matrix", "list_constants"),
    [
        ([[1.0, 0.0], [0.0, 1.0]], [1e-300, 1e308]),
        ([[1e14, 0.0], [0.0, 1.0]], [1e-20, 1e308]),
    ],
)
def test_oracle_rejects_a_zeroed_unknown(*, list_matrix: list, list_constants: list) -> None:
    """The oracle itself fails the flushed answer the earlier code returned.

    Parameters
    ----------
    list_matrix : list
        The coefficients.
    list_constants : list
        The right-hand side.
    """
    assert not _solve_is_right(
        np.column_stack([list_matrix, list_constants]), list_solution=[0.0, list_constants[1]]
    )


def test_oracle_rejects_a_lost_determinant() -> None:
    """A determinant of 0 for [[1e300, 1e300], [1e-300, 0]] is outside the bound of -1."""
    list_rows = _exact(np.array([[1e300, 1e300], [1e-300, 0.0]]))
    assert abs(sum(_terms(list_rows))) > _determinant_bound(list_rows)


@pytest.mark.parametrize(("int_order", "float_share"), [(None, 0.4), (3, 0.35)])
def test_moderate_pool_is_not_vacuous(*, int_order: int | None, float_share: float) -> None:
    """Enough systems return a value for the solve property to mean something.

    Parameters
    ----------
    int_order : int | None
        The order counted, or every order.
    float_share : float
        The smallest acceptable share of cases that return a value.
    """
    list_answers = [
        _answer(lambda a=a, b=b: solve(a, arr_constants=b))
        for a, b in _cases(0, str_pool="moderate")
        if int_order in {None, len(b)}
    ]
    assert sum(x is not None for x in list_answers) >= float_share * len(list_answers)
