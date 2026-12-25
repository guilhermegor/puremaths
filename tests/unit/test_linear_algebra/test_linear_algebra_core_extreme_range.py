"""Property: on seeded cases across the float range, a result is right or the call raises.

The oracle is exact ``Fraction`` arithmetic, for orders up to 3. "Right" means within the
partial-pivoting backward-error bound, a small multiple of ``|L||U|``.

The ``full`` pool spans the float range, where most systems raise. The ``moderate`` pool is
there so that values are returned and checked at every order. The ``negligible`` pool, for
``solve``, mixes subnormal and huge entries. ``determinant`` and ``matrix_rank`` are not run on
it: float64 rounding itself, with no range limit, gets a few of its cases wrong.
"""

import contextlib
from fractions import Fraction
from functools import reduce
from itertools import combinations, permutations
import math

import numpy as np
import pytest

from puremaths.linear_algebra.core import (
    _to_wide,
    _wide_echelon,
    determinant,
    inverse,
    matrix_rank,
    solve,
)


DICT_EXPONENTS = {
    "full": (-1070, -1000, -540, -60, 0, 0, 0, 60, 540, 1000, 1023),
    "moderate": (-30, 0, 0, 30),
    "negligible": (-1070, -1030, -515, -60, 0, 0, 0, 0, 60, 515, 996),
}
LIST_POOL_SEEDS = [("full", 0), ("full", 1), ("full", 2), ("full", 3)] + [
    ("moderate", 0),
    ("moderate", 1),
]
LIST_SOLVE_POOL_SEEDS = LIST_POOL_SEEDS + [("negligible", int_seed) for int_seed in range(6)]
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


@pytest.mark.parametrize(("str_pool", "int_seed"), LIST_SOLVE_POOL_SEEDS)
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


@pytest.mark.parametrize("int_seed", range(6))
def test_negligible_pool_returns_and_raises(*, int_seed: int) -> None:
    """The solve property sees both outcomes: enough values and enough refusals.

    Parameters
    ----------
    int_seed : int
        Seed of the random systems.
    """
    list_answers = [
        _answer(lambda a=a, b=b: solve(a, arr_constants=b))
        for a, b in _cases(int_seed, str_pool="negligible")
    ]
    int_returned = sum(x is not None for x in list_answers)
    assert min(int_returned - 150, len(list_answers) - int_returned - 100) >= 0


@pytest.mark.parametrize("fn_call", [determinant, matrix_rank])
@pytest.mark.parametrize(("str_pool", "int_seed"), LIST_POOL_SEEDS)
def test_determinant_and_rank_return_for_most_cases(
    *, str_pool: str, int_seed: int, fn_call: object
) -> None:
    """Their properties are not vacuous: at least 95% of the calls return a value.

    Parameters
    ----------
    str_pool : str
        Key of the exponent pool.
    int_seed : int
        Seed of the random matrices.
    fn_call : object
        The function counted.
    """
    list_cases = _cases(int_seed, str_pool=str_pool)
    int_returned = sum(_answer(lambda a=a: fn_call(a)) is not None for a, _ in list_cases)
    assert int_returned >= 0.95 * len(list_cases)


def _round_53(fraction_x: Fraction) -> Fraction:
    """Round to 53 significant bits, ties to even, with no exponent limit."""
    int_exponent = abs(fraction_x.numerator).bit_length() - fraction_x.denominator.bit_length()
    fraction_unit = Fraction(2) ** (int_exponent - 53)
    fraction_unit *= 2 ** (abs(fraction_x) >= fraction_unit * 2**53)
    fraction_unit /= 2 ** (abs(fraction_x) < fraction_unit * 2**52)
    return round(fraction_x / fraction_unit) * fraction_unit


def _rounded_step(list_rows: list, *, int_k: int) -> list:
    """Eliminate column ``int_k`` with partial pivoting, rounding every operation to 53 bits."""
    int_p = max(range(int_k, len(list_rows)), key=lambda i: abs(list_rows[i][int_k]))
    dict_swap = {int_k: int_p, int_p: int_k}
    list_swapped = [list_rows[dict_swap.get(i, i)] for i in range(len(list_rows))]
    list_pivot = list_swapped[int_k]
    return list_swapped[: int_k + 1] + [
        [
            _round_53(a - _round_53(_round_53(row[int_k] / (list_pivot[int_k] or 1)) * u))
            for a, u in zip(row, list_pivot, strict=True)
        ]
        for row in list_swapped[int_k + 1 :]
    ]


def _upper_wide(arr_matrix: np.ndarray) -> list:
    """Return the upper triangle of the wide elimination as Fractions."""
    tuple_work = _wide_echelon(
        arr_matrix, int_columns=len(arr_matrix), tuple_bound=_to_wide(np.asarray(0.0))
    )[0]
    return [
        Fraction(float(tuple_work[0][i, j])) * Fraction(2) ** int(tuple_work[1][i, j])
        if tuple_work[0][i, j]
        else Fraction(0)
        for i in range(len(arr_matrix))
        for j in range(i, len(arr_matrix))
    ]


@pytest.mark.parametrize("int_seed", range(3))
def test_wide_elimination_rounds_like_float64_without_range_limits(*, int_seed: int) -> None:
    """Bit for bit, on non-singular matrices mixing subnormal and huge entries.

    Parameters
    ----------
    int_seed : int
        Seed of the random matrices.
    """
    list_matrices = [
        a for a, _ in _cases(int_seed, str_pool="negligible")[:250] if sum(_terms(_exact(a)))
    ]
    assert [
        a
        for a in list_matrices
        if _upper_wide(a)
        != [
            x
            for i, row in enumerate(
                reduce(lambda rows, k: _rounded_step(rows, int_k=k), range(len(a)), _exact(a))
            )
            for x in row[i:]
        ]
    ] == []


ARR_POINTS = np.arange(30.0)
ARR_KERNEL = np.exp(-2.0 * (ARR_POINTS[:, None] - ARR_POINTS[None, :]) ** 2)


@pytest.mark.parametrize("int_n", [20, 21, 30])
def test_raw_gaussian_kernel_solves(*, int_n: int) -> None:
    """Subnormal entries no longer make solve and inverse refuse.

    Parameters
    ----------
    int_n : int
        Order of the kernel.
    """
    arr_kernel = ARR_KERNEL[:int_n, :int_n]
    np.testing.assert_allclose(
        np.column_stack(
            [solve(arr_kernel, arr_constants=ARR_POINTS[:int_n]), inverse(arr_kernel)]
        ),
        np.column_stack(
            [np.linalg.solve(arr_kernel, ARR_POINTS[:int_n]), np.linalg.inv(arr_kernel)]
        ),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("fn_call", "list_expected"),
    [
        (
            lambda: solve([[1, 1e-155, 0], [0, 1, 0], [1e-155, 0, 1]], arr_constants=[1, 1, 1]),
            [1.0, 1.0, 1.0],
        ),
        (
            lambda: solve([[0.49, 0.49], [0.49, -0.49]], arr_constants=[1e308, 0]),
            [1e308 / 0.98, 1e308 / 0.98],
        ),
        (
            lambda: solve([[1e308, 1e308], [-1e308, 1e308]], arr_constants=[1e308, 0.1]),
            [0.5, 0.5],
        ),
        (
            lambda: solve(
                [[1, 0, 0], [0, 1e-15, 1], [1e-25, 0, 1e-15]], arr_constants=[1e-300, 0, 0]
            ),
            [1e-300, 1e-295, -1e-310],
        ),
        (lambda: determinant([[1, 1e-200, 0], [0, 1, 0], [1e-200, 0, 1]]), 1.0),
        (lambda: matrix_rank([[1, 1e-200, 0], [0, 1, 0], [1e-200, 0, 1]]), 3),
        (lambda: matrix_rank([[1, 1e-200], [1e-200, 0]]), 1),
        (lambda: matrix_rank([[1, 1e-200], [1e-200, 0]], float_tolerance=0.0), 2),
    ],
)
def test_range_limited_input_gives_the_value(*, fn_call: object, list_expected: object) -> None:
    """Cases that used to raise, or to return a silent zero.

    Parameters
    ----------
    fn_call : object
        Call into the module.
    list_expected : object
        The value.
    """
    np.testing.assert_allclose(fn_call(), list_expected, rtol=1e-12, atol=0)
