"""The joint discrete law, on a hand-worked table and on NumPy's expanded sample."""

import math
import re

import numpy as np
import pytest

from puremaths.probability.multivariate import JointDiscreteDistribution


LIST_TABLE = [[0.1, 0.2, 0.1], [0.3, 0.2, 0.1]]
INT_SEEDS = 200


def _joint(
    array_pmf: object, *, array_x_points: object = None, array_y_points: object = None
) -> JointDiscreteDistribution:
    """Return the law of ``array_pmf`` on ``0, 1, ...`` unless points are given."""
    tuple_shape = np.shape(array_pmf)
    return JointDiscreteDistribution(
        array_pmf,
        array_x_points=range(tuple_shape[0]) if array_x_points is None else array_x_points,
        array_y_points=range(tuple_shape[-1]) if array_y_points is None else array_y_points,
    )


def _random_case(int_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return counts, points and the sample that repeats each pair as often as its count."""
    cls_generator = np.random.default_rng(int_seed)
    tuple_shape = tuple(cls_generator.integers(2, 6, size=2))
    arr_count = cls_generator.integers(0, 6, size=tuple_shape)
    arr_count[0, 0] += 1
    arr_count[1, 1] += 1
    arr_x = cls_generator.permutation(50)[: tuple_shape[0]] - 25.0
    arr_y = cls_generator.permutation(50)[: tuple_shape[1]] / 8.0
    arr_row, arr_column = np.indices(tuple_shape)
    arr_sample = np.repeat(
        np.stack([arr_x[arr_row.ravel()], arr_y[arr_column.ravel()]]), arr_count.ravel(), axis=1
    )
    return arr_count, arr_x, arr_y, arr_sample


@pytest.fixture
def joint() -> JointDiscreteDistribution:
    """Return the hand-worked table."""
    return _joint(LIST_TABLE)


@pytest.mark.parametrize(
    ("str_method", "tuple_argument", "list_mass"),
    [
        ("marginal_x", (), [0.4, 0.6]),
        ("marginal_y", (), [0.4, 0.4, 0.2]),
        ("conditional_y", (0,), [0.25, 0.5, 0.25]),
        ("conditional_x", (2,), [0.5, 0.5]),
    ],
)
def test_marginals_and_conditionals_match_the_hand_table(
    joint: JointDiscreteDistribution,
    *,
    str_method: str,
    tuple_argument: tuple,
    list_mass: list,
) -> None:
    """Row and column totals, and a row or column over its total."""
    cls_law = getattr(joint, str_method)(*tuple_argument)
    assert [cls_law.pmf(x) for x in cls_law.points()] == pytest.approx(list_mass)


@pytest.mark.parametrize(
    ("str_method", "float_expected"), [("mean", 0.8), ("var", 0.56), ("median", 1.0)]
)
def test_a_marginal_carries_the_interface_summaries(
    joint: JointDiscreteDistribution, *, str_method: str, float_expected: float
) -> None:
    """``E[Y] = 0.4 + 2 * 0.2`` and ``var = 0.4 + 0.8 - 0.64``."""
    assert getattr(joint.marginal_y(), str_method)() == pytest.approx(float_expected)


@pytest.mark.parametrize(
    ("str_method", "float_expected"),
    [("covariance", -0.08), ("correlation", -0.08 / math.sqrt(0.24 * 0.56))],
)
def test_association_matches_the_hand_table(
    joint: JointDiscreteDistribution, *, str_method: str, float_expected: float
) -> None:
    """``E[XY] = 0.4``, ``E[X] E[Y] = 0.48``."""
    assert getattr(joint, str_method)() == pytest.approx(float_expected)


@pytest.mark.parametrize("str_method", ["covariance", "correlation"])
def test_association_agrees_with_numpy_on_the_expanded_sample(str_method: str) -> None:
    """Seeded tables of counts, with every one of them compared."""
    dict_oracle = {
        "covariance": lambda arr_sample: np.cov(arr_sample, ddof=0)[0, 1],
        "correlation": lambda arr_sample: np.corrcoef(arr_sample)[0, 1],
    }
    list_pair = [
        (
            getattr(
                _joint(arr_count / arr_count.sum(), array_x_points=arr_x, array_y_points=arr_y),
                str_method,
            )(),
            dict_oracle[str_method](arr_sample),
        )
        for arr_count, arr_x, arr_y, arr_sample in map(_random_case, range(INT_SEEDS))
    ]
    arr_got, arr_want = np.array(list_pair).T
    assert np.count_nonzero(np.abs(arr_got - arr_want) < 1e-9) == INT_SEEDS


def test_an_outer_product_table_is_independent_with_zero_covariance() -> None:
    """Random marginals, so every seed gives a new independent table."""
    list_law = [
        _joint(np.outer(arr_row, arr_column))
        for arr_row, arr_column in (
            np.random.default_rng(int_seed).dirichlet(np.ones(4), size=2) for int_seed in range(50)
        )
    ]
    list_verdict = [
        (cls_law.is_independent(), abs(cls_law.covariance()) < 1e-12) for cls_law in list_law
    ]
    assert list_verdict == [(True, True)] * 50


@pytest.mark.parametrize("float_total", [1.0 - 1e-7, 1.0 + 9e-7])
def test_a_total_off_one_does_not_look_like_dependence(float_total: float) -> None:
    """The product of the marginals carries the total twice, each cell once."""
    arr_table = np.outer([0.2, 0.3, 0.5], [0.4, 0.6]) * float_total
    assert _joint(arr_table).is_independent()


@pytest.mark.parametrize(
    ("str_method", "list_argument", "list_want"),
    [("cdf", [0, 1, 2], [0.4, 0.7, 1.0]), ("ppf", [0.05, 0.5, 0.9], [0.0, 1.0, 2.0])],
)
def test_a_marginal_sorts_points_given_in_any_order(
    *, str_method: str, list_argument: list, list_want: list
) -> None:
    """The points 2, 0, 1 carry the masses 0.3, 0.4 and 0.3."""
    cls_law = _joint([[0.2, 0.1], [0.3, 0.1], [0.2, 0.1]], array_x_points=[2, 0, 1])
    method = getattr(cls_law.marginal_x(), str_method)
    assert [method(value) for value in list_argument] == pytest.approx(list_want)


@pytest.mark.parametrize(
    ("list_table", "bool_expected"),
    [
        (LIST_TABLE, False),
        ([[0.5, 1e-30], [0.5, 1e-30]], True),
        ([[0.5, 2e-30], [0.5, 0.0]], False),
        ([[1.0 - 3e-12, 1e-12], [1e-12, 1e-12]], False),
    ],
)
def test_independence_is_judged_relative_to_each_cell(
    *, list_table: list, bool_expected: bool
) -> None:
    """An absolute tolerance would call every table of tiny probabilities independent."""
    assert _joint(list_table).is_independent() is bool_expected


@pytest.mark.parametrize(("float_tolerance", "bool_expected"), [(1e-9, False), (0.01, True)])
def test_a_rounded_table_needs_a_larger_tolerance(
    *, float_tolerance: float, bool_expected: bool
) -> None:
    """``(1/3, 2/3)`` times ``(1/4, 3/4)``, typed to three decimals."""
    cls_law = _joint([[0.083, 0.25], [0.167, 0.5]])
    assert cls_law.is_independent(float_tolerance=float_tolerance) is bool_expected


@pytest.mark.parametrize("str_method", ["covariance", "correlation"])
def test_a_large_common_offset_keeps_the_digits(str_method: str) -> None:
    """``E[XY] - E[X] E[Y]`` has no digit left at an offset of 1e9."""
    cls_law = _joint(
        [[0.3, 0.2], [0.2, 0.3]],
        array_x_points=[1e9, 1e9 + 1],
        array_y_points=[1e9, 1e9 + 1],
    )
    dict_expected = {"covariance": 0.05, "correlation": 0.2}
    assert getattr(cls_law, str_method)() == pytest.approx(dict_expected[str_method], rel=1e-12)


@pytest.mark.parametrize("str_method", ["covariance", "correlation"])
def test_a_total_off_by_rounding_does_not_disturb_an_offset(str_method: str) -> None:
    """The centre is the normalised mean, so a total of ``1 - 1e-7`` costs about 1e-7."""
    cls_law = _joint(
        [[0.3, 0.2], [0.2, 0.3 - 1e-7]],
        array_x_points=[1e9, 1e9 + 1],
        array_y_points=[1e9, 1e9 + 1],
    )
    dict_expected = {"covariance": 0.05, "correlation": 0.2}
    assert getattr(cls_law, str_method)() == pytest.approx(dict_expected[str_method], rel=1e-5)


@pytest.mark.parametrize(
    ("array_pmf", "str_match"),
    [
        ([[0.5, 0.4]], "total 1"),
        ([[0.5, 0.6]], "total 1"),
        ([[1.5, -0.5]], "non-negative"),
        ([[math.nan, 1.0]], "non-negative"),
        ([0.5, 0.5], "shape"),
    ],
)
def test_an_invalid_table_raises(array_pmf: list, *, str_match: str) -> None:
    """Nothing is renormalised."""
    with pytest.raises(ValueError, match=str_match):
        JointDiscreteDistribution(array_pmf, array_x_points=[0], array_y_points=[0, 1])


@pytest.mark.parametrize("str_name", ["array_x_points", "array_y_points"])
@pytest.mark.parametrize("list_point", [[], [1, 1], [math.inf, 0], [[0, 1]]])
def test_invalid_points_raise(*, list_point: list, str_name: str) -> None:
    """Empty, repeated, infinite or nested, for either variable."""
    dict_points = {"array_x_points": [0, 1], "array_y_points": [0, 1], str_name: list_point}
    with pytest.raises(ValueError, match=str_name):
        JointDiscreteDistribution([[0.25, 0.25], [0.25, 0.25]], **dict_points)


@pytest.mark.parametrize(
    ("str_method", "float_value", "str_match"),
    [
        ("conditional_x", 1.0, "probability zero"),
        ("conditional_y", 5.0, "one of the points"),
        ("conditional_y", math.nan, "one of the points"),
    ],
)
def test_conditioning_outside_the_mass_raises(
    *, str_method: str, float_value: float, str_match: str
) -> None:
    """A column of zeros, and values that are not points."""
    cls_law = _joint([[0.4, 0.0], [0.6, 0.0]])
    with pytest.raises(ValueError, match=str_match):
        getattr(cls_law, str_method)(float_value)


@pytest.mark.parametrize("list_table", [[[0.4, 0.6]], [[0.4], [0.6]], [[0.4, 0.6], [0.0, 0.0]]])
def test_correlation_with_a_zero_variance_raises(list_table: list) -> None:
    """One variable sits on a single point."""
    with pytest.raises(ValueError, match="variance is zero"):
        _joint(list_table).correlation()


def test_covariance_with_a_zero_variance_is_zero() -> None:
    """Exactly zero, even for a point that is not representable."""
    assert _joint([[0.4, 0.6]], array_x_points=[0.1]).covariance() == 0.0


def test_correlation_of_a_tiny_spread_does_not_underflow() -> None:
    """The squared deviations are about 1e-400."""
    cls_law = _joint(
        [[0.5, 0.0], [0.0, 0.5]], array_x_points=[0, 1e-200], array_y_points=[0, 1e-200]
    )
    assert cls_law.correlation() == pytest.approx(1.0)


def test_a_zero_mass_point_far_away_is_ignored() -> None:
    """Its square would overflow, and it has no probability."""
    cls_law = _joint([[0.5, 0.0], [0.0, 0.5], [0.0, 0.0]], array_x_points=[0, 1, 1e300])
    assert cls_law.covariance() == pytest.approx(0.25)


def test_covariance_of_points_too_far_apart_raises() -> None:
    """A silent ``inf`` would be a wrong value."""
    cls_law = _joint(
        [[0.5, 0.0], [0.0, 0.5]], array_x_points=[0, 1e200], array_y_points=[0, 1e200]
    )
    with pytest.raises(OverflowError, match="too far apart"):
        cls_law.covariance()


@pytest.mark.filterwarnings("error")
def test_correlation_of_points_too_far_apart_raises_without_a_warning() -> None:
    """The difference of the two points does not fit in ``float64``."""
    cls_law = _joint([[0.5, 0.0], [0.0, 0.5]], array_x_points=[-1.7e308, 1.7e308])
    with pytest.raises(OverflowError, match="too far apart"):
        cls_law.correlation()


def test_the_table_is_copied() -> None:
    """Changing the caller's array changes nothing."""
    arr_pmf = np.array(LIST_TABLE)
    cls_law = _joint(arr_pmf)
    arr_pmf[0, 0] = 9.0
    assert cls_law.marginal_x().pmf(0) == pytest.approx(0.4)


@pytest.mark.parametrize("float_tolerance", [-1.0, math.nan])
def test_a_bad_tolerance_raises(
    joint: JointDiscreteDistribution, *, float_tolerance: float
) -> None:
    """A negative or NaN tolerance has no meaning."""
    with pytest.raises(ValueError, match="float_tolerance"):
        joint.is_independent(float_tolerance=float_tolerance)


@pytest.mark.parametrize("points", [{1}, {1: 0}, [1j]])
def test_an_unordered_or_complex_input_raises_type_error(points: object) -> None:
    """A ``set`` or ``dict`` has no element order, and a law has real points."""
    with pytest.raises(TypeError, match="not accepted as an array input"):
        JointDiscreteDistribution([[1.0]], array_x_points=points, array_y_points=[0])


@pytest.mark.filterwarnings("error")
def test_a_total_that_overflows_is_a_value_error() -> None:
    """Two cells of 1e308 cannot be summed in ``float64``."""
    with pytest.raises(ValueError, match="total 1"):
        _joint([[1e308, 1e308]])


@pytest.mark.parametrize(
    ("str_axis", "str_method", "float_expected"),
    [
        ("marginal_x", "mean", 0.130057),
        ("marginal_y", "mean", 0.63016),
        ("marginal_x", "ppf", 0.0),
    ],
)
def test_an_accepted_table_has_usable_marginals(
    *, str_axis: str, str_method: str, float_expected: float
) -> None:
    """The table totals ``1.000001``; its row totals sum to ``1.0000010000000001``."""
    cls_law = getattr(_joint([[0.304, 0.565944], [0.065841, 0.064216]]), str_axis)()
    tuple_argument = (0.5,) if str_method == "ppf" else ()
    float_got = getattr(cls_law, str_method)(*tuple_argument)
    assert float_got == pytest.approx(float_expected, rel=1e-5)


@pytest.mark.parametrize("float_mass", [0.9999999, 1.0000009, 0.9999999999999999])
@pytest.mark.parametrize(("str_method", "float_expected"), [("mean", 1e9), ("var", 0.0)])
def test_a_marginal_on_one_point_is_exact_whatever_the_total(
    *, float_mass: float, str_method: str, float_expected: float
) -> None:
    """A single point is its own mean and does not vary."""
    cls_law = _joint([[float_mass]], array_x_points=[1e9]).marginal_x()
    assert getattr(cls_law, str_method)() == float_expected


@pytest.mark.parametrize(
    ("str_method", "float_expected"),
    [("var", 0.25), ("skewness", 0.0), ("kurtosis", -2.0), ("std", 0.5)],
)
def test_a_marginal_summary_divides_by_the_total(
    *, str_method: str, float_expected: float
) -> None:
    """Two equal masses at a large offset, totalling ``1 - 2e-7``."""
    list_table = [[0.5 - 1e-7], [0.5 - 1e-7]]
    cls_law = _joint(list_table, array_x_points=[1e9, 1e9 + 1]).marginal_x()
    assert getattr(cls_law, str_method)() == pytest.approx(float_expected, abs=1e-9)


def test_a_marginal_mean_of_points_far_apart_is_finite() -> None:
    """The difference of the two points does not fit in ``float64``."""
    cls_law = _joint([[0.9], [0.1]], array_x_points=[1.7e308, -1.7e308]).marginal_x()
    assert cls_law.mean() == pytest.approx(0.8 * 1.7e308)


@pytest.mark.parametrize("float_tiny", [1e-200, 1e-30])
def test_a_zero_cell_under_positive_marginals_is_dependence(float_tiny: float) -> None:
    """The product of the marginals is positive, even where ``float64`` cannot hold it."""
    cls_law = _joint([[1.0, float_tiny], [float_tiny, 0.0]])
    assert not cls_law.is_independent()


def test_covariance_keeps_a_term_that_underflows_half_way() -> None:
    """``1e-300 * 1e-30`` is below the range; times ``1e30`` it is not."""
    cls_law = _joint(
        [[1.0, 0.0], [0.0, 1e-300]], array_x_points=[0, 1e-30], array_y_points=[0, 1e30]
    )
    assert cls_law.covariance() == pytest.approx(1e-300, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("float_mass", [5e-324, 1e-320, 1e-200])
def test_correlation_of_subnormal_masses(float_mass: float) -> None:
    """``cov = 6p``, ``var_x = 9p`` and ``var_y = 6p``."""
    cls_law = _joint(
        [[1.0, 0.0, 0.0], [0.0, float_mass, 0.0], [0.0, 0.0, 2 * float_mass]],
        array_y_points=[0, 2, 1],
    )
    assert cls_law.correlation() == pytest.approx(6 / math.sqrt(54), rel=1e-12)


def test_the_covariance_of_a_variable_with_itself_is_its_variance() -> None:
    """A total of ``1 + 9e-7`` divides both, or the covariance exceeds the variance."""
    cls_law = _joint([[0.5 + 9e-7, 0.0], [0.0, 0.5]])
    assert cls_law.covariance() == pytest.approx(cls_law.marginal_x().var(), rel=1e-12)


@pytest.mark.parametrize(("float_tolerance", "bool_expected"), [(0.9, False), (1.0, True)])
def test_a_zero_cell_beside_subnormal_marginals(
    *, float_tolerance: float, bool_expected: bool
) -> None:
    """``0.9 * 5e-324`` rounds up to ``5e-324``, which must not pass a zero cell."""
    cls_law = _joint([[1.0, 5e-324], [5e-324, 0.0]])
    assert cls_law.is_independent(float_tolerance=float_tolerance) is bool_expected


def test_correlation_of_a_subnormal_spread() -> None:
    """``5e-324 * 0.5`` rounds to 0, so the shifts are scaled before they are centred."""
    cls_law = _joint(
        [[0.3, 0.2], [0.2, 0.3]], array_x_points=[0, 5e-324], array_y_points=[0, 5e-324]
    )
    assert cls_law.correlation() == pytest.approx(0.2, rel=1e-12)


@pytest.mark.parametrize(
    ("str_method", "float_expected"),
    [("var", 1.0), ("std", 1.0), ("skewness", 0.0), ("kurtosis", -2.0)],
)
def test_a_marginal_at_an_offset_of_1e16_keeps_its_spread(
    *, str_method: str, float_expected: float
) -> None:
    """The mean ``1e16 + 1`` is not a ``float``, so it cannot be subtracted in one step."""
    cls_law = _joint([[0.5], [0.5]], array_x_points=[1e16, 1e16 + 2]).marginal_x()
    assert getattr(cls_law, str_method)() == float_expected


@pytest.mark.parametrize("list_point", [[0, 1e200], [-1.7e308, 1.7e308]])
def test_the_variance_of_a_marginal_too_wide_for_float64_raises(list_point: list) -> None:
    """A silent ``inf`` or NaN would be a wrong value."""
    cls_law = _joint([[0.5], [0.5]], array_x_points=list_point).marginal_x()
    with pytest.raises(OverflowError):
        cls_law.var()


def _two_points(list_point: list[float], *, list_mass: list[float]) -> object:
    """Return the marginal of ``X`` with these masses on these points."""
    list_table = [[float_mass] for float_mass in list_mass]
    return _joint(list_table, array_x_points=list_point).marginal_x()


@pytest.mark.parametrize(
    ("list_point", "list_mass", "str_method", "float_expected"),
    [
        ([0, 1e162], [1.0, 5e-324], "var", 4.940656458412465),
        ([0, 1e162], [1.0, 5e-324], "std", math.sqrt(4.940656458412465)),
        ([0, 1], [1.0, 5e-324], "skewness", 1.0 / math.sqrt(5e-324)),
        ([0, 1e200], [0.5, 0.5], "std", 5e199),
        ([0, 1e-200], [0.5, 0.5], "std", 5e-201),
    ],
)
def test_a_marginal_summary_at_the_edges_of_float64(
    *, list_point: list, list_mass: list, str_method: str, float_expected: float
) -> None:
    """A term or a variance is out of range on the way, though the result is not."""
    cls_law = _two_points(list_point, list_mass=list_mass)
    assert getattr(cls_law, str_method)() == pytest.approx(float_expected, rel=1e-12, abs=0.0)


def test_the_kurtosis_beyond_float64_raises() -> None:
    """About ``1 / 5e-324``."""
    with pytest.raises(OverflowError):
        _two_points([0, 1], list_mass=[1.0, 5e-324]).kurtosis()


@pytest.mark.parametrize(
    ("float_total", "float_cdf"), [(1.0 + 9e-7, 1.0), (1.0 - 9e-7, 1.0 - 9e-7)]
)
def test_the_cdf_at_the_last_point_of_a_total_off_one(
    *, float_total: float, float_cdf: float
) -> None:
    """Capped at 1 from above, and the total itself from below."""
    cls_law = _two_points([0, 1], list_mass=[0.5 * float_total] * 2)
    assert (cls_law.cdf(1), cls_law.sf(1)) == pytest.approx((float_cdf, 1.0 - float_cdf))


@pytest.mark.parametrize("float_total", [1.0 + 9e-7, 1.0 - 9e-7])
@pytest.mark.parametrize("float_q", [0.99999995, 1.0])
def test_a_quantile_near_1_of_a_total_off_one_is_the_last_point(
    *, float_total: float, float_q: float
) -> None:
    """Even a level the masses do not reach."""
    assert _two_points([0, 1], list_mass=[0.5 * float_total] * 2).ppf(float_q) == 1.0


def test_a_raw_moment_ignores_a_distant_point_without_mass() -> None:
    """``1e300**2`` would overflow."""
    cls_law = _two_points([0, 1, 1e300], list_mass=[0.5, 0.5, 0.0])
    assert cls_law.moment(2) == 0.5


@pytest.mark.parametrize(
    ("list_table", "str_total"), [([[3, 4]], "7.0"), ([[1e308, 1e308]], "inf")]
)
def test_the_error_names_the_total_of_the_table(*, list_table: list, str_total: str) -> None:
    """Not the largest cell."""
    with pytest.raises(ValueError, match=re.escape(f"total 1 within 1e-06: {str_total}")):
        _joint(list_table)


FLOAT_MAX = 1.7976931348623157e308


@pytest.mark.parametrize(
    ("list_point", "list_mass", "float_expected"),
    [
        ([FLOAT_MAX], [1.0000009], FLOAT_MAX),
        ([-FLOAT_MAX], [1.0000009], -FLOAT_MAX),
        ([-FLOAT_MAX, FLOAT_MAX], [0.5, 0.5], 0.0),
        ([5e-324], [0.9999999], 5e-324),
    ],
)
def test_a_marginal_mean_at_the_ends_of_float64(
    *, list_point: list, list_mass: list, float_expected: float
) -> None:
    """A product with a mass above 1 overflows; the mean does not."""
    assert _two_points(list_point, list_mass=list_mass).mean() == float_expected


def test_a_raw_moment_beyond_float64_raises() -> None:
    """``x * p`` is ``inf`` before it is divided by the total."""
    with pytest.raises(OverflowError, match="too far apart"):
        _two_points([FLOAT_MAX], list_mass=[1.0000009]).moment(1)


def test_the_std_of_points_whose_difference_overflows_raises() -> None:
    """A documented limit: the result, ``1.7e308``, would fit."""
    with pytest.raises(OverflowError, match="too far apart"):
        _two_points([-1.7e308, 1.7e308], list_mass=[0.5, 0.5]).std()


@pytest.mark.filterwarnings("error")
def test_a_covariance_that_overflows_only_when_divided_by_the_total_raises() -> None:
    """The terms and their sum fit; over a total below 1 the sum does not."""
    float_width = 2.0 * math.sqrt(FLOAT_MAX) * (1.0 + 2e-7)
    cls_law = _joint(
        [[0.5 - 4.5e-7, 0.0], [0.0, 0.5 - 4.5e-7]],
        array_x_points=[0.0, float_width],
        array_y_points=[0.0, float_width],
    )
    with pytest.raises(OverflowError, match="too far apart"):
        cls_law.covariance()


def test_the_median_of_a_total_below_1_reads_the_masses_as_they_are() -> None:
    """``cdf(0) = 0.4999996`` is under one half: nothing is renormalised."""
    assert _two_points([0, 1], list_mass=[0.4999996, 0.4999996]).median() == 1.0


def test_the_marginal_pmf_of_nan_is_nan(joint: JointDiscreteDistribution) -> None:
    """NaN stays NaN, as in the interface."""
    assert math.isnan(joint.marginal_x().pmf(math.nan))
