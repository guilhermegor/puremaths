"""The joint discrete law, on a hand-worked table and on NumPy's expanded sample."""

import math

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


def test_the_marginal_pmf_of_nan_is_nan(joint: JointDiscreteDistribution) -> None:
    """NaN stays NaN, as in the interface."""
    assert math.isnan(joint.marginal_x().pmf(math.nan))
