"""Log-linear and monotone cubic interpolation, with SciPy and closed forms as oracles."""

from collections.abc import Callable

import numpy as np
import pytest
from scipy import interpolate

from puremaths.numerical.curve_interpolation import (
    log_linear_interpolation,
    monotone_cubic_interpolation,
)


LIST_FUNCTIONS = [log_linear_interpolation, monotone_cubic_interpolation]
LIST_POLICIES = ["raise", "clamp", "extrapolate"]


def _random_curve(int_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cls_rng = np.random.default_rng(int_seed)
    int_knots = int(cls_rng.integers(2, 12))
    arr_x = np.cumsum(10.0 ** cls_rng.uniform(-3, 3, int_knots))
    arr_y = 10.0 ** cls_rng.uniform(-5, 5) * cls_rng.uniform(-1, 1, int_knots)
    arr_q = np.concatenate([arr_x, cls_rng.uniform(arr_x[0], arr_x[-1], 50)])
    return arr_x, arr_y, arr_q


@pytest.mark.parametrize("int_seed", range(300))
def test_monotone_cubic_random_curve_matches_scipy(*, int_seed: int) -> None:
    """Widths over six decades and ordinates over ten, on 300 seeded curves.

    Parameters
    ----------
    int_seed : int
        Seed of the curve.
    """
    arr_x, arr_y, arr_q = _random_curve(int_seed)

    arr_got = monotone_cubic_interpolation(arr_x, array_y=arr_y, array_x_new=arr_q)

    np.testing.assert_allclose(
        arr_got,
        interpolate.PchipInterpolator(arr_x, arr_y)(arr_q),
        rtol=0,
        atol=1e-12 * np.abs(arr_y).max(),
    )


@pytest.mark.parametrize("int_seed", range(300))
def test_log_linear_random_curve_matches_numpy_on_logarithms(*, int_seed: int) -> None:
    """The oracle is ``numpy.interp`` on the logarithms.

    Parameters
    ----------
    int_seed : int
        Seed of the curve.
    """
    arr_x, arr_y, arr_q = _random_curve(int_seed)
    arr_positive = np.abs(arr_y) + 1e-30

    arr_got = log_linear_interpolation(arr_x, array_y=arr_positive, array_x_new=arr_q)

    np.testing.assert_allclose(
        arr_got, np.exp(np.interp(arr_q, arr_x, np.log(arr_positive))), rtol=1e-12
    )


@pytest.mark.parametrize("int_seed", range(100))
@pytest.mark.parametrize("float_sign", [1.0, -1.0])
def test_monotone_cubic_monotone_data_stays_monotone(*, int_seed: int, float_sign: float) -> None:
    """Steps of very different sizes, flats included, never turn the curve back.

    Parameters
    ----------
    int_seed : int
        Seed of the data.
    float_sign : float
        Increasing or decreasing.
    """
    cls_rng = np.random.default_rng(int_seed)
    arr_x = np.cumsum(10.0 ** cls_rng.uniform(-2, 2, 10))
    arr_steps = 10.0 ** cls_rng.uniform(-6, 2, 10) * cls_rng.integers(0, 2, 10)
    arr_y = float_sign * np.cumsum(arr_steps)
    arr_q = np.linspace(arr_x[0], arr_x[-1], 2000)

    arr_got = monotone_cubic_interpolation(arr_x, array_y=arr_y, array_x_new=arr_q)

    assert np.all(float_sign * np.diff(arr_got) >= -1e-13 * np.abs(arr_y).max())


def test_log_linear_discount_factors_have_flat_forward_rate() -> None:
    """Between two knots the implied forward rate is the same on every sub-interval."""
    arr_q = np.linspace(1.0, 3.0, 9)

    arr_factor = log_linear_interpolation([1.0, 3.0], array_y=[0.95, 0.80], array_x_new=arr_q)

    np.testing.assert_allclose(
        -np.diff(np.log(arr_factor)) / np.diff(arr_q), np.log(0.95 / 0.80) / 2, rtol=1e-12
    )


@pytest.mark.parametrize("fn_interpolate", LIST_FUNCTIONS)
def test_curve_interpolation_at_knots_returns_ordinates(
    *, fn_interpolate: Callable[..., np.ndarray]
) -> None:
    """The curve passes through its knots.

    Parameters
    ----------
    fn_interpolate : Callable[..., np.ndarray]
        Interpolant.
    """
    list_y = [3.0, 1.0, 4.0, 1.5]

    arr_got = fn_interpolate([0.0, 1.0, 3.0, 7.0], array_y=list_y, array_x_new=[0, 1, 3, 7])

    np.testing.assert_allclose(arr_got, list_y, rtol=1e-15)


@pytest.mark.parametrize("str_policy", ["clamp", "extrapolate"])
def test_log_linear_outside_the_range_follows_the_policy(*, str_policy: str) -> None:
    """Doubling per unit step: clamping holds 4, extrapolating gives 8.

    Parameters
    ----------
    str_policy : str
        Policy.
    """
    arr_got = log_linear_interpolation(
        [0, 1, 2], array_y=[1, 2, 4], array_x_new=[3.0], str_extrapolation=str_policy
    )

    assert arr_got[0] == pytest.approx({"clamp": 4.0, "extrapolate": 8.0}[str_policy])


@pytest.mark.parametrize("str_policy", ["clamp", "extrapolate"])
def test_monotone_cubic_outside_the_range_matches_scipy_or_the_end(*, str_policy: str) -> None:
    """Extrapolating continues the end cubic, as SciPy does; clamping holds the end value.

    Parameters
    ----------
    str_policy : str
        Policy.
    """
    list_x, list_y = [0.0, 1.0, 2.0, 4.0], [0.0, 1.0, 5.0, 6.0]
    dict_expected = {
        "clamp": [0.0, 6.0],
        "extrapolate": interpolate.PchipInterpolator(list_x, list_y)([-1.0, 5.0]),
    }

    arr_got = monotone_cubic_interpolation(
        list_x, array_y=list_y, array_x_new=[-1.0, 5.0], str_extrapolation=str_policy
    )

    np.testing.assert_allclose(arr_got, dict_expected[str_policy], rtol=1e-13)


@pytest.mark.parametrize("fn_interpolate", LIST_FUNCTIONS)
@pytest.mark.parametrize(
    ("list_x", "list_y", "list_q", "str_policy"),
    [
        ([0, 1], [1, 2], [1.5], "raise"),
        ([0, 1], [1, 2], [0.5], "nope"),
        ([0, 1], [1, 2], [np.nan], "clamp"),
        ([0, 1], [1, np.nan], [0.5], "raise"),
        ([0, 1], [1, np.inf], [0.5], "raise"),
        ([1, 0], [1, 2], [0.5], "raise"),
        ([0, 0], [1, 2], [0.0], "raise"),
        ([0], [1], [0], "raise"),
        ([0, 1], [1, 2, 3], [0.5], "raise"),
    ],
)
def test_curve_interpolation_invalid_input_raises(
    *,
    fn_interpolate: Callable[..., np.ndarray],
    list_x: list,
    list_y: list,
    list_q: list,
    str_policy: str,
) -> None:
    """Outside the range, unknown policy, non-finite or malformed input.

    Parameters
    ----------
    fn_interpolate : Callable[..., np.ndarray]
        Interpolant.
    list_x : list
        Abscissae.
    list_y : list
        Ordinates.
    list_q : list
        Queries.
    str_policy : str
        Policy.
    """
    with pytest.raises(ValueError, match="arr_|array_|policy|knot"):
        fn_interpolate(list_x, array_y=list_y, array_x_new=list_q, str_extrapolation=str_policy)


@pytest.mark.parametrize("float_bad", [0.0, -1.0])
def test_log_linear_non_positive_ordinate_raises(*, float_bad: float) -> None:
    """A logarithm needs positive ordinates.

    Parameters
    ----------
    float_bad : float
        Rejected ordinate.
    """
    with pytest.raises(ValueError, match="strictly positive"):
        log_linear_interpolation([0, 1], array_y=[1.0, float_bad], array_x_new=[0.0])


@pytest.mark.parametrize("float_q", [2000.0, -2000.0])
def test_log_linear_unrepresentable_value_raises(*, float_q: float) -> None:
    """Far extrapolation overflows or underflows instead of giving inf or zero.

    Parameters
    ----------
    float_q : float
        Query.
    """
    with pytest.raises(ArithmeticError, match="binary64"):
        log_linear_interpolation(
            [0, 1], array_y=[1.0, 3.0], array_x_new=[float_q], str_extrapolation="extrapolate"
        )


@pytest.mark.parametrize(
    ("list_x", "list_y", "list_q"),
    [
        ([0.0, 1e-300], [0.0, 1e300], [0.0]),
        ([-1e308, 1e308], [0.0, 1.0], [0.0]),
        ([0.0, 1e300], [0.0, 1e-300], [0.0]),
        ([0.0, 1.0], [-1e308, 1e308], [0.5]),
    ],
)
def test_monotone_cubic_unrepresentable_slope_raises(
    *, list_x: list, list_y: list, list_q: list
) -> None:
    """A width or secant beyond binary64 is refused, not turned into a flat curve.

    Parameters
    ----------
    list_x : list
        Abscissae.
    list_y : list
        Ordinates.
    list_q : list
        Queries.
    """
    with pytest.raises(ArithmeticError, match="binary64"):
        monotone_cubic_interpolation(list_x, array_y=list_y, array_x_new=list_q)


@pytest.mark.parametrize("float_scale", [1e-300, 1e300])
def test_monotone_cubic_extreme_magnitudes_scale_exactly(*, float_scale: float) -> None:
    """Scaling the ordinates scales the curve.

    Parameters
    ----------
    float_scale : float
        Factor.
    """
    arr_x, arr_y, arr_q = np.array([0.0, 1, 3, 4]), np.array([0.0, 2, 3, 7]), np.linspace(0, 4, 9)

    arr_got = monotone_cubic_interpolation(arr_x, array_y=arr_y * float_scale, array_x_new=arr_q)

    np.testing.assert_allclose(
        arr_got / float_scale,
        monotone_cubic_interpolation(arr_x, array_y=arr_y, array_x_new=arr_q),
        rtol=1e-14,
    )


@pytest.mark.parametrize("str_policy", LIST_POLICIES)
def test_curve_interpolation_query_shape_is_kept(*, str_policy: str) -> None:
    """A matrix of queries gives a matrix.

    Parameters
    ----------
    str_policy : str
        Policy.
    """
    arr_got = monotone_cubic_interpolation(
        [0, 1], array_y=[0, 1], array_x_new=[[0, 0.5], [1, 0.25]], str_extrapolation=str_policy
    )

    assert arr_got.shape == (2, 2)
